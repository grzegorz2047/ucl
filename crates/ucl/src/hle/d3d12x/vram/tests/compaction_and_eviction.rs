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

    assert!(!parse_live_mip_evict(None), "UCL_LIVE_MIP_EVICT must default OFF");
    assert!(!parse_live_mip_evict(Some("")));
    assert!(parse_live_mip_evict(Some("1")));
    assert!(parse_live_mip_evict(Some("true")));
    assert!(parse_live_mip_evict(Some("ON")));
    assert!(!parse_live_mip_evict(Some("0")));
    assert!(!parse_live_mip_evict(Some("false")));
    assert!(!parse_live_mip_evict(Some("off")));
    {
        let _on = set_test_live_mip_evict_enabled(true);
        assert!(live_mip_evict_enabled());
        let _off = set_test_live_mip_evict_enabled(false);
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
            created_ms: 0,
            points_at_placeholder: false,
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

#[test]
fn independent_default_off_gates_live_mip_evict_and_pool_compact() {
    // Both `UCL_LIVE_MIP_EVICT` and `UCL_VRAM_POOL_COMPACT` default OFF and require explicit
    // `1`/`true`/`on`.
    assert!(!parse_live_mip_evict(None));
    assert!(!parse_live_mip_evict(Some("")));
    assert!(!parse_live_mip_evict(Some("0")));
    assert!(!parse_live_mip_evict(Some("false")));
    assert!(!parse_live_mip_evict(Some("off")));
    assert!(!parse_live_mip_evict(Some("yes")));
    assert!(parse_live_mip_evict(Some("1")));
    assert!(parse_live_mip_evict(Some(" true ")));
    assert!(parse_live_mip_evict(Some("ON")));

    assert!(!parse_vram_pool_compact_enabled(None));
    assert!(!parse_vram_pool_compact_enabled(Some("")));
    assert!(!parse_vram_pool_compact_enabled(Some("0")));
    assert!(!parse_vram_pool_compact_enabled(Some("false")));
    assert!(!parse_vram_pool_compact_enabled(Some("off")));
    assert!(!parse_vram_pool_compact_enabled(Some("yes")));
    assert!(parse_vram_pool_compact_enabled(Some("1")));
    assert!(parse_vram_pool_compact_enabled(Some(" true ")));
    assert!(parse_vram_pool_compact_enabled(Some("on")));

    // `UCL_VRAM_COMPACT=1` (heap packing) must NOT implicitly enable `UCL_VRAM_POOL_COMPACT`.
    {
        let _compact_on = set_test_vram_compact_enabled(true);
        let _pool_compact_off = set_test_vram_pool_compact_enabled(false);
        assert!(compact_enabled());
        assert!(!vram_pool_compact_enabled());
    }
    let default_pool_compact = vram_pool_compact_enabled();
    {
        let _pool_compact_on = set_test_vram_pool_compact_enabled(true);
        assert!(vram_pool_compact_enabled());
    }
    assert_eq!(vram_pool_compact_enabled(), default_pool_compact);
}

#[test]
fn compaction_rejects_mixed_heap_group_without_aliasing_or_corrupting_sentinels() {
    // Pure single-heap check rejects empty slices and any mixed-heap group `[H0, H1]`.
    assert!(!group_is_pure_single_heap(&[], 0));
    assert!(!group_is_pure_single_heap(&[(0, 0), (1, 0)], 0));
    assert!(!group_is_pure_single_heap(&[(1, 0), (0, 0)], 0));
    assert!(group_is_pure_single_heap(&[(0, 0), (0, 1)], 0));

    // Simulated physical tile storage with per-tile sentinel data across H0, H1, H2.
    let mut tile_mem: HashMap<Tile, u32> = HashMap::new();
    tile_mem.insert((0, 0), 0xA0A0_0001);
    tile_mem.insert((1, 0), 0xB1B1_0002);
    tile_mem.insert((2, 0), 0x0000_0000);

    let key = 0x5000_1000usize;
    let va = 0x4000_0000usize;
    let pk0 = va;
    let pk1 = va + PAGE;

    let mut pages_map: HashMap<usize, Page> = HashMap::new();
    pages_map.insert(pk0, Page { tile: (0, 0), users: 1, idle_since: None });
    pages_map.insert(pk1, Page { tile: (1, 0), users: 1, idle_since: None });
    let extra_pages: HashMap<(usize, usize), Page> = HashMap::new();
    let gpu_pages: HashSet<usize> = HashSet::new();
    let mapped_dirty = MappedDirtySet::new();

    // Mixed-heap mip group 0: 2 tiles split across draining H0 and denser H1.
    let mut lv = Levels::new(&[(0, 2)], None, 2, 2).unwrap();
    lv.groups[0].3 = true;
    lv.group_tiles[0].0 = vec![pk0, pk1];
    lv.last_activity_ms = 1_000;
    let mut targets: HashMap<usize, Target> = HashMap::new();
    targets.insert(
        key,
        Target {
            va,
            console_bytes: Some((2 * PAGE) as u64),
            total: 2,
            mapped: true,
            used: Vec::new(),
            used_extra: Vec::new(),
            levels: Some(lv),
            texels: None,
            recycle: None,
            touch_mask: 0,
            upload_skipped_while_unmapped: false,
        },
    );

    let cand_mixed = DrainingHeapCandidate {
        heap: 0,
        evictable: true,
        capacity: 16,
        free_tiles: 15,
        live_tiles: 1,
    };
    let now_ms = 1_000 + COMPACT_MIN_COLD_MS + 100;
    assert!(
        plan_draining_heap_compaction(
            cand_mixed,
            &pages_map,
            &extra_pages,
            &gpu_pages,
            &targets,
            &mapped_dirty,
            |_, _| false,
            now_ms,
        )
        .is_none(),
        "mixed-heap group [H0, H1] must be rejected cleanly by compaction planner"
    );

    // Belt-and-suspenders: `build_compaction_tile_swaps` also rejects any mixed-heap plan.
    let bad_plan = CompactGroupPlan {
        key,
        adopted: false,
        group_idx: 0,
        sub: 0,
        levels_range: 0..2,
        old_tiles: vec![(0, 0), (1, 0)],
        own_keys: vec![pk0, pk1],
        extra_keys: Vec::new(),
        residency_gen: 0,
        last_activity_ms: 1_000,
    };
    assert!(
        build_compaction_tile_swaps(&[bad_plan], 0, &[(2, 0), (2, 1)]).is_none(),
        "mixed-heap plan must fail closed in tile-swap builder"
    );

    // Physical tile sentinels and page-table mappings remain 100% untouched (H1 never aliased).
    assert_eq!(tile_mem[&(0, 0)], 0xA0A0_0001);
    assert_eq!(tile_mem[&(1, 0)], 0xB1B1_0002);
    assert_eq!(pages_map[&pk0].tile, (0, 0));
    assert_eq!(pages_map[&pk1].tile, (1, 0));

    // Contrast: when the entire group lives in H0 (`[(0, 0), (0, 1)]`), planning and disjoint
    // destination assignment succeed and preserve every per-tile sentinel without self-overlap.
    tile_mem.insert((0, 1), 0xA0A0_0002);
    tile_mem.insert((2, 1), 0x0000_0000);
    pages_map.get_mut(&pk1).unwrap().tile = (0, 1);
    let cand_pure = DrainingHeapCandidate {
        heap: 0,
        evictable: true,
        capacity: 16,
        free_tiles: 14,
        live_tiles: 2,
    };
    let plans = plan_draining_heap_compaction(
        cand_pure,
        &pages_map,
        &extra_pages,
        &gpu_pages,
        &targets,
        &mapped_dirty,
        |_, _| false,
        now_ms,
    )
    .expect("pure single-heap group in H0 must be eligible");
    let (new_groups, old_to_cool, updates) =
        build_compaction_tile_swaps(&plans, 0, &[(2, 0), (2, 1)]).expect("disjoint destination swap");
    assert_eq!(old_to_cool, vec![(0, 0), (0, 1)]);
    assert_eq!(new_groups, vec![vec![(2, 0), (2, 1)]]);
    assert!(new_groups[0].iter().all(|&(h, _)| h != 0));
    // Simulate disjoint shadow copy and verify sentinels match exactly.
    for (&src_t, &dst_t) in plans[0].old_tiles.iter().zip(&new_groups[0]) {
        assert_ne!(src_t, dst_t);
        let v = tile_mem[&src_t];
        tile_mem.insert(dst_t, v);
    }
    assert_eq!(tile_mem[&(2, 0)], 0xA0A0_0001);
    assert_eq!(tile_mem[&(2, 1)], 0xA0A0_0002);
    assert_eq!(updates.len(), 2);
}

#[test]
fn compaction_aborts_cleanly_when_second_queue_blocker_fence_is_unsignaled() {
    use std::sync::atomic::{AtomicU64, Ordering};

    // Simulate pre-copy drain across `pages.fence` (complete), title queue 1 (complete), and a
    // delayed title queue 2 whose blocker fence has not yet signaled.
    let pages_fence = Arc::new(AtomicU64::new(5));
    let queue1_fence = Arc::new(AtomicU64::new(1));
    let queue2_blocker = Arc::new(AtomicU64::new(0));
    let marks = [
        (Arc::clone(&pages_fence), 5u64),
        (Arc::clone(&queue1_fence), 1u64),
        (Arc::clone(&queue2_blocker), 1u64),
    ];

    let mut tracker = CompactionTracker::new();
    assert!(tracker.begin_plan(2, 2));
    let live_tile_before: Tile = (2, 0);
    let mut live_tile = live_tile_before;

    let drained = wait_cooling_marks_with(&marks, Duration::from_millis(3), |f| f.load(Ordering::Acquire));
    assert!(!drained, "delayed second queue blocker fence must abort pre-copy drain");
    if !drained {
        tracker.rollback();
    } else {
        live_tile = (0, 0);
    }
    assert_eq!(tracker.phase, CompactionPhase::RolledBack);
    assert_eq!(live_tile, live_tile_before, "aborted compaction must not swap live mappings");

    // Device-removed sentinel `u64::MAX` on any fence must also fail closed.
    queue2_blocker.store(u64::MAX, Ordering::Release);
    assert!(
        !wait_cooling_marks_with(&marks, Duration::from_millis(2), |f| f.load(Ordering::Acquire)),
        "u64::MAX device-removed fence value must fail closed"
    );

    // Once the second queue genuinely completes, pre-copy drain succeeds cleanly.
    queue2_blocker.store(1, Ordering::Release);
    assert!(wait_cooling_marks_with(&marks, Duration::from_millis(2), |f| f.load(Ordering::Acquire)));
}

#[test]
fn compaction_quarantines_tiles_on_failed_completion_fence_never_wall_clock_cooling() {
    // The failed signal arms the global unordered counter until pool2 is dropped.
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let pool_pages = 4u32;

    // Case 1: Missing queue completion fence (`None`) quarantines old tiles instead of pushing to
    // unfenced wall-clock `push_cooling`; `free_total` stays 0 well past `COOL`.
    let mut pool = TilePool::with_coarse_reserve(0);
    pool.add_heap_at(0, pool_pages, true);
    let old_tiles = pool
        .take_batch(pool_pages as usize, Some(0), true, now, pool_pages, || None)
        .unwrap();
    assert_eq!(pool.free_total, 0);

    pool.lock_draining_heap(0);
    let fenced_ok = finalize_compacted_old_tiles(&mut pool, &old_tiles, now, None);
    assert!(!fenced_ok);
    assert_eq!(pool.quarantined_len(), pool_pages as usize);
    assert!(pool.cooling.is_empty(), "quarantined tiles must never enter wall-clock cooling");
    assert_eq!(pool.free_total, 0);

    // Advance well past `COOL` and drive both `drain_cooling` and `drain_cooling_before`.
    let far_future = now + COOL + Duration::from_secs(60);
    pool.drain_cooling(far_future);
    pool.drain_cooling_before(far_future);
    assert_eq!(pool.free_total, 0, "quarantined tiles must stay off the free list past COOL");
    assert!(
        pool.reclaim_empty_heaps_with_meta(0, pool_pages).is_empty(),
        "heap holding quarantined tiles must never be reclaimed before teardown"
    );

    // Even later `push_cooling` or `return_tiles` on quarantined tiles must never free them.
    pool.push_cooling(old_tiles[0], now);
    pool.return_tiles(&old_tiles);
    pool.drain_cooling(far_future);
    assert_eq!(pool.free_total, 0);

    // Case 2: Failed post-swap `pages.fence` `Signal` quarantines BOTH old & new tiles and holds
    // `CoolingFence::Quarantined` incomplete forever.
    let mut pool2 = TilePool::with_coarse_reserve(0);
    pool2.add_heap_at(0, pool_pages, true);
    pool2.add_heap_at(1, pool_pages, true);
    let src_tiles = pool2
        .take_batch(pool_pages as usize, Some(0), true, now, pool_pages, || None)
        .unwrap();
    let dst_tiles = pool2
        .take_batch(pool_pages as usize, Some(1), true, now, pool_pages, || None)
        .unwrap();
    assert_eq!(pool2.free_total, 0);

    abort_compaction_post_swap_signal_failure(&mut pool2, 0, &src_tiles, &dst_tiles);
    assert!(pool2.heap_draining_locked[0]);
    assert_eq!(pool2.quarantined_len(), (pool_pages as usize) * 2);
    assert!(!CoolingFence::Quarantined.is_complete());
    pool2.return_tiles(&src_tiles);
    pool2.return_tiles(&dst_tiles);
    pool2.drain_cooling(far_future);
    pool2.drain_cooling_before(far_future);
    assert_eq!(pool2.free_total, 0, "both old and new tiles must stay quarantined after post-swap signal failure");
    assert!(pool2.reclaim_empty_heaps_with_meta(0, pool_pages).is_empty());
}

#[test]
fn private_to_shared_promotion_tracks_per_group_across_budget_refusal_and_preserves_extra_tiles() {
    let now = Instant::now();
    let va = 0x3000_0000usize;
    let (n0, n1, n2, n3) = (0x7000_0000usize, 0x7001_0000, 0x7002_0000, 0x7003_0000);
    let all_new_keys = [n0, n1, n2, n3]; // own = 4 pages

    // 3 groups:
    // - Group 0 (mip 0, tiles 0..2): mapped privately in `extra_pages` (`PRIVATE_LEVEL_EXTRA_BIT`).
    // - Group 1 (mip 1, tiles 2..4): mapped privately in `extra_pages` (`PRIVATE_LEVEL_EXTRA_BIT`).
    // - Group 2 (packed tail, tile 4 >= own): genuine non-private overflow extra tile `(va, 4)`.
    let mut lv = Levels::new(&[(0, 2), (2, 2)], Some((4, 1)), 5, 4).unwrap();
    assert!(lv.private_cpu_levels);
    assert_eq!(lv.private_groups, 0);

    let priv0 = Pages::private_level_extra_key(va, 0);
    let priv1 = Pages::private_level_extra_key(va, 1);
    let priv2 = Pages::private_level_extra_key(va, 2);
    let priv3 = Pages::private_level_extra_key(va, 3);
    let genuine_extra = (va, 4usize);
    assert!(Pages::is_private_level_extra_key(priv0));
    assert!(!Pages::is_private_level_extra_key(genuine_extra));

    let mut pages_map: HashMap<usize, Page> = HashMap::new();
    let mut extra_pages: HashMap<(usize, usize), Page> = HashMap::new();
    extra_pages.insert(priv0, Page { tile: (0, 0), users: 1, idle_since: None });
    extra_pages.insert(priv1, Page { tile: (0, 1), users: 1, idle_since: None });
    extra_pages.insert(priv2, Page { tile: (0, 2), users: 1, idle_since: None });
    extra_pages.insert(priv3, Page { tile: (0, 3), users: 1, idle_since: None });
    extra_pages.insert(genuine_extra, Page { tile: (0, 4), users: 1, idle_since: None });

    lv.groups[0].3 = true;
    lv.group_tiles[0].1 = vec![priv0, priv1];
    lv.mark_group_private(0);
    lv.groups[1].3 = true;
    lv.group_tiles[1].1 = vec![priv2, priv3];
    lv.mark_group_private(1);
    lv.groups[2].3 = true;
    lv.group_tiles[2].1 = vec![genuine_extra];

    assert_eq!(lv.private_groups, Levels::group_private_bit(0) | Levels::group_private_bit(1));
    assert!(!lv.has_pending_private_promotion(false));
    assert!(lv.has_pending_private_promotion(true));

    // Before GPU alias arrives, partial `map_levels` stays in private mode without promoting.
    let (use_priv_before, todo_before, _, _) = collect_map_levels_todo(&lv, Some(&[0]), false, 0);
    assert!(use_priv_before);
    assert!(todo_before.is_empty());

    // Once GPU alias arrives (`aliases_gpu = true`), EVEN a partial request `Some(&[0])` schedules
    // EVERY still-private mapped group (0 and 1) for shared promotion and leaves genuine non-private
    // extra Group 2 untouched.
    let (use_priv_alias, todo_alias, _, _) = collect_map_levels_todo(&lv, Some(&[0]), true, 0);
    assert!(!use_priv_alias);
    let promoted_idxs: Vec<usize> = todo_alias.iter().map(|t| t.0).collect();
    assert_eq!(promoted_idxs, vec![0, 1]);
    assert!(todo_alias.iter().all(|t| t.5), "both groups are already mapped and promoted in place");

    // Pool has exactly 2 free tiles: Group 0's shared bind succeeds, Group 1 hits `RefusedBudget`.
    let mut pool = TilePool::new();
    pool.add_heap_at(1, 2, true);
    let out1 = rebind_levels_groups_with_promotion(
        &mut lv,
        &all_new_keys,
        &mut pages_map,
        Some((&mut extra_pages, va)),
        &mut pool,
        4,
        true,
        true,
        now,
        || Err(true), // RefusedBudget when Heap 1 runs dry on Group 1
    );
    assert!(out1.any_refused_budget, "group 1 must hit RefusedBudget");
    assert!(out1.any_failed);
    assert_eq!(out1.pending_maps.len(), 1);
    assert_eq!(out1.pending_maps[0].sub, 0);
    assert_eq!(out1.pending_maps[0].released_extra, vec![priv0, priv1]);
    assert_eq!(lv.group_tiles[0].0, vec![n0, n1]);
    assert!(lv.group_tiles[0].1.is_empty());
    // Group 0 bit cleared; Group 1 bit MUST remain set so retry cannot strand it!
    assert_eq!(lv.private_groups, Levels::group_private_bit(1));
    assert!(lv.has_pending_private_promotion(true));
    assert!(lv.group_tiles[1].0.is_empty());
    assert_eq!(lv.group_tiles[1].1, vec![priv2, priv3]);
    // Genuine non-private extra tile in Group 2 is completely untouched.
    assert_eq!(lv.group_tiles[2].1, vec![genuine_extra]);
    assert_eq!(extra_pages[&genuine_extra].tile, (0, 4));
    assert_eq!(extra_pages[&genuine_extra].users, 1);
    assert_eq!(extra_pages[&genuine_extra].idle_since, None);

    // On a subsequent partial `map_levels` call, ONLY remaining private Group 1 is still scheduled.
    let (use_priv_retry, todo_retry, _, _) = collect_map_levels_todo(&lv, Some(&[0]), true, 0);
    assert!(!use_priv_retry);
    assert_eq!(todo_retry.len(), 1);
    assert_eq!(todo_retry[0].0, 1);
    assert!(todo_retry[0].5);

    // Release Group 0's old private extra keys as `rebind_target_phys` does, open headroom (2 tiles),
    // and retry promotion via `rebind_levels_groups` (which MUST NOT skip Group 1 even though
    // `group_tiles[1].0` is empty!).
    for ek in &out1.pending_maps[0].released_extra {
        extra_pages.remove(ek);
    }
    pool.add_heap_at(2, 2, true);
    let out2 = rebind_levels_groups(
        &mut lv,
        &all_new_keys,
        &mut pages_map,
        &mut pool,
        4,
        true,
        now,
        || Err(true),
    );
    assert!(!out2.any_refused_budget && !out2.any_failed);
    assert_eq!(out2.pending_maps.len(), 1);
    assert_eq!(out2.pending_maps[0].sub, 1);
    assert_eq!(out2.pending_maps[0].released_extra, vec![priv2, priv3]);
    for ek in &out2.pending_maps[0].released_extra {
        extra_pages.remove(ek);
    }

    // Verify BOTH groups now hold shared keys (`private_groups == 0`), genuine non-private extra
    // tiles are preserved untouched, and all 5 mapped tiles remain intact.
    assert_eq!(lv.private_groups, 0);
    assert!(!lv.private_cpu_levels);
    assert!(!lv.has_pending_private_promotion(true));
    assert_eq!(lv.group_tiles[0].0, vec![n0, n1]);
    assert!(lv.group_tiles[0].1.is_empty());
    assert_eq!(lv.group_tiles[1].0, vec![n2, n3]);
    assert!(lv.group_tiles[1].1.is_empty());
    assert_eq!(lv.group_tiles[2].1, vec![genuine_extra]);
    assert_eq!(extra_pages.len(), 1);
    assert_eq!(extra_pages[&genuine_extra].tile, (0, 4));
    assert_eq!(extra_pages[&genuine_extra].users, 1);
    assert_eq!(extra_pages[&genuine_extra].idle_since, None);
    assert_eq!(pages_map.len(), 4);
    assert!(all_new_keys.iter().all(|k| pages_map.get(k).is_some_and(|p| p.users == 1)));
    assert_eq!(lv.mapped_tiles(), 5);
}

#[test]
fn most_detailed_mip_gt_zero_srvs_pinned_against_live_fine_mip_eviction() {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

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
    let tex2d_md0 = mk_tex2d_srv(0, 6);
    let tex2d_md0_all = mk_tex2d_srv(0, u32::MAX);
    let tex2d_md1 = mk_tex2d_srv(1, 5);
    let tex2d_md2 = mk_tex2d_srv(2, 4);
    let tex2d_arr_md1 = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: 1,
                MipLevels: 5,
                FirstArraySlice: 0,
                ArraySize: 2,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    let texcube_md1 = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            TextureCube: D3D12_TEXCUBE_SRV {
                MostDetailedMip: 1,
                MipLevels: 5,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    let tex3d_md1 = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture3D: D3D12_TEX3D_SRV {
                MostDetailedMip: 1,
                MipLevels: 5,
                ResourceMinLODClamp: 0.0,
            },
        },
    };

    // ANY SRV with `MostDetailedMip > 0` MUST fail closed (`false`) so live eviction never
    // advances `MostDetailedMip` / shrinks `MipLevels` and shifts shader-visible mip indices.
    assert!(!srv_can_clamp_to(6, Some(&tex2d_md1), 1));
    assert!(!srv_can_clamp_to(6, Some(&tex2d_md1), 2));
    assert!(!srv_can_clamp_to(6, Some(&tex2d_md2), 1));
    assert!(!srv_can_clamp_to(6, Some(&tex2d_md2), 3));
    assert!(!srv_can_clamp_to(6, Some(&mk_tex2d_srv(1, u32::MAX)), 2));
    assert!(!srv_can_clamp_to(6, Some(&tex2d_arr_md1), 2));
    assert!(!srv_can_clamp_to(6, Some(&texcube_md1), 2));
    assert!(!srv_can_clamp_to(6, Some(&tex3d_md1), 2));

    // `MostDetailedMip == 0` SRVs (and NULL-desc SRVs) remain clampable via `ResourceMinLODClamp`.
    assert!(srv_can_clamp_to(6, Some(&tex2d_md0), 2));
    assert!(srv_can_clamp_to(6, Some(&tex2d_md0_all), 2));
    assert!(srv_can_clamp_to(6, None, 2));

    // End-to-end Phase-1 state machine: presence of a `MostDetailedMip > 0` SRV blocks live
    // eviction without mutating any SRV descriptor or unmapping tiles.
    let mut lv = Levels::new(&[(0, 16), (16, 4), (20, 1)], Some((21, 1)), 22, 6).unwrap();
    for g in &mut lv.groups {
        g.3 = true;
    }
    lv.last_activity_ms = 1_000;

    let fence_val = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let mut sm = LiveEvictStateMachine::new();
    let mut pinned_srvs = [tex2d_md0, tex2d_md1];
    assert_eq!(
        sm.begin_phase1(
            &mut lv,
            false,
            &mut pinned_srvs,
            5_000,
            LIVE_MIP_EVICT_MIN_COLD_MS,
            2,
            CoolingFence::from_test_atomic(fence_val.clone(), 1),
        ),
        None,
        "MostDetailedMip > 0 SRV must block Phase-1 live fine-mip eviction"
    );
    assert_eq!(sm.phase, LiveEvictPhase::Idle);
    assert_eq!(lv.pending_evict_cutoff, 0);
    assert_eq!(lv.refused_min_mip, 0);
    assert_eq!(lv.mapped_tiles(), 22);
    unsafe {
        assert_eq!(pinned_srvs[0].Anonymous.Texture2D.ResourceMinLODClamp, 0.0);
        assert_eq!(pinned_srvs[1].Anonymous.Texture2D.MostDetailedMip, 1);
        assert_eq!(pinned_srvs[1].Anonymous.Texture2D.MipLevels, 5);
        assert_eq!(pinned_srvs[1].Anonymous.Texture2D.ResourceMinLODClamp, 0.0);
    }

    // Texture whose SRVs all have `MostDetailedMip == 0` stays clampable via `ResourceMinLODClamp`
    // without touching `MostDetailedMip` or `MipLevels`.
    let mut clampable_srvs = [tex2d_md0];
    assert_eq!(
        sm.begin_phase1(
            &mut lv,
            false,
            &mut clampable_srvs,
            5_000,
            LIVE_MIP_EVICT_MIN_COLD_MS,
            2,
            CoolingFence::from_test_atomic(fence_val, 1),
        ),
        Some(2)
    );
    unsafe {
        assert_eq!(clampable_srvs[0].Anonymous.Texture2D.MostDetailedMip, 0);
        assert_eq!(clampable_srvs[0].Anonymous.Texture2D.MipLevels, 6);
        assert_eq!(clampable_srvs[0].Anonymous.Texture2D.ResourceMinLODClamp, 2.0);
    }
    // Balance `REFUSED_CLAMP_TEXTURE_COUNT` cleanly on test exit.
    lv.set_refused_min_mip(0);
}

#[test]
fn compaction_handoff_gate_aborts_fail_closed_on_delayed_consumer_before_live_swap() {
    struct TestTurnGate(bool);
    impl CompactionQueueTurnGate for TestTurnGate {
        fn try_with_turns<R>(&mut self, f: impl FnOnce() -> R) -> Option<R> {
            self.0.then(f)
        }
    }

    let gate = CompactionHandoffGate::new();
    let live_tile_before: Tile = (2, 0);
    let mut live_tile = live_tile_before;

    // 1. A consumer actively inside the post-`before_execute` -> pre-`ExecuteCommandLists`
    //    handoff window prevents compaction from even taking a clean snapshot.
    {
        let _active_consumer = gate.begin_consumer_handoff();
        assert!(
            gate.try_snapshot().is_none(),
            "active consumer in submission handoff window must block compaction snapshot"
        );
    }

    // 2. Snapshot taken cleanly while quiescent, then a delayed consumer crosses `before_execute`
    //    AFTER snapshot and BEFORE the live swap: compaction must abort fail-closed without
    //    touching the live tile mapping.
    let snap = gate.try_snapshot().expect("quiescent gate must yield snapshot");
    let _ = gate.note_before_execute();
    let mut swap_ran = false;
    let res = run_compaction_under_handoff_gate_with(
        &gate,
        snap,
        10,
        || 10,
        || false,
        || true,
        TestTurnGate(true),
        || true,
        || {
            swap_ran = true;
            live_tile = (0, 0);
            Some(())
        },
    );
    assert!(res.is_none(), "delayed consumer crossing before_execute after snapshot must abort compaction");
    assert!(!swap_ran);
    assert_eq!(live_tile, live_tile_before);

    // 3. Delayed consumer arrives right inside the queue-turn verification step (after acquiring
    //    queue turns and right before live swap): second epoch re-check must abort fail-closed.
    let snap2 = gate.try_snapshot().expect("quiescent snapshot after consumer");
    let mut swap_ran2 = false;
    let res2 = run_compaction_under_handoff_gate_with(
        &gate,
        snap2,
        10,
        || 10,
        || false,
        || true,
        TestTurnGate(true),
        || {
            // Simulate a consumer entering `before_execute` during queue-idle verification.
            let _ = gate.note_before_execute();
            true
        },
        || {
            swap_ran2 = true;
            live_tile = (0, 1);
            Some(())
        },
    );
    assert!(res2.is_none(), "late before_execute during idle verify must abort before live swap");
    assert!(!swap_ran2);
    assert_eq!(live_tile, live_tile_before);

    // 4. Delayed consumer already past `before_execute` before snapshot that (a) holds a queue
    //    turn, (b) submitted uncompleted GPU work between snapshot and turn lock, (c) has an
    //    active shared-view epoch, (d) registered/changed a queue (`qgen`), or (e) has a held
    //    deferred queue must EVERY ONE abort fail-closed before touching live mappings.
    let snap3 = gate.try_snapshot().expect("quiescent snapshot");
    for (label, qgen, held_q, sv_ok, acq_ok, idle_ok) in [
        ("contested queue turn", 10u64, false, true, false, true),
        ("late GPU submit on active queue", 10, false, true, true, false),
        ("in-flight shared view epoch", 10, false, false, true, true),
        ("new or retiring queue registered", 11, false, true, true, true),
        ("held deferred queue backlog", 10, true, true, true, true),
    ] {
        let mut ran = false;
        let out = run_compaction_under_handoff_gate_with(
            &gate,
            snap3,
            10,
            || qgen,
            || held_q,
            || sv_ok,
            TestTurnGate(acq_ok),
            || idle_ok,
            || {
                ran = true;
                live_tile = (0, 2);
                Some(())
            },
        );
        assert!(out.is_none(), "case `{label}` must abort compaction fail-closed");
        assert!(!ran, "case `{label}` must never execute live swap");
        assert_eq!(live_tile, live_tile_before);
    }

    // 5. Once genuinely quiescent across handoff epoch, queue turns, shared views, and idle check,
    //    compaction commits the live swap cleanly.
    let mut committed = false;
    let ok = run_compaction_under_handoff_gate_with(
        &gate,
        snap3,
        10,
        || 10,
        || false,
        || true,
        TestTurnGate(true),
        || true,
        || {
            committed = true;
            live_tile = (0, 3);
            Some(42u32)
        },
    );
    assert_eq!(ok, Some(42));
    assert!(committed);
    assert_eq!(live_tile, (0, 3));
}

#[test]
fn compaction_post_swap_signal_failure_latches_unordered_and_forces_sync_recovery() {
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let pool_pages = 4u32;

    let gen_before = current_submit_work_gen();
    assert_ne!(gen_before, 0, "clean submit work generation must be nonzero");

    let mut pool = TilePool::with_coarse_reserve(0);
    pool.add_heap_at(0, pool_pages, true);
    pool.add_heap_at(1, pool_pages, true);
    let src_tiles = pool
        .take_batch(pool_pages as usize, Some(0), true, now, pool_pages, || None)
        .unwrap();
    let dst_tiles = pool
        .take_batch(pool_pages as usize, Some(1), true, now, pool_pages, || None)
        .unwrap();

    // Post-swap `pages.fence` `Signal` failure must quarantine both src & dst tiles AND arm the
    // unordered sync recovery latch so `current_submit_work_gen()` immediately drops to `0`
    // (disabling `before_execute_for_upload`'s fast path and blocking further compactions).
    abort_compaction_post_swap_signal_failure(&mut pool, 0, &src_tiles, &dst_tiles);
    assert!(pool.is_compaction_sync_unordered());
    assert!(pool.heap_draining_locked[0]);
    assert_eq!(pool.quarantined_len(), (pool_pages as usize) * 2);
    assert_eq!(
        current_submit_work_gen(),
        0,
        "armed unordered latch must force current_submit_work_gen() == 0"
    );

    // Simulate a title queue that already waited on pre-swap `pages.value == 5`.
    let mut pages_value = 5u64;
    let queue_key = 0xCAFE_0001usize;
    let mut waited: HashMap<usize, u64> = HashMap::new();
    waited.insert(queue_key, pages_value);

    // Recovery attempt 1: both fresh `Signal` and synchronous GPU drain fail -> stays latched
    // unordered, `pages_value` does NOT advance to an unsignaled fence, and `current_submit_work_gen()`
    // remains `0` so no queue can take an unguarded fast path.
    assert_eq!(
        recover_compaction_sync_unordered_with(&mut pool, &mut pages_value, |_| false, || false),
        CompactionSyncRecovery::StillUnordered
    );
    assert!(pool.is_compaction_sync_unordered());
    assert_eq!(pages_value, 5);
    assert_eq!(current_submit_work_gen(), 0);

    // Recovery attempt 2: fresh verified `Signal(6)` succeeds -> `pages_value` advances to `6`,
    // latch clears, `current_submit_work_gen()` resumes nonzero (strictly advanced), and
    // `reserve_page_wait` forces the previously-synced queue to emit a covering `Wait(6)`.
    let mut signaled_val = None;
    assert_eq!(
        recover_compaction_sync_unordered_with(
            &mut pool,
            &mut pages_value,
            |next| {
                signaled_val = Some(next);
                true
            },
            || unreachable!("sync drain is unnecessary once fresh Signal succeeds"),
        ),
        CompactionSyncRecovery::Resignaled(6)
    );
    assert_eq!(signaled_val, Some(6));
    assert_eq!(pages_value, 6);
    assert!(!pool.is_compaction_sync_unordered());
    assert!(
        current_submit_work_gen() > gen_before,
        "recovery must bump SUBMIT_WORK_GEN and restore nonzero fast-path generation"
    );
    assert!(
        reserve_page_wait(&mut waited, queue_key, pages_value),
        "queue that previously waited on 5 must now emit a covering Wait(6) after recovery"
    );
    assert_eq!(waited.get(&queue_key).copied(), Some(6));

    // Recovery path 3: when `pages.fence` `Signal` stays unavailable, synchronous CPU/GPU drain of
    // `pages.queue` proves the switched mapping completed on GPU, clears the latch without bumping
    // `pages_value` to an unsignaled mark, and restores nonzero `current_submit_work_gen()`.
    pool.arm_compaction_sync_unordered();
    assert_eq!(current_submit_work_gen(), 0);
    let mut drain_called = false;
    assert_eq!(
        recover_compaction_sync_unordered_with(
            &mut pool,
            &mut pages_value,
            |_| false,
            || {
                drain_called = true;
                true
            },
        ),
        CompactionSyncRecovery::DrainedSynchronously
    );
    assert!(drain_called);
    assert_eq!(pages_value, 6, "synchronous drain must not advance pages_value without a fence Signal");
    assert!(!pool.is_compaction_sync_unordered());
    assert_ne!(current_submit_work_gen(), 0);

    // Drop safety: dropping a `TilePool` with the latch still armed must decrement the global
    // counter cleanly so teardown/tests can never strand `current_submit_work_gen()` at `0`.
    {
        let mut scoped = TilePool::with_coarse_reserve(0);
        scoped.arm_compaction_sync_unordered();
        assert_eq!(current_submit_work_gen(), 0);
    }
    assert_ne!(
        current_submit_work_gen(),
        0,
        "TilePool::drop must release COMPACTION_SYNC_UNORDERED_COUNT"
    );
}

#[test]
fn post_swap_signal_and_drain_failures_block_all_executes_until_ordered_recovery() {
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let pool_pages = 4u32;

    // Verify the production `VRAM_COMPACTION_HANDOFF_GATE` consumer guard blocks compaction
    // snapshots while a title submission is in the preparation -> Execute handoff window.
    {
        let prod_guard = super::super::super::real::VRAM_COMPACTION_HANDOFF_GATE.begin_consumer_handoff();
        assert!(
            super::super::super::real::VRAM_COMPACTION_HANDOFF_GATE.try_snapshot().is_none(),
            "production consumer handoff guard must block compaction snapshots while held"
        );
        drop(prod_guard);
    }

    let mut pool = TilePool::with_coarse_reserve(0);
    pool.add_heap_at(0, pool_pages, true);
    pool.add_heap_at(1, pool_pages, true);
    let src_tiles = pool
        .take_batch(pool_pages as usize, Some(0), true, now, pool_pages, || None)
        .unwrap();
    let dst_tiles = pool
        .take_batch(pool_pages as usize, Some(1), true, now, pool_pages, || None)
        .unwrap();

    abort_compaction_post_swap_signal_failure(&mut pool, 0, &src_tiles, &dst_tiles);
    assert!(pool.is_compaction_sync_unordered());
    assert_eq!(current_submit_work_gen(), 0);

    let mut pages_value = 9u64;
    let queue_key = 0xBEEF_1001usize;
    let mut waited: HashMap<usize, u64> = HashMap::new();
    waited.insert(queue_key, pages_value);

    // Repeated attempts where both resignal AND private-fence drain fail MUST permit ZERO native
    // Executes under the final submission turn and NEVER fall back to old `pages_value`.
    let mut executes = 0usize;
    let mut wait_calls = 0usize;
    for _ in 0..4 {
        let allowed = verify_pages_ordered_for_submit_with(
            &mut pool,
            &mut pages_value,
            &mut waited,
            queue_key,
            |_| false,
            || false,
            |_| {
                wait_calls += 1;
                true
            },
        );
        if allowed {
            executes += 1;
        }
        assert!(!allowed, "StillUnordered must fail closed and block Execute");
        assert!(pool.is_compaction_sync_unordered());
        assert_eq!(pages_value, 9, "failed recovery must not advance pages_value");
        assert_eq!(waited.get(&queue_key).copied(), Some(9));
    }
    assert_eq!(executes, 0, "zero Executes may proceed while post-swap sync stays unordered");
    assert_eq!(wait_calls, 0, "unordered state must never fall back to waiting on old pages_value");

    // Once resignal succeeds (`pages_value = 10`), if the covering `Wait(10)` FAILS, Execute must
    // STILL be blocked and `waited[queue]` rolled back to `9` so the next attempt re-issues `Wait(10)`.
    let allowed_wait_fail = verify_pages_ordered_for_submit_with(
        &mut pool,
        &mut pages_value,
        &mut waited,
        queue_key,
        |next| next == 10,
        || unreachable!("resignal succeeded"),
        |val| {
            wait_calls += 1;
            assert_eq!(val, 10);
            false
        },
    );
    assert!(!allowed_wait_fail, "failed Wait(10) after resignal must still block Execute");
    assert!(!pool.is_compaction_sync_unordered());
    assert_eq!(pages_value, 10);
    assert_eq!(wait_calls, 1);
    assert_eq!(
        waited.get(&queue_key).copied(),
        Some(9),
        "failed Wait(10) must roll back waited[queue] to prior completed value 9"
    );
    assert_eq!(executes, 0);

    // Next attempt re-issues `Wait(10)` and finally allows Execute once Wait succeeds.
    let allowed_ok = verify_pages_ordered_for_submit_with(
        &mut pool,
        &mut pages_value,
        &mut waited,
        queue_key,
        |_| unreachable!("already recovered"),
        || unreachable!("already recovered"),
        |val| {
            wait_calls += 1;
            assert_eq!(val, 10);
            true
        },
    );
    if allowed_ok {
        executes += 1;
    }
    assert!(allowed_ok);
    assert_eq!(wait_calls, 2);
    assert_eq!(waited.get(&queue_key).copied(), Some(10));
    assert_eq!(executes, 1);

    // Re-arm unordered and verify synchronous private-fence drain path: blocked while drain fails,
    // allowed immediately once synchronous drain proves `pages.queue` finished (without needing a
    // new `Wait` since `waited[queue] == pages_value == 10`).
    pool.arm_compaction_sync_unordered();
    assert!(!verify_pages_ordered_for_submit_with(
        &mut pool,
        &mut pages_value,
        &mut waited,
        queue_key,
        |_| false,
        || false,
        |_| unreachable!("must not wait while StillUnordered"),
    ));
    assert_eq!(executes, 1);

    let allowed_drained = verify_pages_ordered_for_submit_with(
        &mut pool,
        &mut pages_value,
        &mut waited,
        queue_key,
        |_| false,
        || true,
        |_| unreachable!("already waited on 10 and synchronous drain proved switched mapping finished"),
    );
    if allowed_drained {
        executes += 1;
    }
    assert!(allowed_drained);
    assert!(!pool.is_compaction_sync_unordered());
    assert_eq!(pages_value, 10);
    assert_eq!(executes, 2);
}

#[test]
fn failed_page_wait_rolls_back_reservation_and_reissues_same_fence_value() {
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut pool = TilePool::with_coarse_reserve(0);
    let queue_key = 0xBEEF_2002usize;
    let mut waited: HashMap<usize, u64> = HashMap::new();

    // Case 1: Queue had never waited before (`previous = None`); failing `Wait(7)` twice must NOT
    // leave a false reservation in `waited[queue]`, so both attempts issue `Wait(7)` and block
    // Execute until attempt 3 succeeds.
    let mut pages_value = 7u64;
    let mut seen_vals = Vec::new();
    let mut executes = 0usize;
    for attempt in 0..3 {
        let should_succeed = attempt == 2;
        let ok = verify_pages_ordered_for_submit_with(
            &mut pool,
            &mut pages_value,
            &mut waited,
            queue_key,
            |_| unreachable!("pool is clean"),
            || unreachable!("pool is clean"),
            |v| {
                seen_vals.push(v);
                should_succeed
            },
        );
        if ok {
            executes += 1;
        }
        if !should_succeed {
            assert!(!ok, "attempt {attempt}: failed Wait(7) must block Execute");
            assert_eq!(
                waited.get(&queue_key).copied(),
                None,
                "attempt {attempt}: failed Wait(7) must remove uncompleted reservation"
            );
        } else {
            assert!(ok, "attempt 2: succeeded Wait(7) must allow Execute");
            assert_eq!(waited.get(&queue_key).copied(), Some(7));
        }
    }
    assert_eq!(
        seen_vals,
        vec![7, 7, 7],
        "retrying the exact same fence value after Wait failure must re-issue Wait every time"
    );
    assert_eq!(executes, 1);

    // Case 2: Queue already completed `Wait(7)` (`previous = Some(7)`); failing `Wait(12)` twice
    // via `issue_reserved_page_wait_with` must roll back to `Some(7)` both times and re-issue
    // `Wait(12)` on the second and third attempts.
    let mut seen_v12 = Vec::new();
    assert_eq!(
        issue_reserved_page_wait_with(&mut waited, queue_key, 12, |v| {
            seen_v12.push(v);
            false
        }),
        Err(())
    );
    assert_eq!(waited.get(&queue_key).copied(), Some(7));

    assert_eq!(
        issue_reserved_page_wait_with(&mut waited, queue_key, 12, |v| {
            seen_v12.push(v);
            false
        }),
        Err(())
    );
    assert_eq!(waited.get(&queue_key).copied(), Some(7));

    assert_eq!(
        issue_reserved_page_wait_with(&mut waited, queue_key, 12, |v| {
            seen_v12.push(v);
            true
        }),
        Ok(true)
    );
    assert_eq!(waited.get(&queue_key).copied(), Some(12));
    assert_eq!(seen_v12, vec![12, 12, 12]);

    // Once `Wait(12)` has actually succeeded, a follow-up check for `12` is a no-op (`Ok(false)`).
    assert_eq!(
        issue_reserved_page_wait_with(&mut waited, queue_key, 12, |_| {
            unreachable!("already completed Wait(12)")
        }),
        Ok(false)
    );
}

#[test]
fn compaction_handoff_gate_tracks_snapshot_ok_and_busy_counters() {
    let gate = super::super::super::real::CompactionHandoffGate::new();
    assert_eq!(gate.snapshot_counts(), (0, 0));

    // Quiescent snapshots succeed and increment `snapshot_ok`.
    let snap1 = gate.try_snapshot().expect("quiescent snapshot 1");
    let snap2 = gate.try_snapshot().expect("quiescent snapshot 2");
    assert_eq!(snap1, snap2);
    assert_eq!(gate.snapshot_counts(), (2, 0));

    // Active consumer handoff windows block snapshots and increment `snapshot_busy`.
    let g1 = gate.begin_consumer_handoff();
    for _ in 0..3 {
        assert!(gate.try_snapshot().is_none());
    }
    assert_eq!(gate.snapshot_counts(), (2, 3));

    {
        let _g2 = gate.begin_consumer_handoff();
        assert!(gate.try_snapshot().is_none());
        assert_eq!(gate.snapshot_counts(), (2, 4));
    }
    // `g1` is still held -> still busy.
    assert!(gate.try_snapshot().is_none());
    assert_eq!(gate.snapshot_counts(), (2, 5));

    drop(g1);
    let snap3 = gate.try_snapshot().expect("quiescent snapshot after drop");
    assert!(snap3 > snap1);
    assert_eq!(gate.snapshot_counts(), (3, 5));

    // Production gate counters match the `vram/pages.rs` diagnostic accessor and observe busy guards.
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prod = &super::super::super::real::VRAM_COMPACTION_HANDOFF_GATE;
    let (_, busy_before) = compaction_handoff_snapshot_counts();
    {
        let _prod_guard = prod.begin_consumer_handoff();
        assert!(prod.try_snapshot().is_none());
    }
    let (_, busy_after) = compaction_handoff_snapshot_counts();
    assert!(
        busy_after > busy_before,
        "production VRAM compaction handoff gate must count snapshot_busy while consumer guard is held"
    );
}

#[test]
fn live_device_repeated_wait_failures_zero_unordered_uploads_zero_lost_chunks_zero_double_executes() {
    use super::super::super::real::{
        submit_ordered_in_queue_turn_with, SubmitOrderingFailure, SUBMIT_ORDERING_MAX_RETRIES,
    };
    use super::super::super::title_textures::PlannedUploadItem;

    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // -------------------------------------------------------------------------
    // (i) Upload ordering propagation: repeated `Wait` failures in BOTH
    //     `before_execute_for_upload` and final queue-turn validation MUST
    //     produce ZERO unordered upload copies and preserve `consumed_owed_levels`
    //     + retry eligibility.
    // -------------------------------------------------------------------------
    {
        let mut pool = TilePool::with_coarse_reserve(0);
        let mut pages_value = 15u64;
        let mut waited: HashMap<usize, u64> = HashMap::new();
        let queue_key = 0xCAFE_3001usize;

        // (i.a) Persistent `Wait` failure in `before_execute_for_upload`.
        let mut item_plans = vec![(Some(vec![(0, 64)]), Some(0b11u64)), (Some(vec![(0, 128)]), Some(0b100u64))];
        let mut planned = vec![
            PlannedUploadItem {
                title_key: 0x1001,
                real_key: 0x2001,
                planned_rebind_gen: 1,
                consumed_owed_levels: vec![0, 1],
                suppressed_gpu_written: false,
            },
            PlannedUploadItem {
                title_key: 0x1002,
                real_key: 0x2002,
                planned_rebind_gen: 1,
                consumed_owed_levels: vec![2],
                suppressed_gpu_written: false,
            },
        ];
        let mut before_calls = 0usize;
        let mut upload_copies = 0usize;
        let err = PlannedUploadItem::plan_and_converge_upload_batch_with_vram_ordering(
            &mut item_plans,
            &mut planned,
            1,
            |_| {
                before_calls += 1;
                verify_pages_ordered_for_submit_with(
                    &mut pool,
                    &mut pages_value,
                    &mut waited,
                    queue_key,
                    |_| unreachable!("pool is clean"),
                    || unreachable!("pool is clean"),
                    |_| false,
                )
            },
            || 1,
            |_, _| ReboundUploadDelta::Unchanged,
            |_| false,
            |_, cur, _| cur,
            |_, _| {},
            |_| unreachable!("must not reach queue turn while before_execute_for_upload fails"),
            |_| -> Result<usize, String> {
                upload_copies += 1;
                Ok(upload_copies)
            },
        )
        .expect_err("repeated before_execute_for_upload Wait failures must fail closed");
        assert!(err.contains("VRAM tile mapping sync"), "unexpected err: {err}");
        assert_eq!(before_calls, PlannedUploadItem::MAX_VRAM_ORDER_RETRIES + 1);
        assert_eq!(upload_copies, 0, "zero unordered upload copies may execute on before_execute failure");
        assert_eq!(waited.get(&queue_key).copied(), None, "failed Wait must roll back reservation");
        assert_eq!(planned[0].consumed_owed_levels, vec![0, 1], "owed levels must be preserved for retry");
        assert_eq!(planned[1].consumed_owed_levels, vec![2], "owed levels must be preserved for retry");
        assert!(!planned[0].suppressed_gpu_written && !planned[1].suppressed_gpu_written);

        // (i.b) Late queue-turn `Wait(21)` failure between record and queue turn:
        //       fails twice -> zero unordered copies -> succeeds on retry 2 -> executes once!
        let pages_value_cell = std::cell::Cell::new(20u64);
        waited.insert(queue_key, 20);
        let mut turn_waits = Vec::new();
        let mut turn_upload_copies = 0usize;
        let ok = PlannedUploadItem::plan_and_converge_upload_batch_with_vram_ordering(
            &mut item_plans,
            &mut planned,
            1,
            |_| true,
            || 1,
            |_, _| ReboundUploadDelta::Unchanged,
            |_| false,
            |_, cur, _| cur,
            |attempt, _| {
                if attempt == 0 {
                    // Simulate new tile mapping / compaction advancing `pages_value` after record.
                    pages_value_cell.set(21);
                }
            },
            |attempt| {
                let succeed = attempt >= 2;
                let mut pv = pages_value_cell.get();
                let ordered = verify_pages_ordered_for_submit_with(
                    &mut pool,
                    &mut pv,
                    &mut waited,
                    queue_key,
                    |_| unreachable!("pool is clean"),
                    || unreachable!("pool is clean"),
                    |val| {
                        turn_waits.push(val);
                        succeed
                    },
                );
                pages_value_cell.set(pv);
                ordered
            },
            |active| -> Result<usize, String> {
                turn_upload_copies += 1;
                Ok(active.len())
            },
        )
        .expect("transient in-turn Wait failure should succeed once Wait succeeds on retry");
        assert_eq!(ok, Some(2));
        assert_eq!(turn_waits, vec![21, 21, 21]);
        assert_eq!(turn_upload_copies, 1, "upload must execute strictly once after Wait(21) succeeds");
        assert_eq!(pages_value_cell.get(), 21);
        assert_eq!(waited.get(&queue_key).copied(), Some(21));

        // (i.c) Persistent late queue-turn `Wait(22)` failure exceeding bounded retries:
        //       fails closed with ZERO unordered copies and preserved `consumed_owed_levels`.
        pages_value = 22;
        let mut persist_turn_waits = Vec::new();
        let mut persist_copies = 0usize;
        let err_turn = PlannedUploadItem::plan_and_converge_upload_batch_with_vram_ordering(
            &mut item_plans,
            &mut planned,
            1,
            |_| true,
            || 1,
            |_, _| ReboundUploadDelta::Unchanged,
            |_| false,
            |_, cur, _| cur,
            |_, _| {},
            |_| {
                verify_pages_ordered_for_submit_with(
                    &mut pool,
                    &mut pages_value,
                    &mut waited,
                    queue_key,
                    |_| unreachable!("pool is clean"),
                    || unreachable!("pool is clean"),
                    |val| {
                        persist_turn_waits.push(val);
                        false
                    },
                )
            },
            |_| -> Result<usize, String> {
                persist_copies += 1;
                Ok(persist_copies)
            },
        )
        .expect_err("persistent in-turn Wait failure must fail closed");
        assert!(err_turn.contains("VRAM tile mapping sync"), "unexpected err: {err_turn}");
        assert_eq!(persist_turn_waits, vec![22; PlannedUploadItem::MAX_VRAM_ORDER_RETRIES + 1]);
        assert_eq!(persist_copies, 0, "zero unordered upload copies may execute on in-turn Wait failure");
        assert_eq!(waited.get(&queue_key).copied(), Some(21), "failed Wait(22) must roll back to 21");
        assert_eq!(planned[0].consumed_owed_levels, vec![0, 1]);
        assert_eq!(planned[1].consumed_owed_levels, vec![2]);
    }

    // -------------------------------------------------------------------------
    // (ii) & (iii) Live-device multi-chunk submission: repeated `Wait` failures
    //              MUST yield ZERO lost chunks (chunk executes once `Wait`
    //              succeeds on retry, or explicit stop fires after bounded
    //              retries) and ZERO double executes!
    // -------------------------------------------------------------------------
    {
        let queue_key_a = 0xCAFE_4001usize;
        let mut pool = TilePool::with_coarse_reserve(0);
        let mut pages_value = 30u64;
        let mut waited: HashMap<usize, u64> = HashMap::new();
        let mut exec_counts = [0usize; 3];
        let mut chunk1_waits = Vec::new();
        let mut yields = 0usize;
        let mut explicit_stop: Option<SubmitOrderingFailure> = None;

        // Scenario A: Chunk 0 executes once; before chunk 1, `pages_value` advances to 31 and
        // `Wait(31)` fails twice on a live device before succeeding on retry 2 -> all 3 chunks
        // execute strictly once (`[1, 1, 1]`), zero lost chunks, zero double executes.
        for chunk_idx in 0..3usize {
            if chunk_idx == 1 {
                pages_value = 31;
            }
            let res = submit_ordered_in_queue_turn_with(
                queue_key_a,
                SUBMIT_ORDERING_MAX_RETRIES,
                || {
                    verify_pages_ordered_for_submit_with(
                        &mut pool,
                        &mut pages_value,
                        &mut waited,
                        queue_key_a,
                        |_| unreachable!("pool is clean"),
                        || unreachable!("pool is clean"),
                        |val| {
                            if chunk_idx == 1 {
                                chunk1_waits.push(val);
                                chunk1_waits.len() >= 3
                            } else {
                                true
                            }
                        },
                    )
                },
                || true,
                || false, // live device
                || {
                    yields += 1;
                },
                || {
                    exec_counts[chunk_idx] += 1;
                },
            );
            if let Err(kind) = res {
                explicit_stop = Some(kind);
                break;
            }
        }
        assert_eq!(explicit_stop, None);
        assert_eq!(exec_counts, [1, 1, 1], "every chunk must execute strictly once (zero lost, zero double)");
        assert_eq!(chunk1_waits, vec![31, 31, 31]);
        assert_eq!(yields, 2);
        assert_eq!(waited.get(&queue_key_a).copied(), Some(31));
        super::super::super::queue_submit::release(queue_key_a, || 0);
    }

    {
        let queue_key_b = 0xCAFE_4002usize;
        let mut pool = TilePool::with_coarse_reserve(0);
        let mut pages_value = 40u64;
        let mut waited: HashMap<usize, u64> = HashMap::new();
        let mut exec_counts = [0usize; 3];
        let mut chunk1_waits = Vec::new();
        let mut yields = 0usize;
        let mut explicit_stop: Option<SubmitOrderingFailure> = None;

        // Scenario B: Chunk 0 executes once; before chunk 1, `pages_value` advances to 41 and
        // `Wait(41)` fails across ALL bounded retries on a live device -> explicit fail-closed
        // stop fires (`Some(Vram)`), chunk 0 is NOT double-executed, chunk 1 never runs unordered,
        // and chunk 2 never runs out of order.
        for chunk_idx in 0..3usize {
            if chunk_idx == 1 {
                pages_value = 41;
            }
            let res = submit_ordered_in_queue_turn_with(
                queue_key_b,
                SUBMIT_ORDERING_MAX_RETRIES,
                || {
                    verify_pages_ordered_for_submit_with(
                        &mut pool,
                        &mut pages_value,
                        &mut waited,
                        queue_key_b,
                        |_| unreachable!("pool is clean"),
                        || unreachable!("pool is clean"),
                        |val| {
                            if chunk_idx == 1 {
                                chunk1_waits.push(val);
                                false
                            } else {
                                true
                            }
                        },
                    )
                },
                || true,
                || false, // live device
                || {
                    yields += 1;
                },
                || {
                    exec_counts[chunk_idx] += 1;
                },
            );
            if let Err(kind) = res {
                explicit_stop = Some(kind);
                break;
            }
        }
        assert_eq!(
            explicit_stop,
            Some(SubmitOrderingFailure::Vram),
            "persistent live-device Wait failure must fire explicit fail-closed stop after bounded retries"
        );
        assert_eq!(exec_counts, [1, 0, 0], "chunk 0 ran once; unexecuted chunk 1 and later chunk 2 must not run");
        assert_eq!(chunk1_waits, vec![41; SUBMIT_ORDERING_MAX_RETRIES + 1]);
        assert_eq!(yields, SUBMIT_ORDERING_MAX_RETRIES);
        assert_eq!(waited.get(&queue_key_b).copied(), Some(40), "failed Wait(41) must roll back to 40");
        super::super::super::queue_submit::release(queue_key_b, || 0);
    }
}

#[test]
fn trim_levels_policy_skips_compaction_and_phase1_eviction_on_soft_budget_and_caps_budgets() {
    let soft = trim_levels_policy_for_cause(ReclaimCause::SoftBudget);
    assert!(
        !soft.allow_pool_compact,
        "SoftBudget runs inside GuardedTitleSubmission holding VRAM_COMPACTION_HANDOFF_GATE and must skip draining-pool compaction"
    );
    assert!(
        !soft.allow_live_evict_phase1,
        "SoftBudget on the render thread must skip Phase-1 live fine-mip eviction"
    );
    assert_eq!(soft.phase2_max_textures, 4);
    assert_eq!(soft.pass12_max_textures, 8);
    assert!(soft.max_wall <= Duration::from_millis(4));

    for cause in [ReclaimCause::Worker, ReclaimCause::OsTrim] {
        let p = trim_levels_policy_for_cause(cause);
        assert!(p.allow_pool_compact);
        assert!(p.allow_live_evict_phase1);
        assert!(p.phase2_max_textures <= 16);
        assert!(p.pass12_max_textures <= 32);
        assert!(p.max_wall <= Duration::from_millis(4));
    }

    let oom = trim_levels_policy_for_cause(ReclaimCause::Oom);
    assert!(oom.allow_pool_compact);
    assert!(oom.allow_live_evict_phase1);
    assert_eq!(oom.phase2_max_textures, usize::MAX);
    assert_eq!(oom.pass12_max_textures, usize::MAX);

    // Tight per-call refresh / background CPU budgets & cooldown constants.
    assert_eq!(LIVE_MIP_EVICT_MAX_PER_PASS, 8);
    assert_eq!(LIVE_MIP_EVICT_MIN_INTERVAL, Duration::from_millis(500));
    assert!(LIVE_MIP_EVICT_QUIESCE_MAX_WAIT <= Duration::from_millis(4));
    assert_eq!(MAP_LEVELS_POLL_EVICT_MAX_TEXTURES, 4);
    assert!(MAP_LEVELS_POLL_EVICT_MAX_WALL <= Duration::from_millis(2));
    assert_eq!(COMPACT_MAX_HEAPS_PER_PASS, 1);
    assert_eq!(COMPACT_MIN_INTERVAL, Duration::from_millis(500));
    assert!(COMPACT_MAX_WALL_DEFAULT <= Duration::from_millis(4));

    // Phase-1 live fine-mip eviction cooldown gate.
    let t0 = Instant::now();
    assert!(should_run_live_mip_evict(None, t0, LIVE_MIP_EVICT_MIN_INTERVAL));
    assert!(!should_run_live_mip_evict(
        Some(t0),
        t0 + Duration::from_millis(200),
        LIVE_MIP_EVICT_MIN_INTERVAL,
    ));
    assert!(should_run_live_mip_evict(
        Some(t0),
        t0 + LIVE_MIP_EVICT_MIN_INTERVAL,
        LIVE_MIP_EVICT_MIN_INTERVAL,
    ));

    // SoftBudget thread-local RAII scope cleanly brackets inline render-thread reclaim.
    assert!(!in_soft_budget_reclaim());
    {
        let _soft_scope = SoftBudgetReclaimScope::enter(true);
        assert!(in_soft_budget_reclaim());
        {
            let _nested_inactive = SoftBudgetReclaimScope::enter(false);
            assert!(in_soft_budget_reclaim());
        }
        assert!(in_soft_budget_reclaim());
    }
    assert!(!in_soft_budget_reclaim());

    // Zero-texture cap on bounded Phase-2 poll returns immediately without touching queues.
    assert_eq!(unsafe { poll_live_fine_mip_eviction_bounded(None, 0, None) }, (0, 0));
}

#[test]
fn draining_pool_compaction_cooldown_preserves_attempt_interval_on_handoff_busy() {
    let t0 = Instant::now();
    let mut cd = CompactCooldownState::new();
    assert!(cd.is_allowed(t0, COMPACT_MIN_INTERVAL));

    // Busy skip (`COMPACTION_HANDOFF_GATE.try_snapshot() == None`) sets ONLY the short 50 ms
    // backoff without burning the full 500 ms attempt cooldown.
    cd.note_busy(t0, COMPACT_BUSY_BACKOFF);
    assert!(!cd.is_allowed(t0, COMPACT_MIN_INTERVAL));
    assert!(!cd.is_allowed(t0 + Duration::from_millis(49), COMPACT_MIN_INTERVAL));
    assert!(
        cd.is_allowed(t0 + COMPACT_BUSY_BACKOFF, COMPACT_MIN_INTERVAL),
        "handoff-busy deferral must recover after COMPACT_BUSY_BACKOFF without burning 500 ms cooldown"
    );

    // An actual attempt past the handoff gate enforces the full 500 ms COMPACT_MIN_INTERVAL.
    let t1 = t0 + COMPACT_BUSY_BACKOFF;
    cd.note_attempt(t1);
    assert!(!cd.is_allowed(t1 + COMPACT_BUSY_BACKOFF, COMPACT_MIN_INTERVAL));
    assert!(!cd.is_allowed(t1 + Duration::from_millis(499), COMPACT_MIN_INTERVAL));
    assert!(cd.is_allowed(t1 + COMPACT_MIN_INTERVAL, COMPACT_MIN_INTERVAL));

    // A later busy skip after cooldown expiry still recovers in 50 ms without resetting last_attempt.
    let t2 = t1 + COMPACT_MIN_INTERVAL;
    cd.note_busy(t2, COMPACT_BUSY_BACKOFF);
    assert!(!cd.is_allowed(t2 + Duration::from_millis(10), COMPACT_MIN_INTERVAL));
    assert!(cd.is_allowed(t2 + COMPACT_BUSY_BACKOFF, COMPACT_MIN_INTERVAL));
}

#[test]
fn proactive_small_tex_l0_spill_and_raised_soft_l0_cap_burst() {
    use crate::hle::d3d12x::memory_report::Segment;
    use crate::hle::d3d12x::small_tex::{
        parse_l0_spill_mode, should_prefer_l0_heap_proactive, small_tex_l0_trigger_active,
        SmallTexL0SpillMode, SMALL_TEX_PROACTIVE_L0_MARGIN_BYTES, SMALL_TEX_TIGHT_VRAM_BYTES,
    };
    use crate::hle::d3d12x::vram::local_budget;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    // 1. Parser & default-OFF behavior for `UCL_SMALL_TEX_L0_SPILL`.
    assert_eq!(parse_l0_spill_mode(None), SmallTexL0SpillMode::Off);
    assert_eq!(parse_l0_spill_mode(Some("")), SmallTexL0SpillMode::Off);
    assert_eq!(parse_l0_spill_mode(Some("0")), SmallTexL0SpillMode::Off);
    assert_eq!(parse_l0_spill_mode(Some("false")), SmallTexL0SpillMode::Off);
    assert_eq!(parse_l0_spill_mode(Some("off")), SmallTexL0SpillMode::Off);
    assert_eq!(parse_l0_spill_mode(Some("1")), SmallTexL0SpillMode::PressureOrProactive);
    assert_eq!(parse_l0_spill_mode(Some("true")), SmallTexL0SpillMode::PressureOrProactive);
    assert_eq!(parse_l0_spill_mode(Some("ON")), SmallTexL0SpillMode::PressureOrProactive);
    assert_eq!(parse_l0_spill_mode(Some("2")), SmallTexL0SpillMode::AlwaysProactive);
    assert_eq!(parse_l0_spill_mode(Some("proactive")), SmallTexL0SpillMode::AlwaysProactive);
    assert_eq!(parse_l0_spill_mode(Some("ALWAYS")), SmallTexL0SpillMode::AlwaysProactive);

    let cold_2d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let rt_2d = D3D12_RESOURCE_DESC {
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..cold_2d
    };

    // 2. On <= 6 GiB GPUs (e.g. 5,226 MiB local budget), `UCL_SMALL_TEX_L0_SPILL=1` proactively
    //    triggers once `local_usage >= local_budget - 1024 MiB` (4,202 MiB) BEFORE local pressure
    //    saturates, while > 6 GiB GPUs stay quiet until `local_pressure` engages.
    assert_eq!(SMALL_TEX_TIGHT_VRAM_BYTES, 6 * GIB);
    assert_eq!(SMALL_TEX_PROACTIVE_L0_MARGIN_BYTES, 1024 * MIB);
    let budget_6g = 5_226 * MIB;
    let below_proactive = Some(Segment { usage: 4_201 * MIB, budget: budget_6g });
    let at_proactive = Some(Segment { usage: 4_202 * MIB, budget: budget_6g });
    let mid_load = Some(Segment { usage: 4_500 * MIB, budget: budget_6g });

    assert!(!small_tex_l0_trigger_active(SmallTexL0SpillMode::Off, true, Some(6 * GIB), at_proactive));
    assert!(!small_tex_l0_trigger_active(SmallTexL0SpillMode::PressureOrProactive, false, Some(6 * GIB), below_proactive));
    assert!(small_tex_l0_trigger_active(SmallTexL0SpillMode::PressureOrProactive, false, Some(6 * GIB), at_proactive));
    assert!(small_tex_l0_trigger_active(SmallTexL0SpillMode::PressureOrProactive, false, Some(6 * GIB), mid_load));
    assert!(should_prefer_l0_heap_proactive(
        &cold_2d, SmallTexL0SpillMode::PressureOrProactive, false, Some(6 * GIB), at_proactive, true, false, false, false
    ));
    assert!(!should_prefer_l0_heap_proactive(
        &rt_2d, SmallTexL0SpillMode::PressureOrProactive, false, Some(6 * GIB), at_proactive, true, false, false, false
    ));
    assert!(!should_prefer_l0_heap_proactive(
        &cold_2d, SmallTexL0SpillMode::PressureOrProactive, false, Some(6 * GIB), at_proactive, false, false, false, false
    ));

    // On 8 GiB GPU (`> 6 GiB`), proactive threshold does not fire without `local_pressure`.
    let seg_8g = Some(Segment { usage: 6_500 * MIB, budget: 7_200 * MIB });
    assert!(!small_tex_l0_trigger_active(SmallTexL0SpillMode::PressureOrProactive, false, Some(8 * GIB), seg_8g));
    assert!(small_tex_l0_trigger_active(SmallTexL0SpillMode::PressureOrProactive, true, Some(8 * GIB), seg_8g));

    // `UCL_SMALL_TEX_L0_SPILL=2` (`AlwaysProactive`) triggers immediately from startup (0 usage)
    // while still honoring RT/DS/UAV and host/non-local safety guards.
    let startup_seg = Some(Segment { usage: 0, budget: budget_6g });
    assert!(should_prefer_l0_heap_proactive(
        &cold_2d, SmallTexL0SpillMode::AlwaysProactive, false, Some(8 * GIB), startup_seg, true, false, false, false
    ));
    assert!(!should_prefer_l0_heap_proactive(
        &cold_2d, SmallTexL0SpillMode::AlwaysProactive, false, Some(8 * GIB), startup_seg, true, false, false, true
    ));

    // 3. Raised `UCL_LOCAL_SOFT_L0_CAP_MB=1280` and `UCL_LOCAL_SOFT_L0_BURST_MB=512` work with
    //    zero hidden caps clamping them below user-configured values, while defaults stay 512 / 0.
    assert_eq!(local_budget::parse_soft_l0_cap(None), Some(512 * MIB));
    assert_eq!(local_budget::parse_soft_l0_burst(None), 0);
    assert_eq!(local_budget::parse_soft_l0_cap(Some("1280")), Some(1280 * MIB));
    assert_eq!(local_budget::parse_soft_l0_burst(Some("512")), 512 * MIB);
    {
        let _cap_g = local_budget::set_test_soft_l0_cap_bytes(Some(1280 * MIB));
        let _burst_g = local_budget::set_test_soft_l0_burst_bytes(512 * MIB);
        assert_eq!(local_budget::soft_l0_cap_bytes(), Some(1280 * MIB));
        assert_eq!(local_budget::soft_l0_burst_bytes(), 512 * MIB);
    }

    let cfg = local_budget::BudgetConfig {
        local_bytes: None,
        local_os_margin_bytes: Some(256 * MIB),
        local_os_margin_auto: true,
        total_headroom_bytes: Some(512 * MIB),
    };
    let soft_margin = Some(256 * MIB);
    let phys_floor = Some(256 * MIB);
    let commit_floor = Some(4_096 * MIB);
    let healthy_host = Some(local_budget::HostMemoryAvail {
        avail_phys: 1_536 * MIB,
        avail_commit: 11_900 * MIB,
    });
    let under_os = local_budget::MemorySample {
        local_usage: 5_000 * MIB,
        local_os_budget: 5_226 * MIB,
        non_local_usage: 5_256 * MIB,
        non_local_os_budget: 7_395 * MIB,
    };
    let over_os = local_budget::MemorySample {
        local_usage: 5_500 * MIB,
        ..under_os
    };
    let cap_1280 = local_budget::parse_soft_l0_cap(Some("1280"));
    let burst_512 = local_budget::parse_soft_l0_burst(Some("512"));

    // Below OS budget: full 1280 MiB cap applies without hidden 512 MiB clamping (no burst yet).
    assert_eq!(
        local_budget::effective_soft_l0_cap_bytes_with_burst(
            under_os, 16 * MIB, cap_1280, burst_512, healthy_host, phys_floor, commit_floor, true
        ),
        Some(1280 * MIB)
    );
    assert!(local_budget::should_soft_spill_to_l0_with_burst(
        under_os, 0, 16 * MIB, cfg, soft_margin, true, false, false, D3D12_RESOURCE_FLAG_NONE,
        900 * MIB, cap_1280, burst_512, healthy_host, phys_floor, commit_floor, true,
    ));

    // Over OS budget: bursts cleanly to full 1280 + 512 = 1792 MiB with zero hidden clamping.
    assert_eq!(
        local_budget::effective_soft_l0_cap_bytes_with_burst(
            over_os, 16 * MIB, cap_1280, burst_512, healthy_host, phys_floor, commit_floor, true
        ),
        Some((1280 + 512) * MIB)
    );
    assert!(local_budget::should_soft_spill_to_l0_with_burst(
        over_os, 0, 16 * MIB, cfg, soft_margin, true, false, false, D3D12_RESOURCE_FLAG_NONE,
        1_700 * MIB, cap_1280, burst_512, healthy_host, phys_floor, commit_floor, true,
    ));
    assert!(!local_budget::should_soft_spill_to_l0_with_burst(
        over_os, 0, 16 * MIB, cfg, soft_margin, true, false, false, D3D12_RESOURCE_FLAG_NONE,
        1_792 * MIB, cap_1280, burst_512, healthy_host, phys_floor, commit_floor, true,
    ));
}

#[test]
fn target_pool_50pct_slack_compaction_and_single_heap_fit_preference() {
    let now = Instant::now();

    // 1. Policy escalation when `target_slack_over_cap()` is true under `UCL_VRAM_POOL_COMPACT=1`.
    let base_pol = CompactionThresholdPolicy::for_slack_over_cap(false);
    assert_eq!(base_pol.free_num, 3);
    assert_eq!(base_pol.free_den, 4);
    assert_eq!(base_pol.max_live_tiles_per_heap, 64);
    assert_eq!(base_pol.max_heaps_per_pass, 1);
    assert_eq!(base_pol.min_interval, Duration::from_millis(500));

    let slack_pol = CompactionThresholdPolicy::for_slack_over_cap(true);
    assert_eq!(slack_pol.free_num, 1);
    assert_eq!(slack_pol.free_den, 4);
    assert_eq!(slack_pol.max_live_tiles_per_heap, 48);
    assert_eq!(slack_pol.max_heaps_per_pass, 4);
    assert_eq!(slack_pol.min_interval, Duration::from_millis(200));

    // 2. 64-tile (4 MiB) heaps: 25%..74% free heaps are skipped under DEFAULT (75%) and selected
    //    under SLACK_OVER_CAP (25%, <= 48 live tiles/heap).
    let pool_pages = 64u32;
    let mut pool = TilePool::with_coarse_reserve(0);
    for h in 0..6u32 {
        pool.add_heap_at(h, pool_pages, true);
    }
    let take_n = |pool: &mut TilePool, h: usize, n: usize| {
        for _ in 0..n {
            let _ = pool.free_by_heap[h].pop().unwrap();
            pool.free_total -= 1;
        }
    };
    take_n(&mut pool, 0, 50); // Heap 0: 14 free / 50 live (21.875% free -> denser destination)
    take_n(&mut pool, 1, 48); // Heap 1: 16 free / 48 live (25.0% free -> eligible at exact 25%/48 boundary)
    take_n(&mut pool, 2, 49); // Heap 2: 15 free / 49 live (23.4% free -> denser destination, not draining)
    take_n(&mut pool, 3, 24); // Heap 3: 40 free / 24 live (62.5% free -> eligible first, fewest live tiles)
    take_n(&mut pool, 4, 49); // Heap 4: 15 free / 49 live (23.4% free -> denser destination)
    take_n(&mut pool, 5, 49); // Heap 5: 15 free / 49 live (23.4% free -> denser destination; total denser free = 59 >= 48)

    assert!(
        pool.draining_compaction_candidates_with_policy(pool_pages, base_pol).is_empty(),
        "no heap reaches >= 75% free under default compaction policy"
    );
    let slack_cands = pool.draining_compaction_candidates_with_policy(pool_pages, slack_pol);
    assert_eq!(slack_cands.len(), 2, "heaps 3 (24 live) and 1 (48 live) must qualify at >= 25% free");
    assert_eq!(slack_cands[0].heap, 3);
    assert_eq!(slack_cands[0].live_tiles, 24);
    assert_eq!(slack_cands[1].heap, 1);
    assert_eq!(slack_cands[1].live_tiles, 48);

    // 128-tile heap at 50% free has 64 live tiles (> 48 slack cap) -> excluded by 48-tile cap.
    let mut large_pool = TilePool::with_coarse_reserve(0);
    large_pool.add_heap_at(0, 128, true);
    large_pool.add_heap_at(1, 128, true);
    take_n(&mut large_pool, 0, 70); // 58 free (45% free -> denser)
    take_n(&mut large_pool, 1, 64); // 64 free / 64 live (50% free, exceeds 48 live-tile cap)
    assert!(
        large_pool.draining_compaction_candidates_with_policy(128, slack_pol).is_empty(),
        "50%-free heap with 64 live tiles must be rejected by the 48 live-tile slack cap"
    );

    // Monotonic peer consolidation: two 50%-free 64-tile heaps consolidate Heap 1 -> Heap 0
    // with zero oscillation (Heap 0 does not evacuate into Heap 1).
    let mut peer_pool = TilePool::with_coarse_reserve(0);
    peer_pool.add_heap_at(0, pool_pages, true);
    peer_pool.add_heap_at(1, pool_pages, true);
    take_n(&mut peer_pool, 0, 32); // 32 free / 32 live
    take_n(&mut peer_pool, 1, 32); // 32 free / 32 live
    let peer_cands = peer_pool.draining_compaction_candidates_with_policy(pool_pages, slack_pol);
    assert_eq!(peer_cands.len(), 1, "only higher-index peer heap 1 may evacuate into peer heap 0");
    assert_eq!(peer_cands[0].heap, 1);
    let peer_dst = peer_pool
        .take_from_denser_pools_with_policy(32, true, 1, Some(32), pool_pages, slack_pol)
        .expect("peer heap 0 must accept all 32 tiles from peer heap 1");
    assert_eq!(peer_dst.len(), 32);
    assert!(peer_dst.iter().all(|&(h, _)| h == 0));

    // 3. Single-heap fit preference when `UCL_VRAM_POOL_COMPACT=1` and `missing <= pool_pages`:
    //    3 fuller heaps (6 free each = 18 total) + 1 draining heap (50 free); request = 16 tiles.
    let make_split_vs_single_pool = || {
        let mut p = TilePool::with_coarse_reserve(0);
        for h in 0..4u32 {
            p.add_heap_at(h, pool_pages, true);
        }
        take_n(&mut p, 0, 14); // Heap 0: 50 free (single-heap fit for 16)
        take_n(&mut p, 1, 58); // Heap 1: 6 free
        take_n(&mut p, 2, 58); // Heap 2: 6 free
        take_n(&mut p, 3, 58); // Heap 3: 6 free
        p
    };

    // Default OFF (`UCL_VRAM_POOL_COMPACT=0`): packs across fuller heaps 1..=3 (preserves baseline).
    {
        let _off = set_test_vram_pool_compact_enabled(false);
        let mut p = make_split_vs_single_pool();
        let tiles = p
            .take_batch_with_policy(
                16, None, true, now, pool_pages, TilePool::STEADY_PACK_HEAPS,
                PoolBudgetPolicy::Bypass, false, || panic!("existing heaps cover 16"),
            )
            .unwrap();
        assert_eq!(tiles.len(), 16);
        assert!(tiles.iter().all(|&(h, _)| h != 0), "default OFF must preserve multi-heap fuller packing");
    }

    // Opt-in ON (`UCL_VRAM_POOL_COMPACT=1`): prefers single-heap fit (`missing = 16 <= 64`) so
    // the entire `Levels` group lands in ONE heap and passes `group_is_pure_single_heap`.
    {
        let _on = set_test_vram_pool_compact_enabled(true);
        let mut p = make_split_vs_single_pool();
        let tiles = p
            .take_batch_with_policy(
                16, None, true, now, pool_pages, TilePool::PRESSURE_PACK_HEAPS,
                PoolBudgetPolicy::Bypass, false, || panic!("existing single heap fits 16"),
            )
            .unwrap();
        assert_eq!(tiles.len(), 16);
        assert!(
            group_is_pure_single_heap(&tiles, 0),
            "UCL_VRAM_POOL_COMPACT=1 must prefer single-heap fit when missing <= pool_pages"
        );

        // When NO single heap has >= 16 free tiles, falls back cleanly to multi-heap packing
        // without allocating a new heap.
        let mut scattered = TilePool::with_coarse_reserve(0);
        for h in 0..3u32 {
            scattered.add_heap_at(h, pool_pages, true);
            take_n(&mut scattered, h as usize, 58); // 6 free each (18 total, max single = 6 < 16)
        }
        let fallback_tiles = scattered
            .take_batch_with_policy(
                16, None, true, now, pool_pages, TilePool::PRESSURE_PACK_HEAPS,
                PoolBudgetPolicy::Bypass, false, || panic!("must fall back to scattered heaps"),
            )
            .unwrap();
        assert_eq!(fallback_tiles.len(), 16);
    }
}

#[test]
fn live_mip_evict_max_per_pass_scales_over_os_budget_and_keeps_guards_intact() {
    use crate::hle::d3d12x::governor;
    use crate::hle::d3d12x::vram::local_budget::{
        set_test_hard_pressure_level, set_test_hard_reclaim_enabled, HardPressureLevel,
    };

    assert_eq!(LIVE_MIP_EVICT_MAX_PER_PASS, 8);
    assert_eq!(LIVE_MIP_EVICT_OVER_OS_MAX_PER_PASS, 32);
    assert_eq!(live_mip_evict_max_per_pass_for(false), 8);
    assert_eq!(live_mip_evict_max_per_pass_for(true), 32);

    let _hard_on = set_test_hard_reclaim_enabled(true);
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::None);
        assert!(!live_mip_evict_local_over_os_budget());
        assert_eq!(live_mip_evict_max_per_pass_for(live_mip_evict_local_over_os_budget()), 8);
    }
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::TotalNearOsBudget);
        assert!(!live_mip_evict_local_over_os_budget());
        assert_eq!(live_mip_evict_max_per_pass_for(live_mip_evict_local_over_os_budget()), 8);
    }
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::LocalOverOsBudget);
        assert!(live_mip_evict_local_over_os_budget());
        assert_eq!(live_mip_evict_max_per_pass_for(live_mip_evict_local_over_os_budget()), 32);
    }
    {
        let _lvl = set_test_hard_pressure_level(HardPressureLevel::Both);
        assert!(live_mip_evict_local_over_os_budget());
        assert_eq!(live_mip_evict_max_per_pass_for(live_mip_evict_local_over_os_budget()), 32);
    }

    // All `< 512x512` and `mips - 3` safety guards remain 100% intact while `over_os_budget == true`.
    assert_eq!(
        pressure_clamp_for_dims(256, 256, None, governor::Level::Critical, true, false, true),
        0,
        "< 512x512 textures must never be clamped even when local > os_budget"
    );
    let mut lv = Levels::new(&[(0, 16), (16, 4), (20, 1)], Some((21, 1)), 22, 6).unwrap();
    for g in &mut lv.groups {
        g.3 = true;
    }
    lv.min_srv_mip = Some(0);
    lv.last_activity_ms = 1_000;
    // Even if asked for clamp_depth = 6, `live_evict_target_cutoff` caps strictly at `mips - 3 = 3`.
    let cutoff = live_evict_target_cutoff(&lv, false, 5_000, LIVE_MIP_EVICT_MIN_COLD_MS, 6);
    assert_eq!(cutoff, Some(3), "mips - 3 coarsest floor must remain intact");

    // `run_present_drain_live_mip_evict` is an immediate no-op when `UCL_LIVE_MIP_EVICT` is OFF.
    {
        let _off = set_test_live_mip_evict_enabled(false);
        run_present_drain_live_mip_evict();
    }
}

#[test]
fn draining_pool_compaction_step2_rejection_skips_heap_without_hol_starvation() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let base_2d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 512,
        Height: 512,
        DepthOrArraySize: 1,
        MipLevels: 10,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    assert!(is_compaction_shadow_desc_eligible(&base_2d, 10));
    assert!(is_compaction_shadow_desc_eligible(&base_2d, 6));

    // Cubemap/array textures, MSAA, zero mips, out-of-range mip ends, and 3D textures reject.
    let mut array_tex = base_2d;
    array_tex.DepthOrArraySize = 6;
    assert!(!is_compaction_shadow_desc_eligible(&array_tex, 6));

    let mut msaa = base_2d;
    msaa.SampleDesc.Count = 4;
    assert!(!is_compaction_shadow_desc_eligible(&msaa, 6));

    let mut zero_mips = base_2d;
    zero_mips.MipLevels = 0;
    assert!(!is_compaction_shadow_desc_eligible(&zero_mips, 1));

    assert!(!is_compaction_shadow_desc_eligible(&base_2d, 11));

    let mut tex3d = base_2d;
    tex3d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    assert!(!is_compaction_shadow_desc_eligible(&tex3d, 6));

    // Candidate selection skips rejected heaps instead of halting the pass (no HOL starvation).
    let candidates = [
        DrainingHeapCandidate { heap: 7, evictable: true, capacity: 64, free_tiles: 48, live_tiles: 16 },
        DrainingHeapCandidate { heap: 3, evictable: true, capacity: 64, free_tiles: 40, live_tiles: 24 },
        DrainingHeapCandidate { heap: 9, evictable: true, capacity: 64, free_tiles: 24, live_tiles: 40 },
    ];
    let mut skipped = std::collections::HashSet::new();

    let (first, tail1) = select_next_unskipped_compaction_candidate(&candidates, &skipped)
        .expect("first candidate must be selected");
    assert_eq!(first.heap, 7);
    assert_eq!(tail1.len(), 2);

    // Reject heap 7 in Step 2 -> next lookup from full list advances to heap 3.
    skipped.insert(7);
    let (second, tail2) = select_next_unskipped_compaction_candidate(&candidates, &skipped)
        .expect("must skip rejected heap 7 and advance to heap 3");
    assert_eq!(second.heap, 3);
    assert_eq!(tail2.len(), 1);

    // Reject heap 3 as well -> advances to heap 9.
    skipped.insert(3);
    let (third, tail3) = select_next_unskipped_compaction_candidate(&candidates, &skipped)
        .expect("must skip rejected heaps 7 and 3 and advance to heap 9");
    assert_eq!(third.heap, 9);
    assert!(tail3.is_empty());

    // Reject all -> cleanly returns None.
    skipped.insert(9);
    assert!(select_next_unskipped_compaction_candidate(&candidates, &skipped).is_none());
}

#[test]
fn shared_levels_alias_probe_is_redundant_even_on_partial_promotions() {
    // All three groups can be missing, shared, or still private. The last
    // group contains the packed mip tail. Retain the real tile keys in the
    // planner so a budget refusal halfway through promotion is covered.
    let va = 0x3000_0000usize;
    for pattern in 0..27 {
        let mut lv = Levels::new(&[(0, 2), (2, 2)], Some((4, 1)), 5, 4).unwrap();
        lv.private_cpu_levels = false;
        let mut state = pattern;
        for k in 0..3 {
            let mode = state % 3;
            state /= 3;
            if mode == 0 {
                continue;
            }
            lv.groups[k].3 = true;
            let (_, first, count, _) = lv.groups[k];
            for i in first..first + count {
                if mode == 2 {
                    lv.group_tiles[k].1.push(Pages::private_level_extra_key(va, i as usize));
                } else if i < 4 {
                    lv.group_tiles[k].0.push(va + i as usize * PAGE);
                } else {
                    lv.group_tiles[k].1.push((va, i as usize));
                }
            }
            if mode == 2 {
                lv.mark_group_private(k);
            }
        }
        for request in [
            None,
            Some(&[][..]),
            Some(&[0][..]),
            Some(&[3, 2, 3][..]),
            Some(&[0, 1, 2, 3][..]),
        ] {
            for cutoff in 0..=4 {
                let without = collect_map_levels_todo(&lv, request, false, cutoff);
                let with = collect_map_levels_todo(&lv, request, true, cutoff);
                assert_eq!(without, with, "pattern={pattern}, request={request:?}, cutoff={cutoff}");
                assert!(!without.0);
                assert_eq!(
                    lv.has_pending_private_promotion(false),
                    lv.has_pending_private_promotion(true)
                );
                for k in 0..3 {
                    if lv.group_needs_private_promotion_when(k, true) {
                        assert!(without.1.iter().any(|entry| entry.0 == k && entry.5));
                    }
                }
            }
        }
    }
}

#[test]
fn private_levels_alias_probe_still_matters_before_and_after_first_binding() {
    let mut lv = Levels::new(&[(0, 2), (2, 2)], Some((4, 1)), 5, 4).unwrap();
    let request = Some(&[3u32][..]);
    let first = collect_map_levels_todo(&lv, request, false, 0);
    let alias = collect_map_levels_todo(&lv, request, true, 0);
    assert!(first.0 && !alias.0);
    assert_eq!(first.1, alias.1);
    lv.groups[0].3 = true;
    lv.group_tiles[0].1.push(Pages::private_level_extra_key(0x3000_0000, 0));
    lv.group_tiles[0].1.push(Pages::private_level_extra_key(0x3000_0000, 1));
    lv.mark_group_private(0);
    let before = collect_map_levels_todo(&lv, request, false, 0);
    let after = collect_map_levels_todo(&lv, request, true, 0);
    assert_eq!(before.1.len(), 1);
    assert_eq!(after.1.len(), 2);
    assert!(after.1[0].0 == 0 && after.1[0].5);
    assert!(after.1[1].0 == 2 && !after.1[1].5);
}

/// The live mip eviction alone (no residency budget, as on the console) keeps lazy textures' SRVs
/// tracked: a dropped slot makes the texture untracked for good, and it never gives levels back.
#[test]
fn live_mip_eviction_alone_keeps_lazy_srvs_tracked() {
    assert!(lazy_srvs_stay_tracked_for(true, false, true));
    assert!(lazy_srvs_stay_tracked_for(true, true, false));
    assert!(!lazy_srvs_stay_tracked_for(true, false, false));
    assert!(!lazy_srvs_stay_tracked_for(false, true, true));
}

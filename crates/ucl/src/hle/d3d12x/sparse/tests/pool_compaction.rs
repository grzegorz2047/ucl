use super::*;

static POOL_COMPACTION_TEST_LOCK: Mutex<()> = Mutex::new(());

struct SparseCompactTestGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    prev_compact: Option<bool>,
    prev_l0: Option<bool>,
    prev_cold: Option<u64>,
    prev_allow_l0_heap: bool,
}

impl SparseCompactTestGuard {
    fn new(compact: Option<bool>, l0: Option<bool>, cold: Option<u64>, allow_l0_heap: bool) -> Self {
        let _lock = POOL_COMPACTION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_compact = TEST_SPARSE_COMPACT_OVERRIDE.with(|c| c.replace(compact));
        let prev_l0 = TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.replace(l0));
        let prev_cold = TEST_SPARSE_COLD_SUBMITS_OVERRIDE.with(|c| c.replace(cold));
        let prev_allow_l0_heap = TEST_ALLOW_L0_MIGRATE_HEAP.with(|c| c.replace(allow_l0_heap));
        Self { _lock, prev_compact, prev_l0, prev_cold, prev_allow_l0_heap }
    }
}

impl Drop for SparseCompactTestGuard {
    fn drop(&mut self) {
        TEST_SPARSE_COMPACT_OVERRIDE.with(|c| c.set(self.prev_compact));
        TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.set(self.prev_l0));
        TEST_SPARSE_COLD_SUBMITS_OVERRIDE.with(|c| c.set(self.prev_cold));
        TEST_ALLOW_L0_MIGRATE_HEAP.with(|c| c.set(self.prev_allow_l0_heap));
    }
}

fn make_armed_tile(va: usize, src_tile: (u32, u32), last_used_submit: u64, gpu_written: bool) -> ArmedMigrationTile {
    ArmedMigrationTile {
        va,
        src_tile,
        sent_rev: 7,
        gen: 0,
        holes: 0,
        last_used_submit,
        gpu_written,
        to_l0: false,
    }
}

#[test]
fn sparse_compaction_env_parsers() {
    // Opt-in default-off: unset, empty, or falsy env must stay disabled (never inherit VRAM compact).
    assert!(!parse_sparse_compact_enabled(None));
    assert!(!parse_sparse_compact_enabled(Some("")));
    assert!(!parse_sparse_compact_enabled(Some("0")));
    assert!(!parse_sparse_compact_enabled(Some("false")));
    assert!(!parse_sparse_compact_enabled(Some("off")));
    assert!(!parse_sparse_compact_enabled(Some("bogus")));
    assert!(parse_sparse_compact_enabled(Some("1")));
    assert!(parse_sparse_compact_enabled(Some("true")));
    assert!(parse_sparse_compact_enabled(Some("ON")));

    assert_eq!(parse_sparse_drain_free_pct(None), SPARSE_DRAIN_FREE_PCT_DEFAULT);
    assert_eq!(parse_sparse_drain_free_pct(Some("0")), SPARSE_DRAIN_FREE_PCT_DEFAULT);
    assert_eq!(parse_sparse_drain_free_pct(Some("bogus")), SPARSE_DRAIN_FREE_PCT_DEFAULT);
    assert_eq!(parse_sparse_drain_free_pct(Some("80")), 80);
    assert_eq!(parse_sparse_drain_free_pct(Some("150")), 99);

    assert!(!parse_sparse_l0_migrate_enabled(None));
    assert!(!parse_sparse_l0_migrate_enabled(Some("")));
    assert!(!parse_sparse_l0_migrate_enabled(Some("0")));
    assert!(!parse_sparse_l0_migrate_enabled(Some("false")));
    assert!(!parse_sparse_l0_migrate_enabled(Some("off")));
    assert!(parse_sparse_l0_migrate_enabled(Some("1")));
    assert!(parse_sparse_l0_migrate_enabled(Some("true")));
    assert!(parse_sparse_l0_migrate_enabled(Some("on")));

    assert_eq!(parse_sparse_migrate_cold_submits(None), SPARSE_MIGRATE_COLD_SUBMITS_DEFAULT);
    assert_eq!(parse_sparse_migrate_cold_submits(Some("0")), 0);
    assert_eq!(parse_sparse_migrate_cold_submits(Some("64")), 64);
    assert_eq!(parse_sparse_migrate_cold_submits(Some("nope")), SPARSE_MIGRATE_COLD_SUBMITS_DEFAULT);
}

#[test]
fn draining_pool_candidate_and_cold_tile_eligibility() {
    // 75% of 64 tiles = 48 free tiles (16 live tiles remaining).
    assert!(is_pool_draining_candidate(48, 0, 16, 75));
    assert!(is_pool_draining_candidate(63, 0, 1, 75));
    assert!(!is_pool_draining_candidate(47, 0, 17, 75), "below 75% free must not drain");
    assert!(!is_pool_draining_candidate(64, 0, 0, 75), "already-empty pool has nothing to move");
    assert!(!is_pool_draining_candidate(56, 1, 7, 75), "unmovable tile blocks whole-pool drain");

    assert!(!is_tile_cold_for_l0_migration(true, 0, 1000, 32), "gpu-written tiles must never migrate to L0");
    assert!(!is_tile_cold_for_l0_migration(false, 100, 131, 32), "tile younger than cold submit age stays in L1");
    assert!(is_tile_cold_for_l0_migration(false, 100, 132, 32), "untouched non-gpu-written tile at threshold is cold");
}

#[test]
fn pool_planner_drains_fragmented_l1_and_migrates_cold_pools_without_collisions() {
    // Pool 0: 54 live warm, 10 free (partial destination, < 75% free).
    // Pool 1: 4 live warm, 60 free (93.75% free draining candidate).
    // Pool 2: 0 live, 64 free (already empty — must NEVER be chosen as destination or source).
    // Pool 3: 5 live warm + 1 unmovable, 58 free (blocked by unmovable tile).
    let pool0 = PoolCandidateSummary {
        heap: 0,
        free_tiles: 10,
        unmovable_tiles: 0,
        cold_tiles: Vec::new(),
        warm_tiles: (0..54).map(|i| make_armed_tile(0x1000_0000 + i * TILE, (0, i as u32), 100, false)).collect(),
    };
    let pool1 = PoolCandidateSummary {
        heap: 1,
        free_tiles: 60,
        unmovable_tiles: 0,
        cold_tiles: Vec::new(),
        warm_tiles: (0..4).map(|i| make_armed_tile(0x2000_0000 + i * TILE, (1, i as u32), 100, false)).collect(),
    };
    let pool2 = PoolCandidateSummary {
        heap: 2,
        free_tiles: 64,
        unmovable_tiles: 0,
        cold_tiles: Vec::new(),
        warm_tiles: Vec::new(),
    };
    let pool3 = PoolCandidateSummary {
        heap: 3,
        free_tiles: 58,
        unmovable_tiles: 1,
        cold_tiles: Vec::new(),
        warm_tiles: (0..5).map(|i| make_armed_tile(0x3000_0000 + i * TILE, (3, i as u32), 100, false)).collect(),
    };

    // Pass A alone: drains Pool 1 into Pool 0; skips Pool 2 (empty) and Pool 3 (unmovable).
    let plans = select_pool_compaction_and_migration_plans(
        &[pool0.clone(), pool1.clone(), pool2.clone(), pool3.clone()],
        true,
        75,
        false,
        64,
        0,
    );
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].src_heap, 1);
    assert_eq!(plans[0].armed_free_tiles, 60);
    assert_eq!(plans[0].tiles.len(), 4);
    assert!(plans[0].tiles.iter().all(|t| !t.to_l0));

    // Insufficient partial L1 destination capacity: must NOT half-drain or spill into empty Pool 2.
    let mut tight_pool0 = pool0.clone();
    tight_pool0.free_tiles = 3;
    let plans_tight = select_pool_compaction_and_migration_plans(
        &[tight_pool0, pool1.clone(), pool2.clone()],
        true,
        75,
        false,
        64,
        0,
    );
    assert!(plans_tight.is_empty(), "must refuse draining when partial L1 destinations lack room");

    // Pass A + Pass B: also migrates pure-cold Pool 4 (20 cold tiles, 44 free) and hybrid Pool 5
    // (10 cold + 3 warm tiles, 51 free) without colliding with chosen destinations.
    let pool4 = PoolCandidateSummary {
        heap: 4,
        free_tiles: 44,
        unmovable_tiles: 0,
        cold_tiles: (0..20).map(|i| make_armed_tile(0x4000_0000 + i * TILE, (4, i as u32), 1, false)).collect(),
        warm_tiles: Vec::new(),
    };
    let pool5 = PoolCandidateSummary {
        heap: 5,
        free_tiles: 51,
        unmovable_tiles: 0,
        cold_tiles: (0..10).map(|i| make_armed_tile(0x5000_0000 + i * TILE, (5, i as u32), 1, false)).collect(),
        warm_tiles: (0..3).map(|i| make_armed_tile(0x5100_0000 + i * TILE, (5, (10 + i) as u32), 100, false)).collect(),
    };
    let plans_both = select_pool_compaction_and_migration_plans(
        &[pool0, pool1, pool2, pool3, pool4, pool5],
        true,
        75,
        true,
        64,
        64,
    );
    let src_heaps: Vec<u32> = plans_both.iter().map(|p| p.src_heap).collect();
    assert!(src_heaps.contains(&1), "draining warm Pool 1 selected");
    assert!(src_heaps.contains(&4), "pure-cold Pool 4 selected for L1->L0");
    assert!(src_heaps.contains(&5), "hybrid Pool 5 selected");
    assert!(!src_heaps.contains(&0), "destination Pool 0 must never be selected as a source");
    assert!(!src_heaps.contains(&2), "already-empty Pool 2 must never be selected");
    assert!(!src_heaps.contains(&3), "unmovable Pool 3 must never be selected");

    let p4 = plans_both.iter().find(|p| p.src_heap == 4).unwrap();
    assert_eq!(p4.tiles.len(), 20);
    assert!(p4.tiles.iter().all(|t| t.to_l0), "all cold tiles of Pool 4 target L0");

    let p5 = plans_both.iter().find(|p| p.src_heap == 5).unwrap();
    assert_eq!(p5.tiles.iter().filter(|t| t.to_l0).count(), 10);
    assert_eq!(p5.tiles.iter().filter(|t| !t.to_l0).count(), 3);
}

#[test]
fn validate_armed_tile_unchanged_fails_closed_on_any_mutation() {
    let armed = ArmedMigrationTile {
        va: 0x1000_0000,
        src_tile: (2, 5),
        sent_rev: 42,
        gen: 3,
        holes: 0x00F0,
        last_used_submit: 12,
        gpu_written: false,
        to_l0: true,
    };
    let exact = Some(((2, 5), 42, 3, 0x00F0, 12, false));
    assert!(validate_armed_tile_unchanged(&armed, exact, false));
    assert!(!validate_armed_tile_unchanged(&armed, exact, true), "blocked VA must abort");
    assert!(!validate_armed_tile_unchanged(&armed, None, false), "unmapped VA must abort");
    assert!(!validate_armed_tile_unchanged(&armed, Some(((2, 6), 42, 3, 0x00F0, 12, false)), false));
    assert!(!validate_armed_tile_unchanged(&armed, Some(((2, 5), 43, 3, 0x00F0, 12, false)), false));
    assert!(!validate_armed_tile_unchanged(&armed, Some(((2, 5), 42, 4, 0x00F0, 12, false)), false));
    assert!(!validate_armed_tile_unchanged(&armed, Some(((2, 5), 42, 3, 0x0000, 12, false)), false));
    assert!(!validate_armed_tile_unchanged(&armed, Some(((2, 5), 42, 3, 0x00F0, 13, false)), false));
    assert!(!validate_armed_tile_unchanged(&armed, Some(((2, 5), 42, 3, 0x00F0, 12, true)), false));

    let mut armed_gpu_to_l0 = armed;
    armed_gpu_to_l0.gpu_written = true;
    assert!(
        !validate_armed_tile_unchanged(&armed_gpu_to_l0, Some(((2, 5), 42, 3, 0x00F0, 12, true)), false),
        "gpu-written tile must never commit to L0"
    );

    let mut armed_gpu_to_l1 = armed_gpu_to_l0;
    armed_gpu_to_l1.to_l0 = false;
    assert!(
        validate_armed_tile_unchanged(&armed_gpu_to_l1, Some(((2, 5), 42, 3, 0x00F0, 12, true)), false),
        "gpu-written tile stays eligible for L1->L1 compaction when unchanged"
    );
}

#[test]
fn gpu_draining_l1_pool_compaction_preserves_bytes_and_retires_empty_l1_pool() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let _guard = SparseCompactTestGuard::new(Some(true), Some(false), None, false);
        let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
            active: Vec::new(),
            retiring: Vec::new(),
        });
        let (base, mut s) = test_state_with_reserved(POOL_TILES as usize * 2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        // Allocate 66 tiles: 64 fill Pool 0, 2 spill into Pool 1 (62/64 = 96.8% free).
        s.ensure_mapped(base, (POOL_TILES as usize + 2) * TILE, |_| (0, 0));
        s.flush_pending();
        s.fill.clear();
        s.to_zero.clear();
        s.wait_for(s.value);

        let va_a = base + (POOL_TILES as usize) * TILE;
        let va_b = base + (POOL_TILES as usize + 1) * TILE;
        let src_pool = s.mapped[&va_a].pool.0;
        let dst_pool = s.mapped[&base].pool.0;
        assert_ne!(src_pool, dst_pool);
        assert_eq!(s.mapped[&va_b].pool.0, src_pool);

        // Free 4 tiles from Pool 0 so it becomes a partial L1 destination with room for Pool 1's 2 tiles.
        s.decommit_range(base, 4 * TILE);
        assert!(s.flush_parked_for(&[], &[], false));
        settle_quarantined(&mut s);
        s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);
        assert_eq!(s.free.heap_len(dst_pool as usize), 4);
        assert_eq!(s.free.heap_len(src_pool as usize), POOL_TILES as usize - 2);

        // Write distinct GPU patterns into both Pool 1 tiles and stamp metadata to verify preservation.
        let res = s.windows[0].1.clone();
        write_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64, 0xCAFE_1111);
        write_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE + TILE - 4) as u64, 0xCAFE_2222);
        write_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64, 0xBEEF_3333);
        let expected_rev = s.mapped[&va_a].sent_rev;
        if let Some(e) = s.mapped.get_mut(&va_a) {
            e.holes = 0x0008;
            e.gpu_written = true;
        }

        let done = super::super::super::real::fence_completed(&s.fence);
        let empty_dirty = FxHashSet::default();
        let out = s.compact_and_migrate_pools_with(
            None,
            &empty_dirty,
            done,
            true,
            false,
            SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
            true,
            State::completion_snapshot_try,
        );
        assert_eq!(out, CompactionOutcome { compacted_l1: 2, migrated_l0: 0, unordered: false });
        assert_eq!(s.free.pools_drained, 1);
        assert_eq!(s.free.compacted_l1_tiles, 2);
        assert_eq!(s.free.migration_immediate_tiles, 2);
        assert_eq!(s.free.migration_parked_plans, 0);
        assert_eq!(s.free.migration_parked_committed_tiles, 0);
        assert_eq!(s.free.migration_aborted_tiles, 0);
        assert_eq!(s.mapped[&va_a].pool.0, dst_pool);
        assert_eq!(s.mapped[&va_b].pool.0, dst_pool);
        assert_eq!(s.mapped[&va_a].sent_rev, expected_rev);
        assert_eq!(s.mapped[&va_a].holes, 0x0008);
        assert!(s.mapped[&va_a].gpu_written);

        // Verify bit-identical GPU bytes after CopyBufferRegion + UpdateTileMappings.
        s.wait_for(s.value);
        assert_eq!(read_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64), 0xCAFE_1111);
        assert_eq!(read_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE + TILE - 4) as u64), 0xCAFE_2222);
        assert_eq!(read_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64), 0xBEEF_3333);

        // Old source tiles must be quarantined, drain cleanly to cooling/free, and retire Pool 1.
        settle_quarantined(&mut s);
        s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);
        assert_eq!(s.free.heap_len(src_pool as usize), POOL_TILES as usize);
        let retired_now = s.retire_all_free_heaps_now(std::time::Instant::now());
        assert_eq!(retired_now, 1);
        assert!(s.pools[src_pool as usize].is_none(), "drained L1 pool must retire back to OS");
        assert_eq!(s.retired.len(), 1);
        assert!(s.free.retired_l0.is_empty());

        finish_queues(&s);
    }
}

#[test]
fn gpu_compaction_aborts_fail_closed_on_concurrent_write_between_arm_and_commit() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let _guard = SparseCompactTestGuard::new(Some(true), Some(false), None, false);
        let (base, mut s) = test_state_with_reserved(POOL_TILES as usize * 2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        s.ensure_mapped(base, (POOL_TILES as usize + 2) * TILE, |_| (0, 0));
        s.flush_pending();
        s.fill.clear();
        s.to_zero.clear();
        s.wait_for(s.value);

        let va_a = base + (POOL_TILES as usize) * TILE;
        let va_b = base + (POOL_TILES as usize + 1) * TILE;
        let orig_a = s.mapped[&va_a].pool;
        let orig_b = s.mapped[&va_b].pool;

        s.decommit_range(base, 4 * TILE);
        assert!(s.flush_parked_for(&[], &[], false));
        {
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            settle_quarantined(&mut s);
        }
        s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);

        let res = s.windows[0].1.clone();
        write_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64, 0x1357_9BDF);

        // Phase 1: arm behind an unsignaled fence so migration parks without stalling.
        let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker fence");
        let _unblock = SignalOnDrop(blocker.clone(), 1);
        let done = super::super::super::real::fence_completed(&s.fence);
        let empty_dirty = FxHashSet::default();
        let out1 = s.compact_and_migrate_pools_with(
            None,
            &empty_dirty,
            done,
            true,
            false,
            SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
            true,
            || super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: vec![(blocker.clone(), 1)],
            },
        );
        assert_eq!(out1, CompactionOutcome::default());
        assert!(s.free.has_pending_migration(), "must park pending migration while prior work runs");
        assert_eq!(s.free.migration_parked_plans, 1);

        // Concurrent write hits va_a while parked.
        if let Some(e) = s.mapped.get_mut(&va_a) {
            e.bump_sent_rev();
            e.last_used_submit = s.diag.submits + 1;
        }

        // Complete the Phase-1 checkpoint and invoke Phase 2: whole pool must abort fail-closed.
        blocker.Signal(1).expect("signal blocker");
        let out2 = s.compact_and_migrate_pools_with(
            None,
            &empty_dirty,
            done,
            true,
            false,
            SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
            false,
            || super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            },
        );
        assert_eq!(out2, CompactionOutcome::default());
        assert!(!s.free.has_pending_migration());
        assert!(s.free.migration_aborted_tiles >= 2);
        assert_eq!(s.free.migration_parked_committed_tiles, 0);
        assert_eq!(s.free.migration_immediate_tiles, 0);
        assert_eq!(s.free.pools_drained, 0);
        assert_eq!(s.mapped[&va_a].pool, orig_a, "aborted tile must keep original pool mapping");
        assert_eq!(s.mapped[&va_b].pool, orig_b, "sibling tile in aborted pool must stay untouched");
        assert_eq!(read_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64), 0x1357_9BDF);

        finish_queues(&s);
    }
}

#[test]
fn gpu_lossless_cold_l1_to_l0_migration_preserves_bytes_and_accounts_l0_cleanly() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let _guard = SparseCompactTestGuard::new(Some(false), Some(true), Some(10), true);
        let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
            active: Vec::new(),
            retiring: Vec::new(),
        });
        let (base, mut s) = test_state_with_reserved(POOL_TILES as usize);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        // Map 4 tiles in Pool 0 (L1), write distinct GPU patterns, and age them past cold_age = 10.
        s.ensure_mapped(base, 4 * TILE, |_| (0, 0));
        s.flush_pending();
        s.fill.clear();
        s.to_zero.clear();
        s.wait_for(s.value);
        let l1_pool = s.mapped[&base].pool.0;
        assert!(s.free.is_l1(l1_pool as usize));

        let res = s.windows[0].1.clone();
        for i in 0..4usize {
            write_global_res_u32(&mut s, &res, (i * TILE) as u64, 0xA000_0000 + i as u32);
        }
        s.diag.submits = 20;

        let done = super::super::super::real::fence_completed(&s.fence);
        let empty_dirty = FxHashSet::default();
        {
            let _lb_lock = super::super::super::vram::test_local_budget_global_lock();
            let spill_before = crate::ram_telemetry::l0_spill_bytes_total();
            let out = s.compact_and_migrate_pools_with(
                None,
                &empty_dirty,
                done,
                true,
                true,
                SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                true,
                State::completion_snapshot_try,
            );
            assert_eq!(out, CompactionOutcome { compacted_l1: 0, migrated_l0: 4, unordered: false });
            assert!(
                crate::ram_telemetry::l0_spill_bytes_total() >= spill_before + (4 * TILE) as u64,
                "Wave 2 sparse L1->L0 migration must credit migrated bytes to l0_spill_bytes_total"
            );
        }
        assert_eq!(s.free.migrated_l0_tiles, 4);
        assert_eq!(s.free.migration_immediate_tiles, 4);
        assert_eq!(s.free.migration_parked_plans, 0);
        assert_eq!(s.free.migration_parked_committed_tiles, 0);
        assert_eq!(s.free.pools_drained, 1);

        let l0_pool = s.mapped[&base].pool.0;
        assert_ne!(l0_pool, l1_pool);
        assert!(s.free.is_l0(l0_pool as usize), "migrated cold tiles must reside in an L0 pool");
        for i in 0..4usize {
            assert_eq!(s.mapped[&(base + i * TILE)].pool.0, l0_pool);
        }

        // Verify bit-identical GPU bytes after L1 -> L0 migration.
        s.wait_for(s.value);
        for i in 0..4usize {
            assert_eq!(
                read_global_res_u32(&mut s, &res, (i * TILE) as u64),
                0xA000_0000 + i as u32
            );
        }

        // Settle quarantined L1 tiles and verify the entire 4 MiB L1 pool retires to `s.retired`.
        settle_quarantined(&mut s);
        s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);
        let l1_retired = s.retire_all_free_heaps_now(std::time::Instant::now());
        assert_eq!(l1_retired, 1);
        assert!(s.pools[l1_pool as usize].is_none());
        assert_eq!(s.retired.len(), 1);
        assert!(s.free.retired_l0.is_empty());

        // Decommit the 4 L0 tiles: retiring the empty L0 pool must place it into `retired_l0`
        // (NEVER `s.retired`, so `take_tile` never hands an L0 heap back for an L1 allocation).
        s.decommit_range(base, 4 * TILE);
        assert!(s.flush_parked_for(&[], &[], false));
        settle_quarantined(&mut s);
        s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);
        let l1_retired2 = s.retire_all_free_heaps_now(std::time::Instant::now());
        assert_eq!(l1_retired2, 0, "retiring an L0 pool must not count as an L1 pool retirement");
        assert!(s.pools[l0_pool as usize].is_none());
        assert_eq!(s.retired.len(), 1, "s.retired holds L1 heaps only");
        assert_eq!(s.free.retired_l0.len(), 1, "retired L0 heap stays segregated in retired_l0");

        let done_after = super::super::super::real::fence_completed(&s.fence);
        let (l0_heaps, l0_raws) = s.free.drain_completed_retired_l0(
            done_after,
            std::time::Duration::ZERO,
            std::time::Instant::now(),
        );
        assert_eq!(l0_heaps.len(), 1);
        assert_eq!(l0_raws.len(), 1);
        assert!(s.free.retired_l0.is_empty());
        drop_retired_l0_heaps(l0_heaps, l0_raws);

        finish_queues(&s);
    }
}

#[test]
fn gpu_compaction_remap_signal_failure_marks_unordered_and_retains_tiles() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    struct ResetSignalFail;
    impl Drop for ResetSignalFail {
        fn drop(&mut self) {
            FAIL_NEXT_SIGNALS.with(|c| c.set(0));
        }
    }

    unsafe {
        let _guard = SparseCompactTestGuard::new(Some(true), Some(false), None, false);
        let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
            active: Vec::new(),
            retiring: Vec::new(),
        });
        let (base, mut s) = test_state_with_reserved(POOL_TILES as usize * 2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        // Allocate 66 tiles: 64 in Pool 0, 2 in Pool 1 (draining candidate).
        s.ensure_mapped(base, (POOL_TILES as usize + 2) * TILE, |_| (0, 0));
        s.flush_pending();
        s.fill.clear();
        s.to_zero.clear();
        s.wait_for(s.value);

        let va_a = base + (POOL_TILES as usize) * TILE;
        let va_b = base + (POOL_TILES as usize + 1) * TILE;
        let orig_a = s.mapped[&va_a].pool;
        let orig_b = s.mapped[&va_b].pool;
        let dst_pool = s.mapped[&base].pool.0;
        assert_ne!(orig_a.0, dst_pool);

        // Free 4 tiles from Pool 0 so compaction has L1 destination slots.
        s.decommit_range(base, 4 * TILE);
        assert!(s.flush_parked_for(&[], &[], false));
        settle_quarantined(&mut s);
        s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);
        assert_eq!(s.free.heap_len(dst_pool as usize), 4);
        assert_eq!(s.free.heap_len(orig_a.0 as usize), POOL_TILES as usize - 2);
        assert!(s.uploads_ordered);

        let val_before = s.value;
        let orig_not_before_a = s.mapped[&va_a].not_before;
        let orig_not_before_b = s.mapped[&va_b].not_before;
        let done = super::super::super::real::fence_completed(&s.fence);
        let empty_dirty = FxHashSet::default();

        // Fail specifically the post-remap `self.signal_ordered()` after `CopyBufferRegion`
        // `submit_slot` succeeds (`submit_slot` calls `native_queue_signal` directly and advances
        // `s.value` by 1; post-remap `self.signal_ordered()` consumes `FAIL_NEXT_SIGNALS`, keeps
        // `s.value` at the last confirmed signaled value `val_before + 1`, and marks
        // `s.uploads_ordered = false`).
        let _reset_sig = ResetSignalFail;
        FAIL_NEXT_SIGNALS.with(|c| c.set(1));
        let out = s.compact_and_migrate_pools_with(
            None,
            &empty_dirty,
            done,
            true,
            false,
            SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
            true,
            State::completion_snapshot_try,
        );
        assert_eq!(
            out,
            CompactionOutcome { compacted_l1: 0, migrated_l0: 0, unordered: true },
            "failed remap signal must abort fail-closed and report unordered"
        );
        assert_eq!(
            FAIL_NEXT_SIGNALS.with(|c| c.get()),
            0,
            "injected signal failure must be consumed by post-remap self.signal_ordered()"
        );
        assert_eq!(
            s.value,
            val_before + 1,
            "CopyBufferRegion submit_slot (+1) succeeded; failed post-remap signal_ordered() must NOT advance s.value"
        );
        assert!(!s.uploads_ordered, "failed post-remap signal must mark sparse uploads unordered");
        assert!(s.free.migration_aborted_tiles >= 2);
        assert_eq!(s.free.compacted_l1_tiles, 0);
        assert_eq!(s.free.migration_immediate_tiles, 0);
        assert_eq!(s.free.pools_drained, 0);
        assert!(s.quarantined.is_empty(), "old_tiles must not enter quarantine on failed remap signal");
        assert!(
            s.mapped.values().all(|e| e.not_before != val_before + 2),
            "unsignaled fence value must never be published into any TileEntry::not_before"
        );
        assert_eq!(s.mapped[&va_a].not_before, orig_not_before_a);
        assert_eq!(s.mapped[&va_b].not_before, orig_not_before_b);

        // Drain any cooling tiles and verify neither old source nor destination tiles return to `self.free`.
        let _ = s.drain_quarantined();
        s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);
        assert!(!s.free.contains(&orig_a), "old tile A must NOT return to self.free");
        assert!(!s.free.contains(&orig_b), "old tile B must NOT return to self.free");
        assert!(s.free.retained_unordered_tiles.contains(&orig_a));
        assert!(s.free.retained_unordered_tiles.contains(&orig_b));
        assert_eq!(
            s.free.retained_unordered_tiles.len(),
            4,
            "both old source tiles and new destination tiles must be retained off self.free"
        );
        let retained_snapshot = s.free.retained_unordered_tiles.clone();
        for &tile in &retained_snapshot {
            assert!(!s.free.contains(&tile), "retained unordered tile must not be in self.free");
            s.free.push(tile);
            assert!(!s.free.contains(&tile), "FreePools::push must refuse to recycle retained unordered tile");
        }

        // Drive this exact State through `submit.rs::before_execute_locked` with ZERO dirty pages
        // and empty `to_zero`: must fail closed (`ExecutedUntracked`) and NEVER reserve/issue a
        // queue `Wait(...)`.
        assert!(s.to_zero.is_empty());
        assert!(s.retry_pages.is_empty());
        assert!(s.fill.is_empty());
        let title_q: ID3D12CommandQueue = s
            .dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("title queue");
        let tq_raw = title_q.as_raw() as usize;
        let state_lock = Mutex::new(Some(s));
        let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
        let mut look = None;
        let submit_outcome = before_execute_locked(
            &state_lock,
            &title_q,
            &[],
            PAGE,
            tq_raw,
            std::time::Instant::now(),
            None,
            &mut look,
            &mut uploads,
            &mut timing,
        );
        let _ = timing.finish();
        drop(uploads.take());
        assert_eq!(
            submit_outcome,
            PreparationOutcome::ExecutedUntracked,
            "empty submit after failed post-remap signal must fail closed and never return Ready"
        );
        assert!(
            RAN_BEHIND.lock().unwrap().get(&tq_raw).is_none(),
            "empty submit after failed post-remap signal must never record RAN_BEHIND"
        );
        RAN_BEHIND.lock().unwrap().remove(&tq_raw);
        super::super::super::queue_submit::release(tq_raw, || 0);
        let s = state_lock.lock().unwrap().take().unwrap();
        assert!(
            s.waited.get(&tq_raw).is_none(),
            "empty submit after failed post-remap signal must never reserve or issue queue Wait"
        );
        finish_queues(&s);

        // Inline trigger inside `before_execute_locked` with ZERO dirty/zero-fill work:
        // compaction runs at `submit.rs:382`, hits `FAIL_NEXT_SIGNALS` on post-remap
        // `signal_ordered()`, leaves `s.value` at the confirmed copy fence, and fails closed
        // before entering `Ready` with zero `Wait` issued.
        let (base2, mut s2) = test_state_with_reserved(POOL_TILES as usize * 2);
        let _free2 = FreeBase(base2);
        s2.ensure_mapped(base2, (POOL_TILES as usize + 2) * TILE, |_| (0, 0));
        s2.flush_pending();
        s2.fill.clear();
        s2.to_zero.clear();
        s2.wait_for(s2.value);
        s2.decommit_range(base2, 4 * TILE);
        assert!(s2.flush_parked_for(&[], &[], false));
        settle_quarantined(&mut s2);
        s2.free.drain_cooling_with(&mut s2.cooling, std::time::Instant::now(), std::time::Duration::ZERO);
        s2.diag.submits = SPARSE_COMPACT_SUBMIT_CADENCE;
        s2.free.last_compact_submit = 0;
        let val_before2 = s2.value;
        let q_inline = s2.queue.clone();
        let q_inline_raw = q_inline.as_raw() as usize;
        let _pressure = super::super::super::vram::set_test_local_pressure(true);
        FAIL_NEXT_SIGNALS.with(|c| c.set(1));
        let state_lock2 = Mutex::new(Some(s2));
        let (mut uploads2, mut timing2) = UploadGateTiming::acquire(false);
        let mut look2 = None;
        let inline_outcome = before_execute_locked(
            &state_lock2,
            &q_inline,
            &[],
            PAGE,
            q_inline_raw,
            std::time::Instant::now(),
            None,
            &mut look2,
            &mut uploads2,
            &mut timing2,
        );
        let _ = timing2.finish();
        drop(uploads2.take());
        assert_eq!(
            FAIL_NEXT_SIGNALS.with(|c| c.get()),
            0,
            "inline compaction post-remap signal_ordered() must consume FAIL_NEXT_SIGNALS"
        );
        assert_eq!(
            inline_outcome,
            PreparationOutcome::ExecutedUntracked,
            "inline post-remap signal failure on empty submit must fail closed before Ready"
        );
        assert!(RAN_BEHIND.lock().unwrap().get(&q_inline_raw).is_none());
        RAN_BEHIND.lock().unwrap().remove(&q_inline_raw);
        super::super::super::queue_submit::release(q_inline_raw, || 0);
        let s2 = state_lock2.lock().unwrap().take().unwrap();
        assert!(!s2.uploads_ordered);
        assert_eq!(
            s2.value,
            val_before2 + 1,
            "inline post-remap signal failure must never publish an unsignaled s.value"
        );
        assert!(
            s2.waited.get(&q_inline_raw).is_none(),
            "inline post-remap signal failure on empty submit must never reserve or issue queue Wait"
        );
        assert_eq!(s2.free.retained_unordered_tiles.len(), 4);
        finish_queues(&s2);
    }
}

#[test]
fn gpu_compaction_aborts_fail_closed_on_intervening_submit_even_for_cold_tiles() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let _guard = SparseCompactTestGuard::new(Some(false), Some(true), Some(10), true);
        let (base, mut s) = test_state_with_reserved(POOL_TILES as usize);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        // Map 4 non-GPU-written tiles in Pool 0 (L1) and age them well past cold_age = 10.
        s.ensure_mapped(base, 4 * TILE, |_| (0, 0));
        s.flush_pending();
        s.fill.clear();
        s.to_zero.clear();
        s.wait_for(s.value);
        let orig_pools: Vec<(u32, u32)> = (0..4usize).map(|i| s.mapped[&(base + i * TILE)].pool).collect();
        assert!(s.free.is_l1(orig_pools[0].0 as usize));

        let res = s.windows[0].1.clone();
        for i in 0..4usize {
            write_global_res_u32(&mut s, &res, (i * TILE) as u64, 0xC01D_0000 + i as u32);
        }
        s.diag.submits = 20;

        // Phase 1: arm cold L1 -> L0 migration behind an unsignaled fence.
        let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker fence");
        let _unblock = SignalOnDrop(blocker.clone(), 1);
        let done = super::super::super::real::fence_completed(&s.fence);
        let empty_dirty = FxHashSet::default();
        let out1 = s.compact_and_migrate_pools_with(
            None,
            &empty_dirty,
            done,
            true,
            true,
            SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
            true,
            || super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: vec![(blocker.clone(), 1)],
            },
        );
        assert_eq!(out1, CompactionOutcome::default());
        assert!(s.free.has_pending_migration(), "cold pool migration must arm and park");
        assert_eq!(s.free.migration_parked_plans, 1);

        // Advance `s.diag.submits` to simulate an intervening title submit WITHOUT mutating any
        // of the 4 cold tiles: Phase 2 MUST still abort fail-closed because `Behind` only covers
        // submits prior to arming.
        s.diag.submits += 1;

        blocker.Signal(1).expect("signal blocker");
        let out2 = s.compact_and_migrate_pools_with(
            None,
            &empty_dirty,
            done,
            true,
            true,
            SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
            false,
            || super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            },
        );
        assert_eq!(out2, CompactionOutcome::default(), "intervening submit must abort even cold unchanged tiles fail-closed");
        assert!(!s.free.has_pending_migration(), "aborted batch must clear pending_migration so Phase 1 can re-arm");
        assert!(s.free.migration_aborted_tiles >= 4);
        assert_eq!(s.free.migration_parked_committed_tiles, 0);
        assert_eq!(s.free.migration_immediate_tiles, 0);
        assert_eq!(s.free.migrated_l0_tiles, 0);
        assert_eq!(s.free.pools_drained, 0);
        for i in 0..4usize {
            assert_eq!(s.mapped[&(base + i * TILE)].pool, orig_pools[i]);
            assert_eq!(read_global_res_u32(&mut s, &res, (i * TILE) as u64), 0xC01D_0000 + i as u32);
        }

        finish_queues(&s);
    }
}

#[test]
fn gpu_compaction_aborts_fail_closed_when_readbacks_lock_is_poisoned() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    struct ClearReadbacksPoison(std::sync::Arc<SharedReadbacks>);
    impl Drop for ClearReadbacksPoison {
        fn drop(&mut self) {
            self.0.queue.clear_poison();
        }
    }

    unsafe {
        let _guard = SparseCompactTestGuard::new(Some(true), Some(false), None, false);
        let (base, mut s) = test_state_with_reserved(POOL_TILES as usize * 2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);
        let _clear_poison = ClearReadbacksPoison(std::sync::Arc::clone(&s.readbacks));

        s.ensure_mapped(base, (POOL_TILES as usize + 2) * TILE, |_| (0, 0));
        s.flush_pending();
        s.fill.clear();
        s.to_zero.clear();
        s.wait_for(s.value);

        let va_a = base + (POOL_TILES as usize) * TILE;
        let va_b = base + (POOL_TILES as usize + 1) * TILE;
        let orig_a = s.mapped[&va_a].pool;
        let orig_b = s.mapped[&va_b].pool;

        s.decommit_range(base, 4 * TILE);
        assert!(s.flush_parked_for(&[], &[], false));
        {
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            settle_quarantined(&mut s);
        }
        s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);

        // 1. Poisoned readbacks lock fails closed during Phase 1 arming.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _rq = s.readbacks.lock().unwrap();
            panic!("intentional test poison for readbacks mutex (phase 1)");
        }));
        let empty_dirty = FxHashSet::default();
        assert!(
            s.build_migration_blocked_vas(&empty_dirty).is_none(),
            "poisoned readbacks mutex must fail closed and return None"
        );
        let done = super::super::super::real::fence_completed(&s.fence);
        let out1 = s.compact_and_migrate_pools_with(
            None,
            &empty_dirty,
            done,
            true,
            false,
            SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
            true,
            || super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            },
        );
        assert_eq!(out1, CompactionOutcome::default(), "poisoned readbacks must abort Phase 1 fail-closed");
        assert!(!s.free.has_pending_migration());
        assert_eq!(s.free.compacted_l1_tiles, 0);
        assert_eq!(s.mapped[&va_a].pool, orig_a);
        assert_eq!(s.mapped[&va_b].pool, orig_b);

        // 2. Clear poison, arm Phase 1 behind a blocker, then poison before Phase 2 commits:
        //    Phase 2 must ALSO abort fail-closed and account aborted tiles.
        s.readbacks.queue.clear_poison();
        let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker fence");
        let _unblock = SignalOnDrop(blocker.clone(), 1);
        let out_arm = s.compact_and_migrate_pools_with(
            None,
            &empty_dirty,
            done,
            true,
            false,
            SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
            true,
            || super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: vec![(blocker.clone(), 1)],
            },
        );
        assert_eq!(out_arm, CompactionOutcome::default());
        assert!(s.free.has_pending_migration());

        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _rq = s.readbacks.lock().unwrap();
            panic!("intentional test poison for readbacks mutex (phase 2)");
        }));
        blocker.Signal(1).expect("signal blocker");
        let out2 = s.compact_and_migrate_pools_with(
            None,
            &empty_dirty,
            done,
            true,
            false,
            SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
            false,
            || super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            },
        );
        assert_eq!(out2, CompactionOutcome::default(), "poisoned readbacks must abort Phase 2 fail-closed");
        assert!(!s.free.has_pending_migration());
        assert!(s.free.migration_aborted_tiles >= 2);
        assert_eq!(s.free.compacted_l1_tiles, 0);
        assert_eq!(s.mapped[&va_a].pool, orig_a);
        assert_eq!(s.mapped[&va_b].pool, orig_b);

        s.readbacks.queue.clear_poison();
        finish_queues(&s);
    }
}

#[test]
fn gpu_parked_migration_commits_on_non_submitting_poll_and_aborts_on_intervening_submit() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let _guard = SparseCompactTestGuard::new(Some(true), Some(false), None, false);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }

        // Case 1: Non-submitting poll (`diag.submits == armed_submit`) commits a parked plan
        // cleanly, preserves GPU bytes, and counts parked vs immediate commits separately.
        {
            let (base, mut s) = test_state_with_reserved(POOL_TILES as usize * 2);
            let _free = FreeBase(base);

            s.ensure_mapped(base, (POOL_TILES as usize + 2) * TILE, |_| (0, 0));
            s.flush_pending();
            s.fill.clear();
            s.to_zero.clear();
            s.wait_for(s.value);

            let va_a = base + (POOL_TILES as usize) * TILE;
            let va_b = base + (POOL_TILES as usize + 1) * TILE;
            let src_pool = s.mapped[&va_a].pool.0;
            let dst_pool = s.mapped[&base].pool.0;
            assert_ne!(src_pool, dst_pool);

            s.decommit_range(base, 4 * TILE);
            assert!(s.flush_parked_for(&[], &[], false));
            {
                let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: Vec::new(),
                });
                settle_quarantined(&mut s);
            }
            s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);

            let res = s.windows[0].1.clone();
            write_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64, 0x1111_AAAA);
            write_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64, 0x2222_BBBB);

            let armed_submit = s.diag.submits;
            let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker fence");
            let _unblock = SignalOnDrop(blocker.clone(), 1);
            let done = super::super::super::real::fence_completed(&s.fence);
            let empty_dirty = FxHashSet::default();
            let out_arm = s.compact_and_migrate_pools_with(
                None,
                &empty_dirty,
                done,
                true,
                false,
                SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                true,
                || super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: vec![(blocker.clone(), 1)],
                },
            );
            assert_eq!(out_arm, CompactionOutcome::default());
            assert!(s.free.has_pending_migration());
            assert_eq!(s.free.migration_parked_plans, 1);
            assert_eq!(s.free.migration_parked_committed_tiles, 0);
            assert_eq!(s.free.migration_immediate_tiles, 0);
            assert_eq!(s.free.migration_aborted_tiles, 0);

            // Non-submitting poll while blocker is still unsignaled keeps plan parked cleanly.
            let out_wait = s.poll_pending_pool_migration_with(done, false, || {
                super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: Vec::new(),
                }
            });
            assert_eq!(out_wait, CompactionOutcome::default());
            assert_eq!(s.diag.submits, armed_submit, "non-submitting poll must not increment diag.submits");
            assert!(s.free.has_pending_migration());

            // Signal blocker and run non-submitting poll with `diag.submits == armed_submit`:
            // parked plan commits cleanly!
            blocker.Signal(1).expect("signal blocker");
            let out_commit = s.poll_pending_pool_migration_with(done, false, || {
                super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: Vec::new(),
                }
            });
            assert_eq!(
                out_commit,
                CompactionOutcome { compacted_l1: 2, migrated_l0: 0, unordered: false }
            );
            assert_eq!(s.diag.submits, armed_submit);
            assert!(!s.free.has_pending_migration());
            assert_eq!(s.free.migration_parked_plans, 1);
            assert_eq!(s.free.migration_parked_committed_tiles, 2);
            assert_eq!(s.free.migration_immediate_tiles, 0);
            assert_eq!(s.free.migration_aborted_tiles, 0);
            assert_eq!(s.free.compacted_l1_tiles, 2);
            assert_eq!(s.free.pools_drained, 1);
            assert_eq!(s.mapped[&va_a].pool.0, dst_pool);
            assert_eq!(s.mapped[&va_b].pool.0, dst_pool);

            s.wait_for(s.value);
            assert_eq!(read_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64), 0x1111_AAAA);
            assert_eq!(read_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64), 0x2222_BBBB);

            finish_queues(&s);
        }

        // Case 2: Any intervening submit (`diag.submits > armed_submit`) aborts the parked plan
        // fail-closed, preserving original pool mappings and counting `migration_aborted_tiles`.
        {
            let (base, mut s) = test_state_with_reserved(POOL_TILES as usize * 2);
            let _free = FreeBase(base);

            s.ensure_mapped(base, (POOL_TILES as usize + 2) * TILE, |_| (0, 0));
            s.flush_pending();
            s.fill.clear();
            s.to_zero.clear();
            s.wait_for(s.value);

            let va_a = base + (POOL_TILES as usize) * TILE;
            let va_b = base + (POOL_TILES as usize + 1) * TILE;
            let orig_a = s.mapped[&va_a].pool;
            let orig_b = s.mapped[&va_b].pool;

            s.decommit_range(base, 4 * TILE);
            assert!(s.flush_parked_for(&[], &[], false));
            {
                let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: Vec::new(),
                });
                settle_quarantined(&mut s);
            }
            s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);

            let res = s.windows[0].1.clone();
            write_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64, 0x3333_CCCC);
            write_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64, 0x4444_DDDD);

            let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker fence");
            let _unblock = SignalOnDrop(blocker.clone(), 1);
            let done = super::super::super::real::fence_completed(&s.fence);
            let empty_dirty = FxHashSet::default();
            let out_arm = s.compact_and_migrate_pools_with(
                None,
                &empty_dirty,
                done,
                true,
                false,
                SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                true,
                || super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: vec![(blocker.clone(), 1)],
                },
            );
            assert_eq!(out_arm, CompactionOutcome::default());
            assert!(s.free.has_pending_migration());
            assert_eq!(s.free.migration_parked_plans, 1);

            // Simulate an intervening submit (`diag.submits > armed_submit`).
            s.diag.submits += 1;
            blocker.Signal(1).expect("signal blocker");
            let out_abort = s.poll_pending_pool_migration_with(done, false, || {
                super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: Vec::new(),
                }
            });
            assert_eq!(out_abort, CompactionOutcome::default());
            assert!(!s.free.has_pending_migration());
            assert_eq!(s.free.migration_parked_plans, 1);
            assert_eq!(s.free.migration_parked_committed_tiles, 0);
            assert_eq!(s.free.migration_immediate_tiles, 0);
            assert_eq!(s.free.migration_aborted_tiles, 2);
            assert_eq!(s.free.compacted_l1_tiles, 0);
            assert_eq!(s.free.pools_drained, 0);
            assert_eq!(s.mapped[&va_a].pool, orig_a);
            assert_eq!(s.mapped[&va_b].pool, orig_b);
            assert_eq!(read_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64), 0x3333_CCCC);
            assert_eq!(read_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64), 0x4444_DDDD);

            finish_queues(&s);
        }
    }
}

#[test]
fn gpu_parked_migration_respects_prepared_reader_handoff_and_rewait_before_execute() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let _guard = SparseCompactTestGuard::new(Some(true), Some(false), None, false);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }

        // Subtest A: A read-only submission chunk enters the production `SparseSubmitHandoffGuard`,
        // runs `before_execute_locked` (which parks a Phase-1 migration at `diag.submits == N`,
        // captures `V`, arms the production consumer handoff guard, and issues `Wait(V)`), and
        // pauses BEFORE `Execute`. A concurrent `poll_pending_pool_migration_with` at the EXACT
        // SAME `diag.submits == N` MUST abort fail-closed instead of remapping out from under the
        // paused reader.
        {
            let (base, mut s) = test_state_with_reserved(POOL_TILES as usize * 2);
            let _free = FreeBase(base);

            s.ensure_mapped(base, (POOL_TILES as usize + 2) * TILE, |_| (0, 0));
            s.flush_pending();
            s.fill.clear();
            s.to_zero.clear();
            s.wait_for(s.value);

            let va_a = base + (POOL_TILES as usize) * TILE;
            let va_b = base + (POOL_TILES as usize + 1) * TILE;
            let orig_a = s.mapped[&va_a].pool;
            let orig_b = s.mapped[&va_b].pool;
            let dst_pool = s.mapped[&base].pool.0;
            assert_ne!(orig_a.0, dst_pool);

            s.decommit_range(base, 4 * TILE);
            assert!(s.flush_parked_for(&[], &[], false));
            {
                let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: Vec::new(),
                });
                settle_quarantined(&mut s);
            }
            s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);

            let res = s.windows[0].1.clone();
            write_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64, 0x5555_AAAA);
            write_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64, 0x6666_BBBB);

            let title_q: ID3D12CommandQueue = s
                .dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                .expect("title queue");
            let tq_raw = title_q.as_raw() as usize;

            let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker fence");
            let _unblock = SignalOnDrop(blocker.clone(), 1);
            let blocker_for_snap = blocker.clone();
            let _snap = set_test_completion_snapshot(move || super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: vec![(blocker_for_snap.clone(), 1)],
            });
            let _pressure = super::super::super::vram::set_test_local_pressure(true);
            s.diag.submits = SPARSE_COMPACT_SUBMIT_CADENCE;
            s.free.last_compact_submit = 0;

            let gen_before = super::super::super::real::current_sparse_remap_gen();
            let state_lock = Mutex::new(Some(s));
            let handoff_guard = super::super::super::real::SparseSubmitHandoffGuard::begin(tq_raw);
            let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
            let mut look = None;
            let outcome = before_execute_locked(
                &state_lock,
                &title_q,
                &[],
                PAGE,
                tq_raw,
                std::time::Instant::now(),
                None,
                &mut look,
                &mut uploads,
                &mut timing,
            );
            let _ = timing.finish();
            drop(uploads.take());
            assert_eq!(outcome, PreparationOutcome::Ready);

            // Reader is now paused AFTER reserving `V` (`before_execute_locked` returned Ready)
            // and BEFORE `Execute`, with `pending_migration` armed at the exact same `diag.submits`.
            let (prepared_val, armed_submit) = {
                let mut g = state_lock.lock().unwrap();
                let s = g.as_mut().unwrap();
                assert!(s.free.has_pending_migration(), "Phase-1 migration must be parked");
                assert_eq!(s.free.migration_parked_plans, 1);
                let v = s.value;
                assert_eq!(s.waited.get(&tq_raw).copied(), Some(v));
                let submits_now = s.diag.submits;
                assert_eq!(submits_now, SPARSE_COMPACT_SUBMIT_CADENCE + 1);

                // Signal Phase-1 blocker and run the hard-reclaim parked poll at the EXACT SAME
                // `diag.submits`: production consumer handoff guard MUST abort the parked commit!
                blocker.Signal(1).expect("signal blocker");
                let done = super::super::super::real::fence_completed(&s.fence);
                let out_poll = s.poll_pending_pool_migration_with(done, false, || {
                    super::super::super::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: Vec::new(),
                    }
                });
                assert_eq!(out_poll, CompactionOutcome::default(), "parked poll must abort while prepared reader is in flight");
                assert!(!s.free.has_pending_migration(), "aborted parked plan must be cleared");
                assert_eq!(s.diag.submits, submits_now, "poll did not change diag.submits");
                assert!(s.free.migration_aborted_tiles >= 2);
                assert_eq!(s.free.compacted_l1_tiles, 0);
                assert_eq!(s.free.last_remap_val, 0);
                assert_eq!(super::super::super::real::current_sparse_remap_gen(), gen_before);
                assert_eq!(s.mapped[&va_a].pool, orig_a);
                assert_eq!(s.mapped[&va_b].pool, orig_b);
                (v, submits_now)
            };

            // Resumed chunk verifies cleanly in its final turn without needing any re-wait.
            let ok_final = super::super::super::queue_submit::with(tq_raw, || {
                verify_or_rewait_before_execute_in(&state_lock, &title_q, gen_before, prepared_val)
            });
            assert!(ok_final);
            drop(handoff_guard);

            RAN_BEHIND.lock().unwrap().remove(&tq_raw);
            super::super::super::queue_submit::release(tq_raw, || 0);
            let mut s = state_lock.lock().unwrap().take().unwrap();
            assert_eq!(s.diag.submits, armed_submit);
            assert_eq!(read_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64), 0x5555_AAAA);
            assert_eq!(read_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64), 0x6666_BBBB);
            finish_queues(&s);
        }

        // Subtest B: Defense-in-depth final submission-turn verification — if a migration DOES
        // commit (`Vnew > V`, advancing `SPARSE_REMAP_GEN`) while a paused reader only holds
        // `(prepared_remap_gen, V)`, resuming that chunk into `verify_or_rewait_before_execute_*`
        // MUST issue `Wait(Vnew)` (rolling back `s.waited[q]` on `Wait` failure and blocking
        // `Execute` fail-closed whenever `Wait` fails or `!uploads_ordered`).
        {
            let (base, mut s) = test_state_with_reserved(POOL_TILES as usize * 2);
            let _free = FreeBase(base);

            s.ensure_mapped(base, (POOL_TILES as usize + 2) * TILE, |_| (0, 0));
            s.flush_pending();
            s.fill.clear();
            s.to_zero.clear();
            s.wait_for(s.value);

            let va_a = base + (POOL_TILES as usize) * TILE;
            let va_b = base + (POOL_TILES as usize + 1) * TILE;
            let dst_pool = s.mapped[&base].pool.0;
            assert_ne!(s.mapped[&va_a].pool.0, dst_pool);

            s.decommit_range(base, 4 * TILE);
            assert!(s.flush_parked_for(&[], &[], false));
            {
                let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: Vec::new(),
                });
                settle_quarantined(&mut s);
            }
            s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);

            let res = s.windows[0].1.clone();
            write_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64, 0x7777_CCCC);
            write_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64, 0x8888_DDDD);

            let title_q: ID3D12CommandQueue = s
                .dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                .expect("title queue");
            let tq_raw = title_q.as_raw() as usize;

            // Prepare the read-only chunk without holding a handoff guard so we can directly
            // commit a parked migration afterward and exercise the final-turn re-wait path.
            let prepared_remap_gen = super::super::super::real::current_sparse_remap_gen();
            let state_lock = Mutex::new(Some(s));
            let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
            let mut look = None;
            let prep_outcome = before_execute_locked(
                &state_lock,
                &title_q,
                &[],
                PAGE,
                tq_raw,
                std::time::Instant::now(),
                None,
                &mut look,
                &mut uploads,
                &mut timing,
            );
            let _ = timing.finish();
            drop(uploads.take());
            assert_eq!(prep_outcome, PreparationOutcome::Ready);

            let (prepared_val, vnew) = {
                let mut g = state_lock.lock().unwrap();
                let s = g.as_mut().unwrap();
                let v_old = s.value;
                assert_eq!(s.waited.get(&tq_raw).copied(), Some(v_old));

                let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker fence");
                let _unblock = SignalOnDrop(blocker.clone(), 1);
                let done = super::super::super::real::fence_completed(&s.fence);
                let empty_dirty = FxHashSet::default();
                let out_arm = s.compact_and_migrate_pools_with(
                    None,
                    &empty_dirty,
                    done,
                    true,
                    false,
                    SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                    true,
                    || super::super::super::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: vec![(blocker.clone(), 1)],
                    },
                );
                assert_eq!(out_arm, CompactionOutcome::default());
                assert!(s.free.has_pending_migration());

                blocker.Signal(1).expect("signal blocker");
                let out_commit = s.poll_pending_pool_migration_with(done, false, || {
                    super::super::super::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: Vec::new(),
                    }
                });
                assert_eq!(
                    out_commit,
                    CompactionOutcome { compacted_l1: 2, migrated_l0: 0, unordered: false }
                );
                assert_eq!(s.mapped[&va_a].pool.0, dst_pool);
                assert_eq!(s.mapped[&va_b].pool.0, dst_pool);
                let v_new = s.value;
                assert!(v_new > v_old, "committed migration must advance sparse fence value");
                assert_eq!(s.free.last_remap_val, v_new);
                assert!(
                    super::super::super::real::current_sparse_remap_gen() > prepared_remap_gen,
                    "committed migration must bump SPARSE_REMAP_GEN"
                );
                (v_old, v_new)
            };

            // 1. Failing `Wait(Vnew)` twice in the final turn must block Execute BOTH times and
            //    roll back `s.waited[tq_raw]` back to `prepared_val` so the second attempt still
            //    attempts `Wait(Vnew)` (never skipped as already reserved).
            let mut failed_wait_vals = Vec::new();
            for _ in 0..2 {
                let allowed = super::super::super::queue_submit::with(tq_raw, || {
                    verify_or_rewait_before_execute_with(
                        &state_lock,
                        &title_q,
                        prepared_remap_gen,
                        prepared_val,
                        |_, _, val| {
                            failed_wait_vals.push(val);
                            false
                        },
                    )
                });
                assert!(!allowed, "failed Wait(Vnew) must fail closed and block Execute");
                let g = state_lock.lock().unwrap();
                let s = g.as_ref().unwrap();
                assert_eq!(
                    s.waited.get(&tq_raw).copied(),
                    Some(prepared_val),
                    "failed Wait(Vnew) must roll back s.waited[q] to prepared_val"
                );
            }
            assert_eq!(failed_wait_vals, vec![vnew, vnew]);

            // 2. Real native `Wait(Vnew)` succeeds in the final turn, advancing both `s.waited[q]`
            //    and `RAN_BEHIND[q]` from `prepared_val` to `Vnew` before Execute is allowed.
            let allowed_ok = super::super::super::queue_submit::with(tq_raw, || {
                verify_or_rewait_before_execute_in(
                    &state_lock,
                    &title_q,
                    prepared_remap_gen,
                    prepared_val,
                )
            });
            assert!(allowed_ok, "final turn verifier must emit covering Wait(Vnew) and allow Execute");
            {
                let g = state_lock.lock().unwrap();
                let s = g.as_ref().unwrap();
                assert_eq!(s.waited.get(&tq_raw).copied(), Some(vnew));
                let ran = ran_behind_for(tq_raw).expect("RAN_BEHIND must be recorded");
                assert_eq!(ran.1, vnew, "RAN_BEHIND must advance to Vnew");
            }

            // 3. Unordered sparse state (`uploads_ordered == false`) MUST fail closed in the final
            //    turn and block Execute.
            {
                let mut g = state_lock.lock().unwrap();
                g.as_mut().unwrap().uploads_ordered = false;
            }
            let allowed_unordered = super::super::super::queue_submit::with(tq_raw, || {
                verify_or_rewait_before_execute_in(
                    &state_lock,
                    &title_q,
                    prepared_remap_gen,
                    prepared_val,
                )
            });
            assert!(!allowed_unordered, "unordered sparse state must abort Execute fail-closed");

            RAN_BEHIND.lock().unwrap().remove(&tq_raw);
            super::super::super::queue_submit::release(tq_raw, || 0);
            let mut s = state_lock.lock().unwrap().take().unwrap();
            s.wait_for(s.value);
            assert_eq!(read_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64), 0x7777_CCCC);
            assert_eq!(read_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64), 0x8888_DDDD);
            finish_queues(&s);
        }
    }
}

#[test]
fn gpu_kickoff_guarded_prepare_and_in_turn_verifiers_cover_prior_split_and_current_chunks() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let _guard = SparseCompactTestGuard::new(Some(true), Some(false), None, false);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }

        // Subtest A: A paused read-only Kickoff entered via the shared `GuardedTitleSubmission`
        // bundle (`VRAM_COMPACTION_HANDOFF_GATE` + `SparseSubmitHandoffGuard`) blocks BOTH VRAM
        // compaction snapshots and any sparse pool migration armed AFTER prepare across both its
        // prior-split and current chunk submissions.
        {
            let (base, mut s) = test_state_with_reserved(POOL_TILES as usize * 2);
            let _free = FreeBase(base);

            s.ensure_mapped(base, (POOL_TILES as usize + 2) * TILE, |_| (0, 0));
            s.flush_pending();
            s.fill.clear();
            s.to_zero.clear();
            s.wait_for(s.value);

            let va_a = base + (POOL_TILES as usize) * TILE;
            let va_b = base + (POOL_TILES as usize + 1) * TILE;
            let orig_a = s.mapped[&va_a].pool;
            let orig_b = s.mapped[&va_b].pool;
            let dst_pool = s.mapped[&base].pool.0;
            assert_ne!(orig_a.0, dst_pool);

            s.decommit_range(base, 4 * TILE);
            assert!(s.flush_parked_for(&[], &[], false));
            {
                let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: Vec::new(),
                });
                settle_quarantined(&mut s);
            }
            s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);

            let res = s.windows[0].1.clone();
            write_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64, 0x1122_3344);
            write_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64, 0x5566_7788);

            let title_q: ID3D12CommandQueue = s
                .dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                .expect("kickoff title queue");
            let tq_raw = title_q.as_raw() as usize;

            let gen_before = super::super::super::real::current_sparse_remap_gen();
            let state_lock = Mutex::new(Some(s));
            let (mut guarded_kickoff, outcome) =
                super::super::super::real::begin_guarded_title_submission_with(tq_raw, || {
                    let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
                    let mut look = None;
                    let o = before_execute_locked(
                        &state_lock,
                        &title_q,
                        &[],
                        PAGE,
                        tq_raw,
                        std::time::Instant::now(),
                        None,
                        &mut look,
                        &mut uploads,
                        &mut timing,
                    );
                    let _ = timing.finish();
                    drop(uploads.take());
                    o
                });
            assert_eq!(outcome, PreparationOutcome::Ready);

            // Paused read-only Kickoff: VRAM handoff gate MUST refuse compaction snapshots and
            // arming a sparse migration AFTER prepare MUST fail closed without remapping tiles.
            assert!(
                super::super::super::real::VRAM_COMPACTION_HANDOFF_GATE.try_snapshot().is_none(),
                "guarded Kickoff must block VRAM draining-pool compaction snapshots until chunks finish"
            );
            let prepared_val = {
                let mut g = state_lock.lock().unwrap();
                let s = g.as_mut().unwrap();
                let v = s.value;
                let done = super::super::super::real::fence_completed(&s.fence);
                let empty_dirty = FxHashSet::default();
                let sparse_gate = s.handoff_gate();
                let (_, busy_before) = sparse_gate.snapshot_counts();
                let out_arm = s.compact_and_migrate_pools_with(
                    None,
                    &empty_dirty,
                    done,
                    true,
                    false,
                    SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                    true,
                    || super::super::super::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: Vec::new(),
                    },
                );
                let (_, busy_after) = sparse_gate.snapshot_counts();
                assert_eq!(out_arm, CompactionOutcome::default());
                assert!(!s.free.has_pending_migration(), "active Kickoff handoff must refuse arming a post-prepare migration");
                assert!(busy_after > busy_before, "active Kickoff handoff must record snapshot_busy");
                assert_eq!(s.mapped[&va_a].pool, orig_a);
                assert_eq!(s.mapped[&va_b].pool, orig_b);
                v
            };

            // Both prior-split and current chunks pass in-turn verification strictly inside
            // `queue_submit::with` and execute once each.
            let mut prior_execs = 0usize;
            let mut current_execs = 0usize;
            assert_eq!(
                super::super::super::real::submit_ordered_in_queue_turn_with(
                    tq_raw,
                    super::super::super::real::SUBMIT_ORDERING_MAX_RETRIES,
                    || true,
                    || verify_or_rewait_before_execute_in(&state_lock, &title_q, gen_before, prepared_val),
                    || false,
                    || {},
                    || {
                        prior_execs += 1;
                    },
                ),
                Ok(())
            );
            assert_eq!(
                super::super::super::real::submit_ordered_in_queue_turn_with(
                    tq_raw,
                    super::super::super::real::SUBMIT_ORDERING_MAX_RETRIES,
                    || true,
                    || verify_or_rewait_before_execute_in(&state_lock, &title_q, gen_before, prepared_val),
                    || false,
                    || {},
                    || {
                        current_execs += 1;
                    },
                ),
                Ok(())
            );
            assert_eq!(prior_execs, 1);
            assert_eq!(current_execs, 1);

            // Waiting for memory between two pieces: the gate is free, the tracked writes are not.
            let (sparse_gate, readbacks) = {
                let mut g = state_lock.lock().unwrap();
                let s = g.as_mut().unwrap();
                guarded_kickoff.track(s.register_in_flight_writes(&[(va_a, 8)], s.link_epoch));
                (s.handoff_gate(), Arc::clone(&s.readbacks))
            };
            let tracked = || readbacks.lock().unwrap().in_flight_writes.values().any(|(tiles, _)| tiles.contains(&va_a));
            assert!(sparse_gate.try_snapshot().is_none() && tracked());
            guarded_kickoff.outside_handoff(tq_raw, || {
                assert!(sparse_gate.try_snapshot().is_some(), "compaction may start");
                assert!(!super::super::super::real::in_sparse_submit_handoff());
                assert!(tracked(), "what the submit writes stays where it is");
            });
            assert!(super::super::super::real::in_sparse_submit_handoff() && tracked());
            drop(guarded_kickoff);
            assert!(!super::super::super::real::in_sparse_submit_handoff() && !tracked());
            RAN_BEHIND.lock().unwrap().remove(&tq_raw);
            super::super::super::queue_submit::release(tq_raw, || 0);
            let mut s = state_lock.lock().unwrap().take().unwrap();
            assert_eq!(read_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64), 0x1122_3344);
            assert_eq!(read_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64), 0x5566_7788);
            finish_queues(&s);
        }

        // Subtest B: Remap armed and committed AFTER Kickoff prepare, covering BOTH prior-split
        // and current chunks AND failed covering `Wait` retries (verifying rollback, zero
        // unordered executes, recovery on retry, and fail-closed error after bounded retries).
        {
            let (base, mut s) = test_state_with_reserved(POOL_TILES as usize * 2);
            let _free = FreeBase(base);

            s.ensure_mapped(base, (POOL_TILES as usize + 2) * TILE, |_| (0, 0));
            s.flush_pending();
            s.fill.clear();
            s.to_zero.clear();
            s.wait_for(s.value);

            let va_a = base + (POOL_TILES as usize) * TILE;
            let va_b = base + (POOL_TILES as usize + 1) * TILE;
            let dst_pool = s.mapped[&base].pool.0;
            assert_ne!(s.mapped[&va_a].pool.0, dst_pool);

            s.decommit_range(base, 4 * TILE);
            assert!(s.flush_parked_for(&[], &[], false));
            {
                let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: Vec::new(),
                });
                settle_quarantined(&mut s);
            }
            s.free.drain_cooling_with(&mut s.cooling, std::time::Instant::now(), std::time::Duration::ZERO);

            let res = s.windows[0].1.clone();
            write_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64, 0x99AA_BBCC);
            write_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64, 0xDDEE_FF11);

            let title_q: ID3D12CommandQueue = s
                .dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                .expect("kickoff title queue B");
            let tq_raw = title_q.as_raw() as usize;

            let prepared_remap_gen = super::super::super::real::current_sparse_remap_gen();
            let state_lock = Mutex::new(Some(s));
            let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
            let mut look = None;
            let prep_outcome = before_execute_locked(
                &state_lock,
                &title_q,
                &[],
                PAGE,
                tq_raw,
                std::time::Instant::now(),
                None,
                &mut look,
                &mut uploads,
                &mut timing,
            );
            let _ = timing.finish();
            drop(uploads.take());
            assert_eq!(prep_outcome, PreparationOutcome::Ready);

            // Arm and commit a pool migration AFTER Kickoff prepare.
            let (prepared_val, vnew_1, gen_after_1) = {
                let mut g = state_lock.lock().unwrap();
                let s = g.as_mut().unwrap();
                let v_old = s.value;
                let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker fence");
                let _unblock = SignalOnDrop(blocker.clone(), 1);
                let done = super::super::super::real::fence_completed(&s.fence);
                let empty_dirty = FxHashSet::default();
                let out_arm = s.compact_and_migrate_pools_with(
                    None,
                    &empty_dirty,
                    done,
                    true,
                    false,
                    SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                    true,
                    || super::super::super::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: vec![(blocker.clone(), 1)],
                    },
                );
                assert_eq!(out_arm, CompactionOutcome::default());
                assert!(s.free.has_pending_migration());

                blocker.Signal(1).expect("signal blocker");
                let out_commit = s.poll_pending_pool_migration_with(done, false, || {
                    super::super::super::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: Vec::new(),
                    }
                });
                assert_eq!(
                    out_commit,
                    CompactionOutcome { compacted_l1: 2, migrated_l0: 0, unordered: false }
                );
                assert_eq!(s.mapped[&va_a].pool.0, dst_pool);
                assert_eq!(s.mapped[&va_b].pool.0, dst_pool);
                let v_new = s.value;
                assert!(v_new > v_old);
                let g_new = super::super::super::real::current_sparse_remap_gen();
                assert!(g_new > prepared_remap_gen);
                (v_old, v_new, g_new)
            };

            // 1. Prior-split chunk: covering `Wait(vnew_1)` fails twice (rolling back `s.waited`
            //    to `prepared_val` each time with zero unordered executes), then succeeds via real
            //    `native_queue_wait` on retry 2 so the prior-split chunk executes exactly once.
            let mut prior_wait_vals = Vec::new();
            let mut prior_yields = 0usize;
            let mut prior_execs = 0usize;
            let prior_res = super::super::super::real::submit_ordered_in_queue_turn_with(
                tq_raw,
                super::super::super::real::SUBMIT_ORDERING_MAX_RETRIES,
                || true,
                || {
                    verify_or_rewait_before_execute_with(
                        &state_lock,
                        &title_q,
                        prepared_remap_gen,
                        prepared_val,
                        |q, fence, val| {
                            prior_wait_vals.push(val);
                            if prior_wait_vals.len() <= 2 {
                                false
                            } else {
                                super::super::super::real::native_queue_wait(q, fence, val).is_ok()
                            }
                        },
                    )
                },
                || false,
                || {
                    prior_yields += 1;
                },
                || {
                    prior_execs += 1;
                },
            );
            assert_eq!(prior_res, Ok(()));
            assert_eq!(prior_wait_vals, vec![vnew_1, vnew_1, vnew_1]);
            assert_eq!(prior_yields, 2);
            assert_eq!(prior_execs, 1);
            {
                let g = state_lock.lock().unwrap();
                let s = g.as_ref().unwrap();
                assert_eq!(s.waited.get(&tq_raw).copied(), Some(vnew_1));
                assert_eq!(ran_behind_for(tq_raw).map(|r| r.1), Some(vnew_1));
            }

            // 2. Current chunk: a second remap advances `s.fence` to `vnew_2` between prior-split
            //    and current chunk. Persistent failed covering `Wait(vnew_2)` across all bounded
            //    retries MUST return `Err(SubmitOrderingFailure::Sparse)` (explicit stop), roll
            //    back `s.waited` to `vnew_1`, and emit ZERO unordered executes.
            let vnew_2 = {
                let mut g = state_lock.lock().unwrap();
                let s = g.as_mut().unwrap();
                let next = s.value + 1;
                super::super::super::real::native_queue_signal(&s.queue, &s.fence, next)
                    .expect("signal sparse fence for second remap");
                s.value = next;
                s.free.last_remap_val = next;
                let _ = super::super::super::real::note_sparse_remap_committed();
                next
            };

            let mut cur_fail_waits = Vec::new();
            let mut cur_fail_yields = 0usize;
            let mut cur_execs = 0usize;
            let cur_fail_res = super::super::super::real::submit_ordered_in_queue_turn_with(
                tq_raw,
                super::super::super::real::SUBMIT_ORDERING_MAX_RETRIES,
                || true,
                || {
                    verify_or_rewait_before_execute_with(
                        &state_lock,
                        &title_q,
                        gen_after_1,
                        vnew_1,
                        |_, _, val| {
                            cur_fail_waits.push(val);
                            false
                        },
                    )
                },
                || false,
                || {
                    cur_fail_yields += 1;
                },
                || {
                    cur_execs += 1;
                },
            );
            assert_eq!(cur_fail_res, Err(super::super::super::real::SubmitOrderingFailure::Sparse));
            assert_eq!(
                cur_fail_waits,
                vec![vnew_2; super::super::super::real::SUBMIT_ORDERING_MAX_RETRIES + 1]
            );
            assert_eq!(cur_fail_yields, super::super::super::real::SUBMIT_ORDERING_MAX_RETRIES);
            assert_eq!(cur_execs, 0, "persistent Wait failure must never execute current chunk unordered");
            {
                let g = state_lock.lock().unwrap();
                let s = g.as_ref().unwrap();
                assert_eq!(
                    s.waited.get(&tq_raw).copied(),
                    Some(vnew_1),
                    "failed current-chunk Wait(vnew_2) must roll back s.waited to vnew_1"
                );
            }

            // Once covering `Wait(vnew_2)` succeeds on retry, current chunk executes strictly once.
            let mut cur_recover_waits = Vec::new();
            let cur_ok_res = super::super::super::real::submit_ordered_in_queue_turn_with(
                tq_raw,
                super::super::super::real::SUBMIT_ORDERING_MAX_RETRIES,
                || true,
                || {
                    verify_or_rewait_before_execute_with(
                        &state_lock,
                        &title_q,
                        gen_after_1,
                        vnew_1,
                        |q, fence, val| {
                            cur_recover_waits.push(val);
                            if cur_recover_waits.len() == 1 {
                                false
                            } else {
                                super::super::super::real::native_queue_wait(q, fence, val).is_ok()
                            }
                        },
                    )
                },
                || false,
                || {},
                || {
                    cur_execs += 1;
                },
            );
            assert_eq!(cur_ok_res, Ok(()));
            assert_eq!(cur_recover_waits, vec![vnew_2, vnew_2]);
            assert_eq!(cur_execs, 1);
            {
                let g = state_lock.lock().unwrap();
                let s = g.as_ref().unwrap();
                assert_eq!(s.waited.get(&tq_raw).copied(), Some(vnew_2));
                assert_eq!(ran_behind_for(tq_raw).map(|r| r.1), Some(vnew_2));
            }

            RAN_BEHIND.lock().unwrap().remove(&tq_raw);
            super::super::super::queue_submit::release(tq_raw, || 0);
            let mut s = state_lock.lock().unwrap().take().unwrap();
            s.wait_for(s.value);
            assert_eq!(read_global_res_u32(&mut s, &res, (POOL_TILES as usize * TILE) as u64), 0x99AA_BBCC);
            assert_eq!(read_global_res_u32(&mut s, &res, ((POOL_TILES as usize + 1) * TILE) as u64), 0xDDEE_FF11);
            finish_queues(&s);
        }
    }
}

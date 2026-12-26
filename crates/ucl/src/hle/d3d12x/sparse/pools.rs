//! Video-memory pool heaps, tile mapping/unmapping, poisoning, materialization, and quarantine/parked retirement.

use super::*;

/// Default minimum percentage of free tiles in an `L1` sparse pool (`>= 75%` free, i.e.
/// `>= 48` of `64` tiles free / `<= 16` live tiles remaining) before draining compaction compacts
/// its remaining live tiles into another partially-full `L1` pool (or `L0` if cold) so the entire
/// 4 MiB `L1` heap returns to the OS (`UCL_SPARSE_DRAIN_FREE_PCT`, default `75`).
pub(super) const SPARSE_DRAIN_FREE_PCT_DEFAULT: usize = 75;
/// Lowered draining free-tile percentage active under local VRAM pressure when
/// `UCL_SPARSE_DRAIN_FREE_PCT` is not explicitly overridden.
pub(super) const SPARSE_DRAIN_FREE_PCT_PRESSURE: usize = 40;
/// Local VRAM usage threshold (`2 GiB`) at or above which `UCL_SPARSE_L0_MIGRATE=1` proactively
/// places eligible non-GPU-written sparse mirrors directly into dedicated `L0` heaps.
pub(super) const SPARSE_DIRECT_L0_PROACTIVE_LOCAL_BYTES: u64 = 2 << 30;

/// Default minimum submit age since `TileEntry::last_used_submit` before a non-GPU-written `L1`
/// sparse tile is considered cold for lossless `L1 -> L0` migration
/// (`UCL_SPARSE_MIGRATE_COLD_SUBMITS`, default `32`).
pub(super) const SPARSE_MIGRATE_COLD_SUBMITS_DEFAULT: u64 = 32;

/// Maximum tiles compacted or migrated during a single title submit pass (4 MiB = 1 pool).
pub(super) const SPARSE_MIGRATE_SUBMIT_BATCH_MAX: usize = POOL_TILES as usize;

/// Maximum tiles compacted or migrated during a background pressure reclaim pass (4 MiB = 1 pool).
const SPARSE_MIGRATE_RECLAIM_BATCH_MAX: usize = POOL_TILES as usize;

/// Expanded background reclaim batch cap (16 MiB = 4 pools) used ONLY when opt-in
/// `UCL_SPARSE_L0_MIGRATE=1` is enabled.
const SPARSE_MIGRATE_L0_RECLAIM_BATCH_MAX: usize = 4 * POOL_TILES as usize;

#[inline]
fn reclaim_migrate_batch_max() -> usize {
    if sparse_l0_migrate_enabled() {
        SPARSE_MIGRATE_L0_RECLAIM_BATCH_MAX
    } else {
        SPARSE_MIGRATE_RECLAIM_BATCH_MAX
    }
}

/// Minimum submits between periodic compaction/migration arm scans on title submits.
pub(super) const SPARSE_COMPACT_SUBMIT_CADENCE: u64 = 4;

/// Minimum wall-clock interval between sparse compaction/migration scans on title submits so
/// high-frequency submit loops never stall `refresh` re-scanning `State::mapped`.
pub(super) const SPARSE_COMPACT_SUBMIT_MIN_INTERVAL: std::time::Duration =
    std::time::Duration::from_millis(500);

/// Minimum wall-clock interval between background reclaim compaction/migration scans.
const SPARSE_COMPACT_RECLAIM_MIN_INTERVAL: std::time::Duration =
    std::time::Duration::from_millis(250);

/// Per-call wall-clock scan budget for sparse compaction/migration on title submits (`<= 2 ms`).
pub(super) const SPARSE_COMPACT_SUBMIT_MAX_WALL: std::time::Duration =
    std::time::Duration::from_millis(2);

/// Per-call wall-clock scan budget for sparse compaction/migration on background reclaim (`<= 4 ms`).
const SPARSE_COMPACT_RECLAIM_MAX_WALL: std::time::Duration =
    std::time::Duration::from_millis(4);

/// Maximum wall time an armed Phase-1 migration checkpoint stays alive before expiring cleanly.
const PENDING_MIGRATION_TTL: std::time::Duration = std::time::Duration::from_secs(5);

/// Maximum consecutive transient failures (`scan_deadline` timeout, busy handoff snapshot, or
/// blocked-VA lock contention) before deferred submit-origin compaction clears `due` until the
/// next submit cadence re-arms it.
pub(super) const MAX_DEFERRED_SUBMIT_RETRIES: u32 = 8;

/// Maximum eligible source pools scanned in one bounded-deadline window when `L0` migration makes
/// many pools eligible simultaneously; rotates via `FreePools::scan_pool_cursor`.
const SPARSE_COMPACT_SCAN_POOL_WINDOW: usize = 64;

/// Minimum interval between periodic background-reclaim sparse compaction summary logs.
const SPARSE_COMPACT_RECLAIM_LOG_INTERVAL: std::time::Duration =
    std::time::Duration::from_secs(10);

static RECLAIM_LOCK_MISSED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn reclaim_lock_missed_count() -> u64 {
    RECLAIM_LOCK_MISSED.load(Ordering::Relaxed)
}

pub(super) fn parse_sparse_compact_enabled(raw: Option<&str>) -> bool {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"),
        None => false,
    }
}

pub(super) fn parse_sparse_drain_free_pct(raw: Option<&str>) -> usize {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return SPARSE_DRAIN_FREE_PCT_DEFAULT;
    };
    match s.parse::<usize>() {
        Ok(0) | Err(_) => SPARSE_DRAIN_FREE_PCT_DEFAULT,
        Ok(pct) => pct.min(99),
    }
}

pub(super) fn parse_sparse_drain_free_pct_override(raw: Option<&str>) -> Option<usize> {
    let s = raw.map(str::trim).filter(|s| !s.is_empty())?;
    match s.parse::<usize>() {
        Ok(0) | Err(_) => None,
        Ok(pct) => Some(pct.min(99)),
    }
}

pub(super) const fn effective_sparse_drain_free_pct(
    env_override: Option<usize>,
    local_pressure: bool,
) -> usize {
    match env_override {
        Some(pct) => pct,
        None if local_pressure => SPARSE_DRAIN_FREE_PCT_PRESSURE,
        None => SPARSE_DRAIN_FREE_PCT_DEFAULT,
    }
}

pub(super) fn parse_sparse_l0_migrate_enabled(raw: Option<&str>) -> bool {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"),
        None => false,
    }
}

pub(super) fn parse_sparse_migrate_cold_submits(raw: Option<&str>) -> u64 {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return SPARSE_MIGRATE_COLD_SUBMITS_DEFAULT;
    };
    s.parse::<u64>().unwrap_or(SPARSE_MIGRATE_COLD_SUBMITS_DEFAULT)
}

pub(super) fn sparse_compact_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_SPARSE_COMPACT_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("UCL_SPARSE_COMPACT").ok();
        parse_sparse_compact_enabled(raw.as_deref())
    })
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn sparse_drain_free_pct() -> usize {
    static PCT: OnceLock<usize> = OnceLock::new();
    *PCT.get_or_init(|| {
        let raw = std::env::var("UCL_SPARSE_DRAIN_FREE_PCT").ok();
        parse_sparse_drain_free_pct(raw.as_deref())
    })
}

fn configured_sparse_drain_free_pct_override() -> Option<usize> {
    static PCT: OnceLock<Option<usize>> = OnceLock::new();
    *PCT.get_or_init(|| {
        let raw = std::env::var("UCL_SPARSE_DRAIN_FREE_PCT").ok();
        parse_sparse_drain_free_pct_override(raw.as_deref())
    })
}

pub(super) fn sparse_l0_migrate_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("UCL_SPARSE_L0_MIGRATE").ok();
        parse_sparse_l0_migrate_enabled(raw.as_deref())
    })
}

pub(super) fn sparse_migrate_cold_submits() -> u64 {
    #[cfg(test)]
    if let Some(ov) = TEST_SPARSE_COLD_SUBMITS_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static AGE: OnceLock<u64> = OnceLock::new();
    *AGE.get_or_init(|| {
        let raw = std::env::var("UCL_SPARSE_MIGRATE_COLD_SUBMITS").ok();
        parse_sparse_migrate_cold_submits(raw.as_deref())
    })
}

pub(super) fn parse_gpu_written_mirror_pin_enabled(raw: Option<&str>) -> bool {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"),
        None => false,
    }
}

/// Opt-in flag (`UCL_GPU_WRITTEN_MIRROR_PIN=1`, default OFF): pins GPU-written mirror tiles
/// against cold-cap eviction and stale whole-tile CPU refills until synchronized CPU overwrite or
/// generation retirement.
pub(super) fn gpu_written_mirror_pin_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_GPU_WRITTEN_MIRROR_PIN_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("UCL_GPU_WRITTEN_MIRROR_PIN").ok();
        let on = parse_gpu_written_mirror_pin_enabled(raw.as_deref());
        if on {
            crate::xlog_info!(
                "sparse: UCL_GPU_WRITTEN_MIRROR_PIN=1 (GPU-written mirror tiles pinned against cold eviction and stale CPU refill)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_SPARSE_COMPACT_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(super) static TEST_SPARSE_L0_MIGRATE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(super) static TEST_SPARSE_COLD_SUBMITS_OVERRIDE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    pub(super) static TEST_ALLOW_L0_MIGRATE_HEAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static TEST_GPU_WRITTEN_MIRROR_PIN_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Memory pool tier of a 4 MiB sparse tile pool heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PoolTier {
    L1,
    L0,
}

/// Snapshot of one candidate tile armed in Phase 1 awaiting prior GPU work completion before
/// Phase 2 copies its bytes and atomically remaps its window VA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ArmedMigrationTile {
    pub(super) va: usize,
    pub(super) src_tile: (u32, u32),
    pub(super) sent_rev: u64,
    pub(super) gen: u32,
    pub(super) holes: u16,
    pub(super) last_used_submit: u64,
    pub(super) gpu_written: bool,
    pub(super) to_l0: bool,
}

/// Whole-pool migration/compaction plan: all tiles in `tiles` belong to `src_heap`. If ANY tile
/// changes or becomes unmovable before Phase 2 commits, the entire pool is skipped fail-closed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ArmedPoolPlan {
    pub(super) src_heap: u32,
    pub(super) armed_free_tiles: usize,
    pub(super) tiles: Vec<ArmedMigrationTile>,
}

/// Pure per-pool candidate summary consumed by `select_pool_compaction_and_migration_plans`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PoolCandidateSummary {
    pub(super) heap: u32,
    pub(super) free_tiles: usize,
    pub(super) unmovable_tiles: usize,
    pub(super) cold_tiles: Vec<ArmedMigrationTile>,
    pub(super) warm_tiles: Vec<ArmedMigrationTile>,
}

/// Caller origin that armed a Phase-1 sparse pool compaction/migration plan, split in telemetry
/// so logs immediately distinguish submit-armed parks from reclaim-armed parks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ArmOrigin {
    Submit,
    Reclaim,
}

/// Per-`ArmOrigin` sparse compaction/migration diagnostic counters so runs with zero armed or
/// committed plans still expose exact attempt, skip, timeout, and no-candidate breakdowns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct OriginCompactStats {
    pub(super) attempts: u64,
    pub(super) skipped_budget: u64,
    pub(super) skipped_busy: u64,
    pub(super) scan_timeouts: u64,
    pub(super) no_candidates: u64,
    pub(super) armed_plans: u64,
    pub(super) committed_tiles: u64,
    pub(super) aborted_tiles: u64,
}

/// Resumable incremental scan state persisted across `scan_deadline` timeouts so partial scans
/// resume from the exact `BTreeMap` VA cursor in `State::runs` (and mirror phase) instead of
/// restarting at tile 0 and aborting after 1024 entries.
struct ResumableCompactScan {
    mapping_epoch: u64,
    link_epoch: u64,
    pools_len: usize,
    mapped_len: usize,
    mirrored: usize,
    demoted_lazy: usize,
    compact_l1: bool,
    migrate_l0: bool,
    drain_free_pct: usize,
    next_run_va: Option<usize>,
    runs_done: bool,
    mirror_vas: Vec<usize>,
    mirror_idx: usize,
    seen_in_mapped: usize,
    chunks: u32,
    dirty_excluded_any: bool,
    window_used: bool,
    next_pool_cursor: usize,
    remaining_candidates: usize,
    candidates: Vec<Option<PoolCandidateSummary>>,
    l1_dest_pools: Vec<(u32, usize)>,
}

/// Phase-1 arming mode for `State::compact_and_migrate_pools_with_policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CompactArmMode {
    /// Poll an existing parked plan only; never arm a new plan.
    PollOnly,
    /// Commit immediately in-place when all prior GPU work is already complete (`ready_now`),
    /// but NEVER snapshot the handoff gate or park a `PendingMigration` before the current
    /// submission enters `note_sparse_prepared_for_submit`. When prior GPU work is still in flight
    /// (`!ready_now`), records `FreePools::deferred_submit_compact_due` so post-handoff
    /// maintenance arms a fresh snapshot strictly AFTER this submit's handoff scope has closed.
    ImmediateOrDeferPark,
    /// Full Phase-1 arming: commit immediately if `ready_now`, else snapshot
    /// `handoff_gate.try_snapshot()` and park a `PendingMigration` for Phase-2 polling.
    ArmAndPark,
}

/// Pure wall-clock cooldown gate for sparse compaction/migration scans.
#[inline]
pub(super) fn should_run_sparse_compact_scan(
    last_at: Option<std::time::Instant>,
    now: std::time::Instant,
    min_interval: std::time::Duration,
) -> bool {
    last_at.is_none_or(|t| now.saturating_duration_since(t) >= min_interval)
}

/// Phase-1 armed compaction/migration batch waiting for all active/retiring title queues that
/// submitted work prior to arming to pass their completion marks (never issuing
/// `sparse_queue.Wait(title_queue)`, guaranteeing zero cross-queue deadlocks).
pub(super) struct PendingMigration {
    pub(super) pools: Vec<ArmedPoolPlan>,
    pub(super) behind: Behind,
    pub(super) armed_at: std::time::Instant,
    pub(super) armed_submit: u64,
    /// `CompactionHandoffGate` snapshot captured when Phase 1 armed; Phase 2 aborts fail-closed
    /// if any reader is in (or crossed) the post-`before_execute` -> pre-`Execute` handoff window.
    pub(super) armed_handoff_epoch: u64,
    /// Origin (`Submit` vs `Reclaim`) that armed this parked plan.
    pub(super) origin: ArmOrigin,
}

/// Pure check whether a sparse tile qualifies as cold for lossless `L1 -> L0` migration
/// (never GPU-written and untouched for at least `cold_submit_age` submits).
pub(super) const fn is_tile_cold_for_l0_migration(
    gpu_written: bool,
    last_used_submit: u64,
    current_submit: u64,
    cold_submit_age: u64,
) -> bool {
    !gpu_written && current_submit.saturating_sub(last_used_submit) >= cold_submit_age
}

/// Pure check whether an `L1` sparse pool qualifies for draining compaction (`>= min_free_pct`%
/// free, zero unmovable tiles, and at least 1 movable live tile remaining).
pub(super) const fn is_pool_draining_candidate(
    free_tiles: usize,
    unmovable_tiles: usize,
    movable_tiles: usize,
    min_free_pct: usize,
) -> bool {
    unmovable_tiles == 0
        && movable_tiles > 0
        && free_tiles < POOL_TILES as usize
        && free_tiles.saturating_mul(100) >= (POOL_TILES as usize).saturating_mul(min_free_pct)
}

/// Pure fail-closed validation check run in Phase 2 right before copying and remapping an armed
/// tile: aborts if the tile was concurrently written, unmapped, holed, re-mirrored, pinned,
/// aliased, or targeted by an in-flight GPU write since Phase 1 armed it.
pub(super) fn validate_armed_tile_unchanged(
    armed: &ArmedMigrationTile,
    current: Option<((u32, u32), u64, u32, u16, u64, bool)>,
    is_blocked: bool,
) -> bool {
    if is_blocked {
        return false;
    }
    let Some((pool, sent_rev, gen, holes, last_used_submit, gpu_written)) = current else {
        return false;
    };
    if pool != armed.src_tile
        || sent_rev != armed.sent_rev
        || gen != armed.gen
        || holes != armed.holes
        || last_used_submit != armed.last_used_submit
    {
        return false;
    }
    if gpu_written && !armed.gpu_written {
        return false;
    }
    if armed.to_l0 && gpu_written {
        return false;
    }
    true
}

/// Pure whole-pool planner for (a) draining heavily-free `L1` pools (`>= drain_min_free_pct`%
/// free) into fuller partial `L1` pools (or `L0` for cold tiles when `migrate_l0_enabled`) and
/// (b) lossless cold `L1 -> L0` pool migration so full 4 MiB `L1` heaps free back to the OS.
///
/// Guarantees:
/// - Every returned `ArmedPoolPlan` empties its entire `src_heap` (never half-drains a pool).
/// - Never picks a pool that is simultaneously a destination in the same pass.
/// - Never allocates into all-free `L1` pools (leaves empty `L1` pools intact for OS retirement).
pub(super) fn select_pool_compaction_and_migration_plans(
    summaries: &[PoolCandidateSummary],
    compact_l1_enabled: bool,
    drain_min_free_pct: usize,
    migrate_l0_enabled: bool,
    max_tiles: usize,
    max_l0_tiles: usize,
) -> Vec<ArmedPoolPlan> {
    if max_tiles == 0 || (!compact_l1_enabled && !migrate_l0_enabled) {
        return Vec::new();
    }
    let mut l1_dest_free: FxHashMap<u32, usize> = FxHashMap::default();
    for p in summaries {
        if p.free_tiles > 0 && p.free_tiles < POOL_TILES as usize {
            l1_dest_free.insert(p.heap, p.free_tiles);
        }
    }
    let mut chosen_sources: FxHashSet<u32> = FxHashSet::default();
    let mut chosen_dests: FxHashSet<u32> = FxHashSet::default();
    let mut tiles_budget = max_tiles;
    let mut l0_budget = if migrate_l0_enabled { max_l0_tiles.min(max_tiles) } else { 0 };
    let mut plans: Vec<ArmedPoolPlan> = Vec::new();

    let reserve_l1_dest = |need: usize,
                           src_heap: u32,
                           l1_dest_free: &mut FxHashMap<u32, usize>,
                           chosen_sources: &FxHashSet<u32>,
                           chosen_dests: &mut FxHashSet<u32>|
     -> bool {
        if need == 0 {
            return true;
        }
        let mut dests: Vec<(usize, u32)> = l1_dest_free
            .iter()
            .filter(|(&h, &free)| h != src_heap && !chosen_sources.contains(&h) && free > 0)
            .map(|(&h, &free)| (free, h))
            .collect();
        let total_avail: usize = dests.iter().map(|&(free, _)| free).sum();
        if total_avail < need {
            return false;
        }
        // Pack fullest partial L1 pools first (smallest free count, lowest heap index on ties).
        dests.sort_unstable();
        let mut rem = need;
        for (free, h) in dests {
            if rem == 0 {
                break;
            }
            let take = rem.min(free);
            if let Some(slot) = l1_dest_free.get_mut(&h) {
                *slot = slot.saturating_sub(take);
            }
            chosen_dests.insert(h);
            rem -= take;
        }
        true
    };

    // Pass A: Drain heavily-free fragmented L1 pools (`>= drain_min_free_pct`% free).
    if compact_l1_enabled {
        let mut draining: Vec<&PoolCandidateSummary> = summaries
            .iter()
            .filter(|p| {
                is_pool_draining_candidate(
                    p.free_tiles,
                    p.unmovable_tiles,
                    p.cold_tiles.len() + p.warm_tiles.len(),
                    drain_min_free_pct,
                )
            })
            .collect();
        draining.sort_unstable_by_key(|p| (p.cold_tiles.len() + p.warm_tiles.len(), p.heap));
        for p in draining {
            if chosen_dests.contains(&p.heap) {
                continue;
            }
            let live_count = p.cold_tiles.len() + p.warm_tiles.len();
            if live_count == 0 || live_count > tiles_budget {
                continue;
            }
            let use_l0 = if l0_budget > 0 { p.cold_tiles.len().min(l0_budget) } else { 0 };
            let need_l1 = live_count.saturating_sub(use_l0);
            if !reserve_l1_dest(need_l1, p.heap, &mut l1_dest_free, &chosen_sources, &mut chosen_dests) {
                continue;
            }
            l1_dest_free.remove(&p.heap);
            chosen_sources.insert(p.heap);
            let mut tiles = Vec::with_capacity(live_count);
            for (i, t) in p.cold_tiles.iter().enumerate() {
                let mut entry = *t;
                entry.to_l0 = i < use_l0;
                tiles.push(entry);
            }
            for t in &p.warm_tiles {
                let mut entry = *t;
                entry.to_l0 = false;
                tiles.push(entry);
            }
            tiles_budget -= live_count;
            l0_budget -= use_l0;
            plans.push(ArmedPoolPlan { src_heap: p.heap, armed_free_tiles: p.free_tiles, tiles });
        }
    }

    // Pass B: Whole-pool lossless cold `L1 -> L0` migration (pure cold pools first, then hybrid
    // pools whose few warm tiles compact into existing non-source partial L1 pools).
    if migrate_l0_enabled && l0_budget > 0 && tiles_budget > 0 {
        let mut cold_pools: Vec<&PoolCandidateSummary> = summaries
            .iter()
            .filter(|p| {
                p.unmovable_tiles == 0
                    && !p.cold_tiles.is_empty()
                    && !chosen_sources.contains(&p.heap)
                    && !chosen_dests.contains(&p.heap)
            })
            .collect();
        cold_pools.sort_unstable_by_key(|p| (p.warm_tiles.len(), p.cold_tiles.len(), p.heap));
        for p in cold_pools {
            if chosen_dests.contains(&p.heap) {
                continue;
            }
            let cold_n = p.cold_tiles.len();
            let warm_n = p.warm_tiles.len();
            let live_count = cold_n + warm_n;
            if live_count > tiles_budget || cold_n > l0_budget {
                continue;
            }
            if !reserve_l1_dest(warm_n, p.heap, &mut l1_dest_free, &chosen_sources, &mut chosen_dests) {
                continue;
            }
            l1_dest_free.remove(&p.heap);
            chosen_sources.insert(p.heap);
            let mut tiles = Vec::with_capacity(live_count);
            for t in &p.cold_tiles {
                let mut entry = *t;
                entry.to_l0 = true;
                tiles.push(entry);
            }
            for t in &p.warm_tiles {
                let mut entry = *t;
                entry.to_l0 = false;
                tiles.push(entry);
            }
            tiles_budget -= live_count;
            l0_budget -= cold_n;
            plans.push(ArmedPoolPlan { src_heap: p.heap, armed_free_tiles: p.free_tiles, tiles });
        }
    }

    plans
}

fn aliasing_barrier_all() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                pResourceAfter: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// Drop GPU-completed retired `L0` sparse pool heaps and untrack them from `sparse_live_l0_bytes`
/// strictly outside `STATE`.
pub(super) fn drop_retired_l0_heaps(heaps: Vec<ID3D12Heap>, raws: Vec<usize>) {
    for raw in raws {
        super::super::vram::untrack_sparse_l0_resource(raw);
    }
    drop(heaps);
}

/// Outcome of a `compact_and_migrate_pools_with` or `poll_pending_pool_migration_with` pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CompactionOutcome {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) compacted_l1: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) migrated_l0: usize,
    /// True when a copy or post-remap fence signal failed unordered (or `uploads_ordered` was
    /// already false), requiring callers to fail closed without issuing a queue `Wait`.
    pub(super) unordered: bool,
}

/// Per-submit staged GPU-written mirror tile changes, committed on submit success and rolled back
/// cleanly on `Restart`, `Wait`, non-`Ready`, `!uploads_ordered`, or `native_queue_wait` failure.
#[derive(Default)]
pub(super) struct StagedMirrorGpuWrite {
    pub(super) newly_seen: Vec<usize>,
    pub(super) newly_pinned: Vec<(usize, u32)>,
    pub(super) newly_marked_entry: Vec<usize>,
    pub(super) mirror_write_asks: Vec<WriteAsk>,
    pub(super) uav_req_delta: u64,
    pub(super) uav_map_delta: u64,
    pub(super) uav_fill_delta: u64,
    pub(super) uav_ord_delta: u64,
}

/// GPU-written mirror tile tracking hosted inside `FreePools`:
/// - Always counts `gpu_written_refills` (stale CPU refills over previously GPU-written mirror tiles)
///   and submit-time distinct root-UAV tile telemetry (`requested / mapped / filled / ordered`).
/// - Under opt-in `UCL_GPU_WRITTEN_MIRROR_PIN=1`, pins GPU-written mirror tiles by `(tile_va, gen)`
///   to block cold-cap eviction and stale whole-tile CPU refills while allowing partial-tile
///   neighbor dirty updates, synchronized CPU overwrites, and generation retirement.
#[derive(Default)]
pub(super) struct MirrorGpuWriteState {
    pub(super) seen_gpu_written: FxHashSet<usize>,
    pub(super) pinned_committed: FxHashMap<usize, u32>,
    pub(super) pinned_staged: FxHashMap<usize, u32>,
    pub(super) gpu_written_refills: u64,
    pub(super) gpu_written_refills_prevented: u64,
    pub(super) uav_tiles_requested: u64,
    pub(super) uav_tiles_mapped: u64,
    pub(super) uav_tiles_filled: u64,
    pub(super) uav_tiles_ordered: u64,
}

impl MirrorGpuWriteState {
    #[inline]
    pub(super) fn is_pinned(&self, w: usize) -> bool {
        self.pinned_committed.contains_key(&w) || self.pinned_staged.contains_key(&w)
    }

    #[inline]
    pub(super) fn is_gpu_written_or_pinned(&self, w: usize) -> bool {
        self.seen_gpu_written.contains(&w) || self.is_pinned(w)
    }

    #[inline]
    pub(super) fn retire_tile(&mut self, w: usize) {
        self.seen_gpu_written.remove(&w);
        self.pinned_committed.remove(&w);
        self.pinned_staged.remove(&w);
    }

    pub(super) fn retire_range(&mut self, start: usize, end: usize) {
        let touches = |w: usize| w < end && w.saturating_add(TILE) > start;
        self.seen_gpu_written.retain(|&w| !touches(w));
        self.pinned_committed.retain(|&w, _| !touches(w));
        self.pinned_staged.retain(|&w, _| !touches(w));
    }
}

/// Free pool tiles partitioned by pool heap so `reuse_tile` packs the fullest live heap that
/// still has a free tile instead of scattering allocations across nearly-empty pools that are
/// draining towards `State::retire_free_pools`. Also tracks per-pool `L1`/`L0` tiering,
/// lazily-created placed copy buffers, retired `L0` heaps, and Phase-1 armed migrations.
#[derive(Default)]
pub(super) struct FreePools {
    by_heap: Vec<Vec<u32>>,
    /// Memory pool tier for each pool index (`L1` local VRAM vs `L0` non-local RAM).
    /// Entries beyond `tier.len()` default to `PoolTier::L1`.
    tier: Vec<PoolTier>,
    /// Lazily created 4 MiB placed copy buffers per pool index for compaction/migration copies.
    copy_bufs: Vec<Option<ID3D12Resource>>,
    /// Placed copy buffers kept alive until `State::fence >= fence_val`.
    retiring_copy_bufs: Vec<(ID3D12Resource, u64)>,
    /// Retired `L0` pool heaps awaiting GPU completion (separate from `State::retired` so
    /// `take_tile` never reuses an `L0` heap for an `L1` allocation).
    pub(super) retired_l0: Vec<(ID3D12Heap, u64, std::time::Instant)>,
    /// Raw pointers of live `L0` pool heaps tracked in `vram::track_sparse_l0_resource`.
    tracked_l0_raws: Vec<usize>,
    /// Active Phase-1 armed migration checkpoint awaiting prior title queue completion.
    pending_migration: Option<PendingMigration>,
    /// Last `State::diag.submits` stamp when a compaction/migration scan ran.
    pub(super) last_compact_submit: u64,
    /// Last wall-clock timestamp when a submit-path compaction/migration scan ran.
    pub(super) last_compact_submit_at: Option<std::time::Instant>,
    /// Last wall-clock timestamp when a background reclaim compaction/migration scan ran.
    pub(super) last_compact_reclaim_at: Option<std::time::Instant>,
    /// Set when a submit-origin compaction pass sees candidate pools whose prior GPU work is still
    /// in flight (`!ready_now`), deferring Phase-1 parking to a fresh post-handoff snapshot so the
    /// triggering submission's own `note_sparse_prepared_for_submit` never self-invalidates it.
    pub(super) deferred_submit_compact_due: bool,
    /// Monotonic epoch bumped whenever `deferred_submit_compact_due` transitions `false -> true`
    /// or is re-armed after a transient worker failure, allowing `PostHandoffWakeLatch` to
    /// coalesce duplicate wakes for the same epoch while still re-waking after retries.
    pub(super) deferred_submit_compact_epoch: u64,
    /// Consecutive transient failures (`scan_deadline`, busy handoff gate, or blocked-VA lock) on
    /// deferred submit compaction; reset to `0` on fresh trigger, `no_candidates`, or arm/commit.
    pub(super) deferred_submit_compact_retries: u32,
    /// Round-robin pool cursor used when `scan_deadline` bounds a scan over many eligible pools.
    scan_pool_cursor: usize,
    /// Resumable in-progress scan state persisted across `scan_deadline` timeouts.
    partial_scan: Option<ResumableCompactScan>,
    /// Brief wall-clock backoff after an `L0` heap allocation is withheld or fails, preventing
    /// repeated `L0_WITHHELD_*` increments while capped.
    l0_backoff_until: Option<std::time::Instant>,
    /// Cumulative telemetry counters for compacted/migrated/immediate/parked/aborted tiles and drained pools.
    pub(super) compacted_l1_tiles: u64,
    pub(super) migrated_l0_tiles: u64,
    pub(super) migration_immediate_tiles: u64,
    pub(super) migration_parked_plans: u64,
    pub(super) migration_parked_plans_submit: u64,
    pub(super) migration_parked_plans_reclaim: u64,
    pub(super) migration_parked_committed_tiles: u64,
    pub(super) migration_parked_committed_tiles_submit: u64,
    pub(super) migration_parked_committed_tiles_reclaim: u64,
    pub(super) migration_aborted_tiles: u64,
    pub(super) migration_aborted_tiles_submit: u64,
    pub(super) migration_aborted_tiles_reclaim: u64,
    pub(super) pools_drained: u64,
    /// Full diagnostic counters split by `ArmOrigin`.
    pub(super) submit_stats: OriginCompactStats,
    pub(super) reclaim_stats: OriginCompactStats,
    /// Last logged `(snapshot_ok, snapshot_busy)` values from `sparse_handoff_gate_for(generation)`
    /// for computing per-checkpoint deltas distinct from `vram/pages.rs`'s handoff gate.
    last_logged_handoff_snap_ok: u64,
    last_logged_handoff_snap_busy: u64,
    /// Last wall-clock timestamp when background reclaim logged a compaction summary line.
    pub(super) last_reclaim_compact_log_at: Option<std::time::Instant>,
    /// Cached canonical `IUnknown` raw pointer of `State::dev` for zero-COM `serves_queue_with_gate`.
    pub(super) own_dev_iunknown: usize,
    /// Tiles whose copy or post-remap fence signal failed unordered: retained off the free list
    /// until device teardown so neither source nor destination tiles are ever recycled while a
    /// remap/copy has no covering GPU fence signal.
    pub(super) retained_unordered_tiles: Vec<(u32, u32)>,
    /// Cached `(state_generation, gate)` handle into `real.rs`'s sparse submission handoff gate.
    handoff_gate: Option<(u64, std::sync::Arc<super::super::real::CompactionHandoffGate>)>,
    /// Last sparse fence value (`Vnew`) published by a committed pool compaction/migration remap.
    pub(super) last_remap_val: u64,
    /// Global `SPARSE_REMAP_GEN` value recorded when `last_remap_val` committed (`0` = none yet).
    pub(super) remap_gen: u64,
    /// Total free tiles in `PoolTier::L1` heaps.
    pub(super) total: usize,
    /// Total free tiles in `PoolTier::L0` heaps.
    total_l0: usize,
    /// Mirror tiles allocated directly in `L0` under opt-in `UCL_SPARSE_L0_MIGRATE=1` pressure.
    pub(super) direct_l0_mirror_tiles: u64,
    /// GPU-written mirror tile telemetry & opt-in pin state.
    pub(super) mirror_gpu_writes: MirrorGpuWriteState,
}

impl Drop for FreePools {
    fn drop(&mut self) {
        if (sparse_compact_enabled() || sparse_l0_migrate_enabled() || self.has_any_compaction_activity())
            && (self.handoff_gate.is_some() || self.has_any_compaction_activity())
        {
            let l0_pools = self.tier.iter().filter(|&&t| t == PoolTier::L0).count();
            let line = self.format_compaction_summary("shutdown", l0_pools);
            crate::xlog_info!("{line}");
        }
        if let Some((gen, _)) = self.handoff_gate.take() {
            super::super::real::forget_sparse_handoff_gate(gen);
        }
        for raw in self.tracked_l0_raws.drain(..) {
            super::super::vram::untrack_sparse_l0_resource(raw);
        }
    }
}

impl FreePools {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn len(&self) -> usize {
        self.total
    }

    pub(super) fn is_empty(&self) -> bool {
        self.total == 0
    }

    #[inline]
    pub(super) fn is_l0(&self, h: usize) -> bool {
        self.tier.get(h).copied() == Some(PoolTier::L0)
    }

    #[inline]
    pub(super) fn is_l1(&self, h: usize) -> bool {
        !self.is_l0(h)
    }

    #[inline]
    pub(super) fn has_pending_migration(&self) -> bool {
        self.pending_migration.is_some()
    }

    #[inline]
    pub(super) fn has_deferred_submit_compact_due(&self) -> bool {
        self.deferred_submit_compact_due
    }

    #[inline]
    pub(super) fn mark_deferred_submit_compact_due(&mut self) {
        if !self.deferred_submit_compact_due {
            self.deferred_submit_compact_due = true;
            self.deferred_submit_compact_epoch =
                self.deferred_submit_compact_epoch.wrapping_add(1).max(1);
        }
        self.deferred_submit_compact_retries = 0;
    }

    #[inline]
    pub(super) fn take_deferred_submit_compact_due(&mut self) -> bool {
        std::mem::replace(&mut self.deferred_submit_compact_due, false)
    }

    /// Re-arm `deferred_submit_compact_due` after a transient worker failure (`scan_deadline`
    /// timeout, busy handoff snapshot, or blocked-VA lock contention), up to
    /// [`MAX_DEFERRED_SUBMIT_RETRIES`] consecutive failures.
    #[inline]
    pub(super) fn rearm_deferred_submit_compact_on_transient(&mut self) -> bool {
        self.deferred_submit_compact_retries =
            self.deferred_submit_compact_retries.saturating_add(1);
        if self.deferred_submit_compact_retries >= MAX_DEFERRED_SUBMIT_RETRIES {
            self.deferred_submit_compact_due = false;
            self.partial_scan = None;
            return false;
        }
        self.deferred_submit_compact_due = true;
        self.deferred_submit_compact_epoch =
            self.deferred_submit_compact_epoch.wrapping_add(1).max(1);
        true
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn has_partial_scan(&self) -> bool {
        self.partial_scan.is_some()
    }

    #[inline]
    pub(super) fn origin_stats_mut(&mut self, origin: ArmOrigin) -> &mut OriginCompactStats {
        match origin {
            ArmOrigin::Submit => &mut self.submit_stats,
            ArmOrigin::Reclaim => &mut self.reclaim_stats,
        }
    }

    #[inline]
    pub(super) fn note_migration_parked(&mut self, origin: ArmOrigin) {
        self.migration_parked_plans += 1;
        match origin {
            ArmOrigin::Submit => self.migration_parked_plans_submit += 1,
            ArmOrigin::Reclaim => self.migration_parked_plans_reclaim += 1,
        }
        self.origin_stats_mut(origin).armed_plans += 1;
    }

    #[inline]
    pub(super) fn note_migration_parked_committed(&mut self, origin: ArmOrigin, tiles: u64) {
        self.migration_parked_committed_tiles += tiles;
        match origin {
            ArmOrigin::Submit => self.migration_parked_committed_tiles_submit += tiles,
            ArmOrigin::Reclaim => self.migration_parked_committed_tiles_reclaim += tiles,
        }
        self.origin_stats_mut(origin).committed_tiles += tiles;
    }

    #[inline]
    pub(super) fn note_migration_immediate_committed(&mut self, origin: ArmOrigin, tiles: u64) {
        self.migration_immediate_tiles += tiles;
        self.origin_stats_mut(origin).committed_tiles += tiles;
    }

    #[inline]
    pub(super) fn note_migration_aborted(&mut self, origin: ArmOrigin, tiles: u64) {
        self.migration_aborted_tiles += tiles;
        match origin {
            ArmOrigin::Submit => self.migration_aborted_tiles_submit += tiles,
            ArmOrigin::Reclaim => self.migration_aborted_tiles_reclaim += tiles,
        }
        self.origin_stats_mut(origin).aborted_tiles += tiles;
    }

    #[inline]
    pub(super) fn has_any_compaction_activity(&self) -> bool {
        self.compacted_l1_tiles > 0
            || self.migrated_l0_tiles > 0
            || self.pools_drained > 0
            || self.migration_parked_plans > 0
            || self.migration_aborted_tiles > 0
            || self.submit_stats.attempts > 0
            || self.reclaim_stats.attempts > 0
            || self.submit_stats.skipped_budget > 0
            || self.reclaim_stats.skipped_budget > 0
            || self.submit_stats.scan_timeouts > 0
            || self.reclaim_stats.scan_timeouts > 0
    }

    /// Format a full sparse compaction diagnostic line including per-`ArmOrigin` attempt/skip/
    /// timeout/no-candidate counters, post-handoff wake counters, and separate
    /// `sparse_handoff_gate_for(generation)` snap `ok`/`busy` totals + deltas.
    pub(super) fn format_compaction_summary(&mut self, tag: &str, l0_pools: usize) -> String {
        let (snap_ok, snap_busy) = self
            .handoff_gate
            .as_ref()
            .map_or((0, 0), |(_, g)| g.snapshot_counts());
        let delta_ok = snap_ok.saturating_sub(self.last_logged_handoff_snap_ok);
        let delta_busy = snap_busy.saturating_sub(self.last_logged_handoff_snap_busy);
        self.last_logged_handoff_snap_ok = snap_ok;
        self.last_logged_handoff_snap_busy = snap_busy;
        let (wake_req, wake_ok, wake_busy) = submit::post_handoff_wake_stats();
        let lock_miss = reclaim_lock_missed_count();
        let sub = self.submit_stats;
        let rec = self.reclaim_stats;
        format!(
            "sparse pool compaction [{tag}]: drained {} L1 pools, compacted {} L1 tiles ({} MB), migrated {} cold tiles to L0 ({} MB), immediate {} tiles, parked {} plans (submit {}, reclaim {}; {} tiles committed [submit {}, reclaim {}]), aborted {} tiles (submit {}, reclaim {}), live L0 pools {} ({} MB); submit[att={} skip_bgt={} skip_busy={} timeout={} nocand={} armed={} comm={} abort={}] reclaim[att={} skip_bgt={} skip_busy={} timeout={} nocand={} armed={} comm={} abort={}]; wake[req={} ok={} busy={} due={} lock_miss={}]; sparse_handoff_snap[ok={}(+{}) busy={}(+{})]",
            self.pools_drained,
            self.compacted_l1_tiles,
            (self.compacted_l1_tiles as usize * TILE) >> 20,
            self.migrated_l0_tiles,
            (self.migrated_l0_tiles as usize * TILE) >> 20,
            self.migration_immediate_tiles,
            self.migration_parked_plans,
            self.migration_parked_plans_submit,
            self.migration_parked_plans_reclaim,
            self.migration_parked_committed_tiles,
            self.migration_parked_committed_tiles_submit,
            self.migration_parked_committed_tiles_reclaim,
            self.migration_aborted_tiles,
            self.migration_aborted_tiles_submit,
            self.migration_aborted_tiles_reclaim,
            l0_pools,
            (l0_pools * POOL_TILES as usize * TILE) >> 20,
            sub.attempts,
            sub.skipped_budget,
            sub.skipped_busy,
            sub.scan_timeouts,
            sub.no_candidates,
            sub.armed_plans,
            sub.committed_tiles,
            sub.aborted_tiles,
            rec.attempts,
            rec.skipped_budget,
            rec.skipped_busy,
            rec.scan_timeouts,
            rec.no_candidates,
            rec.armed_plans,
            rec.committed_tiles,
            rec.aborted_tiles,
            wake_req,
            wake_ok,
            wake_busy,
            u8::from(self.deferred_submit_compact_due),
            lock_miss,
            snap_ok,
            delta_ok,
            snap_busy,
            delta_busy,
        )
    }

    fn pending_migration_wait_info(
        &self,
        gate: std::sync::Arc<super::super::real::CompactionHandoffGate>,
    ) -> (
        Vec<(ID3D12Fence, u64)>,
        Option<(std::sync::Arc<super::super::real::CompactionHandoffGate>, u64)>,
        bool,
    ) {
        let Some(pm) = self.pending_migration.as_ref() else {
            return (Vec::new(), None, false);
        };
        let needs_advance = !pm.behind.ready_to_check();
        let marks = if needs_advance {
            Vec::new()
        } else {
            pm.behind
                .marks
                .iter()
                .filter(|(f, v)| !fence_reached(unsafe { super::super::real::fence_completed(f) }, *v))
                .cloned()
                .collect()
        };
        (marks, Some((gate, pm.armed_handoff_epoch)), needs_advance)
    }

    pub(super) fn heap_len(&self, h: usize) -> usize {
        self.by_heap.get(h).map_or(0, Vec::len)
    }

    pub(super) fn has_empty_heap(&self) -> bool {
        self.by_heap.iter().any(|tiles| tiles.len() >= POOL_TILES as usize)
    }

    fn add_heap_with_tier(&mut self, h: u32, tier: PoolTier) {
        let idx = h as usize;
        if idx >= self.by_heap.len() {
            self.by_heap.resize_with(idx + 1, Vec::new);
        }
        if idx >= self.tier.len() {
            self.tier.resize(idx + 1, PoolTier::L1);
        }
        if idx >= self.copy_bufs.len() {
            self.copy_bufs.resize_with(idx + 1, || None);
        }
        debug_assert!(self.by_heap[idx].is_empty());
        self.tier[idx] = tier;
        self.by_heap[idx] = (1..POOL_TILES).rev().collect();
        match tier {
            PoolTier::L1 => self.total += (POOL_TILES - 1) as usize,
            PoolTier::L0 => self.total_l0 += (POOL_TILES - 1) as usize,
        }
    }

    pub(super) fn retain_unordered_tile(&mut self, tile: (u32, u32)) {
        if !self.retained_unordered_tiles.contains(&tile) {
            self.retained_unordered_tiles.push(tile);
        }
    }

    pub(super) fn push(&mut self, (h, t): (u32, u32)) {
        if !self.retained_unordered_tiles.is_empty() && self.retained_unordered_tiles.contains(&(h, t)) {
            return;
        }
        let idx = h as usize;
        if idx >= self.by_heap.len() {
            self.by_heap.resize_with(idx + 1, Vec::new);
        }
        self.by_heap[idx].push(t);
        if self.is_l1(idx) {
            self.total += 1;
        } else {
            self.total_l0 += 1;
        }
    }

    fn clear_heap(&mut self, h: usize, fence_val: u64) {
        let was_l1 = self.is_l1(h);
        if let Some(tiles) = self.by_heap.get_mut(h) {
            if was_l1 {
                self.total = self.total.saturating_sub(tiles.len());
            } else {
                self.total_l0 = self.total_l0.saturating_sub(tiles.len());
            }
            tiles.clear();
            tiles.shrink_to_fit();
        }
        if let Some(buf) = self.copy_bufs.get_mut(h).and_then(Option::take) {
            self.retiring_copy_bufs.push((buf, fence_val));
        }
        if let Some(t) = self.tier.get_mut(h) {
            *t = PoolTier::L1;
        }
    }

    fn track_l0_raw(&mut self, raw: usize) {
        if raw != 0 && !self.tracked_l0_raws.contains(&raw) {
            self.tracked_l0_raws.push(raw);
        }
    }

    pub(super) fn reap_copy_bufs(&mut self, done: u64) -> Vec<ID3D12Resource> {
        if self.retiring_copy_bufs.is_empty() {
            return Vec::new();
        }
        let mut kept = Vec::with_capacity(self.retiring_copy_bufs.len());
        let mut gone = Vec::new();
        for (buf, fv) in std::mem::take(&mut self.retiring_copy_bufs) {
            if fence_reached(done, fv) {
                gone.push(buf);
            } else {
                kept.push((buf, fv));
            }
        }
        self.retiring_copy_bufs = kept;
        gone
    }

    pub(super) fn drain_completed_retired_l0(
        &mut self,
        done: u64,
        retired_hold: std::time::Duration,
        now: std::time::Instant,
    ) -> (Vec<ID3D12Heap>, Vec<usize>) {
        if self.retired_l0.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut kept = Vec::with_capacity(self.retired_l0.len());
        let mut released = Vec::new();
        let mut raws = Vec::new();
        for (heap, v, at) in std::mem::take(&mut self.retired_l0) {
            if fence_reached(done, v) && now.duration_since(at) >= retired_hold {
                let raw = heap.as_raw() as usize;
                if let Some(pos) = self.tracked_l0_raws.iter().position(|&r| r == raw) {
                    self.tracked_l0_raws.swap_remove(pos);
                }
                raws.push(raw);
                released.push(heap);
            } else {
                kept.push((heap, v, at));
            }
        }
        self.retired_l0 = kept;
        if !released.is_empty() {
            self.l0_backoff_until = None;
        }
        (released, raws)
    }

    /// Move every cooled tile (`>= cool`) from `cooling` into its pool heap's free list.
    pub(super) fn drain_cooling_with(
        &mut self,
        cooling: &mut VecDeque<((u32, u32), std::time::Instant)>,
        now: std::time::Instant,
        cool: std::time::Duration,
    ) {
        while cooling.front().is_some_and(|&(_, at)| now.duration_since(at) >= cool) {
            if let Some((tile, _)) = cooling.pop_front() {
                self.push(tile);
            }
        }
    }

    /// Move every cooled tile (`>= COOL`) from `cooling` into its pool heap's free list.
    #[cfg(test)]
    pub(super) fn drain_cooling(&mut self, cooling: &mut VecDeque<((u32, u32), std::time::Instant)>, now: std::time::Instant) {
        self.drain_cooling_with(cooling, now, COOL);
    }

    /// Move every cooling tile stamped `<= cutoff` into its pool heap's free list.
    /// Caller MUST have already verified both all title queues and the sparse queue fence passed
    /// `cutoff`.
    pub(super) fn drain_cooling_before(
        &mut self,
        cooling: &mut VecDeque<((u32, u32), std::time::Instant)>,
        cutoff: std::time::Instant,
    ) -> usize {
        let mut drained = 0usize;
        while cooling.front().is_some_and(|&(_, at)| at <= cutoff) {
            if let Some((tile, _)) = cooling.pop_front() {
                self.push(tile);
                drained += 1;
            }
        }
        drained
    }

    /// Take an `L1` tile from the fullest partially-used `L1` heap (`0 < len < POOL_TILES`, lowest
    /// heap index on ties) so nearly-empty heaps stay untouched and retire; only take from an
    /// all-free `L1` heap when no partially-used `L1` heap has a free tile.
    fn pop_packed(&mut self) -> Option<(u32, u32)> {
        if self.total == 0 {
            return None;
        }
        let h = self
            .by_heap
            .iter()
            .enumerate()
            .filter(|&(h, tiles)| self.is_l1(h) && !tiles.is_empty() && tiles.len() < POOL_TILES as usize)
            .min_by_key(|(_, tiles)| tiles.len())
            .or_else(|| {
                self.by_heap
                    .iter()
                    .enumerate()
                    .find(|&(h, tiles)| self.is_l1(h) && tiles.len() >= POOL_TILES as usize)
            })
            .map(|(h, _)| h)?;
        let t = self.by_heap[h].pop()?;
        self.total -= 1;
        Some((h as u32, t))
    }

    /// Take an `L1` tile strictly from a partially-used `L1` heap NOT in `excluded` (never dirtying
    /// an all-free `L1` heap or a draining source heap during compaction).
    fn pop_packed_excluding(&mut self, excluded: &FxHashSet<u32>) -> Option<(u32, u32)> {
        if self.total == 0 {
            return None;
        }
        let h = self
            .by_heap
            .iter()
            .enumerate()
            .filter(|&(h, tiles)| {
                self.is_l1(h)
                    && !excluded.contains(&(h as u32))
                    && !tiles.is_empty()
                    && tiles.len() < POOL_TILES as usize
            })
            .min_by_key(|(_, tiles)| tiles.len())
            .map(|(h, _)| h)?;
        let t = self.by_heap[h].pop()?;
        self.total -= 1;
        Some((h as u32, t))
    }

    /// Take an `L0` tile from the fullest partially-used `L0` heap (or an all-free `L0` heap).
    fn pop_packed_l0(&mut self) -> Option<(u32, u32)> {
        if self.total_l0 == 0 {
            return None;
        }
        let h = self
            .by_heap
            .iter()
            .enumerate()
            .filter(|&(h, tiles)| self.is_l0(h) && !tiles.is_empty() && tiles.len() < POOL_TILES as usize)
            .min_by_key(|(_, tiles)| tiles.len())
            .or_else(|| {
                self.by_heap
                    .iter()
                    .enumerate()
                    .find(|&(h, tiles)| self.is_l0(h) && tiles.len() >= POOL_TILES as usize)
            })
            .map(|(h, _)| h)?;
        let t = self.by_heap[h].pop()?;
        self.total_l0 -= 1;
        Some((h as u32, t))
    }

    #[cfg(test)]
    pub(super) fn contains(&self, &(h, t): &(u32, u32)) -> bool {
        self.by_heap.get(h as usize).is_some_and(|tiles| tiles.contains(&t))
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        for tiles in &mut self.by_heap {
            tiles.clear();
        }
        self.total = 0;
        self.total_l0 = 0;
    }

    #[cfg(test)]
    pub(super) fn has_pool(&self, h: u32) -> bool {
        self.heap_len(h as usize) > 0
    }
}

/// Whether the oldest tile of `cooling` was freed `cool` ago or more at `now`.
pub(super) fn cooled_with(
    cooling: &VecDeque<((u32, u32), std::time::Instant)>,
    now: std::time::Instant,
    cool: std::time::Duration,
) -> bool {
    cooling.front().is_some_and(|&(_, at)| now.duration_since(at) >= cool)
}

/// Whether the oldest tile of `cooling` was freed `COOL` ago or more at `now`
#[cfg(test)]
pub(super) fn cooled(cooling: &VecDeque<((u32, u32), std::time::Instant)>, now: std::time::Instant) -> bool {
    cooled_with(cooling, now, COOL)
}

/// The pool tile to use next (`State::take_tile`) using an explicit cooling window `cool`.
pub(super) fn reuse_tile_with(
    free: &mut FreePools,
    cooling: &mut VecDeque<((u32, u32), std::time::Instant)>,
    now: std::time::Instant,
    cool: std::time::Duration,
) -> Option<(u32, u32)> {
    free.drain_cooling_with(cooling, now, cool);
    free.pop_packed()
}

/// The pool tile to use next (`State::take_tile`): drain cooled tiles into their pool heaps and
/// take from the fullest partially-used heap (or an all-free heap if none is partially used).
/// None: neither, though tiles freed less than `COOL` ago may be cooling.
#[cfg(test)]
pub(super) fn reuse_tile(free: &mut FreePools, cooling: &mut VecDeque<((u32, u32), std::time::Instant)>, now: std::time::Instant) -> Option<(u32, u32)> {
    reuse_tile_with(free, cooling, now, COOL)
}

/// The pool heaps (`pools` of them) all of whose tiles are in `free` or cooled (`>= cool`) in
/// `cooling` at `now` (`State::retire_free_pools`): a tile still cooling keeps its heap.
pub(super) fn free_heaps_with(
    free: &FreePools,
    cooling: &VecDeque<((u32, u32), std::time::Instant)>,
    pools: usize,
    now: std::time::Instant,
    cool: std::time::Duration,
) -> Vec<usize> {
    let mut count = vec![0u32; pools];
    for (h, c) in count.iter_mut().enumerate() {
        *c = free.heap_len(h) as u32;
    }
    for &((h, _), _) in cooling.iter().take_while(|&&(_, at)| now.duration_since(at) >= cool) {
        if let Some(c) = count.get_mut(h as usize) {
            *c += 1;
        }
    }
    (0..pools).filter(|&h| count[h] == POOL_TILES).collect()
}

/// The pool heaps (`pools` of them) all of whose tiles are in `free` or cooled in `cooling` at
/// `now` (`State::retire_free_pools`): a tile still cooling keeps its heap.
#[cfg(test)]
pub(super) fn free_heaps(free: &FreePools, cooling: &VecDeque<((u32, u32), std::time::Instant)>, pools: usize, now: std::time::Instant) -> Vec<usize> {
    free_heaps_with(free, cooling, pools, now, COOL)
}

/// Whether a submit that freed no tile tries `State::retire_free_pools` at `now` using
/// `interval` between tries and cooling duration `cool`.
pub(super) fn retire_due_with_cool(
    cooling: &VecDeque<((u32, u32), std::time::Instant)>,
    waiting: bool,
    tried: std::time::Instant,
    now: std::time::Instant,
    interval: std::time::Duration,
    cool: std::time::Duration,
) -> bool {
    (waiting || cooled_with(cooling, now, cool)) && now.duration_since(tried) >= interval
}

/// Whether a submit that freed no tile tries `State::retire_free_pools` at `now` using
/// `interval` between tries.
#[cfg(test)]
pub(super) fn retire_due_with(
    cooling: &VecDeque<((u32, u32), std::time::Instant)>,
    waiting: bool,
    tried: std::time::Instant,
    now: std::time::Instant,
    interval: std::time::Duration,
) -> bool {
    retire_due_with_cool(cooling, waiting, tried, now, interval, COOL)
}

/// Whether a submit that freed no tile tries `State::retire_free_pools` at `now`: when a tile
/// of `cooling` cooled or a heap waits in `retired` (`waiting`), and `COOL` after the last try
/// (`tried`) at the earliest (a try counts the cooled tiles).
#[cfg(test)]
pub(super) fn retire_due(cooling: &VecDeque<((u32, u32), std::time::Instant)>, waiting: bool, tried: std::time::Instant, now: std::time::Instant) -> bool {
    retire_due_with(cooling, waiting, tried, now, COOL)
}

/// Minimum interval between sparse `retire_free_pools` checks on submits (`COOL` = 2 s normally;
/// `HARD_IDLE` = 250 ms when hard over-budget VRAM pressure is active).
pub(super) fn sparse_retire_interval(hard_pressure: bool) -> std::time::Duration {
    if hard_pressure {
        super::super::vram::HARD_IDLE
    } else {
        COOL
    }
}

/// Hysteresis hold time for GPU-completed `retired` sparse heaps (`2 s` normally to avoid
/// `CreateHeap` thrash; `0 s` under hard over-budget VRAM pressure so completed heaps return to
/// the driver immediately).
pub(super) fn sparse_retired_hold(hard_pressure: bool) -> std::time::Duration {
    if hard_pressure {
        std::time::Duration::ZERO
    } else {
        std::time::Duration::from_secs(2)
    }
}

/// Completion marks for work on `self.queue` and every active/retiring title queue, gathered
/// without blocking on queue leases or the queue registry and without releasing queue references
/// under `STATE`.
pub(super) struct Behind {
    /// Whether `present::try_queue_completion_snapshot` has returned `Ready`.
    pub(super) asked: bool,
    /// Queues still waiting for a non-blocking signal (`try_native_queue_signal`); dropped only
    /// via `present::drop_later`.
    pub(super) todo: Vec<ID3D12CommandQueue>,
    /// Fence marks already recorded for this batch.
    pub(super) marks: Vec<(ID3D12Fence, u64)>,
    /// True only on a permanent failure (`Failed` snapshot, fence creation error, or signal error).
    pub(super) failed: bool,
}

impl Behind {
    pub(super) fn new(initial: (ID3D12Fence, u64), extra: Option<ID3D12CommandQueue>) -> Self {
        let mut todo = Vec::new();
        if let Some(q) = extra {
            todo.push(q);
        }
        Self { asked: false, todo, marks: vec![initial], failed: false }
    }

    pub(super) fn ready_to_check(&self) -> bool {
        self.asked && self.todo.is_empty() && !self.failed
    }
}

impl Drop for Behind {
    fn drop(&mut self) {
        if !self.todo.is_empty() {
            super::super::present::drop_later(std::mem::take(&mut self.todo));
        }
    }
}

pub(super) struct RetiredTiles {
    pub(super) tiles: Vec<(u32, u32)>,
    /// Completion tracker covering `self.queue` and every active/retiring title queue.
    pub(super) behind: Behind,
    /// when they were unmapped: they cool (`State::cooling`) from then on once the marks are reached
    pub(super) at: std::time::Instant,
}

/// (bytes of local video memory in `L1` pool heaps, of those mapped) – `UCL_ACTIVITY`
pub fn pool_bytes() -> (usize, usize) {
    let g = lock_state();
    let _held = holding(Holder::Other);
    let Some(s) = g.as_ref() else { return (0, 0) };
    let pools = s
        .pools
        .iter()
        .enumerate()
        .filter(|&(h, p)| p.is_some() && s.free.is_l1(h))
        .count()
        * POOL_TILES as usize
        * TILE;
    let cooling_l1 = s.cooling.iter().filter(|&&((h, _), _)| s.free.is_l1(h as usize)).count();
    let quarantined_l1: usize = s
        .quarantined
        .iter()
        .map(|b| b.tiles.iter().filter(|&&(h, _)| s.free.is_l1(h as usize)).count())
        .sum();
    (pools, pools.saturating_sub((s.free.len() + cooling_l1 + quarantined_l1) * TILE))
}

/// Outcome of `sparse::reclaim_under_pressure`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct SparseReclaimStats {
    pub(in crate::hle::d3d12x) pools_freed_bytes: usize,
    pub(in crate::hle::d3d12x) readback_pool_freed_bytes: usize,
    pub(in crate::hle::d3d12x) cooling_drained_tiles: usize,
    pub(in crate::hle::d3d12x) lock_missed: bool,
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_RECLAIM_WORKER_HOOK: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
}

fn try_lock_state_bounded_in<'a>(
    state_lock: &'a Mutex<Option<State>>,
    timeout: std::time::Duration,
) -> Option<std::sync::MutexGuard<'a, Option<State>>> {
    let is_global = std::ptr::eq(state_lock, &STATE);
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match state_lock.try_lock() {
            Ok(mut g) => {
                if is_global {
                    forget_released(&mut g);
                }
                return Some(g);
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let mut g = e.into_inner();
                if is_global {
                    forget_released(&mut g);
                }
                return Some(g);
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                if std::time::Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
}

unsafe fn wait_sparse_fence_brief(fence: &ID3D12Fence, target: u64, timeout: std::time::Duration) -> bool {
    if target == 0 || super::super::real::fence_completed(fence) >= target {
        return true;
    }
    let start = std::time::Instant::now();
    loop {
        if super::super::real::fence_completed(fence) >= target {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

unsafe fn wait_fence_marks_interruptible(
    marks: &[(ID3D12Fence, u64)],
    timeout: std::time::Duration,
    mut stop: impl FnMut() -> bool,
) -> bool {
    if marks.is_empty()
        || marks
            .iter()
            .all(|(f, v)| fence_reached(super::super::real::fence_completed(f), *v))
    {
        return true;
    }
    if timeout.is_zero() || stop() {
        return false;
    }
    let start = std::time::Instant::now();
    loop {
        if marks
            .iter()
            .all(|(f, v)| fence_reached(super::super::real::fence_completed(f), *v))
        {
            return true;
        }
        if stop() || start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Pressure-time sparse pool reclaim called from `vram::reclaim_under_pressure` with zero locks
/// held, optionally bounded by an absolute caller `deadline`.
/// - When `hard` is `false` (`UCL_HARD_VRAM_RECLAIM=0`), performs the legacy single non-blocking
///   `STATE.try_lock()` and drops GPU-completed `retired` heaps outside `STATE`.
/// - When `hard` is `true`, uses a bounded `<= 10 ms` `STATE` acquisition (clamped to remaining
///   `deadline`, degrading to non-blocking `try_lock()` once expired), flushes `parked` tiles,
///   drains completed `quarantined` batches, runs draining `L1` pool compaction and lossless cold
///   `L1 -> L0` migration when enabled, drains GPU-proven `cooling` tiles stamped `<= cutoff`
///   (only when `cutoff` is `Some` and the sparse fence has passed its pre-flush mark), waits up
///   to `min(50 ms, remaining_deadline)` outside `STATE` if newly retired heaps wait only on
///   `s.fence` (skipping the wait entirely when `deadline` has already expired and deferring
///   unfenced heaps in `s.retired`), and drops every completed `ID3D12Heap` strictly outside `STATE`.
pub(in crate::hle::d3d12x) unsafe fn reclaim_under_pressure_deadline(
    cutoff: Option<std::time::Instant>,
    hard: bool,
    deadline: Option<std::time::Instant>,
) -> SparseReclaimStats {
    reclaim_under_pressure_deadline_in(&STATE, cutoff, hard, deadline)
}

/// Pure predicate controlling when the idle synchronous `State::readback` staging buffer
/// (`READBACK_STAGING` = 16 MiB) may be unmapped and dropped under memory pressure.
pub(super) const fn can_reclaim_sync_readback(
    has_readback: bool,
    pressure: bool,
    done_fence: u64,
    rb_last_fence: u64,
) -> bool {
    has_readback && pressure && done_fence >= rb_last_fence
}

pub(super) unsafe fn reclaim_under_pressure_deadline_in(
    state_lock: &Mutex<Option<State>>,
    cutoff: Option<std::time::Instant>,
    hard: bool,
    deadline: Option<std::time::Instant>,
) -> SparseReclaimStats {
    const LOCK_WAIT: std::time::Duration = std::time::Duration::from_millis(10);
    const FENCE_WAIT: std::time::Duration = std::time::Duration::from_millis(50);

    #[cfg(test)]
    TEST_RECLAIM_WORKER_HOOK.with(|slot| {
        if let Some(f) = slot.borrow_mut().as_mut() {
            f();
        }
    });

    let is_global = std::ptr::eq(state_lock, &STATE);
    let rem_capped = |cap: std::time::Duration| -> std::time::Duration {
        match deadline {
            Some(dl) => dl.saturating_duration_since(std::time::Instant::now()).min(cap),
            None => cap,
        }
    };
    let acquire_state = |cap: std::time::Duration| {
        let wait = rem_capped(cap);
        if wait.is_zero() {
            match state_lock.try_lock() {
                Ok(mut g) => {
                    if is_global {
                        forget_released(&mut g);
                    }
                    Some(g)
                }
                Err(std::sync::TryLockError::Poisoned(e)) => {
                    let mut g = e.into_inner();
                    if is_global {
                        forget_released(&mut g);
                    }
                    Some(g)
                }
                Err(std::sync::TryLockError::WouldBlock) => None,
            }
        } else {
            try_lock_state_bounded_in(state_lock, wait)
        }
    };

    let mut stats = SparseReclaimStats::default();
    let rb_pressure = super::readbacks::should_trim_rb_pool(
        hard,
        super::super::vram::host_phys_low(),
        super::super::vram::non_local_headroom_low(),
        super::super::governor::level(),
    );
    if is_global && rb_pressure {
        stats.readback_pool_freed_bytes = drain_rb_pool();
    }
    if !hard {
        let (dropped, dropped_l0, dropped_l0_raws, dropped_copy_bufs, dropped_rb): (
            Vec<ID3D12Heap>,
            Vec<ID3D12Heap>,
            Vec<usize>,
            Vec<ID3D12Resource>,
            Option<ID3D12Resource>,
        ) = {
            let Ok(mut g) = state_lock.try_lock() else {
                stats.lock_missed = true;
                if is_global {
                    RECLAIM_LOCK_MISSED.fetch_add(1, Ordering::Relaxed);
                    submit::note_post_handoff_worker_skipped();
                }
                return stats;
            };
            let _held = is_global.then(|| holding(Holder::Other));
            let Some(s) = g.as_mut() else { return stats };
            let done = super::super::real::fence_completed(&s.fence);
            let now = std::time::Instant::now();
            let mut gone = s.retire_free_pools_with_policy(
                done,
                std::time::Duration::ZERO,
                effective_cool(false),
            );
            let mut kept = Vec::with_capacity(s.retired.len());
            for (heap, v, at) in std::mem::take(&mut s.retired) {
                if done >= v {
                    gone.push(heap);
                } else {
                    kept.push((heap, v, at));
                }
            }
            s.retired = kept;
            let (l0_gone, l0_raws) =
                s.free.drain_completed_retired_l0(done, std::time::Duration::ZERO, now);
            let copy_bufs = s.free.reap_copy_bufs(done);
            let rb = can_reclaim_sync_readback(
                s.readback.is_some() && s.uploads_ordered,
                rb_pressure,
                done,
                s.rb_last_fence,
            )
            .then(|| s.readback.take().map(|(r, _)| r))
            .flatten();
            (gone, l0_gone, l0_raws, copy_bufs, rb)
        };
        stats.pools_freed_bytes = dropped.len() * POOL_TILES as usize * TILE;
        drop(dropped_copy_bufs);
        drop(dropped);
        drop_retired_l0_heaps(dropped_l0, dropped_l0_raws);
        if let Some(rb) = dropped_rb {
            rb.Unmap(0, None);
            drop(rb);
            stats.readback_pool_freed_bytes += READBACK_STAGING;
        }
        return stats;
    }

    let (
        dropped1,
        dropped1_l0,
        dropped1_l0_raws,
        dropped1_copy_bufs,
        dropped1_rb,
        wait_info,
        mig_marks,
        mig_gate_snap,
        mig_needs_advance,
        sparse_val_at_cutoff,
        wake_token,
        still_due,
        has_pending_mig,
        worker_skipped_due,
        compaction_ran,
    ): (
        Vec<ID3D12Heap>,
        Vec<ID3D12Heap>,
        Vec<usize>,
        Vec<ID3D12Resource>,
        Option<ID3D12Resource>,
        Option<(ID3D12Fence, u64)>,
        Vec<(ID3D12Fence, u64)>,
        Option<(std::sync::Arc<super::super::real::CompactionHandoffGate>, u64)>,
        bool,
        u64,
        (u64, u64),
        bool,
        bool,
        bool,
        bool,
    ) = {
        let Some(mut g) = acquire_state(LOCK_WAIT) else {
            stats.lock_missed = true;
            if is_global {
                RECLAIM_LOCK_MISSED.fetch_add(1, Ordering::Relaxed);
                submit::note_post_handoff_worker_skipped();
            }
            return stats;
        };
        let _held = is_global.then(|| holding(Holder::Other));
        let Some(s) = g.as_mut() else { return stats };
        let val_at_cutoff = s.value;
        let pre_done = super::super::real::fence_completed(&s.fence);
        let _ = s.evict_cold_mirrors_to_cap(pre_done);
        let _ = s.flush_parked_with(None);
        let _ = s.drain_quarantined();
        let compact_enabled = sparse_compact_enabled() || sparse_l0_migrate_enabled();
        let allow_compaction = !super::super::vram::in_soft_budget_reclaim();
        let deadline_ok = deadline.is_none_or(|dl| {
            dl.saturating_duration_since(std::time::Instant::now()) > std::time::Duration::from_millis(2)
        });
        let mut worker_skipped_due = false;
        let mut compaction_ran = false;
        if compact_enabled {
            if allow_compaction && deadline_ok {
                compaction_ran = true;
                let now_compact = std::time::Instant::now();
                let scan_deadline = Some(match deadline {
                    Some(dl) => dl.min(now_compact + SPARSE_COMPACT_RECLAIM_MAX_WALL),
                    None => now_compact + SPARSE_COMPACT_RECLAIM_MAX_WALL,
                });
                let done_compact = super::super::real::fence_completed(&s.fence);
                let allow_l0 = super::super::vram::local_over_budget_active()
                    || super::super::vram::hard_reclaim_active();
                let batch_max = reclaim_migrate_batch_max();
                let out = if s.free.has_pending_migration() {
                    s.poll_pending_pool_migration_with(
                        done_compact,
                        allow_l0,
                        State::completion_snapshot_try,
                    )
                } else if s.free.has_deferred_submit_compact_due() {
                    s.arm_deferred_submit_compaction_with(
                        done_compact,
                        true,
                        allow_l0,
                        batch_max,
                        scan_deadline,
                        State::completion_snapshot_try,
                    )
                } else if should_run_sparse_compact_scan(
                    s.free.last_compact_reclaim_at,
                    now_compact,
                    SPARSE_COMPACT_RECLAIM_MIN_INTERVAL,
                ) {
                    s.free.last_compact_reclaim_at = Some(now_compact);
                    let empty_dirty = FxHashSet::default();
                    s.compact_and_migrate_pools_with_policy(
                        None,
                        &empty_dirty,
                        done_compact,
                        true,
                        allow_l0,
                        batch_max,
                        CompactArmMode::ArmAndPark,
                        ArmOrigin::Reclaim,
                        scan_deadline,
                        None,
                        State::completion_snapshot_try,
                    )
                } else {
                    CompactionOutcome::default()
                };
                if is_global && (out.unordered || !s.uploads_ordered) {
                    super::super::real::set_sparse_uploads_unordered(true);
                }
                let _ = s.drain_quarantined();
            } else if s.free.has_deferred_submit_compact_due() {
                s.free.submit_stats.skipped_budget += 1;
                worker_skipped_due = true;
            } else if should_run_sparse_compact_scan(
                s.free.last_compact_reclaim_at,
                std::time::Instant::now(),
                SPARSE_COMPACT_RECLAIM_MIN_INTERVAL,
            ) {
                s.free.reclaim_stats.skipped_budget += 1;
            }
            if s.free
                .last_reclaim_compact_log_at
                .is_none_or(|t| t.elapsed() >= SPARSE_COMPACT_RECLAIM_LOG_INTERVAL)
            {
                s.free.last_reclaim_compact_log_at = Some(std::time::Instant::now());
                s.log_compaction_summary("reclaim");
            }
        }
        let wake_token = (s.generation, s.free.deferred_submit_compact_epoch);
        let still_due = s.free.has_deferred_submit_compact_due();
        let has_pending_mig = s.free.has_pending_migration();
        let done = super::super::real::fence_completed(&s.fence);
        if let Some(c) = cutoff {
            if done >= val_at_cutoff {
                stats.cooling_drained_tiles += s.free.drain_cooling_before(&mut s.cooling, c);
            }
        }
        let pressure_cool = effective_cool(true);
        let now = std::time::Instant::now();
        let mut gone = s.retire_free_pools_with_policy(done, std::time::Duration::ZERO, pressure_cool);
        let _ = s.retire_all_free_heaps_now(now);
        let mut kept = Vec::with_capacity(s.retired.len());
        let mut max_pending_retired = 0u64;
        for (heap, v, at) in std::mem::take(&mut s.retired) {
            if done >= v {
                gone.push(heap);
            } else {
                max_pending_retired = max_pending_retired.max(v);
                kept.push((heap, v, at));
            }
        }
        s.retired = kept;
        let (l0_gone, l0_raws) =
            s.free.drain_completed_retired_l0(done, std::time::Duration::ZERO, now);
        let copy_bufs = s.free.reap_copy_bufs(done);
        let rb = can_reclaim_sync_readback(
            s.readback.is_some() && s.uploads_ordered,
            true,
            done,
            s.rb_last_fence,
        )
        .then(|| s.readback.take().map(|(r, _)| r))
        .flatten();
        let (mig_marks, mig_gate_snap, mig_needs_advance) = if allow_compaction && has_pending_mig {
            let gate = s.handoff_gate();
            s.free.pending_migration_wait_info(gate)
        } else {
            (Vec::new(), None, false)
        };
        let need_cutoff_wait = cutoff.is_some() && done < val_at_cutoff && !s.cooling.is_empty();
        let wait_target = max_pending_retired.max(if need_cutoff_wait { val_at_cutoff } else { 0 });
        let wait = (wait_target > done).then(|| (s.fence.clone(), wait_target));
        (
            gone,
            l0_gone,
            l0_raws,
            copy_bufs,
            rb,
            wait,
            mig_marks,
            mig_gate_snap,
            mig_needs_advance,
            val_at_cutoff,
            wake_token,
            still_due,
            has_pending_mig,
            worker_skipped_due,
            compaction_ran,
        )
    };
    if is_global {
        if worker_skipped_due {
            submit::note_post_handoff_worker_skipped();
        } else if compaction_ran && !still_due && !has_pending_mig {
            let _ = submit::disarm_post_handoff_maintenance_wake_if_epoch(
                wake_token.0,
                wake_token.1,
            );
        }
    }
    stats.pools_freed_bytes += dropped1.len() * POOL_TILES as usize * TILE;
    drop(dropped1_copy_bufs);
    drop(dropped1);
    drop_retired_l0_heaps(dropped1_l0, dropped1_l0_raws);
    if let Some(rb) = dropped1_rb {
        rb.Unmap(0, None);
        drop(rb);
        stats.readback_pool_freed_bytes += READBACK_STAGING;
    }

    let waited_sparse = if let Some((wait_fence, wait_target)) = wait_info {
        let fence_wait = rem_capped(FENCE_WAIT);
        if !fence_wait.is_zero() {
            let _ = wait_sparse_fence_brief(&wait_fence, wait_target, fence_wait);
            true
        } else {
            false
        }
    } else {
        false
    };
    let mig_ready = if !mig_marks.is_empty() {
        let mig_wait = rem_capped(std::time::Duration::from_millis(32));
        !mig_wait.is_zero()
            && wait_fence_marks_interruptible(&mig_marks, mig_wait, || {
                (is_global && SUBMITS_WAITING.load(Ordering::Acquire) > 0)
                    || mig_gate_snap
                        .as_ref()
                        .is_some_and(|(gate, snap)| !gate.is_still_clean(*snap))
            })
    } else {
        false
    };

    if waited_sparse || mig_ready || mig_needs_advance {
        let (dropped2, dropped2_l0, dropped2_l0_raws, dropped2_copy_bufs, dropped2_rb, disarm_token2): (
            Vec<ID3D12Heap>,
            Vec<ID3D12Heap>,
            Vec<usize>,
            Vec<ID3D12Resource>,
            Option<ID3D12Resource>,
            Option<(u64, u64)>,
        ) = {
            let Some(mut g) = acquire_state(LOCK_WAIT) else {
                return stats;
            };
            let _held = is_global.then(|| holding(Holder::Other));
            let Some(s) = g.as_mut() else { return stats };
            if !super::super::vram::in_soft_budget_reclaim() && s.free.has_pending_migration() {
                let done_now = super::super::real::fence_completed(&s.fence);
                let allow_l0 = super::super::vram::local_over_budget_active()
                    || super::super::vram::hard_reclaim_active();
                let out = s.poll_pending_pool_migration_with(
                    done_now,
                    allow_l0,
                    State::completion_snapshot_try,
                );
                if is_global && (out.unordered || !s.uploads_ordered) {
                    super::super::real::set_sparse_uploads_unordered(true);
                }
            }
            let _ = s.drain_quarantined();
            let done = super::super::real::fence_completed(&s.fence);
            if let Some(c) = cutoff {
                if done >= sparse_val_at_cutoff {
                    stats.cooling_drained_tiles += s.free.drain_cooling_before(&mut s.cooling, c);
                }
            }
            let pressure_cool = effective_cool(true);
            let now = std::time::Instant::now();
            let mut gone = s.retire_free_pools_with_policy(done, std::time::Duration::ZERO, pressure_cool);
            let _ = s.retire_all_free_heaps_now(now);
            let mut kept = Vec::with_capacity(s.retired.len());
            for (heap, v, at) in std::mem::take(&mut s.retired) {
                if done >= v {
                    gone.push(heap);
                } else {
                    kept.push((heap, v, at));
                }
            }
            s.retired = kept;
            let (l0_gone, l0_raws) =
                s.free.drain_completed_retired_l0(done, std::time::Duration::ZERO, now);
            let copy_bufs = s.free.reap_copy_bufs(done);
            let rb = can_reclaim_sync_readback(
                s.readback.is_some() && s.uploads_ordered,
                true,
                done,
                s.rb_last_fence,
            )
            .then(|| s.readback.take().map(|(r, _)| r))
            .flatten();
            let disarm2 = (is_global
                && compaction_ran
                && !s.free.has_deferred_submit_compact_due()
                && !s.free.has_pending_migration())
            .then_some((s.generation, s.free.deferred_submit_compact_epoch));
            (gone, l0_gone, l0_raws, copy_bufs, rb, disarm2)
        };
        if let Some((gen, ep)) = disarm_token2 {
            let _ = submit::disarm_post_handoff_maintenance_wake_if_epoch(gen, ep);
        }
        stats.pools_freed_bytes += dropped2.len() * POOL_TILES as usize * TILE;
        drop(dropped2_copy_bufs);
        drop(dropped2);
        drop_retired_l0_heaps(dropped2_l0, dropped2_l0_raws);
        if let Some(rb) = dropped2_rb {
            rb.Unmap(0, None);
            drop(rb);
            stats.readback_pool_freed_bytes += READBACK_STAGING;
        }
    }

    stats
}

/// Apply `ResidencyTier::Low` to newly allocated sparse pool heaps strictly outside `STATE`.
pub(super) unsafe fn apply_pending_priorities(pending: Option<(ID3D12Device, Vec<ID3D12Heap>)>) {
    if let Some((dev, heaps)) = pending {
        for heap in &heaps {
            super::super::residency_priority::set_heap(
                &dev,
                heap,
                super::super::residency_priority::ResidencyTier::Low,
            );
        }
    }
}

/// Only linked CPU sources with a pool-backed GPU mirror. Exclude alias holders
/// from private tile counts. Source pages are a logical union, not additional RSS:
/// the CPU can still be lazy or shared with the sparse window's own backing.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct MirrorBacking {
    pub(super) private_l1: usize,
    pub(super) private_l0: usize,
    pub(super) alias_refs: usize,
    pub(super) pinned_l1: usize,
    pub(super) unpinned_partial_l1: usize,
    pub(super) source_pages: usize,
}

pub(super) fn mirror_backing(
    mirrors: &FxHashMap<usize, Vec<usize>>,
    mapped: &FxHashMap<usize, TileEntry>,
    pinned: &FxHashMap<(u32, u32), u32>,
    aliases: &FxHashMap<(u32, u32), FxHashSet<usize>>,
    is_l0: impl Fn(usize) -> bool,
) -> MirrorBacking {
    let mut b = MirrorBacking::default();
    for (&source, windows) in mirrors {
        let mut pages = 0u16;
        for w in windows {
            let Some(e) = mapped.get(w) else { continue };
            if e.src != source || e.src == 0 || e.pool == LAZY {
                continue;
            }
            pages |= !e.holes;
            if aliases.contains_key(&e.pool) {
                b.alias_refs += 1;
            } else if is_l0(e.pool.0 as usize) {
                b.private_l0 += 1;
            } else {
                b.private_l1 += 1;
                if pinned.contains_key(&e.pool) {
                    b.pinned_l1 += 1;
                } else if e.holes != 0 {
                    b.unpinned_partial_l1 += 1;
                }
            }
        }
        b.source_pages += pages.count_ones() as usize;
    }
    b
}

/// Active pool bytes, occupied tile bytes, retired pool bytes, committed CPU page bytes, and
/// non-local staging/readback buffer bytes, plus whole free heap bytes for `device`, from one state lock so a pool moving to
/// the retired list cannot be counted twice.
pub(in crate::hle::d3d12x) fn memory_bytes_for(device: usize) -> (usize, usize, usize, usize, usize, usize) {
    let g = lock_state();
    let _held = holding(Holder::Other);
    let Some(s) = g.as_ref() else { return (0, 0, 0, 0, 0, 0) };
    let l1_active = s
        .pools
        .iter()
        .enumerate()
        .filter(|&(h, p)| p.is_some() && s.free.is_l1(h))
        .count();
    let l0_active = s
        .pools
        .iter()
        .enumerate()
        .filter(|&(h, p)| p.is_some() && s.free.is_l0(h))
        .count();
    let (pools, occupied, retired, committed) = memory_byte_counts(
        device,
        s.dev.as_raw() as usize,
        l1_active,
        s.free.len(),
        s.retired.len(),
        s.mapped.values().filter(|e| e.src == 0).map(|e| e.holes),
    );
    if device != s.dev.as_raw() as usize {
        return (0, 0, 0, 0, 0, 0);
    }
    let mut non_local = l0_active
        .saturating_add(s.free.retired_l0.len())
        .saturating_mul(POOL_TILES as usize)
        .saturating_mul(TILE);
    if s.staging.is_some() {
        non_local = non_local.saturating_add(staging_bytes());
    }
    if s.zero_buf.is_some() {
        non_local = non_local.saturating_add(ZERO_BUF);
    }
    if s.readback.is_some() {
        non_local = non_local.saturating_add(READBACK_STAGING);
    }
    {
        let rq = s.readbacks.lock().unwrap();
        for j in rq.rb_pool.iter().chain(rq.rb_jobs.iter()) {
            non_local = non_local.saturating_add(j.cap);
        }
    }
    let empty = s
        .pools
        .iter()
        .enumerate()
        .filter(|&(h, pool)| pool.is_some() && s.free.is_l1(h) && s.free.heap_len(h) == POOL_TILES as usize)
        .count();
    // Reuse the activity sampler's lock. No page reads, queries, or scratch allocations.
    // Log after unlocking. Unpinned/full does not prove that a page is safe to alias.
    let views = (super::super::memory_report::enabled() && (s.mirrored != 0 || s.page_views.is_some())).then(|| {
        let b = mirror_backing(&s.mirrors, &s.mapped, &s.pinned, &s.aliased_tiles, |h| s.free.is_l0(h));
        (b, s.mirrored, s.page_views.as_ref().map(|p| p.sample()))
    });
    drop(_held);
    drop(g);
    if let Some((b, mirrored, page_views)) = views {
        let direct = page_views.map(|p| p.live);
        crate::xlog_info!(
            "sparse mirrors: pooled_refs={mirrored} direct_live={direct:?} linked_alias_refs={} linked_private_KiB(L1={} L0={}) L1_subsets_KiB(pinned={} unpinned_partial={}) logical_source_KiB={}",
            b.alias_refs, b.private_l1 * TILE / 1024, b.private_l0 * TILE / 1024,
            b.pinned_l1 * TILE / 1024, b.unpinned_partial_l1 * TILE / 1024, b.source_pages * PAGE / 1024,
        );
        if let Some(p) = page_views {
            crate::xlog_info!("{}", p.line(super::super::page_view::WineViewMaker::query_raw()));
        }
    }
    if super::super::memory_report::enabled() {
        if let Some(line) = crate::gpu::uma::existing().and_then(|u| mirrors::VIEW_DEMAND.line(|k| u.buffer_size(k))) {
            crate::xlog_info!("{line}");
        }
    }
    (pools, occupied, retired, committed, non_local, empty.saturating_mul(POOL_TILES as usize).saturating_mul(TILE))
}

pub(super) fn memory_byte_counts(
    device: usize,
    owner: usize,
    active_pools: usize,
    free_tiles: usize,
    retired_pools: usize,
    mapped_holes: impl Iterator<Item = u16>,
) -> (usize, usize, usize, usize) {
    if device != owner {
        return (0, 0, 0, 0);
    }
    let pool_bytes = (POOL_TILES as usize).saturating_mul(TILE);
    let pools = active_pools.saturating_mul(pool_bytes);
    let occupied = pools.saturating_sub(free_tiles.saturating_mul(TILE));
    let retired = retired_pools.saturating_mul(pool_bytes);
    let committed = mapped_holes.fold(0usize, |bytes, holes| {
        let pages = PAGES_PER_TILE.saturating_sub(holes.count_ones() as usize);
        bytes.saturating_add(pages.saturating_mul(PAGE))
    });
    (pools, occupied, retired, committed)
}

static SPARSE_TILE_NONE: AtomicU64 = AtomicU64::new(0);

/// Number of times `State::take_tile` returned `None` (genuine `CreateHeap` OOM after sparse
/// reclaim + retry). Soft `UCL_LOCAL_BUDGET` pressure never causes `take_tile` to return `None`.
pub(in crate::hle::d3d12x) fn tile_none_count() -> u64 {
    SPARSE_TILE_NONE.load(Ordering::Relaxed)
}

impl State {
    /// Flush parked/pending sparse unmaps, optionally wait briefly on the sparse queue fence,
    /// drain quarantined/retired pools, and reclaim finished page views. Returns a newly freed
    /// tile immediately if one became ready without creating a new heap.
    unsafe fn reclaim_local_sparse_inner(&mut self, wait_fence: bool) -> Option<((u32, u32), bool)> {
        let _ = self.flush_parked_with(None);
        self.flush_pending();
        if wait_fence {
            let target = self.value;
            if target != 0 && super::super::real::fence_completed(&self.fence) < target {
                if self.fence.SetEventOnCompletion(target, self.event).is_ok() {
                    let _ = windows::Win32::System::Threading::WaitForSingleObject(self.event, 100);
                }
            }
        }
        self.drain_quarantined();
        let done = super::super::real::fence_completed(&self.fence);
        self.retire_free_pools_with(done);
        let mut kept = Vec::with_capacity(self.retired.len());
        for (h, v, at) in std::mem::take(&mut self.retired) {
            if done >= v {
                drop(h);
            } else {
                kept.push((h, v, at));
            }
        }
        self.retired = kept;
        let (l0_gone, l0_raws) = self.free.drain_completed_retired_l0(
            done,
            std::time::Duration::ZERO,
            std::time::Instant::now(),
        );
        drop_retired_l0_heaps(l0_gone, l0_raws);
        let _ = self.free.reap_copy_bufs(done);
        if let Some(t) = reuse_tile_with(
            &mut self.free,
            &mut self.cooling,
            std::time::Instant::now(),
            effective_cool(super::super::vram::local_pressure_active()),
        ) {
            return Some((t, true));
        }
        if let Some((h_reuse, _, _)) = self.retired.pop() {
            let h = self.add_pool(h_reuse);
            return Some(((h, 0), true));
        }
        // Reclaim retired non-`again` page views directly under STATE without waiting for
        // title queues, so any already-marked finished batch drops before retrying CreateHeap.
        let _ = self.flush_views();
        let _ = self.views_pass();
        None
    }

    /// Flush parked/pending sparse unmaps, wait briefly on the sparse queue fence, drain
    /// quarantined/retired pools, and reclaim finished page views. Returns a newly freed tile
    /// immediately if one became ready without creating a new heap.
    unsafe fn reclaim_local_sparse(&mut self) -> Option<((u32, u32), bool)> {
        self.reclaim_local_sparse_inner(true)
    }

    /// A pool tile (true: used before, to be cleared). One freed less than `COOL` ago, or one
    /// still `quarantined`, is not taken: a retired pool is taken back or a heap made instead.
    /// (Parked tiles are not flushed for it: freed now, they would wait and cool all the same.)
    pub(super) unsafe fn take_tile(&mut self) -> Option<((u32, u32), bool)> {
        #[cfg(test)]
        if tests::NO_TILES.with(|c| c.get()) || tests::NO_TILES_UNTIL.with(|c| c.get()).is_some_and(|t| std::time::Instant::now() < t) {
            return None;
        }
        self.drain_quarantined();
        if let Some(t) = reuse_tile_with(
            &mut self.free,
            &mut self.cooling,
            std::time::Instant::now(),
            effective_cool(super::super::vram::local_pressure_active()),
        ) {
            return Some((t, true));
        }
        // a pool retired a moment ago (its last tile came free) is taken back before a new
        // heap is made: freeing and allocating a tile in turn made a new pool each time,
        // up to 18 GB of retired heaps in 2 s (#913). Its tiles are reused as freed tiles are
        // (zeroed), and they all cooled before it was retired.
        if let Some((heap, _, _)) = self.retired.pop() {
            let h = self.add_pool(heap);
            return Some(((h, 0), true));
        }
        let alloc_bytes = POOL_TILES as u64 * TILE as u64;
        // Video-memory residency ceilings (`UCL_LOCAL_BUDGET` / `UCL_RESIDENCY_HEADROOM_MB`):
        // pre-reserve `alloc_bytes` when under ceiling. When over ceiling, `reserve_local_budget`
        // wakes `ucl-local-reclaim` asynchronously off the STATE thread — NEVER refuse a sparse
        // window tile to `None` solely due to soft local budget: sparse windows back title-visible
        // CPU/GPU unified memory and GPU-view mirrors, where NULL tiles silently drop GPU writes
        // and read zeros (causing title null-deref crashes). Try a non-blocking local sparse
        // reclaim first to reuse a freed tile without growing VRAM; if none is ready, proceed with
        // `CreateHeap` and account it via `note_local_budget_default_alloc`.
        let reservation = match super::super::vram::reserve_local_budget(&self.dev, alloc_bytes) {
            Ok(r) => Some(r),
            Err(_refusal) => {
                if let Some(reused) = self.reclaim_local_sparse_inner(false) {
                    return Some(reused);
                }
                None
            }
        };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: alloc_bytes,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
        };
        // (a heap takes its time, with the state locked: what waits for its mapping goes first, a
        // CPU signal that asks meanwhile gives up after 2 ms)
        self.flush_pending();
        let mut heap: Option<ID3D12Heap> = None;
        unsafe fn create_pool_heap(dev: &ID3D12Device, desc: &D3D12_HEAP_DESC, heap: &mut Option<ID3D12Heap>) -> windows::core::Result<()> {
            #[cfg(test)]
            if tests::FAIL_HEAPS.with(|c| {
                let n = c.get();
                if n > 0 {
                    c.set(n - 1);
                    true
                } else {
                    false
                }
            }) {
                return Err(windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY));
            }
            super::super::title_textures::own_work(|| dev.CreateHeap(desc, heap))
        }
        if let Err(e) = create_pool_heap(&self.dev, &desc, &mut heap) {
            // Pressure recovery within sparse state: flush parked unmaps, wait briefly on our
            // sparse queue fence, drain quarantined/retired heaps, reuse a freed tile if any
            // became ready, otherwise retry CreateHeap once before reporting OOM.
            if let Some(reused) = self.reclaim_local_sparse() {
                return Some(reused);
            }
            if let Err(e2) = create_pool_heap(&self.dev, &desc, &mut heap) {
                let n = SPARSE_TILE_NONE.fetch_add(1, Ordering::Relaxed) + 1;
                crate::xlog_error!("sparse windows: take_tile failed with OOM after sparse reclaim ({e2}); sparse_tile_none={n}");
                let _ = e;
                return None;
            }
        }
        let Some(heap) = heap else {
            let n = SPARSE_TILE_NONE.fetch_add(1, Ordering::Relaxed) + 1;
            crate::xlog_error!("sparse windows: take_tile got null heap from CreateHeap; sparse_tile_none={n}");
            return None;
        };
        match reservation {
            Some(r) => r.commit(alloc_bytes),
            None => super::super::vram::note_local_budget_default_alloc(&self.dev, alloc_bytes),
        }
        if super::super::residency_priority::enabled() {
            self.pending_priority_heaps.push(heap.clone());
        }
        let _ = heap.SetName(windows::core::w!("ucl sparse tile pool"));
        let h = self.add_pool(heap);
        Some(((h, 0), false))
    }

    /// Take newly allocated sparse tile pool heaps to tag with `ResidencyTier::Low` strictly
    /// after dropping `STATE`.
    pub(super) fn take_pending_priority_heaps(&mut self) -> Option<(ID3D12Device, Vec<ID3D12Heap>)> {
        if self.pending_priority_heaps.is_empty() {
            return None;
        }
        Some((self.dev.clone(), std::mem::take(&mut self.pending_priority_heaps)))
    }

    /// `heap` becomes a pool of `tier` (`L1` local VRAM or `L0` non-local RAM) in a given-back
    /// pool's index if there is one; its tiles but the first, which the caller takes, go to the
    /// free list.
    fn add_pool_with_tier(&mut self, heap: ID3D12Heap, tier: PoolTier) -> u32 {
        let h = match self.pools.iter().position(|p| p.is_none()) {
            Some(i) => {
                self.pools[i] = Some(heap);
                i as u32
            }
            None => {
                self.pools.push(Some(heap));
                self.pools.len() as u32 - 1
            }
        };
        self.free.add_heap_with_tier(h, tier);
        h
    }

    /// `heap` becomes an `L1` local VRAM pool (in a given-back pool's index if there is one); its
    /// tiles but the first, which the caller takes, go to the free list.
    fn add_pool(&mut self, heap: ID3D12Heap) -> u32 {
        self.add_pool_with_tier(heap, PoolTier::L1)
    }

    /// Whether host physical RAM and non-local headroom allow allocating/spilling into `L0`.
    pub(super) fn l0_host_headroom_ok(&self) -> bool {
        #[cfg(test)]
        if TEST_ALLOW_L0_MIGRATE_HEAP.with(|c| c.get()) {
            return true;
        }
        crate::ram_telemetry::l0_spill_host_headroom_ok_with_avail(
            super::super::vram::cached_host_avail_phys(),
        ) && !super::super::vram::host_phys_low()
            && !super::super::vram::hard_total_pressure_active()
            && !super::super::vram::non_local_headroom_low()
    }

    /// Allocate a tile backed by a non-local `L0` 4 MiB pool heap, returning `(tile, reused)` where
    /// `reused == true` when the tile came from a free or retired `L0` pool (requiring zero-clear
    /// before mirror use) and `false` when freshly allocated by D3D12.
    pub(super) unsafe fn take_l0_tile_for_mirror(
        &mut self,
        allow_new_heap: bool,
    ) -> Option<((u32, u32), bool)> {
        if let Some(t) = self.free.pop_packed_l0() {
            return Some((t, true));
        }
        if let Some((heap, _, _)) = self.free.retired_l0.pop() {
            let h = self.add_pool_with_tier(heap, PoolTier::L0);
            return Some(((h, 0), true));
        }
        if !allow_new_heap {
            return None;
        }
        let alloc_bytes = POOL_TILES as u64 * TILE as u64;
        #[cfg(test)]
        let test_force_l0 = TEST_ALLOW_L0_MIGRATE_HEAP.with(|c| c.get());
        #[cfg(not(test))]
        let test_force_l0 = false;

        let props = if test_force_l0 {
            D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                CreationNodeMask: 0,
                VisibleNodeMask: 0,
            }
        } else {
            if self
                .free
                .l0_backoff_until
                .is_some_and(|until| std::time::Instant::now() < until)
            {
                return None;
            }
            let Some(props) = super::super::vram::sparse_l0_heap_properties(
                &self.dev,
                alloc_bytes,
            ) else {
                self.free.l0_backoff_until =
                    Some(std::time::Instant::now() + std::time::Duration::from_millis(500));
                return None;
            };
            props
        };

        let desc = D3D12_HEAP_DESC {
            SizeInBytes: alloc_bytes,
            Properties: props,
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        let created = super::super::title_textures::own_work(|| self.dev.CreateHeap(&desc, &mut heap));
        if created.is_err() {
            self.free.l0_backoff_until =
                Some(std::time::Instant::now() + std::time::Duration::from_secs(2));
            return None;
        }
        let heap = heap?;
        let raw = heap.as_raw() as usize;
        // Track the live sparse L0 pool heap under its dedicated `UCL_SPARSE_L0_MIRROR_CAP_MB`
        // quota without routing through `note_local_budget_fallback_l0` or cannibalizing `deferred`.
        super::super::vram::track_sparse_l0_resource(raw, alloc_bytes);
        self.free.track_l0_raw(raw);
        self.free.l0_backoff_until = None;
        if super::super::residency_priority::enabled() {
            self.pending_priority_heaps.push(heap.clone());
        }
        let _ = heap.SetName(windows::core::w!("ucl sparse L0 tile pool"));
        let h = self.add_pool_with_tier(heap, PoolTier::L0);
        Some(((h, 0), false))
    }

    /// Allocate a tile backed by a non-local `L0` 4 MiB pool heap for lossless cold `L1 -> L0`
    /// sparse tile migration. Reuses free/retired `L0` pools first; only allocates a brand-new
    /// 4 MiB `CUSTOM(NOT_AVAILABLE, L0)` heap when `allow_new_heap` is true and
    /// `vram::fallback_heap_properties` approves (verifying discrete GPU, total OS residency
    /// headroom, `effective_soft_l0_cap_bytes`, and host physical RAM + commit floors).
    unsafe fn take_l0_tile(&mut self, allow_new_heap: bool) -> Option<(u32, u32)> {
        self.take_l0_tile_for_mirror(allow_new_heap).map(|(tile, _)| tile)
    }

    /// Lazily create and cache a 4 MiB placed buffer spanning pool heap `h` so Phase-2
    /// compaction/migration can `CopyBufferRegion` any 64 KiB tile `(h, t)` at byte offset
    /// `t * TILE` between pool heaps without allocating extra VRAM.
    unsafe fn ensure_pool_copy_buf(&mut self, h: u32) -> Option<ID3D12Resource> {
        let idx = h as usize;
        if let Some(Some(existing)) = self.free.copy_bufs.get(idx) {
            return Some(existing.clone());
        }
        let heap = self.pools.get(idx)?.as_ref()?;
        let mut desc = buffer_desc(POOL_TILES as u64 * TILE as u64);
        desc.Flags = D3D12_RESOURCE_FLAG_NONE;
        let mut buf: Option<ID3D12Resource> = None;
        let ok = super::super::title_textures::own_work(|| {
            self.dev.CreatePlacedResource(
                heap,
                0,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buf,
            )
        });
        if ok.is_err() {
            return None;
        }
        let buf = buf?;
        let _ = buf.SetName(windows::core::w!("ucl sparse pool copy alias"));
        if idx >= self.free.copy_bufs.len() {
            self.free.copy_bufs.resize_with(idx + 1, || None);
        }
        self.free.copy_bufs[idx] = Some(buf.clone());
        Some(buf)
    }

    /// Advance a single `Behind` checkpoint non-blockingly without blocking on queue leases,
    /// without signaling any queue currently held by `deferred_queue`, and without dropping any
    /// `ID3D12CommandQueue` under `STATE`.
    unsafe fn advance_behind(
        &mut self,
        behind: &mut Behind,
        snapshot: impl FnOnce() -> super::super::present::QueueCompletionTry,
    ) {
        if behind.failed || behind.ready_to_check() {
            return;
        }
        let sparse_raw = self.queue.as_raw() as usize;
        let mut to_drop: Vec<ID3D12CommandQueue> = Vec::new();
        if !behind.asked {
            match snapshot() {
                super::super::present::QueueCompletionTry::Pending => {}
                super::super::present::QueueCompletionTry::Failed => {
                    behind.failed = true;
                    to_drop.extend(behind.todo.drain(..));
                }
                super::super::present::QueueCompletionTry::Ready { active, retiring } => {
                    behind.marks.extend(retiring);
                    let existing = std::mem::take(&mut behind.todo);
                    let mut seen = Vec::with_capacity(existing.len() + active.len());
                    let mut kept = Vec::with_capacity(existing.len() + active.len());
                    Self::choose_queues(
                        &self.dev,
                        sparse_raw,
                        existing.into_iter().chain(active),
                        &mut seen,
                        &mut kept,
                        &mut to_drop,
                    );
                    behind.todo = kept;
                    behind.asked = true;
                }
            }
        }
        if !behind.failed && behind.asked && !behind.todo.is_empty() {
            let pending = std::mem::take(&mut behind.todo);
            let mut remaining = Vec::new();
            let mut iter = pending.into_iter();
            while let Some(q) = iter.next() {
                let key = q.as_raw() as usize;
                if super::super::deferred_queue::is_queue_held(key) {
                    remaining.push(q);
                    continue;
                }
                let entry = match self.queue_fences.entry(key) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        match self.dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) {
                            Ok(fence) => entry.insert((fence, 0)),
                            Err(_) => {
                                behind.failed = true;
                                to_drop.push(q);
                                to_drop.extend(iter);
                                break;
                            }
                        }
                    }
                };
                let next = entry.1 + 1;
                match super::super::real::try_native_queue_signal(&q, &entry.0, next) {
                    None => remaining.push(q),
                    Some(Ok(())) => {
                        entry.1 = next;
                        behind.marks.push((entry.0.clone(), next));
                        to_drop.push(q);
                    }
                    Some(Err(_)) => {
                        behind.failed = true;
                        to_drop.push(q);
                        to_drop.extend(iter);
                        break;
                    }
                }
            }
            if behind.failed {
                to_drop.extend(remaining);
            } else {
                behind.todo = remaining;
            }
        }
        super::super::present::drop_later(to_drop);
    }

    pub(super) fn build_migration_blocked_vas(&self, dirty_tiles: &FxHashSet<usize>) -> Option<FxHashSet<usize>> {
        let mut blocked = dirty_tiles.clone();
        blocked.extend(self.pending.iter().copied());
        blocked.extend(self.fill.iter().copied());
        blocked.extend(self.parked.keys().copied());
        blocked.extend(self.kept.keys().copied());
        for &pg in &self.retry_pages {
            blocked.insert(pg & !(TILE - 1));
        }
        for &(a, n) in &self.to_zero {
            let end = a.saturating_add(n);
            let mut cur = a & !(TILE - 1);
            while cur < end {
                blocked.insert(cur);
                match cur.checked_add(TILE) {
                    Some(next) => cur = next,
                    None => break,
                }
            }
        }
        let Ok(rq) = self.readbacks.lock() else {
            // Fail closed if the readback queue mutex is poisoned: never skip readback
            // exclusions during compaction/migration.
            return None;
        };
        for (tiles, _) in rq.in_flight_writes.values() {
            blocked.extend(tiles.iter().copied());
        }
        for &va in rq.untracked_write_min_epoch.keys() {
            blocked.insert(va);
        }
        for job in &rq.rb_jobs {
            for &(va, _, len, _, _) in &job.copies {
                let end = va.saturating_add(len);
                let mut cur = va & !(TILE - 1);
                while cur < end {
                    blocked.insert(cur);
                    match cur.checked_add(TILE) {
                        Some(next) => cur = next,
                        None => break,
                    }
                }
            }
        }
        for job in &rq.imm_jobs {
            for &(va, _, _, _, _, _, _) in &job.writes {
                blocked.insert(va & !(TILE - 1));
            }
            for &(w, _, len) in &job.notes {
                let end = w.saturating_add(len);
                let mut cur = w & !(TILE - 1);
                while cur < end {
                    blocked.insert(cur);
                    match cur.checked_add(TILE) {
                        Some(next) => cur = next,
                        None => break,
                    }
                }
            }
            blocked.extend(job.write_tiles.iter().copied());
        }
        Some(blocked)
    }

    /// Return the production submission handoff gate for this `State::generation`, caching the
    /// `Arc` in `self.free.handoff_gate` so steady-state checks require zero mutex locks.
    pub(super) fn handoff_gate(&mut self) -> std::sync::Arc<super::super::real::CompactionHandoffGate> {
        if let Some((gen, ref gate)) = self.free.handoff_gate {
            if gen == self.generation {
                return std::sync::Arc::clone(gate);
            }
        }
        let gate = super::super::real::sparse_handoff_gate_for(self.generation);
        self.free.handoff_gate = Some((self.generation, std::sync::Arc::clone(&gate)));
        gate
    }

    /// Log the full sparse pool compaction diagnostic line (always emitted when sparse compaction
    /// or L0 migration is enabled, even with zero armed/committed plans).
    pub(super) fn log_compaction_summary(&mut self, tag: &str) {
        let _ = self.handoff_gate();
        let l0_pools = self
            .pools
            .iter()
            .enumerate()
            .filter(|&(h, p)| p.is_some() && self.free.is_l0(h))
            .count();
        let line = self.free.format_compaction_summary(tag, l0_pools);
        crate::xlog_info!("{line}");
    }

    /// Phase-2 atomic execution of an armed migration batch once its Phase-1 `Behind` checkpoint
    /// has completed across all prior GPU queues.
    #[allow(clippy::too_many_arguments)]
    unsafe fn commit_armed_migration(
        &mut self,
        plans: Vec<ArmedPoolPlan>,
        armed_submit: u64,
        effective_submit: u64,
        armed_handoff_epoch: u64,
        from_parked: bool,
        origin: ArmOrigin,
        extra: Option<&ID3D12CommandQueue>,
        dirty_tiles: &FxHashSet<usize>,
        sparse_done: u64,
        allow_new_l0_heap: bool,
        snapshot: impl FnOnce() -> super::super::present::QueueCompletionTry,
    ) -> CompactionOutcome {
        if !self.uploads_ordered {
            let total: usize = plans.iter().map(|p| p.tiles.len()).sum();
            self.free.note_migration_aborted(origin, total as u64);
            return CompactionOutcome { unordered: true, ..CompactionOutcome::default() };
        }
        if plans.is_empty() {
            return CompactionOutcome::default();
        }
        let handoff_gate = self.handoff_gate();
        if effective_submit > armed_submit || !handoff_gate.is_still_clean(armed_handoff_epoch) {
            // Fail closed on ANY intervening submit between Phase-1 arming and Phase-2 commit
            // (even for cold unchanged tiles), OR any prepared reader in or having crossed the
            // post-`before_execute` -> pre-`Execute` handoff window: `Behind` only covers work
            // submitted prior to arming, so an already-prepared reader could otherwise execute
            // with only its old wait `V` against the switched mapping. Abort so Phase 1 can re-arm
            // with a fresh `Behind` barrier.
            let total: usize = plans.iter().map(|p| p.tiles.len()).sum();
            self.free.note_migration_aborted(origin, total as u64);
            if origin == ArmOrigin::Submit {
                let _ = self.free.rearm_deferred_submit_compact_on_transient();
            }
            return CompactionOutcome::default();
        }
        let Some(blocked_vas) = self.build_migration_blocked_vas(dirty_tiles) else {
            let total: usize = plans.iter().map(|p| p.tiles.len()).sum();
            self.free.note_migration_aborted(origin, total as u64);
            return CompactionOutcome::default();
        };
        let excluded_src_heaps: FxHashSet<u32> = plans.iter().map(|p| p.src_heap).collect();

        struct ReadyMove {
            va: usize,
            wi: usize,
            src_tile: (u32, u32),
            dst_tile: (u32, u32),
            src_buf: ID3D12Resource,
            dst_buf: ID3D12Resource,
            to_l0: bool,
        }

        let mut ready_moves: Vec<ReadyMove> = Vec::new();
        let mut drained_pools = 0u64;
        let mut can_alloc_l0 = allow_new_l0_heap;

        for plan in plans {
            if plan.tiles.is_empty()
                || !self.free.is_l1(plan.src_heap as usize)
                || self.pools.get(plan.src_heap as usize).and_then(Option::as_ref).is_none()
                || self.free.heap_len(plan.src_heap as usize) < plan.armed_free_tiles
            {
                self.free.note_migration_aborted(origin, plan.tiles.len() as u64);
                continue;
            }
            let mut pool_valid = true;
            for armed in &plan.tiles {
                let current = self.mapped.get(&armed.va).map(|e| {
                    (e.pool, e.sent_rev, e.gen, e.holes, e.last_used_submit, e.gpu_written)
                });
                let not_before_blocked = self
                    .mapped
                    .get(&armed.va)
                    .is_none_or(|e| !fence_reached(sparse_done, e.not_before));
                let pv_blocked = self.has_view_or_again(armed.va)
                    || self.page_views.as_ref().is_some_and(|pv| {
                        pv.gone.iter().any(|b| b.overlaps(armed.va, armed.va.saturating_add(TILE)))
                    });
                let is_blocked = blocked_vas.contains(&armed.va)
                    || not_before_blocked
                    || pv_blocked
                    || self.pinned.contains_key(&armed.src_tile)
                    || self.aliased_tiles.contains_key(&armed.src_tile)
                    || self.tile_phys_home.contains_key(&armed.src_tile)
                    || self.window_index(armed.va).is_none();
                if !validate_armed_tile_unchanged(armed, current, is_blocked) {
                    pool_valid = false;
                    break;
                }
            }
            if !pool_valid {
                self.free.note_migration_aborted(origin, plan.tiles.len() as u64);
                continue;
            }

            let Some(src_buf) = self.ensure_pool_copy_buf(plan.src_heap) else {
                self.free.note_migration_aborted(origin, plan.tiles.len() as u64);
                continue;
            };

            let mut pool_moves: Vec<ReadyMove> = Vec::with_capacity(plan.tiles.len());
            let mut allocated_dsts: Vec<(u32, u32)> = Vec::with_capacity(plan.tiles.len());
            let mut alloc_ok = true;

            for armed in &plan.tiles {
                let dst_tile = if armed.to_l0 {
                    match self.take_l0_tile(can_alloc_l0) {
                        Some(t) => t,
                        None => {
                            can_alloc_l0 = false;
                            alloc_ok = false;
                            break;
                        }
                    }
                } else {
                    match self.free.pop_packed_excluding(&excluded_src_heaps) {
                        Some(t) => t,
                        None => {
                            alloc_ok = false;
                            break;
                        }
                    }
                };
                allocated_dsts.push(dst_tile);
                if dst_tile.0 == plan.src_heap || excluded_src_heaps.contains(&dst_tile.0) {
                    alloc_ok = false;
                    break;
                }
                let Some(dst_buf) = self.ensure_pool_copy_buf(dst_tile.0) else {
                    alloc_ok = false;
                    break;
                };
                let Some(wi) = self.window_index(armed.va) else {
                    alloc_ok = false;
                    break;
                };
                pool_moves.push(ReadyMove {
                    va: armed.va,
                    wi,
                    src_tile: armed.src_tile,
                    dst_tile,
                    src_buf: src_buf.clone(),
                    dst_buf,
                    to_l0: armed.to_l0,
                });
            }

            if !alloc_ok {
                for tile in allocated_dsts {
                    self.free.push(tile);
                }
                self.free.note_migration_aborted(origin, plan.tiles.len() as u64);
                continue;
            }
            drained_pools += 1;
            ready_moves.extend(pool_moves);
        }

        if ready_moves.is_empty() {
            return CompactionOutcome::default();
        }

        let BeginSlot::Ready(slot_idx) = self.begin_slot() else {
            for m in &ready_moves {
                self.free.push(m.dst_tile);
            }
            self.free.note_migration_aborted(origin, ready_moves.len() as u64);
            return CompactionOutcome::default();
        };

        {
            let list = &self.slots[slot_idx].list;
            list.ResourceBarrier(&[aliasing_barrier_all()]);
            for m in &ready_moves {
                list.CopyBufferRegion(
                    &m.dst_buf,
                    m.dst_tile.1 as u64 * TILE as u64,
                    &m.src_buf,
                    m.src_tile.1 as u64 * TILE as u64,
                    TILE as u64,
                );
            }
            list.ResourceBarrier(&[aliasing_barrier_all()]);
        }
        if super::super::sparse_submit_ring::on() {
            self.slots[slot_idx].tally.copy_elsewhere(ready_moves.len() * TILE);
        }

        match self.submit_slot(slot_idx, super::super::sparse_submit_ring::Kind::Other) {
            SubmitResult::Submitted => {}
            SubmitResult::NotSubmitted => {
                for m in &ready_moves {
                    self.free.push(m.dst_tile);
                }
                self.free.note_migration_aborted(origin, ready_moves.len() as u64);
                return CompactionOutcome::default();
            }
            SubmitResult::Unordered => {
                for m in &ready_moves {
                    self.free.retain_unordered_tile(m.dst_tile);
                }
                self.free.note_migration_aborted(origin, ready_moves.len() as u64);
                let _ = super::super::real::note_sparse_remap_committed();
                return CompactionOutcome { unordered: true, ..CompactionOutcome::default() };
            }
        }
        let copy_fence = self.value;

        let mut retained_raws: FxHashSet<usize> = FxHashSet::default();
        for m in &ready_moves {
            let sr = m.src_buf.as_raw() as usize;
            if retained_raws.insert(sr) {
                self.free.retiring_copy_bufs.push((m.src_buf.clone(), copy_fence));
            }
            let dr = m.dst_buf.as_raw() as usize;
            if retained_raws.insert(dr) {
                self.free.retiring_copy_bufs.push((m.dst_buf.clone(), copy_fence));
            }
        }

        let mut by_window: FxHashMap<usize, Vec<(usize, (u32, u32))>> = FxHashMap::default();
        let mut old_tiles: Vec<(u32, u32)> = Vec::with_capacity(ready_moves.len());
        let mut compacted_l1 = 0usize;
        let mut migrated_l0 = 0usize;

        for m in &ready_moves {
            by_window.entry(m.wi).or_default().push((m.va, m.dst_tile));
            old_tiles.push(m.src_tile);
            if m.to_l0 {
                migrated_l0 += 1;
            } else {
                compacted_l1 += 1;
            }
        }

        let mut sent_ws: Vec<usize> = Vec::new();
        for (wi, tiles) in by_window {
            let (b, r) = (self.windows[wi].0, self.windows[wi].1.clone());
            TILE_WORK[0].fetch_add(tiles.len() as u64, Ordering::Relaxed);
            TILE_WORK[1].fetch_add(1, Ordering::Relaxed);
            self.map_tiles(&r, b, &tiles);
            if self.page_views.is_some() {
                sent_ws.extend(tiles.iter().map(|&(w, _)| w));
            }
        }
        self.mapping_epoch = self.mapping_epoch.wrapping_add(1);
        if !self.signal_ordered() {
            // `self.signal_ordered()` left `self.value` at the last confirmed signaled fence
            // value and marked `self.uploads_ordered = false` so no submit can ever observe or
            // `Wait(...)` on an unsignaled fence. Do NOT publish into `e.not_before` or
            // `page_views`, and retain BOTH source and destination tiles off `self.free` (never
            // quarantining or recycling `old_tiles` while the remap has no covering signal).
            for m in &ready_moves {
                self.free.retain_unordered_tile(m.src_tile);
                self.free.retain_unordered_tile(m.dst_tile);
            }
            self.free.note_migration_aborted(origin, ready_moves.len() as u64);
            let _ = super::super::real::note_sparse_remap_committed();
            return CompactionOutcome { unordered: true, ..CompactionOutcome::default() };
        }
        let swap_val = self.value;
        let remap_gen = super::super::real::note_sparse_remap_committed();
        self.free.last_remap_val = swap_val;
        self.free.remap_gen = remap_gen;
        if let Some(pv) = self.page_views.as_mut() {
            pv.record_called(&sent_ws, swap_val);
        }

        for m in &ready_moves {
            if let Some(e) = self.mapped.get_mut(&m.va) {
                e.pool = m.dst_tile;
                e.not_before = swap_val;
            }
        }

        self.quarantine_tiles_with(old_tiles, extra, snapshot);
        let committed_tiles = (compacted_l1 + migrated_l0) as u64;
        self.free.compacted_l1_tiles += compacted_l1 as u64;
        self.free.migrated_l0_tiles += migrated_l0 as u64;
        if from_parked {
            self.free.note_migration_parked_committed(origin, committed_tiles);
        } else {
            self.free.note_migration_immediate_committed(origin, committed_tiles);
        }
        self.free.pools_drained += drained_pools;
        if migrated_l0 > 0 {
            crate::ram_telemetry::note_l0_spill_bytes((migrated_l0 * TILE) as u64);
        }

        CompactionOutcome { compacted_l1, migrated_l0, unordered: false }
    }

    /// Two-phase, deadlock-free sparse pool compaction and lossless cold `L1 -> L0` migration.
    ///
    /// - **Phase 2** (if `self.free.pending_migration` is armed): advances its non-blocking
    ///   `Behind` checkpoint across `self.fence` + active/retiring title queues. Once every mark
    ///   completes, re-validates every armed tile fail-closed (`validate_armed_tile_unchanged`)
    ///   and commits `AliasingBarrier -> CopyBufferRegion -> AliasingBarrier -> UpdateTileMappings`
    ///   on `self.queue`, quarantining old source tiles behind `swap_val` + title queues.
    /// - **Phase 1** (when `arm_new` is true and no migration is pending): builds per-pool
    ///   summaries for all live `L1` pools, selects whole-pool draining (`>= drain_free_pct`%
    ///   free) and cold `L1 -> L0` plans (`select_pool_compaction_and_migration_plans`), captures
    ///   a non-blocking `Behind` checkpoint, and either commits Phase 2 immediately (if all prior
    ///   GPU work is already finished) or parks the plan in `self.free.pending_migration`.
    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn compact_and_migrate_pools_with(
        &mut self,
        extra: Option<&ID3D12CommandQueue>,
        dirty_tiles: &FxHashSet<usize>,
        sparse_done: u64,
        local_pressure: bool,
        local_over_budget: bool,
        max_tiles: usize,
        arm_new: bool,
        snapshot: impl FnMut() -> super::super::present::QueueCompletionTry,
    ) -> CompactionOutcome {
        let origin = if extra.is_some() { ArmOrigin::Submit } else { ArmOrigin::Reclaim };
        self.compact_and_migrate_pools_with_origin(
            extra,
            dirty_tiles,
            sparse_done,
            local_pressure,
            local_over_budget,
            max_tiles,
            arm_new,
            origin,
            snapshot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn compact_and_migrate_pools_with_origin(
        &mut self,
        extra: Option<&ID3D12CommandQueue>,
        dirty_tiles: &FxHashSet<usize>,
        sparse_done: u64,
        local_pressure: bool,
        local_over_budget: bool,
        max_tiles: usize,
        arm_new: bool,
        origin: ArmOrigin,
        snapshot: impl FnMut() -> super::super::present::QueueCompletionTry,
    ) -> CompactionOutcome {
        let arm_mode = if arm_new { CompactArmMode::ArmAndPark } else { CompactArmMode::PollOnly };
        self.compact_and_migrate_pools_with_policy(
            extra,
            dirty_tiles,
            sparse_done,
            local_pressure,
            local_over_budget,
            max_tiles,
            arm_mode,
            origin,
            None,
            None,
            snapshot,
        )
    }

    /// Arm a deferred submit-origin compaction/migration plan strictly AFTER the triggering
    /// submission's `SparseSubmitHandoffGuard` has closed (`handoff_gate` quiescent), so the
    /// Phase-1 `armed_handoff_epoch` snapshot is captured AFTER that submit's enter/exit epoch
    /// bumps and is never self-invalidated by its own submission. If `handoff_gate` is still busy,
    /// preserves `deferred_submit_compact_due` for the next quiescent maintenance pass.
    pub(super) unsafe fn arm_deferred_submit_compaction_with(
        &mut self,
        sparse_done: u64,
        local_pressure: bool,
        local_over_budget: bool,
        max_tiles: usize,
        scan_deadline: Option<std::time::Instant>,
        snapshot: impl FnMut() -> super::super::present::QueueCompletionTry,
    ) -> CompactionOutcome {
        if !self.uploads_ordered {
            self.free.deferred_submit_compact_due = false;
            self.free.deferred_submit_compact_retries = 0;
            self.free.partial_scan = None;
            if let Some(mut pm) = self.free.pending_migration.take() {
                let n: usize = pm.pools.iter().map(|p| p.tiles.len()).sum();
                super::super::present::drop_later(std::mem::take(&mut pm.behind.todo));
                self.free.note_migration_aborted(pm.origin, n as u64);
            }
            return CompactionOutcome { unordered: true, ..CompactionOutcome::default() };
        }
        if self.free.has_pending_migration() || !self.free.take_deferred_submit_compact_due() {
            return CompactionOutcome::default();
        }
        let empty_dirty = FxHashSet::default();
        self.compact_and_migrate_pools_with_policy(
            None,
            &empty_dirty,
            sparse_done,
            local_pressure,
            local_over_budget,
            max_tiles,
            CompactArmMode::ArmAndPark,
            ArmOrigin::Submit,
            scan_deadline,
            None,
            snapshot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn compact_and_migrate_pools_with_policy(
        &mut self,
        extra: Option<&ID3D12CommandQueue>,
        dirty_tiles: &FxHashSet<usize>,
        sparse_done: u64,
        local_pressure: bool,
        local_over_budget: bool,
        max_tiles: usize,
        arm_mode: CompactArmMode,
        origin: ArmOrigin,
        scan_deadline: Option<std::time::Instant>,
        poll_submit_override: Option<u64>,
        mut snapshot: impl FnMut() -> super::super::present::QueueCompletionTry,
    ) -> CompactionOutcome {
        if !self.uploads_ordered {
            if let Some(mut pm) = self.free.pending_migration.take() {
                let n: usize = pm.pools.iter().map(|p| p.tiles.len()).sum();
                super::super::present::drop_later(std::mem::take(&mut pm.behind.todo));
                self.free.note_migration_aborted(pm.origin, n as u64);
            }
            return CompactionOutcome { unordered: true, ..CompactionOutcome::default() };
        }

        #[cfg(test)]
        let test_force_l0 = TEST_ALLOW_L0_MIGRATE_HEAP.with(|c| c.get());
        #[cfg(not(test))]
        let test_force_l0 = false;
        let l0_host_ok_now = self.l0_host_headroom_ok();
        let l0_host_headroom_ok = || l0_host_ok_now;
        let effective_submit = poll_submit_override.unwrap_or(self.diag.submits);

        if let Some(mut pm) = self.free.pending_migration.take() {
            let handoff_gate = self.handoff_gate();
            let submit_raced = effective_submit > pm.armed_submit
                || !handoff_gate.is_still_clean(pm.armed_handoff_epoch);
            if pm.behind.failed || submit_raced || pm.armed_at.elapsed() >= PENDING_MIGRATION_TTL {
                let n: usize = pm.pools.iter().map(|p| p.tiles.len()).sum();
                super::super::present::drop_later(std::mem::take(&mut pm.behind.todo));
                self.free.note_migration_aborted(pm.origin, n as u64);
                if submit_raced && pm.origin == ArmOrigin::Submit {
                    let _ = self.free.rearm_deferred_submit_compact_on_transient();
                }
                return CompactionOutcome::default();
            }
            if !pm.behind.ready_to_check() {
                self.advance_behind(&mut pm.behind, &mut snapshot);
            }
            if pm.behind.failed {
                let n: usize = pm.pools.iter().map(|p| p.tiles.len()).sum();
                super::super::present::drop_later(std::mem::take(&mut pm.behind.todo));
                self.free.note_migration_aborted(pm.origin, n as u64);
                return CompactionOutcome::default();
            }
            let ready = pm.behind.ready_to_check()
                && pm
                    .behind
                    .marks
                    .iter()
                    .all(|(f, v)| fence_reached(super::super::real::fence_completed(f), *v));
            if !ready {
                self.free.pending_migration = Some(pm);
                return CompactionOutcome::default();
            }
            let l0_host_ok = local_over_budget && sparse_l0_migrate_enabled() && l0_host_headroom_ok();
            let l0_backoff = !test_force_l0
                && self
                    .free
                    .l0_backoff_until
                    .is_some_and(|until| std::time::Instant::now() < until);
            let mut ready_pools = Vec::with_capacity(pm.pools.len());
            for plan in pm.pools {
                if !l0_host_ok && plan.tiles.iter().any(|t| t.to_l0) {
                    self.free.note_migration_aborted(pm.origin, plan.tiles.len() as u64);
                } else {
                    ready_pools.push(plan);
                }
            }
            let allow_new_l0 = l0_host_ok && !l0_backoff;
            return self.commit_armed_migration(
                ready_pools,
                pm.armed_submit,
                effective_submit,
                pm.armed_handoff_epoch,
                true,
                pm.origin,
                extra,
                dirty_tiles,
                sparse_done,
                allow_new_l0,
                snapshot,
            );
        }

        if arm_mode == CompactArmMode::PollOnly || max_tiles == 0 {
            return CompactionOutcome::default();
        }
        let compact_l1 = local_pressure && sparse_compact_enabled();
        let l0_env_ok = local_over_budget && sparse_l0_migrate_enabled();
        let has_reusable_l0 = self.free.total_l0 > 0 || !self.free.retired_l0.is_empty();
        let l0_backoff = !test_force_l0
            && self
                .free
                .l0_backoff_until
                .is_some_and(|until| std::time::Instant::now() < until);
        let l0_host_ok = l0_env_ok && l0_host_headroom_ok();
        let migrate_l0 = l0_host_ok && (has_reusable_l0 || !l0_backoff);
        if !compact_l1 && !migrate_l0 {
            if sparse_compact_enabled() || sparse_l0_migrate_enabled() {
                self.free.origin_stats_mut(origin).skipped_budget += 1;
            }
            return CompactionOutcome::default();
        }
        self.free.origin_stats_mut(origin).attempts += 1;
        let max_l0_tiles = if migrate_l0 {
            if !l0_backoff && l0_host_ok {
                max_tiles
            } else {
                self.free
                    .total_l0
                    .saturating_add(self.free.retired_l0.len().saturating_mul(POOL_TILES as usize))
                    .min(max_tiles)
            }
        } else {
            0
        };

        let Some(blocked_vas) = self.build_migration_blocked_vas(dirty_tiles) else {
            self.free.origin_stats_mut(origin).skipped_busy += 1;
            if arm_mode == CompactArmMode::ImmediateOrDeferPark {
                self.free.mark_deferred_submit_compact_due();
            } else if arm_mode == CompactArmMode::ArmAndPark && origin == ArmOrigin::Submit {
                let _ = self.free.rearm_deferred_submit_compact_on_transient();
            }
            return CompactionOutcome::default();
        };

        let drain_free_pct = effective_sparse_drain_free_pct(
            configured_sparse_drain_free_pct_override(),
            local_over_budget || super::super::vram::local_pressure_active(),
        );
        let can_resume = self.free.partial_scan.as_ref().is_some_and(|ps| {
            ps.mapping_epoch == self.mapping_epoch
                && ps.link_epoch == self.link_epoch
                && ps.pools_len == self.pools.len()
                && ps.mapped_len == self.mapped.len()
                && ps.mirrored == self.mirrored
                && ps.demoted_lazy == self.demoted_lazy
                && ps.compact_l1 == compact_l1
                && ps.migrate_l0 == migrate_l0
                && ps.drain_free_pct == drain_free_pct
                && !ps.dirty_excluded_any
        });
        let mut scan = if can_resume {
            let mut ps = self.free.partial_scan.take().unwrap();
            ps.chunks = ps.chunks.saturating_add(1);
            ps
        } else {
            self.free.partial_scan = None;
            let pools_len = self.pools.len();
            let mut l1_dest_pools: Vec<(u32, usize)> = Vec::new();
            let mut draining_ids: Vec<(usize, usize)> = Vec::new();
            let mut other_source_ids: Vec<(usize, usize)> = Vec::new();
            for (h, slot) in self.pools.iter().enumerate() {
                if slot.is_none() || !self.free.is_l1(h) {
                    continue;
                }
                let free_tiles = self.free.heap_len(h);
                if free_tiles >= POOL_TILES as usize {
                    continue;
                }
                if free_tiles > 0 {
                    l1_dest_pools.push((h as u32, free_tiles));
                }
                let is_draining_free = compact_l1
                    && free_tiles.saturating_mul(100)
                        >= (POOL_TILES as usize).saturating_mul(drain_free_pct);
                if is_draining_free {
                    draining_ids.push((h, free_tiles));
                } else if migrate_l0 {
                    other_source_ids.push((h, free_tiles));
                }
            }
            let total_sources = draining_ids.len() + other_source_ids.len();
            if total_sources == 0 || (!migrate_l0 && l1_dest_pools.len() < 2) {
                self.free.origin_stats_mut(origin).no_candidates += 1;
                if origin == ArmOrigin::Submit {
                    self.free.deferred_submit_compact_retries = 0;
                }
                return CompactionOutcome::default();
            }
            let use_window =
                scan_deadline.is_some() && total_sources > SPARSE_COMPACT_SCAN_POOL_WINDOW;
            let mut candidates: Vec<Option<PoolCandidateSummary>> = vec![None; pools_len];
            let mut remaining_candidates = 0usize;
            let mut next_pool_cursor = self.free.scan_pool_cursor;
            if !use_window {
                for (h, free_tiles) in draining_ids.into_iter().chain(other_source_ids.into_iter()) {
                    candidates[h] = Some(PoolCandidateSummary {
                        heap: h as u32,
                        free_tiles,
                        unmovable_tiles: 0,
                        cold_tiles: Vec::new(),
                        warm_tiles: Vec::new(),
                    });
                    remaining_candidates += 1;
                }
            } else {
                let start_cursor = if pools_len > 0 {
                    self.free.scan_pool_cursor % pools_len
                } else {
                    0
                };
                let mut ordered: Vec<(usize, usize)> = Vec::with_capacity(total_sources);
                for list in [draining_ids, other_source_ids] {
                    let split = list.partition_point(|&(h, _)| h < start_cursor);
                    ordered.extend_from_slice(&list[split..]);
                    ordered.extend_from_slice(&list[..split]);
                }
                for (h, free_tiles) in ordered.into_iter().take(SPARSE_COMPACT_SCAN_POOL_WINDOW) {
                    candidates[h] = Some(PoolCandidateSummary {
                        heap: h as u32,
                        free_tiles,
                        unmovable_tiles: 0,
                        cold_tiles: Vec::new(),
                        warm_tiles: Vec::new(),
                    });
                    remaining_candidates += 1;
                    next_pool_cursor = (h + 1) % pools_len.max(1);
                }
            }
            for &(h, _) in self.parked.values().chain(self.kept.values()) {
                if let Some(slot) = candidates.get_mut(h as usize) {
                    if slot.take().is_some() {
                        remaining_candidates = remaining_candidates.saturating_sub(1);
                    }
                }
            }
            if remaining_candidates == 0 {
                if use_window {
                    self.free.scan_pool_cursor = next_pool_cursor;
                }
                self.free.origin_stats_mut(origin).no_candidates += 1;
                if origin == ArmOrigin::Submit {
                    self.free.deferred_submit_compact_retries = 0;
                }
                return CompactionOutcome::default();
            }
            ResumableCompactScan {
                mapping_epoch: self.mapping_epoch,
                link_epoch: self.link_epoch,
                pools_len,
                mapped_len: self.mapped.len(),
                mirrored: self.mirrored,
                demoted_lazy: self.demoted_lazy,
                compact_l1,
                migrate_l0,
                drain_free_pct,
                next_run_va: None,
                runs_done: false,
                mirror_vas: Vec::new(),
                mirror_idx: 0,
                seen_in_mapped: 0,
                chunks: 1,
                dirty_excluded_any: false,
                window_used: use_window,
                next_pool_cursor,
                remaining_candidates,
                candidates,
                l1_dest_pools,
            }
        };

        let cold_age = sparse_migrate_cold_submits();
        let now_submit = self.diag.submits;
        let has_blocked = !blocked_vas.is_empty();
        let has_dirty = !dirty_tiles.is_empty();
        let has_pinned = !self.pinned.is_empty();
        let has_aliased = !self.aliased_tiles.is_empty();
        let has_phys_home = !self.tile_phys_home.is_empty();
        let has_pv = self.page_views.is_some();
        let has_pv_gone = self.page_views.as_ref().is_some_and(|pv| !pv.gone.is_empty());

        let inspect_tile = |scan: &mut ResumableCompactScan, va: usize, e: &TileEntry| {
            if e.pool == LAZY || e.pool.0 == SHADOW_POOL {
                return;
            }
            let h = e.pool.0 as usize;
            let Some(slot) = scan.candidates.get_mut(h) else {
                return;
            };
            let Some(sum) = slot.as_mut() else {
                return;
            };
            let pv_blocked = has_pv
                && (self.has_view_or_again(va)
                    || (has_pv_gone
                        && self.page_views.as_ref().is_some_and(|pv| {
                            pv.gone.iter().any(|b| b.overlaps(va, va.saturating_add(TILE)))
                        })));
            let unmovable = (has_blocked && blocked_vas.contains(&va))
                || !fence_reached(sparse_done, e.not_before)
                || pv_blocked
                || (has_pinned && self.pinned.contains_key(&e.pool))
                || (has_aliased && self.aliased_tiles.contains_key(&e.pool))
                || (has_phys_home && self.tile_phys_home.contains_key(&e.pool))
                || self.window_index(va).is_none();
            if unmovable {
                if has_dirty && dirty_tiles.contains(&va) {
                    scan.dirty_excluded_any = true;
                }
                *slot = None;
                scan.remaining_candidates = scan.remaining_candidates.saturating_sub(1);
                return;
            }
            let is_cold = is_tile_cold_for_l0_migration(
                e.gpu_written,
                e.last_used_submit,
                now_submit,
                cold_age,
            );
            let armed = ArmedMigrationTile {
                va,
                src_tile: e.pool,
                sent_rev: e.sent_rev,
                gen: e.gen,
                holes: e.holes,
                last_used_submit: e.last_used_submit,
                gpu_written: e.gpu_written,
                to_l0: false,
            };
            if is_cold {
                sum.cold_tiles.push(armed);
            } else {
                sum.warm_tiles.push(armed);
            }
        };

        let mut checked = 0usize;
        let mut timed_out = false;
        if !scan.runs_done && scan.remaining_candidates > 0 {
            let head = scan.next_run_va.and_then(|resume_va| {
                self.runs
                    .range(..=resume_va)
                    .next_back()
                    .and_then(|(_, &end)| (end > resume_va).then_some((resume_va, end)))
            });
            let tail_bound = scan
                .next_run_va
                .map_or(std::ops::Bound::Unbounded, std::ops::Bound::Excluded);
            let run_iter = head.into_iter().chain(
                self.runs
                    .range((tail_bound, std::ops::Bound::Unbounded))
                    .map(|(&s, &e)| (s, e)),
            );
            'runs_loop: for (run_start, run_end) in run_iter {
                let mut va = run_start;
                while va < run_end {
                    if (checked & 1023) == 1023
                        && scan_deadline.is_some_and(|dl| std::time::Instant::now() >= dl)
                    {
                        scan.next_run_va = Some(va);
                        timed_out = true;
                        break 'runs_loop;
                    }
                    checked += 1;
                    if let Some(e) = self.mapped.get(&va) {
                        scan.seen_in_mapped += 1;
                        inspect_tile(&mut scan, va, e);
                        if scan.remaining_candidates == 0 {
                            break 'runs_loop;
                        }
                    }
                    match va.checked_add(TILE) {
                        Some(next) => va = next,
                        None => break,
                    }
                }
            }
            if !timed_out {
                scan.runs_done = true;
                scan.next_run_va = None;
            }
        }

        if !timed_out && scan.remaining_candidates > 0 && !self.mirror_src.is_empty() {
            if scan.mirror_vas.is_empty() && scan.mirror_idx == 0 {
                scan.mirror_vas = self.mirror_src.keys().copied().collect();
            }
            while scan.mirror_idx < scan.mirror_vas.len() {
                if (checked & 1023) == 1023
                    && scan_deadline.is_some_and(|dl| std::time::Instant::now() >= dl)
                {
                    timed_out = true;
                    break;
                }
                let va = scan.mirror_vas[scan.mirror_idx];
                scan.mirror_idx += 1;
                checked += 1;
                if let Some(e) = self.mapped.get(&va) {
                    scan.seen_in_mapped += 1;
                    inspect_tile(&mut scan, va, e);
                    if scan.remaining_candidates == 0 {
                        break;
                    }
                }
            }
        }

        if !timed_out && scan.remaining_candidates > 0 && scan.seen_in_mapped < self.mapped.len() {
            // Safety fallback for any mapped tile not indexed in `runs` or `mirror_src`.
            for (&va, e) in &self.mapped {
                let in_runs = self
                    .runs
                    .range(..=va)
                    .next_back()
                    .is_some_and(|(_, &end)| end > va);
                if !in_runs && !self.mirror_src.contains_key(&va) {
                    inspect_tile(&mut scan, va, e);
                    if scan.remaining_candidates == 0 {
                        break;
                    }
                }
            }
        }

        if timed_out {
            self.free.partial_scan = Some(scan);
            self.free.origin_stats_mut(origin).scan_timeouts += 1;
            if arm_mode == CompactArmMode::ImmediateOrDeferPark {
                self.free.mark_deferred_submit_compact_due();
            } else if arm_mode == CompactArmMode::ArmAndPark && origin == ArmOrigin::Submit {
                let _ = self.free.rearm_deferred_submit_compact_on_transient();
            }
            return CompactionOutcome::default();
        }

        if scan.window_used {
            self.free.scan_pool_cursor = scan.next_pool_cursor;
        }

        if scan.chunks > 1 && scan.remaining_candidates > 0 {
            for (h, slot) in scan.candidates.iter_mut().enumerate() {
                let Some(sum) = slot.as_mut() else {
                    continue;
                };
                if self.pools.get(h).and_then(Option::as_ref).is_none() || !self.free.is_l1(h) {
                    *slot = None;
                    scan.remaining_candidates = scan.remaining_candidates.saturating_sub(1);
                    continue;
                }
                sum.free_tiles = self.free.heap_len(h);
                let mut refreshed_cold = Vec::new();
                let mut refreshed_warm = Vec::new();
                let mut valid = true;
                for t in sum.cold_tiles.iter().chain(sum.warm_tiles.iter()) {
                    let Some(e) = self.mapped.get(&t.va) else {
                        valid = false;
                        break;
                    };
                    let pv_blocked = has_pv
                        && (self.has_view_or_again(t.va)
                            || (has_pv_gone
                                && self.page_views.as_ref().is_some_and(|pv| {
                                    pv.gone.iter().any(|b| b.overlaps(t.va, t.va.saturating_add(TILE)))
                                })));
                    let unmovable = e.pool != t.src_tile
                        || (has_blocked && blocked_vas.contains(&t.va))
                        || !fence_reached(sparse_done, e.not_before)
                        || pv_blocked
                        || (has_pinned && self.pinned.contains_key(&e.pool))
                        || (has_aliased && self.aliased_tiles.contains_key(&e.pool))
                        || (has_phys_home && self.tile_phys_home.contains_key(&e.pool))
                        || self.window_index(t.va).is_none();
                    if unmovable {
                        valid = false;
                        break;
                    }
                    let armed = ArmedMigrationTile {
                        va: t.va,
                        src_tile: e.pool,
                        sent_rev: e.sent_rev,
                        gen: e.gen,
                        holes: e.holes,
                        last_used_submit: e.last_used_submit,
                        gpu_written: e.gpu_written,
                        to_l0: false,
                    };
                    if is_tile_cold_for_l0_migration(
                        e.gpu_written,
                        e.last_used_submit,
                        now_submit,
                        cold_age,
                    ) {
                        refreshed_cold.push(armed);
                    } else {
                        refreshed_warm.push(armed);
                    }
                }
                if !valid {
                    *slot = None;
                    scan.remaining_candidates = scan.remaining_candidates.saturating_sub(1);
                } else {
                    sum.cold_tiles = refreshed_cold;
                    sum.warm_tiles = refreshed_warm;
                }
            }
        }

        let mut summaries: Vec<PoolCandidateSummary> = Vec::new();
        let mut included_heaps: FxHashSet<u32> = FxHashSet::default();
        for sum in scan.candidates.into_iter().flatten() {
            included_heaps.insert(sum.heap);
            summaries.push(sum);
        }
        for (h, _) in scan.l1_dest_pools {
            if included_heaps.contains(&h) {
                continue;
            }
            let hi = h as usize;
            if self.pools.get(hi).and_then(Option::as_ref).is_some() && self.free.is_l1(hi) {
                let free_tiles = self.free.heap_len(hi);
                if free_tiles > 0 && free_tiles < POOL_TILES as usize {
                    summaries.push(PoolCandidateSummary {
                        heap: h,
                        free_tiles,
                        unmovable_tiles: 1,
                        cold_tiles: Vec::new(),
                        warm_tiles: Vec::new(),
                    });
                }
            }
        }

        let plans = select_pool_compaction_and_migration_plans(
            &summaries,
            compact_l1,
            drain_free_pct,
            migrate_l0 && max_l0_tiles > 0,
            max_tiles,
            max_l0_tiles,
        );
        if plans.is_empty() {
            self.free.origin_stats_mut(origin).no_candidates += 1;
            if origin == ArmOrigin::Submit {
                self.free.deferred_submit_compact_retries = 0;
            }
            return CompactionOutcome::default();
        }

        let handoff_gate = self.handoff_gate();
        if arm_mode == CompactArmMode::ImmediateOrDeferPark {
            // Submit-origin path BEFORE `note_sparse_prepared_for_submit`: commit immediately
            // in-place if all prior GPU work is already complete (`ready_now`), otherwise defer
            // Phase-1 parking to post-handoff maintenance so our own submit's handoff epoch bump
            // never self-invalidates a newly parked plan.
            let extra_owned = extra
                .filter(|q| super::super::present::queue_accepts_internal_work(q.as_raw() as usize))
                .cloned();
            let mut behind = Behind::new((self.fence.clone(), self.value), extra_owned);
            self.advance_behind(&mut behind, &mut snapshot);
            let ready_now = !behind.failed
                && behind.ready_to_check()
                && behind
                    .marks
                    .iter()
                    .all(|(f, v)| fence_reached(super::super::real::fence_completed(f), *v));
            super::super::present::drop_later(std::mem::take(&mut behind.todo));
            if !ready_now {
                self.free.origin_stats_mut(origin).skipped_busy += 1;
                self.free.mark_deferred_submit_compact_due();
                return CompactionOutcome::default();
            }
            let Some(armed_handoff_epoch) = handoff_gate.try_snapshot() else {
                self.free.origin_stats_mut(origin).skipped_busy += 1;
                self.free.mark_deferred_submit_compact_due();
                return CompactionOutcome::default();
            };
            self.free.deferred_submit_compact_retries = 0;
            return self.commit_armed_migration(
                plans,
                now_submit,
                now_submit,
                armed_handoff_epoch,
                false,
                origin,
                extra,
                dirty_tiles,
                sparse_done,
                migrate_l0 && !l0_backoff && l0_host_ok,
                snapshot,
            );
        }

        let Some(armed_handoff_epoch) = handoff_gate.try_snapshot() else {
            self.free.origin_stats_mut(origin).skipped_busy += 1;
            if origin == ArmOrigin::Submit {
                let _ = self.free.rearm_deferred_submit_compact_on_transient();
            }
            return CompactionOutcome::default();
        };
        if origin == ArmOrigin::Submit {
            self.free.deferred_submit_compact_retries = 0;
        }

        let extra_owned = extra
            .filter(|q| super::super::present::queue_accepts_internal_work(q.as_raw() as usize))
            .cloned();
        let mut behind = Behind::new((self.fence.clone(), self.value), extra_owned);
        self.advance_behind(&mut behind, &mut snapshot);
        if behind.failed {
            super::super::present::drop_later(std::mem::take(&mut behind.todo));
            let n: usize = plans.iter().map(|p| p.tiles.len()).sum();
            self.free.note_migration_aborted(origin, n as u64);
            return CompactionOutcome::default();
        }
        let ready_now = behind.ready_to_check()
            && behind
                .marks
                .iter()
                .all(|(f, v)| fence_reached(super::super::real::fence_completed(f), *v));
        if ready_now {
            super::super::present::drop_later(std::mem::take(&mut behind.todo));
            return self.commit_armed_migration(
                plans,
                now_submit,
                now_submit,
                armed_handoff_epoch,
                false,
                origin,
                extra,
                dirty_tiles,
                sparse_done,
                migrate_l0 && !l0_backoff && l0_host_ok,
                snapshot,
            );
        }
        self.free.note_migration_parked(origin);
        self.free.pending_migration = Some(PendingMigration {
            pools: plans,
            behind,
            armed_at: std::time::Instant::now(),
            armed_submit: now_submit,
            armed_handoff_epoch,
            origin,
        });
        CompactionOutcome::default()
    }

    /// Non-submitting poll for any parked Phase-1 pool migration plan (never increments
    /// `self.diag.submits` and never arms a new plan). Safe to call from reclaim / idle /
    /// maintenance ticks while `self.diag.submits == armed_submit`; any intervening submit
    /// (`self.diag.submits > armed_submit`) still aborts the parked plan fail-closed.
    pub(super) unsafe fn poll_pending_pool_migration_with(
        &mut self,
        sparse_done: u64,
        local_over_budget: bool,
        snapshot: impl FnMut() -> super::super::present::QueueCompletionTry,
    ) -> CompactionOutcome {
        if !self.uploads_ordered {
            if let Some(mut pm) = self.free.pending_migration.take() {
                let n: usize = pm.pools.iter().map(|p| p.tiles.len()).sum();
                super::super::present::drop_later(std::mem::take(&mut pm.behind.todo));
                self.free.note_migration_aborted(pm.origin, n as u64);
            }
            return CompactionOutcome { unordered: true, ..CompactionOutcome::default() };
        }
        if !self.free.has_pending_migration() {
            return CompactionOutcome::default();
        }
        let empty_dirty = FxHashSet::default();
        self.compact_and_migrate_pools_with_origin(
            None,
            &empty_dirty,
            sparse_done,
            true,
            local_over_budget,
            reclaim_migrate_batch_max(),
            false,
            ArmOrigin::Reclaim,
            snapshot,
        )
    }

    /// Move every live pool heap whose free list already holds all `POOL_TILES` tiles into
    /// `self.retired` (`L1`) or `self.free.retired_l0` (`L0`), stamped with `(self.value, now)`.
    /// Returns the number of `L1` heaps retired.
    pub(super) fn retire_all_free_heaps_now(&mut self, now: std::time::Instant) -> usize {
        let mut retired = 0usize;
        for h in 0..self.pools.len() {
            if self.pools[h].is_some() && self.free.heap_len(h) >= POOL_TILES as usize {
                let is_l0 = self.free.is_l0(h);
                self.free.clear_heap(h, self.value);
                if let Some(heap) = self.pools[h].take() {
                    if is_l0 {
                        self.free.retired_l0.push((heap, self.value, now));
                    } else {
                        self.retired.push((heap, self.value, now));
                        retired += 1;
                    }
                }
            }
        }
        retired
    }

    /// Pools whose every tile is free again (cooled, `COOL`) go (their video memory – and as much
    /// of the system's commit: a retail game's homes of physical pages left 0.75 GB of pools for
    /// 0.29 GB of tiles in use). Call after their tiles are unmapped and signalled. `done`: the
    /// value the sparse queue's fence has reached. Returns GPU-completed retired `L1` heaps whose
    /// hold age `>= retired_hold` so callers can drop them cleanly; `L0` heaps move into
    /// `self.free.retired_l0` and are drained via `FreePools::drain_completed_retired_l0`.
    pub(super) fn retire_free_pools_with_policy(
        &mut self,
        done: u64,
        retired_hold: std::time::Duration,
        cool: std::time::Duration,
    ) -> Vec<ID3D12Heap> {
        let now = std::time::Instant::now();
        self.retire_tried = now;
        let mut kept = Vec::with_capacity(self.retired.len());
        let mut released = Vec::new();
        for (heap, v, at) in std::mem::take(&mut self.retired) {
            if done >= v && now.duration_since(at) >= retired_hold {
                released.push(heap);
            } else {
                kept.push((heap, v, at));
            }
        }
        self.retired = kept;
        self.free.drain_cooling_with(&mut self.cooling, now, cool);
        let gone: Vec<usize> = free_heaps_with(&self.free, &self.cooling, self.pools.len(), now, cool)
            .into_iter()
            .filter(|&h| self.pools[h].is_some())
            .collect();
        for h in gone {
            let is_l0 = self.free.is_l0(h);
            self.free.clear_heap(h, self.value);
            if let Some(heap) = self.pools[h].take() {
                if is_l0 {
                    self.free.retired_l0.push((heap, self.value, now));
                } else {
                    self.retired.push((heap, self.value, now));
                }
            }
        }
        released
    }

    pub(super) fn retire_free_pools_with(&mut self, done: u64) {
        let pressure = super::super::vram::local_pressure_active();
        let hold = sparse_retired_hold(pressure);
        let cool = effective_cool(pressure);
        let now = std::time::Instant::now();
        let released = self.retire_free_pools_with_policy(done, hold, cool);
        let (l0_released, l0_raws) = self.free.drain_completed_retired_l0(done, hold, now);
        let copy_bufs = self.free.reap_copy_bufs(done);
        drop(copy_bufs);
        drop(released);
        drop_retired_l0_heaps(l0_released, l0_raws);
    }

    pub(super) fn retire_free_pools(&mut self) {
        self.retire_free_pools_with(unsafe { super::super::real::fence_completed(&self.fence) });
    }

    /// `tiles` without those in a part of a window that is not ready (`view_parts`), or None when
    /// there are none: a mapping there loses the device. No tile gets memory in such a part, so
    /// only an unmap of one that never had any is expected here.
    fn open_only<T: Copy>(&self, tiles: &[T], at: impl Fn(&T) -> usize) -> Option<Vec<T>> {
        let parts = self.parts.as_ref()?;
        let open = |t: &T| parts.is_ready(at(t), TILE);
        (!tiles.iter().all(open)).then(|| tiles.iter().copied().filter(open).collect())
    }

    /// Map `tiles` (tile addresses) of `res` (starting at `res_base`) onto pool tiles,
    /// batched per pool heap with contiguous runs merged into single regions.
    pub(super) unsafe fn map_tiles(&self, res: &ID3D12Resource, res_base: usize, tiles: &[(usize, (u32, u32))]) {
        let open = self.open_only(tiles, |t| t.0);
        debug_assert!(open.is_none(), "a tile has memory in a part of its window that is not ready");
        let tiles = open.as_deref().unwrap_or(tiles);
        if tiles.is_empty() {
            return;
        }
        let mut by_heap: FxHashMap<u32, Vec<(u32, u32)>> = FxHashMap::default();
        debug_assert!(tiles.iter().all(|t| t.1 != LAZY), "a tile with no video memory is mapped nowhere");
        for &(a, (h, t)) in tiles {
            by_heap.entry(h).or_default().push((((a - res_base) / TILE) as u32, t));
        }
        count_tile_calls(res_base, false, by_heap.len(), tiles.len());
        if super::super::sparse_submit_ring::on() {
            // (done once the next value on the same queue is signalled)
            self.ring_remaps.borrow_mut().note(tiles.iter().map(|t| t.0), self.value + 1);
        }
        for (h, mut pairs) in by_heap {
            pairs.sort_unstable_by_key(|&(x, _)| x);
            let mut coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = Vec::with_capacity(pairs.len());
            let mut regions: Vec<D3D12_TILE_REGION_SIZE> = Vec::with_capacity(pairs.len());
            let mut flags: Vec<D3D12_TILE_RANGE_FLAGS> = Vec::with_capacity(pairs.len());
            let mut offsets: Vec<u32> = Vec::with_capacity(pairs.len());
            let mut counts: Vec<u32> = Vec::with_capacity(pairs.len());
            let mut i = 0;
            while i < pairs.len() {
                let (x0, t0) = pairs[i];
                let mut run = 1u32;
                while i + (run as usize) < pairs.len() {
                    let (nx, nt) = pairs[i + run as usize];
                    if nx == x0 + run && nt == t0 + run {
                        run += 1;
                    } else {
                        break;
                    }
                }
                coords.push(D3D12_TILED_RESOURCE_COORDINATE { X: x0, ..Default::default() });
                regions.push(D3D12_TILE_REGION_SIZE { NumTiles: run, UseBox: false.into(), ..Default::default() });
                flags.push(D3D12_TILE_RANGE_FLAG_NONE);
                offsets.push(t0);
                counts.push(run);
                i += run as usize;
            }
            super::super::real::send_tile_mapping(&self.queue, || {
                self.queue.UpdateTileMappings(
                    res,
                    coords.len() as u32,
                    Some(coords.as_ptr()),
                    Some(regions.as_ptr()),
                    self.pools[h as usize].as_ref().expect("a pool tile of a live pool"),
                    flags.len() as u32,
                    Some(flags.as_ptr()),
                    Some(offsets.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            });
        }
        #[cfg(test)]
        if self.page_views.is_some() {
            let res_va = res.GetGPUVirtualAddress();
            let mut sent = self.sent_tiles.borrow_mut();
            for &(a, _) in tiles {
                sent.push((res_va + (a - res_base) as u64, false));
            }
        }
    }

    pub(super) unsafe fn unmap_tiles(&self, res: &ID3D12Resource, res_base: usize, tiles: &[usize]) {
        let open = self.open_only(tiles, |&t| t);
        let tiles = open.as_deref().unwrap_or(tiles);
        if tiles.is_empty() {
            return;
        }
        let mut xs: Vec<u32> = tiles.iter().map(|&a| ((a - res_base) / TILE) as u32).collect();
        xs.sort_unstable();
        let mut coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = Vec::with_capacity(xs.len());
        let mut regions: Vec<D3D12_TILE_REGION_SIZE> = Vec::with_capacity(xs.len());
        let mut flags: Vec<D3D12_TILE_RANGE_FLAGS> = Vec::with_capacity(xs.len());
        let mut offsets: Vec<u32> = Vec::with_capacity(xs.len());
        let mut counts: Vec<u32> = Vec::with_capacity(xs.len());
        // (`UCL_VIEW_POISON`: onto the poison tile; otherwise on Tier-1 devices onto the shared
        // contiguous zero heap in `FLAG_NONE` chunks so adjacent tiles coalesce in the kernel VM map)
        let (fallback, zero_tiles, is_poison) = if let Some(p) = self.poison.as_ref() {
            (Some(&p.heap), 0u32, true)
        } else if let Some((h, t)) = self.zero_heap.as_ref() {
            (Some(h), *t, false)
        } else {
            (None, 0u32, false)
        };
        let mut i = 0;
        while i < xs.len() {
            let x0 = xs[i];
            let mut run = 1u32;
            while i + (run as usize) < xs.len() && xs[i + run as usize] == x0 + run {
                run += 1;
            }
            coords.push(D3D12_TILED_RESOURCE_COORDINATE { X: x0, ..Default::default() });
            regions.push(D3D12_TILE_REGION_SIZE { NumTiles: run, UseBox: false.into(), ..Default::default() });
            push_unmap_tile_ranges(run, zero_tiles, is_poison, &mut flags, &mut offsets, &mut counts);
            i += run as usize;
        }
        count_tile_calls(res_base, true, 1, tiles.len());
        if super::super::sparse_submit_ring::on() {
            self.ring_remaps.borrow_mut().note(tiles.iter().copied(), self.value + 1);
        }
        super::super::real::send_tile_mapping(&self.queue, || {
            self.queue.UpdateTileMappings(
                res,
                coords.len() as u32,
                Some(coords.as_ptr()),
                Some(regions.as_ptr()),
                fallback,
                flags.len() as u32,
                Some(flags.as_ptr()),
                fallback.map(|_| offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        });
        #[cfg(test)]
        if self.page_views.is_some() {
            let res_va = res.GetGPUVirtualAddress();
            let mut sent = self.sent_tiles.borrow_mut();
            for &a in tiles {
                sent.push((res_va + (a - res_base) as u64, true));
            }
        }
    }

    /// `UCL_VIEW_POISON`: every tile of `res` (`tiles` of them) onto the poison tile, before the
    /// tiles with video memory are mapped over it.
    pub(super) unsafe fn poison_all(&self, res: &ID3D12Resource, tiles: u32) {
        let Some(p) = &self.poison else { return };
        if tiles == 0 {
            return;
        }
        if super::super::sparse_submit_ring::on() {
            // (whole windows: counted, not kept tile by tile)
            self.ring_remaps.borrow_mut().note_count(tiles as u64, self.value + 1);
        }
        let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
        let region = D3D12_TILE_REGION_SIZE { NumTiles: tiles, UseBox: false.into(), ..Default::default() };
        let (flag, off) = (D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE, 0u32);
        super::super::real::send_tile_mapping(&self.queue, || self.queue.UpdateTileMappings(res, 1, Some(&coord), Some(&region), &p.heap, 1, Some(&flag), Some(&off), Some(&tiles), D3D12_TILE_MAPPING_FLAG_NONE));
    }

    /// `UCL_VIEW_POISON`: a tile of video memory filled with `pattern`, and every tile of the
    /// windows mapped onto it (one call each, before any has video memory of its own); unmapped
    /// tiles go back to it from here on (`unmap_tiles`), and a buffer placed in a window starts
    /// on it (`place_buffer`). Many tiles of reserved buffers on one tile of a heap is what
    /// `REUSE_SINGLE_TILE` is for. Logged and left off when the tile cannot be made.
    pub(super) unsafe fn poison_windows(&mut self, pattern: u32) {
        let made = (|| -> windows::core::Result<Poison> {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: TILE as u64,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
            };
            let mut heap: Option<ID3D12Heap> = None;
            super::super::title_textures::own_work(|| self.dev.CreateHeap(&desc, &mut heap))?;
            let heap = heap.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
            let _ = heap.SetName(windows::core::w!("ucl poison tile"));
            let mut d = buffer_desc(TILE as u64);
            d.Flags = D3D12_RESOURCE_FLAG_NONE;
            let mut buf: Option<ID3D12Resource> = None;
            super::super::title_textures::own_work(|| {
                self.dev.CreatePlacedResource(&heap, 0, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut buf)
            })?;
            let Some(buf) = buf else { return Err(windows::Win32::Foundation::E_FAIL.into()) };
            let src = create_internal_committed_buffer(
                &self.dev,
                D3D12_HEAP_TYPE_UPLOAD,
                TILE as u64,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;
            let mut p = std::ptr::null_mut();
            src.Map(0, None, Some(&mut p))?;
            std::slice::from_raw_parts_mut(p as *mut u32, TILE / 4).fill(pattern);
            src.Unmap(0, None);
            Ok(Poison { heap, buf, src, at: std::time::Instant::now() })
        })();
        match made {
            Ok(p) => self.poison = Some(p),
            Err(e) => {
                crate::xlog_warn!("UCL_VIEW_POISON: no poison tile ({e}) – tiles without video memory read zeros");
                return;
            }
        }
        let windows: Vec<ID3D12Resource> = self.windows.iter().map(|w| w.1.clone()).collect();
        let mut tiles = 0u64;
        for r in &windows {
            let n = (r.GetDesc().Width as usize).div_ceil(TILE) as u32;
            self.poison_all(r, n);
            tiles += n as u64;
        }
        self.refresh_poison();
        crate::xlog_info!("UCL_VIEW_POISON: {tiles} tiles of {} window(s) show {pattern:#010x} where they have no video memory", windows.len());
    }

    /// The poison tile filled with its pattern again (at most once every 16 ms: at a submit),
    /// on the sparse queue the title's queues wait for.
    pub(super) unsafe fn refresh_poison(&mut self) {
        let Some((buf, src)) = self.poison.as_mut().map(|p| {
            p.at = std::time::Instant::now();
            (p.buf.clone(), p.src.clone())
        }) else {
            return;
        };
        // (no slot free without a wait, or none could be reset: the pattern goes back at a later submit)
        let BeginSlot::Ready(idx) = self.begin_slot() else { return };
        self.slots[idx].list.CopyBufferRegion(&buf, 0, &src, 0, TILE as u64);
        if super::super::sparse_submit_ring::on() {
            self.slots[idx].tally.copy_elsewhere(TILE);
        }
        let _ = self.submit_slot(idx, super::super::sparse_submit_ring::Kind::Other);
    }

    /// `ensure_mapped` for a commit with `lazy_commits`: the tiles of `[a, a + n)` are listed
    /// (watched, scanned, their holes kept) with no video memory (`LAZY`). A tile still mapped
    /// from before (parked, or kept for a buffer) is taken back as it is.
    pub(super) unsafe fn ensure_listed(&mut self, a: usize, n: usize) {
        let end = a.saturating_add(n);
        let mut t = a & !(TILE - 1);
        let mut new = false;
        while t < end {
            if !self.mapped.contains_key(&t) && !self.mirror_src.contains_key(&t) && self.window_index(t).is_some() {
                if self.parked.contains_key(&t) || self.kept.contains_key(&t) {
                    self.ensure_mapped(t, TILE, |_| (0xFFFF, 0));
                } else {
                    self.insert_tile(t, TileEntry::with_holes(LAZY, 0xFFFF));
                    early_add(&mut self.runs, t, t + TILE);
                    new = true;
                }
            }
            match t.checked_add(TILE) {
                Some(next) => t = next,
                None => break,
            }
        }
        if new {
            MAPPED_GEN.fetch_add(1, Ordering::Release);
        }
    }

    /// The `LAZY` tiles of `[a, a + n)` get their video memory now (their mapping is pending,
    /// as `ensure_mapped` leaves it): (the tiles that did, those left without). A tile used
    /// before goes to `reused` as the run to clear, which the caller sees to before anything is
    /// written there. A moment after no video memory was found (`no_memory`) only tiles at hand
    /// are taken, as in `new_mirror`, but with `force` (a placed buffer maps its tiles once).
    pub(super) unsafe fn materialize(&mut self, a: usize, n: usize, force: bool, reused: &mut Vec<(usize, usize)>) -> (usize, usize) {
        let end = a.saturating_add(n);
        let mut t = a & !(TILE - 1);
        let (mut got, mut left, mut closed) = (0, 0, 0);
        while t < end {
            let lazy = self.mapped.get(&t).is_some_and(|e| e.pool == LAZY);
            if lazy && !self.tile_open(t) {
                // (no lack of video memory: the other tiles get theirs)
                closed += 1;
            } else if lazy {
                let at_hand = !self.free.is_empty()
                    || cooled_with(
                        &self.cooling,
                        std::time::Instant::now(),
                        effective_cool(super::super::vram::local_pressure_active()),
                    )
                    || !self.retired.is_empty();
                let wait = left > 0 || (!force && self.short_of_memory() && !at_hand);
                match if wait { None } else { self.take_tile() } {
                    Some((tile, used)) => {
                        debug_assert!(
                            !self.is_view_live_or_leaving(t),
                            "LAZY tile {t:#x} must not coexist with a live or leaving page view"
                        );
                        let not_before = self.value + 1;
                        let submit = self.diag.submits;
                        if let Some(e) = self.mapped.get_mut(&t) {
                            e.pool = tile;
                            e.not_before = not_before;
                            e.last_used_submit = submit;
                        }
                        self.demoted_lazy = self.demoted_lazy.saturating_sub(1);
                        if used {
                            reused.push((t, TILE));
                        }
                        self.pending.push(t);
                        got += 1;
                    }
                    None => {
                        if !wait {
                            self.no_memory = Some(std::time::Instant::now());
                        }
                        left += 1;
                    }
                }
            }
            match t.checked_add(TILE) {
                Some(next) => t = next,
                None => break,
            }
        }
        (got, left + closed)
    }

    /// The title's lists about to be submitted write `ranges` on the GPU (`will_write`): their
    /// tiles listed with no video memory get it, cleared at this submit before the lists run.
    pub(super) unsafe fn give_memory(&mut self, ranges: &[(usize, usize)]) {
        let mut reused = Vec::new();
        for &(a, n) in ranges {
            self.materialize(a, n, false, &mut reused);
        }
        self.to_zero.extend(reused);
    }

    /// tiles of `[a, a + n)` get video memory (mapped in their window); `initial_state` supplies
    /// the initial `(holes, untrusted protection)` masks for each newly mapped 64 KiB tile. Tiles
    /// over a CPU view (`mirror_src`) are left to `new_mirror`.
    pub(super) unsafe fn ensure_mapped(&mut self, a: usize, n: usize, mut initial_state: impl FnMut(usize) -> (u16, u16)) {
        if n == 0 {
            return;
        }
        let first = a & !(TILE - 1);
        let end = a.saturating_add(n);
        let mut new = false;
        let mut unparked = false;
        let mut detach_by_window: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        let mut t = first;
        while t < end {
            if !self.mapped.contains_key(&t) && !self.mirror_src.contains_key(&t) && self.window_index(t).is_some() && self.tile_open(t) {
                // still mapped there: no new mapping, what it held is cleared — unless another
                // live VA currently aliases this pool tile, in which case detaching `t` to a fresh
                // tile avoids zeroing or clobbering the other holder's data.
                let reuse_existing = self
                    .parked
                    .get(&t)
                    .or_else(|| self.kept.get(&t))
                    .copied()
                    .filter(|&tile| !alias_has_other_holder(&self.aliased_tiles, t, tile));
                if let Some(tile) = reuse_existing {
                    self.parked.remove(&t);
                    self.kept.remove(&t);
                    self.forget_tile_phys_home(tile);
                    let (holes, not_rw) = initial_state(t);
                    let mut entry = TileEntry::with_holes(tile, holes);
                    entry.not_rw = not_rw;
                    entry.not_before = self.value + 1;
                    entry.last_used_submit = self.diag.submits;
                    self.insert_tile(t, entry);
                    early_add(&mut self.runs, t, t + TILE);
                    self.to_zero.insert((t, TILE));
                    unparked = true;
                } else {
                    let Some((tile, reused)) = self.take_tile() else {
                        if super::super::vram::local_budget_enabled() {
                            self.no_memory = Some(std::time::Instant::now());
                        }
                        // Detach any stale parked/kept aliased window mapping from `t..end` so
                        // the window cannot keep showing the previous page while another live VA
                        // and any placed buffer keep `old_tile`.
                        if !self.aliased_tiles.is_empty() {
                            while t < end {
                                if !self.mapped.contains_key(&t) && !self.mirror_src.contains_key(&t) {
                                    let stale = self
                                        .parked
                                        .get(&t)
                                        .or_else(|| self.kept.get(&t))
                                        .copied()
                                        .filter(|&old| alias_has_other_holder(&self.aliased_tiles, t, old));
                                    if let Some(old_tile) = stale {
                                        self.parked.remove(&t);
                                        self.kept.remove(&t);
                                        alias_remove_holder(&mut self.aliased_tiles, t, old_tile);
                                        if let Some(wi) = self.window_index(t) {
                                            detach_by_window.entry(wi).or_default().push(t);
                                        }
                                    }
                                }
                                match t.checked_add(TILE) {
                                    Some(next) => t = next,
                                    None => break,
                                }
                            }
                        }
                        break;
                    };
                    if let Some(old_tile) = self.parked.remove(&t).or_else(|| self.kept.remove(&t)) {
                        alias_remove_holder(&mut self.aliased_tiles, t, old_tile);
                    }
                    let (holes, not_rw) = initial_state(t);
                    let mut entry = TileEntry::with_holes(tile, holes);
                    entry.not_rw = not_rw;
                    entry.not_before = self.value + 1;
                    entry.last_used_submit = self.diag.submits;
                    self.insert_tile(t, entry);
                    early_add(&mut self.runs, t, t + TILE);
                    if reused {
                        self.to_zero.insert((t, TILE));
                    }
                    self.pending.push(t);
                    new = true;
                }
            }
            match t.checked_add(TILE) {
                Some(next) => t = next,
                None => break,
            }
        }
        if !detach_by_window.is_empty() {
            let mut detached_ws: Vec<usize> = Vec::new();
            for (wi, ts) in detach_by_window {
                let (b, r) = (self.windows[wi].0, self.windows[wi].1.clone());
                TILE_WORK[2].fetch_add(ts.len() as u64, Ordering::Relaxed);
                self.unmap_tiles(&r, b, &ts);
                if self.page_views.is_some() {
                    detached_ws.extend(ts);
                }
            }
            self.mapping_epoch = self.mapping_epoch.wrapping_add(1);
            let _ = self.signal();
            let val = self.value;
            if let Some(pv) = self.page_views.as_mut() {
                pv.record_called(&detached_ws, val);
            }
            unparked = true;
        }
        if new || unparked {
            MAPPED_GEN.fetch_add(1, Ordering::Release);
        }
        if self.pending.len() >= PENDING_MAX {
            self.flush_pending();
        } else if !self.pending.is_empty() {
            pending_soon();
        }
    }

    /// The pending tiles (`pending`) mapped onto their pool tiles, one call per window, then the
    /// fence signalled (title queues wait for it in `before_execute`). An address decommitted
    /// since has no `mapped` entry and is skipped; one committed again maps its current tile. One
    /// decommitted and parked (or kept for a placed buffer) stays pending: its mapping was never
    /// sent, and a commit that takes it back from there sends none.
    pub(super) unsafe fn flush_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let mut addrs = std::mem::take(&mut self.pending);
        addrs.sort_unstable();
        addrs.dedup();
        let mut by_window: FxHashMap<usize, Vec<(usize, (u32, u32))>> = FxHashMap::default();
        for t in addrs {
            if let (Some(e), Some(wi)) = (self.mapped.get(&t).filter(|e| e.pool != LAZY), self.window_index(t)) {
                by_window.entry(wi).or_default().push((t, e.pool));
            } else if self.parked.contains_key(&t) || self.kept.contains_key(&t) {
                self.pending.push(t);
            }
        }
        if by_window.is_empty() {
            return;
        }
        let mut sent_ws: Vec<usize> = Vec::new();
        for (wi, tiles) in by_window {
            let (b, r) = (self.windows[wi].0, self.windows[wi].1.clone());
            TILE_WORK[0].fetch_add(tiles.len() as u64, Ordering::Relaxed);
            TILE_WORK[1].fetch_add(1, Ordering::Relaxed);
            self.map_tiles(&r, b, &tiles);
            if self.page_views.is_some() {
                sent_ws.extend(tiles.iter().map(|&(w, _)| w));
            }
        }
        let _ = self.signal();
        let val = self.value;
        if let Some(pv) = self.page_views.as_mut() {
            pv.record_called(&sent_ws, val);
        }
    }
}

impl State {
    /// A pool tile a buffer used at `t` is freed (`cooling`), unless its window maps it, it
    /// is parked there, it waits in `quarantined`, or another buffer uses it. Kept mapped for
    /// the buffer: parked from here on.
    pub(super) fn release_if_unused(&mut self, t: usize, tile: (u32, u32)) {
        if self.pinned.contains_key(&tile) {
            return;
        }
        if let Some(holders) = self.aliased_tiles.get(&tile).cloned() {
            for &va in &holders {
                if self.kept.get(&va) == Some(&tile) {
                    self.kept.remove(&va);
                    self.parked.insert(va, tile);
                }
            }
            let still_live = holders.iter().any(|&va| {
                self.mapped.get(&va).is_some_and(|e| e.pool == tile) || self.parked.get(&va) == Some(&tile)
            });
            if still_live {
                return;
            }
            self.aliased_tiles.remove(&tile);
            self.forget_tile_phys_home(tile);
            if !self.quarantined.iter().any(|b| b.tiles.contains(&tile)) {
                self.cooling.push_back((tile, std::time::Instant::now()));
            }
            return;
        }
        if self.kept.get(&t) == Some(&tile) {
            self.kept.remove(&t);
            self.parked.insert(t, tile);
            return;
        }
        if self.mapped.get(&t).is_none_or(|e| e.pool != tile)
            && self.parked.get(&t) != Some(&tile)
            && !self.quarantined.iter().any(|b| b.tiles.contains(&tile))
        {
            self.cooling.push_back((tile, std::time::Instant::now()));
        }
    }

    /// Filter candidate title queues to those on `dev`, excluding `sparse_queue` and deduplicating
    /// by raw address. Kept queues go into `kept`; rejected and duplicate queues go into
    /// `rejected` so callers release them off-thread via `present::drop_later`.
    pub(super) unsafe fn choose_queues(
        dev: &ID3D12Device,
        sparse_queue: usize,
        candidates: impl IntoIterator<Item = ID3D12CommandQueue>,
        seen: &mut Vec<usize>,
        kept: &mut Vec<ID3D12CommandQueue>,
        rejected: &mut Vec<ID3D12CommandQueue>,
    ) {
        for q in candidates {
            let key = q.as_raw() as usize;
            if key == sparse_queue || seen.contains(&key) {
                rejected.push(q);
                continue;
            }
            let mut qdev: Option<ID3D12Device> = None;
            if q.GetDevice(&mut qdev).is_err() || qdev.as_ref().is_none_or(|d| d.as_raw() != dev.as_raw()) {
                rejected.push(q);
                continue;
            }
            seen.push(key);
            kept.push(q);
        }
    }

    pub(super) fn completion_snapshot_try() -> super::super::present::QueueCompletionTry {
        #[cfg(test)]
        if let Some(snap) = tests::take_test_completion_snapshot_try() {
            return snap;
        }
        super::super::present::try_queue_completion_snapshot()
    }

    /// The fence `advance_all_open_quarantined` and `views_pass` signal on title queue `q` after
    /// its work, made now (once per queue; a queue of another device, e.g. an isolated unit
    /// test's, is left out). Which queues get a mark is `present`'s registry
    /// (`try_queue_completion_snapshot`), so a queue is never kept alive here; `forget_queue` drops
    /// its entry when it goes. False: no fence could be made.
    pub(super) unsafe fn note_queue(&mut self, q: &ID3D12CommandQueue) -> bool {
        let key = q.as_raw() as usize;
        if key == self.queue.as_raw() as usize || self.queue_fences.contains_key(&key) {
            return true;
        }
        let mut qdev: Option<ID3D12Device> = None;
        if q.GetDevice(&mut qdev).is_err() || qdev.as_ref().is_none_or(|d| d.as_raw() != self.dev.as_raw()) {
            return true;
        }
        match self.dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) {
            Ok(fence) => {
                self.queue_fences.insert(key, (fence, 0));
                true
            }
            Err(_) => false,
        }
    }

    pub(super) unsafe fn quarantine_tiles_with(
        &mut self,
        tiles: Vec<(u32, u32)>,
        extra: Option<&ID3D12CommandQueue>,
        snapshot: impl FnOnce() -> super::super::present::QueueCompletionTry,
    ) {
        if tiles.is_empty() {
            return;
        }
        let extra_owned = extra
            .filter(|q| super::super::present::queue_accepts_internal_work(q.as_raw() as usize))
            .cloned();
        let behind = Behind::new((self.fence.clone(), self.value), extra_owned);
        self.quarantined.push_back(RetiredTiles { tiles, behind, at: std::time::Instant::now() });
        self.advance_all_open_quarantined(snapshot);
    }

    /// Advance every open (`!failed && !ready_to_check`) quarantined batch without blocking on the
    /// queue registry or any title queue's submit lease, and without dropping any
    /// `ID3D12CommandQueue` under `STATE`:
    /// 1. If any batch is unasked (`!failed && !asked`), query `snapshot()` once (leaving `Pending`
    ///    open for retry, failing closed on `Failed`, or filtering `todo + active` through
    ///    `choose_queues` on `Ready`).
    /// 2. For every asked batch with remaining `todo`, signal each distinct queue at most once via
    ///    `try_native_queue_signal`, sharing that `(fence, value)` mark across all open batches
    ///    that had the queue in `todo` (every batch was unmapped before this signal, so a later
    ///    mark covers a superset). Unasked batches are skipped so raw `extra` queues are never
    ///    signaled before `choose_queues` filters them. All dropped queue references go through
    ///    `present::drop_later`.
    unsafe fn advance_all_open_quarantined(&mut self, snapshot: impl FnOnce() -> super::super::present::QueueCompletionTry) {
        enum SignalOnce {
            Busy,
            Signaled(ID3D12Fence, u64),
            Failed,
        }

        let sparse_raw = self.queue.as_raw() as usize;
        let mut to_drop: Vec<ID3D12CommandQueue> = Vec::new();
        let any_unasked = self.quarantined.iter().any(|b| !b.behind.failed && !b.behind.asked);
        if any_unasked {
            match snapshot() {
                super::super::present::QueueCompletionTry::Pending => {}
                super::super::present::QueueCompletionTry::Failed => {
                    for b in &mut self.quarantined {
                        if !b.behind.failed && !b.behind.asked {
                            b.behind.failed = true;
                            to_drop.extend(b.behind.todo.drain(..));
                        }
                    }
                }
                super::super::present::QueueCompletionTry::Ready { active, retiring } => {
                    for b in &mut self.quarantined {
                        if b.behind.failed || b.behind.asked {
                            continue;
                        }
                        b.behind.marks.extend(retiring.iter().cloned());
                        let existing = std::mem::take(&mut b.behind.todo);
                        let mut seen = Vec::with_capacity(existing.len() + active.len());
                        let mut kept = Vec::with_capacity(existing.len() + active.len());
                        Self::choose_queues(
                            &self.dev,
                            sparse_raw,
                            existing.into_iter().chain(active.iter().cloned()),
                            &mut seen,
                            &mut kept,
                            &mut to_drop,
                        );
                        b.behind.todo = kept;
                        b.behind.asked = true;
                    }
                    to_drop.extend(active);
                }
            }
        }
        let mut signaled: FxHashMap<usize, SignalOnce> = FxHashMap::default();
        for b in &mut self.quarantined {
            if b.behind.failed || !b.behind.asked || b.behind.todo.is_empty() {
                continue;
            }
            let pending = std::mem::take(&mut b.behind.todo);
            let mut remaining = Vec::new();
            let mut iter = pending.into_iter();
            while let Some(q) = iter.next() {
                let key = q.as_raw() as usize;
                let res = signaled.entry(key).or_insert_with(|| {
                    let entry = match self.queue_fences.entry(key) {
                        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::hash_map::Entry::Vacant(entry) => match self.dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) {
                            Ok(fence) => entry.insert((fence, 0)),
                            Err(_) => return SignalOnce::Failed,
                        },
                    };
                    let next = entry.1 + 1;
                    match super::super::real::try_native_queue_signal(&q, &entry.0, next) {
                        None => SignalOnce::Busy,
                        Some(Ok(())) => {
                            entry.1 = next;
                            SignalOnce::Signaled(entry.0.clone(), next)
                        }
                        Some(Err(_)) => SignalOnce::Failed,
                    }
                });
                match res {
                    SignalOnce::Busy => remaining.push(q),
                    SignalOnce::Signaled(fence, value) => {
                        b.behind.marks.push((fence.clone(), *value));
                        to_drop.push(q);
                    }
                    SignalOnce::Failed => {
                        b.behind.failed = true;
                        to_drop.push(q);
                        to_drop.extend(iter);
                        break;
                    }
                }
            }
            if b.behind.failed {
                to_drop.extend(remaining);
            } else {
                b.behind.todo = remaining;
            }
        }
        super::super::present::drop_later(to_drop);
    }

    /// The `quarantined` tiles the GPU is past (`completed` answers for a fence) go to `cooling`
    /// (from when they were unmapped). Advances every open batch once per drain before popping
    /// completed batches in FIFO order.
    pub(super) unsafe fn drain_quarantined_with(&mut self, mut completed: impl FnMut(&ID3D12Fence) -> u64) -> bool {
        if self.quarantined.iter().any(|b| !b.behind.failed && !b.behind.ready_to_check()) {
            self.advance_all_open_quarantined(Self::completion_snapshot_try);
        }
        let mut freed = false;
        while let Some(front) = self.quarantined.front() {
            if !front.behind.ready_to_check() {
                break;
            }
            if !front.behind.marks.iter().all(|(f, v)| completed(f) >= *v) {
                break;
            }
            let batch = self.quarantined.pop_front().unwrap();
            let at = batch.at;
            for tile in batch.tiles {
                if !self.pinned.contains_key(&tile) {
                    self.cooling.push_back((tile, at));
                    freed = true;
                }
            }
        }
        freed
    }

    /// `drain_quarantined_with` UCL's own query of the fences: the title's `GetCompletedValue`
    /// hook takes the state's lock, which the caller holds.
    pub(super) unsafe fn drain_quarantined(&mut self) -> bool {
        self.drain_quarantined_with(|fence| super::super::real::fence_completed(fence))
    }

    /// The parked tiles unmapped from their windows (one call per window) and their pool tiles
    /// (but those of placed buffers) quarantined behind `self.queue` and every known title
    /// queue's completion fence, then freed to `cooling` (`drain_quarantined`). Pools left all
    /// free are not retired here: callers do that (`retire_free_pools`).
    pub(super) unsafe fn flush_parked(&mut self) -> bool {
        self.flush_parked_with(None)
    }

    pub(super) unsafe fn flush_parked_with(&mut self, extra: Option<&ID3D12CommandQueue>) -> bool {
        self.flush_parked_impl(extra, Self::completion_snapshot_try)
    }

    #[cfg(test)]
    pub(super) unsafe fn flush_parked_for(
        &mut self,
        queues: &[ID3D12CommandQueue],
        retiring: &[(ID3D12Fence, u64)],
        blocked: bool,
    ) -> bool {
        self.flush_parked_impl(None, || {
            if blocked {
                super::super::present::QueueCompletionTry::Failed
            } else {
                super::super::present::QueueCompletionTry::Ready {
                    active: queues.to_vec(),
                    retiring: retiring.to_vec(),
                }
            }
        })
    }

    pub(super) unsafe fn flush_parked_impl(
        &mut self,
        extra: Option<&ID3D12CommandQueue>,
        snapshot: impl FnOnce() -> super::super::present::QueueCompletionTry,
    ) -> bool {
        if self.parked.is_empty() {
            return false;
        }
        let mut by_window: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        let mut tiles: Vec<(u32, u32)> = Vec::new();
        for (t, tile) in std::mem::take(&mut self.parked) {
            // (a placed buffer uses it; for aliased tiles only keep VAs directly pinned by a buffer)
            let keep = if self.aliased_tiles.contains_key(&tile) {
                self.pinned_at.contains_key(&(t, tile))
            } else {
                self.pinned.contains_key(&tile)
            };
            if keep {
                self.kept.insert(t, tile);
                continue;
            }
            if let Some(wi) = self.window_index(t) {
                by_window.entry(wi).or_default().push(t);
            }
            if alias_remove_holder(&mut self.aliased_tiles, t, tile) && !self.pinned.contains_key(&tile) {
                self.forget_tile_phys_home(tile);
                tiles.push(tile);
            }
        }
        if by_window.is_empty() {
            // (nothing to unmap)
            self.quarantine_tiles_with(tiles, extra, snapshot);
            return false;
        }
        let mut unmapped_ws: Vec<usize> = Vec::new();
        for (wi, ts) in by_window {
            let (b, r) = (self.windows[wi].0, self.windows[wi].1.clone());
            TILE_WORK[2].fetch_add(ts.len() as u64, Ordering::Relaxed);
            self.unmap_tiles(&r, b, &ts);
            if self.page_views.is_some() {
                unmapped_ws.extend(ts);
            }
        }
        self.mapping_epoch = self.mapping_epoch.wrapping_add(1);
        let _ = self.signal();
        let val = self.value;
        if let Some(pv) = self.page_views.as_mut() {
            pv.record_called(&unmapped_ws, val);
        }
        self.quarantine_tiles_with(tiles, extra, snapshot);
        true
    }
}

#[cfg(test)]
mod arm_origin_tests {
    #![cfg(feature = "t-d3d12x-sparse")]
    use super::*;

    #[test]
    fn free_pools_splits_parked_committed_and_aborted_counters_by_arm_origin() {
        let mut free = FreePools::new();
        free.note_migration_parked(ArmOrigin::Submit);
        free.note_migration_parked(ArmOrigin::Submit);
        free.note_migration_parked(ArmOrigin::Reclaim);
        free.note_migration_parked_committed(ArmOrigin::Reclaim, 12);
        free.note_migration_parked_committed(ArmOrigin::Submit, 4);
        free.note_migration_aborted(ArmOrigin::Submit, 7);
        free.note_migration_aborted(ArmOrigin::Reclaim, 3);
        free.note_migration_aborted(ArmOrigin::Submit, 5);

        assert_eq!(free.migration_parked_plans_submit, 2);
        assert_eq!(free.migration_parked_plans_reclaim, 1);
        assert_eq!(
            free.migration_parked_plans,
            free.migration_parked_plans_submit + free.migration_parked_plans_reclaim
        );
        assert_eq!(free.migration_parked_committed_tiles_submit, 4);
        assert_eq!(free.migration_parked_committed_tiles_reclaim, 12);
        assert_eq!(
            free.migration_parked_committed_tiles,
            free.migration_parked_committed_tiles_submit + free.migration_parked_committed_tiles_reclaim
        );
        assert_eq!(free.migration_aborted_tiles_submit, 12);
        assert_eq!(free.migration_aborted_tiles_reclaim, 3);
        assert_eq!(
            free.migration_aborted_tiles,
            free.migration_aborted_tiles_submit + free.migration_aborted_tiles_reclaim
        );
    }

    #[test]
    fn sparse_compact_scan_cooldown_and_deferred_flag_behave_cleanly() {
        let now = std::time::Instant::now();
        assert!(should_run_sparse_compact_scan(None, now, SPARSE_COMPACT_SUBMIT_MIN_INTERVAL));
        assert!(!should_run_sparse_compact_scan(
            Some(now),
            now + std::time::Duration::from_millis(100),
            SPARSE_COMPACT_SUBMIT_MIN_INTERVAL,
        ));
        assert!(should_run_sparse_compact_scan(
            Some(now),
            now + SPARSE_COMPACT_SUBMIT_MIN_INTERVAL,
            SPARSE_COMPACT_SUBMIT_MIN_INTERVAL,
        ));
        assert_eq!(SPARSE_MIGRATE_RECLAIM_BATCH_MAX, POOL_TILES as usize);

        let mut free = FreePools::new();
        assert!(!free.has_deferred_submit_compact_due());
        free.mark_deferred_submit_compact_due();
        assert!(free.has_deferred_submit_compact_due());
        assert!(free.take_deferred_submit_compact_due());
        assert!(!free.has_deferred_submit_compact_due());
        assert!(!free.take_deferred_submit_compact_due());
    }

    #[test]
    fn submit_origin_post_handoff_armed_plan_commits_and_aborts_on_independent_handoff() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};

        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        struct SignalOnDrop(ID3D12Fence, u64);
        impl Drop for SignalOnDrop {
            fn drop(&mut self) {
                unsafe {
                    let _ = self.0.Signal(self.1);
                }
            }
        }
        struct CompactEnvGuard {
            prev_compact: Option<bool>,
            prev_l0: Option<bool>,
        }
        impl Drop for CompactEnvGuard {
            fn drop(&mut self) {
                TEST_SPARSE_COMPACT_OVERRIDE.with(|c| c.set(self.prev_compact));
                TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.set(self.prev_l0));
            }
        }

        unsafe fn make_fragmented_state() -> (FreeBase, usize, State, usize, usize, u32) {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let mut dev: Option<ID3D12Device> = None;
            if std::env::var_os("UCL_TEST_WARP").is_some()
                || D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err()
            {
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            let dev = dev.expect("D3D12 device");
            let tiles = POOL_TILES as usize * 2;
            let base = VirtualAlloc(std::ptr::null(), tiles * TILE, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert!(base != 0 && base % TILE == 0);
            let free_base = FreeBase(base);
            let mut reserved: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(
                &buffer_desc((tiles * TILE) as u64),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut reserved,
            )
            .expect("CreateReservedResource");
            let mut s = new_state(&dev, vec![(base, reserved.expect("reserved"))]).expect("state");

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
                let _snap = super::super::tests::set_test_completion_snapshot(|| {
                    crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: Vec::new(),
                    }
                });
                s.wait_for(s.value);
                assert!(s.drain_quarantined_with(|_| u64::MAX));
            }
            s.free.drain_cooling_with(
                &mut s.cooling,
                std::time::Instant::now(),
                std::time::Duration::ZERO,
            );
            (free_base, base, s, va_a, va_b, dst_pool)
        }

        unsafe {
            let _env = CompactEnvGuard {
                prev_compact: TEST_SPARSE_COMPACT_OVERRIDE.with(|c| c.replace(Some(true))),
                prev_l0: TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.replace(Some(false))),
            };
            let _pressure = crate::hle::d3d12x::vram::set_test_local_pressure(true);

            // Case 1: Production submit path (`allow_pre_handoff_park = false`) does NOT park
            // before `note_sparse_prepared_for_submit`; instead it marks `deferred_submit_compact_due`.
            // Arming strictly AFTER this submit's `SparseSubmitHandoffGuard` drops takes a fresh
            // snapshot AFTER the submit's own epoch bumps and commits cleanly with zero aborts.
            {
                let (_free, _base, mut s, va_a, va_b, dst_pool) = make_fragmented_state();
                let title_q: ID3D12CommandQueue = s
                    .dev
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                    .expect("title queue");
                let tq_raw = title_q.as_raw() as usize;
                let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker");
                let _unblock = SignalOnDrop(blocker.clone(), 1);
                let blocker_snap = blocker.clone();
                let _snap = super::super::tests::set_test_completion_snapshot(move || {
                    crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: vec![(blocker_snap.clone(), 1)],
                    }
                });
                s.diag.submits = SPARSE_COMPACT_SUBMIT_CADENCE;
                s.free.last_compact_submit = 0;

                let state_lock = Mutex::new(Some(s));
                let handoff_guard = crate::hle::d3d12x::real::SparseSubmitHandoffGuard::begin(tq_raw);
                let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
                let mut look = None;
                let outcome = before_execute_locked_with_policy(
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
                    false,
                );
                let _ = timing.finish();
                drop(uploads.take());
                assert_eq!(outcome, PreparationOutcome::Ready);

                // While this submit's handoff guard is still active, no pre-handoff plan was
                // parked, `deferred_submit_compact_due` is set, and post-handoff arming refuses
                // to arm (gate busy) while preserving `deferred_submit_compact_due`.
                {
                    let mut g = state_lock.lock().unwrap();
                    let s = g.as_mut().unwrap();
                    assert!(!s.free.has_pending_migration(), "must not park before note_sparse_prepared_for_submit");
                    assert_eq!(s.free.migration_parked_plans_submit, 0);
                    assert_eq!(s.free.migration_aborted_tiles, 0);
                    assert!(s.free.has_deferred_submit_compact_due());
                    let done = crate::hle::d3d12x::real::fence_completed(&s.fence);
                    let busy_out = s.arm_deferred_submit_compaction_with(
                        done,
                        true,
                        false,
                        SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                        None,
                        || crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                            active: Vec::new(),
                            retiring: vec![(blocker.clone(), 1)],
                        },
                    );
                    assert_eq!(busy_out, CompactionOutcome::default());
                    assert!(!s.free.has_pending_migration());
                    assert!(
                        s.free.has_deferred_submit_compact_due(),
                        "busy handoff gate must preserve deferred_submit_compact_due for retry"
                    );
                }

                // Close this submit's handoff scope (bumps epoch on enter+exit).
                drop(handoff_guard);

                // Post-handoff maintenance now captures a fresh snapshot AFTER this submit's epoch
                // bump, parks under `ArmOrigin::Submit`, and commits cleanly once `blocker` signals!
                {
                    let mut g = state_lock.lock().unwrap();
                    let s = g.as_mut().unwrap();
                    let done = crate::hle::d3d12x::real::fence_completed(&s.fence);
                    let arm_out = s.arm_deferred_submit_compaction_with(
                        done,
                        true,
                        false,
                        SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                        None,
                        || crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                            active: Vec::new(),
                            retiring: vec![(blocker.clone(), 1)],
                        },
                    );
                    assert_eq!(arm_out, CompactionOutcome::default());
                    assert!(s.free.has_pending_migration(), "post-handoff maintenance must park submit plan");
                    assert!(!s.free.has_deferred_submit_compact_due());
                    assert_eq!(s.free.migration_parked_plans_submit, 1);

                    blocker.Signal(1).expect("signal blocker");
                    let commit_out = s.poll_pending_pool_migration_with(done, false, || {
                        crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                            active: Vec::new(),
                            retiring: Vec::new(),
                        }
                    });
                    assert_eq!(
                        commit_out,
                        CompactionOutcome { compacted_l1: 2, migrated_l0: 0, unordered: false }
                    );
                    assert!(!s.free.has_pending_migration());
                    assert_eq!(s.free.migration_parked_committed_tiles_submit, 2);
                    assert_eq!(s.free.migration_aborted_tiles, 0);
                    assert_eq!(s.mapped[&va_a].pool.0, dst_pool);
                    assert_eq!(s.mapped[&va_b].pool.0, dst_pool);
                }

                RAN_BEHIND.lock().unwrap().remove(&tq_raw);
                crate::hle::d3d12x::queue_submit::release(tq_raw, || 0);
                let s = state_lock.lock().unwrap().take().unwrap();
                super::super::tests::finish_queues(&s);
            }

            // Case 2: An independent subsequent consumer handoff AFTER post-handoff arming MUST
            // STILL abort the parked submit-origin plan fail-closed (`is_still_clean` intact).
            {
                let (_free, _base, mut s, va_a, va_b, _dst_pool) = make_fragmented_state();
                let orig_a = s.mapped[&va_a].pool;
                let orig_b = s.mapped[&va_b].pool;
                let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker");
                let _unblock = SignalOnDrop(blocker.clone(), 1);
                s.free.mark_deferred_submit_compact_due();

                let done = crate::hle::d3d12x::real::fence_completed(&s.fence);
                let arm_out = s.arm_deferred_submit_compaction_with(
                    done,
                    true,
                    false,
                    SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                    None,
                    || crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: vec![(blocker.clone(), 1)],
                    },
                );
                assert_eq!(arm_out, CompactionOutcome::default());
                assert!(s.free.has_pending_migration());
                assert_eq!(s.free.migration_parked_plans_submit, 1);

                // Independent subsequent consumer enters and exits the handoff gate, bumping epoch.
                let gate = s.handoff_gate();
                let independent = gate.begin_consumer_handoff();
                drop(independent);

                blocker.Signal(1).expect("signal blocker");
                let abort_out = s.poll_pending_pool_migration_with(done, false, || {
                    crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: Vec::new(),
                    }
                });
                assert_eq!(
                    abort_out,
                    CompactionOutcome::default(),
                    "independent consumer handoff epoch bump must abort parked plan fail-closed"
                );
                assert!(!s.free.has_pending_migration());
                assert_eq!(s.free.migration_parked_committed_tiles_submit, 0);
                assert_eq!(s.free.migration_aborted_tiles_submit, 2);
                assert_eq!(s.mapped[&va_a].pool, orig_a);
                assert_eq!(s.mapped[&va_b].pool, orig_b);
                super::super::tests::finish_queues(&s);
            }
        }
    }

    #[test]
    fn queue_device_cache_hits_and_invalidates_on_gate_drop_without_aba() {
        let cache = QueueDeviceCache::new();
        let mut calls = 0usize;
        let q_raw = 0x1234_0000usize;
        let gate1 = Arc::new(Mutex::new(()));

        let d1 = cache.lookup_or_query(q_raw, &gate1, || {
            calls += 1;
            Some(0xDEAD_0001)
        });
        assert_eq!(d1, Some(0xDEAD_0001));
        assert_eq!(calls, 1);

        // Repeat lookup on same live `WAIT_GATES` token hits cache with zero COM calls.
        let d2 = cache.lookup_or_query(q_raw, &gate1, || {
            calls += 1;
            Some(0xDEAD_9999)
        });
        assert_eq!(d2, Some(0xDEAD_0001));
        assert_eq!(calls, 1);

        // Simulating `forget_queue`: dropping `gate1` leaves only the `Weak` pinning the dead
        // `ArcInner`, so a new queue reusing address `q_raw` gets a distinct `Arc` address and
        // misses cleanly without ABA.
        drop(gate1);
        let gate2 = Arc::new(Mutex::new(()));
        let d3 = cache.lookup_or_query(q_raw, &gate2, || {
            calls += 1;
            Some(0xBEEF_0002)
        });
        assert_eq!(d3, Some(0xBEEF_0002));
        assert_eq!(calls, 2);

        // Dropping `gate2` and inserting an unrelated queue prunes the retired entry.
        drop(gate2);
        let gate3 = Arc::new(Mutex::new(()));
        let d4 = cache.lookup_or_query(0x5678_0000, &gate3, || {
            calls += 1;
            Some(0xCAFE_0003)
        });
        assert_eq!(d4, Some(0xCAFE_0003));
        assert_eq!(calls, 3);
        assert_eq!(cache.len(), 1);

        // Bounded consecutive transient retry cap for deferred submit compaction.
        let mut free = FreePools::new();
        free.mark_deferred_submit_compact_due();
        let mut prev_epoch = free.deferred_submit_compact_epoch;
        for _ in 0..(MAX_DEFERRED_SUBMIT_RETRIES - 1) {
            assert!(free.take_deferred_submit_compact_due());
            assert!(free.rearm_deferred_submit_compact_on_transient());
            assert!(free.has_deferred_submit_compact_due());
            assert!(free.deferred_submit_compact_epoch > prev_epoch);
            prev_epoch = free.deferred_submit_compact_epoch;
        }
        assert!(free.take_deferred_submit_compact_due());
        assert!(
            !free.rearm_deferred_submit_compact_on_transient(),
            "consecutive transient failures must stop at MAX_DEFERRED_SUBMIT_RETRIES"
        );
        assert!(!free.has_deferred_submit_compact_due());
    }

    #[test]
    fn deferred_submit_liveness_resumable_scan_post_handoff_wake_and_reclaim_origin() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};

        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        struct SignalOnDrop(ID3D12Fence, u64);
        impl Drop for SignalOnDrop {
            fn drop(&mut self) {
                unsafe {
                    let _ = self.0.Signal(self.1);
                }
            }
        }
        struct SendTestFence(ID3D12Fence);
        // D3D12 fences are free-threaded COM objects.
        unsafe impl Send for SendTestFence {}

        struct CompactEnvGuard {
            prev_compact: Option<bool>,
            prev_l0: Option<bool>,
        }
        impl Drop for CompactEnvGuard {
            fn drop(&mut self) {
                TEST_SPARSE_COMPACT_OVERRIDE.with(|c| c.set(self.prev_compact));
                TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.set(self.prev_l0));
            }
        }
        struct WakeHookGuard;
        impl Drop for WakeHookGuard {
            fn drop(&mut self) {
                set_test_post_handoff_wake_hook(None);
            }
        }
        struct WorkerHookGuard;
        impl Drop for WorkerHookGuard {
            fn drop(&mut self) {
                TEST_RECLAIM_WORKER_HOOK.with(|s| *s.borrow_mut() = None);
            }
        }

        unsafe fn make_fragmented_state(extra_full_pools: usize) -> (FreeBase, State, usize, usize, u32) {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let mut dev: Option<ID3D12Device> = None;
            if std::env::var_os("UCL_TEST_WARP").is_some()
                || D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err()
            {
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            let dev = dev.expect("D3D12 device");
            let full_pools = 1 + extra_full_pools;
            let total_pools = full_pools + 1;
            let tiles = POOL_TILES as usize * total_pools;
            let base = VirtualAlloc(std::ptr::null(), tiles * TILE, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert!(base != 0 && base % TILE == 0);
            let free_base = FreeBase(base);
            let mut reserved: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(
                &buffer_desc((tiles * TILE) as u64),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut reserved,
            )
            .expect("CreateReservedResource");
            let mut s = new_state(&dev, vec![(base, reserved.expect("reserved"))]).expect("state");

            let map_tiles = full_pools * POOL_TILES as usize + 2;
            s.ensure_mapped(base, map_tiles * TILE, |_| (0, 0));
            s.flush_pending();
            s.fill.clear();
            s.to_zero.clear();
            s.wait_for(s.value);

            let va_a = base + (full_pools * POOL_TILES as usize) * TILE;
            let va_b = base + (full_pools * POOL_TILES as usize + 1) * TILE;
            let dst_pool = s.mapped[&base].pool.0;
            assert_ne!(s.mapped[&va_a].pool.0, dst_pool);
            assert_eq!(s.mapped[&va_a].pool.0, s.mapped[&va_b].pool.0);

            s.decommit_range(base, 4 * TILE);
            assert!(s.flush_parked_for(&[], &[], false));
            {
                let _snap = super::super::tests::set_test_completion_snapshot(|| {
                    crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: Vec::new(),
                    }
                });
                s.wait_for(s.value);
                assert!(s.drain_quarantined_with(|_| u64::MAX));
            }
            s.free.drain_cooling_with(
                &mut s.cooling,
                std::time::Instant::now(),
                std::time::Duration::ZERO,
            );
            (free_base, s, va_a, va_b, dst_pool)
        }

        fn run_on_bg_worker(
            state_lock: &Arc<Mutex<Option<State>>>,
            worker_entries: &Arc<AtomicUsize>,
            blocker: Option<ID3D12Fence>,
        ) {
            let state_w = Arc::clone(state_lock);
            let entries_w = Arc::clone(worker_entries);
            let blocker_w = blocker.map(SendTestFence);
            std::thread::spawn(move || {
                let _env = CompactEnvGuard {
                    prev_compact: TEST_SPARSE_COMPACT_OVERRIDE.with(|c| c.replace(Some(true))),
                    prev_l0: TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.replace(Some(false))),
                };
                let _pressure = crate::hle::d3d12x::vram::set_test_local_pressure(true);
                let _snap = super::super::tests::set_test_completion_snapshot(move || {
                    let retiring = match &blocker_w {
                        Some(f) => vec![(f.0.clone(), 1)],
                        None => Vec::new(),
                    };
                    crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring,
                    }
                });
                let _hook = WorkerHookGuard;
                TEST_RECLAIM_WORKER_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move || {
                        entries_w.fetch_add(1, Ordering::SeqCst);
                    }));
                });
                unsafe {
                    let _ = reclaim_under_pressure_deadline_in(
                        &state_w,
                        None,
                        true,
                        Some(std::time::Instant::now() + std::time::Duration::from_secs(2)),
                    );
                }
            })
            .join()
            .expect("background reclaim worker thread panicked");
        }

        unsafe {
            let _env = CompactEnvGuard {
                prev_compact: TEST_SPARSE_COMPACT_OVERRIDE.with(|c| c.replace(Some(true))),
                prev_l0: TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.replace(Some(false))),
            };
            let _pressure = crate::hle::d3d12x::vram::set_test_local_pressure(true);
            let worker_entries = Arc::new(AtomicUsize::new(0));

            // Part 1: Deferred submit liveness with > 1024 mapped entries, latched post-handoff
            // wake + busy rejection retry + dedup, busy handoff snapshot, expired scan_deadline
            // preserving `due` + advancing resumable VA cursor, then background worker arming
            // EXACTLY ONE `ArmOrigin::Submit` plan (ZERO `ArmOrigin::Reclaim`) and committing it.
            {
                let (_free, mut s, va_a, va_b, dst_pool) = make_fragmented_state(16);
                assert!(
                    s.mapped.len() > 1024,
                    "test requires > 1024 mapped entries to exercise 1024-entry deadline check (got {})",
                    s.mapped.len()
                );
                let title_q: ID3D12CommandQueue = s
                    .dev
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                    .expect("title queue");
                let tq_raw = title_q.as_raw() as usize;
                let queue_gate = Arc::new(Mutex::new(()));
                let blocker: ID3D12Fence =
                    s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker fence");
                let _unblock = SignalOnDrop(blocker.clone(), 1);
                let blocker_snap = blocker.clone();
                let _snap = super::super::tests::set_test_completion_snapshot(move || {
                    crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: vec![(blocker_snap.clone(), 1)],
                    }
                });
                s.diag.submits = SPARSE_COMPACT_SUBMIT_CADENCE;
                s.free.last_compact_submit = 0;

                let sparse_gate = s.handoff_gate();
                let state_lock = Arc::new(Mutex::new(Some(s)));

                let wake_latch = Arc::new(PostHandoffWakeLatch::new());
                let reject_remaining = Arc::new(AtomicUsize::new(1));
                let wake_dispatches = Arc::new(AtomicUsize::new(0));
                crate::hle::d3d12x::real::register_sparse_post_handoff_wake(
                    flush_post_handoff_maintenance_wake,
                );
                let _wake_hook = WakeHookGuard;
                {
                    let latch_h = Arc::clone(&wake_latch);
                    let reject_h = Arc::clone(&reject_remaining);
                    let disp_h = Arc::clone(&wake_dispatches);
                    set_test_post_handoff_wake_hook(Some(Box::new(move || {
                        assert!(
                            !crate::hle::d3d12x::real::in_sparse_submit_handoff(),
                            "post-handoff maintenance wake must flush strictly after handoff guard drop"
                        );
                        let _ = latch_h.flush_with(|_dev, bytes| {
                            assert_eq!(bytes, POOL_TILES as u64 * TILE as u64);
                            disp_h.fetch_add(1, Ordering::SeqCst);
                            if reject_h.load(Ordering::SeqCst) > 0 {
                                reject_h.fetch_sub(1, Ordering::SeqCst);
                                false
                            } else {
                                true
                            }
                        });
                    })));
                }

                // A. Outer wrapper (`ImmediateOrDeferPark`) sets `due` + latches wake, never
                //    flushing or arming while `SparseSubmitHandoffGuard` holds the handoff gate.
                let handoff_guard = crate::hle::d3d12x::real::SparseSubmitHandoffGuard::begin(tq_raw);
                assert!(crate::hle::d3d12x::real::in_sparse_submit_handoff());
                let (outcome, wake_info) = before_execute_locked_with_wake_for_test(
                    &state_lock,
                    &title_q,
                    &[],
                    PAGE,
                    tq_raw,
                    Some(&queue_gate),
                    false,
                );
                assert_eq!(outcome, PreparationOutcome::Ready);
                let (wake_dev, wake_gen, due_epoch) =
                    wake_info.expect("deferred submit compaction must return post-handoff wake info");
                assert!(wake_gen > 0);
                assert!(due_epoch > 0);
                wake_latch.latch(wake_dev.clone(), wake_gen, due_epoch);
                assert!(wake_latch.is_armed());
                assert_eq!(wake_latch.stats(), (1, 0, 0));
                assert_eq!(wake_dispatches.load(Ordering::SeqCst), 0);

                // B. Early busy handoff snapshot while `handoff_guard` is held refuses to arm
                //    and preserves `deferred_submit_compact_due`.
                {
                    let mut g = state_lock.lock().unwrap();
                    let s = g.as_mut().unwrap();
                    assert!(s.free.own_dev_iunknown != 0, "serves_queue_with_gate must cache device IUnknown");
                    assert!(!s.free.has_pending_migration());
                    assert!(s.free.has_deferred_submit_compact_due());
                    assert_eq!(s.free.submit_stats.armed_plans, 0);
                    assert_eq!(s.free.reclaim_stats.armed_plans, 0);

                    let (_, busy_before) = sparse_gate.snapshot_counts();
                    let sub_busy_before = s.free.submit_stats.skipped_busy;
                    let done = crate::hle::d3d12x::real::fence_completed(&s.fence);
                    let busy_out = s.arm_deferred_submit_compaction_with(
                        done,
                        true,
                        false,
                        SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                        None,
                        || crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                            active: Vec::new(),
                            retiring: vec![(blocker.clone(), 1)],
                        },
                    );
                    assert_eq!(busy_out, CompactionOutcome::default());
                    assert!(!s.free.has_pending_migration());
                    assert!(s.free.has_deferred_submit_compact_due());
                    assert_eq!(s.free.submit_stats.skipped_busy, sub_busy_before + 1);
                    assert!(
                        sparse_gate.snapshot_counts().1 > busy_before,
                        "sparse handoff gate must record snapshot_busy"
                    );
                    assert!(!s.free.has_partial_scan());
                }

                // C. Dropping `handoff_guard` releases the gate and flushes the latched wake;
                //    first dispatch is rejected (`false` -> latch stays armed), next drop retries
                //    and accepts once, and duplicate latches for the same epoch do not re-fire.
                drop(handoff_guard);
                assert_eq!(wake_dispatches.load(Ordering::SeqCst), 1);
                assert!(wake_latch.is_armed(), "rejected wake must keep latch armed for retry");
                assert_eq!(wake_latch.stats(), (1, 0, 1));

                drop(crate::hle::d3d12x::real::SparseSubmitHandoffGuard::begin(tq_raw));
                assert_eq!(wake_dispatches.load(Ordering::SeqCst), 2);
                assert!(!wake_latch.is_armed(), "accepted wake must disarm latch");
                assert_eq!(wake_latch.stats(), (1, 1, 1));

                wake_latch.latch(wake_dev, wake_gen, due_epoch);
                drop(crate::hle::d3d12x::real::SparseSubmitHandoffGuard::begin(tq_raw));
                assert_eq!(wake_dispatches.load(Ordering::SeqCst), 2, "duplicate latch for accepted epoch must coalesce");
                assert_eq!(wake_latch.stats(), (1, 1, 1));

                // D. Expired `scan_deadline` across > 1024 mapped entries preserves `due` and
                //    persists the resumable VA cursor instead of losing deferred Submit work.
                {
                    let mut g = state_lock.lock().unwrap();
                    let s = g.as_mut().unwrap();
                    let done = crate::hle::d3d12x::real::fence_completed(&s.fence);
                    let to_out = s.arm_deferred_submit_compaction_with(
                        done,
                        true,
                        false,
                        SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                        Some(std::time::Instant::now()),
                        || crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                            active: Vec::new(),
                            retiring: vec![(blocker.clone(), 1)],
                        },
                    );
                    assert_eq!(to_out, CompactionOutcome::default());
                    assert!(!s.free.has_pending_migration());
                    assert_eq!(s.free.submit_stats.scan_timeouts, 1);
                    assert!(
                        s.free.has_deferred_submit_compact_due(),
                        "expired scan_deadline must preserve deferred_submit_compact_due"
                    );
                    assert!(
                        s.free.has_partial_scan(),
                        "expired scan_deadline must save resumable VA cursor"
                    );
                }

                // E. Background worker thread retries once (resuming from saved VA cursor) and
                //    parks EXACTLY ONE `ArmOrigin::Submit` plan and ZERO `ArmOrigin::Reclaim` plans.
                let (sub_park_0, rec_park_0, sub_armed_0, rec_armed_0, ok_0) = {
                    let g = state_lock.lock().unwrap();
                    let s = g.as_ref().unwrap();
                    (
                        s.free.migration_parked_plans_submit,
                        s.free.migration_parked_plans_reclaim,
                        s.free.submit_stats.armed_plans,
                        s.free.reclaim_stats.armed_plans,
                        sparse_gate.snapshot_counts().0,
                    )
                };
                run_on_bg_worker(&state_lock, &worker_entries, Some(blocker.clone()));
                assert_eq!(worker_entries.load(Ordering::SeqCst), 1, "worker entry hook must fire");
                {
                    let g = state_lock.lock().unwrap();
                    let s = g.as_ref().unwrap();
                    assert!(s.free.has_pending_migration());
                    assert!(!s.free.has_deferred_submit_compact_due());
                    assert!(!s.free.has_partial_scan(), "worker retry must resume and finish scan");
                    assert_eq!(s.free.migration_parked_plans_submit - sub_park_0, 1);
                    assert_eq!(s.free.submit_stats.armed_plans - sub_armed_0, 1);
                    assert_eq!(s.free.migration_parked_plans_reclaim - rec_park_0, 0);
                    assert_eq!(s.free.reclaim_stats.armed_plans - rec_armed_0, 0);
                    assert!(
                        sparse_gate.snapshot_counts().0 > ok_0,
                        "sparse handoff gate must record snapshot_ok delta"
                    );
                }

                // Extra background worker pump while still blocked must NOT duplicate the park.
                run_on_bg_worker(&state_lock, &worker_entries, Some(blocker.clone()));
                assert_eq!(worker_entries.load(Ordering::SeqCst), 2);
                {
                    let g = state_lock.lock().unwrap();
                    let s = g.as_ref().unwrap();
                    assert!(s.free.has_pending_migration());
                    assert_eq!(s.free.migration_parked_plans_submit - sub_park_0, 1);
                    assert_eq!(s.free.migration_parked_plans_reclaim - rec_park_0, 0);
                }

                // F. Signal fence then poll on worker -> commits 1 `Submit` plan (`committed > 0`,
                //    `Reclaim` `committed == 0`) and formats summary with sparse handoff deltas.
                blocker.Signal(1).expect("signal blocker");
                run_on_bg_worker(&state_lock, &worker_entries, None);
                assert_eq!(worker_entries.load(Ordering::SeqCst), 3);
                {
                    let mut g = state_lock.lock().unwrap();
                    let s = g.as_mut().unwrap();
                    assert!(!s.free.has_pending_migration());
                    assert_eq!(s.free.migration_parked_committed_tiles_submit, 2);
                    assert_eq!(s.free.submit_stats.committed_tiles, 2);
                    assert_eq!(s.free.migration_parked_committed_tiles_reclaim, 0);
                    assert_eq!(s.free.reclaim_stats.committed_tiles, 0);
                    assert_eq!(s.free.migration_aborted_tiles, 0);
                    assert_eq!(s.mapped[&va_a].pool.0, dst_pool);
                    assert_eq!(s.mapped[&va_b].pool.0, dst_pool);

                    let line1 = s.free.format_compaction_summary("test", 0);
                    assert!(line1.contains("submit["));
                    assert!(line1.contains("reclaim["));
                    assert!(line1.contains("wake["));
                    assert!(line1.contains("sparse_handoff_snap[ok="));
                    let line2 = s.free.format_compaction_summary("test", 0);
                    assert!(
                        line2.contains("(+0)"),
                        "second consecutive summary without new snapshots must report zero delta: {line2}"
                    );
                }

                RAN_BEHIND.lock().unwrap().remove(&tq_raw);
                crate::hle::d3d12x::queue_submit::release(tq_raw, || 0);
                let s = state_lock.lock().unwrap().take().unwrap();
                super::super::tests::finish_queues(&s);
            }

            // Part 2: Independent `ArmOrigin::Reclaim` pass with no deferred submit -> worker
            // parks EXACTLY ONE `ArmOrigin::Reclaim` plan (ZERO `ArmOrigin::Submit`) and commits it.
            {
                let (_free, s, va_a, va_b, dst_pool) = make_fragmented_state(0);
                assert!(!s.free.has_deferred_submit_compact_due());
                let blocker: ID3D12Fence =
                    s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("reclaim blocker");
                let _unblock = SignalOnDrop(blocker.clone(), 1);
                let state_lock = Arc::new(Mutex::new(Some(s)));

                run_on_bg_worker(&state_lock, &worker_entries, Some(blocker.clone()));
                assert_eq!(worker_entries.load(Ordering::SeqCst), 4);
                {
                    let g = state_lock.lock().unwrap();
                    let s = g.as_ref().unwrap();
                    assert!(s.free.has_pending_migration());
                    assert_eq!(s.free.migration_parked_plans_reclaim, 1);
                    assert_eq!(s.free.reclaim_stats.armed_plans, 1);
                    assert_eq!(s.free.migration_parked_plans_submit, 0);
                    assert_eq!(s.free.submit_stats.armed_plans, 0);
                }

                blocker.Signal(1).expect("signal reclaim blocker");
                run_on_bg_worker(&state_lock, &worker_entries, None);
                assert_eq!(worker_entries.load(Ordering::SeqCst), 5);
                {
                    let g = state_lock.lock().unwrap();
                    let s = g.as_ref().unwrap();
                    assert!(!s.free.has_pending_migration());
                    assert_eq!(s.free.migration_parked_committed_tiles_reclaim, 2);
                    assert_eq!(s.free.reclaim_stats.committed_tiles, 2);
                    assert_eq!(s.free.migration_parked_committed_tiles_submit, 0);
                    assert_eq!(s.free.submit_stats.committed_tiles, 0);
                    assert_eq!(s.free.migration_aborted_tiles, 0);
                    assert_eq!(s.mapped[&va_a].pool.0, dst_pool);
                    assert_eq!(s.mapped[&va_b].pool.0, dst_pool);
                }

                let s = state_lock.lock().unwrap().take().unwrap();
                super::super::tests::finish_queues(&s);
            }
        }
    }

    #[test]
    fn post_handoff_latch_disarm_if_epoch_preserves_interleaved_submit_wake() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

        let dev: ID3D12Device = unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let mut dev: Option<ID3D12Device> = None;
            if std::env::var_os("UCL_TEST_WARP").is_some()
                || D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err()
            {
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            dev.expect("D3D12 device")
        };

        let latch = Arc::new(PostHandoffWakeLatch::new());
        let mut free = FreePools::new();
        let state_gen = 7u64;

        // 1. Submit #1 marks deferred compaction due at (state_gen, ep1) and latches the wake.
        free.mark_deferred_submit_compact_due();
        let ep1 = free.deferred_submit_compact_epoch;
        assert!(ep1 > 0);
        latch.latch(dev.clone(), state_gen, ep1);
        assert!(latch.is_armed());
        assert_eq!(latch.stats(), (1, 0, 0));

        // 2. Worker consumes `due` under `STATE`, capturing `(state_gen, ep1)` and `!still_due`,
        //    then unlocks `STATE` and pauses BEFORE calling `disarm_if_epoch(state_gen, ep1)`.
        assert!(free.take_deferred_submit_compact_due());
        let observed_token = (state_gen, free.deferred_submit_compact_epoch);
        let still_due = free.has_deferred_submit_compact_due();
        assert_eq!(observed_token, (state_gen, ep1));
        assert!(!still_due);

        let b_worker_unlocked = Arc::new(std::sync::Barrier::new(2));
        let b_submit_latched = Arc::new(std::sync::Barrier::new(2));
        let latch_w = Arc::clone(&latch);
        let b_u_w = Arc::clone(&b_worker_unlocked);
        let b_l_w = Arc::clone(&b_submit_latched);
        let worker = std::thread::spawn(move || {
            b_u_w.wait();
            b_l_w.wait();
            latch_w.disarm_if_epoch(observed_token.0, observed_token.1)
        });

        // 3. Forced interleaving: while worker sits between `STATE` unlock and `disarm_if_epoch`,
        //    a concurrent submit marks due again (advancing `ep1 -> ep1 + 1`) and latches a fresh wake.
        b_worker_unlocked.wait();
        free.mark_deferred_submit_compact_due();
        let ep2 = free.deferred_submit_compact_epoch;
        assert_eq!(ep2, ep1 + 1, "fresh deferred submit must advance epoch monotonically");
        assert!(free.has_deferred_submit_compact_due());
        latch.latch(dev.clone(), state_gen, ep2);
        // A delayed stale latch for older `(state_gen, ep1)` must not downgrade the armed `(state_gen, ep2)` token.
        latch.latch(dev.clone(), state_gen, ep1);
        assert!(latch.is_armed());
        assert_eq!(latch.stats(), (2, 0, 0));

        // Release worker into `disarm_if_epoch(state_gen, ep1)`: must return `false` and preserve `(state_gen, ep2)`.
        b_submit_latched.wait();
        let worker_disarmed = worker.join().expect("worker thread panicked");
        assert!(
            !worker_disarmed,
            "stale disarm_if_epoch(state_gen, ep1) must return false after concurrent submit latched (state_gen, ep2)"
        );
        assert!(
            latch.is_armed(),
            "interleaved submit's fresh wake must remain armed after stale worker disarm"
        );

        // Fresh submit's latched wake fires cleanly on post-handoff flush.
        let mut dispatches = 0usize;
        assert!(
            latch.flush_with(|_, bytes| {
                assert_eq!(bytes, POOL_TILES as u64 * TILE as u64);
                dispatches += 1;
                true
            }),
            "preserved fresh submit wake must fire on flush"
        );
        assert_eq!(dispatches, 1);
        assert!(!latch.is_armed());
        assert_eq!(latch.stats(), (2, 1, 0));

        // 4. Matching `(state_gen, ep)` with no concurrent submit disarms cleanly and returns `true`.
        assert!(free.take_deferred_submit_compact_due());
        free.mark_deferred_submit_compact_due();
        let ep3 = free.deferred_submit_compact_epoch;
        assert_eq!(ep3, ep2 + 1);
        latch.latch(dev.clone(), state_gen, ep3);
        assert!(latch.is_armed());
        assert!(free.take_deferred_submit_compact_due());
        assert!(
            latch.disarm_if_epoch(state_gen, ep3),
            "matching (state_gen, ep) must return true and disarm cleanly"
        );
        assert!(!latch.is_armed());
        assert!(
            !latch.disarm_if_epoch(state_gen, ep3),
            "already-disarmed latch must return false"
        );
        assert!(
            !latch.flush_with(|_, _| {
                dispatches += 1;
                true
            }),
            "disarmed wake must not fire on flush"
        );
        assert_eq!(dispatches, 1);

        // 5. Cross-generation protection: a recreated `State` (`state_gen + 1`) starting back at `ep1`
        //    must not be disarmed by a stale worker holding `(state_gen, ep1)`.
        let next_gen = state_gen + 1;
        latch.latch(dev, next_gen, ep1);
        assert!(latch.is_armed());
        assert!(
            !latch.disarm_if_epoch(state_gen, ep1),
            "stale generation must not disarm newer generation wake even at identical epoch"
        );
        assert!(latch.is_armed());
        assert!(
            latch.disarm_if_epoch(next_gen, ep1),
            "matching (next_gen, ep1) must return true and disarm cleanly"
        );
        assert!(!latch.is_armed());
    }

    #[test]
    fn parked_submit_migration_commits_on_next_before_execute_without_self_abort() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};

        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        struct SignalOnDrop(ID3D12Fence, u64);
        impl Drop for SignalOnDrop {
            fn drop(&mut self) {
                unsafe {
                    let _ = self.0.Signal(self.1);
                }
            }
        }
        struct CompactEnvGuard {
            prev_compact: Option<bool>,
            prev_l0: Option<bool>,
        }
        impl Drop for CompactEnvGuard {
            fn drop(&mut self) {
                TEST_SPARSE_COMPACT_OVERRIDE.with(|c| c.set(self.prev_compact));
                TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.set(self.prev_l0));
            }
        }

        unsafe fn make_fragmented_state() -> (FreeBase, State, usize, usize, u32) {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let mut dev: Option<ID3D12Device> = None;
            if std::env::var_os("UCL_TEST_WARP").is_some()
                || D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err()
            {
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            let dev = dev.expect("D3D12 device");
            let tiles = POOL_TILES as usize * 2;
            let base = VirtualAlloc(std::ptr::null(), tiles * TILE, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert!(base != 0 && base % TILE == 0);
            let free_base = FreeBase(base);
            let mut reserved: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(
                &buffer_desc((tiles * TILE) as u64),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut reserved,
            )
            .expect("CreateReservedResource");
            let mut s = new_state(&dev, vec![(base, reserved.expect("reserved"))]).expect("state");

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
                let _snap = super::super::tests::set_test_completion_snapshot(|| {
                    crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: Vec::new(),
                    }
                });
                s.wait_for(s.value);
                assert!(s.drain_quarantined_with(|_| u64::MAX));
            }
            s.free.drain_cooling_with(
                &mut s.cooling,
                std::time::Instant::now(),
                std::time::Duration::ZERO,
            );
            (free_base, s, va_a, va_b, dst_pool)
        }

        unsafe {
            let _env = CompactEnvGuard {
                prev_compact: TEST_SPARSE_COMPACT_OVERRIDE.with(|c| c.replace(Some(true))),
                prev_l0: TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.replace(Some(false))),
            };
            assert_eq!(reclaim_migrate_batch_max(), POOL_TILES as usize);
            TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.set(Some(true)));
            assert_eq!(reclaim_migrate_batch_max(), 4 * POOL_TILES as usize);
            TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.set(Some(false)));
            let _pressure = crate::hle::d3d12x::vram::set_test_local_pressure(true);

            // Case 1: Parked post-handoff submit-origin migration commits cleanly on the NEXT
            // `before_execute` without self-aborting when `before_execute` increments
            // `s.diag.submits` prior to polling the parked plan.
            {
                let (_free, mut s, va_a, va_b, dst_pool) = make_fragmented_state();
                let title_q: ID3D12CommandQueue = s
                    .dev
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                    .expect("title queue");
                let tq_raw = title_q.as_raw() as usize;
                let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker");
                let _unblock = SignalOnDrop(blocker.clone(), 1);
                s.diag.submits = SPARSE_COMPACT_SUBMIT_CADENCE;
                s.free.last_compact_submit = s.diag.submits;
                s.free.mark_deferred_submit_compact_due();

                let done = crate::hle::d3d12x::real::fence_completed(&s.fence);
                let arm_out = s.arm_deferred_submit_compaction_with(
                    done,
                    true,
                    false,
                    SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                    None,
                    || crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: vec![(blocker.clone(), 1)],
                    },
                );
                assert_eq!(arm_out, CompactionOutcome::default());
                assert!(s.free.has_pending_migration());
                assert_eq!(s.free.migration_parked_plans_submit, 1);

                // Prior GPU work completes before the next title submit arrives.
                blocker.Signal(1).expect("signal blocker");
                let _snap = super::super::tests::set_test_completion_snapshot(|| {
                    crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: Vec::new(),
                    }
                });

                let state_lock = Mutex::new(Some(s));
                let handoff_guard = crate::hle::d3d12x::real::SparseSubmitHandoffGuard::begin(tq_raw);
                let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
                let mut look = None;
                let outcome = before_execute_locked_with_policy(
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
                    false,
                );
                let _ = timing.finish();
                drop(uploads.take());
                drop(handoff_guard);
                assert_eq!(outcome, PreparationOutcome::Ready);

                {
                    let g = state_lock.lock().unwrap();
                    let s = g.as_ref().unwrap();
                    assert_eq!(s.diag.submits, SPARSE_COMPACT_SUBMIT_CADENCE + 1);
                    assert!(!s.free.has_pending_migration(), "parked migration must commit on next before_execute");
                    assert_eq!(s.free.migration_parked_committed_tiles_submit, 2);
                    assert_eq!(s.free.migration_aborted_tiles, 0, "must not self-abort on next before_execute");
                    assert_eq!(s.mapped[&va_a].pool.0, dst_pool);
                    assert_eq!(s.mapped[&va_b].pool.0, dst_pool);
                }

                RAN_BEHIND.lock().unwrap().remove(&tq_raw);
                crate::hle::d3d12x::queue_submit::release(tq_raw, || 0);
                let s = state_lock.lock().unwrap().take().unwrap();
                super::super::tests::finish_queues(&s);
            }

            // Case 2: An independent consumer entering `handoff_gate` AFTER arming MUST still
            // abort fail-closed on the next `before_execute` and boundedly re-arm `due`.
            {
                let (_free, mut s, va_a, va_b, _dst_pool) = make_fragmented_state();
                let orig_a = s.mapped[&va_a].pool;
                let orig_b = s.mapped[&va_b].pool;
                let title_q: ID3D12CommandQueue = s
                    .dev
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                    .expect("title queue");
                let tq_raw = title_q.as_raw() as usize;
                let blocker: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("blocker");
                let _unblock = SignalOnDrop(blocker.clone(), 1);
                s.diag.submits = SPARSE_COMPACT_SUBMIT_CADENCE;
                s.free.last_compact_submit = s.diag.submits;
                s.free.mark_deferred_submit_compact_due();

                let done = crate::hle::d3d12x::real::fence_completed(&s.fence);
                let arm_out = s.arm_deferred_submit_compaction_with(
                    done,
                    true,
                    false,
                    SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                    None,
                    || crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: vec![(blocker.clone(), 1)],
                    },
                );
                assert_eq!(arm_out, CompactionOutcome::default());
                assert!(s.free.has_pending_migration());

                // Independent consumer bumps `handoff_gate` epoch before next `before_execute`.
                let gate = s.handoff_gate();
                let independent = gate.begin_consumer_handoff();
                drop(independent);
                blocker.Signal(1).expect("signal blocker");
                let _snap = super::super::tests::set_test_completion_snapshot(|| {
                    crate::hle::d3d12x::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: Vec::new(),
                    }
                });

                let state_lock = Mutex::new(Some(s));
                let handoff_guard = crate::hle::d3d12x::real::SparseSubmitHandoffGuard::begin(tq_raw);
                let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
                let mut look = None;
                let outcome = before_execute_locked_with_policy(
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
                    false,
                );
                let _ = timing.finish();
                drop(uploads.take());
                drop(handoff_guard);
                assert_eq!(outcome, PreparationOutcome::Ready);

                {
                    let g = state_lock.lock().unwrap();
                    let s = g.as_ref().unwrap();
                    assert!(!s.free.has_pending_migration());
                    assert_eq!(s.free.migration_parked_committed_tiles_submit, 0);
                    assert_eq!(s.free.migration_aborted_tiles_submit, 2);
                    assert!(
                        s.free.has_deferred_submit_compact_due(),
                        "transient submit-race abort must boundedly re-arm deferred_submit_compact_due"
                    );
                    assert_eq!(s.mapped[&va_a].pool, orig_a);
                    assert_eq!(s.mapped[&va_b].pool, orig_b);
                }

                RAN_BEHIND.lock().unwrap().remove(&tq_raw);
                crate::hle::d3d12x::queue_submit::release(tq_raw, || 0);
                let s = state_lock.lock().unwrap().take().unwrap();
                super::super::tests::finish_queues(&s);
            }
        }
    }
}

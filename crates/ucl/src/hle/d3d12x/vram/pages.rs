//! Shared 64 KiB page tables (`Pages`), per-heap tile pools (`TilePool`), zero/placeholder heaps, and diagnostics.

use super::*;

/// Optional GPU fence completion proof attached to a [`CoolingEntry`].
/// When present and completed, the tile's prior GPU readers and `NULL` unmap are proven finished,
/// allowing immediate reuse without waiting for the 2 s [`COOL`] wall-clock fallback.
#[derive(Clone)]
pub(super) enum CoolingFence {
    Native(Arc<(ID3D12Fence, u64)>),
    NativeAll(Arc<Vec<(ID3D12Fence, u64)>>),
    /// Sentinel proof that never completes on the GPU; used to hold quarantined compaction
    /// temporary COM objects until process/device teardown when a completion signal fails.
    Quarantined,
    #[cfg(test)]
    Test(Arc<std::sync::atomic::AtomicU64>, u64),
}

// D3D12 fences are free-threaded.
unsafe impl Send for CoolingFence {}
unsafe impl Sync for CoolingFence {}

impl CoolingFence {
    pub(super) fn from_pages_fence(fence: &ID3D12Fence, value: u64) -> Self {
        Self::Native(Arc::new((fence.clone(), value)))
    }

    pub(super) fn from_fences(marks: Vec<(ID3D12Fence, u64)>) -> Self {
        if marks.len() == 1 {
            let (f, v) = marks.into_iter().next().unwrap();
            Self::Native(Arc::new((f, v)))
        } else {
            Self::NativeAll(Arc::new(marks))
        }
    }

    #[cfg(test)]
    pub(super) fn from_test_atomic(completed: Arc<std::sync::atomic::AtomicU64>, value: u64) -> Self {
        Self::Test(completed, value)
    }

    fn cache_key(&self) -> (usize, u64) {
        match self {
            Self::Native(arc) => (Arc::as_ptr(arc) as usize, arc.1),
            Self::NativeAll(arc) => (Arc::as_ptr(arc) as usize, arc.len() as u64),
            Self::Quarantined => (0, 0),
            #[cfg(test)]
            Self::Test(arc, value) => (Arc::as_ptr(arc) as usize, *value),
        }
    }

    pub(super) fn is_complete(&self) -> bool {
        match self {
            Self::Native(arc) => {
                let (fence, value) = arc.as_ref();
                let got = unsafe { super::super::real::native_fence_completed(fence) };
                got != u64::MAX && got >= *value
            }
            Self::NativeAll(arc) => arc.iter().all(|(fence, value)| {
                let got = unsafe { super::super::real::native_fence_completed(fence) };
                got != u64::MAX && got >= *value
            }),
            Self::Quarantined => false,
            #[cfg(test)]
            Self::Test(completed, value) => {
                let got = completed.load(std::sync::atomic::Ordering::Acquire);
                got != u64::MAX && got >= *value
            }
        }
    }
}

/// Signal a fresh GPU fence value on every active command queue of `dev_key` (reusing
/// `RetireQueue::fences`) combined with every retiring queue's completion mark, returning the marks
/// paired with `present::QUEUES`'s `state_gen`. Must be called strictly outside `PAGES`. Fails
/// closed (`None`) if the queue snapshot is unavailable or any fence creation/signal fails.
unsafe fn signal_device_queues_cooling_fences_with_gen(
    dev: &ID3D12Device,
    dev_key: usize,
) -> Option<(Vec<(ID3D12Fence, u64)>, u64)> {
    let DeviceQueueSnapshot::Ready { active, retiring, state_gen, mut extra_drop } =
        collect_device_queue_snapshot(dev_key, None)
    else {
        return None;
    };
    let state = device_retire_state(dev_key);
    let mut marks = Vec::with_capacity(active.len() + retiring.len());
    let mut ok = true;
    {
        let mut rq = state.lock().unwrap();
        for (k, q) in &active {
            let (f, v) = match rq.fences.entry(*k) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let Some(f) = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok() else {
                        ok = false;
                        break;
                    };
                    e.insert((f, 0))
                }
            };
            let next = *v + 1;
            if super::super::real::native_queue_signal(q, f, next).is_ok() {
                *v = next;
                marks.push((f.clone(), next));
            } else {
                ok = false;
                break;
            }
        }
    }
    extra_drop.extend(active.into_iter().map(|(_, q)| q));
    super::super::present::drop_later(extra_drop);
    if ok {
        marks.extend(retiring);
        Some((marks, state_gen))
    } else {
        drop(retiring);
        None
    }
}

/// Signal a fresh GPU fence value on every active command queue of `dev_key` (reusing
/// `RetireQueue::fences`) combined with every retiring queue's completion mark. Must be called
/// strictly outside `PAGES`. Fails closed (`None`) if the queue snapshot is unavailable or any
/// fence creation/signal fails.
pub(super) unsafe fn signal_device_queues_cooling_fences(
    dev: &ID3D12Device,
    dev_key: usize,
) -> Option<Vec<(ID3D12Fence, u64)>> {
    signal_device_queues_cooling_fences_with_gen(dev, dev_key).map(|(marks, _)| marks)
}

/// One cooling pool tile: `(tile, pushed_at, optional_gpu_fence_proof)`.
#[derive(Clone)]
pub(super) struct CoolingEntry(
    pub(super) Tile,
    pub(super) std::time::Instant,
    pub(super) Option<CoolingFence>,
);

/// Dedicated coarse-mip tile reserve (`64 * 64 KiB = 4 MiB`) held aside exclusively for
/// first-resident-mip (`PoolBudgetPolicy::CoarseTailEmergency` / `mapped_tiles == 0`) allocations
/// so fine-mip bursts can never starve a texture's coarsest mip to zero mapped tiles.
pub(super) const COARSE_RESERVE_TILES: usize = 64;
/// Layer 4C hard ceiling (`16 MiB`) on over-OS-local emergency pool allocations reserved strictly
/// for `zero_mapped` coarse-tail (`PoolBudgetPolicy::CoarseTailEmergency`) requests after both
/// normal pools and [`COARSE_RESERVE_TILES`] are exhausted.
pub(super) const COARSE_EMERGENCY_OVER_OS_CAP_BYTES: u64 = 16 << 20;
/// Size of one Layer 4C emergency over-OS coarse-tail pool heap (`64 * 64 KiB = 4 MiB`), capped
/// so even adapters with 32 MiB or 64 MiB default pools never breach the 16 MiB emergency cap.
pub(super) const COARSE_EMERGENCY_HEAP_PAGES: u32 = COARSE_RESERVE_TILES as u32;
/// Draining-pool compaction free-ratio numerator/denominator (`>= 75%` free).
pub(super) const DRAINING_POOL_FREE_NUM: usize = 3;
pub(super) const DRAINING_POOL_FREE_DEN: usize = 4;
/// Slack-over-cap (`target_slack_over_cap()`, `> 128 MiB`) draining-pool compaction free-ratio
/// numerator/denominator (`>= 25%` free), active only under opt-in `UCL_VRAM_POOL_COMPACT=1`.
pub(super) const DRAINING_POOL_SLACK_FREE_NUM: usize = 1;
pub(super) const DRAINING_POOL_SLACK_FREE_DEN: usize = 4;
/// Maximum live tiles migrated out of a single draining pool heap in one compaction step (4 MiB).
pub(super) const COMPACT_MAX_LIVE_TILES_PER_HEAP: usize = 64;
/// Maximum live tiles migrated per heap during 25%-free slack-over-cap compaction (3 MiB).
pub(super) const COMPACT_SLACK_MAX_LIVE_TILES_PER_HEAP: usize = 48;
/// Maximum draining pool heaps compacted per pressure reclaim pass.
pub(super) const COMPACT_MAX_HEAPS_PER_PASS: usize = 1;
/// Maximum draining pool heaps compacted per pass when `target_slack_over_cap()` under
/// `UCL_VRAM_POOL_COMPACT=1`.
pub(super) const COMPACT_SLACK_MAX_HEAPS_PER_PASS: usize = 4;
/// Minimum interval between draining-pool compaction passes per process.
pub(super) const COMPACT_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(500);
/// Minimum interval between draining-pool compaction passes when `target_slack_over_cap()` under
/// `UCL_VRAM_POOL_COMPACT=1`.
pub(super) const COMPACT_SLACK_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(200);
/// Brief retry backoff when draining-pool compaction defers because `COMPACTION_HANDOFF_GATE` is
/// busy with an in-flight title submission (avoids burning the full 500 ms attempt cooldown).
pub(super) const COMPACT_BUSY_BACKOFF: std::time::Duration = std::time::Duration::from_millis(50);
/// Default per-call wall-clock cap for background draining-pool compaction passes (`<= 4 ms`).
pub(super) const COMPACT_MAX_WALL_DEFAULT: std::time::Duration = std::time::Duration::from_millis(4);
/// Minimum idle age (ms) since last upload/touch before a read-only sampled texture's tiles are
/// eligible for draining-pool migration.
pub(super) const COMPACT_MIN_COLD_MS: u64 = 500;

/// Threshold and pacing parameters for draining-pool compaction (`UCL_VRAM_POOL_COMPACT=1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CompactionThresholdPolicy {
    pub(super) free_num: usize,
    pub(super) free_den: usize,
    pub(super) max_live_tiles_per_heap: usize,
    pub(super) max_heaps_per_pass: usize,
    pub(super) min_interval: std::time::Duration,
    pub(super) allow_monotonic_peer_dest: bool,
}

impl CompactionThresholdPolicy {
    pub(super) const DEFAULT: Self = Self {
        free_num: DRAINING_POOL_FREE_NUM,
        free_den: DRAINING_POOL_FREE_DEN,
        max_live_tiles_per_heap: COMPACT_MAX_LIVE_TILES_PER_HEAP,
        max_heaps_per_pass: COMPACT_MAX_HEAPS_PER_PASS,
        min_interval: COMPACT_MIN_INTERVAL,
        allow_monotonic_peer_dest: false,
    };

    pub(super) const SLACK_OVER_CAP: Self = Self {
        free_num: DRAINING_POOL_SLACK_FREE_NUM,
        free_den: DRAINING_POOL_SLACK_FREE_DEN,
        max_live_tiles_per_heap: COMPACT_SLACK_MAX_LIVE_TILES_PER_HEAP,
        max_heaps_per_pass: COMPACT_SLACK_MAX_HEAPS_PER_PASS,
        min_interval: COMPACT_SLACK_MIN_INTERVAL,
        allow_monotonic_peer_dest: true,
    };

    #[inline]
    pub(super) const fn for_slack_over_cap(slack_over_cap: bool) -> Self {
        if slack_over_cap {
            Self::SLACK_OVER_CAP
        } else {
            Self::DEFAULT
        }
    }

    #[inline]
    pub(super) const fn drain_threshold_for_cap(self, cap: usize) -> usize {
        if cap >= self.free_den {
            (cap * self.free_num) / self.free_den
        } else {
            cap
        }
    }

    /// Whether destination heap `dst_h` (with `dst_len` free of `dst_cap`) may receive tiles
    /// migrated out of `src_h` (with optional `src_free` free tiles):
    /// - Always accepts truly denser non-empty pools (`0 < dst_len < drain_threshold`).
    /// - Under `SLACK_OVER_CAP`, also permits strictly monotonic consolidation among `25%..75%`
    ///   free peer heaps (`dst_len < hard_drain` and `(dst_len, dst_h) < (src_free, src_h)`),
    ///   turning pairs of partially-drained pools into full + empty sealable pools with zero
    ///   oscillation and without contaminating `>= 75%` draining or empty pools.
    #[inline]
    pub(super) const fn dest_accepts_heap(
        self,
        dst_h: usize,
        dst_len: usize,
        dst_cap: usize,
        src_h: usize,
        src_free: Option<usize>,
    ) -> bool {
        if dst_len == 0 || dst_len >= dst_cap {
            return false;
        }
        let drain_threshold = self.drain_threshold_for_cap(dst_cap);
        if dst_len < drain_threshold {
            return true;
        }
        if self.allow_monotonic_peer_dest {
            let hard_drain = if dst_cap >= DRAINING_POOL_FREE_DEN {
                (dst_cap * DRAINING_POOL_FREE_NUM) / DRAINING_POOL_FREE_DEN
            } else {
                dst_cap
            };
            if dst_len < hard_drain {
                if let Some(sf) = src_free {
                    return dst_len < sf || (dst_len == sf && dst_h < src_h);
                }
            }
        }
        false
    }
}

pub(super) fn parse_coarse_reserve_tiles(raw: Option<&str>) -> usize {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => COARSE_RESERVE_TILES,
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => 0,
        Some(v) => v.parse::<usize>().map(|n| n.min(1024)).unwrap_or(COARSE_RESERVE_TILES),
    }
}

pub(super) fn parse_coarse_emergency_cap_bytes(raw: Option<&str>) -> u64 {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => COARSE_EMERGENCY_OVER_OS_CAP_BYTES,
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => 0,
        Some(v) => v
            .parse::<u64>()
            .map(|mb| mb.min(64).saturating_mul(1 << 20))
            .unwrap_or(COARSE_EMERGENCY_OVER_OS_CAP_BYTES),
    }
}

pub(super) fn parse_vram_pool_compact_enabled(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => true,
        _ => false,
    }
}

#[cfg(test)]
thread_local! {
    static TEST_COARSE_RESERVE_TILES: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static TEST_COARSE_EMERGENCY_CAP_BYTES: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    static TEST_VRAM_POOL_COMPACT_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestCoarseReserveGuard(Option<usize>);

#[cfg(test)]
impl Drop for TestCoarseReserveGuard {
    fn drop(&mut self) {
        TEST_COARSE_RESERVE_TILES.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_test_coarse_reserve_tiles(tiles: usize) -> TestCoarseReserveGuard {
    TestCoarseReserveGuard(TEST_COARSE_RESERVE_TILES.with(|c| c.replace(Some(tiles))))
}

#[cfg(test)]
pub(super) struct TestCoarseEmergencyCapGuard(Option<u64>);

#[cfg(test)]
impl Drop for TestCoarseEmergencyCapGuard {
    fn drop(&mut self) {
        TEST_COARSE_EMERGENCY_CAP_BYTES.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_test_coarse_emergency_cap_bytes(bytes: u64) -> TestCoarseEmergencyCapGuard {
    TestCoarseEmergencyCapGuard(TEST_COARSE_EMERGENCY_CAP_BYTES.with(|c| c.replace(Some(bytes))))
}

#[cfg(test)]
pub(super) struct TestVramPoolCompactGuard(Option<bool>);

#[cfg(test)]
impl Drop for TestVramPoolCompactGuard {
    fn drop(&mut self) {
        TEST_VRAM_POOL_COMPACT_ENABLED.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_test_vram_pool_compact_enabled(enabled: bool) -> TestVramPoolCompactGuard {
    TestVramPoolCompactGuard(TEST_VRAM_POOL_COMPACT_ENABLED.with(|c| c.replace(Some(enabled))))
}

/// Independent opt-in gate for live draining-pool tile compaction (`UCL_VRAM_POOL_COMPACT`,
/// default OFF; only `1`/`true`/`on` enables — never enabled merely by `UCL_VRAM_COMPACT=1`).
pub(super) fn vram_pool_compact_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_VRAM_POOL_COMPACT_ENABLED.with(|c| c.get()) {
        return ov;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_vram_pool_compact_enabled(std::env::var("UCL_VRAM_POOL_COMPACT").ok().as_deref());
        if on {
            crate::xlog_info!("D3D12.X: UCL_VRAM_POOL_COMPACT=1 - draining-pool live tile compaction enabled");
        }
        on
    })
}

pub(super) fn resolved_coarse_reserve_tiles() -> usize {
    #[cfg(test)]
    if let Some(ov) = TEST_COARSE_RESERVE_TILES.with(|c| c.get()) {
        return ov;
    }
    static TILES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *TILES.get_or_init(|| {
        let tiles = parse_coarse_reserve_tiles(std::env::var("UCL_VRAM_COARSE_RESERVE_TILES").ok().as_deref());
        if tiles != COARSE_RESERVE_TILES {
            crate::xlog_info!("D3D12.X: UCL_VRAM_COARSE_RESERVE_TILES={tiles} ({} KiB coarse-mip reserve)", tiles * 64);
        }
        tiles
    })
}

pub(super) fn resolved_coarse_emergency_cap_bytes() -> u64 {
    #[cfg(test)]
    if let Some(ov) = TEST_COARSE_EMERGENCY_CAP_BYTES.with(|c| c.get()) {
        return ov;
    }
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse_coarse_emergency_cap_bytes(std::env::var("UCL_VRAM_COARSE_EMERGENCY_CAP_MB").ok().as_deref());
        if cap != COARSE_EMERGENCY_OVER_OS_CAP_BYTES {
            crate::xlog_info!("D3D12.X: UCL_VRAM_COARSE_EMERGENCY_CAP_MB={} (Layer 4C over-OS coarse-tail cap)", cap >> 20);
        }
        cap
    })
}

/// Bounded over-OS-local emergency byte tracker for Layer 4C `CoarseTailEmergency` pool heaps.
/// Strictly atomic and saturating so emergency bytes can never exceed the configured cap (16 MiB)
/// or underflow on release.
pub(super) struct CoarseEmergencyQuota {
    used_bytes: std::sync::atomic::AtomicU64,
    allocs_total: std::sync::atomic::AtomicU64,
    refusals_cap: std::sync::atomic::AtomicU64,
}

impl CoarseEmergencyQuota {
    pub(super) const fn new() -> Self {
        Self {
            used_bytes: std::sync::atomic::AtomicU64::new(0),
            allocs_total: std::sync::atomic::AtomicU64::new(0),
            refusals_cap: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub(super) fn try_claim(&self, bytes: u64, cap: u64) -> bool {
        if bytes == 0 || bytes > cap {
            self.refusals_cap.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        let mut cur = self.used_bytes.load(std::sync::atomic::Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                self.refusals_cap.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return false;
            };
            if next > cap {
                self.refusals_cap.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return false;
            }
            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.allocs_total.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return true;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    pub(super) fn release(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut cur = self.used_bytes.load(std::sync::atomic::Ordering::Acquire);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    pub(super) fn used_bytes(&self) -> u64 {
        self.used_bytes.load(std::sync::atomic::Ordering::Acquire)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn snapshot(&self) -> (u64, u64, u64) {
        (
            self.used_bytes.load(std::sync::atomic::Ordering::Acquire),
            self.allocs_total.load(std::sync::atomic::Ordering::Relaxed),
            self.refusals_cap.load(std::sync::atomic::Ordering::Relaxed),
        )
    }
}

pub(super) static COARSE_EMERGENCY_QUOTA: CoarseEmergencyQuota = CoarseEmergencyQuota::new();

/// Candidate draining pool heap selected for live tile compaction (`>= 75%` free).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct DrainingHeapCandidate {
    pub(super) heap: u32,
    pub(super) evictable: bool,
    pub(super) capacity: usize,
    pub(super) free_tiles: usize,
    pub(super) live_tiles: usize,
}

/// Explicit state-machine phase for draining-pool compaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum CompactionPhase {
    Idle,
    Planned { src_heap: u32, live_tiles: usize },
    Copying { src_heap: u32, migrated_tiles: usize },
    ReadyToReclaim { src_heap: u32 },
    RolledBack,
}

/// Pure state tracker for draining-pool compaction transitions (`Idle -> Planned -> Copying ->
/// ReadyToReclaim -> Idle`, or `-> RolledBack` on abort/device-removed).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct CompactionTracker {
    pub(super) phase: CompactionPhase,
    pub(super) copy_fence: Option<CoolingFence>,
}

impl CompactionTracker {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) const fn new() -> Self {
        Self { phase: CompactionPhase::Idle, copy_fence: None }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn begin_plan(&mut self, src_heap: u32, live_tiles: usize) -> bool {
        if !matches!(self.phase, CompactionPhase::Idle | CompactionPhase::RolledBack) || live_tiles == 0 {
            return false;
        }
        self.phase = CompactionPhase::Planned { src_heap, live_tiles };
        self.copy_fence = None;
        true
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn mark_copying(&mut self, migrated_tiles: usize, fence: CoolingFence) -> bool {
        let CompactionPhase::Planned { src_heap, live_tiles } = self.phase else {
            return false;
        };
        if migrated_tiles == 0 || migrated_tiles > live_tiles {
            return false;
        }
        self.phase = CompactionPhase::Copying { src_heap, migrated_tiles };
        self.copy_fence = Some(fence);
        true
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn poll(&mut self) -> CompactionPhase {
        if let CompactionPhase::Copying { src_heap, .. } = self.phase {
            if self.copy_fence.as_ref().is_some_and(CoolingFence::is_complete) {
                self.phase = CompactionPhase::ReadyToReclaim { src_heap };
                self.copy_fence = None;
            }
        }
        self.phase
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn rollback(&mut self) {
        self.phase = CompactionPhase::RolledBack;
        self.copy_fence = None;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn finish_reclaimed(&mut self) -> bool {
        if !matches!(self.phase, CompactionPhase::ReadyToReclaim { .. }) {
            return false;
        }
        self.phase = CompactionPhase::Idle;
        self.copy_fence = None;
        true
    }
}

/// Per-heap free-tile allocator for `Pages`.
///
/// Keeping free tiles partitioned by pool heap (sorted descending so `.pop()` yields ascending
/// contiguous tile indices) prevents streaming churn across 100+ 64 MiB pools from scattering a
/// single texture across dozens of heaps — which otherwise explodes `Pages::map` into dozens of
/// `UpdateTileMappings` calls per texture.
pub(super) struct TilePool {
    /// Free tile indices for each pool heap (descending when `!dirty_sort[h]`).
    pub(super) free_by_heap: Vec<Vec<u32>>,
    /// Whether `free_by_heap[h]` must be sorted descending before popping.
    pub(super) dirty_sort: Vec<bool>,
    /// Fresh-allocation packing class for heap `h`. Shared address pages may give either class
    /// live owners here, so this is never proof that a heap is safe to evict.
    pub(super) heap_evictable: Vec<bool>,
    /// Exact tile capacity of each live heap `h` (`pool_pages` for normal pools, or
    /// `<= COARSE_EMERGENCY_HEAP_PAGES` for Layer 4C emergency heaps; `0` when slot is not live).
    pub(super) heap_capacity: Vec<u32>,
    /// Whether heap `h` was allocated under Layer 4C `COARSE_EMERGENCY_QUOTA`.
    pub(super) heap_emergency: Vec<bool>,
    /// Whether heap `h` has been evacuated by draining-pool compaction and is locked against fresh
    /// allocations until all cooled tiles return and the heap seals back to the OS.
    pub(super) heap_draining_locked: Vec<bool>,
    /// Total free tiles currently available across all normal `free_by_heap` lists.
    pub(super) free_total: usize,
    /// Tiles given back, reusable once their stamped GPU fence completes or after `COOL` fallback.
    pub(super) cooling: std::collections::VecDeque<CoolingEntry>,
    /// Number of entries currently in `cooling` carrying a GPU fence proof (`Some(CoolingFence)`).
    pub(super) fenced_cooling: usize,
    /// Tiles permanently held off the free list until device teardown because a compaction
    /// copy/swap completion fence could not be proven (never eligible for wall-clock `COOL`
    /// expiry, free-list return, or empty-heap reclamation).
    pub(super) quarantined: HashSet<Tile>,
    /// Whether heap index h has a heap (false: reclaimed by `reclaim_empty_heaps`, its slot free
    /// for the next `add_heap_at`).
    pub(super) live: Vec<bool>,
    /// Dedicated coarse-mip free-tile reserve indexed by `evictable as usize`, strictly reserved
    /// for `PoolBudgetPolicy::CoarseTailEmergency` (`mapped_tiles == 0`) requests so fine-mip
    /// bursts cannot starve textures to zero mapped mips.
    pub(super) coarse_reserve: [Vec<Tile>; 2],
    /// Target size (in tiles) for `coarse_reserve` (`0` in standalone `TilePool::new()`,
    /// `resolved_coarse_reserve_tiles()` in `Pages::new()`).
    pub(super) coarse_reserve_target: usize,
    /// `(heap_raw, bytes)` of Layer 4C emergency heaps detached in the most recent
    /// `reclaim_empty_heaps_with_class` call, enabling exact quota restoration on `restore_pool_heaps`.
    last_reclaimed_emergency: Vec<(usize, u64)>,
    /// Total Layer 4C emergency bytes currently charged to `COARSE_EMERGENCY_QUOTA` by this pool.
    emergency_bytes_charged: u64,
    /// Recovery latch armed when a post-swap `pages.fence` `Signal` fails after live tile mappings
    /// already switched during draining-pool compaction: forces `current_submit_work_gen() == 0`,
    /// blocks further compactions, and causes `real.rs` final submission-turn verification to fail
    /// closed (zero native `ExecuteCommandLists`) until verified `Signal` + `Wait` or synchronous
    /// GPU drain of `pages.queue` proves the switched mapping is ordered before any reader.
    compaction_sync_unordered: bool,
    /// Monotonic generation bumped each time `compaction_sync_unordered` is armed on this pool so
    /// an unlocked synchronous recovery drain cannot clear a newer arm.
    compaction_unordered_gen: u64,
}

impl Drop for TilePool {
    fn drop(&mut self) {
        self.clear_compaction_sync_unordered();
        if self.emergency_bytes_charged > 0 {
            COARSE_EMERGENCY_QUOTA.release(self.emergency_bytes_charged);
            self.emergency_bytes_charged = 0;
        }
    }
}

/// One immutable snapshot of the free space in a single pool class. A source
/// can use dense destinations and just those peers strictly before it in
/// (free tiles, heap index) order. This never grants a reservation.
#[derive(Default)]
struct CompactionRoom {
    dense: usize,
    peers: Vec<(usize, usize, usize)>,
}

impl CompactionRoom {
    fn index(pool: &TilePool, pool_pages: u32, policy: CompactionThresholdPolicy) -> [Self; 2] {
        let mut rooms: [Self; 2] = Default::default();
        for (h, tiles) in pool.free_by_heap.iter().enumerate() {
            if tiles.is_empty() || !pool.live.get(h).copied().unwrap_or(false)
                || pool.heap_draining_locked.get(h).copied().unwrap_or(false)
            {
                continue;
            }
            let room = &mut rooms[pool.heap_evictable.get(h).copied().unwrap_or(false) as usize];
            let n = tiles.len();
            let cap = pool.heap_cap(h, pool_pages);
            // None excludes peers. A maximal source key admits every eligible peer.
            if policy.dest_accepts_heap(h, n, cap, usize::MAX, None) {
                room.dense += n;
            } else if policy.dest_accepts_heap(h, n, cap, usize::MAX, Some(usize::MAX)) {
                room.peers.push((n, h, 0));
            }
        }
        for room in &mut rooms {
            room.peers.sort_unstable();
            let mut sum = room.dense;
            for (n, _, prefix) in &mut room.peers {
                sum += *n;
                *prefix = sum;
            }
        }
        rooms
    }

    /// The caller has already checked that the source meets the draining
    /// threshold. It cannot be dense. Strict comparison excludes itself as a peer.
    fn available(&self, src_free: usize, src: usize) -> usize {
        let end = self.peers.partition_point(|&(n, h, _)| (n, h) < (src_free, src));
        if end == 0 { self.dense } else { self.peers[end - 1].2 }
    }
}

#[cfg(all(test, feature = "t-d3d12x-vram"))]
mod compaction_room_tests {
    use super::*;

    pub(super) fn fixture(n: usize, layout: usize) -> TilePool {
        let mut pool = TilePool::with_coarse_reserve(0);
        let mut seed = 0x126a_e24du32;
        for h in 0..n {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let cap = if layout == 0 { [1, 3, 5, 15, 16, 31, 64, 128, 512][h % 9] } else { 64 };
            let free = match layout {
                1 => 0,
                2 => if h % 5 == 0 { 24 } else { 2 },
                3 => 32,
                4 => if h == 0 { 56 } else { 1 },
                _ => seed as usize % (cap + 1),
            };
            let class = h % 3 != 0;
            pool.add_heap_at(h as u32, cap as u32, class);
            pool.free_by_heap[h].truncate(free);
            pool.free_total -= cap - free;
            if layout == 0 && free < cap {
                let t = (h as u32, 0);
                match h % 13 {
                    2 => pool.lock_draining_heap(h as u32),
                    4 => pool.quarantine_tile(t),
                    6 => pool.push_cooling(t, std::time::Instant::now()),
                    8 => pool.coarse_reserve[class as usize].push(t),
                    9 => pool.live[h] = false,
                    _ => {}
                }
            }
        }
        pool
    }

    #[test]
    fn exact_room_matches_original_scan_for_every_draining_source() {
        for layout in 0..=4 {
            let pool = fixture(415, layout);
            for policy in [CompactionThresholdPolicy::DEFAULT, CompactionThresholdPolicy::SLACK_OVER_CAP] {
                let rooms = CompactionRoom::index(&pool, 64, policy);
                for (h, tiles) in pool.free_by_heap.iter().enumerate() {
                    let free = tiles.len();
                    let cap = pool.heap_cap(h, 64);
                    if cap < policy.free_den || free >= cap || free * policy.free_den < cap * policy.free_num {
                        continue;
                    }
                    let class = pool.heap_evictable[h];
                    let expected = pool.denser_free_tiles_for_class_with_policy(class, h, Some(free), 64, policy);
                    assert_eq!(rooms[class as usize].available(free, h), expected, "layout={layout} heap={h}");
                }
            }
        }
    }

    #[test]
    fn equal_free_peers_use_strict_heap_tie_break_and_same_class() {
        let pool = fixture(7, 3);
        let peers = pool.draining_compaction_candidates_with_policy(64, CompactionThresholdPolicy::SLACK_OVER_CAP);
        assert_eq!(peers.iter().map(|c| c.heap).collect::<Vec<_>>(), [2, 3, 4, 5, 6]);
        assert!(pool.draining_compaction_candidates_with_policy(64, CompactionThresholdPolicy::DEFAULT).is_empty());
    }
}

impl TilePool {
    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self::with_coarse_reserve(0)
    }

    pub(super) fn with_coarse_reserve(coarse_reserve_target: usize) -> Self {
        TilePool {
            free_by_heap: Vec::new(),
            dirty_sort: Vec::new(),
            heap_evictable: Vec::new(),
            heap_capacity: Vec::new(),
            heap_emergency: Vec::new(),
            heap_draining_locked: Vec::new(),
            free_total: 0,
            cooling: std::collections::VecDeque::new(),
            fenced_cooling: 0,
            quarantined: HashSet::new(),
            live: Vec::new(),
            coarse_reserve: [Vec::new(), Vec::new()],
            coarse_reserve_target,
            last_reclaimed_emergency: Vec::new(),
            emergency_bytes_charged: 0,
            compaction_sync_unordered: false,
            compaction_unordered_gen: 0,
        }
    }

    /// Arm the unordered post-swap sync recovery latch on this pool (idempotent).
    pub(super) fn arm_compaction_sync_unordered(&mut self) {
        super::super::real::register_vram_submit_verifier(verify_pages_ordered_for_submit_raw);
        if !self.compaction_sync_unordered {
            self.compaction_sync_unordered = true;
            self.compaction_unordered_gen = self.compaction_unordered_gen.wrapping_add(1);
            COMPACTION_SYNC_UNORDERED_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Clear the unordered post-swap sync recovery latch once verified ordering is restored.
    pub(super) fn clear_compaction_sync_unordered(&mut self) {
        if self.compaction_sync_unordered {
            self.compaction_sync_unordered = false;
            COMPACTION_SYNC_UNORDERED_COUNT.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[inline]
    pub(super) fn is_compaction_sync_unordered(&self) -> bool {
        self.compaction_sync_unordered
    }

    #[inline]
    pub(super) fn compaction_unordered_gen(&self) -> u64 {
        self.compaction_unordered_gen
    }

    #[inline]
    pub(super) fn effective_coarse_reserve_target(&self) -> usize {
        if self.coarse_reserve_target == 0 {
            return 0;
        }
        #[cfg(test)]
        if let Some(ov) = TEST_COARSE_RESERVE_TILES.with(|c| c.get()) {
            return ov;
        }
        self.coarse_reserve_target
    }

    #[inline]
    pub(super) fn heap_cap(&self, h: usize, fallback_pool_pages: u32) -> usize {
        self.heap_capacity
            .get(h)
            .copied()
            .filter(|&c| c > 0)
            .unwrap_or(fallback_pool_pages) as usize
    }

    #[inline]
    pub(super) fn coarse_reserve_free_for_class(&self, evictable: bool) -> usize {
        self.coarse_reserve[evictable as usize].len()
    }

    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn coarse_reserve_free_total(&self) -> usize {
        self.coarse_reserve[0].len().saturating_add(self.coarse_reserve[1].len())
    }

    #[cfg(test)]
    pub(super) fn add_heap_at(&mut self, slot: u32, pool_pages: u32, evictable: bool) {
        self.add_heap_at_with_flags(slot, pool_pages, evictable, false);
    }

    pub(super) fn add_heap_at_with_flags(&mut self, slot: u32, heap_pages: u32, evictable: bool, emergency: bool) {
        let idx = slot as usize;
        if idx >= self.free_by_heap.len() {
            self.free_by_heap.resize_with(idx + 1, Vec::new);
            self.dirty_sort.resize(idx + 1, false);
            self.live.resize(idx + 1, false);
            self.heap_evictable.resize(idx + 1, false);
            self.heap_capacity.resize(idx + 1, 0);
            self.heap_emergency.resize(idx + 1, false);
            self.heap_draining_locked.resize(idx + 1, false);
        }
        debug_assert!(self.free_by_heap[idx].is_empty());
        self.free_by_heap[idx] = (0..heap_pages).rev().collect();
        self.dirty_sort[idx] = false;
        self.live[idx] = true;
        self.heap_evictable[idx] = evictable;
        self.heap_capacity[idx] = heap_pages;
        self.heap_emergency[idx] = emergency;
        self.heap_draining_locked[idx] = false;
        self.free_total += heap_pages as usize;
        if emergency {
            self.emergency_bytes_charged = self
                .emergency_bytes_charged
                .saturating_add(heap_pages as u64 * PAGE as u64);
        }
    }

    /// Top up `coarse_reserve[evictable]` up to `target` tiles using free tiles from live heaps of
    /// class `evictable`, preferring a heap already holding reserve tiles (or fuller non-draining
    /// heaps) so the reserve does not pin multiple draining heaps from sealing.
    pub(super) fn refill_coarse_reserve(&mut self, evictable: bool, pool_pages: u32, target: usize) {
        if target == 0 || self.free_total == 0 {
            return;
        }
        let cls = evictable as usize;
        while self.coarse_reserve[cls].len() < target {
            let need = target - self.coarse_reserve[cls].len();
            let pref = self.coarse_reserve[cls].first().map(|&(h, _)| h);
            let Some(h) = self.pick_heap_for_pool_with_pack_all(
                need,
                pref,
                evictable,
                pool_pages,
                Self::PRESSURE_PACK_HEAPS,
                true,
                false,
            ) else {
                break;
            };
            if self.dirty_sort[h] {
                self.free_by_heap[h].sort_unstable_by(|a, b| b.cmp(a));
                self.dirty_sort[h] = false;
            }
            let free = &mut self.free_by_heap[h];
            let take = need.min(free.len());
            if take == 0 {
                break;
            }
            for _ in 0..take {
                let t = free.pop().unwrap();
                self.coarse_reserve[cls].push((h as u32, t));
            }
            self.free_total -= take;
        }
    }

    /// Relocate unmapped `coarse_reserve` tiles off any heap that has zero live tiles (all tiles
    /// accounted for by `free_by_heap[h] + coarse_reserve`) into another live heap of the same
    /// class when doing so lets `h` become 100% empty and seal cleanly back to the OS. When
    /// `keep_spare == 0` and the entire class has zero live or cooling tiles (idle/teardown),
    /// returns reserve tiles on `h` so the last empty heap can also seal cleanly to zero bytes.
    fn relocate_coarse_reserve_for_reclaim(&mut self, keep_spare: usize, pool_pages: u32) {
        for cls in 0..2 {
            if self.coarse_reserve[cls].is_empty() {
                continue;
            }
            let evictable = cls != 0;
            let mut counts_by_heap: HashMap<usize, usize> = HashMap::new();
            for &(h, _) in &self.coarse_reserve[cls] {
                *counts_by_heap.entry(h as usize).or_insert(0) += 1;
            }
            let mut class_live_tiles = 0usize;
            for (idx, tiles) in self.free_by_heap.iter().enumerate() {
                if !self.live.get(idx).copied().unwrap_or(false)
                    || self.heap_evictable.get(idx).copied().unwrap_or(false) != evictable
                {
                    continue;
                }
                let cap = self.heap_cap(idx, pool_pages);
                let res_cnt = counts_by_heap.get(&idx).copied().unwrap_or(0);
                class_live_tiles = class_live_tiles
                    .saturating_add(cap.saturating_sub(tiles.len()).saturating_sub(res_cnt));
            }
            let class_has_cooling = self.cooling.iter().any(|e| {
                let idx = e.0.0 as usize;
                self.live.get(idx).copied().unwrap_or(false)
                    && self.heap_evictable.get(idx).copied().unwrap_or(false) == evictable
            });
            let mut releasable_heaps: Vec<(usize, usize)> = Vec::new();
            for (&h, &res_cnt) in &counts_by_heap {
                if !self.live.get(h).copied().unwrap_or(false) {
                    continue;
                }
                let cap = self.heap_cap(h, pool_pages);
                if cap > 0 && self.free_by_heap[h].len().saturating_add(res_cnt) == cap {
                    releasable_heaps.push((h, res_cnt));
                }
            }
            if releasable_heaps.is_empty() {
                continue;
            }
            releasable_heaps.sort_unstable_by_key(|&(h, cnt)| (cnt, h));
            let target = self.coarse_reserve[cls].len();
            for (h, res_cnt) in releasable_heaps {
                let other_free: usize = self
                    .free_by_heap
                    .iter()
                    .enumerate()
                    .filter(|&(idx, _)| {
                        idx != h
                            && self.live.get(idx).copied().unwrap_or(false)
                            && self.heap_evictable.get(idx).copied().unwrap_or(false) == evictable
                            && !self.heap_draining_locked.get(idx).copied().unwrap_or(false)
                    })
                    .map(|(_, v)| v.len())
                    .sum();
                let idle_teardown = keep_spare == 0 && class_live_tiles == 0 && !class_has_cooling;
                if other_free < res_cnt && !idle_teardown {
                    continue;
                }
                let mut kept = Vec::with_capacity(self.coarse_reserve[cls].len().saturating_sub(res_cnt));
                for tile in self.coarse_reserve[cls].drain(..) {
                    if tile.0 as usize == h {
                        self.free_by_heap[h].push(tile.1);
                        self.dirty_sort[h] = true;
                        self.free_total += 1;
                    } else {
                        kept.push(tile);
                    }
                }
                self.coarse_reserve[cls] = kept;
                if other_free >= res_cnt {
                    // Temporarily lock `h` so `refill_coarse_reserve` draws replacement reserve
                    // tiles strictly from the other live heaps, then unlock `h` so it seals.
                    let prev_lock = self.heap_draining_locked[h];
                    self.heap_draining_locked[h] = true;
                    self.refill_coarse_reserve(evictable, pool_pages, target);
                    self.heap_draining_locked[h] = prev_lock;
                }
            }
        }
    }

    /// Reclaim completely empty cooled heaps (`free_by_heap[h].len() == heap_cap(h)`), keeping up
    /// to `keep_spare` empty heaps of each class warm so steady-state streaming never thrashes `CreateHeap`.
    /// Returns `(heap_slot, evictable, capacity_pages, was_emergency)` for every reclaimed heap.
    pub(super) fn reclaim_empty_heaps_with_meta(
        &mut self,
        keep_spare: usize,
        pool_pages: u32,
    ) -> Vec<(u32, bool, u32, bool)> {
        self.relocate_coarse_reserve_for_reclaim(keep_spare, pool_pages);
        let mut kept = [0usize; 2];
        let mut reclaimed = Vec::new();
        for h in 0..self.free_by_heap.len() {
            if !self.live[h] {
                continue;
            }
            let full = self.heap_cap(h, pool_pages);
            if full == 0 || self.free_by_heap[h].len() != full || self.has_quarantined_in_heap(h as u32) {
                continue;
            }
            let evictable = self.heap_evictable[h];
            let was_emergency = self.heap_emergency.get(h).copied().unwrap_or(false);
            let was_compacted = self.heap_draining_locked.get(h).copied().unwrap_or(false);
            let class = evictable as usize;
            if !was_compacted && !was_emergency && kept[class] < keep_spare {
                kept[class] += 1;
                continue;
            }
            self.free_by_heap[h].clear();
            self.free_by_heap[h].shrink_to_fit();
            self.dirty_sort[h] = false;
            self.live[h] = false;
            self.heap_evictable[h] = false;
            if h < self.heap_capacity.len() {
                self.heap_capacity[h] = 0;
            }
            if h < self.heap_emergency.len() {
                self.heap_emergency[h] = false;
            }
            if h < self.heap_draining_locked.len() {
                self.heap_draining_locked[h] = false;
            }
            self.free_total -= full;
            if was_emergency {
                let bytes = full as u64 * PAGE as u64;
                self.emergency_bytes_charged = self.emergency_bytes_charged.saturating_sub(bytes);
                COARSE_EMERGENCY_QUOTA.release(bytes);
            }
            reclaimed.push((h as u32, evictable, full as u32, was_emergency));
        }
        reclaimed
    }

    /// Reclaim completely empty cooled heaps (`free_by_heap[h].len() == pool_pages`), keeping up
    /// to `keep_spare` empty heaps of each class warm so steady-state streaming never thrashes `CreateHeap`.
    /// Returns `(heap_slot, evictable)` for every reclaimed heap so callers can restore the exact
    /// pool class if retirement signalling fails.
    #[cfg(test)]
    pub(super) fn reclaim_empty_heaps_with_class(&mut self, keep_spare: usize, pool_pages: u32) -> Vec<(u32, bool)> {
        self.reclaim_empty_heaps_with_meta(keep_spare, pool_pages)
            .into_iter()
            .map(|(h, ev, _, _)| (h, ev))
            .collect()
    }

    #[cfg(test)]
    pub(super) fn reclaim_empty_heaps(&mut self, keep_spare: usize, pool_pages: u32) -> Vec<u32> {
        self.reclaim_empty_heaps_with_class(keep_spare, pool_pages).into_iter().map(|(h, _)| h).collect()
    }

    pub(super) fn quarantine_tile(&mut self, tile: Tile) {
        self.quarantined.insert(tile);
    }

    pub(super) fn quarantine_tiles(&mut self, tiles: &[Tile]) {
        for &tile in tiles {
            self.quarantine_tile(tile);
        }
    }

    #[inline]
    pub(super) fn has_quarantined_in_heap(&self, heap: u32) -> bool {
        !self.quarantined.is_empty() && self.quarantined.iter().any(|&(h, _)| h == heap)
    }

    #[cfg(test)]
    pub(super) fn quarantined_len(&self) -> usize {
        self.quarantined.len()
    }

    pub(super) fn push_cooling(&mut self, tile: Tile, now: std::time::Instant) {
        if self.quarantined.contains(&tile) {
            return;
        }
        self.cooling.push_back(CoolingEntry(tile, now, None));
    }

    pub(super) fn push_cooling_fenced(&mut self, tile: Tile, now: std::time::Instant, fence: CoolingFence) {
        if self.quarantined.contains(&tile) {
            return;
        }
        self.cooling.push_back(CoolingEntry(tile, now, Some(fence)));
        self.fenced_cooling += 1;
    }

    pub(super) fn return_cooled_tile(&mut self, tile: Tile) {
        if self.quarantined.contains(&tile) {
            return;
        }
        let (h, t) = tile;
        let idx = h as usize;
        if idx < self.free_by_heap.len() && self.live[idx] {
            self.free_by_heap[idx].push(t);
            self.dirty_sort[idx] = true;
            self.free_total += 1;
        }
    }

    /// Move every ready cooling tile into its pool heap's free list so best-fit allocation sees
    /// all ready tiles at once. Fenced entries (`Some(proof)`) require verified GPU fence
    /// completion (never expiring on wall clock alone if the GPU is slow or removed); un-fenced
    /// entries (`None`) retain the `2 s` `COOL` wall-clock fallback. Rotates in-place without
    /// allocating while `PAGES` is held.
    pub(super) fn drain_cooling(&mut self, now: std::time::Instant) {
        if self.fenced_cooling == 0 {
            while self.cooling.front().is_some_and(|e| now.duration_since(e.1) >= COOL) {
                let Some(CoolingEntry(tile, _, _)) = self.cooling.pop_front() else { break };
                self.return_cooled_tile(tile);
            }
            return;
        }
        let mut last_key = (0usize, 0u64);
        let mut last_done = false;
        let len = self.cooling.len();
        for _ in 0..len {
            let Some(entry) = self.cooling.pop_front() else { break };
            let ready = match entry.2 {
                Some(ref f) => {
                    let key = f.cache_key();
                    if key == last_key && key.0 != 0 {
                        last_done
                    } else {
                        let done = f.is_complete();
                        last_key = key;
                        last_done = done;
                        done
                    }
                }
                None => now.duration_since(entry.1) >= COOL,
            };
            if ready {
                if entry.2.is_some() {
                    self.fenced_cooling = self.fenced_cooling.saturating_sub(1);
                }
                self.return_cooled_tile(entry.0);
            } else {
                self.cooling.push_back(entry);
            }
        }
    }

    /// Move every cooling tile stamped `<= cutoff` (or whose stamped GPU fence proof has completed)
    /// back into its pool heap's free list. Caller must have already waited for all GPU work
    /// submitted before `cutoff` (including `pages.fence`) to complete. Rotates in-place without
    /// allocating while `PAGES` is held.
    pub(super) fn drain_cooling_before(&mut self, cutoff: std::time::Instant) {
        if self.fenced_cooling == 0 {
            while self.cooling.front().is_some_and(|e| e.1 <= cutoff) {
                let Some(CoolingEntry(tile, _, _)) = self.cooling.pop_front() else { break };
                self.return_cooled_tile(tile);
            }
            return;
        }
        let mut last_key = (0usize, 0u64);
        let mut last_done = false;
        let len = self.cooling.len();
        for _ in 0..len {
            let Some(entry) = self.cooling.pop_front() else { break };
            let cutoff_ready = entry.1 <= cutoff;
            let fence_ready = if cutoff_ready {
                false
            } else if let Some(ref f) = entry.2 {
                let key = f.cache_key();
                if key == last_key && key.0 != 0 {
                    last_done
                } else {
                    let done = f.is_complete();
                    last_key = key;
                    last_done = done;
                    done
                }
            } else {
                false
            };
            if cutoff_ready || fence_ready {
                if entry.2.is_some() {
                    self.fenced_cooling = self.fenced_cooling.saturating_sub(1);
                }
                self.return_cooled_tile(entry.0);
            } else {
                self.cooling.push_back(entry);
            }
        }
    }

    /// Free tiles currently available in live pool heaps matching `evictable` class (`true` for
    /// `UCL_RESIDENCY_PRIORITY=1` evictable sampled-texture pools, `false` for default-priority
    /// pools used when `UCL_RESIDENCY_PRIORITY=0`), excluding heaps locked for draining compaction.
    pub(super) fn free_tiles_for_class(&self, evictable: bool) -> usize {
        self.free_by_heap
            .iter()
            .enumerate()
            .filter(|&(h, _)| {
                self.live.get(h).copied().unwrap_or(false)
                    && self.heap_evictable.get(h).copied().unwrap_or(false) == evictable
                    && !self.heap_draining_locked.get(h).copied().unwrap_or(false)
            })
            .map(|(_, tiles)| tiles.len())
            .sum()
    }

    /// A retry poll may be the only activity left on this pool. Make the same
    /// tiles visible here that take_batch would see at this instant (including reserved coarse tiles).
    fn ready_for_retry(&mut self, evictable: bool, now: std::time::Instant) -> usize {
        self.drain_cooling(now);
        self.free_tiles_for_class(evictable)
            .saturating_add(self.coarse_reserve_free_for_class(evictable))
    }

    /// Lock a draining heap against fresh allocations after compaction evacuates its live tiles.
    pub(super) fn lock_draining_heap(&mut self, heap: u32) {
        let idx = heap as usize;
        if idx < self.heap_draining_locked.len() && self.live.get(idx).copied().unwrap_or(false) {
            self.heap_draining_locked[idx] = true;
        }
    }

    /// Free tiles available across denser destination live pools of class `evictable` under
    /// `policy`, excluding `exclude_heap`.
    pub(super) fn denser_free_tiles_for_class_with_policy(
        &self,
        evictable: bool,
        exclude_heap: usize,
        src_free: Option<usize>,
        pool_pages: u32,
        policy: CompactionThresholdPolicy,
    ) -> usize {
        self.free_by_heap
            .iter()
            .enumerate()
            .filter(|&(h, tiles)| {
                if h == exclude_heap
                    || !self.live.get(h).copied().unwrap_or(false)
                    || self.heap_evictable.get(h).copied().unwrap_or(false) != evictable
                    || self.heap_draining_locked.get(h).copied().unwrap_or(false)
                {
                    return false;
                }
                let len = tiles.len();
                let cap = self.heap_cap(h, pool_pages);
                policy.dest_accepts_heap(h, len, cap, exclude_heap, src_free)
            })
            .map(|(_, tiles)| tiles.len())
            .sum()
    }

    /// Select fragmented draining pools matching `policy` (`>= free_num/free_den` free,
    /// `0 < live_tiles <= policy.max_live_tiles_per_heap`, zero cooling/coarse-reserve tiles
    /// pinned in the heap) whose live tiles fit completely into eligible denser destination pools
    /// of the same class, ordered by fewest live tiles first.
    pub(super) fn draining_compaction_candidates_with_policy(
        &self,
        pool_pages: u32,
        policy: CompactionThresholdPolicy,
    ) -> Vec<DrainingHeapCandidate> {
        let mut out = Vec::new();
        // Small pools and single-source snapshots are cheaper to scan directly.
        // For larger pools amortize indexing from the second query onwards.
        let mut checked_one = false;
        let mut rooms = None;
        for (h, tiles) in self.free_by_heap.iter().enumerate() {
            if !self.live.get(h).copied().unwrap_or(false)
                || self.heap_draining_locked.get(h).copied().unwrap_or(false)
            {
                continue;
            }
            let cap = self.heap_cap(h, pool_pages);
            if cap < policy.free_den {
                continue;
            }
            let free_tiles = tiles.len();
            if free_tiles >= cap {
                continue;
            }
            if free_tiles.saturating_mul(policy.free_den) < cap.saturating_mul(policy.free_num) {
                continue;
            }
            let live_tiles = cap - free_tiles;
            if live_tiles == 0 || live_tiles > policy.max_live_tiles_per_heap {
                continue;
            }
            let h_u32 = h as u32;
            if self.cooling.iter().any(|e| e.0.0 == h_u32) || self.has_quarantined_in_heap(h_u32) {
                continue;
            }
            let evictable = self.heap_evictable.get(h).copied().unwrap_or(false);
            if self.coarse_reserve[evictable as usize].iter().any(|&(rh, _)| rh == h_u32) {
                continue;
            }
            let room = if checked_one && self.free_by_heap.len() > 16 {
                let by_class = rooms.get_or_insert_with(|| CompactionRoom::index(self, pool_pages, policy));
                by_class[evictable as usize].available(free_tiles, h)
            } else {
                checked_one = true;
                self.denser_free_tiles_for_class_with_policy(evictable, h, Some(free_tiles), pool_pages, policy)
            };
            if room < live_tiles {
                continue;
            }
            out.push(DrainingHeapCandidate {
                heap: h_u32,
                evictable,
                capacity: cap,
                free_tiles,
                live_tiles,
            });
        }
        out.sort_unstable_by_key(|c| (c.live_tiles, c.heap));
        out
    }

    /// Select fragmented draining pools using [`CompactionThresholdPolicy::DEFAULT`] (`>= 75%` free).
    #[cfg(test)]
    pub(super) fn draining_compaction_candidates(&self, pool_pages: u32) -> Vec<DrainingHeapCandidate> {
        self.draining_compaction_candidates_with_policy(pool_pages, CompactionThresholdPolicy::DEFAULT)
    }

    /// Take `count` tiles strictly from denser existing destination pools matching `policy` of
    /// class `evictable`, excluding `exclude_heap`, without ever allocating a new heap or touching
    /// `>= 75%` draining/empty heaps. Rolls back completely if fewer than `count` tiles exist.
    pub(super) fn take_from_denser_pools_with_policy(
        &mut self,
        count: usize,
        evictable: bool,
        exclude_heap: usize,
        src_free: Option<usize>,
        pool_pages: u32,
        policy: CompactionThresholdPolicy,
    ) -> Option<Vec<Tile>> {
        if count == 0 {
            return Some(Vec::new());
        }
        if self.denser_free_tiles_for_class_with_policy(
            evictable,
            exclude_heap,
            src_free,
            pool_pages,
            policy,
        ) < count
        {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let rem = count - out.len();
            let mut best_fit: Option<(usize, usize)> = None;
            let mut fullest: Option<(usize, usize)> = None;
            for (h, tiles) in self.free_by_heap.iter().enumerate() {
                if h == exclude_heap
                    || !self.live.get(h).copied().unwrap_or(false)
                    || self.heap_evictable.get(h).copied().unwrap_or(false) != evictable
                    || self.heap_draining_locked.get(h).copied().unwrap_or(false)
                {
                    continue;
                }
                let len = tiles.len();
                let cap = self.heap_cap(h, pool_pages);
                if !policy.dest_accepts_heap(h, len, cap, exclude_heap, src_free) {
                    continue;
                }
                if len >= rem && best_fit.is_none_or(|(bh, blen)| len < blen || (len == blen && h < bh)) {
                    best_fit = Some((h, len));
                }
                if fullest.is_none_or(|(fh, flen)| len < flen || (len == flen && h < fh)) {
                    fullest = Some((h, len));
                }
            }
            let Some((h, _)) = best_fit.or(fullest) else {
                self.return_tiles(&out);
                return None;
            };
            if self.dirty_sort[h] {
                self.free_by_heap[h].sort_unstable_by(|a, b| b.cmp(a));
                self.dirty_sort[h] = false;
            }
            let take = rem.min(self.free_by_heap[h].len());
            for _ in 0..take {
                let t = self.free_by_heap[h].pop().unwrap();
                out.push((h as u32, t));
            }
            #[cfg(test)]
            if take > 0 {
                POOL_REUSED_TILES_FOR_TEST.fetch_add(take as u64, std::sync::atomic::Ordering::Relaxed);
            }
            self.free_total -= take;
        }
        Some(out)
    }

    /// Take `count` tiles strictly from denser existing pools (`0 < free < 75%` of heap capacity)
    /// of class `evictable`, excluding `exclude_heap`, without ever allocating a new heap or
    /// touching draining/empty heaps. Rolls back completely if fewer than `count` tiles exist.
    #[cfg(test)]
    pub(super) fn take_from_denser_pools(
        &mut self,
        count: usize,
        evictable: bool,
        exclude_heap: usize,
        pool_pages: u32,
    ) -> Option<Vec<Tile>> {
        self.take_from_denser_pools_with_policy(
            count,
            evictable,
            exclude_heap,
            None,
            pool_pages,
            CompactionThresholdPolicy::DEFAULT,
        )
    }

    /// Free tiles currently available in live evictable (sampled-texture) pool heaps.
    #[cfg(test)]
    pub(super) fn evictable_free_tiles(&self) -> usize {
        self.free_tiles_for_class(true)
    }

    pub(super) fn return_tiles(&mut self, tiles: &[Tile]) {
        for &tile in tiles {
            if self.quarantined.contains(&tile) {
                continue;
            }
            let (h, t) = tile;
            let idx = h as usize;
            if idx < self.free_by_heap.len() && self.live[idx] {
                self.free_by_heap[idx].push(t);
                self.dirty_sort[idx] = true;
                self.free_total += 1;
            }
        }
    }

    /// Steady-state maximum fuller heaps combined by `pick_heap_for_pool` before touching a
    /// draining (`>= 3/4` free) or empty sealable heap.
    pub(super) const STEADY_PACK_HEAPS: usize = 4;
    /// Under local/hard VRAM pressure, combine up to 16 fuller heaps (or all fuller heaps covering
    /// `rem` when `UCL_VRAM_COMPACT=1`) so draining and empty heaps stay untouched and seal back to
    /// the OS instead of staying fragmented across hundreds of pools.
    pub(super) const PRESSURE_PACK_HEAPS: usize = 16;

    /// Pick a pool heap in the requested allocation class to take up to `rem` tiles from (legacy
    /// single-heap best-fit + compact-fallback helper preserved for direct unit tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn pick_heap(&self, rem: usize, preferred: Option<u32>, evictable: bool) -> Option<usize> {
        if self.free_total == 0 {
            return None;
        }
        if let Some(p) = preferred
            .map(|h| h as usize)
            .filter(|&h| {
                h < self.free_by_heap.len()
                    && self.live.get(h).copied() == Some(true)
                    && self.heap_evictable.get(h).copied() == Some(evictable)
                    && !self.heap_draining_locked.get(h).copied().unwrap_or(false)
            })
        {
            if self.free_by_heap[p].len() >= rem {
                return Some(p);
            }
        }
        let mut best_fit: Option<(usize, usize)> = None;
        let mut compact_fallback: Option<(usize, usize)> = None;
        for (h, tiles) in self.free_by_heap.iter().enumerate() {
            if self.live.get(h).copied() != Some(true)
                || self.heap_evictable.get(h).copied() != Some(evictable)
                || self.heap_draining_locked.get(h).copied().unwrap_or(false)
            {
                continue;
            }
            let len = tiles.len();
            if len == 0 {
                continue;
            }
            if len >= rem {
                if best_fit.is_none_or(|(_, blen)| len < blen) {
                    best_fit = Some((h, len));
                }
            } else if compact_fallback.is_none_or(|(_, flen)| len < flen) {
                compact_fallback = Some((h, len));
            }
        }
        best_fit.or(compact_fallback).map(|(h, _)| h)
    }

    /// Pool-aware heap picker that prevents medium/large allocations from contaminating nearly-empty
    /// draining heaps (`>= 3/4` free) or completely-empty sealable heaps (`pool_pages` free) when
    /// fuller heaps can pack the request within `max_pack_heaps` chunks:
    ///
    /// Note on live tile evacuation (`CopyTiles` + `UpdateTileMappings` compaction): deliberately
    /// NOT performed on background workers because:
    /// 1. `vram::before_execute` drops `PAGES` before calling native `ExecuteCommandLists`, so a
    ///    concurrent title submit can read live reserved tiles while `pages.queue` runs
    ///    `CopyTiles` + `UpdateTileMappings` unless every title queue's submit lease is held across
    ///    GPU work/waits (stalling frames and inverting lock order).
    /// 2. `Pages` does not own per-subresource D3D12 resource states (explicit
    ///    `PIXEL_SHADER_RESOURCE` does not decay to `COMMON`), so transitioning live title
    ///    resources into `COPY_SOURCE`/`COPY_DEST` on `pages.queue` violates D3D12 barrier rules,
    ///    and raw `CopyBufferRegion` placed-buffer aliasing corrupts hardware swizzle/DCC metadata.
    /// Instead, packing new allocations tightly into fuller heaps while leaving draining and empty
    /// heaps untouched lets natural texture lifetimes drain and seal heaps with zero GPU hazards.
    ///
    /// Selection tiers (all restricted to live heaps matching `evictable` with `len > 0`):
    /// 0. `preferred` if `rem <= len < pool_pages`, except when up to two fuller heaps can
    ///    protect a draining preferred heap at the start of a pressure allocation;
    /// 1. Best-fit among non-draining fuller heaps (`rem <= len < drain_threshold`, smallest `len`,
    ///    lowest `h`);
    /// 2. Bounded multi-heap pack into non-draining fuller heaps (`0 < len < drain_threshold`):
    ///    if the top `max_pack_heaps` largest non-draining heaps sum to `>= rem`, pick the largest
    ///    such heap (tie-break lowest `h`), topping fuller heaps to 100% full without touching any
    ///    draining (`>= 3/4` free) or completely-empty sealable heap;
    /// 3. Best-fit among non-empty draining heaps (`rem <= len < pool_pages`, smallest `len`,
    ///    lowest `h`, leaving the emptiest draining heaps and completely-empty heaps untouched);
    /// 4. If all non-empty partial heaps (`0 < len < pool_pages`) together hold `>= rem` free
    ///    tiles, pick the non-empty partial heap with the fewest free tiles (lowest `h`), keeping
    ///    completely-empty (`len == pool_pages`) heaps untouched so they seal;
    /// 5. Otherwise, if a completely-empty heap (`len == pool_pages`) fits `rem <= pool_pages`,
    ///    reuse the lowest-index empty heap in one contiguous chunk;
    /// 6. Otherwise compact fallback: fewest free tiles among all live non-empty class heaps.
    #[cfg(test)]
    pub(super) fn pick_heap_for_pool(
        &self,
        rem: usize,
        preferred: Option<u32>,
        evictable: bool,
        pool_pages: u32,
        max_pack_heaps: usize,
    ) -> Option<usize> {
        let pack_all_fuller = max_pack_heaps >= Self::PRESSURE_PACK_HEAPS && super::compact_enabled();
        let prefer_single_heap =
            vram_pool_compact_enabled() && rem > 0 && pool_pages > 0 && rem <= pool_pages as usize;
        self.pick_heap_for_pool_with_pack_all(
            rem,
            preferred,
            evictable,
            pool_pages,
            max_pack_heaps,
            pack_all_fuller,
            prefer_single_heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_heap_for_pool_with_pack_all(
        &self,
        rem: usize,
        preferred: Option<u32>,
        evictable: bool,
        pool_pages: u32,
        max_pack_heaps: usize,
        pack_all_fuller: bool,
        prefer_single_heap: bool,
    ) -> Option<usize> {
        if self.free_total == 0 {
            return None;
        }
        let full_heap = pool_pages as usize;
        let drain_threshold = if full_heap >= 4 { (full_heap * 3) / 4 } else { full_heap };
        let mut draining_preferred = None;

        if let Some(p) = preferred
            .map(|h| h as usize)
            .filter(|&h| {
                h < self.free_by_heap.len()
                    && self.live.get(h).copied() == Some(true)
                    && self.heap_evictable.get(h).copied() == Some(evictable)
                    && !self.heap_draining_locked.get(h).copied().unwrap_or(false)
            })
        {
            let p_cap = self.heap_cap(p, pool_pages);
            let p_drain = if p_cap >= 4 { (p_cap * 3) / 4 } else { p_cap };
            let len = self.free_by_heap[p].len();
            if len >= rem && (p_cap == 0 || len < p_cap) {
                if max_pack_heaps < Self::PRESSURE_PACK_HEAPS || len < p_drain {
                    return Some(p);
                }
                draining_preferred = Some(p);
            }
        }

        let mut best_fuller: Option<(usize, usize)> = None;
        let mut largest_fuller: Option<(usize, usize)> = None;
        let mut best_draining: Option<(usize, usize)> = None;
        let mut fewest_partial: Option<(usize, usize)> = None;
        let mut first_empty: Option<usize> = None;
        let mut compact_any: Option<(usize, usize)> = None;
        let mut fuller_free_sum = 0usize;
        let mut partial_free_sum = 0usize;
        // Track the top `max_pack_heaps` largest non-draining heaps (`0 < len < drain_threshold`)
        // using a small stack/inline buffer (no heap allocation on hot path for <= 16).
        const MAX_TRACKED_PACK: usize = 16;
        let pack_cap = max_pack_heaps.min(MAX_TRACKED_PACK);
        let mut top_fuller: [(usize, usize); MAX_TRACKED_PACK] = [(0, 0); MAX_TRACKED_PACK];
        let mut top_fuller_len = 0usize;

        for (h, tiles) in self.free_by_heap.iter().enumerate() {
            if self.live.get(h).copied() != Some(true)
                || self.heap_evictable.get(h).copied() != Some(evictable)
                || self.heap_draining_locked.get(h).copied().unwrap_or(false)
            {
                continue;
            }
            let len = tiles.len();
            if len == 0 {
                continue;
            }
            let h_cap = self.heap_cap(h, pool_pages);
            let h_drain = if h_cap >= 4 { (h_cap * 3) / 4 } else { h_cap };
            if compact_any.is_none_or(|(_, flen)| len < flen) {
                compact_any = Some((h, len));
            }
            if h_cap > 0 && len >= h_cap {
                if first_empty.is_none() && rem <= h_cap {
                    first_empty = Some(h);
                }
                continue;
            }
            partial_free_sum = partial_free_sum.saturating_add(len);
            if fewest_partial.is_none_or(|(_, flen)| len < flen) {
                fewest_partial = Some((h, len));
            }
            if len < h_drain {
                fuller_free_sum = fuller_free_sum.saturating_add(len);
                if largest_fuller.is_none_or(|(bh, blen)| len > blen || (len == blen && h < bh)) {
                    largest_fuller = Some((h, len));
                }
                if len >= rem {
                    if best_fuller.is_none_or(|(_, blen)| len < blen) {
                        best_fuller = Some((h, len));
                    }
                } else if pack_cap > 0 {
                    // Maintain `top_fuller[..top_fuller_len]` sorted descending by `len`,
                    // tie-breaking by lowest `h`.
                    let mut pos = top_fuller_len;
                    while pos > 0
                        && (len > top_fuller[pos - 1].1
                            || (len == top_fuller[pos - 1].1 && h < top_fuller[pos - 1].0))
                    {
                        if pos < pack_cap {
                            top_fuller[pos] = top_fuller[pos - 1];
                        }
                        pos -= 1;
                    }
                    if pos < pack_cap {
                        top_fuller[pos] = (h, len);
                        if top_fuller_len < pack_cap {
                            top_fuller_len += 1;
                        }
                    }
                }
            } else if len >= rem && best_draining.is_none_or(|(_, blen)| len < blen) {
                best_draining = Some((h, len));
            }
        }

        // Tier 1: best-fit non-draining fuller heap (`rem <= len < drain_threshold`).
        if let Some((h, _)) = best_fuller {
            return Some(h);
        }
        // When `UCL_VRAM_POOL_COMPACT=1` is opted in and the request fits in a single heap
        // (`missing <= pool_pages`), prefer any single fitting heap (preferred -> best-fit draining
        // -> empty) before splitting the batch across multiple heaps so `Levels` mip groups remain
        // pure-single-heap and eligible for `group_is_pure_single_heap` during draining compaction.
        if prefer_single_heap {
            if let Some(h) = draining_preferred {
                return Some(h);
            }
            if let Some((h, _)) = best_draining {
                return Some(h);
            }
            if let Some(h) = first_empty {
                return Some(h);
            }
        }
        // Under pressure allow at most one extra chunk to protect an almost empty
        // preferred heap. Only reuse cooled tiles of the same class. No live remaps.
        if let Some(h) = draining_preferred {
            if top_fuller_len >= 2 && top_fuller[0].1.saturating_add(top_fuller[1].1) >= rem {
                return Some(top_fuller[0].0);
            }
            return Some(h);
        }
        // Tier 2: pack across <= `max_pack_heaps` non-draining fuller heaps if they cover `rem`
        // (or across all non-draining fuller heaps when pressure compaction is active so scattered
        // holes drain before touching nearly-empty `>= 3/4` free draining heaps).
        if pack_all_fuller && fuller_free_sum >= rem {
            if let Some((h, _)) = largest_fuller {
                return Some(h);
            }
        }
        if top_fuller_len > 0 {
            let fuller_sum: usize = top_fuller[..top_fuller_len]
                .iter()
                .fold(0usize, |acc, &(_, l)| acc.saturating_add(l));
            if fuller_sum >= rem {
                return Some(top_fuller[0].0);
            }
        }
        // Tier 3: best-fit non-empty draining heap (`rem <= len < pool_pages`).
        if let Some((h, _)) = best_draining {
            return Some(h);
        }
        // Tier 4: pack partial heaps (`0 < len < pool_pages`) if they together cover `rem`,
        // leaving completely-empty heaps untouched so they seal cleanly.
        if partial_free_sum >= rem {
            if let Some((h, _)) = fewest_partial {
                return Some(h);
            }
        }
        let _ = (full_heap, drain_threshold);
        // Tier 5: reuse one completely-empty heap in a single contiguous chunk when `rem` fits.
        if let Some(h) = first_empty {
            return Some(h);
        }
        // Tier 6: compact fallback across any live non-empty class heap.
        compact_any.map(|(h, _)| h)
    }

    /// Allocate `count` tiles in one allocation class, preferring a single fuller heap and
    /// ascending contiguous offsets while keeping draining and empty heaps uncontaminated so they
    /// can seal. `make_heap` allocates a new backing pool heap when the class has no free tiles.
    /// On failure, any tiles already taken are returned untouched.
    pub(super) fn take_batch(
        &mut self,
        count: usize,
        preferred: Option<u32>,
        evictable: bool,
        now: std::time::Instant,
        pool_pages: u32,
        make_heap: impl FnMut() -> Option<u32>,
    ) -> Option<Vec<Tile>> {
        let max_pack_heaps =
            if local_budget::local_over_budget_active()
                || local_budget::hard_reclaim_active()
                || (super::compact_enabled() && local_budget::local_pressure_active())
                || super::super::governor::level() >= super::super::governor::Level::Soft
            {
                Self::PRESSURE_PACK_HEAPS
            } else {
                Self::STEADY_PACK_HEAPS
            };
        self.take_batch_with_pack_limit(count, preferred, evictable, now, pool_pages, max_pack_heaps, make_heap)
    }

    pub(super) fn take_batch_with_pack_limit(
        &mut self,
        count: usize,
        preferred: Option<u32>,
        evictable: bool,
        now: std::time::Instant,
        pool_pages: u32,
        max_pack_heaps: usize,
        mut make_heap: impl FnMut() -> Option<u32>,
    ) -> Option<Vec<Tile>> {
        self.take_batch_with_policy(
            count,
            preferred,
            evictable,
            now,
            pool_pages,
            max_pack_heaps,
            PoolBudgetPolicy::Bypass,
            false,
            || make_heap().map(|slot| (slot, pool_pages, false)),
        )
    }

    /// Policy-aware batch allocator enforcing [`COARSE_RESERVE_TILES`]:
    /// - When `protect_coarse_reserve` is `true` and `policy == PoolBudgetPolicy::Normal`, tops up
    ///   `coarse_reserve[evictable]` to `effective_coarse_reserve_target()` before satisfying the
    ///   normal request so fine-mip bursts never consume the dedicated coarse-mip reserve.
    /// - When `policy == PoolBudgetPolicy::CoarseTailEmergency`, draws from normal free tiles first
    ///   (preserving locality), falls back to `coarse_reserve[evictable]` before allocating a new
    ///   heap, and refills `coarse_reserve[evictable]` from any spare tiles of a newly allocated
    ///   heap so subsequent fine-mip bursts cannot steal them.
    /// - On failure, rolls back every popped tile back to its exact origin (`free_by_heap` or
    ///   `coarse_reserve`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take_batch_with_policy(
        &mut self,
        count: usize,
        preferred: Option<u32>,
        evictable: bool,
        now: std::time::Instant,
        pool_pages: u32,
        max_pack_heaps: usize,
        policy: PoolBudgetPolicy,
        protect_coarse_reserve: bool,
        mut make_heap: impl FnMut() -> Option<(u32, u32, bool)>,
    ) -> Option<Vec<Tile>> {
        if count == 0 {
            return Some(Vec::new());
        }
        self.drain_cooling(now);
        let reserve_target = if protect_coarse_reserve {
            self.effective_coarse_reserve_target()
        } else {
            0
        };
        let cls = evictable as usize;
        if policy == PoolBudgetPolicy::Normal && reserve_target > 0 {
            self.refill_coarse_reserve(evictable, pool_pages, reserve_target);
        }
        let mut out_normal = Vec::with_capacity(count);
        let mut out_reserve = Vec::new();
        let pack_all_fuller = max_pack_heaps >= Self::PRESSURE_PACK_HEAPS && super::compact_enabled();
        let want_single_heap =
            vram_pool_compact_enabled() && pool_pages > 0 && count <= pool_pages as usize;
        let mut chunks_used = 0usize;
        let mut added_emergency_heap = false;
        while out_normal.len() + out_reserve.len() < count {
            let rem = count - (out_normal.len() + out_reserve.len());
            let pack_budget = max_pack_heaps.saturating_sub(chunks_used);
            // After deliberately bypassing a draining preferred heap do not prefer
            // it again for the tail of the same request.
            let hint = if chunks_used > 0 && max_pack_heaps >= Self::PRESSURE_PACK_HEAPS { None } else { preferred };
            let prefer_single_heap = want_single_heap && chunks_used == 0;
            if let Some(h) = self.pick_heap_for_pool_with_pack_all(
                rem,
                hint,
                evictable,
                pool_pages,
                pack_budget,
                pack_all_fuller,
                prefer_single_heap,
            ) {
                chunks_used = chunks_used.saturating_add(1);
                if self.dirty_sort[h] {
                    self.free_by_heap[h].sort_unstable_by(|a, b| b.cmp(a));
                    self.dirty_sort[h] = false;
                }
                let free = &mut self.free_by_heap[h];
                let take = rem.min(free.len());
                for _ in 0..take {
                    let t = free.pop().unwrap();
                    out_normal.push((h as u32, t));
                }
                #[cfg(test)]
                if take > 0 {
                    POOL_REUSED_TILES_FOR_TEST.fetch_add(take as u64, std::sync::atomic::Ordering::Relaxed);
                }
                self.free_total -= take;
                continue;
            }
            if policy == PoolBudgetPolicy::CoarseTailEmergency && !self.coarse_reserve[cls].is_empty() {
                while out_normal.len() + out_reserve.len() < count {
                    let Some(tile) = self.coarse_reserve[cls].pop() else { break };
                    let h = tile.0 as usize;
                    if h < self.live.len() && self.live[h] {
                        out_reserve.push(tile);
                    }
                }
                if out_normal.len() + out_reserve.len() >= count {
                    break;
                }
                continue;
            }
            let Some((new_h, new_pages, emergency)) = make_heap() else {
                self.return_tiles(&out_normal);
                self.coarse_reserve[cls].extend(out_reserve);
                return None;
            };
            self.add_heap_at_with_flags(new_h, new_pages, evictable, emergency);
            added_emergency_heap |= emergency;
            let h = new_h as usize;
            chunks_used = chunks_used.saturating_add(1);
            let free = &mut self.free_by_heap[h];
            let take = rem.min(free.len());
            for _ in 0..take {
                let t = free.pop().unwrap();
                out_normal.push((new_h, t));
            }
            self.free_total -= take;
        }
        if (policy == PoolBudgetPolicy::CoarseTailEmergency || added_emergency_heap) && reserve_target > 0 {
            self.refill_coarse_reserve(evictable, pool_pages, reserve_target);
        }
        out_normal.extend(out_reserve);
        Some(out_normal)
    }
}

pub(super) enum PoolHeapAlloc {
    Heap(ID3D12Heap),
    RefusedBudget,
    FailedOom,
}

pub(super) enum BindOutcome {
    Bound(Vec<usize>, Vec<(usize, usize)>),
    RefusedBudget,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PoolBudgetPolicy {
    /// Normal budget gate: refuse when over soft local ceiling or total OS residency ceiling.
    Normal,
    /// Emergency coarse-tail gate for a lazy-level texture with zero resident mips (`n <= 4` tiles):
    /// draws from [`COARSE_RESERVE_TILES`] first, then allows up to `COARSE_TAIL_RESERVE_MAX_BYTES`
    /// (32 MiB) over soft local ceiling, and finally up to [`COARSE_EMERGENCY_OVER_OS_CAP_BYTES`]
    /// (16 MiB, Layer 4C) over OS local budget while strictly respecting total OS residency.
    CoarseTailEmergency,
    /// Non-refusable (hot GPU-owned RT/DS/UAV target remap): wake reclaim if over ceiling, then
    /// proceed and account via `note_default_alloc`.
    Bypass,
}

enum PolicyHeapAlloc {
    Heap { heap: ID3D12Heap, pages: u32, emergency: bool },
    RefusedBudget,
    FailedOom,
}

/// Allocate one default pool heap for `Pages` under `policy`, applying Layer 4C's bounded 16 MiB
/// over-OS-local emergency quota strictly for `PoolBudgetPolicy::CoarseTailEmergency` when both
/// normal pools and `COARSE_RESERVE_TILES` are exhausted.
unsafe fn alloc_pool_heap_policy_sized(
    dev: &ID3D12Device,
    pool_pages: u32,
    policy: PoolBudgetPolicy,
) -> PolicyHeapAlloc {
    let allow_budget_refusal = policy != PoolBudgetPolicy::Bypass;
    #[cfg(test)]
    if allow_budget_refusal && TEST_FORCE_POOL_REFUSAL.with(|c| c.get()) {
        return PolicyHeapAlloc::RefusedBudget;
    }
    let alloc_bytes = pool_pages as u64 * PAGE as u64;
    let _level_budget = super::super::texture_cost::level_part(Part::LevelBudget);
    let reserve_res = match policy {
        PoolBudgetPolicy::CoarseTailEmergency => local_budget::reserve_coarse_tail(dev, alloc_bytes),
        PoolBudgetPolicy::Normal | PoolBudgetPolicy::Bypass => local_budget::reserve(dev, alloc_bytes),
    };
    drop(_level_budget);
    let mut heap_pages = pool_pages;
    let mut heap_bytes = alloc_bytes;
    let mut emergency_claimed = false;
    let reservation = match reserve_res {
        Ok(r) => Some(r),
        Err(refusal) => {
            if policy == PoolBudgetPolicy::CoarseTailEmergency
                && matches!(refusal.reason, local_budget::RefusalReason::Local { .. })
            {
                let emerg_pages = pool_pages.min(COARSE_EMERGENCY_HEAP_PAGES).max(1);
                let emerg_bytes = emerg_pages as u64 * PAGE as u64;
                let cap = resolved_coarse_emergency_cap_bytes();
                if COARSE_EMERGENCY_QUOTA.try_claim(emerg_bytes, cap) {
                    heap_pages = emerg_pages;
                    heap_bytes = emerg_bytes;
                    emergency_claimed = true;
                    None
                } else {
                    if let Some(log) = refusal.log_refusal {
                        let suppressed = if log.suppressed > 0 {
                            format!(", {} suppressed", log.suppressed)
                        } else {
                            String::new()
                        };
                        crate::xlog_warn!(
                            "D3D12.X: no video memory for more pages of title textures ({}; emergency cap {}/{} MiB exhausted; refusal #{}{suppressed})",
                            refusal.reason.describe(alloc_bytes),
                            COARSE_EMERGENCY_QUOTA.used_bytes() >> 20,
                            cap >> 20,
                            log.refusals,
                        );
                    }
                    return PolicyHeapAlloc::RefusedBudget;
                }
            } else if allow_budget_refusal {
                if let Some(log) = refusal.log_refusal {
                    let suppressed = if log.suppressed > 0 {
                        format!(", {} suppressed", log.suppressed)
                    } else {
                        String::new()
                    };
                    crate::xlog_warn!(
                        "D3D12.X: no video memory for more pages of title textures ({}; refusal #{}{suppressed})",
                        refusal.reason.describe(alloc_bytes),
                        log.refusals,
                    );
                }
                return PolicyHeapAlloc::RefusedBudget;
            } else {
                None
            }
        }
    };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_bytes,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        // every kind of texture (resource heap tier 2: the only flags for both)
        Flags: D3D12_HEAP_FLAG_NONE,
    };
    let _driver = part(Part::Driver);
    let mut heap: Option<ID3D12Heap> = None;
    if let Err(e) = super::super::title_textures::own_work(|| dev.CreateHeap(&desc, &mut heap)) {
        if emergency_claimed {
            COARSE_EMERGENCY_QUOTA.release(heap_bytes);
        }
        crate::xlog_warn!("D3D12.X: no video memory for more pages of title textures ({e})");
        return PolicyHeapAlloc::FailedOom;
    }
    match heap {
        Some(h) => {
            match reservation {
                Some(r) => r.commit(heap_bytes),
                None => local_budget::note_default_alloc(dev, heap_bytes),
            }
            if emergency_claimed {
                let (_, allocs, _) = COARSE_EMERGENCY_QUOTA.snapshot();
                if allocs <= 8 || allocs.is_power_of_two() {
                    crate::xlog_info!(
                        "D3D12.X: coarse-tail emergency heap #{allocs}: allocated {} MiB ({heap_pages} tiles; emergency used {}/{} MiB)",
                        heap_bytes >> 20,
                        COARSE_EMERGENCY_QUOTA.used_bytes() >> 20,
                        resolved_coarse_emergency_cap_bytes() >> 20,
                    );
                }
            }
            PolicyHeapAlloc::Heap { heap: h, pages: heap_pages, emergency: emergency_claimed }
        }
        None => {
            if emergency_claimed {
                COARSE_EMERGENCY_QUOTA.release(heap_bytes);
            }
            PolicyHeapAlloc::FailedOom
        }
    }
}

/// Allocate one default pool heap of `pool_pages` 64 KiB tiles for `Pages`.
pub(super) unsafe fn alloc_pool_heap_with_policy(
    dev: &ID3D12Device,
    pool_pages: u32,
    policy: PoolBudgetPolicy,
) -> PoolHeapAlloc {
    match alloc_pool_heap_policy_sized(dev, pool_pages, policy) {
        PolicyHeapAlloc::Heap { heap, .. } => PoolHeapAlloc::Heap(heap),
        PolicyHeapAlloc::RefusedBudget => PoolHeapAlloc::RefusedBudget,
        PolicyHeapAlloc::FailedOom => PoolHeapAlloc::FailedOom,
    }
}

/// Allocate one default pool heap of `pool_pages` 64 KiB tiles for `Pages` (budget-refusable).
pub(super) unsafe fn alloc_pool_heap(dev: &ID3D12Device, pool_pages: u32) -> PoolHeapAlloc {
    alloc_pool_heap_with_policy(dev, pool_pages, PoolBudgetPolicy::Normal)
}

/// Backing 64 MiB default heaps for `Pages`, supporting slot reuse when completely empty heaps
/// are reclaimed back to local VRAM. `len()` reports the count of live heaps.
pub(super) struct PoolHeaps {
    pub(super) slots: Vec<Option<ID3D12Heap>>,
    pub(super) free_slots: Vec<u32>,
    pub(super) live: usize,
}

impl PoolHeaps {
    pub(super) fn new() -> Self {
        Self { slots: Vec::new(), free_slots: Vec::new(), live: 0 }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.live
    }

    pub(super) fn push_heap(&mut self, heap: ID3D12Heap) -> u32 {
        self.live += 1;
        if let Some(idx) = self.free_slots.pop() {
            debug_assert!(self.slots[idx as usize].is_none());
            self.slots[idx as usize] = Some(heap);
            idx
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(Some(heap));
            idx
        }
    }

    fn take_heap(&mut self, idx: u32) -> Option<ID3D12Heap> {
        let h = self.slots.get_mut(idx as usize)?.take()?;
        self.live -= 1;
        self.free_slots.push(idx);
        Some(h)
    }

    /// The live heap at `idx` (None: reclaimed or never made).
    pub(super) fn get(&self, idx: usize) -> Option<&ID3D12Heap> {
        self.slots.get(idx).and_then(Option::as_ref)
    }
}

impl std::ops::Index<usize> for PoolHeaps {
    type Output = ID3D12Heap;
    fn index(&self, idx: usize) -> &Self::Output {
        self.slots[idx].as_ref().expect("live VRAM pool heap")
    }
}

pub(super) fn keep_spare_pools() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("UCL_VRAM_KEEP_SPARE_POOLS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1)
    })
}

/// A superseded texture whose NULL mapping is held until work submitted before it has finished.
pub(super) struct HeldUnmap {
    pub(super) res: ID3D12Resource,
    pub(super) total: u32,
    pub(super) used: Vec<usize>,
    pub(super) used_extra: Vec<(usize, usize)>,
    pub(super) level_tiles: Vec<(Vec<usize>, Vec<(usize, usize)>)>,
    /// Completion marks for every relevant title or upload queue.
    pub(super) marks: Vec<(ID3D12Fence, u64)>,
    /// Its pages cool at once (`unmap_superseded`), or stay for `IDLE` with what they hold
    /// (`unmap_superseded_target`).
    pub(super) immediate_cool: bool,
    /// When this unmap was first held back by an active or in-flight upload (`#4116`).
    pub(super) put_off_since: Option<std::time::Instant>,
}

/// Total `HeldUnmap` entries across all devices' `Pages::held_unmaps`. Keeps
/// `held_unmap_completions` lock-free when no superseded textures are awaiting fence completion.
pub(super) static HELD_UNMAPS_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(super) fn held_unmaps_count_for_test() -> usize {
    HELD_UNMAPS_COUNT.load(std::sync::atomic::Ordering::Acquire)
}

/// Monotonic generation bumped whenever `Pages` creation, a tile mapping/unmapping (`pages.value`),
/// a physical-page remap (`REMAP_SEQ`), a queued `HeldUnmap`, or a `mapped_dirty` insertion
/// introduces work that a queue must observe via `before_execute` before uploading into placed
/// textures. Starts at 1 so `0` means unsynchronized.
static SUBMIT_WORK_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

// Number of live `Pages` instances whose post-swap compaction `pages.fence` `Signal` (or
// active-queue `Wait` + drain) failed and have not yet completed verified `Signal` + `Wait` or
// synchronous GPU-drain recovery. Shared with `real.rs` so while non-zero:
// - `current_submit_work_gen()` returns `0` (disabling `before_execute_for_upload`'s fast path);
// - `real.rs` runs `verify_pages_ordered_for_submit_raw` strictly inside `queue_submit::with(q)`
//   before native `ExecuteCommandLists` and fails closed if this device remains unordered.
use super::super::real::VRAM_COMPACTION_SYNC_UNORDERED_COUNT as COMPACTION_SYNC_UNORDERED_COUNT;

// Production submission handoff gate shared with `real.rs::q_execute_command_lists`, coordinating
// draining-pool compaction against in-flight consumers between preparation and final
// `ExecuteCommandLists`.
pub(super) use super::super::real::CompactionHandoffGate;
use super::super::real::VRAM_COMPACTION_HANDOFF_GATE as COMPACTION_HANDOFF_GATE;

#[inline]
pub(super) fn bump_submit_work_gen() {
    SUBMIT_WORK_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

#[inline]
pub(super) fn current_submit_work_gen() -> u64 {
    if COMPACTION_SYNC_UNORDERED_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0 {
        return 0;
    }
    SUBMIT_WORK_GEN.load(std::sync::atomic::Ordering::Acquire)
}

/// Thin `Vec<T>` wrapper for `Pages::held_unmaps` that keeps `HELD_UNMAPS_COUNT` strictly in sync
/// across every push, removal, clear, and drop, and bumps `SUBMIT_WORK_GEN` on every push so
/// `before_execute_for_upload`'s fast path cannot skip flushing newly queued held unmaps.
pub(super) struct HeldUnmapList<T = HeldUnmap>(Vec<T>);

impl<T> HeldUnmapList<T> {
    pub(super) fn new() -> Self {
        Self(Vec::new())
    }

    pub(super) fn push(&mut self, item: T) {
        self.0.push(item);
        HELD_UNMAPS_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
        bump_submit_work_gen();
    }

    pub(super) fn swap_remove(&mut self, index: usize) -> T {
        let item = self.0.swap_remove(index);
        HELD_UNMAPS_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Release);
        item
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        let n = self.0.len();
        if n > 0 {
            self.0.clear();
            HELD_UNMAPS_COUNT.fetch_sub(n, std::sync::atomic::Ordering::Release);
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn iter(&self) -> std::slice::Iter<'_, T> {
        self.0.iter()
    }

    #[cfg(test)]
    pub(super) fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.0.iter_mut()
    }
}

impl<T> Drop for HeldUnmapList<T> {
    fn drop(&mut self) {
        let n = self.0.len();
        if n > 0 {
            HELD_UNMAPS_COUNT.fetch_sub(n, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Thin `HashSet<usize>` wrapper for `Pages::mapped_dirty` that bumps `SUBMIT_WORK_GEN` on every
/// insertion so `before_execute_for_upload`'s generation fast path can never skip retrying a
/// newly dirtied target (including when cancelling a `phys_dirty` `HeldUnmap`).
pub(super) struct MappedDirtySet(HashSet<usize>);

impl MappedDirtySet {
    pub(super) fn new() -> Self {
        Self(HashSet::new())
    }

    pub(super) fn insert(&mut self, key: usize) -> bool {
        let inserted = self.0.insert(key);
        bump_submit_work_gen();
        inserted
    }

    pub(super) fn remove(&mut self, key: &usize) -> bool {
        self.0.remove(key)
    }

    pub(super) fn contains(&self, key: &usize) -> bool {
        self.0.contains(key)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn iter(&self) -> std::collections::hash_set::Iter<'_, usize> {
        self.0.iter()
    }
}

impl<'a> IntoIterator for &'a MappedDirtySet {
    type Item = &'a usize;
    type IntoIter = std::collections::hash_set::Iter<'a, usize>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

pub(super) fn all_marks_complete<F>(marks: &[(F, u64)], mut completed: impl FnMut(&F) -> u64) -> bool {
    marks.iter().all(|(fence, value)| completed(fence) >= *value)
}

/// The title's pages of video memory for tiled textures (see the module's comment).
pub(super) struct Pages {
    pub(super) queue: ID3D12CommandQueue,
    /// signalled after each mapping; title queues wait for it before their next work
    pub(super) fence: ID3D12Fence,
    pub(super) value: u64,
    /// D3D12_TILED_RESOURCES_TIER supported by this device (`>= 1`)
    pub(super) tiled_tier: i32,
    /// Contiguous pre-zeroed heap (`(heap, tile_count)`, up to 4 MiB = 64 tiles) shared by
    /// unpopulated mip levels of read-only sampled textures on Tier-1 hosts that require explicit
    /// zero-tile binding (`!tier1_null_tiles_safe()`). `None` when unbound `NULL` ranges already
    /// map to a driver-managed 2 MiB zero block (preserving 2 MiB superpages).
    pub(super) zero_heap: Option<(ID3D12Heap, u32)>,
    /// True when Tier-1 lazy read-only sampled textures are enabled (either via intact NULL/zero-block
    /// superpages or via an explicit `zero_heap`).
    pub(super) tier1_lazy_enabled: bool,
    /// Shared pre-zeroed `DEFAULT` heap `(heap, bytes)` used to host 4x4 placed placeholder
    /// textures under `UCL_VRAM_DEFERRED_LAZY=1` (reuses `zero_heap` when present, else allocates
    /// a single 1 MiB..64 KiB zeroed heap once per device).
    pub(super) placeholder_heap: Option<(ID3D12Heap, u64)>,
    /// Cached `GetResourceAllocationInfo` byte sizes for 4x4 deferred placeholders keyed by
    /// `(DXGI_FORMAT, array_size)`.
    pub(super) placeholder_size_cache: std::collections::HashMap<(i32, u32, u32, u16), u64>,
    /// pages (64 KiB each) per backing pool heap
    pub(super) pool_pages: u32,
    /// idle/cooling target-pool slack cap (`UCL_TARGET_SLACK_CAP_MB`, bytes; `0` = unbounded)
    pub(super) target_slack_cap_bytes: usize,
    /// minimum sampled-texture bytes to use reserved pages unless aliasing an existing page
    pub(super) sampled_min_bytes: u64,
    /// per-device timestamp of the last periodic reclaim check
    pub(super) last_reclaim: std::time::Instant,
    /// pool heaps by `Tile` index (a reclaimed one's slot is empty, as `TilePool::live` has it)
    pub(super) pools: PoolHeaps,
    pub(super) pool: TilePool,
    /// title page address → its video memory
    pub(super) pages: std::collections::HashMap<usize, Page>,
    /// page keys in `pages` currently backed for a GPU-owned target (RT/DS/UAV): sampled textures
    /// aliasing these pages must bind eagerly rather than staying on lazy zero tiles.
    pub(super) gpu_pages: HashSet<usize>,
    /// extra / sub-64 KiB tiles keyed by `(va, tile_index)` so repeated placements at the same
    /// address share them without aliasing unrelated addresses
    pub(super) extra_pages: std::collections::HashMap<(usize, usize), Page>,
    /// pages of both maps whose last user went, oldest first, with when (`sweep_idle`)
    pub(super) idle: std::collections::VecDeque<(PageKey, std::time::Instant)>,
    /// resource → its mapping metadata and currently held pages / extra keys
    pub(super) targets: std::collections::HashMap<usize, Target>,
    /// 64 MiB VA bucket (`addr >> TARGET_VA_BUCKET_SHIFT`) -> target keys overlapping that bucket
    /// (for both `va` and `raw_va` spans) so `collect_remap_candidates` visits O(bucket) targets
    /// instead of scanning all 13k+ live targets on every physical remap.
    pub(super) target_va_buckets: std::collections::HashMap<usize, Vec<usize>>,
    /// resource → physical-aliasing metadata (`raw_va`, `placement_key`, `adopted`, `phys_dirty`)
    pub(super) alias_meta: std::collections::HashMap<usize, TargetAliasMeta>,
    /// mapped targets whose physical-remap rebind failed (e.g. budget refusal) and must be retried
    pub(super) mapped_dirty: MappedDirtySet,
    /// `local_budget::reclaim_open_epoch()` at which `mapped_dirty` last encountered a budget
    /// refusal; retries pause until a reclaim opens headroom (`cur_epoch != retry_epoch`),
    /// local headroom returns, or the bounded retry cooldown expires.
    pub(super) mapped_dirty_retry_epoch: Option<u64>,
    /// Timestamp when `mapped_dirty_retry_epoch` was latched (`None` before any pause).
    pub(super) mapped_dirty_retry_at: Option<std::time::Instant>,
    /// Whether local VRAM exceeded ceiling (`local_over_budget_active || hard_reclaim_active`)
    /// when `mapped_dirty_retry_epoch` was latched.
    pub(super) mapped_dirty_retry_was_over_ceiling: bool,
    /// last `REMAP_SEQ` processed for this device
    pub(super) last_remap_seq: u64,
    /// queue → the fence value it last waited for
    pub(super) waited: std::collections::HashMap<usize, u64>,
    /// Superseded mappings waiting for all pre-existing queue work to finish.
    pub(super) held_unmaps: HeldUnmapList,
    /// cached `reservable()` answers for `(DXGI_FORMAT, SampleCount)` on this device
    pub(super) reservable_cache: std::collections::HashMap<(i32, u32), bool>,
    /// idle reserved sampled textures kept for reuse by `(desc, state)` (#1268)
    pub(super) reserved_pool: ReservedPool,
    /// retired reserved textures held until the tile-mapping queue passes their unmap fence mark
    pub(super) pending_recycles: std::collections::VecDeque<PendingRecycle>,
    /// reusable scratch buffers for `map()`
    pub(super) scratch_heaps: Vec<u32>,
    pub(super) scratch_flags: Vec<D3D12_TILE_RANGE_FLAGS>,
    pub(super) scratch_offsets: Vec<u32>,
    pub(super) scratch_counts: Vec<u32>,
    /// Newly created pool heaps awaiting unlocked `SetResidencyPriority` after `PAGES` unlocks
    /// (`UCL_RESIDENCY_PRIORITY=1`).
    pub(super) pending_priorities: Vec<(ID3D12Heap, super::super::residency_priority::ResidencyTier)>,
}

// D3D12 objects are free-threaded
unsafe impl Send for Pages {}

/// device raw pointer → its pages (None inside: tiled resources unsupported or disabled on this device)
pub(super) static PAGES: Mutex<std::collections::BTreeMap<usize, Option<Pages>>> = Mutex::new(std::collections::BTreeMap::new());

/// `DEFERRED`, as `lock_pages`.
pub(super) fn lock_deferred() -> std::sync::MutexGuard<'static, Option<HashMap<usize, DeferredEntry>>> {
    within(Part::OtherWait, || DEFERRED.lock().unwrap())
}

/// `PAGES`, its wait counted (`texture_cost`): for what a title's texture needs of it.
pub(super) fn lock_pages() -> std::sync::MutexGuard<'static, std::collections::BTreeMap<usize, Option<Pages>>> {
    within(Part::PagesWait, || PAGES.lock().unwrap())
}

/// Preferred tile counts for the Tier-1 shared contiguous zero heap (4 MiB down to 64 KiB).
/// A 4 MiB (64-tile) heap covers up to a 2048x2048 BC7 mip 0 in a single contiguous range so
/// vkd3d-proton emits whole-subresource binds and the kernel coalesces adjacent tile mappings.
const ZERO_HEAP_TILES_CHOICES: [u32; 4] = [64, 32, 16, 1];
/// Preferred tile counts for the shared deferred-lazy placeholder zero heap (1 MiB down to 64 KiB).
const PLACEHOLDER_HEAP_TILES_CHOICES: [u32; 3] = [16, 4, 1];
/// Transient staging upload buffer cap used once at device init to clear the zero heap.
const ZERO_UPLOAD_BYTES: usize = 1 << 20;

/// Populate `flags`, `offsets`, and `counts` for mapping `n` unpopulated tiles onto a shared zero
/// heap containing `zero_tiles` contiguous zeroed 64 KiB tiles. When `zero_tiles > 1`, emits
/// contiguous `D3D12_TILE_RANGE_FLAG_NONE` chunks (offset 0, count <= `zero_tiles`) so the Vulkan
/// layer and kernel can coalesce each chunk into one VM map entry; when `zero_tiles <= 1`, falls
/// back to a single `REUSE_SINGLE_TILE` range.
pub(super) fn fill_zero_tile_ranges(
    n: u32,
    zero_tiles: u32,
    flags: &mut Vec<D3D12_TILE_RANGE_FLAGS>,
    offsets: &mut Vec<u32>,
    counts: &mut Vec<u32>,
) {
    flags.clear();
    offsets.clear();
    counts.clear();
    if n == 0 {
        return;
    }
    if zero_tiles <= 1 {
        flags.push(D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE);
        offsets.push(0);
        counts.push(n);
        return;
    }
    let mut rem = n;
    while rem > 0 {
        let take = rem.min(zero_tiles);
        flags.push(D3D12_TILE_RANGE_FLAG_NONE);
        offsets.push(0);
        counts.push(take);
        rem -= take;
    }
}

/// Allocate a contiguous default heap from `choices` (in 64 KiB tiles, falling back gracefully to
/// smaller sizes) and explicitly zero it on the GPU.
unsafe fn alloc_zero_tile_heap_with(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: &mut u64,
    choices: &[u32],
) -> Option<(ID3D12Heap, u32)> {
    if !tier2(dev) {
        return None;
    }
    let mut chosen: Option<(ID3D12Heap, u32)> = None;
    for &tiles in choices {
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: tiles as u64 * PAGE as u64,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut heap: Option<ID3D12Heap> = None;
        if super::super::title_textures::own_work(|| dev.CreateHeap(&heap_desc, &mut heap)).is_ok() {
            if let Some(h) = heap {
                chosen = Some((h, tiles));
                break;
            }
        }
    }
    let (heap, tiles) = chosen?;
    let total_bytes = tiles as u64 * PAGE as u64;
    let upload_bytes = (total_bytes as usize).min(ZERO_UPLOAD_BYTES);
    let dst_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total_bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut dst: Option<ID3D12Resource> = None;
    super::super::title_textures::own_work(|| {
        dev.CreatePlacedResource(&heap, 0, &dst_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut dst)
    })
    .ok()?;
    let dst = dst?;
    let src_desc = D3D12_RESOURCE_DESC { Width: upload_bytes as u64, ..dst_desc };
    let mut src: Option<ID3D12Resource> = None;
    super::super::title_textures::own_work(|| {
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &src_desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut src,
        )
    })
    .ok()?;
    let src = src?;
    let mut mapped: *mut c_void = std::ptr::null_mut();
    src.Map(0, None, Some(&mut mapped)).ok()?;
    std::ptr::write_bytes(mapped as *mut u8, 0, upload_bytes);
    src.Unmap(0, None);
    let alloc: ID3D12CommandAllocator = super::super::title_textures::own_work(|| dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)).ok()?;
    let list: ID3D12GraphicsCommandList = super::super::title_textures::own_work(|| dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)).ok()?;
    let mut done = 0u64;
    while done < total_bytes {
        let chunk = (total_bytes - done).min(upload_bytes as u64);
        list.CopyBufferRegion(&dst, done, &src, 0, chunk);
        done += chunk;
    }
    list.Close().ok()?;
    let cmd: ID3D12CommandList = list.cast().ok()?;
    super::super::real::native_queue_execute(queue, &cmd);
    *value += 1;
    super::super::real::native_queue_signal(queue, fence, *value).ok()?;
    crate::gpu::fence::wait(fence, *value, dev, None, 5_000).ok()?;
    Some((heap, tiles))
}

/// Allocate a contiguous default heap (up to 4 MiB = 64 tiles, falling back gracefully to smaller
/// sizes down to 64 KiB) and explicitly zero it on the GPU so Tier-1 read-only sampled textures
/// can bind unpopulated mip-level tiles in contiguous coalescable runs.
unsafe fn alloc_zero_tile_heap(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: &mut u64,
) -> Option<(ID3D12Heap, u32)> {
    alloc_zero_tile_heap_with(dev, queue, fence, value, &ZERO_HEAP_TILES_CHOICES)
}

/// Lazily allocate the shared deferred placeholder zero heap outside `PAGES.lock()` when
/// `deferred_lazy_enabled()` is activated after `Pages::new` already ran (e.g. unit tests).
pub(super) unsafe fn ensure_placeholder_heap(dev: &ID3D12Device, dev_key: usize) -> Option<(ID3D12Heap, u64)> {
    let queue = {
        let g = lock_pages();
        let pages = g.get(&dev_key)?.as_ref()?;
        if let Some((ref h, bytes)) = pages.placeholder_heap {
            return Some((h.clone(), bytes));
        }
        if let Some((ref h, tiles)) = pages.zero_heap {
            return Some((h.clone(), tiles as u64 * PAGE as u64));
        }
        pages.queue.clone()
    };
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
    let mut val = 0u64;
    let (heap, tiles) = alloc_zero_tile_heap_with(dev, &queue, &fence, &mut val, &PLACEHOLDER_HEAP_TILES_CHOICES)?;
    let bytes = tiles as u64 * PAGE as u64;
    let mut g = lock_pages();
    if let Some(Some(pages)) = g.get_mut(&dev_key) {
        if let Some((ref existing, existing_bytes)) = pages.placeholder_heap {
            return Some((existing.clone(), existing_bytes));
        }
        pages.placeholder_heap = Some((heap.clone(), bytes));
    }
    Some((heap, bytes))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn create_mapping_queue_for_test(dev: &ID3D12Device) -> bool {
    let Some(pages) = Pages::new(dev) else {
        return false;
    };
    if pages.value > 0 {
        let _ = crate::gpu::fence::wait(&pages.fence, pages.value, dev, None, 5000);
    }
    drop(pages);
    true
}

impl Pages {
    pub(super) unsafe fn new(dev: &ID3D12Device) -> Option<Pages> {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).ok()?;
        let tiled_tier = o.TiledResourcesTier.0;
        let min_tier = if tier1_pages_enabled() {
            D3D12_TILED_RESOURCES_TIER_1.0
        } else {
            D3D12_TILED_RESOURCES_TIER_2.0
        };
        if tiled_tier < min_tier {
            crate::xlog_info!("D3D12.X: tiled resources tier {tiled_tier}: GPU-owned textures in arenas");
            return None;
        }
        let queue: ID3D12CommandQueue = super::super::title_textures::own_work(|| dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())).ok()?;
        let _ = queue.SetName(windows::core::w!("ucl vram tile-mapping queue"));
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        let mut value = 0u64;
        let under_wine = crate::util::under_wine();
        let null_safe = tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0 && level_pages() && tier1_null_tiles_safe();
        let zero_heap = if tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0 && level_pages() && !null_safe {
            alloc_zero_tile_heap(dev, &queue, &fence, &mut value)
        } else {
            None
        };
        let tier1_lazy_enabled = null_safe || zero_heap.is_some();
        let placeholder_heap = if deferred_lazy_enabled() {
            zero_heap
                .as_ref()
                .map(|(h, tiles)| (h.clone(), *tiles as u64 * PAGE as u64))
                .or_else(|| {
                    alloc_zero_tile_heap_with(dev, &queue, &fence, &mut value, &PLACEHOLDER_HEAP_TILES_CHOICES)
                        .map(|(h, tiles)| (h, tiles as u64 * PAGE as u64))
                })
        } else {
            None
        };
        let pool_pages = resolved_pool_pages_for(Some(dev));
        let target_slack_cap_bytes = resolved_target_slack_cap_bytes_for(Some(dev));
        if target_slack_cap_bytes > 0 {
            crate::xlog_info!(
                "D3D12.X: target-pool slack cap {} MiB (UCL_TARGET_SLACK_CAP_MB)",
                target_slack_cap_bytes >> 20,
            );
        }
        let sampled_min_bytes = sampled_pages_min_bytes_for(
            std::env::var("UCL_VRAM_SAMPLED_PAGES_MIN_KB").ok().as_deref(),
            tiled_tier,
            under_wine,
        );
        let pool_mb = (pool_pages as usize * PAGE) >> 20;
        if tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0 {
            let (lazy_min, lazy_high) = resolved_tier1_lazy_min_bytes();
            let sampled_policy = if sampled_min_bytes == u64::MAX && null_safe {
                let cap = resolved_tier1_lazy_max_textures();
                format!(
                    "aliasing + >={} KiB 2D/array lazy (high >={} KiB, cap {}, intact 2 MiB zero-block superpages)",
                    lazy_min >> 10,
                    lazy_high >> 10,
                    cap,
                )
            } else if let (u64::MAX, Some((_, zero_tiles))) = (sampled_min_bytes, zero_heap.as_ref()) {
                let cap = resolved_tier1_lazy_max_textures();
                let zero_kb = (*zero_tiles as usize * PAGE) >> 10;
                format!(
                    "aliasing + >={} KiB 2D/array lazy (high >={} KiB, cap {}, shared {} KiB contiguous zero heap)",
                    lazy_min >> 10,
                    lazy_high >> 10,
                    cap,
                    zero_kb,
                )
            } else if sampled_min_bytes == u64::MAX {
                "aliasing only".to_string()
            } else {
                format!("min {} KiB unless aliasing", sampled_min_bytes >> 10)
            };
            crate::xlog_info!(
                "D3D12.X: textures in title memory: tiled resources tier {tiled_tier} on 64 KiB pages ({pool_mb} MiB pools; 2D color textures fully mapped, sampled {sampled_policy}, depth/3D in arenas)"
            );
        } else {
            crate::xlog_info!(
                "D3D12.X: textures in title memory: tiled resources on 64 KiB pages of video memory, one per page of the title's ({pool_mb} MiB pools)"
            );
        }
        super::super::real::register_vram_submit_verifier(verify_pages_ordered_for_submit_raw);
        bump_submit_work_gen();
        Some(Pages {
            queue,
            fence,
            value,
            tiled_tier,
            zero_heap,
            tier1_lazy_enabled,
            placeholder_heap,
            placeholder_size_cache: std::collections::HashMap::new(),
            pool_pages,
            target_slack_cap_bytes,
            sampled_min_bytes,
            last_reclaim: std::time::Instant::now(),
            pools: PoolHeaps::new(),
            pool: TilePool::with_coarse_reserve(resolved_coarse_reserve_tiles()),
            pages: std::collections::HashMap::new(),
            gpu_pages: HashSet::new(),
            extra_pages: std::collections::HashMap::new(),
            idle: std::collections::VecDeque::new(),
            targets: std::collections::HashMap::new(),
            target_va_buckets: std::collections::HashMap::new(),
            alias_meta: std::collections::HashMap::new(),
            mapped_dirty: MappedDirtySet::new(),
            mapped_dirty_retry_epoch: None,
            mapped_dirty_retry_at: None,
            mapped_dirty_retry_was_over_ceiling: false,
            last_remap_seq: current_remap_seq(),
            waited: std::collections::HashMap::new(),
            held_unmaps: HeldUnmapList::new(),
            reservable_cache: std::collections::HashMap::new(),
            reserved_pool: ReservedPool::new(reserved_pool_cap_for(under_wine)),
            pending_recycles: std::collections::VecDeque::new(),
            scratch_heaps: Vec::new(),
            scratch_flags: Vec::new(),
            scratch_offsets: Vec::new(),
            scratch_counts: Vec::new(),
            pending_priorities: Vec::new(),
        })
    }

    pub(super) fn take_pending_priorities(
        &mut self,
    ) -> Vec<(ID3D12Heap, super::super::residency_priority::ResidencyTier)> {
        if self.pending_priorities.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut self.pending_priorities)
        }
    }

    /// Current target-pool slack including cooling tiles (`pools - active_pages - empty_heaps`,
    /// matching `memory_report`'s `target slack incl cooling`).
    pub(super) fn target_slack_bytes(&self) -> usize {
        let mut pools_pages = 0usize;
        let mut empty_pages = 0usize;
        for (h, tiles) in self.pool.free_by_heap.iter().enumerate() {
            if !self.pool.live.get(h).copied().unwrap_or(false) {
                continue;
            }
            let cap = self.pool.heap_cap(h, self.pool_pages);
            pools_pages = pools_pages.saturating_add(cap);
            if tiles.len() == cap {
                empty_pages = empty_pages.saturating_add(cap);
            }
        }
        let pools = pools_pages.saturating_mul(PAGE);
        let active_pages = self.pages.len().saturating_add(self.extra_pages.len()).saturating_mul(PAGE);
        let empty = empty_pages.saturating_mul(PAGE);
        pools.saturating_sub(active_pages).saturating_sub(empty)
    }

    /// Bytes by which current target-pool slack (including cooling + idle pages) exceeds
    /// `target_slack_cap_bytes` (`0` when capped off or within cap).
    pub(super) fn target_slack_excess_bytes(&self) -> usize {
        if self.target_slack_cap_bytes == 0 {
            return 0;
        }
        let slack = self.target_slack_bytes();
        let idle = self.idle.len().saturating_mul(PAGE);
        slack.saturating_add(idle).saturating_sub(self.target_slack_cap_bytes)
    }

    #[inline]
    pub(super) fn target_slack_over_cap(&self) -> bool {
        self.target_slack_excess_bytes() > 0
    }

    /// Pages no resource used for `idle_age` go back to the pools.
    pub(super) fn sweep_with_idle(&mut self, now: std::time::Instant, idle_age: std::time::Duration) -> usize {
        let swept = sweep_idle_with_age(&mut self.idle, &mut self.pages, &mut self.extra_pages, &mut self.pool.cooling, now, idle_age);
        if swept > 0 && !self.gpu_pages.is_empty() {
            self.gpu_pages.retain(|k| self.pages.contains_key(k));
        }
        swept
    }

    /// Pages no resource used for `IDLE` go back to the pools.
    pub(super) fn sweep(&mut self, now: std::time::Instant) {
        let _ = self.sweep_with_idle(now, IDLE);
    }

    /// Sweep expired idle pages (past `idle_age`), drain cooled tiles, and reclaim any completely
    /// empty pool heaps (above `keep_spare`), preserving each heap's `evictable` class for rollback
    /// on signal failure.
    pub(super) fn sweep_and_reclaim_with_policy(
        &mut self,
        now: std::time::Instant,
        idle_age: std::time::Duration,
        keep_spare: usize,
    ) -> Vec<ReclaimedPoolHeap> {
        let _ = self.sweep_with_idle(now, idle_age);
        self.pool.drain_cooling(now);
        self.reclaim_empty_heaps_with_class(keep_spare)
    }

    /// Reclaim completely empty pool heaps above `keep_spare` without draining unexpired cooling
    /// tiles, preserving each heap's `evictable` class and exact size so failed retirement
    /// signalling can restore it (including Layer 4C emergency quota accounting).
    pub(super) fn reclaim_empty_heaps_with_class(&mut self, keep_spare: usize) -> Vec<ReclaimedPoolHeap> {
        self.pool.last_reclaimed_emergency.clear();
        let reclaimed_meta = self.pool.reclaim_empty_heaps_with_meta(keep_spare, self.pool_pages);
        let mut dropped = Vec::with_capacity(reclaimed_meta.len());
        for (idx, evictable, cap_pages, was_emergency) in reclaimed_meta {
            if let Some(heap) = self.pools.take_heap(idx) {
                let bytes = cap_pages as u64 * PAGE as u64;
                if was_emergency {
                    self.pool.last_reclaimed_emergency.push((heap.as_raw() as usize, bytes));
                }
                dropped.push(ReclaimedPoolHeap { heap, bytes, evictable });
            }
        }
        dropped
    }

    /// Restore pool heaps detached for retirement after a queue signal failure, keeping each heap's
    /// exact `evictable` class, capacity, and Layer 4C emergency accounting intact.
    pub(super) fn restore_pool_heaps(&mut self, heaps: Vec<ReclaimedPoolHeap>) {
        for ReclaimedPoolHeap { heap, bytes, evictable } in heaps {
            let raw = heap.as_raw() as usize;
            let pages = u32::try_from(bytes / PAGE as u64).ok().filter(|&p| p > 0).unwrap_or(self.pool_pages);
            let was_emergency = if let Some(pos) = self
                .pool
                .last_reclaimed_emergency
                .iter()
                .position(|&(r, _)| r == raw)
            {
                let (_, emerg_bytes) = self.pool.last_reclaimed_emergency.swap_remove(pos);
                let _ = COARSE_EMERGENCY_QUOTA.try_claim(emerg_bytes, u64::MAX);
                true
            } else {
                false
            };
            let slot = self.pools.push_heap(heap);
            self.pool.add_heap_at_with_flags(slot, pages, evictable, was_emergency);
        }
    }

    /// Pressure reclaim after all GPU work submitted before `cutoff` has completed: immediately
    /// sweeps idle pages stamped `<= cutoff`, drains cooling tiles stamped `<= cutoff`, and
    /// reclaims all completely empty pool heaps (`keep_spare = 0`), preserving each heap's class.
    pub(super) fn force_reclaim_before_class(&mut self, cutoff: std::time::Instant) -> Vec<ReclaimedPoolHeap> {
        sweep_idle_before(&mut self.idle, &mut self.pages, &mut self.extra_pages, &mut self.pool.cooling, cutoff);
        if !self.gpu_pages.is_empty() {
            self.gpu_pages.retain(|k| self.pages.contains_key(k));
        }
        self.pool.drain_cooling_before(cutoff);
        self.reclaim_empty_heaps_with_class(0)
    }

    /// Map every tile of `res` (`tiles[i]`: overall tile i) on `self.queue` without advancing
    /// `self.value` or signaling `self.fence`. Used by batched operations that submit multiple
    /// `UpdateTileMappings` / `ExecuteCommandLists` steps behind a single verified post-batch signal.
    pub(super) unsafe fn map_no_signal(&mut self, res: &ID3D12Resource, sub: u32, tiles: &[Tile]) {
        if tiles.is_empty() {
            return;
        }
        let _tiles = part(Part::Tiles);
        self.scratch_heaps.clear();
        self.scratch_heaps.extend(tiles.iter().map(|t| t.0));
        self.scratch_heaps.sort_unstable();
        self.scratch_heaps.dedup();
        for i in 0..self.scratch_heaps.len() {
            let h = self.scratch_heaps[i];
            // (a tile is only ever of a heap the pool has: `TilePool::reclaim_empty_heaps`)
            let Some(heap) = self.pools.get(h as usize) else { continue };
            let ranges = heap_ranges_trimmed(h, tiles);
            if ranges.is_empty() {
                continue;
            }
            self.scratch_flags.clear();
            self.scratch_offsets.clear();
            self.scratch_counts.clear();
            let mut num_tiles = 0u32;
            for &(mapped, off, count) in &ranges {
                self.scratch_flags.push(if mapped { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_SKIP });
                self.scratch_offsets.push(off);
                self.scratch_counts.push(count);
                num_tiles += count;
            }
            let coord = D3D12_TILED_RESOURCE_COORDINATE { Subresource: sub, ..Default::default() };
            let region = D3D12_TILE_REGION_SIZE { NumTiles: num_tiles, UseBox: false.into(), ..Default::default() };
            let parts = ranges.len() as u64;
            {
                static TILE_MAP_STATS: [std::sync::atomic::AtomicU64; 2] = [
                    std::sync::atomic::AtomicU64::new(0),
                    std::sync::atomic::AtomicU64::new(0),
                ];
                let calls = TILE_MAP_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                let total_parts = TILE_MAP_STATS[1].fetch_add(parts, std::sync::atomic::Ordering::Relaxed) + parts;
                if calls >= 256 && calls.is_power_of_two() {
                    crate::xlog_info!(
                        "D3D12.X: tile mapping parts per call: {total_parts}/{calls} ({:.2} parts/call)",
                        total_parts as f64 / calls as f64,
                    );
                }
            }
            super::super::real::send_tile_mapping(&self.queue, || {
                self.queue.UpdateTileMappings(
                    res,
                    1,
                    Some(&coord),
                    Some(&region),
                    heap,
                    ranges.len() as u32,
                    Some(self.scratch_flags.as_ptr()),
                    Some(self.scratch_offsets.as_ptr()),
                    Some(self.scratch_counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            });
        }
    }

    /// Map every tile of `res` (`tiles[i]`: overall tile i) – one call per pool heap.
    /// `tiles` for the tiles of `res` from the first one of subresource `sub` on.
    pub(super) unsafe fn map(&mut self, res: &ID3D12Resource, sub: u32, tiles: &[Tile]) {
        if tiles.is_empty() {
            return;
        }
        self.map_no_signal(res, sub, tiles);
        self.value += 1;
        bump_submit_work_gen();
        let _level_signal = super::super::texture_cost::level_part(Part::LevelSignal);
        let _ = super::super::real::native_queue_signal(&self.queue, &self.fence, self.value);
    }

    /// Unmap every tile of `res` (`D3D12_TILE_RANGE_FLAG_NULL`) so its unshared tiles can return
    /// to the pool even while the title keeps the COM object alive. Returns `true` iff `total > 0`
    /// and the queue fence signal for `self.value` succeeded.
    pub(super) unsafe fn unmap(&mut self, res: &ID3D12Resource, total: u32) -> bool {
        self.unmap_range(res, 0, total)
    }

    /// `unmap` for the `n` tiles of `res` from the first one of subresource `sub` on.
    /// Returns `true` iff `n > 0` and the queue fence signal for `self.value` succeeded.
    pub(super) unsafe fn unmap_range(&mut self, res: &ID3D12Resource, sub: u32, n: u32) -> bool {
        let total = n;
        if total == 0 {
            return false;
        }
        let _tiles = part(Part::Tiles);
        let coord = D3D12_TILED_RESOURCE_COORDINATE { Subresource: sub, ..Default::default() };
        let region = D3D12_TILE_REGION_SIZE { NumTiles: total, UseBox: false.into(), ..Default::default() };
        let flag = D3D12_TILE_RANGE_FLAG_NULL;
        super::super::real::send_tile_mapping(&self.queue, || {
            self.queue.UpdateTileMappings(
                res,
                1,
                Some(&coord),
                Some(&region),
                None,
                1,
                Some(&flag),
                None,
                Some(&total),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        });
        self.value += 1;
        bump_submit_work_gen();
        super::super::real::native_queue_signal(&self.queue, &self.fence, self.value).is_ok()
    }

    /// Map `n` tiles of `res` starting at subresource `sub` to the shared read-only zero heap
    /// (contiguous `D3D12_TILE_RANGE_FLAG_NONE` chunks up to `zero_tiles`, or `REUSE_SINGLE_TILE`
    /// if the zero heap fell back to 1 tile), falling back to `unmap_range` on Tier 2+.
    /// Returns `true` iff `n > 0` and the queue fence signal for `self.value` succeeded.
    pub(super) unsafe fn map_zero_range(&mut self, res: &ID3D12Resource, sub: u32, n: u32) -> bool {
        if n == 0 {
            return false;
        }
        let Some((zero_heap, zero_tiles)) = self.zero_heap.as_ref().map(|(h, t)| (h.clone(), *t)) else {
            return self.unmap_range(res, sub, n);
        };
        let _tiles = part(Part::Tiles);
        let coord = D3D12_TILED_RESOURCE_COORDINATE { Subresource: sub, ..Default::default() };
        let region = D3D12_TILE_REGION_SIZE { NumTiles: n, UseBox: false.into(), ..Default::default() };
        fill_zero_tile_ranges(n, zero_tiles, &mut self.scratch_flags, &mut self.scratch_offsets, &mut self.scratch_counts);
        super::super::real::send_tile_mapping(&self.queue, || {
            self.queue.UpdateTileMappings(
                res,
                1,
                Some(&coord),
                Some(&region),
                &zero_heap,
                self.scratch_flags.len() as u32,
                Some(self.scratch_flags.as_ptr()),
                Some(self.scratch_offsets.as_ptr()),
                Some(self.scratch_counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        });
        self.value += 1;
        bump_submit_work_gen();
        super::super::real::native_queue_signal(&self.queue, &self.fence, self.value).is_ok()
    }

    /// Mark work submitted so far on every active queue with a fresh fence per queue (value `1`).
    /// Called with `PAGES` unlocked so `CreateFence` kernel allocations never block other threads
    /// on `PAGES`. Retirement marks cover queues which stopped accepting signals before this
    /// snapshot. Failure is closed: the mapping stays live.
    pub(super) unsafe fn mark_unmap_with(
        dev: &ID3D12Device,
        queues: &[ID3D12CommandQueue],
        retiring: &[(ID3D12Fence, u64)],
        blocked: bool,
        make_fence: impl FnMut() -> Option<ID3D12Fence>,
    ) -> Option<(Vec<(ID3D12Fence, u64)>, Vec<(usize, ID3D12Fence)>)> {
        if blocked {
            return None;
        }
        let mut marks = Vec::with_capacity(retiring.len() + queues.len());
        for (fence, value) in retiring {
            let mut fence_dev: Option<ID3D12Device> = None;
            fence.GetDevice(&mut fence_dev).ok()?;
            if fence_dev.as_ref().is_some_and(|owner| owner.as_raw() == dev.as_raw()) {
                marks.push((fence.clone(), *value));
            }
        }
        let prepared = super::super::console_heap::prepare_device_queue_fences_with(queues, dev.as_raw(), make_fence)?;
        marks.extend(prepared.iter().map(|(_, fence)| (fence.clone(), 1)));
        Some((marks, prepared))
    }

    /// Strong fence owners to poll without holding `PAGES`.
    fn held_unmap_fences(&self) -> Vec<ID3D12Fence> {
        self.held_unmaps.iter().flat_map(|held| held.marks.iter().map(|(fence, _)| fence.clone())).collect()
    }

    /// Recover from a prior post-swap compaction `pages.fence` signal failure: tries a fresh
    /// verified `Signal(self.fence, self.value + 1)` first (so `before_execute`'s immediate
    /// `reserve_page_wait` emits a covering GPU `Wait`), falling back to a synchronous CPU/GPU
    /// drain of `self.queue` via a fresh recovery fence before clearing `compaction_sync_unordered`.
    pub(super) unsafe fn recover_compaction_sync_unordered(&mut self) -> CompactionSyncRecovery {
        if !self.pool.is_compaction_sync_unordered() {
            return CompactionSyncRecovery::Clean;
        }
        let queue = &self.queue;
        let fence = &self.fence;
        recover_compaction_sync_unordered_with(
            &mut self.pool,
            &mut self.value,
            |next_val| super::super::real::native_queue_signal(queue, fence, next_val).is_ok(),
            || {
                let mut dev: Option<ID3D12Device> = None;
                if queue.GetDevice(&mut dev).is_err() {
                    return false;
                }
                let Some(dev) = dev else {
                    return false;
                };
                if dev.GetDeviceRemovedReason().is_err() {
                    return false;
                }
                let Ok(drain_fence) = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else {
                    return false;
                };
                if super::super::real::native_queue_signal(queue, &drain_fence, 1).is_err() {
                    return false;
                }
                crate::gpu::fence::wait(&drain_fence, 1, &dev, None, 2_000).is_ok()
                    && dev.GetDeviceRemovedReason().is_ok()
            },
        )
    }

    /// Submit completed NULL mappings and return their resource owners for release after unlock.
    /// Also advances the compaction submission handoff epoch and drives recovery if a prior
    /// post-swap compaction `pages.fence` signal failed. Callers MUST check
    /// `self.pool.is_compaction_sync_unordered()` afterward and fail closed if recovery returned
    /// `CompactionSyncRecovery::StillUnordered`.
    pub(super) unsafe fn release_held_unmaps(
        &mut self,
        now: std::time::Instant,
        mut completed: impl FnMut(&ID3D12Fence) -> u64,
    ) -> Vec<ID3D12Resource> {
        let _ = COMPACTION_HANDOFF_GATE.note_before_execute();
        if self.pool.is_compaction_sync_unordered() {
            let _ = self.recover_compaction_sync_unordered();
        }
        if self.held_unmaps.is_empty() {
            return Vec::new();
        }
        let mut done = Vec::new();
        let mut i = 0;
        while i < self.held_unmaps.0.len() {
            if all_marks_complete(&self.held_unmaps.0[i].marks, &mut completed) {
                let key = self.held_unmaps.0[i].res.as_raw() as usize;
                if upload_pins::is_upload_busy(key) {
                    upload_pins::note_unmap_put_off(&mut self.held_unmaps.0[i].put_off_since);
                    i += 1;
                    continue;
                }
                let held = self.held_unmaps.swap_remove(i);
                if let Some(since) = held.put_off_since {
                    upload_pins::note_put_off_done(since);
                }
                if let Some(levels) = self.targets.get_mut(&key).and_then(|target| target.levels.as_mut()) {
                    LEVEL_STATS[2].fetch_sub(levels.mapped_tiles(), std::sync::atomic::Ordering::Relaxed);
                    levels.groups.iter_mut().for_each(|group| group.3 = false);
                    levels.owed = 0;
                    levels.private_groups = 0;
                }
                if let Some(tm) = self.targets.get_mut(&key).and_then(|target| target.texels.as_mut()) {
                    if tm.resident_texels > 0 {
                        TEXEL_STATS[3].fetch_sub(tm.resident_texels, std::sync::atomic::Ordering::Relaxed);
                        tm.resident_texels = 0;
                    }
                }
                let signaled = self.unmap(&held.res, held.total);
                let proof = (held.immediate_cool && signaled)
                    .then(|| CoolingFence::from_pages_fence(&self.fence, self.value));
                self.release_tiles_with_fence(held.used, held.used_extra, now, held.immediate_cool, proof.as_ref());
                for (used, used_extra) in held.level_tiles {
                    self.release_tiles_with_fence(used, used_extra, now, held.immediate_cool, proof.as_ref());
                }
                done.push(held.res);
            } else {
                i += 1;
            }
        }
        done
    }

    pub(super) fn release_tiles(&mut self, used: Vec<usize>, used_extra: Vec<(usize, usize)>, now: std::time::Instant, immediate_cool: bool) {
        self.release_tiles_with_fence(used, used_extra, now, immediate_cool, None);
    }

    pub(super) fn release_tiles_with_fence(
        &mut self,
        used: Vec<usize>,
        used_extra: Vec<(usize, usize)>,
        now: std::time::Instant,
        immediate_cool: bool,
        fence: Option<&CoolingFence>,
    ) {
        for a in used {
            if let Some(p) = self.pages.get_mut(&a) {
                p.users = p.users.saturating_sub(1);
                if p.users == 0 {
                    if immediate_cool {
                        if let Some(p) = self.pages.remove(&a) {
                            self.gpu_pages.remove(&a);
                            match fence {
                                Some(f) => self.pool.push_cooling_fenced(p.tile, now, f.clone()),
                                None => self.pool.push_cooling(p.tile, now),
                            }
                        }
                    } else {
                        p.idle_since = Some(now);
                        self.idle.push_back((PageKey::Own(a), now));
                    }
                }
            }
        }
        for k in used_extra {
            if let Some(p) = self.extra_pages.get_mut(&k) {
                p.users = p.users.saturating_sub(1);
                if p.users == 0 {
                    if immediate_cool {
                        if let Some(p) = self.extra_pages.remove(&k) {
                            match fence {
                                Some(f) => self.pool.push_cooling_fenced(p.tile, now, f.clone()),
                                None => self.pool.push_cooling(p.tile, now),
                            }
                        }
                    } else {
                        p.idle_since = Some(now);
                        self.idle.push_back((PageKey::Extra(k.0, k.1), now));
                    }
                }
            }
        }
    }

    /// Acquire/share all `total` tiles for `res` at `va` and map them on the `Pages` queue.
    #[cfg(test)]
    pub(super) unsafe fn bind(
        &mut self,
        dev: &ID3D12Device,
        res: &ID3D12Resource,
        va: usize,
        console_bytes: Option<u64>,
        total: u32,
    ) -> BindOutcome {
        self.bind_with_raw(dev, res, va, va, console_bytes, total)
    }

    /// `bind` preserving the original un-canonicalized title address `raw_va` for GPU-view page mappings.
    #[cfg(test)]
    pub(super) unsafe fn bind_with_raw(
        &mut self,
        dev: &ID3D12Device,
        res: &ID3D12Resource,
        raw_va: usize,
        va: usize,
        console_bytes: Option<u64>,
        total: u32,
    ) -> BindOutcome {
        self.bind_with_raw_checked(dev, res, raw_va, va, console_bytes, total, true)
    }

    /// `bind` preserving `raw_va`, with explicit `allow_budget_refusal` control so hot `gpu_owned`
    /// RT/DS/UAV remaps never return `BindOutcome::RefusedBudget` under soft `UCL_LOCAL_BUDGET`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_with_raw_checked(
        &mut self,
        dev: &ID3D12Device,
        res: &ID3D12Resource,
        raw_va: usize,
        va: usize,
        console_bytes: Option<u64>,
        total: u32,
        allow_budget_refusal: bool,
    ) -> BindOutcome {
        self.bind_range_with_raw_checked(
            dev,
            res,
            raw_va,
            va,
            console_bytes,
            total,
            0,
            0..total as usize,
            false,
            allow_budget_refusal,
        )
    }

    /// `bind_range` preserving the original un-canonicalized title address `raw_va` for GPU-view page mappings.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_range_with_raw(
        &mut self, dev: &ID3D12Device, res: &ID3D12Resource, raw_va: usize, va: usize,
        console_bytes: Option<u64>, total: u32, sub: u32, range: std::ops::Range<usize>, evictable: bool,
    ) -> BindOutcome {
        self.bind_range_with_raw_checked(dev, res, raw_va, va, console_bytes, total, sub, range, evictable, true)
    }

    /// `bind_range` preserving `raw_va`, with explicit `allow_budget_refusal` control.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_range_with_raw_checked(
        &mut self, dev: &ID3D12Device, res: &ID3D12Resource, raw_va: usize, va: usize,
        console_bytes: Option<u64>, total: u32, sub: u32, range: std::ops::Range<usize>, evictable: bool,
        allow_budget_refusal: bool,
    ) -> BindOutcome {
        let policy = if allow_budget_refusal { PoolBudgetPolicy::Normal } else { PoolBudgetPolicy::Bypass };
        self.bind_range_with_raw_policy(dev, res, raw_va, va, console_bytes, total, sub, range, evictable, policy)
    }

    /// High-bit tag in `Pages::extra_pages` key `(raw_va | PRIVATE_LEVEL_EXTRA_BIT, tile_idx)`
    /// isolating CPU-owned lazy-level sampled textures (`!gpu_written && !aliases_gpu_pages`)
    /// from global `Pages::pages` physical-home sharing and `rebind_target_phys`.
    pub(super) const PRIVATE_LEVEL_EXTRA_BIT: usize = 1usize << (usize::BITS - 1);

    /// Private `extra_pages` key for an isolated CPU-owned lazy-level sampled texture tile.
    #[inline]
    pub(super) const fn private_level_extra_key(raw_va: usize, tile_idx: usize) -> (usize, usize) {
        (raw_va | Self::PRIVATE_LEVEL_EXTRA_BIT, tile_idx)
    }

    /// Whether `key` is a tagged private CPU-level key (`PRIVATE_LEVEL_EXTRA_BIT` set), as
    /// opposed to a genuine non-private overflow `extra_pages` tile `(va, tile_idx)`.
    #[inline]
    pub(super) const fn is_private_level_extra_key((va, _tile_idx): (usize, usize)) -> bool {
        (va & Self::PRIVATE_LEVEL_EXTRA_BIT) != 0
    }

    /// `bind_range` preserving `raw_va`, with explicit [`PoolBudgetPolicy`] control.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_range_with_raw_policy(
        &mut self, dev: &ID3D12Device, res: &ID3D12Resource, raw_va: usize, va: usize,
        console_bytes: Option<u64>, total: u32, sub: u32, range: std::ops::Range<usize>, evictable: bool,
        policy: PoolBudgetPolicy,
    ) -> BindOutcome {
        self.bind_range_inner(dev, res, raw_va, va, console_bytes, total, sub, range, evictable, policy, false)
    }

    /// Bind `range` of an isolated CPU-owned lazy-level sampled texture into private `extra_pages`
    /// keys `(raw_va | PRIVATE_LEVEL_EXTRA_BIT, tile_idx)`, completely bypassing global
    /// `self.pages[phys_key]` physical-home sharing and `resolve_title_page_homes_for`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_range_private_with_policy(
        &mut self, dev: &ID3D12Device, res: &ID3D12Resource, raw_va: usize, va: usize,
        console_bytes: Option<u64>, total: u32, sub: u32, range: std::ops::Range<usize>, evictable: bool,
        policy: PoolBudgetPolicy,
    ) -> BindOutcome {
        self.bind_range_inner(dev, res, raw_va, va, console_bytes, total, sub, range, evictable, policy, true)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn bind_range_inner(
        &mut self, dev: &ID3D12Device, res: &ID3D12Resource, raw_va: usize, va: usize,
        console_bytes: Option<u64>, total: u32, sub: u32, range: std::ops::Range<usize>, evictable: bool,
        policy: PoolBudgetPolicy, private_extra: bool,
    ) -> BindOutcome {
        if total == 0 {
            return BindOutcome::Failed;
        }
        let (first, own, raw_first) = if private_extra {
            (0usize, 0usize, 0usize)
        } else {
            let Some((first, own)) = owned_pages(va, console_bytes, total as usize) else {
                return BindOutcome::Failed;
            };
            let raw_first = if raw_va == va {
                first
            } else {
                owned_pages(raw_va, console_bytes, total as usize).map_or(first, |(rf, _)| rf)
            };
            (first, own, raw_first)
        };
        let extra_key = |i: usize| {
            if private_extra {
                Self::private_level_extra_key(raw_va, i)
            } else {
                (va, i)
            }
        };
        let now = std::time::Instant::now();
        let slack_over_cap = self.target_slack_over_cap();
        let idle_age = if local_budget::hard_reclaim_active()
            || local_budget::local_pressure_active()
            || slack_over_cap
        {
            HARD_IDLE
        } else if local_budget::local_over_budget_active() {
            SOFT_OVER_BUDGET_IDLE
        } else {
            IDLE
        };
        within(Part::Sweep, || {
            let _ = self.sweep_with_idle(now, idle_age);
        });

        // Resolve `MapTitlePhysicalPages` aliases (`Away::title`) and `CopyPageMappingsBatchX`
        // GPU-view mappings to each physical page's immutable home address so transient
        // render-graph targets sharing physical pages at distinct virtual addresses share the same
        // 64 KiB VRAM tiles instead of duplicating video memory.
        // Isolated CPU-owned lazy-level sampled textures (`private_extra == true`) skip this and
        // live strictly in `extra_pages[(raw_va | PRIVATE_LEVEL_EXTRA_BIT, tile_idx)]` because PC
        // `GetResourceTiling` tile indices (mip 0 first) do not match Console GFX10 byte order
        // (packed mip tail first).
        let own_lo = range.start.min(own);
        let own_hi = range.end.min(own);
        let phys_keys = if !private_extra && own_lo < own_hi {
            within(Part::Homes, || {
                crate::hle::kernelx::resolve_title_page_homes_for(
                    raw_first + own_lo * PAGE,
                    first + own_lo * PAGE,
                    own_hi - own_lo,
                )
            })
        } else {
            Vec::new()
        };
        let any_phys_remapped = phys_keys
            .iter()
            .enumerate()
            .any(|(idx, &k)| k != first + (own_lo + idx) * PAGE);

        let mut missing = 0usize;
        let mut preferred: Option<u32> = None;
        let mut seen_missing: Option<HashSet<usize>> = any_phys_remapped.then(HashSet::new);
        let mut shared_via_phys = 0u64;
        for i in range.clone() {
            let existing = if i < own {
                let key = phys_keys[i - own_lo];
                let hit = self.pages.get(&key).map(|p| p.tile.0);
                if hit.is_some() && key != first + i * PAGE {
                    shared_via_phys += 1;
                }
                if hit.is_none() {
                    if let Some(seen) = seen_missing.as_mut() {
                        if !seen.insert(key) {
                            continue;
                        }
                    }
                }
                hit
            } else {
                self.extra_pages.get(&extra_key(i)).map(|p| p.tile.0)
            };
            match existing {
                Some(h) if preferred.is_none() => preferred = Some(h),
                Some(_) => {}
                None => missing += 1,
            }
        }

        let pool_pages = self.pool_pages;
        let pools = &mut self.pools;
        let pool = &mut self.pool;
        let pending_priorities = &mut self.pending_priorities;
        let track_priority = super::super::residency_priority::enabled();
        let priority_tier = if evictable {
            super::super::residency_priority::ResidencyTier::Low
        } else {
            super::super::residency_priority::ResidencyTier::High
        };
        let mut alloc_fail = BindOutcome::Failed;
        let max_pack_heaps = if slack_over_cap
            || local_budget::local_over_budget_active()
            || local_budget::hard_reclaim_active()
            || (super::compact_enabled() && local_budget::local_pressure_active())
            || super::super::governor::level() >= super::super::governor::Level::Soft
        {
            TilePool::PRESSURE_PACK_HEAPS
        } else {
            TilePool::STEADY_PACK_HEAPS
        };
        let protect_coarse_reserve = evictable == track_priority;
        let _level_pool = super::super::texture_cost::level_part(Part::LevelPool);
        let Some(fresh) = pool.take_batch_with_policy(
            missing,
            preferred,
            evictable,
            now,
            pool_pages,
            max_pack_heaps,
            policy,
            protect_coarse_reserve,
            || {
                match alloc_pool_heap_policy_sized(dev, pool_pages, policy) {
                    PolicyHeapAlloc::Heap { heap, pages, emergency } => {
                        if track_priority {
                            pending_priorities.push((heap.clone(), priority_tier));
                        }
                        Some((pools.push_heap(heap), pages, emergency))
                    }
                    PolicyHeapAlloc::RefusedBudget => {
                        alloc_fail = BindOutcome::RefusedBudget;
                        None
                    }
                    PolicyHeapAlloc::FailedOom => {
                        alloc_fail = BindOutcome::Failed;
                        None
                    }
                }
            },
        ) else {
            return alloc_fail;
        };
        drop(_level_pool);
        let mut fresh_iter = fresh.into_iter();

        let mut tiles = Vec::with_capacity(range.len());
        let mut used = Vec::with_capacity(own.min(range.len()));
        let mut used_extra = Vec::new();
        for i in range {
            let tile = if i < own {
                let a = phys_keys[i - own_lo];
                let t = match self.pages.get_mut(&a) {
                    Some(p) => {
                        p.users += 1;
                        p.idle_since = None;
                        p.tile
                    }
                    None => {
                        let t = fresh_iter.next().unwrap();
                        self.pages.insert(a, Page { tile: t, users: 1, idle_since: None });
                        t
                    }
                };
                used.push(a);
                t
            } else {
                let k = extra_key(i);
                let t = match self.extra_pages.get_mut(&k) {
                    Some(p) => {
                        p.users += 1;
                        p.idle_since = None;
                        p.tile
                    }
                    None => {
                        let t = fresh_iter.next().unwrap();
                        self.extra_pages.insert(k, Page { tile: t, users: 1, idle_since: None });
                        t
                    }
                };
                used_extra.push(k);
                t
            };
            tiles.push(tile);
        }
        for unused in fresh_iter {
            self.pool.push_cooling(unused, now);
        }
        if shared_via_phys > 0 {
            static PHYS_SHARED_TILES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static PHYS_SHARED_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let tot = PHYS_SHARED_TILES.fetch_add(shared_via_phys, std::sync::atomic::Ordering::Relaxed) + shared_via_phys;
            let calls = PHYS_SHARED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if calls == 1 || (calls.is_power_of_two() && tot >= 16) {
                crate::xlog_info!(
                    "D3D12.X: physical-page VRAM aliasing: {} tiles ({} MB) shared across distinct virtual addresses ({} bindings)",
                    tot,
                    (tot * PAGE as u64) >> 20,
                    calls,
                );
            }
        }
        self.map(res, sub, &tiles);
        BindOutcome::Bound(used, used_extra)
    }
}

/// Poll a snapshot without `PAGES`; a held unmap added meanwhile has no observation and stays held.
pub(super) unsafe fn held_unmap_completions(dev_key: usize) -> Vec<(ID3D12Fence, u64)> {
    if HELD_UNMAPS_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut fences = {
        let pages = lock_pages();
        pages.get(&dev_key).and_then(Option::as_ref).map(Pages::held_unmap_fences).unwrap_or_default()
    };
    fences.sort_unstable_by_key(|fence| fence.as_raw() as usize);
    fences.dedup_by_key(|fence| fence.as_raw() as usize);
    fences.into_iter().map(|fence| {
        // (UCL's own fences, without the title's hook)
        let value = super::super::real::fence_completed(&fence);
        (fence, value)
    }).collect()
}

#[cfg(test)]
pub(in crate::hle::d3d12x) static VRAM_TEST_LOCK: Mutex<()> = Mutex::new(());

/// A tile mapping on `dev`'s page queue, as `map` leaves it (the fence advanced and signalled
/// there): the value a queue must wait for before work that uses the pages. None: no pages on
/// this device (no tiled resources).
#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn note_mapping_for_test(dev: &ID3D12Device) -> Option<u64> {
    let mut g = PAGES.lock().unwrap();
    let pages = g.entry(dev.as_raw() as usize).or_insert_with(|| Pages::new(dev)).as_mut()?;
    pages.value += 1;
    bump_submit_work_gen();
    super::super::real::native_queue_signal(&pages.queue, &pages.fence, pages.value).ok()?;
    Some(pages.value)
}

/// The page mapping value of `dev` now: every mapping and unmapping on the device raises it.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn mapping_value_for_test(dev: usize) -> u64 {
    let g = PAGES.lock().unwrap();
    g.get(&dev).and_then(|p| p.as_ref()).map_or(0, |p| p.value)
}

/// Let the pages no resource on `dev` uses go now instead of after `IDLE` (their tiles still cool
/// before reuse): a test that frees the title memory under its textures leaves no idle pages at
/// addresses a later test's allocation may get (`aliases_existing_pages` would count them).
#[cfg(test)]
pub(in crate::hle::d3d12x) fn sweep_idle_pages_for_test(dev: usize) {
    let mut g = PAGES.lock().unwrap();
    if let Some(p) = g.get_mut(&dev).and_then(|p| p.as_mut()) {
        sweep_idle_before(&mut p.idle, &mut p.pages, &mut p.extra_pages, &mut p.pool.cooling, std::time::Instant::now());
    }
}

#[cfg(test)]
thread_local! {
    static TEST_FORCE_POOL_REFUSAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Thread-local RAII test guard forcing `alloc_pool_heap` to return `PoolHeapAlloc::RefusedBudget`
/// on the current thread without touching process-global `local_budget` tracker/worker state.
#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestForcePoolRefusalGuard(bool);

#[cfg(test)]
impl Drop for TestForcePoolRefusalGuard {
    fn drop(&mut self) {
        TEST_FORCE_POOL_REFUSAL.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_force_pool_refusal(on: bool) -> TestForcePoolRefusalGuard {
    TestForcePoolRefusalGuard(TEST_FORCE_POOL_REFUSAL.with(|c| c.replace(on)))
}

/// RAII test guard that sweeps idle pages and temporarily drains all free and cooling tiles from
/// `dev`'s `TilePool` so the next tile binding is guaranteed to enter `alloc_pool_heap` /
/// `UCL_LOCAL_BUDGET` without hitting stale idle pages or leftover free tiles, restoring those
/// tiles on `Drop`.
#[cfg(test)]
pub(in crate::hle::d3d12x) struct EmptyFreePoolGuard {
    dev: usize,
    saved_free: Vec<(usize, Vec<u32>)>,
    saved_cooling: std::collections::VecDeque<CoolingEntry>,
    saved_fenced_cooling: usize,
    saved_coarse_reserve: [Vec<Tile>; 2],
}

#[cfg(test)]
impl Drop for EmptyFreePoolGuard {
    fn drop(&mut self) {
        let mut g = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = g.get_mut(&self.dev).and_then(|p| p.as_mut()) {
            for (h, tiles) in self.saved_free.drain(..) {
                if h < p.pool.free_by_heap.len() && p.pool.live.get(h).copied().unwrap_or(false) {
                    p.pool.free_total += tiles.len();
                    p.pool.free_by_heap[h].extend(tiles);
                    p.pool.dirty_sort[h] = true;
                }
            }
            p.pool.cooling.extend(self.saved_cooling.drain(..));
            p.pool.fenced_cooling += self.saved_fenced_cooling;
            for cls in 0..2 {
                p.pool.coarse_reserve[cls].extend(self.saved_coarse_reserve[cls].drain(..));
            }
        }
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn drain_empty_pools_for_test(dev: usize) -> EmptyFreePoolGuard {
    let mut saved_free = Vec::new();
    let mut saved_cooling = std::collections::VecDeque::new();
    let mut saved_fenced_cooling = 0usize;
    let mut saved_coarse_reserve = [Vec::new(), Vec::new()];
    let mut g = PAGES.lock().unwrap();
    if let Some(p) = g.get_mut(&dev).and_then(|p| p.as_mut()) {
        sweep_idle_before(&mut p.idle, &mut p.pages, &mut p.extra_pages, &mut p.pool.cooling, std::time::Instant::now());
        for (h, list) in p.pool.free_by_heap.iter_mut().enumerate() {
            if !list.is_empty() {
                saved_free.push((h, std::mem::take(list)));
            }
        }
        p.pool.free_total = 0;
        saved_cooling = std::mem::take(&mut p.pool.cooling);
        saved_fenced_cooling = std::mem::take(&mut p.pool.fenced_cooling);
        saved_coarse_reserve = std::mem::take(&mut p.pool.coarse_reserve);
    }
    EmptyFreePoolGuard { dev, saved_free, saved_cooling, saved_fenced_cooling, saved_coarse_reserve }
}

/// The page mapping value `queue` was last made to wait for on `dev` (`before_execute`).
#[cfg(test)]
pub(in crate::hle::d3d12x) fn waited_for_test(dev: usize, queue: usize) -> u64 {
    let g = PAGES.lock().unwrap();
    g.get(&dev).and_then(|p| p.as_ref()).and_then(|p| p.waited.get(&queue).copied()).unwrap_or(0)
}

/// Tile identities of one mapped resource: title pages, then extra pages.
/// A device-wide byte count also falls when unrelated idle pages are swept.
#[cfg(test)]
pub(super) fn target_page_keys(target: &Target) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut used = target.used.clone();
    let mut extra = target.used_extra.clone();
    if let Some(levels) = &target.levels {
        for (level_used, level_extra) in &levels.group_tiles {
            used.extend(level_used);
            extra.extend(level_extra);
        }
    }
    (used, extra)
}

#[cfg(test)]
fn target_tiles(pages: &Pages, target: &Target) -> Option<(Vec<Tile>, Vec<Tile>)> {
    let (used, extra) = target_page_keys(target);
    let used = used
        .iter()
        .map(|key| pages.pages.get(key).map(|page| page.tile))
        .collect::<Option<Vec<_>>>()?;
    let extra = extra
        .iter()
        .map(|key| pages.extra_pages.get(key).map(|page| page.tile))
        .collect::<Option<Vec<_>>>()?;
    (used.len() + extra.len() == target.total as usize).then_some((used, extra))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn mapped_tiles_for(device: usize, resource: usize) -> Option<(Vec<(u32, u32)>, Vec<(u32, u32)>)> {
    let g = PAGES.lock().unwrap();
    let p = g.get(&device)?.as_ref()?;
    let target = p.targets.get(&resource)?;
    if !target.mapped {
        return None;
    }
    target_tiles(p, target)
}

/// Total free 64 KiB tiles currently ready across live `TilePool` heaps of the allocation class
/// used by sampled `level_pages` textures (`evictable = residency_priority::enabled()`).
/// Used by `ucl-local-reclaim` to retry coarsest-unmapped and small (`<= 256 KiB`) refused
/// level-paged textures directly out of existing free tiles without allocating a new pool heap.
pub(super) fn pages_evictable_free_tiles() -> usize {
    let want_evictable = super::super::residency_priority::enabled();
    let mut g = PAGES.lock().unwrap();
    let now = std::time::Instant::now();
    g.values_mut()
        .flatten()
        .map(|p| p.pool.ready_for_retry(want_evictable, now))
        .sum()
}

/// Map every tile of a standalone reserved texture (`res`) 1:1 onto a fresh dedicated `DEFAULT`
/// heap (`ALLOW_ONLY_NON_RT_DS_TEXTURES`), ordered on `dev`'s `vram` mapping queue so every
/// subsequent title submission automatically waits for the mapping via `vram::before_execute`.
/// Returns `(heap, bytes)` on success; `None` if `GetResourceTiling`, `CreateHeap`, or
/// `Pages` initialization fails.
pub(in crate::hle::d3d12x) unsafe fn map_dedicated_reserved_resource(
    dev: &ID3D12Device,
    res: &ID3D12Resource,
) -> Option<(ID3D12Heap, u64)> {
    let mut total_tiles = 0u32;
    dev.GetResourceTiling(res, Some(&mut total_tiles), None, None, None, 0, std::ptr::null_mut());
    if total_tiles == 0 {
        return None;
    }
    let bytes = (total_tiles as u64).checked_mul(PAGE as u64)?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let mut heap: Option<ID3D12Heap> = None;
    super::super::title_textures::own_work(|| dev.CreateHeap(&desc, &mut heap)).ok()?;
    let heap = heap?;
    {
        let mut g = lock_pages();
        let pages = g.entry(dev.as_raw() as usize).or_insert_with(|| Pages::new(dev)).as_mut()?;
        let _tiles = part(Part::Tiles);
        let coord = D3D12_TILED_RESOURCE_COORDINATE { Subresource: 0, ..Default::default() };
        let region = D3D12_TILE_REGION_SIZE { NumTiles: total_tiles, UseBox: false.into(), ..Default::default() };
        let flag = D3D12_TILE_RANGE_FLAG_NONE;
        let heap_off = 0u32;
        super::super::real::send_tile_mapping(&pages.queue, || {
            pages.queue.UpdateTileMappings(
                res,
                1,
                Some(&coord),
                Some(&region),
                &heap,
                1,
                Some(&flag),
                Some(&heap_off),
                Some(&total_tiles),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        });
        pages.value += 1;
        bump_submit_work_gen();
        if super::super::real::native_queue_signal(&pages.queue, &pages.fence, pages.value).is_err() {
            return None;
        }
    }
    if super::super::residency_priority::enabled() {
        super::super::residency_priority::set_heap(dev, &heap, super::super::residency_priority::ResidencyTier::High);
    }
    super::note_local_budget_default_alloc(dev, bytes);
    Some((heap, bytes))
}

/// Active page bytes, pool capacity and entirely empty cooled heaps in the same snapshot.
pub(in crate::hle::d3d12x) fn page_bytes_for(device: usize) -> (usize, usize, usize) {
    let g = PAGES.lock().unwrap();
    let Some(Some(p)) = g.get(&device) else { return (0, 0, 0) };
    let pages = p.pages.len().saturating_add(p.extra_pages.len()).saturating_mul(PAGE);
    let mut pools_pages = 0usize;
    let mut empty_pages = 0usize;
    for (h, tiles) in p.pool.free_by_heap.iter().enumerate() {
        if !p.pool.live.get(h).copied().unwrap_or(false) {
            continue;
        }
        let cap = p.pool.heap_cap(h, p.pool_pages);
        pools_pages = pools_pages.saturating_add(cap);
        if tiles.len() == cap {
            empty_pages = empty_pages.saturating_add(cap);
        }
    }
    (pages, pools_pages.saturating_mul(PAGE), empty_pages.saturating_mul(PAGE))
}

/// Live `(bytes, count)` of internal helper heaps (`zero_heap`, plus `placeholder_heap` only when
/// it is a distinct `ID3D12Heap`) owned by `Pages` on `device`.
pub(in crate::hle::d3d12x) fn helper_heap_stats_for(device: usize) -> (u64, u64) {
    let g = PAGES.lock().unwrap();
    let Some(Some(p)) = g.get(&device) else { return (0, 0) };
    let (mut bytes, mut count) = (0u64, 0u64);
    let zero_raw = p.zero_heap.as_ref().map(|(h, tiles)| {
        bytes = bytes.saturating_add((*tiles as u64).saturating_mul(PAGE as u64));
        count = count.saturating_add(1);
        h.as_raw()
    });
    if let Some((ph, ph_bytes)) = p.placeholder_heap.as_ref() {
        if zero_raw != Some(ph.as_raw()) {
            bytes = bytes.saturating_add(*ph_bytes);
            count = count.saturating_add(1);
        }
    }
    (bytes, count)
}

#[cfg(test)]
pub(super) fn held_unmaps_for(device: usize) -> usize {
    let g = PAGES.lock().unwrap();
    g.get(&device).and_then(Option::as_ref).map_or(0, |pages| pages.held_unmaps.len())
}

/// Pool/tile identities used by one mapped resource: title pages, then extra pages.
/// Unlike device-wide byte counts, these cannot shrink when unrelated idle targets expire.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn tile_mappings_for(device: usize, resource: usize) -> Option<(Vec<(u32, u32)>, Vec<(u32, u32)>)> {
    let g = PAGES.lock().unwrap();
    let p = g.get(&device)?.as_ref()?;
    let target = p.targets.get(&resource)?;
    if !target.mapped { return None; }
    target_tiles(p, target)
}

/// Distinct backing `(pool_heap, tile)` slots currently held across `resources` on `device`
/// (including partially mapped lazy-level textures). Unlike device-wide `page_bytes_for`, this
/// measures only the named resources and cannot drift when unrelated idle pages are swept.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn unique_mapped_tiles_for(device: usize, resources: &[usize]) -> usize {
    let g = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(p)) = g.get(&device) else { return 0 };
    let mut tiles = HashSet::new();
    for &res in resources {
        let Some(target) = p.targets.get(&res).filter(|t| t.mapped) else { continue };
        let (used, extra) = target_page_keys(target);
        for key in used {
            if let Some(page) = p.pages.get(&key) {
                tiles.insert(page.tile);
            }
        }
        for key in extra {
            if let Some(page) = p.extra_pages.get(&key) {
                tiles.insert(page.tile);
            }
        }
    }
    tiles.len()
}

/// (bytes of pages in use by tiled textures, bytes of pool heaps) – `UCL_ACTIVITY`
/// Who holds the target pages, for the activity log: the textures on them by kind, the pages
/// they stand for (shared pages count once for each texture on them) and the pages no texture
/// uses any more that wait to go back to the pools (`sweep_idle`).
pub fn page_owners() -> String {
    let g = PAGES.lock().unwrap();
    // (with every page, with pages by level): textures, pages held
    let mut kinds = [(0usize, 0usize); 2];
    let (mut pages, mut idle) = (0usize, 0usize);
    for p in g.values().flatten() {
        pages += p.pages.len() + p.extra_pages.len();
        idle += p.idle.len();
        for t in p.targets.values() {
            let k = if t.levels.is_none() { 0 } else { 1 };
            kinds[k].0 += 1;
            kinds[k].1 += t.used.len() + t.used_extra.len() + t.levels.as_ref().map_or(0, |l| l.mapped_tiles() as usize);
        }
    }
    let mb = |n: usize| n * PAGE >> 20;
    format!(
        "target pages by owner: {} textures with all their pages hold {} MB, {} sampled textures with pages by level hold {} MB (a shared page counts for each); {} MB of pages in all, {} MB of them idle",
        kinds[0].0, mb(kinds[0].1), kinds[1].0, mb(kinds[1].1), mb(pages), mb(idle)
    )
}

/// Breakdown of live and destroyed lazy sampled textures (`UCL_ACTIVITY=1` telemetry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LazyBreakdown {
    pub(super) live_total: usize,
    pub(super) live_zero_pages: usize,
    pub(super) live_zero_blocks_2m: u64,
    pub(super) live_paged: usize,
    pub(super) live_paged_blocks_2m: u64,
    pub(super) zero_untouched: usize,
    pub(super) zero_srv_only: usize,
    pub(super) zero_barrier: usize,
    pub(super) zero_copy: usize,
    pub(super) zero_write: usize,
    pub(super) size_lt_512k: usize,
    pub(super) size_512k_1m: usize,
    pub(super) size_1m_2m: usize,
    pub(super) size_ge_2m: usize,
    pub(super) destroyed_total: u64,
    pub(super) destroyed_zero_pages: u64,
    pub(super) destroyed_zero_blocks_2m: u64,
    pub(super) destroyed_untouched: u64,
    pub(super) destroyed_srv_only: u64,
}

impl LazyBreakdown {
    pub(super) fn record_live(&mut self, total_tiles: u32, mapped_tiles: u64, touch_mask: u8) {
        self.live_total += 1;
        let blocks_2m = total_tiles.div_ceil(32) as u64;
        if mapped_tiles == 0 {
            self.live_zero_pages += 1;
            self.live_zero_blocks_2m += blocks_2m;
            if touch_mask == 0 {
                self.zero_untouched += 1;
            } else if touch_mask == TOUCH_SRV {
                self.zero_srv_only += 1;
            }
            if touch_mask & TOUCH_BARRIER != 0 {
                self.zero_barrier += 1;
            }
            if touch_mask & TOUCH_COPY != 0 {
                self.zero_copy += 1;
            }
            if touch_mask & TOUCH_WRITE != 0 {
                self.zero_write += 1;
            }
        } else {
            self.live_paged += 1;
            self.live_paged_blocks_2m += blocks_2m;
        }
        let bytes = total_tiles as u64 * PAGE as u64;
        if bytes < 512 << 10 {
            self.size_lt_512k += 1;
        } else if bytes < 1 << 20 {
            self.size_512k_1m += 1;
        } else if bytes < 2 << 20 {
            self.size_1m_2m += 1;
        } else {
            self.size_ge_2m += 1;
        }
    }

    pub(super) fn format_line(&self) -> String {
        format!(
            "lazy sampled breakdown: live {} (0-page {} ~{}x2M, paged {} ~{}x2M); 0-page touches: untouched {}, srv-only {}, barrier {}, copy {}, write {}; sizes: <512K={} 512K-1M={} 1-2M={} >=2M={}; destroyed {} (0-page {} ~{}x2M, untouched {}, srv-only {})",
            self.live_total,
            self.live_zero_pages,
            self.live_zero_blocks_2m,
            self.live_paged,
            self.live_paged_blocks_2m,
            self.zero_untouched,
            self.zero_srv_only,
            self.zero_barrier,
            self.zero_copy,
            self.zero_write,
            self.size_lt_512k,
            self.size_512k_1m,
            self.size_1m_2m,
            self.size_ge_2m,
            self.destroyed_total,
            self.destroyed_zero_pages,
            self.destroyed_zero_blocks_2m,
            self.destroyed_untouched,
            self.destroyed_srv_only,
        )
    }
}

/// Periodic `UCL_TILE_TELEMETRY=1` breakdown of live and destroyed lazy sampled textures.
pub fn lazy_texture_breakdown() -> Option<String> {
    if !super::super::memory_report::tile_telemetry_enabled() {
        return None;
    }
    let mut b = LazyBreakdown::default();
    {
        let g = PAGES.lock().unwrap();
        for p in g.values().flatten() {
            for t in p.targets.values() {
                if let Some(l) = &t.levels {
                    b.record_live(t.total, l.mapped_tiles(), t.touch_mask);
                }
            }
        }
    }
    let dl = |k: usize| DESTROYED_LAZY_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    b.destroyed_total = dl(0);
    b.destroyed_zero_pages = dl(1);
    b.destroyed_untouched = dl(2);
    b.destroyed_srv_only = dl(3);
    b.destroyed_zero_blocks_2m = dl(4);
    if b.live_total == 0 && b.destroyed_total == 0 {
        return None;
    }
    Some(b.format_line())
}

pub fn page_bytes() -> (usize, usize) {
    let g = PAGES.lock().unwrap();
    g.values().flatten().fold((0, 0), |(used, pools), p| {
        let cap_pages: usize = p
            .pool
            .live
            .iter()
            .enumerate()
            .filter(|&(_, &live)| live)
            .map(|(h, _)| p.pool.heap_cap(h, p.pool_pages))
            .sum();
        (used + (p.pages.len() + p.extra_pages.len()) * PAGE, pools + cap_pages * PAGE)
    })
}

/// Temporary COM objects held alive until a draining-pool compaction copy fence completes.
#[allow(dead_code)]
struct PendingCompactionDrop {
    fence: CoolingFence,
    resources: Vec<ID3D12Resource>,
    alloc: Option<ID3D12CommandAllocator>,
    list: Option<ID3D12GraphicsCommandList>,
}

unsafe impl Send for PendingCompactionDrop {}

/// Cooldown and busy-backoff state for draining-pool compaction:
/// - Normal attempts (passing `COMPACTION_HANDOFF_GATE`) enforce `COMPACT_MIN_INTERVAL` (500 ms).
/// - Handoff-gate busy skips set only a brief `COMPACT_BUSY_BACKOFF` (50 ms) without burning the
///   full 500 ms attempt cooldown so background workers can retry promptly once the active
///   submission closes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CompactCooldownState {
    last_attempt: Option<std::time::Instant>,
    busy_until: Option<std::time::Instant>,
}

impl CompactCooldownState {
    pub(super) const fn new() -> Self {
        Self { last_attempt: None, busy_until: None }
    }

    pub(super) fn is_allowed(
        &self,
        now: std::time::Instant,
        min_interval: std::time::Duration,
    ) -> bool {
        if self.busy_until.is_some_and(|until| now < until) {
            return false;
        }
        self.last_attempt
            .is_none_or(|t| now.saturating_duration_since(t) >= min_interval)
    }

    pub(super) fn note_attempt(&mut self, now: std::time::Instant) {
        self.last_attempt = Some(now);
        self.busy_until = None;
    }

    pub(super) fn note_busy(&mut self, now: std::time::Instant, backoff: std::time::Duration) {
        self.busy_until = Some(now + backoff);
    }
}

static PENDING_COMPACTION_DROPS: Mutex<Vec<PendingCompactionDrop>> = Mutex::new(Vec::new());
static PENDING_COMPACTION_DROPS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static COMPACT_IN_FLIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_COMPACT_STATE: Mutex<CompactCooldownState> = Mutex::new(CompactCooldownState::new());
/// Draining-pool compaction telemetry: `[0]` heaps evacuated, `[1]` tiles migrated, `[2]` heap bytes freed.
static COMPACTION_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[allow(dead_code)]
pub(super) fn compaction_stats_snapshot() -> (u64, u64, u64) {
    (
        COMPACTION_STATS[0].load(std::sync::atomic::Ordering::Relaxed),
        COMPACTION_STATS[1].load(std::sync::atomic::Ordering::Relaxed),
        COMPACTION_STATS[2].load(std::sync::atomic::Ordering::Relaxed),
    )
}

#[allow(dead_code)]
pub(super) fn compaction_handoff_snapshot_counts() -> (u64, u64) {
    COMPACTION_HANDOFF_GATE.snapshot_counts()
}

/// Drop any temporary draining-pool compaction COM objects whose `CoolingFence` has completed on
/// the GPU, strictly outside every mutex.
pub(super) fn drain_completed_compaction_drops() {
    if PENDING_COMPACTION_DROPS_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let taken = {
        let mut g = PENDING_COMPACTION_DROPS.lock().unwrap_or_else(|e| e.into_inner());
        let v = std::mem::take(&mut *g);
        PENDING_COMPACTION_DROPS_COUNT.store(0, std::sync::atomic::Ordering::Release);
        v
    };
    let mut still_pending = Vec::new();
    let mut done = Vec::new();
    for item in taken {
        if item.fence.is_complete() {
            done.push(item);
        } else {
            still_pending.push(item);
        }
    }
    if !still_pending.is_empty() {
        let mut g = PENDING_COMPACTION_DROPS.lock().unwrap_or_else(|e| e.into_inner());
        g.extend(still_pending);
        PENDING_COMPACTION_DROPS_COUNT.store(g.len(), std::sync::atomic::Ordering::Release);
    }
    drop(done);
}

/// Outcome of one draining-pool compaction pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(dead_code)]
pub(super) struct CompactionOutcome {
    pub(super) heaps_evacuated: u64,
    pub(super) tiles_migrated: u64,
    pub(super) bytes_reclaimable: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CompactGroupPlan {
    pub(super) key: usize,
    pub(super) adopted: bool,
    pub(super) group_idx: usize,
    pub(super) sub: u32,
    pub(super) levels_range: std::ops::Range<u32>,
    pub(super) old_tiles: Vec<Tile>,
    pub(super) own_keys: Vec<usize>,
    pub(super) extra_keys: Vec<(usize, usize)>,
    pub(super) residency_gen: u64,
    pub(super) last_activity_ms: u64,
}

/// Whether every tile of a mip group resides strictly in `src_h` (non-empty). Mixed-heap groups
/// (`[H0, H1]`) MUST be rejected by draining-pool compaction so shadow `CopyTextureRegion` never
/// aliases and simultaneously reads/writes the same physical tile in a non-`src_h` heap.
#[inline]
pub(super) fn group_is_pure_single_heap(tiles: &[Tile], src_h: u32) -> bool {
    !tiles.is_empty() && tiles.iter().all(|&(h, _)| h == src_h)
}

/// Poll every `(fence, value)` mark until all complete (`completed != u64::MAX && completed >= value`)
/// or `timeout` elapses. Fails closed (`false`) on timeout or device-removed (`u64::MAX`).
pub(super) fn wait_cooling_marks_with<F>(
    marks: &[(F, u64)],
    timeout: std::time::Duration,
    mut completed: impl FnMut(&F) -> u64,
) -> bool {
    if marks.is_empty() {
        return true;
    }
    let start = std::time::Instant::now();
    loop {
        if marks.iter().all(|(f, v)| {
            let got = completed(f);
            got != u64::MAX && got >= *v
        }) {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Pre-copy drain for draining-pool compaction: signals a fresh fence on every active/retiring
/// queue of `dev_key` and waits up to `queue_wait` for BOTH all device queues AND `pages_mark`
/// (`pages.fence`) to complete. Returns `Some(state_gen)` on clean drain so the caller's
/// submission handoff gate can detect any queue registration/retirement change before the live
/// swap, or `None` (fail-closed) on unavailable queue snapshot, any signal error, device removal,
/// or incomplete drain within `queue_wait`. Strictly called outside `PAGES`.
unsafe fn drain_compaction_queues_and_pages_fence(
    dev: &ID3D12Device,
    dev_key: usize,
    pages_mark: (ID3D12Fence, u64),
    queue_wait: std::time::Duration,
) -> Option<u64> {
    if dev.GetDeviceRemovedReason().is_err() {
        return None;
    }
    let (mut marks, state_gen) = signal_device_queues_cooling_fences_with_gen(dev, dev_key)?;
    marks.push(pages_mark);
    let done = wait_cooling_marks_with(&marks, queue_wait, |f| {
        super::super::real::native_fence_completed(f)
    });
    (done && dev.GetDeviceRemovedReason().is_ok()).then_some(state_gen)
}

/// Non-blocking check that `SHARED_VIEW_EPOCHS` has no reserved, in-flight, or poisoned
/// shared-view submissions (drops retired receipts outside the epoch lock).
fn shared_view_epochs_quiescent_nonblocking() -> bool {
    if !srv_tracking_enabled() {
        return true;
    }
    let (quiescent, retired) = match SHARED_VIEW_EPOCHS.try_lock() {
        Ok(mut g) => {
            let retired = g.sweep_extracting(super::super::alloc_pool::SubmissionReceipt::is_complete);
            (!g.poisoned && g.pending.is_empty(), retired)
        }
        Err(_) => return false,
    };
    drop(retired);
    quiescent
}

/// Exclusive non-blocking queue-turn gate used by [`run_compaction_under_handoff_gate_with`].
pub(super) trait CompactionQueueTurnGate {
    fn try_with_turns<R>(&mut self, f: impl FnOnce() -> R) -> Option<R>;
}

struct QueueSubmitTurnGate<'a>(&'a [usize]);

impl CompactionQueueTurnGate for QueueSubmitTurnGate<'_> {
    fn try_with_turns<R>(&mut self, f: impl FnOnce() -> R) -> Option<R> {
        super::super::queue_submit::try_with_all(self.0.iter().copied(), f)
    }
}

/// Shared submission handoff gate for draining-pool compaction:
/// 1. Checks `gate` is still clean since `handoff_snap` (zero consumers entered `before_execute`
///    or hold an active post-`before_execute` handoff window), `queue_state_gen == expected_qgen`,
///    and no deferred queues are held.
/// 2. Acquires the non-blocking exclusive queue-turn gate (`turn_gate`).
/// 3. Re-verifies `gate`, `queue_state_gen`, held queues, shared-view quiescence, and idle-queue
///    proof (`verify_queues_idle`) strictly inside the held queue-turn gate BEFORE invoking
///    `run_swap`, failing closed (`None`) whenever a delayed consumer entered between snapshot and
///    live swap.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_compaction_under_handoff_gate_with<G: CompactionQueueTurnGate, T>(
    gate: &CompactionHandoffGate,
    handoff_snap: u64,
    expected_qgen: u64,
    mut current_qgen: impl FnMut() -> u64,
    mut has_held_queues: impl FnMut() -> bool,
    mut shared_views_quiescent: impl FnMut() -> bool,
    mut turn_gate: G,
    mut verify_queues_idle: impl FnMut() -> bool,
    run_swap: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if !gate.is_still_clean(handoff_snap) || current_qgen() != expected_qgen || has_held_queues() {
        return None;
    }
    turn_gate
        .try_with_turns(|| {
            if !gate.is_still_clean(handoff_snap)
                || current_qgen() != expected_qgen
                || has_held_queues()
                || !shared_views_quiescent()
                || !verify_queues_idle()
                || !gate.is_still_clean(handoff_snap)
            {
                return None;
            }
            run_swap()
        })
        .flatten()
}

/// Outcome of attempting to clear a post-swap compaction signal-failure unordered latch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CompactionSyncRecovery {
    /// Latch was not armed; normal fast-path sync applies.
    Clean,
    /// Fresh verified `Signal` on `pages.fence` succeeded and advanced `pages_value` to `val`;
    /// callers must emit a covering GPU `Wait(pages.fence, val)` before consuming switched tiles.
    Resignaled(u64),
    /// Fresh `pages.fence` `Signal` failed, so a synchronous CPU/GPU drain of `pages.queue` proved
    /// the copy and live tile remap already completed on the GPU before clearing the latch.
    DrainedSynchronously,
    /// Both verified `Signal` and synchronous drain failed; latch stays armed so
    /// `current_submit_work_gen()` remains `0` and subsequent submits/compactions stay guarded.
    StillUnordered,
}

/// Pure recovery state machine for a `TilePool` latched unordered by a post-swap `pages.fence`
/// signal failure: attempts fresh verified `Signal(*pages_value + 1)` first, then synchronous
/// CPU/GPU drain of `pages.queue`, keeping the latch armed (`current_submit_work_gen() == 0`) if
/// neither succeeds.
pub(super) fn recover_compaction_sync_unordered_with(
    pool: &mut TilePool,
    pages_value: &mut u64,
    try_resignal: impl FnOnce(u64) -> bool,
    try_sync_drain: impl FnOnce() -> bool,
) -> CompactionSyncRecovery {
    if !pool.is_compaction_sync_unordered() {
        return CompactionSyncRecovery::Clean;
    }
    let next_val = pages_value.saturating_add(1);
    if try_resignal(next_val) {
        *pages_value = next_val;
        pool.clear_compaction_sync_unordered();
        bump_submit_work_gen();
        return CompactionSyncRecovery::Resignaled(next_val);
    }
    if try_sync_drain() {
        pool.clear_compaction_sync_unordered();
        bump_submit_work_gen();
        return CompactionSyncRecovery::DrainedSynchronously;
    }
    CompactionSyncRecovery::StillUnordered
}

/// Pure testable final submission-turn VRAM ordering verifier: recovers an unordered pool via
/// `try_resignal` or `try_sync_drain` (failing closed with `false` if `StillUnordered`), then
/// reserves and issues a covering GPU `Wait(pages_value)` with automatic `waited[queue_key]`
/// rollback on `Wait` failure so retrying the exact same fence value re-issues `Wait` and never
/// permits an unguarded `ExecuteCommandLists`.
#[cfg(test)]
pub(super) fn verify_pages_ordered_for_submit_with(
    pool: &mut TilePool,
    pages_value: &mut u64,
    waited: &mut HashMap<usize, u64>,
    queue_key: usize,
    try_resignal: impl FnOnce(u64) -> bool,
    try_sync_drain: impl FnOnce() -> bool,
    try_wait: impl FnOnce(u64) -> bool,
) -> bool {
    if pool.is_compaction_sync_unordered() {
        match recover_compaction_sync_unordered_with(pool, pages_value, try_resignal, try_sync_drain) {
            CompactionSyncRecovery::Clean
            | CompactionSyncRecovery::Resignaled(_)
            | CompactionSyncRecovery::DrainedSynchronously => {}
            CompactionSyncRecovery::StillUnordered => return false,
        }
    }
    let Some(previous) = reserve_page_wait_with_prev(waited, queue_key, *pages_value) else {
        return true;
    };
    if try_wait(*pages_value) {
        true
    } else {
        rollback_page_wait(waited, queue_key, *pages_value, previous);
        false
    }
}

/// Production final submission-turn VRAM ordering verifier invoked from `real.rs` strictly inside
/// `queue_submit::with(queue_raw)` BEFORE native `ExecuteCommandLists`.
///
/// Lock order: caller holds `queue_submit(queue_raw)`. This verifier NEVER acquires
/// `vram::wait_gate.serial` (avoiding `wait_gate.serial -> queue_submit` inversion); it acquires
/// `PAGES` only briefly (`queue_submit(title_queue) -> PAGES -> queue_submit(pages.queue)`) and
/// drops `PAGES` before any synchronous private-fence drain or re-entrant `native_queue_wait`.
pub(super) unsafe fn verify_pages_ordered_for_submit_raw(queue_raw: *mut c_void) -> bool {
    let queue_key = queue_raw as usize;
    let Some(queue) = ID3D12CommandQueue::from_raw_borrowed(&queue_raw) else {
        return false;
    };
    let mut dev: Option<ID3D12Device> = None;
    if queue.GetDevice(&mut dev).is_err() {
        return false;
    }
    let Some(dev) = dev else {
        return false;
    };
    let dev_key = dev.as_raw() as usize;

    // Phase 1: check per-device `compaction_sync_unordered` under `PAGES`. Try non-blocking
    // verified `Signal(pages.value + 1)` first; if that fails, drop `PAGES` before issuing a
    // synchronous private-fence drain on `pages.queue`.
    let drain_target: Option<(ID3D12CommandQueue, u64)> = {
        let mut g = lock_pages();
        match g.get_mut(&dev_key) {
            Some(Some(pages)) => {
                if pages.pool.is_compaction_sync_unordered() {
                    let q_ref = &pages.queue;
                    let f_ref = &pages.fence;
                    match recover_compaction_sync_unordered_with(
                        &mut pages.pool,
                        &mut pages.value,
                        |next| super::super::real::native_queue_signal(q_ref, f_ref, next).is_ok(),
                        || false,
                    ) {
                        CompactionSyncRecovery::Clean
                        | CompactionSyncRecovery::Resignaled(_)
                        | CompactionSyncRecovery::DrainedSynchronously => None,
                        CompactionSyncRecovery::StillUnordered => {
                            Some((pages.queue.clone(), pages.pool.compaction_unordered_gen()))
                        }
                    }
                } else {
                    None
                }
            }
            _ => {
                super::super::real::clear_vram_wait_failed(queue_key);
                return true;
            }
        }
    };

    if let Some((pages_queue, unordered_gen)) = drain_target {
        let drained = dev.GetDeviceRemovedReason().is_ok()
            && dev
                .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
                .ok()
                .is_some_and(|drain_fence| {
                    super::super::real::native_queue_signal(&pages_queue, &drain_fence, 1).is_ok()
                        && crate::gpu::fence::wait(&drain_fence, 1, &dev, None, 2_000).is_ok()
                        && dev.GetDeviceRemovedReason().is_ok()
                });
        if !drained {
            return false;
        }
        let mut g = lock_pages();
        if let Some(Some(pages)) = g.get_mut(&dev_key) {
            if pages.pool.compaction_unordered_gen() == unordered_gen {
                pages.pool.clear_compaction_sync_unordered();
                bump_submit_work_gen();
            }
        }
    }

    // Phase 2: re-check per-device unordered status and reserve a covering `Wait(pages.fence, val)`
    // under `PAGES`, rolling back on failure so retries for the exact same value re-issue `Wait`.
    let wait_req: Option<(ID3D12Fence, u64, Option<u64>)> = {
        let mut g = lock_pages();
        match g.get_mut(&dev_key) {
            Some(Some(pages)) => {
                if pages.pool.is_compaction_sync_unordered() {
                    return false;
                }
                let value = pages.value;
                reserve_page_wait_with_prev(&mut pages.waited, queue_key, value)
                    .map(|previous| (pages.fence.clone(), value, previous))
            }
            _ => {
                super::super::real::clear_vram_wait_failed(queue_key);
                return true;
            }
        }
    };

    if let Some((fence, value, previous)) = wait_req {
        if super::super::real::native_queue_wait(queue, &fence, value).is_ok() {
            super::super::list_x::note_internal_wait(queue_key, "texture page mappings", &fence, value);
        } else {
            let mut g = lock_pages();
            if let Some(Some(pages)) = g.get_mut(&dev_key) {
                if pages.fence.as_raw() == fence.as_raw() {
                    rollback_page_wait(&mut pages.waited, queue_key, value, previous);
                }
            }
            super::super::real::note_vram_wait_failed(queue_key);
            return false;
        }
    }

    super::super::real::clear_vram_wait_failed(queue_key);
    true
}

/// Pure Step-1 planner for draining-pool compaction: verifies EVERY live tile in `cand.heap`
/// belongs exclusively to cold, single-owner, read-only mapped `Levels` groups whose tiles all
/// reside strictly inside `cand.heap` (`group_is_pure_single_heap`). Rejects mixed-heap groups
/// cleanly (`None`) so shadow copies can never self-overlap.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_draining_heap_compaction(
    cand: DrainingHeapCandidate,
    pages_map: &HashMap<usize, Page>,
    extra_pages: &HashMap<(usize, usize), Page>,
    gpu_pages: &HashSet<usize>,
    targets: &HashMap<usize, Target>,
    mapped_dirty: &MappedDirtySet,
    target_adopted: impl Fn(usize, usize) -> bool,
    now_ms: u64,
) -> Option<Vec<CompactGroupPlan>> {
    let src_h = cand.heap;
    let mut own_in_heap: HashSet<usize> = HashSet::new();
    let mut extra_in_heap: HashSet<(usize, usize)> = HashSet::new();
    for (&pk, pg) in pages_map {
        if pg.tile.0 == src_h {
            if pg.users != 1 || pg.idle_since.is_some() || gpu_pages.contains(&pk) {
                return None;
            }
            own_in_heap.insert(pk);
        }
    }
    for (&ek, pg) in extra_pages {
        if pg.tile.0 == src_h {
            if pg.users != 1 || pg.idle_since.is_some() {
                return None;
            }
            extra_in_heap.insert(ek);
        }
    }
    if own_in_heap.is_empty() && extra_in_heap.is_empty() {
        return None;
    }
    if own_in_heap.len().saturating_add(extra_in_heap.len()) != cand.live_tiles {
        return None;
    }
    let mut plans: Vec<CompactGroupPlan> = Vec::new();
    let mut covered_own = 0usize;
    let mut covered_extra = 0usize;
    for (&key, t) in targets {
        if !t.mapped || mapped_dirty.contains(&key) {
            continue;
        }
        if t.used.iter().any(|pk| own_in_heap.contains(pk))
            || t.used_extra.iter().any(|ek| extra_in_heap.contains(ek))
        {
            return None;
        }
        let Some(lv) = t.levels.as_ref() else { continue };
        let touches = lv.group_tiles.iter().any(|(u, ue)| {
            u.iter().any(|pk| own_in_heap.contains(pk)) || ue.iter().any(|ek| extra_in_heap.contains(ek))
        });
        if !touches {
            continue;
        }
        if lv.gpu_written
            || lv.owed != 0
            || lv.pending_evict_cutoff != 0
            || lv.width == 0
            || lv.height == 0
            || now_ms.saturating_sub(lv.last_activity_ms) < COMPACT_MIN_COLD_MS
        {
            return None;
        }
        let adopted = target_adopted(key, t.va);
        for (k, grp) in lv.groups.iter().enumerate() {
            if !grp.3 {
                continue;
            }
            let (ref u, ref ue) = lv.group_tiles[k];
            let own_hits = u.iter().filter(|pk| own_in_heap.contains(pk)).count();
            let extra_hits = ue.iter().filter(|ek| extra_in_heap.contains(ek)).count();
            if own_hits == 0 && extra_hits == 0 {
                continue;
            }
            let mut old_tiles = Vec::with_capacity(u.len() + ue.len());
            for &pk in u {
                let pg = pages_map.get(&pk)?;
                old_tiles.push(pg.tile);
            }
            for &ek in ue {
                let pg = extra_pages.get(&ek)?;
                old_tiles.push(pg.tile);
            }
            if old_tiles.len() != grp.2 as usize || !group_is_pure_single_heap(&old_tiles, src_h) {
                return None;
            }
            covered_own += own_hits;
            covered_extra += extra_hits;
            plans.push(CompactGroupPlan {
                key,
                adopted,
                group_idx: k,
                sub: grp.0,
                levels_range: lv.levels_of(k),
                old_tiles,
                own_keys: u.clone(),
                extra_keys: ue.clone(),
                residency_gen: lv.residency_gen,
                last_activity_ms: lv.last_activity_ms,
            });
        }
    }
    if covered_own != own_in_heap.len() || covered_extra != extra_in_heap.len() || plans.is_empty() {
        return None;
    }
    Some(plans)
}

/// Pair every pure-`src_h` group in `plans` with physically disjoint destination tiles (`dst.0 != src_h`).
/// Fails closed (`None`) if any group is mixed-heap, any destination tile lands in `src_h`, or tile
/// counts mismatch.
pub(super) fn build_compaction_tile_swaps(
    plans: &[CompactGroupPlan],
    src_h: u32,
    dst_tiles: &[Tile],
) -> Option<(Vec<Vec<Tile>>, Vec<Tile>, Vec<(PageKey, Tile)>)> {
    let mut dst_iter = dst_tiles.iter().copied();
    let mut group_new_tiles: Vec<Vec<Tile>> = Vec::with_capacity(plans.len());
    let mut old_tiles_to_cool: Vec<Tile> = Vec::with_capacity(dst_tiles.len());
    let mut page_updates: Vec<(PageKey, Tile)> = Vec::with_capacity(dst_tiles.len());
    for p in plans {
        if !group_is_pure_single_heap(&p.old_tiles, src_h) {
            return None;
        }
        let own_len = p.own_keys.len();
        if p.old_tiles.len() != own_len.saturating_add(p.extra_keys.len()) {
            return None;
        }
        let mut new_tiles = Vec::with_capacity(p.old_tiles.len());
        for (idx, &tile) in p.old_tiles.iter().enumerate() {
            let new_tile = dst_iter.next()?;
            if tile.0 != src_h || new_tile.0 == src_h {
                return None;
            }
            old_tiles_to_cool.push(tile);
            let pk = if idx < own_len {
                PageKey::Own(p.own_keys[idx])
            } else {
                let ek = p.extra_keys[idx - own_len];
                PageKey::Extra(ek.0, ek.1)
            };
            page_updates.push((pk, new_tile));
            new_tiles.push(new_tile);
        }
        group_new_tiles.push(new_tiles);
    }
    if dst_iter.next().is_some() {
        return None;
    }
    Some((group_new_tiles, old_tiles_to_cool, page_updates))
}

/// Retire evacuated `old_tiles` after compaction: when a verified GPU `combined_fence` covers both
/// `pages.queue` and every active/retiring title queue, push fenced cooling entries; when completion
/// proof is missing (`None`), NEVER fall back to wall-clock `push_cooling` — quarantine the tiles
/// off the free list until device teardown. Returns `true` iff fenced cooling was armed.
pub(super) fn finalize_compacted_old_tiles(
    pool: &mut TilePool,
    old_tiles: &[Tile],
    now: std::time::Instant,
    combined_fence: Option<&CoolingFence>,
) -> bool {
    match combined_fence {
        Some(f) => {
            for &old_tile in old_tiles {
                pool.push_cooling_fenced(old_tile, now, f.clone());
            }
            true
        }
        None => {
            pool.quarantine_tiles(old_tiles);
            false
        }
    }
}

/// Abort handler when the post-swap `pages.fence` `Signal` fails after `ExecuteCommandLists` and
/// live `UpdateTileMappings` were already submitted: quarantines BOTH `old_tiles` and `new_tiles`
/// off the free list until device teardown, locks `src_h` against fresh allocations, and arms the
/// `compaction_sync_unordered` recovery latch so `current_submit_work_gen()` returns `0` and
/// subsequent submits/syncs force verified `Signal` + `Wait` or synchronous GPU-drain recovery.
pub(super) fn abort_compaction_post_swap_signal_failure(
    pool: &mut TilePool,
    src_h: u32,
    old_tiles: &[Tile],
    new_tiles: &[Tile],
) {
    pool.quarantine_tiles(old_tiles);
    pool.quarantine_tiles(new_tiles);
    pool.lock_draining_heap(src_h);
    pool.arm_compaction_sync_unordered();
}

/// Safe draining-pool compaction (`UCL_VRAM_POOL_COMPACT=1`, default OFF): finds fragmented local
/// pools (`>= 75%` free, `0 < live_tiles <= 64`) whose remaining live tiles belong exclusively to
/// cold, single-owner, read-only, pure-single-heap mapped `Levels` groups, snapshots
/// `COMPACTION_HANDOFF_GATE` BEFORE running O(N) planning or creating shadow COM objects, drains
/// all active/retiring title queues and `pages.fence` before copying, migrates those tiles into
/// denser existing pools via shadow `COMMON`-state reserved resources (`CopyTextureRegion`
/// bracketed by global aliasing barriers) + `UpdateTileMappings` on `pages.queue`, publishes a
/// verified post-swap `pages.fence` wait, locks the drained heap against re-allocation, and stamps
/// old tiles behind a GPU `CoolingFence` (quarantining off the free list on any signal failure).
enum CompactOneResult {
    Evacuated(usize, u64),
    HandoffBusy,
    NoWork,
}

pub(super) unsafe fn compact_draining_pools_with_deadline(
    dev: &ID3D12Device,
    dev_key: usize,
    queue_wait: std::time::Duration,
    pass_deadline: Option<std::time::Instant>,
) -> CompactionOutcome {
    drain_completed_compaction_drops();
    if !vram_pool_compact_enabled() || dev.GetDeviceRemovedReason().is_err() {
        return CompactionOutcome::default();
    }
    if COMPACT_IN_FLIGHT
        .compare_exchange(
            false,
            true,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        )
        .is_err()
    {
        return CompactionOutcome::default();
    }
    struct InFlightGuard;
    impl Drop for InFlightGuard {
        fn drop(&mut self) {
            COMPACT_IN_FLIGHT.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    let _in_flight = InFlightGuard;

    let now = std::time::Instant::now();
    if pass_deadline.is_some_and(|dl| now >= dl) {
        return CompactionOutcome::default();
    }
    let slack_over_cap = {
        let g = lock_pages();
        g.get(&dev_key)
            .and_then(Option::as_ref)
            .is_some_and(Pages::target_slack_over_cap)
    };
    let policy = CompactionThresholdPolicy::for_slack_over_cap(slack_over_cap);
    {
        let state = LAST_COMPACT_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if !state.is_allowed(now, policy.min_interval) {
            return CompactionOutcome::default();
        }
    }

    let deadline = match pass_deadline {
        Some(dl) => dl.min(now + queue_wait),
        None => now + queue_wait,
    };
    let mut outcome = CompactionOutcome::default();
    let mut saw_busy = false;
    let mut made_attempt = false;
    for _ in 0..policy.max_heaps_per_pass {
        if dev.GetDeviceRemovedReason().is_err() {
            break;
        }
        let rem_wait = deadline.saturating_duration_since(std::time::Instant::now());
        if rem_wait.is_zero() {
            break;
        }
        match compact_one_draining_heap(dev, dev_key, now, rem_wait, deadline, policy) {
            CompactOneResult::Evacuated(migrated, heap_bytes) => {
                made_attempt = true;
                outcome.heaps_evacuated += 1;
                outcome.tiles_migrated = outcome.tiles_migrated.saturating_add(migrated as u64);
                outcome.bytes_reclaimable = outcome.bytes_reclaimable.saturating_add(heap_bytes);
            }
            CompactOneResult::HandoffBusy => {
                saw_busy = true;
                break;
            }
            CompactOneResult::NoWork => {
                made_attempt = true;
                break;
            }
        }
    }
    {
        let mut state = LAST_COMPACT_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if made_attempt {
            state.note_attempt(now);
        } else if saw_busy {
            state.note_busy(std::time::Instant::now(), COMPACT_BUSY_BACKOFF);
        }
    }
    if outcome.heaps_evacuated > 0 {
        let total_heaps = COMPACTION_STATS[0].fetch_add(outcome.heaps_evacuated, std::sync::atomic::Ordering::Relaxed)
            + outcome.heaps_evacuated;
        let total_tiles = COMPACTION_STATS[1].fetch_add(outcome.tiles_migrated, std::sync::atomic::Ordering::Relaxed)
            + outcome.tiles_migrated;
        let total_bytes = COMPACTION_STATS[2].fetch_add(outcome.bytes_reclaimable, std::sync::atomic::Ordering::Relaxed)
            + outcome.bytes_reclaimable;
        if total_heaps <= 8 || total_heaps.is_power_of_two() {
            let (snap_ok, snap_busy) = COMPACTION_HANDOFF_GATE.snapshot_counts();
            crate::xlog_info!(
                "D3D12.X: draining-pool compaction: evacuated {} heap(s) ({} tiles -> {} MiB reclaimable; cumulative {} heaps, {} tiles, {} MiB; handoff snap ok={}, busy={})",
                outcome.heaps_evacuated,
                outcome.tiles_migrated,
                outcome.bytes_reclaimable >> 20,
                total_heaps,
                total_tiles,
                total_bytes >> 20,
                snap_ok,
                snap_busy,
            );
        }
    }
    outcome
}

/// Pure Step-2 shadow-resource eligibility check for draining-pool compaction: only single-sample,
/// single-slice 2D textures with a valid mip range can be copied via temporary shadow resources.
#[inline]
pub(super) fn is_compaction_shadow_desc_eligible(rdesc: &D3D12_RESOURCE_DESC, levels_end: u32) -> bool {
    rdesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && rdesc.DepthOrArraySize == 1
        && rdesc.SampleDesc.Count == 1
        && rdesc.MipLevels > 0
        && levels_end <= rdesc.MipLevels as u32
}

/// Return the next draining-pool compaction candidate whose heap has not been rejected in Step 2,
/// along with the remaining tail slice so callers advance without head-of-line starvation.
#[inline]
pub(super) fn select_next_unskipped_compaction_candidate<'a>(
    candidates: &'a [DrainingHeapCandidate],
    skipped_heaps: &std::collections::HashSet<u32>,
) -> Option<(&'a DrainingHeapCandidate, &'a [DrainingHeapCandidate])> {
    let idx = candidates.iter().position(|c| !skipped_heaps.contains(&c.heap))?;
    Some((&candidates[idx], &candidates[idx + 1..]))
}

unsafe fn compact_one_draining_heap(
    dev: &ID3D12Device,
    dev_key: usize,
    now: std::time::Instant,
    queue_wait: std::time::Duration,
    deadline: std::time::Instant,
    policy: CompactionThresholdPolicy,
) -> CompactOneResult {
    let now_ms = live_evict_clock_ms();

    // Step 0: O(num_heaps) fast check under `PAGES` whether any draining candidate heap exists at
    // all, avoiding touching `COMPACTION_HANDOFF_GATE` on empty/healthy pools.
    let has_candidate = {
        let mut g = lock_pages();
        let Some(Some(pages)) = g.get_mut(&dev_key) else {
            return CompactOneResult::NoWork;
        };
        if pages.pool.is_compaction_sync_unordered() {
            return CompactOneResult::NoWork;
        }
        pages.pool.drain_cooling(now);
        !pages
            .pool
            .draining_compaction_candidates_with_policy(pages.pool_pages, policy)
            .is_empty()
    };
    if !has_candidate {
        return CompactOneResult::NoWork;
    }

    // Step 0.5: Snapshot `COMPACTION_HANDOFF_GATE` STRICTLY BEFORE O(N) target/page planning
    // (Step 1) and shadow COM resource / command list creation (Step 2). When a title submission
    // holds the handoff gate, bail immediately in O(1) with zero lock/COM churn and without
    // burning the full 500 ms compaction cooldown.
    let Some(handoff_snap) = COMPACTION_HANDOFF_GATE.try_snapshot() else {
        let (snap_ok, snap_busy) = COMPACTION_HANDOFF_GATE.snapshot_counts();
        if snap_busy <= 4 || snap_busy.is_power_of_two() {
            crate::xlog_info!(
                "D3D12.X: draining-pool compaction: deferred before plan/COM setup (handoff gate busy: snap ok={}, busy={})",
                snap_ok,
                snap_busy,
            );
        }
        return CompactOneResult::HandoffBusy;
    };

    // Retry Step 1 -> Step 2 across draining candidates while skipping any heap whose Step-2
    // lease/desc/shadow setup was rejected, avoiding head-of-line starvation of compactable heaps
    // behind a cubemap/array texture or transient reserved-resource failure.
    let mut skipped_heaps: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let step12_deadline = deadline.min(std::time::Instant::now() + COMPACT_MAX_WALL_DEFAULT);
    let (candidate, plans, unadopted_leased, shadows, pages_queue_raw) = loop {
        if std::time::Instant::now() >= deadline || dev.GetDeviceRemovedReason().is_err() {
            return CompactOneResult::NoWork;
        }
        // Step 1: Under `PAGES`, pick the cheapest draining candidate heap whose EVERY live page
        // belongs exclusively to a cold, single-owner, read-only, pure-single-heap mapped `Levels` group.
        let step1 = {
            let mut g = lock_pages();
            let Some(Some(pages)) = g.get_mut(&dev_key) else {
                return CompactOneResult::NoWork;
            };
            if pages.pool.is_compaction_sync_unordered() {
                return CompactOneResult::NoWork;
            }
            if !COMPACTION_HANDOFF_GATE.is_still_clean(handoff_snap) {
                return CompactOneResult::HandoffBusy;
            }
            let pages_q_raw = pages.queue.as_raw() as usize;
            let candidates = pages
                .pool
                .draining_compaction_candidates_with_policy(pages.pool_pages, policy);
            let mut chosen = None;
            let mut remaining = candidates.as_slice();
            while let Some((&cand, rest)) =
                select_next_unskipped_compaction_candidate(remaining, &skipped_heaps)
            {
                remaining = rest;
                if std::time::Instant::now() >= step12_deadline {
                    break;
                }
                if !COMPACTION_HANDOFF_GATE.is_still_clean(handoff_snap) {
                    return CompactOneResult::HandoffBusy;
                }
                let Some(plans) = plan_draining_heap_compaction(
                    cand,
                    &pages.pages,
                    &pages.extra_pages,
                    &pages.gpu_pages,
                    &pages.targets,
                    &pages.mapped_dirty,
                    |key, va| pages.target_meta(key, va).adopted,
                    now_ms,
                ) else {
                    continue;
                };
                let mut unadopted: HashMap<usize, ID3D12Resource> = HashMap::new();
                let mut adopted: Vec<usize> = Vec::new();
                let mut lease_ok = true;
                for p in &plans {
                    if !p.adopted {
                        if !unadopted.contains_key(&p.key) {
                            let raw = p.key as *mut c_void;
                            if let Some(res) = ID3D12Resource::from_raw_borrowed(&raw).cloned() {
                                unadopted.insert(p.key, res);
                            } else {
                                lease_ok = false;
                                break;
                            }
                        }
                    } else if !adopted.contains(&p.key) {
                        adopted.push(p.key);
                    }
                }
                if lease_ok {
                    chosen = Some((cand, plans, unadopted, adopted, pages_q_raw));
                    break;
                }
            }
            chosen
        };
        let Some((candidate, plans, mut unadopted_leased, adopted_keys, pages_queue_raw)) = step1 else {
            return CompactOneResult::NoWork;
        };

        // Step 2: Strictly outside `PAGES`, lease adopted COM targets, create shadow `COMMON`-state
        // reserved resources + direct command allocator/list, and record + close the shadow copy list
        // before draining queues or holding queue turns.
        if !COMPACTION_HANDOFF_GATE.is_still_clean(handoff_snap) {
            drop(unadopted_leased);
            return CompactOneResult::HandoffBusy;
        }
        for (k, res) in lease_adopted_page_targets(&adopted_keys) {
            unadopted_leased.insert(k, res);
        }
        if dev.GetDeviceRemovedReason().is_err() || std::time::Instant::now() >= deadline {
            drop(unadopted_leased);
            return CompactOneResult::NoWork;
        }
        if plans.iter().any(|p| !unadopted_leased.contains_key(&p.key)) {
            drop(unadopted_leased);
            skipped_heaps.insert(candidate.heap);
            continue;
        }

        let mut shadows: HashMap<usize, (ID3D12Resource, ID3D12Resource)> = HashMap::new();
        let mut step2_rejected = false;
        for p in &plans {
            let res = &unadopted_leased[&p.key];
            let mut rdesc = res.GetDesc();
            if !is_compaction_shadow_desc_eligible(&rdesc, p.levels_range.end) {
                step2_rejected = true;
                break;
            }
            if shadows.contains_key(&p.key) {
                continue;
            }
            rdesc.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
            rdesc.Flags = D3D12_RESOURCE_FLAG_NONE;
            let Ok(tmp_src) = super::super::real::native_create_reserved_resource(
                dev,
                &rdesc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
            ) else {
                step2_rejected = true;
                break;
            };
            let Ok(tmp_dst) = super::super::real::native_create_reserved_resource(
                dev,
                &rdesc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
            ) else {
                step2_rejected = true;
                break;
            };
            shadows.insert(p.key, (tmp_src, tmp_dst));
        }
        if step2_rejected {
            drop(shadows);
            drop(unadopted_leased);
            skipped_heaps.insert(candidate.heap);
            continue;
        }
        break (candidate, plans, unadopted_leased, shadows, pages_queue_raw);
    };

    let alloc: ID3D12CommandAllocator = match super::super::title_textures::own_work(|| {
        dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
    }) {
        Ok(a) => a,
        Err(_) => {
            drop(shadows);
            drop(unadopted_leased);
            return CompactOneResult::NoWork;
        }
    };
    let list: ID3D12GraphicsCommandList = match super::super::title_textures::own_work(|| {
        dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
    }) {
        Ok(l) => l,
        Err(_) => {
            drop(alloc);
            drop(shadows);
            drop(unadopted_leased);
            return CompactOneResult::NoWork;
        }
    };

    // Record shadow `CopyTextureRegion` commands bracketed by global `ALIASING` barriers and
    // close the command list BEFORE draining queues or issuing any `UpdateTileMappings` so any
    // `Close()` failure aborts cleanly with zero GPU submissions and zero queue-turn hold time.
    let global_aliasing_barrier = || D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                pResourceAfter: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    list.ResourceBarrier(&[global_aliasing_barrier()]);
    for p in &plans {
        let (ref tmp_src, ref tmp_dst) = shadows[&p.key];
        for sub in p.levels_range.clone() {
            let mut src_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(tmp_src.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
            };
            let mut dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(tmp_dst.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
            };
            if check_deferred_placeholder_enabled() {
                let ltype = list.GetType().0;
                check_pc_resource_not_placeholder("vram::compact", ltype, "dst", tmp_dst.as_raw() as usize);
                check_pc_resource_not_placeholder("vram::compact", ltype, "src", tmp_src.as_raw() as usize);
            }
            list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            std::mem::ManuallyDrop::drop(&mut dst_loc.pResource);
            std::mem::ManuallyDrop::drop(&mut src_loc.pResource);
        }
    }
    list.ResourceBarrier(&[global_aliasing_barrier()]);
    let Some(cmd) = list.Close().ok().and_then(|_| list.cast::<ID3D12CommandList>().ok()) else {
        drop(list);
        drop(alloc);
        drop(shadows);
        drop(unadopted_leased);
        return CompactOneResult::NoWork;
    };

    // Step 2.5: Re-verify the pre-plan handoff snapshot is STILL clean, then strictly outside
    // `PAGES` and BEFORE issuing ANY `UpdateTileMappings`, signal and wait for ALL active/retiring
    // queues AND `pages.fence` to drain completely. Fails closed on any intervening consumer
    // handoff, incomplete drain, signal failure, or device removal.
    if !COMPACTION_HANDOFF_GATE.is_still_clean(handoff_snap) {
        drop(cmd);
        drop(list);
        drop(alloc);
        drop(shadows);
        drop(unadopted_leased);
        return CompactOneResult::HandoffBusy;
    }
    let pages_mark: Option<(ID3D12Fence, u64)> = {
        let g = lock_pages();
        g.get(&dev_key)
            .and_then(Option::as_ref)
            .map(|p| (p.fence.clone(), p.value))
    };
    let rem_drain_wait = queue_wait.min(deadline.saturating_duration_since(std::time::Instant::now()));
    let Some(qgen_before) = pages_mark
        .and_then(|mark| drain_compaction_queues_and_pages_fence(dev, dev_key, mark, rem_drain_wait))
    else {
        drop(cmd);
        drop(list);
        drop(alloc);
        drop(shadows);
        drop(unadopted_leased);
        return CompactOneResult::NoWork;
    };

    // Step 2.75 + Step 3: Acquire the non-blocking exclusive queue-turn gate across every active
    // non-`pages.queue` queue on `dev_key`, re-verify the submission handoff epoch, queue state
    // gen, shared-view quiescence, and idle-queue proof before locking `PAGES` to perform the live
    // swap, and inject a covering GPU `Wait(pages.fence, next_val)` on every active queue (or
    // synchronous recovery on post-swap `Signal` failure) strictly before releasing queue turns.
    let DeviceQueueSnapshot::Ready {
        active: active_now,
        retiring: retiring_now,
        state_gen: qgen_now,
        mut extra_drop,
    } = collect_device_queue_snapshot(dev_key, None)
    else {
        drop(cmd);
        drop(list);
        drop(alloc);
        drop(shadows);
        drop(unadopted_leased);
        return CompactOneResult::NoWork;
    };

    let retiring_complete = retiring_now.iter().all(|(f, v)| {
        let got = super::super::real::native_fence_completed(f);
        got != u64::MAX && got >= *v
    });
    let mut swap_resources = Some((cmd, list, alloc, shadows));
    let gate_result = if qgen_now != qgen_before || !retiring_complete {
        None
    } else {
        let turn_keys: Vec<usize> = active_now
            .iter()
            .filter_map(|&(k, _)| (k != pages_queue_raw).then_some(k))
            .collect();
        let verify_wait = queue_wait.min(std::time::Duration::from_millis(4));

        enum SwapStepOutcome {
            Signaled {
                old_tiles_to_cool: Vec<Tile>,
                copy_mark: (ID3D12Fence, u64),
                heap_bytes: u64,
                pd: PendingCompactionDrop,
            },
            SignalFailed {
                pages_queue: ID3D12CommandQueue,
                pages_fence: ID3D12Fence,
                recovery: CompactionSyncRecovery,
                pd: PendingCompactionDrop,
            },
        }

        run_compaction_under_handoff_gate_with(
            &COMPACTION_HANDOFF_GATE,
            handoff_snap,
            qgen_before,
            super::super::present::queue_state_gen,
            super::super::deferred_queue::has_held_queues,
            shared_view_epochs_quiescent_nonblocking,
            QueueSubmitTurnGate(&turn_keys),
            || {
                if dev.GetDeviceRemovedReason().is_err() {
                    return false;
                }
                if turn_keys.is_empty() {
                    return true;
                }
                // Prove zero delayed consumers slipped a GPU submission onto any active queue
                // between Step 2.5 and acquiring `try_with_all` using non-blocking `try_lock`
                // on `device_retire_state` (preserving `device_retire_state -> queue_submit` order).
                let state = device_retire_state(dev_key);
                let mut verify_marks = Vec::with_capacity(turn_keys.len());
                {
                    let Ok(mut rq) = state.try_lock() else {
                        return false;
                    };
                    for &(k, ref q) in &active_now {
                        if k == pages_queue_raw {
                            continue;
                        }
                        let (f, v) = match rq.fences.entry(k) {
                            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let Ok(f) = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else {
                                    return false;
                                };
                                e.insert((f, 0))
                            }
                        };
                        let next = *v + 1;
                        if super::super::real::native_queue_signal(q, f, next).is_err() {
                            return false;
                        }
                        *v = next;
                        verify_marks.push((f.clone(), next));
                    }
                }
                wait_cooling_marks_with(&verify_marks, verify_wait, |f| {
                    super::super::real::native_fence_completed(f)
                }) && dev.GetDeviceRemovedReason().is_ok()
            },
            || {
                let swap_step = {
                    let mut g = lock_pages();
                    let Some(Some(pages)) = g.get_mut(&dev_key) else {
                        return None;
                    };
                    let src_h = candidate.heap;
                    let src_idx = src_h as usize;
                    let cur_src_free = pages.pool.free_by_heap.get(src_idx).map(Vec::len);
                    let still_valid = !pages.pool.is_compaction_sync_unordered()
                        && COMPACTION_HANDOFF_GATE.is_still_clean(handoff_snap)
                        && pages.pool.live.get(src_idx).copied().unwrap_or(false)
                        && !pages.pool.heap_draining_locked.get(src_idx).copied().unwrap_or(false)
                        && !pages.pool.cooling.iter().any(|e| e.0.0 == src_h)
                        && !pages.pool.has_quarantined_in_heap(src_h)
                        && cur_src_free == Some(candidate.free_tiles)
                        && pages
                            .pool
                            .denser_free_tiles_for_class_with_policy(
                                candidate.evictable,
                                src_idx,
                                cur_src_free,
                                pages.pool_pages,
                                policy,
                            )
                            >= candidate.live_tiles
                        && plans.iter().all(|p| {
                            if !group_is_pure_single_heap(&p.old_tiles, src_h) {
                                return false;
                            }
                            let Some(t) = pages.targets.get(&p.key) else { return false };
                            if !t.mapped || pages.mapped_dirty.contains(&p.key) {
                                return false;
                            }
                            let Some(lv) = t.levels.as_ref() else { return false };
                            if lv.gpu_written
                                || lv.owed != 0
                                || lv.pending_evict_cutoff != 0
                                || lv.residency_gen != p.residency_gen
                                || lv.last_activity_ms != p.last_activity_ms
                            {
                                return false;
                            }
                            let Some(grp) = lv.groups.get(p.group_idx) else { return false };
                            if !grp.3 {
                                return false;
                            }
                            let (ref u, ref ue) = lv.group_tiles[p.group_idx];
                            if u != &p.own_keys || ue != &p.extra_keys {
                                return false;
                            }
                            let mut idx = 0usize;
                            for &pk in u {
                                if pages.gpu_pages.contains(&pk)
                                    || pages.pages.get(&pk).is_none_or(|pg| {
                                        pg.users != 1 || pg.idle_since.is_some() || pg.tile != p.old_tiles[idx]
                                    })
                                {
                                    return false;
                                }
                                idx += 1;
                            }
                            for &ek in ue {
                                if pages.extra_pages.get(&ek).is_none_or(|pg| {
                                    pg.users != 1 || pg.idle_since.is_some() || pg.tile != p.old_tiles[idx]
                                }) {
                                    return false;
                                }
                                idx += 1;
                            }
                            true
                        });
                    if !still_valid || dev.GetDeviceRemovedReason().is_err() {
                        return None;
                    }
                    let dst_tiles = pages.pool.take_from_denser_pools_with_policy(
                        candidate.live_tiles,
                        candidate.evictable,
                        src_idx,
                        cur_src_free,
                        pages.pool_pages,
                        policy,
                    )?;
                    let Some((group_new_tiles, old_tiles_to_cool, page_updates)) =
                        build_compaction_tile_swaps(&plans, src_h, &dst_tiles)
                    else {
                        pages.pool.return_tiles(&dst_tiles);
                        return None;
                    };

                    // Point of no return: map physically disjoint shadow source (`src_h`) and
                    // destination (`!= src_h`) tiles, execute the pre-recorded aliased copy batch,
                    // and remap live resources onto `new_tiles` strictly ordered on `pages.queue`
                    // behind one verified post-swap fence signal.
                    let (cmd, list, alloc, shadows) = swap_resources.take().unwrap();
                    for (p, new_tiles) in plans.iter().zip(&group_new_tiles) {
                        let (ref tmp_src, ref tmp_dst) = shadows[&p.key];
                        pages.map_no_signal(tmp_src, p.sub, &p.old_tiles);
                        pages.map_no_signal(tmp_dst, p.sub, new_tiles);
                    }
                    super::super::real::native_queue_execute(&pages.queue, &cmd);
                    drop(cmd);
                    for (p, new_tiles) in plans.iter().zip(&group_new_tiles) {
                        let res = &unadopted_leased[&p.key];
                        pages.map_no_signal(res, p.sub, new_tiles);
                    }
                    for (pk, new_tile) in page_updates {
                        match pk {
                            PageKey::Own(a) => {
                                if let Some(pg) = pages.pages.get_mut(&a) {
                                    pg.tile = new_tile;
                                }
                            }
                            PageKey::Extra(va, idx) => {
                                if let Some(pg) = pages.extra_pages.get_mut(&(va, idx)) {
                                    pg.tile = new_tile;
                                }
                            }
                        }
                    }
                    let next_val = pages.value + 1;
                    let signaled =
                        super::super::real::native_queue_signal(&pages.queue, &pages.fence, next_val).is_ok();
                    let shadow_res: Vec<ID3D12Resource> =
                        shadows.into_values().flat_map(|(a, b)| [a, b]).collect();
                    if signaled {
                        // Publish the new `pages.value` and bump `SUBMIT_WORK_GEN` so every
                        // subsequent submit (`before_execute` / `before_execute_for_upload`) waits
                        // on `pages.fence >= pages.value`, while the loop below also injects a
                        // covering GPU `Wait` on every already-active queue before releasing turns.
                        pages.value = next_val;
                        bump_submit_work_gen();
                        let copy_mark = (pages.fence.clone(), pages.value);
                        let copy_fence = CoolingFence::from_pages_fence(&pages.fence, pages.value);
                        pages.pool.lock_draining_heap(src_h);
                        let pd = PendingCompactionDrop {
                            fence: copy_fence,
                            resources: shadow_res,
                            alloc: Some(alloc),
                            list: Some(list),
                        };
                        let heap_bytes = candidate.capacity as u64 * PAGE as u64;
                        SwapStepOutcome::Signaled { old_tiles_to_cool, copy_mark, heap_bytes, pd }
                    } else {
                        // Post-swap `Signal` failed: do NOT advance `pages.value` (avoid
                        // deadlocking future waits on an unsignaled fence), quarantine BOTH old &
                        // new tiles off the free list until teardown, arm the unordered recovery
                        // latch, and immediately attempt verified `Signal` + `Wait` or synchronous
                        // GPU-drain recovery below before releasing queue turns.
                        abort_compaction_post_swap_signal_failure(
                            &mut pages.pool,
                            src_h,
                            &old_tiles_to_cool,
                            &dst_tiles,
                        );
                        // Immediately retry a strictly-monotonic `pages.fence` `Signal` under
                        // `PAGES` (no blocking waits here); if that still fails, attempt a
                        // synchronous private-fence GPU drain outside `PAGES` below.
                        let q_ref = &pages.queue;
                        let f_ref = &pages.fence;
                        let recovery = recover_compaction_sync_unordered_with(
                            &mut pages.pool,
                            &mut pages.value,
                            |next| super::super::real::native_queue_signal(q_ref, f_ref, next).is_ok(),
                            || false,
                        );
                        let pd = PendingCompactionDrop {
                            fence: CoolingFence::Quarantined,
                            resources: shadow_res,
                            alloc: Some(alloc),
                            list: Some(list),
                        };
                        SwapStepOutcome::SignalFailed {
                            pages_queue: pages.queue.clone(),
                            pages_fence: pages.fence.clone(),
                            recovery,
                            pd,
                        }
                    }
                };

                // Strictly outside `PAGES` while STILL holding `try_with_all(turn_keys)`: inject a
                // covering GPU `Wait` on every active queue so even a delayed consumer already past
                // `before_execute` cannot read the switched mapping before `pages.queue` finishes.
                match swap_step {
                    SwapStepOutcome::Signaled { old_tiles_to_cool, copy_mark, heap_bytes, pd } => {
                        let mut all_waited = true;
                        for &(k, ref q) in &active_now {
                            if k == pages_queue_raw {
                                continue;
                            }
                            if super::super::real::native_queue_wait(q, &copy_mark.0, copy_mark.1).is_ok() {
                                super::super::list_x::note_internal_wait(
                                    k,
                                    "vram pool compaction",
                                    &copy_mark.0,
                                    copy_mark.1,
                                );
                            } else {
                                all_waited = false;
                            }
                        }
                        if !all_waited {
                            let drained = crate::gpu::fence::wait(
                                &copy_mark.0,
                                copy_mark.1,
                                dev,
                                None,
                                2_000,
                            )
                            .is_ok()
                                && dev.GetDeviceRemovedReason().is_ok();
                            if !drained {
                                let mut g = lock_pages();
                                if let Some(Some(pages)) = g.get_mut(&dev_key) {
                                    pages.pool.arm_compaction_sync_unordered();
                                }
                            }
                        }
                        Some((Some((old_tiles_to_cool, copy_mark, heap_bytes)), Some(pd)))
                    }
                    SwapStepOutcome::SignalFailed { pages_queue, pages_fence, recovery, pd } => {
                        match recovery {
                            CompactionSyncRecovery::Resignaled(recovered_val) => {
                                let mut all_waited = true;
                                for &(k, ref q) in &active_now {
                                    if k == pages_queue_raw {
                                        continue;
                                    }
                                    if super::super::real::native_queue_wait(q, &pages_fence, recovered_val)
                                        .is_ok()
                                    {
                                        super::super::list_x::note_internal_wait(
                                            k,
                                            "vram pool compaction recovery",
                                            &pages_fence,
                                            recovered_val,
                                        );
                                    } else {
                                        all_waited = false;
                                    }
                                }
                                if !all_waited {
                                    let drained = crate::gpu::fence::wait(
                                        &pages_fence,
                                        recovered_val,
                                        dev,
                                        None,
                                        2_000,
                                    )
                                    .is_ok()
                                        && dev.GetDeviceRemovedReason().is_ok();
                                    if !drained {
                                        let mut g = lock_pages();
                                        if let Some(Some(pages)) = g.get_mut(&dev_key) {
                                            pages.pool.arm_compaction_sync_unordered();
                                        }
                                    }
                                }
                            }
                            CompactionSyncRecovery::StillUnordered => {
                                let mut drained = false;
                                if dev.GetDeviceRemovedReason().is_ok() {
                                    if let Ok(drain_fence) =
                                        dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
                                    {
                                        if super::super::real::native_queue_signal(&pages_queue, &drain_fence, 1)
                                            .is_ok()
                                            && crate::gpu::fence::wait(&drain_fence, 1, dev, None, 2_000)
                                                .is_ok()
                                            && dev.GetDeviceRemovedReason().is_ok()
                                        {
                                            let mut g = lock_pages();
                                            if let Some(Some(pages)) = g.get_mut(&dev_key) {
                                                pages.pool.clear_compaction_sync_unordered();
                                                bump_submit_work_gen();
                                            }
                                            drained = true;
                                        }
                                    }
                                }
                                if !drained {
                                    // Both resignal and private-fence drain failed: keep
                                    // `compaction_sync_unordered` latched on `dev_key` so
                                    // `real.rs`'s final submission-turn verifier blocks every
                                    // native `ExecuteCommandLists` fail-closed until recovery
                                    // succeeds.
                                    crate::xlog_error!(
                                        "D3D12.X: draining-pool compaction post-swap signal AND private drain failed on device {dev_key:#x}; blocking ExecuteCommandLists until ordered recovery succeeds"
                                    );
                                }
                            }
                            CompactionSyncRecovery::Clean
                            | CompactionSyncRecovery::DrainedSynchronously => {}
                        }
                        Some((None, Some(pd)))
                    }
                }
            },
        )
    };

    drop(swap_resources);
    extra_drop.extend(active_now.into_iter().map(|(_, q)| q));
    super::super::present::drop_later(extra_drop);
    drop(retiring_now);

    let Some((migrated_result, pending_drop)) = gate_result else {
        drop(unadopted_leased);
        return if COMPACTION_HANDOFF_GATE.is_still_clean(handoff_snap) {
            CompactOneResult::NoWork
        } else {
            CompactOneResult::HandoffBusy
        };
    };
    if let Some(pd) = pending_drop {
        let mut g = PENDING_COMPACTION_DROPS.lock().unwrap_or_else(|e| e.into_inner());
        g.push(pd);
        PENDING_COMPACTION_DROPS_COUNT.store(g.len(), std::sync::atomic::Ordering::Release);
    }
    let out = if let Some((old_tiles_to_cool, copy_mark, heap_bytes)) = migrated_result {
        let migrated_len = old_tiles_to_cool.len();
        // Signal every active/retiring title queue strictly outside `PAGES` so evacuated old tiles
        // cannot be reused (nor `src_h` reclaimed) until BOTH `pages.queue`'s copy/remap AND every
        // in-flight title queue that may have read the old tiles have completed on the GPU.
        // If queue signaling fails, quarantine old tiles off the free list until teardown — NEVER
        // fall back to unfenced wall-clock `push_cooling`.
        let combined_fence = signal_device_queues_cooling_fences(dev, dev_key).map(|mut qmarks| {
            qmarks.push(copy_mark);
            CoolingFence::from_fences(qmarks)
        });
        let mut g = lock_pages();
        let fenced_ok = if let Some(Some(pages)) = g.get_mut(&dev_key) {
            finalize_compacted_old_tiles(&mut pages.pool, &old_tiles_to_cool, now, combined_fence.as_ref())
        } else {
            false
        };
        drop(g);
        CompactOneResult::Evacuated(migrated_len, if fenced_ok { heap_bytes } else { 0 })
    } else {
        CompactOneResult::NoWork
    };
    drop(unadopted_leased);
    out
}

#[cfg(test)]
mod tile_pool_class_tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use super::*;

    #[test]
    fn retry_poll_recovers_cooled_tiles_without_another_allocation() {
        let mut pool = TilePool::new();
        let now = std::time::Instant::now();
        pool.add_heap_at(0, 2, true);
        pool.add_heap_at(1, 2, false);
        let tiles = pool.take_batch_with_pack_limit(2, None, true, now, 2, 4, || None).unwrap();
        pool.push_cooling(tiles[0], now);
        pool.push_cooling(tiles[1], now + COOL);
        assert_eq!(pool.ready_for_retry(true, now + COOL / 2), 0);
        assert_eq!(pool.ready_for_retry(true, now + COOL), 1);
        assert_eq!(pool.ready_for_retry(true, now + COOL), 1);
        assert_eq!(pool.ready_for_retry(false, now + COOL), 2);
        assert_eq!(pool.free_total, 3);
        let got = pool.take_batch_with_pack_limit(1, None, true, now + COOL, 2, 4, || None).unwrap();
        assert_eq!(got, vec![tiles[0]]);
        assert_eq!(pool.ready_for_retry(true, now + COOL * 2), 1);
        assert_eq!(pool.free_total, 3);
    }

    #[test]
    fn free_tiles_for_class_tracks_default_and_evictable_pools_and_ignores_reclaimed_heaps() {
        let mut pool = TilePool::new();
        // Heap 0: default class (`evictable = false`, used when `UCL_RESIDENCY_PRIORITY=0`), 16 tiles.
        pool.add_heap_at(0, 16, false);
        // Heap 1: evictable class (`evictable = true`, used when `UCL_RESIDENCY_PRIORITY=1`), 8 tiles.
        pool.add_heap_at(1, 8, true);
        // Heap 2: another default-class empty heap, 16 tiles.
        pool.add_heap_at(2, 16, false);

        assert_eq!(pool.free_tiles_for_class(false), 32);
        assert_eq!(pool.free_tiles_for_class(true), 8);
        assert_eq!(pool.evictable_free_tiles(), 8);

        // Reclaim empty default heaps with keep_spare = 1 (reclaims heap 2, keeps heap 0 and heap 1).
        let reclaimed = pool.reclaim_empty_heaps(1, 16);
        assert_eq!(reclaimed, vec![2]);
        assert_eq!(pool.free_tiles_for_class(false), 16);
        assert_eq!(pool.free_tiles_for_class(true), 8);
        assert_eq!(pool.evictable_free_tiles(), 8);
    }
}

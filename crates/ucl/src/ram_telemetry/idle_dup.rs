//! Idle resident bytes and GPU-duplicated reclaimable-pool intersection.
//!
//! Strictly passive observer of CPU writes already reported by `title_textures`'s `GetWriteWatch`
//! calls. **NEVER** calls `GetWriteWatch(RESET)` or `ResetWriteWatch`, **NEVER** acquires any
//! lock inside `AWAY`/VEH, and defaults OFF (`ACTIVE == false`) with a single relaxed atomic load.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use crate::hle::d3d12x::memory_report::va_sweep::merge_intervals;

use super::ledger::OwnerId;
use super::win32::{BLOCK_BYTES, PAGE_BYTES};

const IDLE_10S_MS: u64 = 10_000;
const IDLE_60S_MS: u64 = 60_000;
/// Cap on tracked 64 KiB blocks so long-running sessions never grow unboundedly.
const MAX_TRACKED_BLOCKS: usize = 262_144;

static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Cursor synced with `crate::hle::kernelx::memory_changes::now()` outside `WRITE_TRACKER` so
/// freed/remapped/reused virtual addresses drop stale write history and never look falsely idle.
static MEM_CHANGE_CURSOR: AtomicU64 = AtomicU64::new(0);

/// Per-64 KiB-block write-watch coverage record bound to an allocation generation.
///
/// Distinguishes:
/// - observed CPU write (`last_write_ms: Some(t)`): idle age is `now_ms - t`;
/// - known-covered untouched (`last_write_ms: None`, valid `generation`): continuously covered
///   since `coverage_start_ms` with zero intervening writes or invalidations, so untouched idle
///   age is `now_ms - coverage_start_ms`;
/// - absent entry (or stale `generation`): `no_observed_write` (unknown age — never counted as idle).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockWriteCoverage {
    pub generation: u64,
    #[allow(dead_code)]
    pub coverage_start_ms: u64,
    pub last_write_ms: Option<u64>,
}

/// Generation-aware write-watch coverage tracker for 64 KiB blocks.
#[derive(Clone, Debug)]
pub(crate) struct WriteCoverageTracker {
    global_gen: u64,
    blocks: BTreeMap<usize, BlockWriteCoverage>,
}

impl WriteCoverageTracker {
    pub(crate) const fn new() -> Self {
        Self {
            global_gen: 1,
            blocks: BTreeMap::new(),
        }
    }

    #[allow(dead_code)]
    pub(crate) const fn global_generation(&self) -> u64 {
        self.global_gen
    }

    pub(crate) fn note_writes(&mut self, blocks: &[usize], now_ms: u64) {
        for &blk in blocks {
            if self.blocks.len() >= MAX_TRACKED_BLOCKS && !self.blocks.contains_key(&blk) {
                // Evicted entries lose coverage and conservatively become `no_observed_write`.
                let _ = self.blocks.pop_first();
            }
            let cur_gen = self.global_gen;
            let entry = self.blocks.entry(blk).or_insert(BlockWriteCoverage {
                generation: cur_gen,
                coverage_start_ms: now_ms,
                last_write_ms: None,
            });
            if entry.generation != cur_gen {
                *entry = BlockWriteCoverage {
                    generation: cur_gen,
                    coverage_start_ms: now_ms,
                    last_write_ms: Some(now_ms),
                };
            } else {
                entry.last_write_ms = Some(entry.last_write_ms.map_or(now_ms, |prev| prev.max(now_ms)));
            }
        }
    }

    /// Record continuous write-watch coverage start for resident 64 KiB blocks in the current
    /// generation without fabricating a write timestamp or substituting process uptime.
    #[allow(dead_code)]
    pub(crate) fn note_covered_blocks(&mut self, blocks: &[usize], now_ms: u64) {
        let cur_gen = self.global_gen;
        for &blk in blocks {
            if self.blocks.len() >= MAX_TRACKED_BLOCKS && !self.blocks.contains_key(&blk) {
                let _ = self.blocks.pop_first();
            }
            let entry = self.blocks.entry(blk).or_insert(BlockWriteCoverage {
                generation: cur_gen,
                coverage_start_ms: now_ms,
                last_write_ms: None,
            });
            if entry.generation != cur_gen {
                *entry = BlockWriteCoverage {
                    generation: cur_gen,
                    coverage_start_ms: now_ms,
                    last_write_ms: None,
                };
            }
        }
    }

    /// Invalidate tracked write/coverage state on VA changes or tracking gaps:
    /// - `Some(ranges)`: removes every 64 KiB block overlapping any `[from, to)` so newly
    ///   allocated/reused VAs lose stale history and are classified as `no_observed_write`.
    /// - `None`: coverage gap or dropped change history; bumps `global_gen` and clears all blocks
    ///   so no block can carry stale pre-gap idle age across the gap.
    pub(crate) fn invalidate_ranges(&mut self, changed: Option<&[(usize, usize)]>) {
        let Some(ranges) = changed else {
            self.global_gen = self.global_gen.saturating_add(1);
            self.blocks.clear();
            return;
        };
        for &(from, to) in ranges {
            if from >= to {
                continue;
            }
            let first = from & !(BLOCK_BYTES - 1);
            let last = to.saturating_sub(1) & !(BLOCK_BYTES - 1);
            let mut blk = first;
            loop {
                let _ = self.blocks.remove(&blk);
                if blk >= last {
                    break;
                }
                match blk.checked_add(BLOCK_BYTES) {
                    Some(next) => blk = next,
                    None => break,
                }
            }
        }
    }

    pub(crate) fn snapshot_last_writes(&self) -> BTreeMap<usize, u64> {
        let cur_gen = self.global_gen;
        self.blocks
            .iter()
            .filter_map(|(&blk, cov)| {
                (cov.generation == cur_gen)
                    .then_some(cov.last_write_ms)
                    .flatten()
                    .map(|t| (blk, t))
            })
            .collect()
    }

    #[allow(dead_code)]
    pub(crate) fn snapshot_coverage(&self) -> (u64, BTreeMap<usize, BlockWriteCoverage>) {
        (self.global_gen, self.blocks.clone())
    }
}

/// Leaf lock protecting generation-aware 64 KiB block write/coverage history.
/// Never acquires any other lock while held.
static WRITE_TRACKER: Mutex<WriteCoverageTracker> = Mutex::new(WriteCoverageTracker::new());

/// Fast-path check for write-watch hook sites (single relaxed atomic load).
#[inline]
pub(crate) fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

pub(crate) fn set_active(on: bool) {
    if on && !ACTIVE.load(Ordering::Acquire) {
        WRITE_TRACKER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_ranges(None);
        MEM_CHANGE_CURSOR.store(crate::hle::kernelx::memory_changes::now(), Ordering::Release);
    }
    ACTIVE.store(on, Ordering::Release);
}

/// Sync VA remaps/decommits/frees from `kernelx::memory_changes` strictly outside `WRITE_TRACKER`
/// so leaf-lock ordering is preserved while reused VAs drop stale pre-reuse write history.
fn sync_memory_changes() {
    let cursor = MEM_CHANGE_CURSOR.load(Ordering::Acquire);
    let latest = crate::hle::kernelx::memory_changes::now();
    if latest == cursor {
        return;
    }
    let changed = crate::hle::kernelx::memory_changes::after(cursor, 0, usize::MAX);
    let mut g = WRITE_TRACKER.lock().unwrap_or_else(|e| e.into_inner());
    g.invalidate_ranges(changed.as_deref());
    drop(g);
    MEM_CHANGE_CURSOR.fetch_max(latest, Ordering::AcqRel);
}

/// Observe dirty page addresses (`usize`) already returned by `title_textures::write_watch`.
/// Coalesces pages into unique 64 KiB block bases before acquiring the leaf lock.
#[inline]
pub(crate) fn note_cpu_write_pages(pages: &[usize]) {
    if pages.is_empty() || !is_active() {
        return;
    }
    let now = super::now_ms();
    let mut blocks: Vec<usize> = Vec::with_capacity(pages.len().min(64));
    let mut prev = usize::MAX;
    for &p in pages {
        let blk = p & !(BLOCK_BYTES - 1);
        if blk != prev {
            blocks.push(blk);
            prev = blk;
        }
    }
    record_blocks_at(&blocks, now);
}

/// Observe dirty page pointers (`*mut c_void`) already peeked by `title_textures::page_walks`.
#[inline]
pub(crate) fn note_cpu_write_ptrs(pages: &[*mut c_void]) {
    if pages.is_empty() || !is_active() {
        return;
    }
    let now = super::now_ms();
    let mut blocks: Vec<usize> = Vec::with_capacity(pages.len().min(64));
    let mut prev = usize::MAX;
    for &p in pages {
        let blk = (p as usize) & !(BLOCK_BYTES - 1);
        if blk != prev {
            blocks.push(blk);
            prev = blk;
        }
    }
    record_blocks_at(&blocks, now);
}

fn record_blocks_at(blocks: &[usize], now_ms: u64) {
    if blocks.is_empty() {
        return;
    }
    let mut g = WRITE_TRACKER.lock().unwrap_or_else(|e| e.into_inner());
    g.note_writes(blocks, now_ms);
}

/// Snapshot the current 64 KiB block CPU-write timestamps for lock-free analysis after syncing
/// VA invalidations from `kernelx::memory_changes`.
pub(crate) fn snapshot_last_writes() -> BTreeMap<usize, u64> {
    sync_memory_changes();
    WRITE_TRACKER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .snapshot_last_writes()
}

/// Snapshot the current `(global_generation, coverage_map)` after syncing VA invalidations.
#[allow(dead_code)]
pub(crate) fn snapshot_coverage() -> (u64, BTreeMap<usize, BlockWriteCoverage>) {
    sync_memory_changes();
    WRITE_TRACKER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .snapshot_coverage()
}

/// Register continuous write-watch coverage start for observed resident 64 KiB blocks.
#[allow(dead_code)]
pub(crate) fn note_covered_resident_blocks(blocks: &[usize], now_ms: u64) {
    if blocks.is_empty() || !is_active() {
        return;
    }
    sync_memory_changes();
    WRITE_TRACKER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .note_covered_blocks(blocks, now_ms);
}

/// Collect live CPU ranges whose contents are currently duplicated in video memory
/// (mapped sparse tiles + placed GPU textures), normalized to sorted disjoint half-open intervals.
pub(crate) fn collect_gpu_duplicated_intervals() -> Vec<(usize, usize)> {
    let mut raw = crate::hle::d3d12x::sparse::mapped_tile_ranges();
    let (gpu_owned, cpu_sampled) =
        crate::hle::d3d12x::title_textures::placed_texture_ranges_snapshot();
    raw.extend(gpu_owned);
    raw.extend(cpu_sampled);
    merge_intervals(&raw)
}

/// Per-owner idle and GPU-duplicated resident byte metrics.
///
/// Owners without per-page CPU-write tracking leave idle fields as `None` (JSON `null`), never
/// fabricating `0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OwnerIdleDup {
    pub idle_10s_bytes: Option<u64>,
    pub idle_60s_bytes: Option<u64>,
    pub gpu_duplicated_bytes: Option<u64>,
    pub reclaimable_idle_10s_gpu_dup_bytes: Option<u64>,
    pub reclaimable_idle_60s_gpu_dup_bytes: Option<u64>,
}

/// Detailed per-owner idle accounting separating known-covered `untouched` resident bytes from
/// `no_observed_write` (uncovered, newly allocated/reused, or gap-invalidated) resident bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct OwnerIdleDupDetail {
    pub idle_10s_bytes: Option<u64>,
    pub idle_60s_bytes: Option<u64>,
    pub untouched_10s_bytes: Option<u64>,
    pub untouched_60s_bytes: Option<u64>,
    pub no_observed_write_bytes: Option<u64>,
    pub gpu_duplicated_bytes: Option<u64>,
    pub reclaimable_idle_10s_gpu_dup_bytes: Option<u64>,
    pub reclaimable_idle_60s_gpu_dup_bytes: Option<u64>,
}

impl OwnerIdleDupDetail {
    #[allow(dead_code)]
    pub(crate) const fn into_summary(self) -> OwnerIdleDup {
        OwnerIdleDup {
            idle_10s_bytes: self.idle_10s_bytes,
            idle_60s_bytes: self.idle_60s_bytes,
            gpu_duplicated_bytes: self.gpu_duplicated_bytes,
            reclaimable_idle_10s_gpu_dup_bytes: self.reclaimable_idle_10s_gpu_dup_bytes,
            reclaimable_idle_60s_gpu_dup_bytes: self.reclaimable_idle_60s_gpu_dup_bytes,
        }
    }
}

/// Build per-64 KiB-block 16-page residency bitmasks from exact 4 KiB valid page VAs.
#[allow(dead_code)]
pub(crate) fn page_masks_from_valid_vas(valid_page_vas: &[usize]) -> BTreeMap<usize, u16> {
    let mut masks: BTreeMap<usize, u16> = BTreeMap::new();
    for &va in valid_page_vas {
        let blk = va & !(BLOCK_BYTES - 1);
        let bit = 1u16 << ((va / PAGE_BYTES) & 0xF);
        *masks.entry(blk).or_insert(0) |= bit;
    }
    masks
}

/// Pure helper computing overlap in bytes between `[start, end)` and sorted disjoint `intervals`.
fn overlap_bytes(start: usize, end: usize, intervals: &[(usize, usize)]) -> u64 {
    if start >= end || intervals.is_empty() {
        return 0;
    }
    let idx = intervals.partition_point(|&(_, e)| e <= start);
    let mut total = 0u64;
    for &(s, e) in &intervals[idx..] {
        if s >= end {
            break;
        }
        let lo = start.max(s);
        let hi = end.min(e);
        if hi > lo {
            total = total.saturating_add((hi - lo) as u64);
        }
    }
    total
}

/// Exact resident/GPU-duplicated overlap in bytes for one 64 KiB block given its 16-bit 4 KiB
/// resident page mask (`bit i` -> `[block_base + i * 4 KiB, block_base + (i + 1) * 4 KiB)`).
#[allow(dead_code)]
pub(crate) fn exact_page_mask_overlap_bytes(
    block_base: usize,
    page_mask: u16,
    intervals: &[(usize, usize)],
) -> u64 {
    if page_mask == 0 || intervals.is_empty() {
        return 0;
    }
    let mut total = 0u64;
    let mut mask = page_mask;
    while mask != 0 {
        let page_idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let page_start = block_base.saturating_add(page_idx * PAGE_BYTES);
        let page_end = page_start.saturating_add(PAGE_BYTES);
        total = total.saturating_add(overlap_bytes(page_start, page_end, intervals));
    }
    total
}

/// Conservative guaranteed overlap inside a 64 KiB block when only block-level resident bytes are
/// available (no per-page mask): `max(0, clamped_res + block_dup_overlap - BLOCK_BYTES)`.
///
/// Never fabricates overlap by proration (`(res * ov) / 64 KiB`): two disjoint 32 KiB halves
/// inside one 64 KiB block yield `0`, a 100% resident block yields exact `block_dup_overlap`,
/// and a 100% GPU-duplicated block yields exact `clamped_res`.
#[inline]
fn conservative_block_overlap_bytes(clamped_res: u64, block_dup_overlap: u64) -> u64 {
    clamped_res
        .saturating_add(block_dup_overlap)
        .saturating_sub(BLOCK_BYTES as u64)
}

fn owner_tracks_gpu_dup(owner: OwnerId) -> bool {
    matches!(
        owner,
        OwnerId::UmaCommitted
            | OwnerId::SparseCpuCopy
            | OwnerId::UmaOtherAperture
            | OwnerId::KernelxGpuFallback
            | OwnerId::KernelxCpuPlain
            | OwnerId::KernelxPhysPool
            | OwnerId::TitleXmemHook
    )
}

/// Compute exact idle, untouched (known-covered idle), `no_observed_write`, GPU-duplicated, and
/// reclaimable intersection metrics using generation-aware write coverage and optional per-page
/// 4 KiB resident masks.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn compute_owner_idle_dup_exact(
    owner: OwnerId,
    has_resident_sample: bool,
    block_resident_bytes: &[(usize, u64)],
    block_page_masks: Option<&BTreeMap<usize, u16>>,
    coverage: &BTreeMap<usize, BlockWriteCoverage>,
    current_generation: u64,
    gpu_dup_intervals: &[(usize, usize)],
    now_ms: u64,
) -> OwnerIdleDupDetail {
    if !has_resident_sample {
        return OwnerIdleDupDetail::default();
    }
    let tracks_writes = owner.tracks_cpu_writes();
    let tracks_gpu_dup = owner_tracks_gpu_dup(owner);
    if !tracks_writes && !tracks_gpu_dup {
        return OwnerIdleDupDetail::default();
    }

    let mut idle_10s = 0u64;
    let mut idle_60s = 0u64;
    let mut untouched_10s = 0u64;
    let mut untouched_60s = 0u64;
    let mut no_observed_write = 0u64;
    let mut gpu_dup = 0u64;
    let mut reclaim_10s = 0u64;
    let mut reclaim_60s = 0u64;

    for &(block_base, res_bytes) in block_resident_bytes {
        if res_bytes == 0 {
            continue;
        }
        let clamped_res = res_bytes.min(BLOCK_BYTES as u64);
        let dup_res = if tracks_gpu_dup {
            if let Some(mask) = block_page_masks.and_then(|m| m.get(&block_base).copied()) {
                exact_page_mask_overlap_bytes(block_base, mask, gpu_dup_intervals).min(clamped_res)
            } else {
                let ov = overlap_bytes(
                    block_base,
                    block_base.saturating_add(BLOCK_BYTES),
                    gpu_dup_intervals,
                );
                conservative_block_overlap_bytes(clamped_res, ov)
            }
        } else {
            0
        };
        gpu_dup = gpu_dup.saturating_add(dup_res);

        if tracks_writes {
            match coverage
                .get(&block_base)
                .filter(|c| c.generation == current_generation)
            {
                Some(BlockWriteCoverage {
                    last_write_ms: Some(last_t),
                    ..
                }) => {
                    let idle_ms = now_ms.saturating_sub(*last_t);
                    if idle_ms >= IDLE_10S_MS {
                        idle_10s = idle_10s.saturating_add(clamped_res);
                        reclaim_10s = reclaim_10s.saturating_add(dup_res);
                    }
                    if idle_ms >= IDLE_60S_MS {
                        idle_60s = idle_60s.saturating_add(clamped_res);
                        reclaim_60s = reclaim_60s.saturating_add(dup_res);
                    }
                }
                Some(BlockWriteCoverage {
                    coverage_start_ms,
                    last_write_ms: None,
                    ..
                }) => {
                    let untouched_ms = now_ms.saturating_sub(*coverage_start_ms);
                    if untouched_ms >= IDLE_10S_MS {
                        untouched_10s = untouched_10s.saturating_add(clamped_res);
                        idle_10s = idle_10s.saturating_add(clamped_res);
                        reclaim_10s = reclaim_10s.saturating_add(dup_res);
                    }
                    if untouched_ms >= IDLE_60S_MS {
                        untouched_60s = untouched_60s.saturating_add(clamped_res);
                        idle_60s = idle_60s.saturating_add(clamped_res);
                        reclaim_60s = reclaim_60s.saturating_add(dup_res);
                    }
                }
                None => {
                    // Missing coverage or invalidated/reused VA: NEVER substitute process uptime!
                    no_observed_write = no_observed_write.saturating_add(clamped_res);
                }
            }
        }
    }

    OwnerIdleDupDetail {
        idle_10s_bytes: tracks_writes.then_some(idle_10s),
        idle_60s_bytes: tracks_writes.then_some(idle_60s),
        untouched_10s_bytes: tracks_writes.then_some(untouched_10s),
        untouched_60s_bytes: tracks_writes.then_some(untouched_60s),
        no_observed_write_bytes: tracks_writes.then_some(no_observed_write),
        gpu_duplicated_bytes: tracks_gpu_dup.then_some(gpu_dup),
        reclaimable_idle_10s_gpu_dup_bytes: (tracks_writes && tracks_gpu_dup)
            .then_some(reclaim_10s),
        reclaimable_idle_60s_gpu_dup_bytes: (tracks_writes && tracks_gpu_dup)
            .then_some(reclaim_60s),
    }
}

/// Compute idle (≥ 10 s, ≥ 60 s), GPU-duplicated resident bytes, and their reclaimable intersection
/// for `owner` from its per-64 KiB-block resident estimates.
///
/// - Never substitutes process uptime (`_uptime_ms`) when a block lacks an observed write record
///   (missing history is treated as `no_observed_write`, preventing newly allocated/reused VAs
///   from appearing 60 s idle immediately).
/// - Never fabricates partial-block overlap via 64 KiB proration (`conservative_block_overlap_bytes`
///   yields exact overlap on 100% resident or 100% GPU-duplicated blocks and `0` on disjoint 32 KiB
///   halves). Callers with per-page residency masks can use [`compute_owner_idle_dup_exact`].
/// - When `owner.tracks_cpu_writes()` is `false`, returns honest `None` for idle & reclaimable
///   fields.
pub(crate) fn compute_owner_idle_dup(
    owner: OwnerId,
    has_resident_sample: bool,
    block_resident_bytes: &[(usize, u64)],
    last_writes: &BTreeMap<usize, u64>,
    gpu_dup_intervals: &[(usize, usize)],
    now_ms: u64,
    _uptime_ms: u64,
) -> OwnerIdleDup {
    if !has_resident_sample {
        return OwnerIdleDup::default();
    }
    let tracks_writes = owner.tracks_cpu_writes();
    let tracks_gpu_dup = owner_tracks_gpu_dup(owner);
    if !tracks_writes && !tracks_gpu_dup {
        return OwnerIdleDup::default();
    }

    let mut idle_10s = 0u64;
    let mut idle_60s = 0u64;
    let mut gpu_dup = 0u64;
    let mut reclaim_10s = 0u64;
    let mut reclaim_60s = 0u64;

    for &(block_base, res_bytes) in block_resident_bytes {
        if res_bytes == 0 {
            continue;
        }
        let clamped_res = res_bytes.min(BLOCK_BYTES as u64);
        let dup_res = if tracks_gpu_dup {
            let ov = overlap_bytes(
                block_base,
                block_base.saturating_add(BLOCK_BYTES),
                gpu_dup_intervals,
            );
            conservative_block_overlap_bytes(clamped_res, ov)
        } else {
            0
        };
        gpu_dup = gpu_dup.saturating_add(dup_res);

        if tracks_writes {
            // Only count blocks with an observed write timestamp; missing write history is
            // `no_observed_write` (never substituted with process uptime).
            if let Some(&last_t) = last_writes.get(&block_base) {
                let idle_ms = now_ms.saturating_sub(last_t);
                if idle_ms >= IDLE_10S_MS {
                    idle_10s = idle_10s.saturating_add(clamped_res);
                    reclaim_10s = reclaim_10s.saturating_add(dup_res);
                }
                if idle_ms >= IDLE_60S_MS {
                    idle_60s = idle_60s.saturating_add(clamped_res);
                    reclaim_60s = reclaim_60s.saturating_add(dup_res);
                }
            }
        }
    }

    OwnerIdleDup {
        idle_10s_bytes: tracks_writes.then_some(idle_10s),
        idle_60s_bytes: tracks_writes.then_some(idle_60s),
        gpu_duplicated_bytes: tracks_gpu_dup.then_some(gpu_dup),
        reclaimable_idle_10s_gpu_dup_bytes: (tracks_writes && tracks_gpu_dup)
            .then_some(reclaim_10s),
        reclaimable_idle_60s_gpu_dup_bytes: (tracks_writes && tracks_gpu_dup)
            .then_some(reclaim_60s),
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;

    #[test]
    fn disjoint_32k_halves_in_one_64k_block_have_zero_gpu_dup_overlap() {
        let b0 = 0x7000_0000usize;
        let half = BLOCK_BYTES / 2; // 32 KiB
        let half_u64 = half as u64;

        // First half [b0, b0 + 32 KiB) is resident (pages 0..8); second half [b0 + 32 KiB, b0 + 64 KiB)
        // is GPU-duplicated. Old 64 KiB proration fabricated `(32 KiB * 32 KiB) / 64 KiB = 16 KiB`;
        // true overlap is strictly `0`!
        let resident_first_half_vas: Vec<usize> = (0..8).map(|i| b0 + i * PAGE_BYTES).collect();
        let masks = page_masks_from_valid_vas(&resident_first_half_vas);
        assert_eq!(masks.get(&b0).copied(), Some(0x00FF));

        let res_blocks = vec![(b0, half_u64)];
        let gpu_dup_second_half = vec![(b0 + half, b0 + BLOCK_BYTES)];

        let mut tracker = WriteCoverageTracker::new();
        tracker.note_writes(&[b0], 0);
        let (cov_gen, cov) = tracker.snapshot_coverage();
        let writes = tracker.snapshot_last_writes();

        let exact_disjoint = compute_owner_idle_dup_exact(
            OwnerId::SparseCpuCopy,
            true,
            &res_blocks,
            Some(&masks),
            &cov,
            cov_gen,
            &gpu_dup_second_half,
            70_000,
        );
        assert_eq!(exact_disjoint.gpu_duplicated_bytes, Some(0));
        assert_eq!(exact_disjoint.reclaimable_idle_10s_gpu_dup_bytes, Some(0));
        assert_eq!(exact_disjoint.reclaimable_idle_60s_gpu_dup_bytes, Some(0));
        assert_eq!(exact_disjoint.idle_60s_bytes, Some(half_u64));

        // Block-summary fallback without per-page mask also yields `0` (never fabricates 16 KiB).
        let summary_disjoint = compute_owner_idle_dup(
            OwnerId::SparseCpuCopy,
            true,
            &res_blocks,
            &writes,
            &gpu_dup_second_half,
            70_000,
            70_000,
        );
        assert_eq!(summary_disjoint.gpu_duplicated_bytes, Some(0));
        assert_eq!(summary_disjoint.reclaimable_idle_60s_gpu_dup_bytes, Some(0));
        assert_eq!(summary_disjoint, exact_disjoint.into_summary());

        // Contrast: when the SAME 32 KiB half is both resident and GPU-duplicated, per-page exact
        // overlap reports the full `32 KiB`, and a 16 KiB straddling overlap reports exact `16 KiB`.
        let gpu_dup_first_half = vec![(b0, b0 + half)];
        let exact_same_half = compute_owner_idle_dup_exact(
            OwnerId::SparseCpuCopy,
            true,
            &res_blocks,
            Some(&masks),
            &cov,
            cov_gen,
            &gpu_dup_first_half,
            70_000,
        );
        assert_eq!(exact_same_half.gpu_duplicated_bytes, Some(half_u64));
        assert_eq!(exact_same_half.reclaimable_idle_60s_gpu_dup_bytes, Some(half_u64));

        let quarter = BLOCK_BYTES / 4; // 16 KiB
        let gpu_dup_straddle = vec![(b0 + quarter, b0 + half + quarter)];
        let exact_straddle = compute_owner_idle_dup_exact(
            OwnerId::SparseCpuCopy,
            true,
            &res_blocks,
            Some(&masks),
            &cov,
            cov_gen,
            &gpu_dup_straddle,
            70_000,
        );
        assert_eq!(exact_straddle.gpu_duplicated_bytes, Some(quarter as u64));
        assert_eq!(exact_straddle.reclaimable_idle_60s_gpu_dup_bytes, Some(quarter as u64));
    }

    #[test]
    fn newly_reused_va_at_70s_is_no_observed_write_not_60s_idle_and_separates_untouched_coverage() {
        let b_written = 0x8000_0000usize;
        let b_untouched = b_written + BLOCK_BYTES;
        let b_reused = b_untouched + BLOCK_BYTES;
        let b_brand_new = b_reused + BLOCK_BYTES;
        let blk = BLOCK_BYTES as u64;

        let mut tracker = WriteCoverageTracker::new();
        // t = 0 s: `b_written` and `b_reused` observe CPU writes; `b_untouched` starts continuous
        // write-watch coverage with zero writes.
        tracker.note_writes(&[b_written, b_reused], 0);
        tracker.note_covered_blocks(&[b_untouched], 0);

        // t = 65 s: `b_reused` is unmapped/freed and its VA is reused for a fresh allocation.
        tracker.invalidate_ranges(Some(&[(b_reused, b_reused + BLOCK_BYTES)]));

        // t = 70 s (`uptime = 70 s`): evaluate all 4 resident GPU-duplicated blocks.
        let now_ms = 70_000u64;
        let res_blocks = vec![
            (b_written, blk),
            (b_untouched, blk),
            (b_reused, blk),
            (b_brand_new, blk),
        ];
        let gpu_dup = vec![(b_written, b_brand_new + BLOCK_BYTES)];
        let (cov_gen, cov) = tracker.snapshot_coverage();
        let detail = compute_owner_idle_dup_exact(
            OwnerId::UmaCommitted,
            true,
            &res_blocks,
            None,
            &cov,
            cov_gen,
            &gpu_dup,
            now_ms,
        );

        // - `b_written` (written 70 s ago) -> idle_10s + idle_60s (NOT untouched).
        // - `b_untouched` (continuously covered since 0 s, 0 writes) -> untouched_10s/60s + idle_10s/60s.
        // - `b_reused` (invalidated at 65 s) + `b_brand_new` (never covered) -> `no_observed_write`
        //   (2 * 64 KiB) and MUST NOT appear in idle_10s, idle_60s, untouched_*, or reclaimable!
        assert_eq!(detail.idle_10s_bytes, Some(2 * blk));
        assert_eq!(detail.idle_60s_bytes, Some(2 * blk));
        assert_eq!(detail.untouched_10s_bytes, Some(blk));
        assert_eq!(detail.untouched_60s_bytes, Some(blk));
        assert_eq!(detail.no_observed_write_bytes, Some(2 * blk));
        assert_eq!(detail.gpu_duplicated_bytes, Some(4 * blk));
        assert_eq!(detail.reclaimable_idle_10s_gpu_dup_bytes, Some(2 * blk));
        assert_eq!(detail.reclaimable_idle_60s_gpu_dup_bytes, Some(2 * blk));

        // Legacy `compute_owner_idle_dup` also MUST NOT substitute `uptime_ms = 70_000` for
        // `b_reused` or `b_brand_new`: only `b_written` (observed write) is counted as 60s-idle.
        let writes = tracker.snapshot_last_writes();
        let summary = compute_owner_idle_dup(
            OwnerId::UmaCommitted,
            true,
            &res_blocks,
            &writes,
            &gpu_dup,
            now_ms,
            now_ms,
        );
        assert_eq!(summary.idle_10s_bytes, Some(blk));
        assert_eq!(summary.idle_60s_bytes, Some(blk));
        assert_eq!(summary.reclaimable_idle_60s_gpu_dup_bytes, Some(blk));

        // Once `b_reused` starts fresh coverage at t = 70 s, its untouched age is 0 s (NOT 70 s!).
        tracker.note_covered_blocks(&[b_reused], now_ms);
        let (gen2, cov2) = tracker.snapshot_coverage();
        let at_70s = compute_owner_idle_dup_exact(
            OwnerId::UmaCommitted,
            true,
            &[(b_reused, blk)],
            None,
            &cov2,
            gen2,
            &gpu_dup,
            70_000,
        );
        assert_eq!(at_70s.idle_10s_bytes, Some(0));
        assert_eq!(at_70s.idle_60s_bytes, Some(0));
        assert_eq!(at_70s.untouched_60s_bytes, Some(0));
        assert_eq!(at_70s.no_observed_write_bytes, Some(0));

        // After 60 s of continuous coverage with no writes (t = 130 s), `b_reused` genuinely
        // graduates into known-covered `untouched_60s` + `idle_60s`.
        let at_130s = compute_owner_idle_dup_exact(
            OwnerId::UmaCommitted,
            true,
            &[(b_reused, blk)],
            None,
            &cov2,
            gen2,
            &gpu_dup,
            130_000,
        );
        assert_eq!(at_130s.untouched_60s_bytes, Some(blk));
        assert_eq!(at_130s.idle_60s_bytes, Some(blk));
        assert_eq!(at_130s.no_observed_write_bytes, Some(0));

        // Coverage gap (`invalidate_ranges(None)`) bumps generation and invalidates all blocks so
        // stale pre-gap snapshots can never falsely count as idle.
        let prev_gen = tracker.global_generation();
        tracker.invalidate_ranges(None);
        assert_eq!(tracker.global_generation(), prev_gen + 1);
        let (gen_after_gap, cov_after_gap) = tracker.snapshot_coverage();
        let after_gap = compute_owner_idle_dup_exact(
            OwnerId::UmaCommitted,
            true,
            &res_blocks,
            None,
            &cov_after_gap,
            gen_after_gap,
            &gpu_dup,
            200_000,
        );
        assert_eq!(after_gap.idle_10s_bytes, Some(0));
        assert_eq!(after_gap.idle_60s_bytes, Some(0));
        assert_eq!(after_gap.untouched_60s_bytes, Some(0));
        assert_eq!(after_gap.no_observed_write_bytes, Some(4 * blk));
        // Even passing the stale pre-gap map with the new `gen_after_gap` rejects stale entries.
        let stale_gen = compute_owner_idle_dup_exact(
            OwnerId::UmaCommitted,
            true,
            &res_blocks,
            None,
            &cov2,
            gen_after_gap,
            &gpu_dup,
            200_000,
        );
        assert_eq!(stale_gen.idle_60s_bytes, Some(0));
        assert_eq!(stale_gen.no_observed_write_bytes, Some(4 * blk));
    }
}

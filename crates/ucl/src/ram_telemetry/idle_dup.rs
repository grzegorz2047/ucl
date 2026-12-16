//! Idle resident bytes and GPU-duplicated reclaimable-pool intersection.
//!
//! Strictly passive observer of CPU writes already reported by `title_textures`'s `GetWriteWatch`
//! calls. **NEVER** calls `GetWriteWatch(RESET)` or `ResetWriteWatch`, **NEVER** acquires any
//! lock inside `AWAY`/VEH, and defaults OFF (`ACTIVE == false`) with a single relaxed atomic load.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use crate::hle::d3d12x::memory_report::other_sweep::merge_intervals;

use super::ledger::OwnerId;
use super::win32::BLOCK_BYTES;

const IDLE_10S_MS: u64 = 10_000;
const IDLE_60S_MS: u64 = 60_000;
/// Cap on tracked 64 KiB blocks so long-running sessions never grow unboundedly.
const MAX_TRACKED_BLOCKS: usize = 262_144;

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Leaf lock mapping 64 KiB block base -> last observed CPU-write timestamp (`now_ms()`).
/// Never acquires any other lock while held.
static LAST_CPU_WRITE_MS: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());

/// Fast-path check for write-watch hook sites (single relaxed atomic load).
#[inline]
pub(crate) fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

pub(crate) fn set_active(on: bool) {
    ACTIVE.store(on, Ordering::Release);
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
    let mut g = LAST_CPU_WRITE_MS.lock().unwrap_or_else(|e| e.into_inner());
    for &blk in blocks {
        if g.len() >= MAX_TRACKED_BLOCKS && !g.contains_key(&blk) {
            // Drop oldest-address entries only if the hard safety cap is exceeded.
            let _ = g.pop_first();
        }
        g.insert(blk, now_ms);
    }
}

/// Snapshot the current 64 KiB block CPU-write timestamps for lock-free analysis.
pub(crate) fn snapshot_last_writes() -> BTreeMap<usize, u64> {
    LAST_CPU_WRITE_MS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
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

/// Compute idle (≥ 10 s, ≥ 60 s), GPU-duplicated resident bytes, and their reclaimable intersection
/// for `owner` from its per-64 KiB-block resident estimates.
///
/// - When `owner.tracks_cpu_writes()` is `false`, returns honest `None` for idle & reclaimable
///   fields (while still reporting `gpu_duplicated_bytes` if the owner can hold GPU-duplicated
///   ranges, or `None` for non-title owners).
/// - When `block_resident_bytes` is empty and the owner had no resident sample, returns all `None`.
pub(crate) fn compute_owner_idle_dup(
    owner: OwnerId,
    has_resident_sample: bool,
    block_resident_bytes: &[(usize, u64)],
    last_writes: &BTreeMap<usize, u64>,
    gpu_dup_intervals: &[(usize, usize)],
    now_ms: u64,
    uptime_ms: u64,
) -> OwnerIdleDup {
    if !has_resident_sample {
        return OwnerIdleDup::default();
    }
    let tracks_writes = owner.tracks_cpu_writes();
    let tracks_gpu_dup = matches!(
        owner,
        OwnerId::UmaCommitted
            | OwnerId::SparseCpuCopy
            | OwnerId::UmaOtherAperture
            | OwnerId::KernelxGpuFallback
            | OwnerId::KernelxCpuPlain
            | OwnerId::KernelxPhysPool
            | OwnerId::TitleXmemHook
    );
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
            if ov == 0 {
                0
            } else {
                ((u128::from(clamped_res) * u128::from(ov)) / (BLOCK_BYTES as u128)) as u64
            }
        } else {
            0
        };
        gpu_dup = gpu_dup.saturating_add(dup_res);

        if tracks_writes {
            let idle_ms = match last_writes.get(&block_base) {
                Some(&last_t) => now_ms.saturating_sub(last_t),
                None => uptime_ms,
            };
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

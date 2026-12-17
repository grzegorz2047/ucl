//! Blocks of pages the title writes often, looked at on every submit.
use super::*;

/// `UCL_WATCH_HOT=0`: every look before a submit walks all the watched memory, as before.
/// Otherwise a look takes the `HOT_BLOCK` (256 KiB) blocks written in the last few seconds only,
/// and a thread of its own walks the rest in small steps and makes a block hot when it finds a
/// written page there (within ~10 ms; its pages stay reported until a look takes them). A look
/// over 8 GiB of committed memory took 4.3-4.9 ms however few pages were written, on one thread or
/// split over sixteen (measured, Windows 11 26300); 64 looks of 2 MiB took 0.2 ms. A retail
/// title's world made ~66 submits a frame on one thread, each behind a 7 ms look over ~11 GiB.
///
/// Under Wine, `GetWriteWatch` scans a flat user-space byte array (`view->prot`) without a slow
/// kernel PTE walk, whereas the background walker thread both misses newly written cooled blocks
/// for one frame and contends on Wine's process-wide virtual-memory lock. Default off under Wine
/// unless `UCL_WATCH_HOT=1` is set explicitly.
pub(super) fn hot_looks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hot_looks_for(std::env::var("UCL_WATCH_HOT").ok().as_deref(), crate::util::under_wine()))
}

pub(super) fn hot_looks_for(env: Option<&str>, under_wine: bool) -> bool {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some("0") => false,
        Some(_) => true,
        None => !under_wine,
    }
}

/// Base unit of hot-block bucket storage (`256 KiB`). Every key stored in `HotBlocks::hot`
/// represents `[b, b + HOT_BLOCK)`, subdivided into four 64 KiB [`HOT_SUBBLOCK`] slots inside
/// `HotFrameMeta` so production scans operate at 64 KiB (`sparse::TILE`) granularity while keeping
/// `HotBlocks::hot` compact.
pub(super) const HOT_BLOCK: usize = 256 << 10;
/// Runtime hot-tracking granularity (`64 KiB`, matching `sparse::TILE`): 4x finer than `HOT_BLOCK`
/// so isolated 4 KiB writes keep only their touched 64 KiB tile hot instead of 256 KiB.
pub(super) const HOT_SUBBLOCK: usize = 64 << 10;
const SUBBLOCKS_PER_HOT_BLOCK: usize = HOT_BLOCK / HOT_SUBBLOCK;
const ALL_SUBBLOCKS_MASK: u8 = (1u8 << SUBBLOCKS_PER_HOT_BLOCK) - 1;
/// Maximum runtime hot-block promotion granularity (`2 MiB`) via `UCL_WATCH_HOT_BLOCK_KB`.
pub(super) const MAX_HOT_BLOCK: usize = 2 << 20;

/// Legacy parser for `UCL_WATCH_HOT_BLOCK_KB` at `HOT_BLOCK` floor (retained for unit tests).
#[cfg(test)]
pub(super) fn hot_block_bytes_for(env: Option<&str>) -> usize {
    let Some(kb) = env.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&v| v > 0) else {
        return HOT_BLOCK;
    };
    let bytes = kb.saturating_mul(1 << 10);
    if bytes <= HOT_BLOCK {
        return HOT_BLOCK;
    }
    if bytes >= MAX_HOT_BLOCK {
        return MAX_HOT_BLOCK;
    }
    bytes.next_power_of_two().clamp(HOT_BLOCK, MAX_HOT_BLOCK)
}

/// Parse `UCL_WATCH_HOT_BLOCK_KB` into an active runtime promotion granularity in bytes.
/// Defaults to [`HOT_SUBBLOCK`] (`64 KiB`) and clamps power-of-two KiB sizes to
/// `[HOT_SUBBLOCK, MAX_HOT_BLOCK]` (`64`, `128`, `256`, `512`, `1024`, `2048` KiB).
pub(super) fn runtime_hot_block_bytes_for(env: Option<&str>) -> usize {
    let Some(kb) = env.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&v| v > 0) else {
        return HOT_SUBBLOCK;
    };
    let bytes = kb.saturating_mul(1 << 10);
    if bytes <= HOT_SUBBLOCK {
        return HOT_SUBBLOCK;
    }
    if bytes >= MAX_HOT_BLOCK {
        return MAX_HOT_BLOCK;
    }
    bytes.next_power_of_two().clamp(HOT_SUBBLOCK, MAX_HOT_BLOCK)
}

/// Active hot-block promotion granularity in bytes (`UCL_WATCH_HOT_BLOCK_KB`, default `64 KiB`).
pub(super) fn hot_block_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| runtime_hot_block_bytes_for(std::env::var("UCL_WATCH_HOT_BLOCK_KB").ok().as_deref()))
}
/// Legacy default coalescing gap constant (MiB), retained for existing unit tests.
#[cfg(test)]
pub(super) const DEFAULT_HOT_GAP_MB: usize = 2;

#[cfg(test)]
pub(super) fn hot_gap_for(env: Option<&str>) -> usize {
    env.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_HOT_GAP_MB)
        .saturating_mul(1 << 20)
}

/// Tight runtime coalescing gap (`512 KiB`) when `UCL_WATCH_GAP_MB` is unset, keeping per-submit
/// hot runs from bridging multi-MiB cold gaps between sparse hot 64 KiB tiles.
pub(super) const RUNTIME_HOT_GAP_BYTES: usize = 512 << 10;

pub(super) fn runtime_hot_gap_for(env: Option<&str>) -> usize {
    match env.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(mb) => mb.saturating_mul(1 << 20),
        None => RUNTIME_HOT_GAP_BYTES,
    }
}

/// The gap up to which hot blocks go into one write-watch call (`UCL_WATCH_GAP_MB`, default
/// `512 KiB` unless given): bridges small cold gaps inside one OS allocation without scanning
/// hundreds of MiB of cold memory between distant hot islands.
pub(super) fn hot_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| runtime_hot_gap_for(std::env::var("UCL_WATCH_GAP_MB").ok().as_deref()))
}
/// Legacy default wall-clock TTL constant (ms), retained for existing unit tests.
#[cfg(test)]
pub(super) const DEFAULT_HOT_MS: u64 = 1500;
/// Legacy default frame-count TTL constant, retained for existing unit tests.
#[cfg(test)]
pub(super) const DEFAULT_HOT_FRAMES: u64 = 16;
/// Upper clamp for `UCL_WATCH_HOT_FRAMES`.
pub(super) const MAX_HOT_FRAMES: u64 = 256;
/// Legacy wall-clock ceiling constant (ms), retained for existing unit tests.
#[cfg(test)]
pub(super) const MAX_HOT_MS: u64 = 10_000;
/// Runtime default wall-clock TTL (ms) before a one-shot hot sub-block cools (`UCL_WATCH_HOT_MS`,
/// default `500 ms`).
pub(super) const RUNTIME_HOT_MS: u64 = 500;
/// Runtime default frame-count TTL before a repeatedly-written hot sub-block cools
/// (`UCL_WATCH_HOT_FRAMES`, default `4`).
pub(super) const RUNTIME_HOT_FRAMES: u64 = 4;
/// Runtime wall-clock ceiling (ms) for frame-extended Tier-2 hot sub-blocks (`1,500 ms`: still
/// `>= 3` frames at 2 FPS and `>= 22` frames at 15 FPS while preventing cold blocks from remaining
/// hot for 10 seconds across ~170 submits).
pub(super) const RUNTIME_MAX_HOT_MS: u64 = 1_500;

/// A block nothing was written to for this long is left to the walk again (`UCL_WATCH_HOT_MS`,
/// `500 ms` unless given).
pub(super) fn hot_for() -> std::time::Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("UCL_WATCH_HOT_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&v| v >= 20)
            .unwrap_or(RUNTIME_HOT_MS)
    }))
}

/// Legacy parser for `UCL_WATCH_HOT_FRAMES` (default `16`), retained for existing unit tests.
#[cfg(test)]
pub(super) fn hot_frames_for(env: Option<&str>) -> u64 {
    env.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_HOT_FRAMES)
        .min(MAX_HOT_FRAMES)
}

/// Parse `UCL_WATCH_HOT_FRAMES` for runtime hot-block expiry (`0` disables frame-count extension;
/// defaults to `RUNTIME_HOT_FRAMES = 4`, clamped to `<= MAX_HOT_FRAMES`).
pub(super) fn runtime_hot_frames_for(env: Option<&str>) -> u64 {
    env.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(RUNTIME_HOT_FRAMES)
        .min(MAX_HOT_FRAMES)
}

/// Minimum present frames a repeatedly-written hot sub-block stays hot before cooling
/// (`UCL_WATCH_HOT_FRAMES`, default `4`; `0` disables frame-count extension).
pub(super) fn hot_frames() -> u64 {
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| runtime_hot_frames_for(std::env::var("UCL_WATCH_HOT_FRAMES").ok().as_deref()))
}

/// Legacy wall-clock ceiling helper (`max(keep, MAX_HOT_MS)`), retained for existing unit tests.
#[cfg(test)]
#[inline]
pub(super) fn max_hot_for(keep: std::time::Duration) -> std::time::Duration {
    keep.max(std::time::Duration::from_millis(MAX_HOT_MS))
}

/// Runtime safety wall-clock ceiling for frame-aware hot TTL (`max(keep, RUNTIME_MAX_HOT_MS)`).
#[inline]
pub(super) fn runtime_max_hot_for(keep: std::time::Duration) -> std::time::Duration {
    keep.max(std::time::Duration::from_millis(RUNTIME_MAX_HOT_MS))
}

/// Safety margin before `hot_for()` expiry during which `ucl-watch-walk` resumes scanning a
/// cooling block so there is zero blind window across hot -> cold transitions.
/// Returns `None` when `keep < 500 ms` so `ucl-watch-walk` bypasses hot-block skipping entirely
/// under short `UCL_WATCH_HOT_MS` overrides.
pub(super) fn walk_hot_margin(keep: std::time::Duration) -> Option<std::time::Duration> {
    if keep < std::time::Duration::from_millis(500) {
        return None;
    }
    Some((keep / 3).clamp(std::time::Duration::from_millis(250), std::time::Duration::from_millis(500)))
}

/// Safety margin (in frames) before `hot_frames()` expiry during which `ucl-watch-walk` resumes
/// scanning a cooling block so a frame flip between walk and submit can never leave a blind
/// window. Returns `None` when `keep_frames < 3` (too tight for frame-extended walk skipping).
pub(super) fn walk_hot_frame_margin(keep_frames: u64) -> Option<u64> {
    if keep_frames < 3 {
        return None;
    }
    Some((keep_frames / 4).clamp(2, 4))
}

/// Whether a hot block written `elapsed` ago (`frames_elapsed` present frames ago) remains hot:
/// - Always hot while `elapsed < keep` (wall-time floor, e.g. 1,500 ms at high FPS).
/// - Also stays hot while `keep_frames > 0 && frames_elapsed < keep_frames && elapsed < ceiling`
///   (frame-count floor at low FPS, capped by `ceiling = max(keep, max_keep)` so stalled/paused
///   menus still cool).
#[inline]
pub(super) fn block_is_hot(
    elapsed: std::time::Duration,
    frames_elapsed: u64,
    keep: std::time::Duration,
    keep_frames: u64,
    max_keep: std::time::Duration,
) -> bool {
    if elapsed < keep {
        return true;
    }
    keep_frames > 0 && frames_elapsed < keep_frames && elapsed < max_keep.max(keep)
}

/// Whether a hot block is guaranteed to remain hot across both `margin` wall time and
/// `walk_hot_frame_margin(keep_frames)` frames, so `ucl-watch-walk` can safely skip scanning it
/// with zero blind window (`fresh_hot ⊆ hot`).
#[inline]
pub(super) fn block_is_fresh_for_walk(
    elapsed: std::time::Duration,
    frames_elapsed: u64,
    keep: std::time::Duration,
    margin: std::time::Duration,
    keep_frames: u64,
    max_keep: std::time::Duration,
) -> bool {
    if elapsed < keep.saturating_sub(margin) {
        return true;
    }
    if let Some(frame_margin) = walk_hot_frame_margin(keep_frames) {
        return frames_elapsed < keep_frames.saturating_sub(frame_margin)
            && elapsed < max_keep.max(keep).saturating_sub(margin);
    }
    false
}

/// Effective frame-count TTL for a block under the two-tier expiry rule:
/// - **Tier 1 (one-shot / seeded, `write_frames <= 1`):** `0` -> expires strictly at wall-clock
///   `HOT_MS` (`1,500 ms`), so one-shot streaming texture/buffer uploads cool off promptly instead
///   of staying pinned hot for up to `MAX_HOT_MS` (`10 s`).
/// - **Tier 2 (repeated / dynamic, `write_frames >= 2`):** `keep_frames` (`UCL_WATCH_HOT_FRAMES`,
///   default `16`, capped at `MAX_HOT_MS`), preserving zero cold-block blind windows for dynamic
///   vertex/bone/CBV ring buffers written across frames even at low FPS.
///
/// Both `hot_runs_in_allocs_framed` (`take_hot`) and `fresh_hot_blocks_into_in_framed`
/// (`cold_walk_ranges`) derive their per-block frame TTL from this exact predicate so `fresh_hot`
/// and `hot_runs` never disagree.
#[inline]
pub(super) const fn effective_keep_frames(keep_frames: u64, write_frames: u8) -> u64 {
    if write_frames >= 2 { keep_frames } else { 0 }
}

/// Retention window for remembering recently-evicted one-shot blocks (`write_frames == 1`) so a
/// slow dynamic ring buffer written every 2–5 s promotes directly to Tier 2 on its second real
/// write instead of oscillating `1 -> evicted -> 0 -> 1`, while keeping `h.hot` cold in between.
pub(super) const RECENT_EVICTED_TTL: std::time::Duration = std::time::Duration::from_secs(30);
/// Hard cap on `HotBlocks::recent_evicted_one_shot` entries (~128 KiB worst-case memory).
pub(super) const RECENT_EVICTED_MAX: usize = 4096;

/// Per-64 KiB sub-block two-tier hot state inside one 256 KiB `HOT_BLOCK`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SubHotMeta {
    instant: std::time::Instant,
    last_frame: u64,
    write_frames: u8,
}

/// Per-block frame metadata for two-tier hot TTL, tracking both block-level summary fields and
/// four independent 64 KiB (`HOT_SUBBLOCK`) slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HotFrameMeta {
    instant: std::time::Instant,
    /// Last present frame on which a counted write occurred (or seed frame while `write_frames == 0`).
    last_frame: u64,
    /// Distinct present frames on which actual CPU writes were consumed for this block while hot:
    /// - `0`: newly mapped/registered/walk-peeked (not yet consumed by a write-watch reset look)
    /// - `1`: observed written in a single frame (one-shot Tier 1 -> expires at `HOT_MS`)
    /// - `>= 2`: observed written across 2+ distinct frames (repeated Tier 2 -> frame-aware TTL)
    write_frames: u8,
    /// Independent 64 KiB sub-block hotness slots for `[b + i*64K, b + (i+1)*64K)`.
    sub: [Option<SubHotMeta>; SUBBLOCKS_PER_HOT_BLOCK],
}

impl HotFrameMeta {
    #[inline]
    fn from_mask(mask: u8, instant: std::time::Instant, last_frame: u64, write_frames: u8) -> Self {
        let mut sub = [None; SUBBLOCKS_PER_HOT_BLOCK];
        for (i, slot) in sub.iter_mut().enumerate() {
            if mask & (1u8 << i) != 0 {
                *slot = Some(SubHotMeta { instant, last_frame, write_frames });
            }
        }
        Self { instant, last_frame, write_frames, sub }
    }

    #[inline]
    fn sub_mask(&self) -> u8 {
        let mut m = 0u8;
        for (i, slot) in self.sub.iter().enumerate() {
            if slot.is_some() {
                m |= 1u8 << i;
            }
        }
        m
    }

    /// Recompute `instant`, `last_frame`, and `write_frames` from active `sub` slots.
    /// Returns `false` when all 4 sub-blocks are cold (`None`).
    #[inline]
    fn sync_from_subs(&mut self) -> bool {
        let mut max_instant: Option<std::time::Instant> = None;
        let mut best_wf = 0u8;
        let mut best_lf = 0u64;
        for sm in self.sub.iter().flatten() {
            max_instant = Some(max_instant.map_or(sm.instant, |cur| cur.max(sm.instant)));
            if sm.write_frames > best_wf || (sm.write_frames == best_wf && sm.last_frame > best_lf) {
                best_wf = sm.write_frames;
                best_lf = sm.last_frame;
            }
        }
        let Some(inst) = max_instant else {
            return false;
        };
        self.instant = inst;
        self.write_frames = best_wf;
        self.last_frame = best_lf;
        true
    }
}

/// Bitmask of 64 KiB sub-blocks inside `HOT_BLOCK` `b` overlapping `[lo, hi)`.
#[inline]
fn sub_mask_for_span(b: usize, lo: usize, hi: usize) -> u8 {
    let b_end = b.saturating_add(HOT_BLOCK);
    let s_lo = lo.max(b);
    let s_hi = hi.min(b_end);
    if s_lo >= s_hi {
        return 0;
    }
    let first = (s_lo - b) / HOT_SUBBLOCK;
    let last = (s_hi - 1 - b) / HOT_SUBBLOCK;
    let mut mask = 0u8;
    for i in first..=last.min(SUBBLOCKS_PER_HOT_BLOCK - 1) {
        mask |= 1u8 << i;
    }
    mask
}

/// Emit contiguous active 64 KiB sub-block intervals `(lo, hi)` inside `HOT_BLOCK` `b` for `mask`.
#[inline]
fn for_each_mask_span(b: usize, mask: u8, mut f: impl FnMut(usize, usize)) {
    let mut i = 0usize;
    while i < SUBBLOCKS_PER_HOT_BLOCK {
        if mask & (1u8 << i) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < SUBBLOCKS_PER_HOT_BLOCK && mask & (1u8 << i) != 0 {
            i += 1;
        }
        f(
            b.saturating_add(start * HOT_SUBBLOCK),
            b.saturating_add(i * HOT_SUBBLOCK),
        );
    }
}

/// Minimum spacing between expiry re-checks in `HotBlocks::plan_cache` so blocks with staggered
/// 1 ms-apart timestamps batch their evictions instead of rebuilding hot runs on every submit.
const HOT_PLAN_EXPIRE_TICK: std::time::Duration = std::time::Duration::from_millis(50);

/// Cached output of `hot_runs_with_groups_at`: coalesced runs, live hot-block count, contiguous
/// per-allocation groups for parallel `GetWriteWatch`, and total covered bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HotRunPlan {
    pub(super) runs: Vec<(usize, usize)>,
    pub(super) hot_now: usize,
    pub(super) alloc_groups: Vec<std::ops::Range<usize>>,
    pub(super) covered: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HotPlanParams {
    keep: std::time::Duration,
    keep_frames: u64,
    max_keep: std::time::Duration,
    gap_cap: usize,
    adaptive: bool,
    cut_budget: usize,
}

struct CachedHotPlan {
    version: u64,
    alloc_regions_gen: Option<u64>,
    params: HotPlanParams,
    /// Earliest timestamp at which we must re-run expiry (`None` when `hot` is empty).
    next_expire_check_at: Option<std::time::Instant>,
    /// Earliest present frame at which a Tier 2 block can expire (`None` when no block depends on
    /// frame count to stay hot).
    next_expire_frame: Option<u64>,
    plan: Arc<HotRunPlan>,
}

#[derive(Default)]
pub(super) struct HotBlocks {
    /// block -> when a look or the walk last found a written page in it
    pub(super) hot: BTreeMap<usize, std::time::Instant>,
    /// companion two-tier frame metadata per hot block; verified against `hot[&b]` so direct
    /// inserts into `hot` (e.g. unit tests) are detected automatically without changing `hot`'s type.
    hot_frames: BTreeMap<usize, HotFrameMeta>,
    /// bounded recent-eviction memory `(evict_now, last_frame)` for expired one-shot (`write_frames == 1`)
    /// blocks so slow multi-frame ring buffers written every 2–5 s promote cleanly to Tier 2 on
    /// their second real consumed write while remaining evicted (zero scan cost) while cold.
    recent_evicted_one_shot: std::collections::HashMap<usize, (std::time::Instant, u64)>,
    /// the ranges `known` was made for
    ranges: Option<Arc<Vec<(usize, usize)>>>,
    /// sorted, deduplicated `HOT_BLOCK` (256 KiB) block bases of `ranges` (a block new to `ranges` starts hot)
    known: Vec<usize>,
    /// sorted, disjoint underlying `VirtualAlloc` allocations (`uma.watch_regions() + graphics_reservations()`)
    /// so `hot_runs` can coalesce hot blocks up to `hot_gap()` across `WATCH_GAP`-split `ranges`
    /// entries inside the same OS allocation without ever crossing an allocation boundary
    alloc_regions: Vec<(usize, usize)>,
    alloc_regions_gen: Option<u64>,
    /// monotonic mutation counter bumped when hot-block membership, `ranges`, or `alloc_regions`
    /// changes so steady-state submits reuse `plan_cache` without re-walking `hot`.
    version: u64,
    /// cached hot-run plan (`runs`, `hot_now`, `alloc_groups`, `covered`) valid while `version`,
    /// `ranges`, `alloc_regions_gen`, and expiry bounds remain unchanged.
    plan_cache: Option<CachedHotPlan>,
}

fn prune_recent_evicted(
    recent: &mut std::collections::HashMap<usize, (std::time::Instant, u64)>,
    now: std::time::Instant,
) {
    recent.retain(|_, &mut (evict_at, _)| now.saturating_duration_since(evict_at) <= RECENT_EVICTED_TTL);
    if recent.len() > RECENT_EVICTED_MAX {
        let excess = recent.len() - RECENT_EVICTED_MAX;
        let mut oldest: Vec<(std::time::Instant, usize)> =
            recent.iter().map(|(&b, &(at, _))| (at, b)).collect();
        oldest.select_nth_unstable_by_key(excess, |&(at, b)| (at, b));
        for &(_, b) in &oldest[..excess] {
            recent.remove(&b);
        }
    }
}

/// Seed the 64 KiB sub-blocks named by `mask` inside `HOT_BLOCK` `b` as hot without counting a
/// consumed CPU write (newly mapped `ranges` entry or pre-write `write_notes::mark_hot` hint).
/// Preserves existing per-subblock `write_frames` tiers and `last_frame` while `write_frames <= 1`.
#[inline]
fn seed_hot_submask(h: &mut HotBlocks, b: usize, mask: u8, now: std::time::Instant, frame: u64) {
    if mask == 0 {
        return;
    }
    let prev_t = h.hot.get(&b).copied();
    let mut meta = match prev_t {
        Some(prev_t) => match h.hot_frames.get(&b).copied().filter(|m| m.instant == prev_t) {
            Some(m) => m,
            None => HotFrameMeta::from_mask(ALL_SUBBLOCKS_MASK, prev_t, frame, 0),
        },
        None => HotFrameMeta {
            instant: now,
            last_frame: frame,
            write_frames: 0,
            sub: [None; SUBBLOCKS_PER_HOT_BLOCK],
        },
    };
    let prev_mask = if prev_t.is_some() { meta.sub_mask() } else { 0 };
    for i in 0..SUBBLOCKS_PER_HOT_BLOCK {
        if mask & (1u8 << i) == 0 {
            continue;
        }
        meta.sub[i] = match meta.sub[i] {
            Some(sm) => Some(SubHotMeta {
                instant: sm.instant.max(now),
                last_frame: if sm.write_frames >= 2 { sm.last_frame.max(frame) } else { sm.last_frame },
                write_frames: sm.write_frames,
            }),
            None => Some(SubHotMeta {
                instant: now,
                last_frame: frame,
                write_frames: 0,
            }),
        };
    }
    meta.instant = prev_t.map_or(now, |pt| pt.max(now));
    if meta.write_frames >= 2 {
        meta.last_frame = meta.last_frame.max(frame);
    }
    let next_mask = meta.sub_mask();
    if prev_t.is_none() || next_mask != prev_mask {
        h.version = h.version.wrapping_add(1);
    }
    h.hot.insert(b, meta.instant);
    h.hot_frames.insert(b, meta);
}

/// Seed every 64 KiB sub-block overlapping `[at, at + len)` as hot at `(now, frame)` without
/// falsely promoting one-shot blocks to the repeated-write tier.
pub(super) fn seed_hot_range_in_at(
    h: &mut HotBlocks,
    at: usize,
    len: usize,
    now: std::time::Instant,
    frame: u64,
) {
    if len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let mut b = at & !(HOT_BLOCK - 1);
    while b < end {
        let mask = sub_mask_for_span(b, at, end);
        seed_hot_submask(h, b, mask, now, frame);
        match b.checked_add(HOT_BLOCK) {
            Some(next) => b = next,
            None => break,
        }
    }
}

/// Record a consumed CPU write to 64 KiB sub-block `sb` at `(now, frame)`:
/// - First observed write (`Absent` or `write_frames == 0`): checks `recent_evicted_one_shot` and
///   promotes directly to `write_frames = 2` (Tier 2) if recently expired as a `write_frames == 1`
///   entry within `RECENT_EVICTED_TTL` (`30 s`) on an earlier frame (`frame > prev_frame`);
///   otherwise starts at `write_frames = 1`, `last_frame = frame`.
/// - Subsequent write on a strictly newer present frame (`frame > last_frame`): increments
///   `write_frames` (promoting `1 -> 2` into Tier 2) and updates `last_frame`.
/// - Same frame (`frame == last_frame`) or `frame == 0`: refreshes `instant` while keeping
///   `write_frames` unchanged.
#[inline]
fn touch_hot_subblock(h: &mut HotBlocks, sb: usize, now: std::time::Instant, frame: u64) {
    let b = sb & !(HOT_BLOCK - 1);
    let idx = (sb - b) / HOT_SUBBLOCK;
    let prev_t = h.hot.get(&b).copied();
    let prev_meta = prev_t.and_then(|t| h.hot_frames.get(&b).copied().filter(|m| m.instant == t));
    let remembered = h
        .recent_evicted_one_shot
        .remove(&sb)
        .or_else(|| (sb != b).then(|| h.recent_evicted_one_shot.remove(&b)).flatten());
    let promoted_from_evicted = remembered.is_some_and(|(evict_at, prev_frame)| {
        frame > prev_frame && now.saturating_duration_since(evict_at) <= RECENT_EVICTED_TTL
    });
    let mut meta = match (prev_t, prev_meta) {
        (_, Some(m)) => m,
        (Some(pt), None) => HotFrameMeta::from_mask(ALL_SUBBLOCKS_MASK, pt, frame, 0),
        (None, None) => HotFrameMeta {
            instant: now,
            last_frame: frame,
            write_frames: 0,
            sub: [None; SUBBLOCKS_PER_HOT_BLOCK],
        },
    };
    let prev_sub = meta.sub[idx];
    let (sub_lf, sub_wf) = match prev_sub {
        Some(sm) if sm.write_frames == 0 => (frame, if promoted_from_evicted { 2 } else { 1 }),
        Some(sm) if frame > sm.last_frame => (frame, sm.write_frames.saturating_add(1)),
        Some(sm) => {
            let wf = if sm.write_frames < 2 && promoted_from_evicted { 2 } else { sm.write_frames };
            (sm.last_frame, wf)
        }
        None => (frame, if promoted_from_evicted { 2 } else { 1 }),
    };
    meta.sub[idx] = Some(SubHotMeta { instant: now, last_frame: sub_lf, write_frames: sub_wf });
    let (blk_lf, blk_wf) = match prev_meta {
        Some(m) if m.write_frames == 0 => (frame, if promoted_from_evicted { 2 } else { 1 }),
        Some(m) if frame > m.last_frame => (frame, m.write_frames.saturating_add(1)),
        Some(m) => {
            let wf = if m.write_frames < 2 && promoted_from_evicted { 2 } else { m.write_frames };
            (m.last_frame, wf)
        }
        None => (frame, if promoted_from_evicted { 2 } else { 1 }),
    };
    meta.instant = prev_t.map_or(now, |pt| if now < pt { now } else { pt.max(now) });
    meta.last_frame = blk_lf;
    meta.write_frames = blk_wf;
    // Refreshing an already-hot sub-block forward extends its lifetime without changing hot
    // membership or coalesced runs; bump `version` only when membership grows or time moves back.
    if prev_t.is_none() || prev_sub.is_none() || prev_sub.is_some_and(|sm| now < sm.instant) {
        h.version = h.version.wrapping_add(1);
    }
    h.hot.insert(b, meta.instant);
    h.hot_frames.insert(b, meta);
}

#[cfg(test)]
#[inline]
fn touch_hot(h: &mut HotBlocks, b: usize, now: std::time::Instant, frame: u64) {
    for i in 0..SUBBLOCKS_PER_HOT_BLOCK {
        touch_hot_subblock(h, b.saturating_add(i * HOT_SUBBLOCK), now, frame);
    }
}

pub(super) static HOT: Mutex<Option<HotBlocks>> = Mutex::new(None);
/// the ranges of the last look, for the walk
pub(super) static WALK_RANGES: Mutex<Option<Arc<Vec<(usize, usize)>>>> = Mutex::new(None);
/// a look is at its write-watch calls: the walk stays out of the way (the kernel does one such
/// call at a time; with the walk going all the time, a look of 45 calls waited behind it for
/// ~1.3 ms in all)
pub(super) static LOOKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// looks, runs they took, bytes they covered, blocks the walk made hot
pub(super) static HOT_STATS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Whether `[prev_start, next_end)` lies strictly inside a single underlying `VirtualAlloc`
/// allocation in sorted, disjoint `alloc_regions` (never crossing an allocation boundary).
pub(super) fn same_alloc(alloc_regions: &[(usize, usize)], prev_start: usize, next_end: usize) -> bool {
    if alloc_regions.is_empty() || prev_start >= next_end {
        return false;
    }
    let idx = alloc_regions
        .partition_point(|&(a_base, a_size)| a_base.saturating_add(a_size) <= prev_start);
    alloc_regions
        .get(idx)
        .is_some_and(|&(a_base, a_size)| a_base <= prev_start && next_end <= a_base.saturating_add(a_size))
}

fn sorted_watch_ranges(ranges: &[(usize, usize)]) -> std::borrow::Cow<'_, [(usize, usize)]> {
    if ranges.windows(2).all(|w| w[0].0 <= w[1].0) {
        std::borrow::Cow::Borrowed(ranges)
    } else {
        let mut v = ranges.to_vec();
        v.sort_unstable();
        std::borrow::Cow::Owned(v)
    }
}

/// Tracked core of `hot_runs_in_allocs_framed`: returns `(runs, hot_now, earliest_wall_expire,
/// earliest_frame_expire, hot_spans)`. When `subblock_runs` is `true` (production `take_hot` /
/// `take_round`), expiry and run emission operate at 64 KiB (`HOT_SUBBLOCK`) granularity; when
/// `false` (legacy `HOT_BLOCK`-granularity unit tests), expiry and emission operate on whole
/// 256 KiB `HOT_BLOCK` entries.
#[allow(clippy::too_many_arguments)]
fn hot_runs_in_allocs_framed_tracked(
    h: &mut HotBlocks,
    ranges: &Arc<Vec<(usize, usize)>>,
    alloc_regions: &[(usize, usize)],
    now: std::time::Instant,
    frame: u64,
    keep: std::time::Duration,
    keep_frames: u64,
    max_keep: std::time::Duration,
    gap: usize,
    subblock_runs: bool,
) -> (
    Vec<(usize, usize)>,
    usize,
    Option<std::time::Instant>,
    Option<u64>,
    Vec<(usize, usize)>,
) {
    let sorted_ranges = sorted_watch_ranges(ranges);
    if !h.ranges.as_ref().is_some_and(|r| Arc::ptr_eq(r, ranges)) {
        // Compare byte coverage, not just block membership. A newly mapped page may
        // share a previously cooled 256 KiB block with an unrelated watched range.
        h.version = h.version.wrapping_add(1);
        let previous = h.ranges.replace(Arc::clone(ranges));
        let old = sorted_watch_ranges(previous.as_deref().map_or(&[], Vec::as_slice));
        let mut i = 0;
        let mut covered = 0;
        h.known.clear();
        for &(base, size) in sorted_ranges.iter() {
            let end = base.saturating_add(size);
            let mut at = base.max(covered);
            if at >= end {
                continue;
            }
            covered = end;
            let block = at & !(HOT_BLOCK - 1);
            let first = if h.known.last() == Some(&block) { block.saturating_add(HOT_BLOCK) } else { block };
            h.known.extend((first..end).step_by(HOT_BLOCK));
            while at < end {
                let Some(&(lo, len)) = old.get(i) else {
                    seed_hot_range_in_at(h, at, end - at, now, frame);
                    break;
                };
                let hi = lo.saturating_add(len);
                if hi <= at {
                    i += 1;
                } else if lo > at {
                    let stop = lo.min(end);
                    seed_hot_range_in_at(h, at, stop - at, now, frame);
                    at = stop;
                } else {
                    at = hi;
                }
            }
        }
    }
    let ceiling = max_keep.max(keep);
    let mut evicted_one_shot = false;
    let mut earliest_wall_expire: Option<std::time::Instant> = None;
    let mut earliest_frame_expire: Option<u64> = None;
    let mut any_sub_expired = false;
    let hot_before = h.hot.len();
    if subblock_runs {
        h.hot.retain(|&b, t| {
            let cur_t = *t;
            match h.hot_frames.entry(b) {
                std::collections::btree_map::Entry::Occupied(mut o) if o.get().instant == cur_t => {
                    let meta = o.get_mut();
                    for s in 0..SUBBLOCKS_PER_HOT_BLOCK {
                        let Some(sm) = meta.sub[s] else { continue };
                        let elapsed = now.saturating_duration_since(sm.instant);
                        if elapsed < keep {
                            if let Some(exp) = sm.instant.checked_add(keep) {
                                earliest_wall_expire = Some(earliest_wall_expire.map_or(exp, |cur| cur.min(exp)));
                            }
                            continue;
                        }
                        let eff_frames = effective_keep_frames(keep_frames, sm.write_frames);
                        let frames_elapsed = frame.saturating_sub(sm.last_frame);
                        if block_is_hot(elapsed, frames_elapsed, keep, eff_frames, ceiling) {
                            if let Some(exp) = sm.instant.checked_add(ceiling) {
                                earliest_wall_expire = Some(earliest_wall_expire.map_or(exp, |cur| cur.min(exp)));
                            }
                            let exp_frame = sm.last_frame.saturating_add(eff_frames);
                            earliest_frame_expire =
                                Some(earliest_frame_expire.map_or(exp_frame, |cur| cur.min(exp_frame)));
                        } else {
                            meta.sub[s] = None;
                            any_sub_expired = true;
                            if sm.write_frames == 1 {
                                h.recent_evicted_one_shot
                                    .insert(b.saturating_add(s * HOT_SUBBLOCK), (now, sm.last_frame));
                                evicted_one_shot = true;
                            }
                        }
                    }
                    if meta.sync_from_subs() {
                        *t = meta.instant;
                        true
                    } else {
                        o.remove();
                        false
                    }
                }
                entry => {
                    let elapsed = now.saturating_duration_since(cur_t);
                    if elapsed < keep {
                        if let Some(exp) = cur_t.checked_add(keep) {
                            earliest_wall_expire = Some(earliest_wall_expire.map_or(exp, |cur| cur.min(exp)));
                        }
                        return true;
                    }
                    if let std::collections::btree_map::Entry::Occupied(o) = entry {
                        o.remove();
                    }
                    false
                }
            }
        });
    } else {
        h.hot.retain(|&b, &mut t| {
            let elapsed = now.saturating_duration_since(t);
            // Inside the wall-clock floor neither tier can expire. Avoid a second
            // tree lookup per hot block on every submit.
            if elapsed < keep {
                if let Some(exp) = t.checked_add(keep) {
                    earliest_wall_expire = Some(earliest_wall_expire.map_or(exp, |cur| cur.min(exp)));
                }
                return true;
            }
            let meta = h.hot_frames.get(&b).copied().filter(|m| m.instant == t);
            let alive = match meta {
                Some(meta) => {
                    let eff_frames = effective_keep_frames(keep_frames, meta.write_frames);
                    let frames_elapsed = frame.saturating_sub(meta.last_frame);
                    let keep_alive = block_is_hot(elapsed, frames_elapsed, keep, eff_frames, ceiling);
                    if keep_alive {
                        if let Some(exp) = t.checked_add(ceiling) {
                            earliest_wall_expire = Some(earliest_wall_expire.map_or(exp, |cur| cur.min(exp)));
                        }
                        let exp_frame = meta.last_frame.saturating_add(eff_frames);
                        earliest_frame_expire =
                            Some(earliest_frame_expire.map_or(exp_frame, |cur| cur.min(exp_frame)));
                    }
                    keep_alive
                }
                None => {
                    // Entry was inserted directly into `h.hot` without matching frame metadata:
                    // treat as one-shot (strict wall-clock `keep`), matching `fresh_hot_blocks_into_in_framed`.
                    elapsed < keep
                }
            };
            if !alive {
                h.hot_frames.remove(&b);
                if let Some(m) = meta {
                    if m.write_frames == 1 {
                        h.recent_evicted_one_shot.insert(b, (now, m.last_frame));
                        evicted_one_shot = true;
                    }
                }
            }
            alive
        });
    }
    if h.hot.len() != hot_before || any_sub_expired {
        h.version = h.version.wrapping_add(1);
    }
    if evicted_one_shot {
        prune_recent_evicted(&mut h.recent_evicted_one_shot, now);
    }
    if h.hot_frames.len() > h.hot.len() {
        h.hot_frames.retain(|b, _| h.hot.contains_key(b));
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut hot_spans: Vec<(usize, usize)> = Vec::new();
    let mut range_cursor = 0usize;
    let mut push_segment = |seg_lo: usize, seg_hi: usize| {
        if subblock_runs {
            match hot_spans.last_mut() {
                Some(last) if seg_lo <= last.1 => last.1 = last.1.max(seg_hi),
                _ => hot_spans.push((seg_lo, seg_hi)),
            }
        }
        while range_cursor < sorted_ranges.len()
            && sorted_ranges[range_cursor].0.saturating_add(sorted_ranges[range_cursor].1) <= seg_lo
        {
            range_cursor += 1;
        }
        let mut j = range_cursor;
        while let Some(&(base, size)) = sorted_ranges.get(j) {
            if base >= seg_hi {
                break;
            }
            let (lo, hi) = (seg_lo.max(base), seg_hi.min(base.saturating_add(size)));
            if lo < hi {
                match runs.last_mut() {
                    // one call for hot blocks up to `gap` apart inside the same watched range or
                    // across `WATCH_GAP`-split watched ranges in the same `VirtualAlloc` allocation:
                    // a call waits on the OS memory lock and costs more than walking a cold gap
                    Some(last)
                        if lo >= last.0
                            && lo.saturating_sub(last.0.saturating_add(last.1)) <= gap
                            && (last.0 >= base || same_alloc(alloc_regions, last.0, hi)) =>
                    {
                        last.1 = last.1.max(hi - last.0);
                    }
                    _ => runs.push((lo, hi - lo)),
                }
            }
            j += 1;
        }
    };
    for (&b, &t) in h.hot.iter() {
        if subblock_runs {
            let mask = h
                .hot_frames
                .get(&b)
                .filter(|m| m.instant == t)
                .map_or(ALL_SUBBLOCKS_MASK, HotFrameMeta::sub_mask);
            for_each_mask_span(b, mask, &mut push_segment);
        } else {
            push_segment(b, b.saturating_add(HOT_BLOCK));
        }
    }
    (runs, h.hot.len(), earliest_wall_expire, earliest_frame_expire, hot_spans)
}

/// Pure core of `hot_runs` with optional underlying `VirtualAlloc` bounds (`alloc_regions`) and
/// frame-aware TTL (`keep`, `keep_frames`, `max_keep`): updates known blocks without
/// reallocating/hashing in steady state, expires cold blocks past BOTH `keep` and `keep_frames`
/// (or past `max_keep`), and returns coalesced runs bridging gaps up to `gap` within the same
/// watched range OR across adjacent `WATCH_GAP`-split ranges that belong to the same `VirtualAlloc`
/// allocation (never crossing an allocation boundary), plus the live hot-block count.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn hot_runs_in_allocs_framed(
    h: &mut HotBlocks,
    ranges: &Arc<Vec<(usize, usize)>>,
    alloc_regions: &[(usize, usize)],
    now: std::time::Instant,
    frame: u64,
    keep: std::time::Duration,
    keep_frames: u64,
    max_keep: std::time::Duration,
    gap: usize,
) -> (Vec<(usize, usize)>, usize) {
    let (runs, hot_now, _, _, _) = hot_runs_in_allocs_framed_tracked(
        h,
        ranges,
        alloc_regions,
        now,
        frame,
        keep,
        keep_frames,
        max_keep,
        gap,
        false,
    );
    h.plan_cache = None;
    (runs, hot_now)
}

/// Pure core of `hot_runs` with wall-clock-only expiry (`keep_frames = 0`).
#[cfg(test)]
pub(super) fn hot_runs_in_allocs(
    h: &mut HotBlocks,
    ranges: &Arc<Vec<(usize, usize)>>,
    alloc_regions: &[(usize, usize)],
    now: std::time::Instant,
    keep: std::time::Duration,
    gap: usize,
) -> (Vec<(usize, usize)>, usize) {
    hot_runs_in_allocs_framed(h, ranges, alloc_regions, now, 0, keep, 0, keep, gap)
}

/// Pure core of `hot_runs` without separate allocation bounds (treats each `ranges` entry as its
/// own allocation boundary).
#[cfg(test)]
pub(super) fn hot_runs_in(
    h: &mut HotBlocks,
    ranges: &Arc<Vec<(usize, usize)>>,
    now: std::time::Instant,
    keep: std::time::Duration,
    gap: usize,
) -> (Vec<(usize, usize)>, usize) {
    hot_runs_in_allocs(h, ranges, &[], now, keep, gap)
}

/// Monotonically install a fresh `(res_gen, allocs)` snapshot into `h`: ignores any older
/// `res_gen` produced by a slower concurrent reader while allowing same-generation refreshes
/// (e.g., when `Uma::watch_regions()` changes driver watch segments under an unchanged `res_gen`).
fn update_alloc_regions_monotonic(h: &mut HotBlocks, res_gen: u64, allocs: Vec<(usize, usize)>) {
    if h.alloc_regions_gen.is_none_or(|cur| res_gen >= cur) {
        if h.alloc_regions_gen != Some(res_gen) || h.alloc_regions != allocs {
            h.version = h.version.wrapping_add(1);
        }
        h.alloc_regions_gen = Some(res_gen);
        h.alloc_regions = allocs;
    }
}

// Cut the largest whole cold gaps inside existing runs using exact sorted, disjoint active
// hot spans `(lo, hi)`. Never joins two runs or cuts an active hot span.
fn bounded_watch_runs_for_spans(
    runs: Vec<(usize, usize)>,
    hot_spans: &[(usize, usize)],
    budget: usize,
) -> Vec<(usize, usize)> {
    if budget == 0 || hot_spans.len() < 2 {
        return runs;
    }
    use std::cmp::Reverse;
    let mut holes = std::collections::BinaryHeap::new();
    let mut prev_end: Option<usize> = None;
    let mut j = 0;
    for &(b, b_end) in hot_spans {
        let start = prev_end.replace(b_end);
        let Some(a) = start else { continue };
        if b.saturating_sub(a) < (2 << 20) {
            continue;
        }
        while j < runs.len() && runs[j].0.saturating_add(runs[j].1) <= a {
            j += 1;
        }
        let Some(&(base, bytes)) = runs.get(j) else { break };
        if base < a && b < base.saturating_add(bytes) {
            holes.push(Reverse((b - a, a, b)));
            if holes.len() > budget {
                holes.pop();
            }
        }
    }
    if holes.is_empty() {
        return runs;
    }
    let mut cuts: Vec<_> = holes.into_iter().map(|Reverse((_, a, b))| (a, b)).collect();
    cuts.sort_unstable();
    let mut cuts = cuts.into_iter().peekable();
    let mut out = Vec::with_capacity(runs.len() + cuts.len());
    for (mut base, bytes) in runs {
        let end = base.saturating_add(bytes);
        while let Some(&(a, b)) = cuts.peek() {
            if a >= end {
                break;
            }
            debug_assert!(base < a && b < end);
            out.push((base, a - base));
            base = b;
            cuts.next();
        }
        out.push((base, end - base));
    }
    out
}

// Cut the largest whole cold gaps inside existing runs. Never join two runs or
// cut a partially hot block. At most one extra GetWriteWatch call per cut.
#[cfg(test)]
fn bounded_watch_runs(
    runs: Vec<(usize, usize)>,
    hot: &BTreeMap<usize, std::time::Instant>,
    budget: usize,
) -> Vec<(usize, usize)> {
    let spans: Vec<(usize, usize)> = hot.keys().map(|&b| (b, b.saturating_add(HOT_BLOCK))).collect();
    bounded_watch_runs_for_spans(runs, &spans, budget)
}

/// Default maximum extra `GetWriteWatch` cuts splitting cold holes `>= 2 MiB` inside coalesced
/// hot runs (`UCL_WATCH_EXTRA_CALLS`, clamped to `64`).
pub(super) const DEFAULT_WATCH_EXTRA_CALLS: usize = 48;

pub(super) fn watch_cut_budget_for(env: Option<&str>) -> usize {
    env.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_WATCH_EXTRA_CALLS)
        .min(64)
}

// `UCL_WATCH_GAP_MB` caps the max coalescing gap; `UCL_WATCH_EXTRA_CALLS` (default 48, max 64)
// can still cut the largest cold holes >= 2 MiB inside those coalesced runs.
fn watch_cut_budget() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| watch_cut_budget_for(std::env::var("UCL_WATCH_EXTRA_CALLS").ok().as_deref()))
}

#[cfg(test)]
mod bounded_run_tests {
    use super::*;

    #[test]
    fn explicit_extra_calls_survive_manual_gap() {
        // Process-wide env switches are OnceLock-cached; isolate in a fresh child process.
        const CHILD: &str = "UCL_TEST_WATCH_CUT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::d3d12x::title_textures::hot_blocks::bounded_run_tests::explicit_extra_calls_survive_manual_gap",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("UCL_WATCH_GAP_MB", "32")
                .env("UCL_WATCH_EXTRA_CALLS", "16")
                .env("UCL_WATCH_ADAPTIVE_GAP", "1")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "child test failed ({:?}):\n{}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
            return;
        }
        assert_eq!(hot_gap(), 32 << 20);
        assert!(!adaptive_watch_gap());
        assert_eq!(watch_cut_budget(), 16);
    }

    #[test]
    fn bounded_refresh_splits_largest_cold_gaps_with_no_coverage_loss() {
        let mb = 1usize << 20;
        let base = 1usize << 30;
        let t = std::time::Instant::now();
        let hot: BTreeMap<_, _> = [0, 3, 10, 14, 21, 24].map(|i| (base + i * mb, t)).into();
        let runs = vec![(base, 14 * mb + HOT_BLOCK), (base + 21 * mb, 3 * mb + HOT_BLOCK)];
        let before: usize = runs.iter().map(|x| x.1).sum();
        for budget in [0, 1, 2, 4, 64] {
            let got = bounded_watch_runs(runs.clone(), &hot, budget);
            assert_eq!(got.len(), runs.len() + budget.min(4));
            for &b in hot.keys() {
                assert!(got.iter().any(|&(a, n)| a <= b && b + HOT_BLOCK <= a + n));
            }
            assert!(got.iter().all(|&(a, n)| n > 0 && runs.iter().any(|&(p, size)| p <= a && a + n <= p + size)));
            let after: usize = got.iter().map(|x| x.1).sum();
            if budget == 0 { assert_eq!(got, runs); }
            if budget == 1 { assert_eq!(before - after, 7 * mb - HOT_BLOCK); }
            if budget >= 4 { assert_eq!(after, hot.len() * HOT_BLOCK); }
            eprintln!("bounded refresh extra={budget} bytes={after} calls={}", got.len());
        }
    }
}

/// Group sorted, disjoint `runs` into contiguous index ranges belonging to the same underlying OS
/// `VirtualAlloc` allocation in sorted, disjoint `alloc_regions`. Never splits a single OS
/// allocation across two groups so parallel `GetWriteWatch` workers never contend on a per-VAD
/// kernel lock. Returns empty when `alloc_regions` is empty (unknown allocation boundaries -> stay
/// sequential).
pub(super) fn group_runs_by_alloc(
    runs: &[(usize, usize)],
    alloc_regions: &[(usize, usize)],
) -> Vec<std::ops::Range<usize>> {
    if runs.is_empty() || alloc_regions.is_empty() {
        return Vec::new();
    }
    let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
    let mut alloc_cursor = 0usize;
    let mut last_alloc: Option<usize> = None;
    for (i, &(base, size)) in runs.iter().enumerate() {
        let end = base.saturating_add(size);
        while alloc_cursor < alloc_regions.len()
            && alloc_regions[alloc_cursor]
                .0
                .saturating_add(alloc_regions[alloc_cursor].1)
                <= base
        {
            alloc_cursor += 1;
        }
        let cur_alloc = alloc_regions
            .get(alloc_cursor)
            .filter(|&&(a_base, a_size)| a_base <= base && end <= a_base.saturating_add(a_size))
            .map(|_| alloc_cursor);
        match (groups.last_mut(), cur_alloc, last_alloc) {
            (Some(last), Some(a), Some(prev)) if a == prev => {
                last.end = i + 1;
            }
            _ => {
                groups.push(i..i + 1);
                last_alloc = cur_alloc;
            }
        }
    }
    groups
}

// Only change the amount of cold space bridged by a scan. Never demote a hot
// page, cross an allocation, disable the cold walker or shorten its TTL.
fn density_gap(cap: usize, active: usize, known: usize, adaptive: bool) -> usize {
    if !adaptive || known == 0 || active == 0 || active >= known {
        return cap;
    }
    let divisor = if active <= known / 8 { 8 }
        else if active <= known / 4 { 4 }
        else if active <= known / 2 { 2 }
        else { 1 };
    cap / divisor
}

fn adaptive_watch_gap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_WATCH_ADAPTIVE_GAP").is_ok_and(|s| s.trim() == "1")
        && std::env::var_os("UCL_WATCH_GAP_MB").is_none())
}

/// Snapshot sorted, disjoint underlying OS `VirtualAlloc` allocations (`Uma::watch_regions` +
/// `graphics_reservations`) while keeping `HOT` a leaf lock.
pub(super) fn alloc_regions_snapshot() -> Vec<(usize, usize)> {
    let res_gen = crate::hle::kernelx::graphics_reservations_gen();
    {
        let g = HOT.lock().unwrap();
        if let Some(h) = g.as_ref() {
            if h.alloc_regions_gen == Some(res_gen) && !h.alloc_regions.is_empty() {
                return h.alloc_regions.clone();
            }
        }
    }
    let mut allocs = crate::gpu::uma::get().map_or_else(Vec::new, |u| u.watch_regions());
    allocs.extend(crate::hle::kernelx::graphics_reservations());
    allocs.sort_unstable();
    let mut g = HOT.lock().unwrap();
    let h = g.get_or_insert_with(HotBlocks::default);
    update_alloc_regions_monotonic(h, res_gen, allocs);
    h.alloc_regions.clone()
}

/// Compute or reuse `h.plan_cache` for `(ranges, now, frame, params)`. Fast-path hits return an
/// `Arc::clone` without walking `h.hot`, `bounded_watch_runs`, or `group_runs_by_alloc`.
fn cached_hot_runs_with_groups_in(
    h: &mut HotBlocks,
    ranges: &Arc<Vec<(usize, usize)>>,
    now: std::time::Instant,
    frame: u64,
    params: HotPlanParams,
) -> Arc<HotRunPlan> {
    let ranges_match = h.ranges.as_ref().is_some_and(|r| Arc::ptr_eq(r, ranges));
    if ranges_match {
        if let Some(cached) = h.plan_cache.as_ref() {
            let wall_ok = cached.next_expire_check_at.is_none_or(|exp| now < exp);
            let frame_ok = cached.next_expire_frame.is_none_or(|exp_f| frame < exp_f);
            if cached.version == h.version
                && cached.alloc_regions_gen == h.alloc_regions_gen
                && cached.params == params
                && cached.plan.hot_now == h.hot.len()
                && wall_ok
                && frame_ok
            {
                return Arc::clone(&cached.plan);
            }
        }
    }
    let allocs = std::mem::take(&mut h.alloc_regions);
    let gap = density_gap(params.gap_cap, h.hot.len(), h.known.len(), params.adaptive);
    let (runs, hot_now, earliest_wall_expire, earliest_frame_expire, hot_spans) =
        hot_runs_in_allocs_framed_tracked(
            h,
            ranges,
            &allocs,
            now,
            frame,
            params.keep,
            params.keep_frames,
            params.max_keep,
            gap,
            true,
        );
    let runs = bounded_watch_runs_for_spans(runs, &hot_spans, params.cut_budget);
    let alloc_groups = group_runs_by_alloc(&runs, &allocs);
    let covered = runs.iter().map(|r| r.1).sum();
    h.alloc_regions = allocs;
    let plan = Arc::new(HotRunPlan { runs, hot_now, alloc_groups, covered });
    let tick = HOT_PLAN_EXPIRE_TICK.min(params.keep);
    let tick_floor = now.checked_add(tick);
    let next_expire_check_at =
        earliest_wall_expire.map(|exp| tick_floor.map_or(exp, |floor| exp.max(floor)));
    h.plan_cache = Some(CachedHotPlan {
        version: h.version,
        alloc_regions_gen: h.alloc_regions_gen,
        params,
        next_expire_check_at,
        next_expire_frame: earliest_frame_expire,
        plan: Arc::clone(&plan),
    });
    plan
}

/// The hot blocks of `ranges` as runs, each strictly inside one OS `VirtualAlloc` allocation (a
/// write-watch call covers one allocation), how many blocks are hot, and contiguous per-allocation
/// index groups over `runs` for contention-free parallel `GetWriteWatch` dispatch. Reuses the
/// cached plan on steady-state submits when neither hot-block membership nor expiry bounds moved.
pub(super) fn hot_runs_with_groups_at(
    ranges: &Arc<Vec<(usize, usize)>>,
    now: std::time::Instant,
    frame: u64,
) -> Arc<HotRunPlan> {
    let res_gen = crate::hle::kernelx::graphics_reservations_gen();
    let keep = hot_for();
    let keep_frames = hot_frames();
    let max_keep = runtime_max_hot_for(keep);
    let params = HotPlanParams {
        keep,
        keep_frames,
        max_keep,
        gap_cap: hot_gap(),
        adaptive: adaptive_watch_gap(),
        cut_budget: watch_cut_budget(),
    };
    {
        let mut g = HOT.lock().unwrap();
        if let Some(h) = g.as_mut() {
            if h.alloc_regions_gen == Some(res_gen)
                && h.ranges.as_ref().is_some_and(|r| Arc::ptr_eq(r, ranges))
            {
                return cached_hot_runs_with_groups_in(h, ranges, now, frame, params);
            }
        }
    }
    // Fetch underlying allocation bounds strictly outside `HOT.lock()` so `HOT` stays a leaf lock.
    // `Uma::watch_regions()` already incorporates any per-window driver watch segments.
    let mut allocs = crate::gpu::uma::get().map_or_else(Vec::new, |u| u.watch_regions());
    allocs.extend(crate::hle::kernelx::graphics_reservations());
    allocs.sort_unstable();
    let mut g = HOT.lock().unwrap();
    let h = g.get_or_insert_with(HotBlocks::default);
    update_alloc_regions_monotonic(h, res_gen, allocs);
    cached_hot_runs_with_groups_in(h, ranges, now, frame, params)
}

/// The hot blocks of `ranges` as runs, each strictly inside one OS `VirtualAlloc` allocation (a
/// write-watch call covers one allocation), and how many blocks are hot, at `(now, frame)`.
pub(super) fn hot_runs_at(
    ranges: &Arc<Vec<(usize, usize)>>,
    now: std::time::Instant,
    frame: u64,
) -> (Vec<(usize, usize)>, usize) {
    let plan = hot_runs_with_groups_at(ranges, now, frame);
    (plan.runs.clone(), plan.hot_now)
}

/// Snapshot sorted `HOT_BLOCK` bases in `h` that are freshly hot across BOTH wall-time and
/// frame-count safety margins into `out` without reallocating in steady state. Returns `false`
/// when `walk_hot_margin(keep)` is `None` (`keep < 500 ms`), signalling `ucl-watch-walk` to bypass
/// hot-block skipping.
#[cfg(test)]
pub(super) fn fresh_hot_blocks_into_in_framed(
    h: &HotBlocks,
    now: std::time::Instant,
    frame: u64,
    keep: std::time::Duration,
    keep_frames: u64,
    max_keep: std::time::Duration,
    out: &mut Vec<usize>,
) -> bool {
    out.clear();
    let Some(margin) = walk_hot_margin(keep) else {
        return false;
    };
    let ceiling = max_keep.max(keep);
    for (&b, &t) in h.hot.iter() {
        let elapsed = now.saturating_duration_since(t);
        if elapsed < keep.saturating_sub(margin) {
            out.push(b);
            continue;
        }
        if keep_frames == 0 {
            continue;
        }
        let is_fresh = match h.hot_frames.get(&b).copied() {
            Some(meta) if meta.instant == t => {
                let eff_frames = effective_keep_frames(keep_frames, meta.write_frames);
                block_is_fresh_for_walk(
                    elapsed,
                    frame.saturating_sub(meta.last_frame),
                    keep,
                    margin,
                    eff_frames,
                    ceiling,
                )
            }
            _ => {
                // Directly-inserted entry without matching frame metadata: only skip while strictly
                // inside the one-shot wall-time fresh window (`elapsed < keep - margin`).
                elapsed < keep.saturating_sub(margin)
            }
        };
        if is_fresh {
            out.push(b);
        }
    }
    true
}

/// Snapshot sorted 64 KiB (`HOT_SUBBLOCK`) bases in `h` that are freshly hot across BOTH wall-time
/// and frame-count safety margins into `out` without reallocating in steady state. Guarantees
/// `fresh_64k ⊆ production_hot_runs` with zero blind window on partial 256 KiB blocks.
pub(super) fn fresh_hot_subblocks_into_in_framed(
    h: &HotBlocks,
    now: std::time::Instant,
    frame: u64,
    keep: std::time::Duration,
    keep_frames: u64,
    max_keep: std::time::Duration,
    out: &mut Vec<usize>,
) -> bool {
    out.clear();
    let Some(margin) = walk_hot_margin(keep) else {
        return false;
    };
    let ceiling = max_keep.max(keep);
    let wall_fresh = keep.saturating_sub(margin);
    for (&b, &t) in h.hot.iter() {
        match h.hot_frames.get(&b).copied().filter(|m| m.instant == t) {
            Some(meta) => {
                for (s, slot) in meta.sub.iter().enumerate() {
                    let Some(sm) = *slot else { continue };
                    let elapsed = now.saturating_duration_since(sm.instant);
                    let is_fresh = if elapsed < wall_fresh {
                        true
                    } else if keep_frames == 0 {
                        false
                    } else {
                        let eff_frames = effective_keep_frames(keep_frames, sm.write_frames);
                        block_is_fresh_for_walk(
                            elapsed,
                            frame.saturating_sub(sm.last_frame),
                            keep,
                            margin,
                            eff_frames,
                            ceiling,
                        )
                    };
                    if is_fresh {
                        out.push(b.saturating_add(s * HOT_SUBBLOCK));
                    }
                }
            }
            None => {
                if now.saturating_duration_since(t) < wall_fresh {
                    for s in 0..SUBBLOCKS_PER_HOT_BLOCK {
                        out.push(b.saturating_add(s * HOT_SUBBLOCK));
                    }
                }
            }
        }
    }
    true
}

/// Snapshot sorted `HOT_BLOCK` bases in `h` that are freshly hot (`age < keep - margin`,
/// wall-clock-only `keep_frames = 0`) into `out`.
#[cfg(test)]
pub(super) fn fresh_hot_blocks_into_in(
    h: &HotBlocks,
    now: std::time::Instant,
    keep: std::time::Duration,
    out: &mut Vec<usize>,
) -> bool {
    fresh_hot_blocks_into_in_framed(h, now, 0, keep, 0, keep, out)
}

/// Snapshot sorted `HOT_BLOCK` bases in `h` that are freshly hot (`age < keep - margin`,
/// wall-clock-only `keep_frames = 0`).
#[cfg(test)]
pub(super) fn fresh_hot_blocks_in(
    h: &HotBlocks,
    now: std::time::Instant,
    keep: std::time::Duration,
) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    fresh_hot_blocks_into_in(h, now, keep, &mut out).then_some(out)
}

/// Snapshot sorted 64 KiB (`HOT_SUBBLOCK`) bases currently guaranteed hot across `walk_hot_margin`
/// and `walk_hot_frame_margin` into `out` so `ucl-watch-walk` skips redundant kernel
/// `GetWriteWatch(0)` calls on hot sub-blocks without per-pass heap allocations.
pub(super) fn fresh_hot_subblocks_into_at(
    now: std::time::Instant,
    frame: u64,
    out: &mut Vec<usize>,
) -> bool {
    out.clear();
    let keep = hot_for();
    if walk_hot_margin(keep).is_none() {
        return false;
    }
    let keep_frames = hot_frames();
    let max_keep = runtime_max_hot_for(keep);
    let g = HOT.lock().unwrap();
    let Some(h) = g.as_ref() else { return true };
    fresh_hot_subblocks_into_in_framed(h, now, frame, keep, keep_frames, max_keep, out)
}

/// Subtract sorted `unit`-sized hot blocks (`[b, b + unit)`) from sorted, disjoint allocation
/// `ranges` (`(base, size)`) into `out` (reusing its capacity). Every returned span stays strictly
/// inside one input allocation and `out ∪ (hot ∩ ranges) == ranges`.
fn cold_walk_ranges_with_unit_into(
    ranges: &[(usize, usize)],
    hot_blocks: &[usize],
    unit: usize,
    out: &mut Vec<(usize, usize)>,
) {
    out.clear();
    if hot_blocks.is_empty() {
        out.extend_from_slice(ranges);
        return;
    }
    out.reserve(ranges.len());
    // Maintain a monotonic cursor across sorted `ranges` (falling back to a full binary search if
    // any caller passes unsorted or overlapping spans). Loop invariant: every `hot_blocks[..j]`
    // ends at `<= prev_end`.
    let mut j = 0usize;
    let mut prev_end = 0usize;
    for &(base, size) in ranges {
        if size == 0 {
            continue;
        }
        let end = base.saturating_add(size);
        let mut cur = base;
        if base < prev_end {
            j = hot_blocks.partition_point(|&b| b.saturating_add(unit) <= cur);
        } else if j < hot_blocks.len() && hot_blocks[j].saturating_add(unit) <= cur {
            j += 1 + hot_blocks[j + 1..].partition_point(|&b| b.saturating_add(unit) <= cur);
        }
        prev_end = end;
        let mut k = j;
        while let Some(&b) = hot_blocks.get(k) {
            if b >= end {
                break;
            }
            if b > cur {
                out.push((cur, b - cur));
            }
            cur = cur.max(b.saturating_add(unit)).min(end);
            if cur >= end {
                break;
            }
            k += 1;
        }
        j = k;
        if cur < end {
            out.push((cur, end - cur));
        }
    }
}

/// Subtract sorted `HOT_SUBBLOCK` (`64 KiB`) `hot_subblocks` from sorted, disjoint allocation
/// `ranges` (`(base, size)`) into `out`.
pub(super) fn cold_walk_subblock_ranges_into(
    ranges: &[(usize, usize)],
    hot_subblocks: &[usize],
    out: &mut Vec<(usize, usize)>,
) {
    cold_walk_ranges_with_unit_into(ranges, hot_subblocks, HOT_SUBBLOCK, out);
}

/// Subtract sorted `HOT_BLOCK` `hot_blocks` (`[b, b + HOT_BLOCK)`) from sorted, disjoint allocation
/// `ranges` (`(base, size)`) into `out` (reusing its capacity). Every returned span stays strictly
/// inside one input allocation and `out ∪ (hot ∩ ranges) == ranges`.
#[cfg(test)]
pub(super) fn cold_walk_ranges_into(
    ranges: &[(usize, usize)],
    hot_blocks: &[usize],
    out: &mut Vec<(usize, usize)>,
) {
    cold_walk_ranges_with_unit_into(ranges, hot_blocks, HOT_BLOCK, out);
}

/// Subtract sorted `HOT_BLOCK` `hot_blocks` (`[b, b + HOT_BLOCK)`) from sorted, disjoint allocation
/// `ranges` (`(base, size)`). Every returned span stays strictly inside one input allocation and
/// `cold_walk_ranges(ranges, hot) ∪ (hot ∩ ranges) == ranges`.
#[cfg(test)]
pub(super) fn cold_walk_ranges(ranges: &[(usize, usize)], hot_blocks: &[usize]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    cold_walk_ranges_into(ranges, hot_blocks, &mut out);
    out
}

/// Promote cold 64 KiB (`HOT_SUBBLOCK`) sub-blocks discovered by `ucl-watch-walk`
/// (`GetWriteWatch(0)` peek) into `h.hot` / `h.hot_frames` at `(now, frame)`, returning how many
/// sub-blocks newly became hot. Preserves `write_frames` and `last_frame` on already-hot
/// sub-blocks so non-destructive walk peeks never falsely promote one-shot blocks to Tier 2.
pub(super) fn promote_walk_subblocks_at(
    h: &mut HotBlocks,
    subblocks: &[usize],
    now: std::time::Instant,
    frame: u64,
) -> u64 {
    let mut promoted = 0u64;
    for &sb in subblocks {
        let sb = sb & !(HOT_SUBBLOCK - 1);
        let b = sb & !(HOT_BLOCK - 1);
        let idx = (sb - b) / HOT_SUBBLOCK;
        match h.hot.entry(b) {
            std::collections::btree_map::Entry::Vacant(v) => {
                v.insert(now);
                h.hot_frames.insert(
                    b,
                    HotFrameMeta::from_mask(1u8 << idx, now, frame, 0),
                );
                promoted += 1;
            }
            std::collections::btree_map::Entry::Occupied(mut o) => {
                let prev_t = *o.get();
                let mut meta = match h.hot_frames.get(&b).copied().filter(|m| m.instant == prev_t) {
                    Some(m) => m,
                    None => HotFrameMeta::from_mask(ALL_SUBBLOCKS_MASK, prev_t, frame, 0),
                };
                match meta.sub[idx] {
                    Some(sm) => {
                        meta.sub[idx] = Some(SubHotMeta {
                            instant: sm.instant.max(now),
                            last_frame: if sm.write_frames >= 2 { sm.last_frame.max(frame) } else { sm.last_frame },
                            write_frames: sm.write_frames,
                        });
                    }
                    None => {
                        meta.sub[idx] = Some(SubHotMeta {
                            instant: now,
                            last_frame: frame,
                            write_frames: 0,
                        });
                        promoted += 1;
                    }
                }
                let next_t = prev_t.max(now);
                meta.instant = next_t;
                if meta.write_frames >= 2 {
                    meta.last_frame = meta.last_frame.max(frame);
                }
                *o.get_mut() = next_t;
                h.hot_frames.insert(b, meta);
            }
        }
    }
    if promoted > 0 {
        h.version = h.version.wrapping_add(1);
    }
    promoted
}

/// Promote cold `HOT_BLOCK` blocks discovered by `ucl-watch-walk` (`GetWriteWatch(0)` peek) into
/// `h.hot` at `(now, frame)` (returning how many newly became hot).
#[cfg(test)]
pub(super) fn promote_walk_blocks_at(
    h: &mut HotBlocks,
    blocks: &[usize],
    now: std::time::Instant,
    frame: u64,
) -> u64 {
    let mut promoted = 0u64;
    for &b in blocks {
        match h.hot.entry(b) {
            std::collections::btree_map::Entry::Vacant(v) => {
                v.insert(now);
                h.hot_frames.insert(b, HotFrameMeta::from_mask(ALL_SUBBLOCKS_MASK, now, frame, 0));
                promoted += 1;
            }
            std::collections::btree_map::Entry::Occupied(mut o) => {
                let prev_t = *o.get();
                let prev_meta = h.hot_frames.get(&b).copied().filter(|m| m.instant == prev_t);
                let next_t = prev_t.max(now);
                *o.get_mut() = next_t;
                let mut meta = match prev_meta {
                    Some(mut m) => {
                        m.instant = next_t;
                        if m.write_frames >= 2 {
                            m.last_frame = m.last_frame.max(frame);
                        }
                        for slot in &mut m.sub {
                            *slot = match *slot {
                                Some(sm) => Some(SubHotMeta {
                                    instant: sm.instant.max(now),
                                    last_frame: if sm.write_frames >= 2 { sm.last_frame.max(frame) } else { sm.last_frame },
                                    write_frames: sm.write_frames,
                                }),
                                None => Some(SubHotMeta { instant: now, last_frame: frame, write_frames: 0 }),
                            };
                        }
                        m
                    }
                    None => HotFrameMeta::from_mask(ALL_SUBBLOCKS_MASK, next_t, frame, 0),
                };
                meta.instant = next_t;
                h.hot_frames.insert(b, meta);
            }
        }
    }
    if promoted > 0 {
        h.version = h.version.wrapping_add(1);
    }
    promoted
}

/// Promote cold `HOT_BLOCK` blocks discovered by `ucl-watch-walk` into `h.hot` (frame `0`).
#[cfg(test)]
pub(super) fn promote_walk_blocks(h: &mut HotBlocks, blocks: &[usize], now: std::time::Instant) -> u64 {
    promote_walk_blocks_at(h, blocks, now, 0)
}

/// Mark every `HOT_BLOCK` inside each `block_size`-aligned group touched by `pages` as hot from
/// `(now, frame)` on. `block_size` must be a non-zero power-of-two multiple of `HOT_BLOCK`.
#[cfg(test)]
pub(super) fn mark_pages_hot_in_at(
    h: &mut HotBlocks,
    pages: &[usize],
    now: std::time::Instant,
    frame: u64,
    block_size: usize,
) {
    debug_assert!(block_size >= HOT_BLOCK && block_size.is_power_of_two());
    let mask = !(block_size - 1);
    let mut last_group = usize::MAX;
    for &p in pages {
        let group = p & mask;
        if group == last_group {
            continue;
        }
        last_group = group;
        let mut b = group;
        let end = group.saturating_add(block_size);
        while b < end {
            touch_hot(h, b, now, frame);
            match b.checked_add(HOT_BLOCK) {
                Some(next) => b = next,
                None => break,
            }
        }
    }
}

/// Mark every `HOT_BLOCK` inside each `block_size`-aligned group touched by `pages` as hot from
/// `now` on (frame `0`). `block_size` must be a non-zero power-of-two multiple of `HOT_BLOCK`.
#[cfg(test)]
pub(super) fn mark_pages_hot_in(
    h: &mut HotBlocks,
    pages: &[usize],
    now: std::time::Instant,
    block_size: usize,
) {
    mark_pages_hot_in_at(h, pages, now, 0, block_size);
}

/// Refresh only the exact 64 KiB (`HOT_SUBBLOCK`) sub-blocks of `pages` that a look actually
/// scanned and found written at `(now, frame)`. Never expands to coarser `hot_block_bytes()`
/// groups during a submit look: promoting an unscanned sibling sub-block into `h.hot` before
/// `upload_all` checks `range_all_hot_in` would make `upload_all` skip `written_pages` on a
/// texture spanning that unscanned sibling.
pub(super) fn keep_hot_in_at(
    h: &mut HotBlocks,
    pages: &[usize],
    now: std::time::Instant,
    frame: u64,
) {
    let mut last = usize::MAX;
    for &p in pages {
        let sb = p & !(HOT_SUBBLOCK - 1);
        if sb != last {
            touch_hot_subblock(h, sb, now, frame);
            last = sb;
        }
    }
}

/// Refresh only the exact 64 KiB sub-blocks of `pages` (frame `0`).
#[cfg(test)]
pub(super) fn keep_hot_in(h: &mut HotBlocks, pages: &[usize], now: std::time::Instant) {
    keep_hot_in_at(h, pages, now, 0);
}

/// The 64 KiB sub-blocks of `pages`, which a look found written, are hot from `(now, frame)` on.
pub(super) fn keep_hot_at(pages: &[usize], now: std::time::Instant, frame: u64) {
    if pages.is_empty() {
        return;
    }
    if let Some(h) = HOT.lock().unwrap().as_mut() {
        keep_hot_in_at(h, pages, now, frame);
    }
}

/// The 64 KiB sub-blocks of `pages` are seeded into `HOT` as newly warm (`write_frames = 0`)
/// so the next `take_hot` look scans and resets any un-reset OS dirty bits there.
pub(super) fn seed_hot_blocks_at(pages: &[usize], now: std::time::Instant, frame: u64) {
    if pages.is_empty() {
        return;
    }
    let mut g = HOT.lock().unwrap();
    let h = g.get_or_insert_with(HotBlocks::default);
    let mut last = usize::MAX;
    for &p in pages {
        let sb = p & !(HOT_SUBBLOCK - 1);
        if sb != last {
            let b = sb & !(HOT_BLOCK - 1);
            let idx = (sb - b) / HOT_SUBBLOCK;
            seed_hot_submask(h, b, 1u8 << idx, now, frame);
            last = sb;
        }
    }
}

/// Whether every 64 KiB sub-block overlapping `[start, start + len)` is currently hot in `h`.
pub(super) fn range_all_hot_in(h: &HotBlocks, start: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let mut sb = start & !(HOT_SUBBLOCK - 1);
    while sb < end {
        let b = sb & !(HOT_BLOCK - 1);
        let idx = (sb - b) / HOT_SUBBLOCK;
        let Some(&t) = h.hot.get(&b) else {
            return false;
        };
        if let Some(meta) = h.hot_frames.get(&b).filter(|m| m.instant == t) {
            if meta.sub[idx].is_none() {
                return false;
            }
        }
        match sb.checked_add(HOT_SUBBLOCK) {
            Some(next) => sb = next,
            None => break,
        }
    }
    true
}

/// Whether half-open `[lo, hi)` overlaps any interval in sorted, disjoint half-open `spans`.
#[inline]
fn span_overlaps_sorted_half_open(lo: usize, hi: usize, spans: &[(usize, usize)]) -> bool {
    if lo >= hi || spans.is_empty() {
        return false;
    }
    let idx = spans.partition_point(|&(_, end)| end <= lo);
    spans.get(idx).is_some_and(|&(start, _)| start < hi)
}

/// Cool strictly-interior Tier-1 (`write_frames <= 1`) 64 KiB sub-blocks of `[src, src + size)`
/// that do NOT overlap any interval in `protected_spans` (sparse mapped ranges, mirror backing
/// ranges). Preserves partial boundary sub-blocks, Tier-2 dynamic sub-blocks (`write_frames >= 2`),
/// and any sub-block sharing space with `protected_spans`. Returns the number of sub-blocks cooled.
pub(super) fn cool_range_in(
    h: &mut HotBlocks,
    src: usize,
    size: usize,
    protected_spans: &[&[(usize, usize)]],
    now: std::time::Instant,
) -> usize {
    if size < HOT_SUBBLOCK {
        return 0;
    }
    let Some(first_sb) = src.checked_next_multiple_of(HOT_SUBBLOCK) else {
        return 0;
    };
    let Some(end) = src.checked_add(size) else {
        return 0;
    };
    let last_end = end & !(HOT_SUBBLOCK - 1);
    if first_sb >= last_end {
        return 0;
    }
    let mut cooled = 0usize;
    let mut evicted_one_shot = false;
    let mut sb = first_sb;
    while sb < last_end {
        let sb_end = sb.saturating_add(HOT_SUBBLOCK);
        let protected = protected_spans
            .iter()
            .any(|spans| span_overlaps_sorted_half_open(sb, sb_end, spans));
        if !protected {
            let b = sb & !(HOT_BLOCK - 1);
            let idx = (sb - b) / HOT_SUBBLOCK;
            if let Some(&t) = h.hot.get(&b) {
                if let std::collections::btree_map::Entry::Occupied(mut o) = h.hot_frames.entry(b) {
                    if o.get().instant == t {
                        let meta = o.get_mut();
                        if let Some(sm) = meta.sub[idx] {
                            if sm.write_frames <= 1 {
                                meta.sub[idx] = None;
                                cooled += 1;
                                if sm.write_frames == 1 {
                                    h.recent_evicted_one_shot.insert(sb, (now, sm.last_frame));
                                    evicted_one_shot = true;
                                }
                                if meta.sync_from_subs() {
                                    h.hot.insert(b, meta.instant);
                                } else {
                                    h.hot.remove(&b);
                                    o.remove();
                                }
                            }
                        }
                    }
                }
            }
        }
        sb = sb_end;
    }
    if cooled > 0 {
        h.version = h.version.wrapping_add(1);
    }
    if evicted_one_shot {
        prune_recent_evicted(&mut h.recent_evicted_one_shot, now);
    }
    cooled
}

/// Whether immediate Tier-1 clean-upload cooling is enabled (`UCL_WATCH_COOL_ON_CLEAN=1`,
/// default OFF). Kept opt-in because a whole upload bypasses `item_hashes_fresh` and the post-fill
/// peek, so immediately cooling a newly written Tier-1 sub-block could hide a concurrent CPU write
/// until a cold walk and prevent Tier-2 promotion on the second write frame.
pub(super) fn cool_on_clean_upload_for(env: Option<&str>) -> bool {
    matches!(env.map(str::trim), Some("1") | Some("true") | Some("TRUE"))
}

pub(super) fn cool_on_clean_upload() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cool_on_clean_upload_for(std::env::var("UCL_WATCH_COOL_ON_CLEAN").ok().as_deref())
    })
}

/// Immediately cool strictly-interior Tier-1 64 KiB sub-blocks of a clean, non-streaming resident
/// texture upload `[src, src + size)` that have zero overlap with `protected_spans` (sparse or
/// mirror ranges), when opt-in `UCL_WATCH_COOL_ON_CLEAN=1` is enabled.
/// Future writes remain covered by `mark_hot`, `note_known_write`, and background `ucl-watch-walk`.
pub(super) fn cool_after_clean_upload(
    src: usize,
    size: usize,
    protected_spans: &[&[(usize, usize)]],
) -> usize {
    if size < HOT_SUBBLOCK || !hot_looks() || !cool_on_clean_upload() {
        return 0;
    }
    let now = std::time::Instant::now();
    let mut g = HOT.lock().unwrap();
    let Some(h) = g.as_mut() else { return 0 };
    cool_range_in(h, src, size, protected_spans, now)
}

#[cfg(test)]
pub(super) fn subblock_write_frames_in(h: &HotBlocks, addr: usize) -> u8 {
    let sb = addr & !(HOT_SUBBLOCK - 1);
    let b = sb & !(HOT_BLOCK - 1);
    let idx = (sb - b) / HOT_SUBBLOCK;
    let Some(&t) = h.hot.get(&b) else { return 0 };
    let Some(meta) = h.hot_frames.get(&b).filter(|m| m.instant == t) else {
        return 0;
    };
    meta.sub[idx].map_or(0, |s| s.write_frames)
}

/// The `HOT_BLOCK` blocks of `pages`, which a look found written, are hot from `now` on at the
/// current frame counter (`present::frames()`, covering both `Present` and `PresentX` boundaries).
#[cfg(test)]
pub(super) fn keep_hot(pages: &[usize], now: std::time::Instant) {
    keep_hot_at(pages, now, super::super::present::frames());
}

#[cfg(test)]
mod hot_alloc_coalesce_tests {
    use super::*;

    #[test]
    fn refresh_gap_replay_preserves_all_hot_bytes_and_reports_scan_cost() {
        use std::time::{Duration, Instant};
        let cap = 8 << 20;
        assert_eq!(density_gap(cap, 1, 16, false), cap);
        assert_eq!(density_gap(cap, 16, 16, true), cap);
        assert_eq!(density_gap(0, 1, 16, true), 0);
        assert_eq!(density_gap(cap, 1, 0, true), cap);
        let step = (4usize << 20).max(HOT_BLOCK * 2);
        let base = 1usize << 30;
        let half = step * 64;
        let allocs = [(base, half), (base + half, half)];
        let ranges = Arc::new(allocs.to_vec());
        let t = Instant::now();
        let keep = Duration::from_secs(2);
        let mut h = HotBlocks::default();
        let _ = hot_runs_in_allocs(&mut h, &ranges, &allocs, t, keep, cap);
        h.hot.retain(|b, _| (*b - base) % step == 0);
        let snapshot = h.hot.keys().copied().collect::<Vec<_>>();
        let mut volumes = Vec::new();
        for enabled in [false, true] {
            let gap = density_gap(cap, h.hot.len(), h.known.len(), enabled);
            let start = Instant::now();
            let mut size = 0;
            let mut calls = 0;
            for _ in 0..64 {
                let (runs, _) = hot_runs_in_allocs(&mut h, &ranges, &allocs, t, keep, gap);
                size = runs.iter().map(|r| r.1).sum::<usize>();
                calls = runs.len();
                std::hint::black_box(&runs);
            }
            let elapsed = start.elapsed();
            let (runs, _) = hot_runs_in_allocs(&mut h, &ranges, &allocs, t, keep, gap);
            assert_eq!(snapshot.len(), 128);
            assert!(snapshot.iter().all(|b| runs.iter().any(|&(p,n)| p <= *b && p+n >= *b+HOT_BLOCK)));
            assert!(runs.iter().all(|&(p,n)| same_alloc(&allocs, p, p+n)));
            eprintln!("refresh planner adaptive={enabled} gap={gap} bytes={size} calls={calls} plans=64 us={}", elapsed.as_micros());
            volumes.push(size);
        }
        assert!(volumes[1] <= volumes[0]);
        if HOT_BLOCK <= 512 * 1024 {
            assert!(volumes[1] < volumes[0]);
        }
    }

    #[test]
    fn same_alloc_strictly_respects_allocation_boundaries() {
        let m = 1usize << 20;
        let allocs = [(0x1000 * m, 512 * m), (0x1200 * m, 512 * m)];
        // Inside first allocation: true.
        assert!(same_alloc(&allocs, 0x1010 * m, 0x1050 * m));
        // Exact full first allocation: true.
        assert!(same_alloc(&allocs, 0x1000 * m, 0x1200 * m));
        // Spanning across two adjacent VirtualAlloc regions (0x11FE..0x1202): MUST be false!
        assert!(!same_alloc(&allocs, 0x11FE * m, 0x1202 * m));
        // Empty alloc list or empty/inverted span: false.
        assert!(!same_alloc(&[], 0x1010 * m, 0x1020 * m));
        assert!(!same_alloc(&allocs, 0x1020 * m, 0x1020 * m));
    }

    #[test]
    fn hot_runs_coalesces_across_watch_gap_splits_in_same_alloc_but_never_crosses_allocs() {
        let m = 1usize << 20;
        let t0 = std::time::Instant::now();
        let keep = std::time::Duration::from_millis(1500);
        let gap = 64 * m;
        // Two adjacent 256 MiB OS VirtualAlloc allocations: A = [1000M, 1256M), B = [1256M, 1512M).
        let allocs = [(1000 * m, 256 * m), (1256 * m, 256 * m)];
        // `watch_ranges()` (WATCH_GAP = 8 MiB) split allocation A into 4 ranges separated by 12 MiB
        // cold gaps (< 64 MiB), plus 1 range in allocation B starting just 2 MiB after A's last range.
        let ranges = Arc::new(vec![
            (1000 * m, 2 * m), // A-0
            (1014 * m, 2 * m), // A-1 (12 MiB gap from A-0)
            (1028 * m, 2 * m), // A-2 (12 MiB gap from A-1)
            (1252 * m, 2 * m), // A-3 (222 MiB gap from A-2 -> must NOT merge with A-2)
            (1256 * m, 2 * m), // B-0 (2 MiB gap from A-3, but distinct allocation B -> MUST NOT merge!)
        ]);
        let mut hb = HotBlocks::default();
        let (runs, hot_count) = hot_runs_in_allocs(&mut hb, &ranges, &allocs, t0, keep, gap);
        assert_eq!(hot_count, 5 * (2 * m / HOT_BLOCK));
        // A-0..A-2 coalesce into ONE 30 MiB GetWriteWatch call (cutting 3 syscalls -> 1!),
        // A-3 stays separate (> 64 MiB from A-2), and B-0 stays separate (distinct VirtualAlloc!).
        assert_eq!(runs, vec![(1000 * m, 30 * m), (1252 * m, 2 * m), (1256 * m, 2 * m)]);

        // Every watched range must be covered by the returned runs (zero missed CPU writes).
        for &(base, size) in ranges.iter() {
            let covered = runs.iter().any(|&(rb, rs)| rb <= base && base + size <= rb + rs);
            assert!(covered, "watched range [{base:#x}, {:#x}) must be covered", base + size);
        }
    }

    #[test]
    fn expanded_cold_block_is_scanned_on_the_first_submit() {
        let b = HOT_BLOCK * 16;
        let p = 65536;
        let t = std::time::Instant::now();
        let keep = std::time::Duration::from_secs(1);
        let mut h = HotBlocks::default();
        let old = Arc::new(vec![(b, p), (b + 2 * p, p), (b + HOT_BLOCK, p)]);
        hot_runs_in(&mut h, &old, t, keep, 0);
        assert!(hot_runs_in(&mut h, &old, t + keep, keep, 0).0.is_empty());
        // Fill a hole inside a previously seen block. The adjacent block must stay cold.
        let new = Arc::new(vec![(b + HOT_BLOCK, p), (b, 3 * p)]);
        assert_eq!(hot_runs_in(&mut h, &new, t + keep, keep, 0).0, [(b, 3 * p)]);
        // Shrinking and splitting existing coverage must not extend its lifetime.
        assert!(hot_runs_in(&mut h, &old, t + keep * 2, keep, 0).0.is_empty());
        let moved = Arc::new(vec![(b + 3 * p, p)]);
        assert_eq!(hot_runs_in(&mut h, &moved, t + keep * 2, keep, 0).0, [(b + 3 * p, p)]);
    }

    #[test]
    fn known_block_diff_marks_only_new_blocks_hot_without_missing_unsorted_ranges() {
        let m = 1usize << 20;
        let per_2m = (2 * m) / HOT_BLOCK;
        let t0 = std::time::Instant::now();
        let t_mid = t0 + std::time::Duration::from_millis(500); // t0 blocks still hot
        let t1 = t0 + std::time::Duration::from_secs(2); // expires t0 blocks (keep = 1.5 s)
        let keep = std::time::Duration::from_millis(1500);
        let mut hb = HotBlocks::default();

        let r1 = Arc::new(vec![(100 * m, 4 * m)]); // blocks spanning [100M, 104M)
        let (_, n1) = hot_runs_in_allocs(&mut hb, &r1, &[(100 * m, 64 * m)], t0, keep, 64 * m);
        assert_eq!(n1, 2 * per_2m);

        // Unsorted ranges with BOTH old still-hot blocks (100M..104M) and new blocks (106M..108M):
        // must keep 100M & 102M timestamps at t0 (NOT refresh 102M via stale old_idx!) and must
        // cover ALL blocks via sorted `range_cursor` without dropping (100M, 4M).
        let r2 = Arc::new(vec![(106 * m, 2 * m), (100 * m, 4 * m)]);
        let (runs_mid, n_mid) = hot_runs_in_allocs(&mut hb, &r2, &[(100 * m, 64 * m)], t_mid, keep, 0);
        assert_eq!(n_mid, 3 * per_2m);
        assert_eq!(runs_mid, vec![(100 * m, 4 * m), (106 * m, 2 * m)]);
        assert_eq!(hb.hot.get(&(100 * m)), Some(&t0));
        assert_eq!(hb.hot.get(&(102 * m)), Some(&t0));
        assert_eq!(hb.hot.get(&(106 * m)), Some(&t_mid));

        // Now advance past t0 + keep (at t1 = t0 + 2s, t_mid + 1.5s == t1 so t_mid expires too;
        // check with an unsorted r3 at t1 that adds 110M while old blocks expire).
        let r3 = Arc::new(vec![(110 * m, 2 * m), (100 * m, 4 * m), (106 * m, 2 * m)]);
        let (runs3, n3) = hot_runs_in_allocs(&mut hb, &r3, &[(100 * m, 64 * m)], t1, keep, 64 * m);
        assert_eq!(n3, per_2m);
        assert_eq!(runs3, vec![(110 * m, 2 * m)]);
        let expected_known: Vec<usize> = (100 * m..104 * m)
            .step_by(HOT_BLOCK)
            .chain((106 * m..108 * m).step_by(HOT_BLOCK))
            .chain((110 * m..112 * m).step_by(HOT_BLOCK))
            .collect();
        assert_eq!(hb.known, expected_known);
    }

    #[test]
    fn alloc_regions_monotonic_guard_rejects_stale_generation_overwrite() {
        let m = 1usize << 20;
        let mut hb = HotBlocks::default();
        update_alloc_regions_monotonic(&mut hb, 5, vec![(100 * m, 64 * m)]);
        assert_eq!(hb.alloc_regions_gen, Some(5));
        assert_eq!(hb.alloc_regions, vec![(100 * m, 64 * m)]);

        // Newer generation replaces snapshot.
        update_alloc_regions_monotonic(&mut hb, 7, vec![(100 * m, 64 * m), (200 * m, 64 * m)]);
        assert_eq!(hb.alloc_regions_gen, Some(7));
        assert_eq!(hb.alloc_regions.len(), 2);

        // Stale generation (6 < 7) must NOT clobber newer snapshot.
        update_alloc_regions_monotonic(&mut hb, 6, vec![(100 * m, 64 * m)]);
        assert_eq!(hb.alloc_regions_gen, Some(7));
        assert_eq!(hb.alloc_regions.len(), 2);

        // Same generation (7 == 7) refreshes watch segments cleanly.
        update_alloc_regions_monotonic(&mut hb, 7, vec![(100 * m, 32 * m), (132 * m, 32 * m), (200 * m, 64 * m)]);
        assert_eq!(hb.alloc_regions_gen, Some(7));
        assert_eq!(hb.alloc_regions.len(), 3);
    }

    #[test]
    fn two_tier_hot_ttl_cools_one_shot_uploads_at_hot_ms_and_keeps_repeated_blocks_across_slow_frames() {
        use std::time::{Duration, Instant};

        assert_eq!(effective_keep_frames(16, 0), 0);
        assert_eq!(effective_keep_frames(16, 1), 0);
        assert_eq!(effective_keep_frames(16, 2), 16);
        assert_eq!(effective_keep_frames(16, u8::MAX), 16);

        let keep = Duration::from_millis(DEFAULT_HOT_MS);
        let max_keep = max_hot_for(keep);
        let base = 0x9_0000_0000usize;
        let b_one_shot = base;
        let b_same_frame = base + HOT_BLOCK;
        let b_frame_zero = base + 2 * HOT_BLOCK;
        let b_walk_peek = base + 3 * HOT_BLOCK;
        let b_repeated = base + 4 * HOT_BLOCK;
        let b_cooling_promote = base + 5 * HOT_BLOCK;
        let ranges = Arc::new(vec![(base, 6 * HOT_BLOCK)]);
        let allocs = [(base, 16 << 20)];

        let t0 = Instant::now();
        let mut hb = HotBlocks::default();
        // Initial seeding of `ranges` at frame 10 starts at write_frames == 0 (one-shot tier)
        // and MUST cool at HOT_MS (1,500 ms) even when only 2 frames have elapsed.
        let (_, n_seed) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t0, 10, keep, 16, max_keep, 0);
        assert_eq!(n_seed, 6);
        let t1 = t0 + Duration::from_millis(2000);
        let (_, n_after_seed) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t1, 12, keep, 16, max_keep, 0);
        assert_eq!(n_after_seed, 0, "newly seeded ranges must cool at HOT_MS without 10 s extension");

        // 1. Streaming one-shot: pre-write `mark_hot` (`seed_hot_range_in_at`) at frame 20, then
        //    ONE CPU write consumed at frame 21 -> stays write_frames == 1 (one-shot).
        seed_hot_range_in_at(&mut hb, b_one_shot, HOT_BLOCK, t1, 20);
        keep_hot_in_at(&mut hb, &[b_one_shot + 0x1000], t1 + Duration::from_millis(100), 21);
        assert_eq!(hb.hot_frames.get(&b_one_shot).map(|m| m.write_frames), Some(1));

        // 2. Multiple submits writing the same block within the SAME frame 21 -> stays write_frames == 1.
        keep_hot_in_at(&mut hb, &[b_same_frame + 0x1000], t1 + Duration::from_millis(50), 21);
        keep_hot_in_at(&mut hb, &[b_same_frame + 0x2000], t1 + Duration::from_millis(100), 21);
        assert_eq!(hb.hot_frames.get(&b_same_frame).map(|m| m.write_frames), Some(1));

        // 3. Boot/loading writes at frame == 0 (even repeated submits) -> stays write_frames == 1.
        keep_hot_in_at(&mut hb, &[b_frame_zero + 0x1000], t1 + Duration::from_millis(50), 0);
        keep_hot_in_at(&mut hb, &[b_frame_zero + 0x2000], t1 + Duration::from_millis(100), 0);
        assert_eq!(hb.hot_frames.get(&b_frame_zero).map(|m| m.write_frames), Some(1));

        // 4. Non-destructive walk peeks across frame boundaries followed by ONE consumed write
        //    must NOT falsely promote a one-shot block to write_frames >= 2.
        assert_eq!(promote_walk_blocks_at(&mut hb, &[b_walk_peek], t1, 20), 1);
        assert_eq!(promote_walk_blocks_at(&mut hb, &[b_walk_peek], t1 + Duration::from_millis(50), 21), 0);
        keep_hot_in_at(&mut hb, &[b_walk_peek + 0x1000], t1 + Duration::from_millis(100), 21);
        assert_eq!(hb.hot_frames.get(&b_walk_peek).map(|m| m.write_frames), Some(1));

        // 5. Repeated / dynamic block written across 2 distinct frames (20 -> 21) -> write_frames == 2.
        //    Subsequent pre-write `seed_hot_range_in_at` must preserve Tier 2 (never demote).
        keep_hot_in_at(&mut hb, &[b_repeated + 0x1000], t1, 20);
        keep_hot_in_at(&mut hb, &[b_repeated + 0x1000], t1 + Duration::from_millis(100), 21);
        seed_hot_range_in_at(&mut hb, b_repeated, HOT_BLOCK, t1 + Duration::from_millis(100), 21);
        assert_eq!(hb.hot_frames.get(&b_repeated).map(|m| m.write_frames), Some(2));

        // 6. Cooling-margin walk peek on a 1-shot block (written at frame 20) followed by a real
        //    consumed write on frame 21 MUST still promote 1 -> 2 (walk peek preserves last_frame).
        keep_hot_in_at(&mut hb, &[b_cooling_promote + 0x1000], t1, 20);
        let _ = promote_walk_blocks_at(&mut hb, &[b_cooling_promote], t1 + Duration::from_millis(90), 21);
        assert_eq!(hb.hot_frames.get(&b_cooling_promote).map(|m| m.write_frames), Some(1));
        keep_hot_in_at(&mut hb, &[b_cooling_promote + 0x2000], t1 + Duration::from_millis(100), 21);
        assert_eq!(hb.hot_frames.get(&b_cooling_promote).map(|m| m.write_frames), Some(2));

        let t_write = t1 + Duration::from_millis(100);
        // Check soundness invariant at wall-time cooling margin edge (t_write + 1,000 ms, frame 22):
        // all 6 blocks are still hot, ONLY the 2 repeated blocks remain fresh for walk while the
        // 4 one-shot blocks enter walk's cold_walk_ranges so there is zero blind window!
        let t_margin = t_write + Duration::from_millis(1000);
        let (runs_margin, n_margin) =
            hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_margin, 22, keep, 16, max_keep, 0);
        assert_eq!(n_margin, 6);
        let mut fresh = Vec::new();
        assert!(fresh_hot_blocks_into_in_framed(&hb, t_margin, 22, keep, 16, max_keep, &mut fresh));
        assert_eq!(fresh, vec![b_repeated, b_cooling_promote]);
        let cold_margin = cold_walk_ranges(&ranges, &fresh);
        for blk_idx in 0..6usize {
            let addr = base + blk_idx * HOT_BLOCK;
            let in_fresh = fresh.contains(&addr);
            let in_cold = cold_margin.iter().any(|&(cb, cl)| cb <= addr && addr + HOT_BLOCK <= cb + cl);
            let in_hot = runs_margin.iter().any(|&(rb, rl)| rb <= addr && addr + HOT_BLOCK <= rb + rl);
            assert!(in_fresh ^ in_cold, "exact walk partition failed at block {blk_idx}");
            assert!(!in_fresh || in_hot, "fresh_hot must be subset of hot_runs at block {blk_idx}");
            assert!(in_hot || in_cold, "zero blind spot invariant failed at block {blk_idx}");
        }

        // At t_write + 2,000 ms with only 2 frames elapsed (frame 23, frame_delta = 2 < 16):
        // ALL 4 one-shot blocks MUST expire; ONLY the 2 repeated blocks survive (coalesced because
        // `b_repeated` and `b_cooling_promote` are contiguous with 0-byte gap)!
        let t_after_oneshot = t_write + Duration::from_millis(2000);
        let (runs_2s, n_2s) =
            hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_after_oneshot, 23, keep, 16, max_keep, 0);
        assert_eq!(n_2s, 2, "all 4 one-shot blocks must cool after HOT_MS even at 2 frames elapsed");
        assert_eq!(runs_2s, vec![(b_repeated, 2 * HOT_BLOCK)]);
        assert_eq!(hb.hot.keys().copied().collect::<Vec<_>>(), vec![b_repeated, b_cooling_promote]);
        assert!(fresh_hot_blocks_into_in_framed(&hb, t_after_oneshot, 23, keep, 16, max_keep, &mut fresh));
        assert_eq!(fresh, vec![b_repeated, b_cooling_promote]);

        // Repeated blocks stay hot through 15 slow frames (frame 36, 7.5 s < 10 s), and expire cleanly
        // once frame 37 (16 frames >= 16 AND >= 1,500 ms) arrives.
        let t_f15 = t_write + Duration::from_millis(7500);
        let (_, n_f15) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_f15, 36, keep, 16, max_keep, 0);
        assert_eq!(n_f15, 2);
        let t_f16 = t_write + Duration::from_millis(8000);
        let (runs_f16, n_f16) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_f16, 37, keep, 16, max_keep, 0);
        assert_eq!(n_f16, 0);
        assert!(runs_f16.is_empty());
        assert!(hb.hot_frames.is_empty());
    }

    #[test]
    fn evicted_one_shot_promotes_slow_dynamic_ring_on_second_write_while_staying_cold_and_bounded() {
        use std::time::{Duration, Instant};

        let keep = Duration::from_millis(DEFAULT_HOT_MS);
        let max_keep = max_hot_for(keep);
        let base = 0xA_0000_0000usize;
        let b_ring_direct = base;
        let b_ring_via_walk = base + 2 * HOT_BLOCK;
        let b_true_one_shot = base + 4 * HOT_BLOCK;
        let b_same_frame = base + 6 * HOT_BLOCK;
        let b_stale = base + 8 * HOT_BLOCK;
        let ranges = Arc::new(vec![(base, 10 * HOT_BLOCK)]);
        let allocs = [(base, 16 << 20)];

        let t_seed = Instant::now();
        let mut hb = HotBlocks::default();
        // Seed `known` and expire seeded blocks cleanly.
        let _ = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_seed, 1, keep, 16, max_keep, 0);
        let t0 = t_seed + Duration::from_secs(2);
        let _ = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t0, 1, keep, 16, max_keep, 0);
        assert!(hb.hot.is_empty());
        assert!(
            hb.recent_evicted_one_shot.is_empty(),
            "never-written seeded blocks (write_frames == 0) must not populate recent_evicted_one_shot"
        );

        // 1. Write all 5 blocks once at t=0, frame=1 -> all enter Tier 1 (`write_frames == 1`).
        keep_hot_in_at(
            &mut hb,
            &[
                b_ring_direct + 0x1000,
                b_ring_via_walk + 0x1000,
                b_true_one_shot + 0x1000,
                b_same_frame + 0x1000,
                b_stale + 0x1000,
            ],
            t0,
            1,
        );

        // 2. Evict at t=2.0 s (frame 1): all 5 leave `h.hot` / `h.hot_frames` (zero scan cost while cold)
        //    and are remembered in `recent_evicted_one_shot` with `last_frame = 1`.
        let t_evict = t0 + Duration::from_secs(2);
        let (runs_evict, n_evict) =
            hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_evict, 1, keep, 16, max_keep, 0);
        assert_eq!(n_evict, 0);
        assert!(runs_evict.is_empty());
        assert!(hb.hot.is_empty() && hb.hot_frames.is_empty());
        assert_eq!(hb.recent_evicted_one_shot.len(), 5);

        // 3. At t=2.5 s, frame=2:
        //    - `b_ring_direct`: written directly via `keep_hot_in_at` -> promotes directly to Tier 2!
        //    - `b_ring_via_walk`: walk peeks + `seed_hot` first (MUST NOT promote alone!), then real
        //      consumed write via `keep_hot_in_at` -> promotes directly to Tier 2!
        //    - `b_same_frame`: written again on the SAME frame (1 == 1) -> stays Tier 1 (`write_frames == 1`).
        //    - `b_true_one_shot`: never written again -> stays cold (`!hb.hot.contains_key`), zero scan cost!
        let t_rew = t0 + Duration::from_millis(2500);
        keep_hot_in_at(&mut hb, &[b_ring_direct + 0x1000], t_rew, 2);
        assert_eq!(hb.hot_frames.get(&b_ring_direct).map(|m| m.write_frames), Some(2));

        assert_eq!(promote_walk_blocks_at(&mut hb, &[b_ring_via_walk], t_rew, 2), 1);
        seed_hot_range_in_at(&mut hb, b_ring_via_walk, HOT_BLOCK, t_rew, 2);
        assert_eq!(
            hb.hot_frames.get(&b_ring_via_walk).map(|m| m.write_frames),
            Some(0),
            "walk peek / seed_hot must never promote without a real consumed write"
        );
        keep_hot_in_at(&mut hb, &[b_ring_via_walk + 0x1000], t_rew, 2);
        assert_eq!(hb.hot_frames.get(&b_ring_via_walk).map(|m| m.write_frames), Some(2));

        keep_hot_in_at(&mut hb, &[b_same_frame + 0x1000], t_rew, 1);
        assert_eq!(hb.hot_frames.get(&b_same_frame).map(|m| m.write_frames), Some(1));
        assert!(!hb.hot.contains_key(&b_true_one_shot), "one-shot block must stay cold");

        // 4. Slow-frame check at t_rew + 2.0 s, frame=4 (2 frames elapsed < 16):
        //    Both slow ring blocks stay hot AND fresh for walk, `b_same_frame` cools, and
        //    `b_true_one_shot` remains cold!
        let t_slow = t_rew + Duration::from_secs(2);
        let (runs_slow, n_slow) =
            hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_slow, 4, keep, 16, max_keep, 0);
        assert_eq!(n_slow, 2);
        assert_eq!(runs_slow, vec![(b_ring_direct, HOT_BLOCK), (b_ring_via_walk, HOT_BLOCK)]);
        assert!(!hb.hot.contains_key(&b_true_one_shot));
        assert!(!hb.hot.contains_key(&b_same_frame));

        // 5. Stale evicted entry (`> RECENT_EVICTED_TTL = 30 s`): does NOT promote on second write.
        let t_stale = t_evict + RECENT_EVICTED_TTL + Duration::from_secs(1);
        keep_hot_in_at(&mut hb, &[b_stale + 0x1000], t_stale, 50);
        assert_eq!(
            hb.hot_frames.get(&b_stale).map(|m| m.write_frames),
            Some(1),
            "evicted entry older than RECENT_EVICTED_TTL must not promote to Tier 2"
        );

        // 6. Capacity bound check: `prune_recent_evicted` enforces `<= RECENT_EVICTED_MAX` (4096)
        //    and evicts the oldest entries first while keeping the newest.
        let mut recent = std::collections::HashMap::new();
        for i in 0..(RECENT_EVICTED_MAX + 500) {
            let at = t_stale + Duration::from_millis(i as u64);
            recent.insert(i * HOT_BLOCK, (at, i as u64 + 1));
        }
        let now_cap = t_stale + Duration::from_millis((RECENT_EVICTED_MAX + 500) as u64);
        prune_recent_evicted(&mut recent, now_cap);
        assert_eq!(recent.len(), RECENT_EVICTED_MAX);
        assert!(!recent.contains_key(&0), "oldest entries must be pruned first");
        assert!(
            recent.contains_key(&((RECENT_EVICTED_MAX + 499) * HOT_BLOCK)),
            "newest entries must be retained"
        );
    }

    #[test]
    fn cached_hot_run_plan_reuses_arc_on_steady_submits_and_invalidates_on_mutation_or_expiry() {
        use std::time::{Duration, Instant};

        let m = 1usize << 20;
        let base = 0xB_0000_0000usize;
        let b0 = base;
        let b1 = base + 4 * m;
        let b2 = base + 8 * m;
        let ranges = Arc::new(vec![(b0, HOT_BLOCK), (b1, HOT_BLOCK), (b2, HOT_BLOCK)]);
        let keep = Duration::from_millis(500);
        let params = HotPlanParams {
            keep,
            keep_frames: 4,
            max_keep: Duration::from_millis(2000),
            gap_cap: 2 * m,
            adaptive: false,
            cut_budget: DEFAULT_WATCH_EXTRA_CALLS,
        };

        let t0 = Instant::now();
        let mut hb = HotBlocks::default();
        update_alloc_regions_monotonic(&mut hb, 1, vec![(base, 16 * m)]);

        // Initial query populates `ranges` / `known` (all 3 blocks seeded at t0) and caches plan.
        let p0 = cached_hot_runs_with_groups_in(&mut hb, &ranges, t0, 1, params);
        assert_eq!(p0.hot_now, 3);
        assert_eq!(p0.runs, vec![(b0, HOT_BLOCK), (b1, HOT_BLOCK), (b2, HOT_BLOCK)]);
        assert_eq!(p0.covered, 3 * HOT_BLOCK);
        assert_eq!(p0.alloc_groups, vec![0..3]);

        // Repeated queries before expiry (and even refreshing an already-hot block forward via
        // `keep_hot_in_at`) MUST reuse the exact cached `Arc<HotRunPlan>` with zero rebuild.
        let p1 = cached_hot_runs_with_groups_in(&mut hb, &ranges, t0 + Duration::from_millis(100), 2, params);
        assert!(Arc::ptr_eq(&p0, &p1), "steady-state submit without mutation must hit plan_cache");

        keep_hot_in_at(&mut hb, &[b0 + 0x1000], t0 + Duration::from_millis(120), 2);
        keep_hot_in_at(&mut hb, &[b0 + 0x2000], t0 + Duration::from_millis(140), 3); // promotes b0 to Tier 2
        let p2 = cached_hot_runs_with_groups_in(&mut hb, &ranges, t0 + Duration::from_millis(200), 3, params);
        assert!(Arc::ptr_eq(&p0, &p2), "refreshing already-hot block forward must still hit plan_cache");

        // Crossing `t0 + keep` (500 ms) invalidates cache: b1 & b2 expire while b0's untouched
        // sub-blocks 1..4 also cool, narrowing b0 from 256 KiB down to the single 64 KiB sub-block
        // actually written at 140 ms!
        let p3 = cached_hot_runs_with_groups_in(&mut hb, &ranges, t0 + Duration::from_millis(500), 4, params);
        assert!(!Arc::ptr_eq(&p0, &p3), "wall-clock expiry must invalidate cached plan");
        assert_eq!(p3.hot_now, 1);
        assert_eq!(p3.runs, vec![(b0, HOT_SUBBLOCK)]);

        // Re-promoting a cold block via `promote_walk_blocks_at` bumps `version` and invalidates immediately.
        assert_eq!(promote_walk_blocks_at(&mut hb, &[b2], t0 + Duration::from_millis(520), 4), 1);
        let p4 = cached_hot_runs_with_groups_in(&mut hb, &ranges, t0 + Duration::from_millis(520), 4, params);
        assert!(!Arc::ptr_eq(&p3, &p4), "newly promoted hot block must invalidate cached plan");
        assert_eq!(p4.hot_now, 2);
        assert_eq!(p4.runs, vec![(b0, HOT_SUBBLOCK), (b2, HOT_BLOCK)]);

        // Updating `alloc_regions` bumps `version` and rebuilds `alloc_groups` immediately.
        update_alloc_regions_monotonic(&mut hb, 2, vec![(base, 6 * m), (base + 6 * m, 10 * m)]);
        let p5 = cached_hot_runs_with_groups_in(&mut hb, &ranges, t0 + Duration::from_millis(530), 4, params);
        assert!(!Arc::ptr_eq(&p4, &p5), "alloc_regions update must invalidate cached plan");
        assert_eq!(p5.alloc_groups, vec![0..1, 1..2]);

        // Tier 2 frame expiry: at t0 + 140 + 500 = 640 ms (frame 5, delta 2 < 4), b0's written
        // 64 KiB sub-block survives via Tier 2 (last_frame = 3, keep_frames = 4 -> expires at
        // frame 7); b2 expires at 1020 ms.
        let p6 = cached_hot_runs_with_groups_in(&mut hb, &ranges, t0 + Duration::from_millis(1020), 6, params);
        assert_eq!(p6.hot_now, 1);
        assert_eq!(p6.runs, vec![(b0, HOT_SUBBLOCK)]);
        // Frame 6 still hits cache for b0; frame 7 (3 + 4) crosses `next_expire_frame` and evicts b0!
        let p6_hit = cached_hot_runs_with_groups_in(&mut hb, &ranges, t0 + Duration::from_millis(1030), 6, params);
        assert!(Arc::ptr_eq(&p6, &p6_hit), "Tier 2 block before expiry frame must hit cache");
        let p7 = cached_hot_runs_with_groups_in(&mut hb, &ranges, t0 + Duration::from_millis(1040), 7, params);
        assert!(!Arc::ptr_eq(&p6, &p7), "reaching Tier 2 expiry frame must invalidate cached plan");
        assert_eq!(p7.hot_now, 0);
        assert!(p7.runs.is_empty());
    }

    #[test]
    fn subblock_64k_runtime_defaults_and_clean_upload_cooling_respect_sparse_and_tier2() {
        use std::time::{Duration, Instant};

        // Runtime default policy verification.
        assert_eq!(HOT_SUBBLOCK, 64 << 10);
        assert_eq!(runtime_hot_block_bytes_for(None), 64 << 10);
        assert_eq!(runtime_hot_block_bytes_for(Some("64")), 64 << 10);
        assert_eq!(runtime_hot_block_bytes_for(Some("128")), 128 << 10);
        assert_eq!(runtime_hot_block_bytes_for(Some("256")), 256 << 10);
        assert_eq!(runtime_hot_gap_for(None), 512 << 10);
        assert_eq!(runtime_hot_gap_for(Some("8")), 8 << 20);
        assert_eq!(runtime_hot_frames_for(None), 4);
        assert_eq!(runtime_max_hot_for(Duration::from_millis(500)), Duration::from_millis(1500));

        // Clean upload cooling: strictly interior, skips sparse/mirror overlap, skips Tier-2.
        let base = 0xC_0000_0000usize;
        let ranges = Arc::new(vec![(base, 4 * HOT_BLOCK)]);
        let t0 = Instant::now();
        let mut hb = HotBlocks::default();
        update_alloc_regions_monotonic(&mut hb, 1, vec![(base, 16 << 20)]);
        let params = HotPlanParams {
            keep: Duration::from_millis(500),
            keep_frames: 4,
            max_keep: Duration::from_millis(1500),
            gap_cap: 0,
            adaptive: false,
            cut_budget: 0,
        };

        // Seed 4 * 256 KiB = 16 sub-blocks of 64 KiB, then write 1-shot to block 0 and Tier-2 to
        // sub-block [base + 2*64K, base + 3*64K).
        let _ = cached_hot_runs_with_groups_in(&mut hb, &ranges, t0, 1, params);
        keep_hot_in_at(&mut hb, &[base + 0x1000, base + 2 * HOT_SUBBLOCK + 0x1000], t0, 1);
        keep_hot_in_at(&mut hb, &[base + 2 * HOT_SUBBLOCK + 0x1000], t0 + Duration::from_millis(10), 2);

        // Protect sub-block [base + 1*64K, base + 2*64K) as sparse.
        let sparse_spans = [(base + HOT_SUBBLOCK, base + 2 * HOT_SUBBLOCK)];
        // Cool unaligned texture [base + 0x1000, base + 4*64K + 0x1000):
        // - sub 0 [base, base+64K) is partial leading -> NOT cooled!
        // - sub 1 [base+64K, base+128K) overlaps sparse -> NOT cooled!
        // - sub 2 [base+128K, base+192K) is Tier-2 -> NOT cooled!
        // - sub 3 [base+192K, base+256K) is strict interior, Tier-1, unprotected -> COOLED!
        let cooled = cool_range_in(
            &mut hb,
            base + 0x1000,
            4 * HOT_SUBBLOCK,
            &[&sparse_spans],
            t0 + Duration::from_millis(20),
        );
        assert_eq!(cooled, 1, "only strict-interior unprotected Tier-1 sub-block 3 may cool");

        let plan = cached_hot_runs_with_groups_in(&mut hb, &ranges, t0 + Duration::from_millis(20), 2, params);
        // Block 0 now emits [base, base + 3*64K) (sub 3 excluded!); blocks 1..3 remain [base+256K, base+1M).
        assert_eq!(
            plan.runs,
            vec![(base, 3 * HOT_SUBBLOCK), (base + HOT_BLOCK, 3 * HOT_BLOCK)]
        );
        assert!(!range_all_hot_in(&hb, base + 3 * HOT_SUBBLOCK, HOT_SUBBLOCK));
        assert!(range_all_hot_in(&hb, base, 3 * HOT_SUBBLOCK));

        // Verify fresh_hot_subblocks + cold_walk_subblock_ranges lossless partition on the cooled sub-block:
        // sub-block 3 MUST appear in cold_walk_subblock_ranges so background walk sees any future write!
        let mut fresh_subs = Vec::new();
        assert!(fresh_hot_subblocks_into_in_framed(
            &hb,
            t0 + Duration::from_millis(20),
            2,
            params.keep,
            params.keep_frames,
            params.max_keep,
            &mut fresh_subs,
        ));
        assert!(!fresh_subs.contains(&(base + 3 * HOT_SUBBLOCK)));
        let mut cold_subs = Vec::new();
        cold_walk_subblock_ranges_into(&ranges, &fresh_subs, &mut cold_subs);
        assert_eq!(cold_subs, vec![(base + 3 * HOT_SUBBLOCK, HOT_SUBBLOCK)]);

        // Cool an aligned full 256 KiB texture at block 1 with no sparse overlap -> all 4 sub-blocks cool,
        // removing block 1 completely from `hb.hot`.
        let cooled_b1 = cool_range_in(&mut hb, base + HOT_BLOCK, HOT_BLOCK, &[&sparse_spans], t0 + Duration::from_millis(25));
        assert_eq!(cooled_b1, 4);
        assert!(!hb.hot.contains_key(&(base + HOT_BLOCK)));
    }
}

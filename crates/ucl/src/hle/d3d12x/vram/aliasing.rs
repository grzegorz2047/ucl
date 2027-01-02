//! Physical-page aliasing invalidation for `vram::Pages`: leaf-locked remap log,
//! adopted-target lifetime lease gate, pure key-rebind core, and live target rebinding.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::*;

/// Maximum coalesced `(seq, start, end)` VA remap entries retained in `PHYSICAL_REMAPS`.
/// Exceeding this drops the oldest entry and forces any lagging device cursor into a lossless
/// full target scan (`RemapDelta::Overflow`).
const MAX_REMAP_LOG: usize = 4096;

/// Parse `UCL_VRAM_ALIAS_INVALIDATE` (`0` / `false` / `off` disables; default on).
pub(super) fn parse_alias_invalidate(val: Option<&str>) -> bool {
    match val.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        _ => true,
    }
}

#[cfg(test)]
thread_local! {
    static ALIAS_INVALIDATE_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestAliasInvalidateGuard(Option<bool>);

#[cfg(test)]
impl Drop for TestAliasInvalidateGuard {
    fn drop(&mut self) {
        ALIAS_INVALIDATE_FOR_TEST.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_alias_invalidate_for_test(on: bool) -> TestAliasInvalidateGuard {
    let prev = ALIAS_INVALIDATE_FOR_TEST.with(|c| c.replace(Some(on)));
    TestAliasInvalidateGuard(prev)
}

/// Whether live `vram::Pages` targets invalidate stale physical-page tile mappings on
/// `MapTitlePhysicalPages` / `FreeTitlePhysicalPages` / `CopyPageMappingsBatchX` and
/// `placements::Registry` indexes physical-page home intervals (`UCL_VRAM_ALIAS_INVALIDATE=0`
/// disables).
#[inline]
pub(in crate::hle::d3d12x) fn alias_invalidate_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = ALIAS_INVALIDATE_FOR_TEST.with(std::cell::Cell::get) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_alias_invalidate(std::env::var("UCL_VRAM_ALIAS_INVALIDATE").ok().as_deref());
        if !on {
            crate::xlog_info!(
                "D3D12.X: UCL_VRAM_ALIAS_INVALIDATE=0 - physical-page VRAM aliasing invalidation disabled"
            );
        }
        on
    })
}

/// Leaf-locked ring buffer of virtual address ranges whose physical-page backing changed.
/// Never calls any other subsystem or acquires any other lock while held.
pub(super) struct RemapLog {
    next_seq: u64,
    dropped_seq: u64,
    entries: VecDeque<(u64, usize, usize)>,
    cap: usize,
}

impl RemapLog {
    pub(super) const fn new(cap: usize) -> Self {
        Self { next_seq: 0, dropped_seq: 0, entries: VecDeque::new(), cap }
    }

    pub(super) fn push_ranges(&mut self, ranges: &[(usize, usize)]) -> Option<u64> {
        let mut coalesced: Vec<(usize, usize)> = ranges
            .iter()
            .copied()
            .filter(|&(s, e)| s < e)
            .map(|(s, e)| {
                let start = s & !(PAGE - 1);
                let end = e.checked_next_multiple_of(PAGE).unwrap_or(usize::MAX);
                (start, end)
            })
            .collect();
        if coalesced.is_empty() {
            return None;
        }
        coalesced.sort_unstable();
        coalesced.dedup_by(|next, last| {
            let joins = next.0 <= last.1;
            if joins {
                last.1 = last.1.max(next.1);
            }
            joins
        });
        for (start, end) in coalesced {
            self.next_seq = self.next_seq.wrapping_add(1).max(1);
            let seq = self.next_seq;
            self.entries.push_back((seq, start, end));
            while self.entries.len() > self.cap {
                if let Some((dropped, _, _)) = self.entries.pop_front() {
                    self.dropped_seq = self.dropped_seq.max(dropped);
                }
            }
        }
        Some(self.next_seq)
    }

    pub(super) fn since(&self, seen: u64) -> RemapDelta {
        let now = self.next_seq;
        if now == seen {
            return RemapDelta::None;
        }
        if self.dropped_seq > seen || now < seen {
            return RemapDelta::Overflow(now);
        }
        let first = self.entries.partition_point(|&(seq, _, _)| seq <= seen);
        let mut merged: Vec<(usize, usize)> = self.entries.range(first..).map(|&(_, s, e)| (s, e)).collect();
        if merged.is_empty() {
            return RemapDelta::None;
        }
        merged.sort_unstable();
        merged.dedup_by(|next, last| {
            let joins = next.0 <= last.1;
            if joins {
                last.1 = last.1.max(next.1);
            }
            joins
        });
        RemapDelta::Ranges(merged, now)
    }
}

static PHYSICAL_REMAPS: Mutex<RemapLog> = Mutex::new(RemapLog::new(MAX_REMAP_LOG));
static REMAP_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(in crate::hle::d3d12x) fn current_remap_seq() -> u64 {
    REMAP_SEQ.load(Ordering::Acquire)
}

/// Record half-open VA ranges `[start, end)` whose physical-page mapping changed.
/// Lock order: leaf lock only (safe to call while holding `kernelx::AWAY`).
pub(crate) fn note_physical_remap_ranges(ranges: &[(usize, usize)]) {
    if ranges.is_empty() || !alias_invalidate_enabled() {
        return;
    }
    let mut log = PHYSICAL_REMAPS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(seq) = log.push_ranges(ranges) {
        REMAP_SEQ.store(seq, Ordering::Release);
        bump_submit_work_gen();
    }
}

/// Record individual 64 KiB page addresses whose physical-page mapping changed.
/// Coalesces adjacent pages before taking `PHYSICAL_REMAPS` so large batches stay compact.
pub(crate) fn note_physical_remap_pages(pages: &[usize]) {
    if pages.is_empty() || !alias_invalidate_enabled() {
        return;
    }
    let mut ranges: Vec<(usize, usize)> = pages
        .iter()
        .map(|&p| {
            let s = p & !(PAGE - 1);
            (s, s.saturating_add(PAGE))
        })
        .collect();
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        let joins = next.0 <= last.1;
        if joins {
            last.1 = last.1.max(next.1);
        }
        joins
    });
    note_physical_remap_ranges(&ranges);
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum RemapDelta {
    None,
    Ranges(Vec<(usize, usize)>, u64),
    Overflow(u64),
}

impl RemapDelta {
    pub(super) fn seq(&self, current: u64) -> u64 {
        match *self {
            Self::None => current,
            Self::Ranges(_, seq) | Self::Overflow(seq) => seq,
        }
    }

    pub(super) fn overlaps(&self, span: Option<(usize, usize)>) -> bool {
        let Some((s, e)) = span.filter(|&(s, e)| s < e) else {
            return false;
        };
        match self {
            Self::None => false,
            Self::Overflow(_) => true,
            Self::Ranges(ranges, _) => {
                let idx = ranges.partition_point(|&(_, end)| end <= s);
                idx < ranges.len() && ranges[idx].0 < e
            }
        }
    }
}

pub(super) fn physical_remaps_since(seen: u64) -> RemapDelta {
    if REMAP_SEQ.load(Ordering::Acquire) == seen {
        return RemapDelta::None;
    }
    PHYSICAL_REMAPS.lock().unwrap_or_else(|e| e.into_inner()).since(seen)
}

/// True iff any physical-page / VA remap recorded since `seen` (`current_remap_seq()`) overlaps
/// any half-open `[start, end)` range in `ranges` (or overflowed `PHYSICAL_REMAPS`).
/// Fast-path is a single atomic load when no remaps occurred since `seen`; lock order is strictly
/// leaf (`PHYSICAL_REMAPS` only).
#[inline]
pub(in crate::hle::d3d12x) fn remap_overlaps_any_since(
    seen: u64,
    ranges: &[(usize, usize)],
) -> bool {
    if REMAP_SEQ.load(Ordering::Acquire) == seen {
        return false;
    }
    let delta = PHYSICAL_REMAPS.lock().unwrap_or_else(|e| e.into_inner()).since(seen);
    match &delta {
        RemapDelta::None => false,
        RemapDelta::Overflow(_) => true,
        RemapDelta::Ranges(..) => ranges.iter().any(|&span| delta.overlaps(Some(span))),
    }
}

/// Coalesce a slice of 64 KiB page keys (physical homes or VAs) into sorted, disjoint half-open
/// `[start, end)` ranges.
pub(in crate::hle::d3d12x) fn coalesce_page_ranges(keys: &[usize]) -> Vec<(usize, usize)> {
    if keys.is_empty() {
        return Vec::new();
    }
    let mut ranges: Vec<(usize, usize)> = keys
        .iter()
        .map(|&k| {
            let s = k & !(PAGE - 1);
            (s, s.saturating_add(PAGE))
        })
        .collect();
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        let joins = next.0 <= last.1;
        if joins {
            last.1 = last.1.max(next.1);
        }
        joins
    });
    ranges
}

/// Per-target physical-aliasing metadata stored alongside `Pages::targets`.
#[derive(Clone, Copy, Debug)]
pub(super) struct TargetAliasMeta {
    /// Original un-canonicalized title VA (may differ from `Target::va` for GPU views).
    pub(super) raw_va: usize,
    /// Resource key known to `placements::Registry` (placeholder raw pointer for deferred textures).
    pub(super) placement_key: usize,
    /// True for adopted title-owned resources (leased under `PAGE_TARGET_LIFETIMES`); false for
    /// unadopted materialized deferred backing resources (owned by `DEFERRED` until `forget_pages`).
    pub(super) adopted: bool,
    /// Set when a physical remap touched this target while unmapped (`!target.mapped`), so
    /// `remap_if_unmapped` rebinds stale keys if a `HeldUnmap` is cancelled.
    pub(super) phys_dirty: bool,
    /// Global `REBIND_GEN` value from the most recent `rebind_target_phys` tile swap on this
    /// target (0 if never rebound).
    pub(super) rebind_gen: u64,
}

/// Monotonic generation bumped whenever `rebind_target_phys` (or `rebind_levels_groups`) swaps at
/// least one tile on any target. Checked as a lock-free fast path in
/// `title_textures::queue_uploads::submit_on_planned` after `before_execute_for_upload`.
static REBIND_GEN: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(in crate::hle::d3d12x) fn current_rebind_gen() -> u64 {
    REBIND_GEN.load(Ordering::Acquire)
}

#[inline]
pub(super) fn bump_rebind_gen() -> u64 {
    REBIND_GEN.fetch_add(1, Ordering::AcqRel) + 1
}

/// Side table recording `raw_va` for deferred placeholders placed inside a GPU view (`raw_va != va`)
/// so `materialize_deferred` preserves GPU-view remap sensitivity without widening `DeferredEntry`.
static DEFERRED_RAW_VAS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

pub(super) fn note_deferred_raw_va(placeholder_raw: usize, raw_va: usize, va: usize) {
    if raw_va != va {
        DEFERRED_RAW_VAS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(placeholder_raw, raw_va);
    }
}

pub(super) fn deferred_raw_va(placeholder_raw: usize) -> Option<usize> {
    DEFERRED_RAW_VAS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&placeholder_raw).copied())
}

pub(super) fn forget_deferred_raw_va(placeholder_raw: usize) {
    if let Some(m) = DEFERRED_RAW_VAS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(&placeholder_raw);
    }
}

/// Lifetime gate excluding final native `Release` of an adopted placed page target while
/// `before_execute` clones a strong `ID3D12Resource` reference to rebind its remapped tiles.
/// Lock order: `res_release` takes `PAGE_TARGET_LIFETIMES -> PAGE_TARGET_LEASABLE` and drops both
/// before `PAGES`; `before_execute` drops `PAGES` before taking `PAGE_TARGET_LIFETIMES -> PAGE_TARGET_LEASABLE`.
static PAGE_TARGET_LIFETIMES: Mutex<()> = Mutex::new(());
static PAGE_TARGET_LEASABLE: super::super::sharded::Sharded<()> = super::super::sharded::Sharded::new();
static PAGE_TARGET_LEASABLE_LEN: AtomicUsize = AtomicUsize::new(0);

pub(in crate::hle::d3d12x) type PageTargetLifetimeGuard = std::sync::MutexGuard<'static, ()>;

pub(super) fn register_adopted_page_target(raw: usize) {
    if raw != 0 && PAGE_TARGET_LEASABLE.insert(raw, ()).is_none() {
        PAGE_TARGET_LEASABLE_LEN.fetch_add(1, Ordering::Release);
    }
}

pub(super) fn forget_adopted_page_target(raw: usize) {
    if raw != 0 && PAGE_TARGET_LEASABLE.remove(raw).is_some() {
        PAGE_TARGET_LEASABLE_LEN.fetch_sub(1, Ordering::Release);
    }
}

pub(super) fn is_adopted_page_target(raw: usize) -> bool {
    raw != 0
        && PAGE_TARGET_LEASABLE_LEN.load(Ordering::Acquire) != 0
        && PAGE_TARGET_LEASABLE.contains(raw)
}

pub(in crate::hle::d3d12x) fn lock_page_target_lifetime(raw: usize) -> Option<PageTargetLifetimeGuard> {
    if raw == 0
        || (!alias_invalidate_enabled() && !mip_trim_pressure_enabled())
        || PAGE_TARGET_LEASABLE_LEN.load(Ordering::Acquire) == 0
        || !PAGE_TARGET_LEASABLE.contains(raw)
    {
        return None;
    }
    Some(PAGE_TARGET_LIFETIMES.lock().unwrap_or_else(|e| e.into_inner()))
}

pub(in crate::hle::d3d12x) fn forget_page_target_after_release(
    raw: usize,
    lifetime: Option<&PageTargetLifetimeGuard>,
) {
    if lifetime.is_some() {
        forget_adopted_page_target(raw);
    }
}

pub(super) unsafe fn lease_adopted_page_targets(keys: &[usize]) -> Vec<(usize, ID3D12Resource)> {
    if keys.is_empty() {
        return Vec::new();
    }
    let _lifetime = PAGE_TARGET_LIFETIMES.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::with_capacity(keys.len());
    for &key in keys {
        if PAGE_TARGET_LEASABLE.contains(key) {
            let raw = key as *mut c_void;
            if let Some(res) = ID3D12Resource::from_raw_borrowed(&raw).cloned() {
                out.push((key, res));
            }
        }
    }
    out
}

/// Owned 64 KiB page spans for `(va, raw_va)` of a placed target.
pub(super) fn target_va_spans(
    raw_va: usize,
    va: usize,
    console_bytes: Option<u64>,
    total: u32,
) -> (Option<(usize, usize)>, Option<(usize, usize)>) {
    if total == 0 {
        return (None, None);
    }
    let span_of = |addr: usize| {
        owned_pages(addr, console_bytes, total as usize)
            .filter(|&(_, own)| own > 0)
            .map(|(first, own)| (first, first.saturating_add(own.saturating_mul(PAGE))))
    };
    let va_span = span_of(va);
    let raw_span = (raw_va != va).then(|| span_of(raw_va)).flatten();
    (va_span, raw_span)
}

/// Resolve and coalesce the current physical-page home intervals for a placed target's owned
/// 64 KiB pages. Returns `None` when the target owns zero pages.
pub(super) fn resolve_target_physical_ranges(
    raw_va: usize,
    va: usize,
    console_bytes: Option<u64>,
    total: u32,
) -> Option<Vec<(usize, usize)>> {
    let (first, own) = (total > 0).then(|| owned_pages(va, console_bytes, total as usize)).flatten()?;
    if own == 0 {
        return None;
    }
    let raw_first = if raw_va == va {
        first
    } else {
        owned_pages(raw_va, console_bytes, total as usize).map_or(first, |(rf, _)| rf)
    };
    let homes = within(Part::Homes, || {
        crate::hle::kernelx::resolve_title_page_homes_for(raw_first, first, own)
    });
    Some(coalesce_page_ranges(&homes))
}

/// Non-blocking variant of [`resolve_target_physical_ranges`], returning `None` on lock
/// contention, ongoing `AWAY` page mutations, or zero owned pages so callers fail closed.
pub(super) fn try_resolve_target_physical_ranges(
    raw_va: usize,
    va: usize,
    console_bytes: Option<u64>,
    total: u32,
) -> Option<Vec<(usize, usize)>> {
    let (first, own) = (total > 0).then(|| owned_pages(va, console_bytes, total as usize)).flatten()?;
    if own == 0 {
        return None;
    }
    let raw_first = if raw_va == va {
        first
    } else {
        owned_pages(raw_va, console_bytes, total as usize).map_or(first, |(rf, _)| rf)
    };
    let homes = within(Part::Homes, || {
        crate::hle::kernelx::try_resolve_title_page_homes_for(raw_first, first, own)
    })?;
    Some(coalesce_page_ranges(&homes))
}

/// Whether cancelling a `HeldUnmap` in `remap_if_unmapped` must rebind the target against
/// current physical-page homes (either already flagged `phys_dirty` or an undrained remap
/// occurred after this device's `last_remap_seq`).
pub(super) fn should_rebind_cancelled_held_unmap(
    alias_enabled: bool,
    phys_dirty: bool,
    remap_seq: u64,
    last_remap_seq: u64,
) -> bool {
    alias_enabled && (phys_dirty || remap_seq != last_remap_seq)
}

/// Coalesce newly bound physical-page home keys into a `(placement_key, ranges)` update for
/// `placements::Registry` when aliasing invalidation is enabled.
pub(super) fn remapped_ranges_for_keys(
    alias_enabled: bool,
    placement_key: usize,
    keys: &[usize],
) -> Option<(usize, Vec<(usize, usize)>)> {
    (alias_enabled && !keys.is_empty()).then(|| (placement_key, coalesce_page_ranges(keys)))
}

/// Refresh `placements::Registry`'s physical-home ranges after a deferred reserved texture
/// materializes. Caller must hold neither `PAGES` nor `DEFERRED`.
pub(super) fn publish_materialized_physical_ranges(
    is_reserved: bool,
    placeholder_raw: usize,
    ranges: Option<Vec<(usize, usize)>>,
) {
    if is_reserved {
        if let Some(ranges) = ranges {
            super::super::placements::update_physical_ranges(placeholder_raw, ranges);
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum RebindRangeOutcome {
    Unchanged,
    Rebound {
        tiles: Vec<Tile>,
        released: Vec<usize>,
        changed_tiles: usize,
    },
    RefusedBudget,
    Failed,
}

/// Pure core for rebinding one contiguous owned tile slice `used` from its previous physical-page
/// keys to `new_keys`. Allocates any missing tiles before mutating `used` or `pages`, so budget
/// refusal or OOM leaves both untouched and fails closed.
#[allow(clippy::too_many_arguments)]
pub(super) fn rebind_owned_keys(
    used: &mut [usize],
    new_keys: &[usize],
    pages: &mut HashMap<usize, Page>,
    pool: &mut TilePool,
    pool_pages: u32,
    evictable: bool,
    now: std::time::Instant,
    mut alloc_heap: impl FnMut() -> Result<u32, bool>,
) -> RebindRangeOutcome {
    if used.len() != new_keys.len() || used == new_keys {
        return RebindRangeOutcome::Unchanged;
    }
    let mut missing = 0usize;
    let mut preferred: Option<u32> = None;
    let mut seen_missing: HashSet<usize> = HashSet::new();
    for (&old_k, &new_k) in used.iter().zip(new_keys.iter()) {
        if let Some(p) = pages.get(&new_k) {
            if preferred.is_none() {
                preferred = Some(p.tile.0);
            }
        } else if old_k != new_k && seen_missing.insert(new_k) {
            missing += 1;
        }
    }
    let mut refused_budget = false;
    let Some(fresh) = pool.take_batch(missing, preferred, evictable, now, pool_pages, || {
        match alloc_heap() {
            Ok(slot) => Some(slot),
            Err(budget) => {
                refused_budget = budget;
                None
            }
        }
    }) else {
        return if refused_budget {
            RebindRangeOutcome::RefusedBudget
        } else {
            RebindRangeOutcome::Failed
        };
    };
    let mut fresh_iter = fresh.into_iter();
    let mut released = Vec::new();
    let mut changed_tiles = 0usize;
    for (slot, &new_k) in used.iter_mut().zip(new_keys.iter()) {
        let old_k = *slot;
        if old_k == new_k {
            continue;
        }
        match pages.get_mut(&new_k) {
            Some(p) => {
                p.users += 1;
                p.idle_since = None;
            }
            None => {
                let tile = fresh_iter.next().expect("fresh tile count matches deduplicated missing keys");
                pages.insert(new_k, Page { tile, users: 1, idle_since: None });
            }
        }
        *slot = new_k;
        released.push(old_k);
        changed_tiles += 1;
    }
    for unused in fresh_iter {
        pool.push_cooling(unused, now);
    }
    let tiles: Vec<Tile> = used
        .iter()
        .map(|k| pages.get(k).expect("rebound key must be present in pages").tile)
        .collect();
    RebindRangeOutcome::Rebound { tiles, released, changed_tiles }
}

fn note_alias_rebound(changed_tiles: usize) {
    static REBOUND_TARGETS: AtomicU64 = AtomicU64::new(0);
    static REBOUND_TILES: AtomicU64 = AtomicU64::new(0);
    let targets = REBOUND_TARGETS.fetch_add(1, Ordering::Relaxed) + 1;
    let tiles = REBOUND_TILES.fetch_add(changed_tiles as u64, Ordering::Relaxed) + changed_tiles as u64;
    if targets <= 4 || targets.is_power_of_two() {
        crate::xlog_info!(
            "D3D12.X: physical-page VRAM alias invalidation: rebound {} target(s), {} tile(s) ({} KiB)",
            targets,
            tiles,
            tiles.saturating_mul(PAGE as u64) >> 10,
        );
    }
}

/// 64 MiB bucket granularity for `Pages::target_va_buckets` (`1 << 26`).
pub(super) const TARGET_VA_BUCKET_SHIFT: u32 = 26;

/// Cooldown before retrying `mapped_dirty` after a budget refusal while local VRAM is already
/// under ceiling (e.g. combined total-residency ceiling refusal).
pub(super) const MAPPED_DIRTY_HEADROOM_COOLDOWN: std::time::Duration = std::time::Duration::from_millis(250);
/// Bounded periodic fallback interval before retrying `mapped_dirty` if local VRAM remains over
/// ceiling without `reclaim_open_epoch()` advancing (e.g. cooled pool tiles became reusable).
pub(super) const MAPPED_DIRTY_PERIODIC_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(1);

/// Pure helper deciding whether `before_execute` should retry `mapped_dirty` targets now:
/// retries immediately when `mapped_dirty` is non-empty and either no prior budget-refusal epoch
/// was recorded or `local_budget::reclaim_open_epoch()` has advanced since that refusal.
#[inline]
pub(super) fn should_retry_mapped_dirty(
    has_dirty: bool,
    retry_epoch: Option<u64>,
    cur_epoch: u64,
) -> bool {
    has_dirty && retry_epoch.is_none_or(|e| e != cur_epoch)
}

/// Pure helper deciding whether a latched `mapped_dirty_retry_epoch` pause should be cleared:
/// clears when `mapped_dirty` is empty, `reclaim_open_epoch()` advanced, local VRAM dropped back
/// below ceiling (`!over_ceiling_now` after an over-ceiling refusal, or after
/// `MAPPED_DIRTY_HEADROOM_COOLDOWN`), or the bounded `MAPPED_DIRTY_PERIODIC_COOLDOWN` elapsed.
#[inline]
pub(super) fn should_reset_mapped_dirty_retry_epoch(
    has_dirty: bool,
    retry_epoch: Option<u64>,
    retry_at: Option<std::time::Instant>,
    was_over_ceiling: bool,
    cur_epoch: u64,
    now: std::time::Instant,
    over_ceiling_now: bool,
) -> bool {
    if !has_dirty {
        return retry_epoch.is_some();
    }
    let Some(paused_epoch) = retry_epoch else {
        return false;
    };
    if paused_epoch != cur_epoch {
        return true;
    }
    let elapsed = retry_at.map_or(MAPPED_DIRTY_PERIODIC_COOLDOWN, |at| now.saturating_duration_since(at));
    if !over_ceiling_now {
        was_over_ceiling || elapsed >= MAPPED_DIRTY_HEADROOM_COOLDOWN
    } else {
        elapsed >= MAPPED_DIRTY_PERIODIC_COOLDOWN
    }
}

fn push_span_buckets(span: Option<(usize, usize)>, out: &mut Vec<usize>) {
    let Some((s, e)) = span.filter(|&(s, e)| s < e) else { return };
    let first = s >> TARGET_VA_BUCKET_SHIFT;
    let last = (e - 1) >> TARGET_VA_BUCKET_SHIFT;
    for b in first..=last {
        out.push(b);
    }
}

pub(super) fn target_buckets(
    raw_va: usize,
    va: usize,
    console_bytes: Option<u64>,
    total: u32,
) -> Vec<usize> {
    let (va_span, raw_span) = target_va_spans(raw_va, va, console_bytes, total);
    let mut buckets = Vec::with_capacity(4);
    push_span_buckets(va_span, &mut buckets);
    push_span_buckets(raw_span, &mut buckets);
    buckets.sort_unstable();
    buckets.dedup();
    buckets
}

/// Upload-invalidation payload emitted when `rebind_target_phys` swaps tiles on a target so
/// `title_textures` can re-upload freshly bound tiles (skipping any entry with a newer GPU write).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum RebindReupload {
    /// Non-levels sampled texture: re-upload whole if `cpu_backed && !gpu_written && !target`.
    WholeSampled,
    /// Non-levels target whose CPU upload was explicitly skipped while unmapped:
    /// re-upload whole even if `e.target` is true (still respecting `cpu_backed && !gpu_written`).
    WholeIncludeTarget,
    /// Lazy-levels target: re-upload only the specified mip levels whose tile groups were swapped
    /// (if `cpu_backed && !gpu_written && !target`).
    Levels(Vec<u32>),
}

/// Post-`PAGES`-lock notifications produced when `rebind_target_phys` rebound tiles or updated
/// physical-home ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RebindNotification {
    pub(super) placement_key: usize,
    pub(super) ranges: Vec<(usize, usize)>,
    pub(super) reupload: Option<RebindReupload>,
}

/// Outcome of `Pages::rebind_target_phys`. Unlike a mutually-exclusive enum, this preserves
/// partial progress: if mip group 0 rebound and mip group 1 then hit `RefusedBudget`, BOTH
/// `refused_budget == true` AND `rebound == Some(...)` (for group 0) are returned so callers
/// never drop `owed` / `rebind_gen` / `placements` / `title_textures` updates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct RebindTargetOutcome {
    pub(super) refused_budget: bool,
    pub(super) rebound: Option<RebindNotification>,
}

/// Per-group tile-mapping delta produced by [`rebind_levels_groups`].
#[derive(Debug)]
pub(super) struct ReboundLevelGroup {
    pub(super) sub: u32,
    pub(super) tiles: Vec<Tile>,
    pub(super) released: Vec<usize>,
    pub(super) released_extra: Vec<(usize, usize)>,
}

/// Outcome of [`rebind_levels_groups`].
#[derive(Debug)]
pub(super) struct RebindLevelsOutcome {
    pub(super) pending_maps: Vec<ReboundLevelGroup>,
    pub(super) changed_levels: Vec<u32>,
    pub(super) total_changed_tiles: usize,
    pub(super) new_rebind_gen: Option<u64>,
    pub(super) any_failed: bool,
    pub(super) any_refused_budget: bool,
}

/// Whether `collect_remap_candidates` should skip a target because it is an isolated CPU-owned
/// lazy-level sampled texture (`private_cpu_levels == true`) that does not alias GPU-owned pages.
#[inline]
pub(super) fn should_skip_private_cpu_levels_remap(
    target: &Target,
    meta: TargetAliasMeta,
    pages: &HashMap<usize, Page>,
    gpu_pages: &HashSet<usize>,
    scratch: &mut crate::hle::kernelx::PageHomeScratch,
) -> bool {
    target.is_private_cpu_levels()
        && !aliases_gpu_pages_with_scratch(meta.raw_va, target.va, target.console_bytes, pages, gpu_pages, scratch)
}

/// Pure core for rebinding mapped shared-page groups of a `Levels` target against `all_new_keys`
/// (and promoting any remaining per-group private `PRIVATE_LEVEL_EXTRA_BIT` groups once shared
/// mode is active).
///
/// Guarantees:
/// - Skips isolated private CPU-level targets (`levels.private_cpu_levels == true`) completely.
/// - Promotes still-private groups (`levels.private_groups` / `PRIVATE_LEVEL_EXTRA_BIT`) onto
///   shared `pages` keys instead of silently skipping empty `group_tiles[k].0`, while leaving
///   genuine non-private `extra_pages` tiles untouched.
/// - Passes `evictable` through to [`rebind_owned_keys`] and promotion allocations.
/// - Even if a later group hits `RefusedBudget` or `Failed`, every earlier already-rebound or
///   already-promoted group still advances `levels.rebind_gen` and global `REBIND_GEN`, sets
///   `levels.owed |= 1 << k` (only when `!levels.gpu_written` so newer GPU writes are preserved),
///   collects `changed_levels` (only when `!levels.gpu_written`), and keeps failed/refused private
///   groups marked in `levels.private_groups` for retry.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn rebind_levels_groups(
    levels: &mut Levels,
    all_new_keys: &[usize],
    pages: &mut HashMap<usize, Page>,
    pool: &mut TilePool,
    pool_pages: u32,
    evictable: bool,
    now: std::time::Instant,
    alloc_heap: impl FnMut() -> Result<u32, bool>,
) -> RebindLevelsOutcome {
    let promote_private = !levels.private_cpu_levels;
    rebind_levels_groups_with_promotion(
        levels,
        all_new_keys,
        pages,
        None,
        pool,
        pool_pages,
        evictable,
        promote_private,
        now,
        alloc_heap,
    )
}

/// Full core for rebinding shared groups and promoting still-private (`PRIVATE_LEVEL_EXTRA_BIT`)
/// mapped mip groups onto shared `pages` (and genuine non-private `extra_pages` for overflow tiles
/// past `all_new_keys.len()` when `extra_ctx` is provided).
#[allow(clippy::too_many_arguments)]
pub(super) fn rebind_levels_groups_with_promotion(
    levels: &mut Levels,
    all_new_keys: &[usize],
    pages: &mut HashMap<usize, Page>,
    mut extra_ctx: Option<(&mut HashMap<(usize, usize), Page>, usize)>,
    pool: &mut TilePool,
    pool_pages: u32,
    evictable: bool,
    promote_private: bool,
    now: std::time::Instant,
    mut alloc_heap: impl FnMut() -> Result<u32, bool>,
) -> RebindLevelsOutcome {
    let mut out = RebindLevelsOutcome {
        pending_maps: Vec::new(),
        changed_levels: Vec::new(),
        total_changed_tiles: 0,
        new_rebind_gen: None,
        any_failed: false,
        any_refused_budget: false,
    };
    if levels.private_cpu_levels && !promote_private {
        return out;
    }
    let own = all_new_keys.len();
    let mut rebound_groups: Vec<usize> = Vec::new();
    for k in 0..levels.groups.len() {
        let (sub, first_tile, num_tiles, mapped) = levels.groups[k];
        if !mapped {
            continue;
        }
        let first = first_tile as usize;
        let tile_end = first.saturating_add(num_tiles as usize);
        let own_lo = first.min(own);
        let own_hi = tile_end.min(own);

        if levels.group_needs_private_promotion_when(k, promote_private) {
            let extra_start = first.max(own);
            let need_extra_count = tile_end.saturating_sub(extra_start);
            if need_extra_count > 0 && extra_ctx.is_none() {
                // Overflow tiles past `own` need `extra_pages` to bind genuine non-private keys;
                // do not silently skip — mark failed so retry with full context completes promotion.
                out.any_failed = true;
                continue;
            }
            let owned_slice = if own_lo < own_hi { &all_new_keys[own_lo..own_hi] } else { &[] };
            let extra_keys_needed: Vec<(usize, usize)> = if need_extra_count > 0 {
                let va = extra_ctx.as_ref().unwrap().1;
                (extra_start..tile_end).map(|i| (va, i)).collect()
            } else {
                Vec::new()
            };
            let mut missing = 0usize;
            let mut preferred: Option<u32> = None;
            let mut seen_missing_own: HashSet<usize> = HashSet::new();
            for &new_k in owned_slice {
                if let Some(p) = pages.get(&new_k) {
                    if preferred.is_none() {
                        preferred = Some(p.tile.0);
                    }
                } else if seen_missing_own.insert(new_k) {
                    missing += 1;
                }
            }
            if let Some((extra_pages, _)) = extra_ctx.as_ref() {
                let mut seen_missing_extra: HashSet<(usize, usize)> = HashSet::new();
                for &ek in &extra_keys_needed {
                    if let Some(p) = extra_pages.get(&ek) {
                        if preferred.is_none() {
                            preferred = Some(p.tile.0);
                        }
                    } else if seen_missing_extra.insert(ek) {
                        missing += 1;
                    }
                }
            }
            let mut refused_budget = false;
            let Some(fresh) = pool.take_batch(missing, preferred, evictable, now, pool_pages, || {
                match alloc_heap() {
                    Ok(slot) => Some(slot),
                    Err(budget) => {
                        refused_budget = budget;
                        None
                    }
                }
            }) else {
                out.any_failed = true;
                if refused_budget {
                    out.any_refused_budget = true;
                    break;
                }
                continue;
            };
            let mut fresh_iter = fresh.into_iter();
            let mut tiles = Vec::with_capacity(num_tiles as usize);
            let mut new_used = Vec::with_capacity(owned_slice.len());
            for &new_k in owned_slice {
                let tile = match pages.get_mut(&new_k) {
                    Some(p) => {
                        p.users += 1;
                        p.idle_since = None;
                        p.tile
                    }
                    None => {
                        let t = fresh_iter.next().expect("fresh tile count matches deduplicated missing keys");
                        pages.insert(new_k, Page { tile: t, users: 1, idle_since: None });
                        t
                    }
                };
                new_used.push(new_k);
                tiles.push(tile);
            }
            let mut new_extra = Vec::with_capacity(extra_keys_needed.len());
            if let Some((extra_pages, _)) = extra_ctx.as_mut() {
                for &ek in &extra_keys_needed {
                    let tile = match extra_pages.get_mut(&ek) {
                        Some(p) => {
                            p.users += 1;
                            p.idle_since = None;
                            p.tile
                        }
                        None => {
                            let t = fresh_iter.next().expect("fresh tile count matches deduplicated missing keys");
                            extra_pages.insert(ek, Page { tile: t, users: 1, idle_since: None });
                            t
                        }
                    };
                    new_extra.push(ek);
                    tiles.push(tile);
                }
            }
            for unused in fresh_iter {
                pool.push_cooling(unused, now);
            }
            let (released, released_extra) = commit_promoted_level_group(levels, k, new_used, new_extra);
            out.total_changed_tiles += tiles.len();
            rebound_groups.push(k);
            out.pending_maps.push(ReboundLevelGroup { sub, tiles, released, released_extra });
            continue;
        }

        if own_lo >= own_hi || levels.group_tiles[k].0.len() != own_hi - own_lo {
            continue;
        }
        if levels.group_tiles[k].0 == all_new_keys[own_lo..own_hi] {
            continue;
        }
        match rebind_owned_keys(
            &mut levels.group_tiles[k].0,
            &all_new_keys[own_lo..own_hi],
            pages,
            pool,
            pool_pages,
            evictable,
            now,
            &mut alloc_heap,
        ) {
            RebindRangeOutcome::Unchanged => {}
            RebindRangeOutcome::Rebound { mut tiles, released, changed_tiles } => {
                if let Some((extra_pages, _)) = extra_ctx.as_ref() {
                    if !levels.group_tiles[k].1.is_empty() && tiles.len() < num_tiles as usize {
                        for &ek in &levels.group_tiles[k].1 {
                            if let Some(p) = extra_pages.get(&ek) {
                                tiles.push(p.tile);
                            }
                        }
                    }
                }
                out.total_changed_tiles += changed_tiles;
                rebound_groups.push(k);
                out.pending_maps.push(ReboundLevelGroup {
                    sub,
                    tiles,
                    released,
                    released_extra: Vec::new(),
                });
            }
            RebindRangeOutcome::RefusedBudget => {
                out.any_failed = true;
                out.any_refused_budget = true;
                break;
            }
            RebindRangeOutcome::Failed => {
                out.any_failed = true;
            }
        }
    }
    if promote_private && !levels.has_any_private_group() && !out.any_failed {
        levels.private_cpu_levels = false;
    }
    if !rebound_groups.is_empty() {
        let new_gen = bump_rebind_gen();
        levels.rebind_gen = new_gen;
        out.new_rebind_gen = Some(new_gen);
        if !levels.gpu_written {
            for &k in &rebound_groups {
                if k < 64 {
                    levels.owed |= 1u64 << k;
                }
                out.changed_levels.extend(levels.levels_of(k));
            }
            out.changed_levels.sort_unstable();
            out.changed_levels.dedup();
        }
    }
    out
}

impl Pages {
    /// Mark mapped target `key` for physical-remap retry and invalidate `SUBMIT_WORK_GEN`
    /// (via `MappedDirtySet::insert`) so `before_execute_for_upload` cannot skip retrying it.
    pub(super) fn mark_mapped_dirty(&mut self, key: usize) {
        self.mapped_dirty.insert(key);
    }

    pub(super) fn pause_mapped_dirty_retries(
        &mut self,
        epoch: u64,
        at: std::time::Instant,
        was_over_ceiling: bool,
    ) {
        self.mapped_dirty_retry_epoch = Some(epoch);
        self.mapped_dirty_retry_at = Some(at);
        self.mapped_dirty_retry_was_over_ceiling = was_over_ceiling;
    }

    pub(super) fn clear_mapped_dirty_retry_pause(&mut self) {
        self.mapped_dirty_retry_epoch = None;
        self.mapped_dirty_retry_at = None;
        self.mapped_dirty_retry_was_over_ceiling = false;
    }

    pub(super) fn insert_target(&mut self, key: usize, meta: TargetAliasMeta, target: Target) {
        if self.targets.contains_key(&key) {
            self.remove_target(key);
        }
        for b in target_buckets(meta.raw_va, target.va, target.console_bytes, target.total) {
            self.target_va_buckets.entry(b).or_default().push(key);
        }
        self.alias_meta.insert(key, meta);
        self.targets.insert(key, target);
    }

    pub(super) fn remove_target(&mut self, key: usize) -> Option<Target> {
        let target = self.targets.remove(&key)?;
        let meta = self.alias_meta.remove(&key).unwrap_or(TargetAliasMeta {
            raw_va: target.va,
            placement_key: key,
            adopted: true,
            phys_dirty: false,
            rebind_gen: 0,
        });
        self.mapped_dirty.remove(&key);
        if self.mapped_dirty.is_empty() {
            self.clear_mapped_dirty_retry_pause();
        }
        for b in target_buckets(meta.raw_va, target.va, target.console_bytes, target.total) {
            if let Some(vec) = self.target_va_buckets.get_mut(&b) {
                if let Some(pos) = vec.iter().position(|&k| k == key) {
                    vec.swap_remove(pos);
                }
                if vec.is_empty() {
                    self.target_va_buckets.remove(&b);
                }
            }
        }
        Some(target)
    }

    pub(super) fn target_meta(&self, key: usize, va: usize) -> TargetAliasMeta {
        self.alias_meta.get(&key).copied().unwrap_or(TargetAliasMeta {
            raw_va: va,
            placement_key: key,
            adopted: true,
            phys_dirty: false,
            rebind_gen: 0,
        })
    }

    /// Collect targets overlapping any physical-page remap recorded since `self.last_remap_seq`,
    /// plus (when `include_dirty_retries` is true) any mapped targets whose earlier rebind was
    /// deferred for retry. Uses `target_va_buckets` for `RemapDelta::Ranges` and iterates only
    /// `self.mapped_dirty` for `RemapDelta::None`, falling back to a full scan only on
    /// `RemapDelta::Overflow`.
    pub(super) unsafe fn collect_remap_candidates(
        &mut self,
        include_dirty_retries: bool,
    ) -> (RemapDelta, Vec<(usize, ID3D12Resource)>, Vec<usize>) {
        let delta = physical_remaps_since(self.last_remap_seq);
        let mut unadopted_leased = Vec::new();
        let mut adopted_keys = Vec::new();
        let mut mark_unmapped_dirty = Vec::new();
        let pages_map = &self.pages;
        let gpu_pages = &self.gpu_pages;
        // Only the storage lives across targets. Alias membership and both
        // views are resolved anew for each candidate, even at the same VA.
        let mut home_scratch = crate::hle::kernelx::PageHomeScratch::default();
        let mut visit = |key: usize, target: &Target, meta: TargetAliasMeta, retry_mapped: bool| {
            let hit = if retry_mapped {
                true
            } else {
                let (va_span, raw_span) = target_va_spans(meta.raw_va, target.va, target.console_bytes, target.total);
                delta.overlaps(va_span) || delta.overlaps(raw_span)
            };
            if !hit {
                return;
            }
            if should_skip_private_cpu_levels_remap(target, meta, pages_map, gpu_pages, &mut home_scratch) {
                return;
            }
            if !target.mapped {
                if !meta.phys_dirty {
                    mark_unmapped_dirty.push((key, meta));
                }
                return;
            }
            if !meta.adopted {
                let raw = key as *mut c_void;
                if let Some(res) = ID3D12Resource::from_raw_borrowed(&raw).cloned() {
                    unadopted_leased.push((key, res));
                }
            } else {
                adopted_keys.push(key);
            }
        };
        match &delta {
            RemapDelta::None => {
                if include_dirty_retries {
                    for &key in &self.mapped_dirty {
                        if let Some(target) = self.targets.get(&key) {
                            let meta = self.target_meta(key, target.va);
                            visit(key, target, meta, target.mapped);
                        }
                    }
                }
            }
            RemapDelta::Ranges(ranges, _) => {
                let mut buckets = Vec::with_capacity(ranges.len() * 2);
                for &(s, e) in ranges {
                    push_span_buckets(Some((s, e)), &mut buckets);
                }
                buckets.sort_unstable();
                buckets.dedup();
                let mut seen: HashSet<usize> = HashSet::new();
                for b in buckets {
                    if let Some(keys) = self.target_va_buckets.get(&b) {
                        for &key in keys {
                            if !seen.insert(key) {
                                continue;
                            }
                            if let Some(target) = self.targets.get(&key) {
                                let meta = self.target_meta(key, target.va);
                                let retry_mapped = include_dirty_retries && target.mapped && self.mapped_dirty.contains(&key);
                                visit(key, target, meta, retry_mapped);
                            }
                        }
                    }
                }
                #[cfg(debug_assertions)]
                {
                    for (&key, target) in &self.targets {
                        let meta = self.target_meta(key, target.va);
                        let (va_span, raw_span) =
                            target_va_spans(meta.raw_va, target.va, target.console_bytes, target.total);
                        if delta.overlaps(va_span) || delta.overlaps(raw_span) {
                            debug_assert!(
                                seen.contains(&key),
                                "target_va_buckets missed overlapping target key={key:#x}"
                            );
                        }
                    }
                }
                if include_dirty_retries {
                    for &key in &self.mapped_dirty {
                        if !seen.insert(key) {
                            continue;
                        }
                        if let Some(target) = self.targets.get(&key) {
                            let meta = self.target_meta(key, target.va);
                            visit(key, target, meta, target.mapped);
                        }
                    }
                }
            }
            RemapDelta::Overflow(_) => {
                for (&key, target) in &self.targets {
                    let meta = self.target_meta(key, target.va);
                    let retry_mapped = include_dirty_retries && target.mapped && self.mapped_dirty.contains(&key);
                    visit(key, target, meta, retry_mapped);
                }
            }
        }
        for (key, mut meta) in mark_unmapped_dirty {
            meta.phys_dirty = true;
            self.alias_meta.insert(key, meta);
        }
        (delta, unadopted_leased, adopted_keys)
    }

    /// Re-resolve physical-page homes for mapped target `key` and rebind any tiles whose backing
    /// physical page changed. Returns [`RebindTargetOutcome`] preserving both `refused_budget` and
    /// any already-rebound partial-group notification (`placements` range refresh + `title_textures`
    /// re-upload notice) so a later budget refusal never discards earlier group updates.
    pub(super) unsafe fn rebind_target_phys(
        &mut self,
        dev: &ID3D12Device,
        res: &ID3D12Resource,
        key: usize,
        now: std::time::Instant,
        allow_alloc: bool,
    ) -> RebindTargetOutcome {
        let (va, console_bytes, total, has_levels, is_private_cpu) = {
            let Some(target) = self.targets.get(&key) else {
                return RebindTargetOutcome::default();
            };
            if !target.mapped {
                return RebindTargetOutcome::default();
            }
            (
                target.va,
                target.console_bytes,
                target.total,
                target.levels.is_some(),
                target.is_private_cpu_levels(),
            )
        };
        let meta = self.target_meta(key, va);
        // Shared targets already promote any pending private groups.
        // Keep the authoritative resolve of all owned keys below.
        let aliases_gpu = is_private_cpu
            && aliases_gpu_pages_for(meta.raw_va, va, console_bytes, &self.pages, &self.gpu_pages);
        if is_private_cpu && !aliases_gpu {
            self.mapped_dirty.remove(&key);
            if let Some(m) = self.alias_meta.get_mut(&key) {
                m.phys_dirty = false;
            }
            return RebindTargetOutcome::default();
        }
        let Some((first, own)) = (total > 0).then(|| owned_pages(va, console_bytes, total as usize)).flatten() else {
            self.mapped_dirty.remove(&key);
            if let Some(m) = self.alias_meta.get_mut(&key) {
                m.phys_dirty = false;
            }
            return RebindTargetOutcome::default();
        };
        if own == 0 {
            self.mapped_dirty.remove(&key);
            if let Some(m) = self.alias_meta.get_mut(&key) {
                m.phys_dirty = false;
            }
            return RebindTargetOutcome::default();
        }
        let raw_first = if meta.raw_va == va {
            first
        } else {
            owned_pages(meta.raw_va, console_bytes, total as usize).map_or(first, |(rf, _)| rf)
        };
        let all_new_keys = within(Part::Homes, || {
            crate::hle::kernelx::resolve_title_page_homes_for(raw_first, first, own)
        });
        let pool_pages = self.pool_pages;
        let track_priority = super::super::residency_priority::enabled();

        if !has_levels {
            let is_gpu_owned = gpu_owned(res.GetDesc().Flags.0 as u32);
            let evictable = !is_gpu_owned && track_priority;
            let priority_tier = if evictable {
                super::super::residency_priority::ResidencyTier::Low
            } else {
                super::super::residency_priority::ResidencyTier::High
            };
            let mut used = std::mem::take(&mut self.targets.get_mut(&key).unwrap().used);
            let outcome = if !used.is_empty() && used.len() == all_new_keys.len() {
                within(Part::Sweep, || self.sweep(now));
                let pools = &mut self.pools;
                let pending_priorities = &mut self.pending_priorities;
                rebind_owned_keys(
                    &mut used,
                    &all_new_keys,
                    &mut self.pages,
                    &mut self.pool,
                    pool_pages,
                    evictable,
                    now,
                    || {
                        if !allow_alloc {
                            return Err(true);
                        }
                        match alloc_pool_heap(dev, pool_pages) {
                            PoolHeapAlloc::Heap(heap) => {
                                if track_priority {
                                    pending_priorities.push((heap.clone(), priority_tier));
                                }
                                Ok(pools.push_heap(heap))
                            }
                            PoolHeapAlloc::RefusedBudget => Err(true),
                            PoolHeapAlloc::FailedOom => Err(false),
                        }
                    },
                )
            } else {
                RebindRangeOutcome::Unchanged
            };
            self.targets.get_mut(&key).unwrap().used = used;
            match outcome {
                RebindRangeOutcome::Unchanged => {
                    self.mapped_dirty.remove(&key);
                    if let Some(m) = self.alias_meta.get_mut(&key) {
                        m.phys_dirty = false;
                    }
                    RebindTargetOutcome::default()
                }
                RebindRangeOutcome::Rebound { tiles, released, changed_tiles } => {
                    if released.iter().any(|k| self.gpu_pages.contains(k)) {
                        if let Some(t) = self.targets.get(&key) {
                            self.gpu_pages.extend(t.used.iter().copied());
                        }
                    }
                    self.map(res, 0, &tiles);
                    self.release_tiles(released, Vec::new(), now, false);
                    self.mapped_dirty.remove(&key);
                    let new_gen = bump_rebind_gen();
                    let entry = self.alias_meta.entry(key).or_insert(meta);
                    entry.phys_dirty = false;
                    entry.rebind_gen = new_gen;
                    note_alias_rebound(changed_tiles);
                    RebindTargetOutcome {
                        refused_budget: false,
                        rebound: Some(RebindNotification {
                            placement_key: meta.placement_key,
                            ranges: coalesce_page_ranges(&all_new_keys),
                            reupload: (!is_gpu_owned).then_some(RebindReupload::WholeSampled),
                        }),
                    }
                }
                RebindRangeOutcome::RefusedBudget => {
                    self.mark_mapped_dirty(key);
                    RebindTargetOutcome { refused_budget: true, rebound: None }
                }
                RebindRangeOutcome::Failed => {
                    self.mark_mapped_dirty(key);
                    RebindTargetOutcome::default()
                }
            }
        } else {
            let Some(mut levels) = self.targets.get_mut(&key).unwrap().levels.take() else {
                return RebindTargetOutcome::default();
            };
            let promote_private = aliases_gpu || !levels.private_cpu_levels;
            let needs_sweep = (!levels.private_cpu_levels || aliases_gpu)
                && (0..levels.groups.len()).any(|k| {
                    let (_, first_tile, num_tiles, mapped) = levels.groups[k];
                    if !mapped {
                        return false;
                    }
                    if levels.group_needs_private_promotion_when(k, promote_private) {
                        return true;
                    }
                    let own_lo = (first_tile as usize).min(own);
                    let own_hi = (first_tile as usize).saturating_add(num_tiles as usize).min(own);
                    own_lo < own_hi
                        && levels.group_tiles[k].0.len() == own_hi - own_lo
                        && levels.group_tiles[k].0 != all_new_keys[own_lo..own_hi]
                });
            if needs_sweep {
                within(Part::Sweep, || self.sweep(now));
            }
            let evictable = !levels.gpu_written && track_priority;
            let priority_tier = if evictable {
                super::super::residency_priority::ResidencyTier::Low
            } else {
                super::super::residency_priority::ResidencyTier::High
            };
            let pools = &mut self.pools;
            let pending_priorities = &mut self.pending_priorities;
            let outcome = rebind_levels_groups_with_promotion(
                &mut levels,
                &all_new_keys,
                &mut self.pages,
                Some((&mut self.extra_pages, va)),
                &mut self.pool,
                pool_pages,
                evictable,
                promote_private,
                now,
                || {
                    if !allow_alloc {
                        return Err(true);
                    }
                    match alloc_pool_heap(dev, pool_pages) {
                        PoolHeapAlloc::Heap(heap) => {
                            if track_priority {
                                pending_priorities.push((heap.clone(), priority_tier));
                            }
                            Ok(pools.push_heap(heap))
                        }
                        PoolHeapAlloc::RefusedBudget => Err(true),
                        PoolHeapAlloc::FailedOom => Err(false),
                    }
                },
            );
            self.targets.get_mut(&key).unwrap().levels = Some(levels);
            for g in outcome.pending_maps {
                self.map(res, g.sub, &g.tiles);
                self.release_tiles(g.released, g.released_extra, now, false);
            }
            if outcome.any_failed {
                self.mark_mapped_dirty(key);
            } else {
                self.mapped_dirty.remove(&key);
                if let Some(m) = self.alias_meta.get_mut(&key) {
                    m.phys_dirty = false;
                }
            }
            if let Some(new_gen) = outcome.new_rebind_gen {
                self.alias_meta.entry(key).or_insert(meta).rebind_gen = new_gen;
            }
            if outcome.total_changed_tiles > 0 {
                note_alias_rebound(outcome.total_changed_tiles);
            }
            let rebound = if outcome.total_changed_tiles > 0 {
                let current_ranges = {
                    let mut active_keys = Vec::new();
                    if let Some(lv) = self.targets.get(&key).and_then(|t| t.levels.as_ref()) {
                        for (u, _) in &lv.group_tiles {
                            active_keys.extend_from_slice(u);
                        }
                    }
                    if active_keys.is_empty() {
                        coalesce_page_ranges(&all_new_keys)
                    } else {
                        coalesce_page_ranges(&active_keys)
                    }
                };
                let reupload = (!outcome.changed_levels.is_empty())
                    .then_some(RebindReupload::Levels(outcome.changed_levels));
                Some(RebindNotification {
                    placement_key: meta.placement_key,
                    ranges: current_ranges,
                    reupload,
                })
            } else if !outcome.any_failed {
                Some(RebindNotification {
                    placement_key: meta.placement_key,
                    ranges: coalesce_page_ranges(&all_new_keys),
                    reupload: None,
                })
            } else {
                None
            };
            RebindTargetOutcome {
                refused_budget: outcome.any_refused_budget,
                rebound,
            }
        }
    }
}

#[cfg(test)]
mod bucket_and_retry_tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use super::*;

    #[test]
    fn mapped_dirty_retries_pause_until_reclaim_open_epoch_advances() {
        assert!(!should_retry_mapped_dirty(false, None, 0));
        assert!(!should_retry_mapped_dirty(false, Some(3), 4));
        assert!(should_retry_mapped_dirty(true, None, 0));
        assert!(!should_retry_mapped_dirty(true, Some(5), 5), "same epoch pauses retry");
        assert!(should_retry_mapped_dirty(true, Some(5), 6), "new reclaim epoch wakes retry");
    }

    #[test]
    fn target_buckets_cover_va_and_raw_va_spans_across_64mb_boundaries() {
        const BUCKET: usize = 1 << TARGET_VA_BUCKET_SHIFT;
        // Zero-tile target maps to no buckets.
        assert!(target_buckets(0x1_0000_0000, 0x1_0000_0000, Some(PAGE as u64), 0).is_empty());

        // Single-bucket target.
        let va = 3 * BUCKET + 0x10_0000;
        assert_eq!(target_buckets(va, va, Some(4 * PAGE as u64), 4), vec![3]);

        // Target straddling a 64 MiB boundary covers both buckets.
        let straddle = 4 * BUCKET - PAGE;
        assert_eq!(target_buckets(straddle, straddle, Some(2 * PAGE as u64), 2), vec![3, 4]);

        // GPU view (`raw_va != va`) indexes both its canonical and raw buckets, sorted & deduped.
        let raw_va = 9 * BUCKET + 0x20_0000;
        assert_eq!(target_buckets(raw_va, va, Some(4 * PAGE as u64), 4), vec![3, 9]);
    }

    #[test]
    fn target_va_buckets_match_full_scan_for_random_spans() {
        const BUCKET: usize = 1 << TARGET_VA_BUCKET_SHIFT;
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut index: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut items: Vec<(usize, usize, usize, Option<u64>, u32)> = Vec::new();
        for key in 1usize..=250 {
            let bucket = (next() % 16) as usize;
            let page_off = ((next() % 1024) as usize) * PAGE;
            let va = (bucket + 1) * BUCKET + page_off;
            let total = match next() % 6 {
                0 => 0,
                1 => ((next() % 2048) as u32) + 1, // can straddle 1-2 buckets
                _ => ((next() % 64) as u32) + 1,
            };
            let console_bytes = if next() % 3 == 0 {
                None
            } else {
                Some(((total as usize).saturating_add((next() % 4) as usize) * PAGE) as u64)
            };
            let raw_va = if next() % 4 == 0 {
                let rb = (next() % 16) as usize;
                (rb + 1) * BUCKET + ((next() % 1024) as usize) * PAGE
            } else {
                va
            };
            for b in target_buckets(raw_va, va, console_bytes, total) {
                index.entry(b).or_default().push(key);
            }
            items.push((key, raw_va, va, console_bytes, total));
        }

        for _ in 0..100 {
            let n_ranges = ((next() % 5) as usize) + 1;
            let mut ranges = Vec::with_capacity(n_ranges);
            for _ in 0..n_ranges {
                let rb = (next() % 16) as usize;
                let s = (rb + 1) * BUCKET + ((next() % 1024) as usize) * PAGE;
                let len = (((next() % 256) as usize) + 1) * PAGE;
                ranges.push((s, s + len));
            }
            let delta = RemapDelta::Ranges(ranges.clone(), 1);

            let mut expected: Vec<usize> = items
                .iter()
                .filter_map(|&(key, raw_va, va, cb, total)| {
                    let (va_span, raw_span) = target_va_spans(raw_va, va, cb, total);
                    (delta.overlaps(va_span) || delta.overlaps(raw_span)).then_some(key)
                })
                .collect();
            expected.sort_unstable();

            let mut buckets = Vec::new();
            for &(s, e) in &ranges {
                push_span_buckets(Some((s, e)), &mut buckets);
            }
            buckets.sort_unstable();
            buckets.dedup();
            let mut seen = HashSet::new();
            let mut actual = Vec::new();
            for b in buckets {
                if let Some(keys) = index.get(&b) {
                    for &key in keys {
                        if !seen.insert(key) {
                            continue;
                        }
                        let (_, raw_va, va, cb, total) = items[key - 1];
                        let (va_span, raw_span) = target_va_spans(raw_va, va, cb, total);
                        if delta.overlaps(va_span) || delta.overlaps(raw_span) {
                            actual.push(key);
                        }
                    }
                }
            }
            actual.sort_unstable();
            assert_eq!(actual, expected, "bucket lookup diverged from full scan for ranges={ranges:x?}");
        }
    }
}

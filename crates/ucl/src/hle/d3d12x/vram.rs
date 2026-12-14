//! GPU-owned textures in title memory, aliased as on the console.
//!
//! A console title places render targets, depth buffers and UAV textures at addresses of its
//! own memory and reuses that memory: transient targets of a frame share it, and it creates
//! several resource objects over the same address expecting one memory (seen on game C: 16
//! placements at an occupied address in its first seconds, also of other formats and sizes).
//! A committed PC resource per placement breaks that – what the GPU writes through one never
//! shows in the other. So these textures are placed in *arenas*: D3D12 default heaps (video
//! memory) standing for ranges of the title's address space (32 MiB+), at the offset of their
//! address in it. Resources at one address then share memory as on the console (the same
//! description: the same PC layout, so the same texels). The CPU never sees these textures
//! (on the console it could, but GPU-owned targets are not CPU-written).
//!
//! Arenas cost video memory for whole ranges, and a placement straddling two made a third over
//! both while the two lived on with their resources: a retail game's streaming targets, packed
//! back to back over 3.5 GB of its addresses, made 15 GB of arenas in two seconds – past the
//! card's memory and the system's commit, and the device was removed. So the first choice is
//! the console's own model (`Pages`): a 64 KiB page of video memory for each 64 KiB page of
//! the title's address a target covers, and each target a reserved (tiled) resource whose tiles
//! are mapped onto the pages of its addresses. Targets at one address share pages, a page
//! exists once however many targets cover it, and what no target covers takes nothing.
//! Arenas remain for what cannot be tiled (an address not 64 KiB aligned, a resource the
//! driver does not make reserved: D32S8, MSAA): heaps of the placement's size, shared by
//! placements inside them, let go 2 s after their last resource (256 MiB ones: 2.8 GB of D32S8).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::texture_cost::{part, within, Part};
use crate::util::HRESULT;

mod local_budget;

pub use local_budget::{
    enabled as local_budget_enabled,
    hard_reclaim_enabled,
    hard_reclaim_status_line,
    observe_segments as observe_vram_segments,
    os_trim_stats,
    status_line as local_budget_status_line,
};

/// Whether local VRAM pressure (`local > os_budget - 256 MiB`, `local_over_budget`, or
/// `hard_reclaim`) or low host physical RAM (`< 512 MiB`) advises keeping coherent GPU heaps out of
/// duplicate sparse GDDR6 backing (`UCL_COHERENT_HEAPS=sparse:...`).
pub(crate) fn sparse_coherent_pressure_active() -> bool {
    local_budget::local_pressure_active() || local_budget::host_phys_low()
}
pub(in crate::hle::d3d12x) use local_budget::{
    all_default_enabled as local_budget_all_default_enabled,
    any_active as local_budget_any_active,
    arm_os_trim_worker,
    cached_host_avail_phys,
    compact_enabled,
    fallback_heap_properties,
    hard_reclaim_active,
    hard_total_pressure_active,
    host_phys_low,
    live_l0_bytes,
    local_over_budget_active,
    local_pressure_active,
    mark_budget_refused_place as mark_local_budget_refused_place,
    non_local_headroom_low,
    note_buffer_tiles_refused as note_local_budget_buffer_tiles_refused,
    note_default_alloc as note_local_budget_default_alloc,
    note_fallback_committed as note_local_budget_fallback_committed,
    note_fallback_l0 as note_local_budget_fallback_l0,
    note_remap_refused_target as note_local_budget_remap_refused_target,
    notify_os_trim,
    reclaim_open_epoch as local_budget_reclaim_open_epoch,
    record_hard_reclaim,
    reserve as reserve_local_budget,
    sparse_reclaim_open_epoch as local_budget_sparse_reclaim_open_epoch,
    take_budget_refused_place,
    track_live_l0_resource,
    untrack_live_l0_resource,
};
#[cfg(test)]
pub(in crate::hle::d3d12x) use local_budget::{
    in_flight_bytes_for_test as local_budget_in_flight_bytes_for_test,
    hard_reclaim_snapshot,
    note_live_l0 as note_local_budget_live_l0,
    os_trim_pending_for_test,
    release_live_l0 as release_local_budget_live_l0,
    reset_global_tracker_for_test as reset_global_local_budget_for_test,
    set_test_all_default_enabled as set_test_local_budget_all_default_enabled,
    set_test_budget as set_test_local_budget,
    set_test_device_uma as set_test_local_budget_device_uma,
    set_test_hard_pressure_level,
    set_test_hard_reclaim_enabled,
    set_test_host_memory_avail,
    set_test_l0_fallback_enabled as set_test_local_budget_l0_fallback_enabled,
    set_test_local_over_budget,
    set_test_local_pressure,
    set_test_vram_compact_enabled,
    set_test_poll_usage as set_test_local_poll_usage,
    set_test_reclaim_hook as set_test_local_reclaim_hook,
    set_test_residency_budget,
    set_test_residency_poll_usage,
    set_test_residency_reclaim_hook,
    start_os_trim_worker_for_test,
    test_bump_reclaim_open_epoch as test_local_budget_bump_reclaim_open_epoch,
    test_bump_sparse_reclaim_open_epoch as test_local_budget_bump_sparse_reclaim_open_epoch,
    test_global_lock as test_local_budget_global_lock,
    test_os_trim_handled_seq,
    test_reclaim_finished_count as test_local_reclaim_finished_count,
    wait_for_test_os_trim_handled,
    wait_for_test_reclaim_finish as wait_for_test_local_reclaim_finish,
    BudgetConfig as LocalBudgetConfig,
    HardPressureLevel,
    HardReclaimSnapshot,
    HostMemoryAvail,
    MemorySample as LocalBudgetMemorySample,
};

mod arenas;
use arenas::*;
pub use arenas::arena_bytes;
pub(super) use arenas::{
    arena_active_and_slack_bytes_for, retiring_pool_bytes_for, RecycleInfo,
    drain_recycled, forget_for_recycle, park_recyclable, recycle_ready,
};

mod tracked_views;
use tracked_views::*;
pub(super) use tracked_views::{
    SharedViewEpoch, reserve_shared_view_epoch, cancel_shared_view_epoch, attach_shared_view_epoch,
    poison_shared_view_epoch, SrvSlot, TrackedSrvLifetimeGuard, TrackedSrvWriteGuard, lock_tracked_srv_write,
    lock_tracked_srv_lifetime, track_srv_with_lease, clear_tracked_srv, copy_tracked_srvs,
    untracked_deferred_copies, materialized_shared_deferred_copies, rebind_deferred_copies,
    forget_srv_heap, forget_srv_heap_after_release,
};
#[cfg(test)]
pub(super) use tracked_views::is_srv_tracked_for_test;

mod deferred;
use deferred::*;
pub use deferred::{deferred_materialized_va_line, deferred_lazy_summary};
pub(super) use deferred::{
    MaterializeWhy, any_deferred, is_deferred, is_small_deferred, pages_exclusive_and_unique_bytes,
    deferred_materialized_backing_of, target_pages_bytes_of, deferred_small_committed_bytes_for,
    DEFERRED_WRITE_STATES, barrier_why, deferred_desc, deferred_upload_whole,
    deferred_uploaded_whole, materialized_resource, DeferredSrvAction, resolve_deferred_for_srv,
    materialize_deferred, materialize_deferred_raw_or_self, flush_deferred_srv_rewrites,
    flush_deferred_srv_rewrites_at_present,
    forget_deferred, forget_deferred_with_bytes,
};
#[cfg(test)]
pub(super) use deferred::{
    materialized_is_reserved, lazy_level_live_count,
};

mod castable_alias;
use castable_alias::*;
pub(super) use castable_alias::{
    any_castable_alias, any_castable_primary, castable_alias_format, castable_alias_primary_format,
    castable_barrier_info_and_gen, castable_barrier_target, castable_formats_for, castable_gen,
    castable_initial_state_and_layout, castable_primary_eligible, castable_primary_initial_state,
    drain_fixup_pool, finalize_castable_direct_close, forget_castable_primary,
    note_castable_primary_subresource_state, note_same_batch_uav_srv_conflict,
    place_as_castable_alias, prepare_castable_submit_batch,
    reconcile_castable_transition_expanded_with_target, register_castable_primary_with_override,
    relaxed_format_casting_supported, CastableBarrierExpandedAction, CastableBarrierInfo,
    CastableListTransition, CastableSplitState, CastableSubmitBatch,
};
#[cfg(test)]
pub(super) use castable_alias::{
    castable_primary_raw_or_self,
    is_multisub_castable_alias, reconcile_castable_transition, register_test_castable_alias,
};

mod levels;
use levels::*;
pub use levels::{TexelStats, texel_stats};
pub(super) use levels::{
    HARD_IDLE, adapter_is_ps5, pages_pool_heap_bytes, TOUCH_SRV, TOUCH_BARRIER, TOUCH_COPY, TOUCH_WRITE,
    clamp_srv_for_trimmed_target, level_pages, map_levels, map_levels_checked, MapLevelsOutcome,
    unmap_levels, note_copy_source_read,
    note_srv, note_touch, prepare_and_note_srv_for_mip_trim, target_va_bytes, has_lazy_levels,
    levels_for_upload, levels_written,
};
#[cfg(test)]
pub(super) use levels::{
    LEVEL_PAGES_FOR_TEST, has_unmapped_levels, level_mip_trim_state, mapped_level_tiles,
    mapped_level_mask, set_test_mip_trim_pressure_enabled, set_test_pool_pages_override,
    set_test_pressure_mip_clamp, trimmed_texture_count_for_test,
};

mod pages;
use pages::*;
pub use pages::{page_owners, lazy_texture_breakdown, page_bytes};
pub(super) use pages::{map_dedicated_reserved_resource, page_bytes_for};
#[cfg(test)]
pub(super) use pages::{
    create_mapping_queue_for_test, drain_empty_pools_for_test, set_test_force_pool_refusal,
    VRAM_TEST_LOCK, note_mapping_for_test, mapping_value_for_test,
    sweep_idle_pages_for_test, waited_for_test, mapped_tiles_for, tile_mappings_for,
    unique_mapped_tiles_for,
};

mod aliasing;
use aliasing::*;
pub(crate) use aliasing::{note_physical_remap_pages, note_physical_remap_ranges};
pub(super) use aliasing::{
    alias_invalidate_enabled, coalesce_page_ranges, current_remap_seq,
    forget_page_target_after_release, lock_page_target_lifetime, remap_overlaps_any_since,
};

mod placement;
use placement::*;
pub use placement::{place_pages, place};
pub(super) use placement::{
    owned_pages, canonical_va, unmap_superseded, unmap_superseded_target, RemapOutcome,
    remap_if_unmapped, remap_if_unmapped_with_ranges, place_pages_with_reason,
    place_in_existing_arena, bind_overlapping_lazy_sampled_for_resource,
};

mod retirement;
use retirement::*;
pub(super) use retirement::{
    BeforeExecuteTiming, begin_before_execute_timing, take_before_execute_timing, forget_queue,
    reclaim_for_soft_budget_refusal_for, reclaim_under_pressure_for, before_execute,
    before_execute_for_upload,
};

static PLACED_TEXTURES: super::sharded::Sharded<()> = super::sharded::Sharded::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CommittedTexEntry {
    va: usize,
    span: usize,
}

/// Verified non-buffer committed textures (`CreateCommittedResource*` on `D3D12_HEAP_TYPE_DEFAULT`
/// or `CreatePlacedResourceX` committed fallbacks outside title heaps / `small_tex` / `PAGES` /
/// `ARENA_OF`), cleared synchronously on final `Release` and re-adoption.
static COMMITTED_TEXTURES: super::sharded::Sharded<CommittedTexEntry> = super::sharded::Sharded::new();
static COMMITTED_VA_RANGES: Mutex<Option<HashMap<usize, (usize, usize)>>> = Mutex::new(None);
static COMMITTED_WITH_VA_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Track a verified committed non-buffer texture (`va == 0` for pure PC `DEFAULT` committed
/// resources without a console VA; `(canonical_va(va), span)` for `CreatePlacedResourceX` /
/// display-target committed allocations).
pub(super) fn note_committed_texture(resource: usize, va: usize, span: usize) {
    if resource == 0 {
        return;
    }
    let canon_va = if va != 0 { canonical_va(va) } else { 0 };
    let clean_span = if canon_va != 0 { span.max(PAGE) } else { 0 };
    let entry = CommittedTexEntry { va: canon_va, span: clean_span };
    let prev = COMMITTED_TEXTURES.insert(resource, entry);
    if canon_va != 0 {
        let mut g = COMMITTED_VA_RANGES.lock().unwrap();
        let map = g.get_or_insert_with(HashMap::new);
        if map.insert(resource, (canon_va, clean_span)).is_none() {
            COMMITTED_WITH_VA_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    } else if prev.is_some_and(|p| p.va != 0) {
        let mut g = COMMITTED_VA_RANGES.lock().unwrap();
        if g.as_mut().and_then(|m| m.remove(&resource)).is_some() {
            COMMITTED_WITH_VA_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Forget a tracked committed texture before `late_release` / native release or COM reuse.
pub(super) fn forget_committed_texture(resource: usize) {
    if resource == 0 {
        return;
    }
    let removed = COMMITTED_TEXTURES.remove(resource);
    if removed.is_some_and(|e| e.va != 0) {
        let mut g = COMMITTED_VA_RANGES.lock().unwrap();
        if g.as_mut().and_then(|m| m.remove(&resource)).is_some() {
            COMMITTED_WITH_VA_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
    }
}

fn try_any_other_committed_texture_overlaps_va(
    va: usize,
    len: usize,
    exclude1: usize,
    exclude2: usize,
) -> Option<bool> {
    if len == 0 || COMMITTED_WITH_VA_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Some(false);
    }
    let end = va.checked_add(len)?;
    let g = COMMITTED_VA_RANGES.try_lock().ok()?;
    let Some(m) = g.as_ref() else {
        return Some(false);
    };
    let overlaps = m.iter().any(|(&res, &(r_va, r_len))| {
        (exclude1 == 0 || res != exclude1)
            && (exclude2 == 0 || res != exclude2)
            && r_len > 0
            && r_va < end
            && va < r_va.saturating_add(r_len)
    });
    Some(overlaps)
}

fn try_any_pages_target_overlaps_va(va: usize, len: usize, exclude1: usize, exclude2: usize) -> Option<bool> {
    if len == 0 {
        return Some(false);
    }
    let end = va.checked_add(len)?;
    let devs = pages::PAGES.try_lock().ok()?;
    for slot in devs.values() {
        let Some(p) = slot.as_ref() else { continue };
        for (&res, t) in &p.targets {
            if (exclude1 != 0 && res == exclude1) || (exclude2 != 0 && res == exclude2) || !t.mapped {
                continue;
            }
            let t_span = t
                .console_bytes
                .map_or((t.total as usize).saturating_mul(65536), |b| b as usize)
                .max(65536);
            if t.va < end && va < t.va.saturating_add(t_span) {
                return Some(true);
            }
        }
    }
    Some(false)
}

/// `UCL_TEXTURE_BUDGET_EVICT=1`: retain CPU-side identities for live texture SRVs. This is
/// preparation only: recorded command lists can still name older descriptor contents, so these
/// records do not make descriptor replacement or texture eviction GPU-safe.
#[inline]
pub(super) fn budget_evict_enabled() -> bool {
    #[cfg(test)]
    if SRV_TRACKING_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("UCL_TEXTURE_BUDGET_EVICT").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_info!("D3D12.X: UCL_TEXTURE_BUDGET_EVICT=1 - tracking live texture SRV metadata only; texture mappings and descriptors are unchanged");
        }
        on
    })
}

// Resolve before opening the memory windows. An earlier query must not latch the PC default.
static DEFERRED_TEXTURES: OnceLock<(bool, Option<u64>)> = OnceLock::new();

fn deferred_policy(ps5: bool, lazy: Option<&str>, small_kb: Option<&str>) -> (bool, Option<u64>) {
    let enabled = lazy.map_or(ps5, |v| v.trim() == "1");
    // Explicit lazy settings keep their old semantics, including no small textures by default.
    let small = if !enabled {
        None
    } else if ps5 && lazy.is_none() && small_kb.is_none() {
        Some(16 * 1024)
    } else {
        deferred_small_min_bytes_for(small_kb)
    };
    (enabled, small)
}

fn configured_deferred_policy(ps5: bool) -> (bool, Option<u64>) {
    deferred_policy(
        ps5,
        std::env::var("UCL_VRAM_DEFERRED_LAZY").ok().as_deref(),
        std::env::var("UCL_VRAM_DEFERRED_SMALL_MIN_KB").ok().as_deref(),
    )
}

pub(super) fn init_deferred_textures(ps5: bool) {
    DEFERRED_TEXTURES.get_or_init(|| {
        let (on, small) = configured_deferred_policy(ps5);
        if on {
            crate::xlog_info!(
                "D3D12.X: deferred lazy sampled textures enabled (PS5={ps5}, small minimum {} KiB, 0 disables small, UCL_VRAM_DEFERRED_LAZY=0 disables both)",
                small.unwrap_or(0) >> 10,
            );
        }
        (on, small)
    });
}

fn active_deferred_policy() -> (bool, Option<u64>) {
    DEFERRED_TEXTURES.get().copied().unwrap_or_else(|| {
        static BEFORE_DEVICE: OnceLock<(bool, Option<u64>)> = OnceLock::new();
        *BEFORE_DEVICE.get_or_init(|| configured_deferred_policy(false))
    })
}

/// Default on for PS5 under Wine. Defer `CreateReservedResource` for 0-page lazy sampled
/// textures by placing a tiny 4x4 placeholder on a shared pre-zeroed `DEFAULT` heap until the
/// texture first receives non-zero texels or a non-SRV GPU operation, conserving sparse VA ranges
/// and hardware CPU page tables.
#[inline]
pub(super) fn deferred_lazy_enabled() -> bool {
    #[cfg(test)]
    if DEFERRED_LAZY_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    active_deferred_policy().0
}

/// Parse `UCL_VRAM_DEFERRED_SMALL_MIN_KB` (in KiB; unset or `0` disables).
/// Opt-in minimum size for deferring non-aliasing below-threshold read-only sampled 2D textures
/// onto the shared 4x4 zero placeholder and materializing them directly as committed resources.
fn deferred_small_min_bytes_for(env: Option<&str>) -> Option<u64> {
    let kb = env.and_then(|v| v.trim().parse::<u64>().ok())?;
    (kb > 0).then(|| kb.saturating_mul(1024))
}

/// Effective minimum console size (bytes) for the opt-in small deferred→committed path, or `None`
/// when disabled. Requires `UCL_VRAM_DEFERRED_LAZY=1` so SRV tracking and deferred rewrites are
/// active.
pub(super) fn deferred_small_min_bytes() -> Option<u64> {
    if !deferred_lazy_enabled() {
        return None;
    }
    #[cfg(test)]
    {
        let v = DEFERRED_SMALL_MIN_BYTES_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed);
        if v == u64::MAX {
            return None;
        }
        if v > 0 {
            return Some(v);
        }
    }
    active_deferred_policy().1
}

#[inline]
pub(super) fn srv_tracking_enabled() -> bool {
    budget_evict_enabled() || deferred_lazy_enabled()
}

#[cfg(test)]
static SRV_TRACKING_FOR_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
pub(super) static DEFERRED_LAZY_FOR_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Test override for `UCL_VRAM_DEFERRED_SMALL_MIN_KB`: `0` = read env, `u64::MAX` = force off,
/// `> 0` = force minimum size in bytes.
#[cfg(test)]
pub(super) static DEFERRED_SMALL_MIN_BYTES_FOR_TEST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
pub(super) fn set_srv_tracking_for_test(on: bool) {
    SRV_TRACKING_FOR_TEST.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub(super) fn set_deferred_live_for_test(count: usize) -> usize {
    DEFERRED_LIVE_COUNT.swap(count, std::sync::atomic::Ordering::Relaxed)
}

/// A texture backed by one of the aliasable D3D12 heaps.
pub(super) fn is_placed_texture(resource: usize) -> bool {
    PLACED_TEXTURES.contains(resource)
}

/// Conservative, non-blocking check whether canonical texture `resource` is provably unaliased
/// across all distinct PC `ID3D12Resource` backings:
/// - Rejects un-canonicalized castable alias handles (`e.alias`), while allowing a canonical
///   `CastablePrimary` with `has_alias == true` (its castable aliases share ONE single PC
///   `ID3D12Resource`) so long as its underlying backing has no distinct overlapping PC resource.
/// - Accepts four positively tracked exclusive backings:
///   1. Exclusive `ARENA_OF` arena (`users == 1` and zero overlapping live arenas),
///   2. Exclusive `PAGES` reserved target (`mapped`, non-empty tiles, all pages `users == 1`),
///   3. Materialized reserved `DEFERRED` entry whose real reserved target satisfies (2),
///   4. Verified `COMMITTED_TEXTURES` entry (`va == 0` private PC `DEFAULT` committed texture, or
///      `va != 0` with zero distinct overlapping placements, buffers, arenas, `PAGES` targets,
///      mirrors, or other committed textures).
/// - Verifies zero distinct overlapping entries in `placements::REGISTRY`, live/pending-`late_release`
///   `UMA_BUFFERS`, live `ARENAS`, `PAGES` targets, `COMMITTED_TEXTURES`, and `mirrors`.
///
/// Fails closed (`false`) on any lock contention (`try_lock`), unmaterialized/committed deferred
/// entry, active `depth_uav` twin, unknown pointer, title-heap placement, or `small_tex`.
pub(super) fn texture_is_known_unaliased(resource: usize) -> bool {
    if resource == 0 {
        return false;
    }
    if castable_alias::try_is_castable_alias(resource).unwrap_or(true) {
        return false;
    }
    let backing_res = match deferred::try_resolve_deferred_for_unaliased(resource) {
        Some(None) => resource,
        Some(Some(real_raw)) => {
            if castable_alias::try_is_castable_alias(real_raw).unwrap_or(true) {
                return false;
            }
            real_raw
        }
        None => return false,
    };
    if super::depth_uav::any()
        && (super::depth_uav::try_has_twin_nonblocking(resource).unwrap_or(true)
            || (backing_res != resource
                && super::depth_uav::try_has_twin_nonblocking(backing_res).unwrap_or(true)))
    {
        return false;
    }

    enum BackingKind {
        Arena(u64, usize, usize),
        Pages(usize, usize),
        Committed(usize, usize),
    }

    let backing = {
        let arena_id = match arenas::ARENA_OF.try_lock() {
            Ok(g) => g.as_ref().and_then(|m| m.get(&backing_res).copied()),
            Err(_) => return false,
        };
        if let Some(id) = arena_id {
            let Ok(arenas_g) = arenas::ARENAS.try_lock() else { return false };
            let Some(a) = arenas_g.list.iter().find(|a| a.id == id) else {
                return false;
            };
            if a.users != 1 || a.size == 0 {
                return false;
            }
            let Some(a_end) = a.base.checked_add(a.size) else {
                return false;
            };
            if arenas_g.list.iter().any(|other| {
                other.id != id
                    && other.users > 0
                    && other.base < a_end
                    && a.base < other.base.saturating_add(other.size)
            }) {
                return false;
            }
            Some(BackingKind::Arena(id, a.base, a.size))
        } else {
            let Ok(devs) = pages::PAGES.try_lock() else { return false };
            let mut found = None;
            for slot in devs.values() {
                let Some(p) = slot.as_ref() else { continue };
                let Some(t) = p.targets.get(&backing_res) else { continue };
                if !t.mapped {
                    return false;
                }
                let mut any_tile = !t.used.is_empty() || !t.used_extra.is_empty();
                if t.used.iter().any(|pk| p.pages.get(pk).is_none_or(|pg| pg.users != 1)) {
                    return false;
                }
                if t.used_extra.iter().any(|ek| p.extra_pages.get(ek).is_none_or(|pg| pg.users != 1)) {
                    return false;
                }
                if let Some(lv) = &t.levels {
                    for (u, ue) in &lv.group_tiles {
                        if !u.is_empty() || !ue.is_empty() {
                            any_tile = true;
                        }
                        if u.iter().any(|pk| p.pages.get(pk).is_none_or(|pg| pg.users != 1)) {
                            return false;
                        }
                        if ue.iter().any(|ek| p.extra_pages.get(ek).is_none_or(|pg| pg.users != 1)) {
                            return false;
                        }
                    }
                }
                if !any_tile {
                    return false;
                }
                let span = t
                    .console_bytes
                    .map_or((t.total as usize).saturating_mul(65536), |b| b as usize)
                    .max(65536);
                found = Some(BackingKind::Pages(t.va, span));
                break;
            }
            drop(devs);
            if found.is_some() {
                found
            } else if backing_res == resource && !PLACED_TEXTURES.contains(resource) {
                match COMMITTED_TEXTURES.try_read(resource, |e| *e) {
                    Some(Some(e)) => Some(BackingKind::Committed(e.va, e.span)),
                    _ => return false,
                }
            } else {
                None
            }
        }
    };

    let Some(backing) = backing else {
        return false;
    };
    let (own_arena_id, va, span, check_pages) = match backing {
        BackingKind::Arena(id, va, span) => (Some(id), va, span, true),
        BackingKind::Pages(va, span) => (None, va, span, false),
        BackingKind::Committed(0, _) => return true,
        BackingKind::Committed(va, span) => (None, va, span, true),
    };
    let canon_span = match super::placements::try_placement_va(backing_res) {
        Some(Some(s)) => Some(s),
        Some(None) if resource != backing_res => match super::placements::try_placement_va(resource) {
            Some(s) => s,
            None => return false,
        },
        Some(None) => None,
        None => return false,
    };
    let check_span = |s_va: usize, s_len: usize| -> bool {
        if crate::hle::kernelx::mirrors::blocks_scoped_barrier(s_va, s_len) {
            return false;
        }
        if super::placements::try_any_other_placement_overlaps_va(s_va, s_len, resource, backing_res)
            .unwrap_or(true)
        {
            return false;
        }
        if super::real::try_any_console_buffer_overlaps_va(s_va, s_len).unwrap_or(true) {
            return false;
        }
        if arenas::try_any_live_arena_overlaps_va(s_va, s_len, own_arena_id).unwrap_or(true) {
            return false;
        }
        if check_pages
            && try_any_pages_target_overlaps_va(s_va, s_len, resource, backing_res).unwrap_or(true)
        {
            return false;
        }
        !try_any_other_committed_texture_overlaps_va(s_va, s_len, resource, backing_res)
            .unwrap_or(true)
    };
    if !check_span(va, span) {
        return false;
    }
    if let Some((c_va, c_len)) = canon_span {
        if (c_va != va || c_len > span) && !check_span(c_va, c_len.max(span)) {
            return false;
        }
    }
    true
}

#[cfg(test)]
pub(super) fn forget(resource: usize) {
    forget_tracked_srvs(resource);
    forget_resource_backing(resource);
}

/// Remove descriptor records after native final `Release`, while the caller still holds the
/// lifetime gate acquired before that call. Do not acquire the descriptor-write gate here: an
/// unrelated hook may hold it across a driver call whose temporary resource Release waits on the
/// lifetime gate. The tracker mutex makes removal atomic with lease snapshots. A future descriptor
/// transaction must take the write gate and revalidate the exact generation and descriptor words;
/// a same-resource descriptor hook concurrent with final Release is invalid object lifetime use.
/// Once this returns no new resource lease can start, so the caller may drop the lifetime gate
/// before doing unrelated sparse/page/arena cleanup.
pub(super) fn forget_tracked_after_resource_release(
    resource: usize, lifetime: Option<&TrackedSrvLifetimeGuard>,
) {
    debug_assert!(!srv_tracking_enabled() || lifetime.is_some());
    if lifetime.is_some() {
        forget_tracked_srvs_locked(resource);
    }
}

fn forget_resource_backing(resource: usize) {
    forget_committed_texture(resource);
    if let Some(real_res) = forget_deferred(resource) {
        drop(real_res);
        return;
    }
    untrack_live_l0_resource(resource);
    let _ = forget_for_recycle(resource, false);
}

/// Whether a console texture with these D3D12_RESOURCE_FLAGS is the GPU's (render target,
/// depth buffer, UAV).
pub fn gpu_owned(flags: u32) -> bool {
    flags & 0x7 != 0
}

#[cfg(test)]
pub(super) struct TestPageTargetGuard {
    dev_key: usize,
    _vt: Box<[usize; 8]>,
    _queue_obj: Box<*const usize>,
    _fence_obj: Box<*const usize>,
}

#[cfg(test)]
impl Drop for TestPageTargetGuard {
    fn drop(&mut self) {
        let removed = pages::PAGES.lock().unwrap().remove(&self.dev_key);
        // Drop `Pages` (whose queue/fence Release vtable entries are no-ops) BEFORE `_vt`/`_queue_obj`/`_fence_obj`.
        drop(removed);
    }
}

/// Register `resource` in a synthetic `PAGES` table with a single mapped page at `va` having
/// `page_users` owners, returning an RAII guard that removes the entry on drop.
#[cfg(test)]
pub(super) unsafe fn register_test_page_target_for_unaliased(
    resource: usize,
    va: usize,
    page_users: u32,
) -> TestPageTargetGuard {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT_DEV: AtomicUsize = AtomicUsize::new(0x7E57_9000);
    unsafe extern "system" fn noop_ref(_: *mut c_void) -> u32 {
        1
    }
    let mut vt = Box::new([0usize; 8]);
    vt[1] = noop_ref as usize;
    vt[2] = noop_ref as usize;
    let queue_obj = Box::new(vt.as_ptr());
    let fence_obj = Box::new(vt.as_ptr());
    let q_raw = &*queue_obj as *const *const usize as *mut c_void;
    let f_raw = &*fence_obj as *const *const usize as *mut c_void;
    let queue = ID3D12CommandQueue::from_raw(q_raw);
    let fence = ID3D12Fence::from_raw(f_raw);
    let dev_key = NEXT_DEV.fetch_add(1, Ordering::Relaxed);

    let mut page_map = std::collections::HashMap::new();
    page_map.insert(va, Page { tile: (0, 0), users: page_users, idle_since: None });
    let mut targets = std::collections::HashMap::new();
    targets.insert(
        resource,
        Target {
            va,
            console_bytes: Some(PAGE as u64),
            total: 1,
            mapped: true,
            used: vec![va],
            used_extra: Vec::new(),
            levels: None,
            texels: None,
            recycle: None,
            touch_mask: 0,
        },
    );
    let p = Pages {
        queue,
        fence,
        value: 0,
        tiled_tier: 2,
        zero_heap: None,
        tier1_lazy_enabled: false,
        placeholder_heap: None,
        placeholder_size_cache: std::collections::HashMap::new(),
        pool_pages: 1,
        sampled_min_bytes: PAGE as u64,
        last_reclaim: std::time::Instant::now(),
        pools: PoolHeaps::new(),
        pool: TilePool::new(),
        pages: page_map,
        gpu_pages: HashSet::new(),
        extra_pages: std::collections::HashMap::new(),
        idle: std::collections::VecDeque::new(),
        targets,
        target_va_buckets: std::collections::HashMap::new(),
        alias_meta: std::collections::HashMap::new(),
        mapped_dirty: MappedDirtySet::new(),
        mapped_dirty_retry_epoch: None,
        mapped_dirty_retry_at: None,
        mapped_dirty_retry_was_over_ceiling: false,
        last_remap_seq: 0,
        waited: std::collections::HashMap::new(),
        held_unmaps: HeldUnmapList::new(),
        reservable_cache: std::collections::HashMap::new(),
        reserved_pool: ReservedPool::new(0),
        pending_recycles: std::collections::VecDeque::new(),
        scratch_heaps: Vec::new(),
        scratch_flags: Vec::new(),
        scratch_offsets: Vec::new(),
        scratch_counts: Vec::new(),
        pending_priorities: Vec::new(),
    };
    pages::PAGES.lock().unwrap().insert(dev_key, Some(p));
    TestPageTargetGuard {
        dev_key,
        _vt: vt,
        _queue_obj: queue_obj,
        _fence_obj: fence_obj,
    }
}

#[cfg(test)]
mod tests;

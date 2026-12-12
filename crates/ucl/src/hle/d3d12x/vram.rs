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
pub(in crate::hle::d3d12x) use local_budget::{
    all_default_enabled as local_budget_all_default_enabled,
    any_active as local_budget_any_active,
    arm_os_trim_worker,
    cached_host_avail_phys,
    fallback_heap_properties,
    hard_reclaim_active,
    hard_total_pressure_active,
    host_phys_low,
    live_l0_bytes,
    local_over_budget_active,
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
    poison_shared_view_epoch, SrvSlot, TrackedSrvLifetimeGuard, lock_tracked_srv_write,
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
    any_castable_alias, castable_alias_format, castable_alias_primary_format,
    castable_barrier_target, castable_formats_for, castable_initial_state_and_layout,
    castable_primary_eligible, castable_primary_initial_state, castable_primary_raw_or_self,
    finalize_castable_direct_close, forget_castable_primary, is_multisub_castable_alias,
    note_castable_primary_subresource_state, note_same_batch_uav_srv_conflict,
    place_as_castable_alias, prepare_castable_submit_batch,
    reconcile_castable_transition_expanded_with_target,
    register_castable_primary_with_override, relaxed_format_casting_supported,
    CastableBarrierExpandedAction, CastableListTransition, CastableSplitState, CastableSubmitBatch,
};
#[cfg(test)]
pub(super) use castable_alias::reconcile_castable_transition;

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
    alias_invalidate_enabled, coalesce_page_ranges, forget_page_target_after_release,
    lock_page_target_lifetime,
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
    reclaim_under_pressure_for, before_execute, before_execute_for_upload,
};

static PLACED_TEXTURES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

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

/// `UCL_VRAM_DEFERRED_LAZY=1` (opt-in): defer `CreateReservedResource` for 0-page lazy sampled
/// textures by placing a tiny 4x4 placeholder on a shared pre-zeroed `DEFAULT` heap until the
/// texture first receives non-zero texels or a non-SRV GPU operation, conserving sparse VA ranges
/// and hardware CPU page tables.
#[inline]
pub(super) fn deferred_lazy_enabled() -> bool {
    #[cfg(test)]
    if DEFERRED_LAZY_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("UCL_VRAM_DEFERRED_LAZY").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_info!("D3D12.X: UCL_VRAM_DEFERRED_LAZY=1 - deferring reserved resource creation for 0-page lazy sampled textures onto a shared zero placeholder heap");
        }
        on
    })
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
    static VAL: OnceLock<Option<u64>> = OnceLock::new();
    *VAL.get_or_init(|| {
        let min = deferred_small_min_bytes_for(std::env::var("UCL_VRAM_DEFERRED_SMALL_MIN_KB").ok().as_deref());
        if let Some(bytes) = min {
            crate::xlog_info!(
                "D3D12.X: UCL_VRAM_DEFERRED_SMALL_MIN_KB={} - deferring non-aliasing below-threshold sampled textures (>= {} KiB) onto shared zero placeholder and materializing directly as committed",
                bytes >> 10,
                bytes >> 10,
            );
        }
        min
    })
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
    PLACED_TEXTURES.lock().unwrap().as_ref().is_some_and(|textures| textures.contains(&resource))
}

/// Conservative, non-blocking check whether texture `resource` is provably unaliased across all
/// UCL memory-aliasing paths (not deferred, not a castable alias or primary with a live alias,
/// not in an arena, not sharing tiled pages with another resource, and not overlapping any live
/// console buffer in unified memory). Returns `false` on any lock contention or unknown placement
/// so callers safely fall back to global `UAV(NULL)` without stalling recording threads.
pub(super) fn texture_is_known_unaliased(resource: usize) -> bool {
    if resource == 0 {
        return false;
    }
    if deferred::try_is_deferred(resource).unwrap_or(true) {
        return false;
    }
    if castable_alias::try_is_castable_alias_or_aliased_primary(resource).unwrap_or(true) {
        return false;
    }
    let in_arena = match arenas::ARENA_OF.try_lock() {
        Ok(g) => g.as_ref().is_some_and(|m| m.contains_key(&resource)),
        Err(_) => return false,
    };
    if in_arena {
        return false;
    }
    // Check tiled-page ownership under `PAGES` (non-blocking), releasing before `UMA_BUFFERS`.
    let page_span: Option<(usize, usize)> = {
        let Ok(devs) = pages::PAGES.try_lock() else { return false };
        let mut found = None;
        for slot in devs.values() {
            let Some(p) = slot.as_ref() else { continue };
            let Some(t) = p.targets.get(&resource) else { continue };
            if !t.mapped && t.used.is_empty() && t.used_extra.is_empty() {
                return false;
            }
            if t.used.iter().any(|pk| p.pages.get(pk).is_none_or(|pg| pg.users != 1)) {
                return false;
            }
            if t.used_extra.iter().any(|ek| p.extra_pages.get(ek).is_none_or(|pg| pg.users != 1)) {
                return false;
            }
            let span = t
                .console_bytes
                .map_or((t.total as usize).saturating_mul(65536), |b| b as usize)
                .max(65536);
            found = Some((t.va, span));
            break;
        }
        found
    };
    if let Some((va, span)) = page_span {
        return !super::real::try_any_console_buffer_overlaps_va(va, span).unwrap_or(true);
    }
    // Not in `PAGES`: allow exclusively-owned PC committed textures; conservatively reject
    // placed textures tracked outside `PAGES` (e.g., small-texture heaps or other placements).
    let placed = match PLACED_TEXTURES.try_lock() {
        Ok(g) => g.as_ref().is_some_and(|s| s.contains(&resource)),
        Err(_) => return false,
    };
    !placed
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
    if let Some(real_res) = forget_deferred(resource) {
        drop(real_res);
        return;
    }
    let _ = forget_for_recycle(resource, false);
}

/// Whether a console texture with these D3D12_RESOURCE_FLAGS is the GPU's (render target,
/// depth buffer, UAV).
pub fn gpu_owned(flags: u32) -> bool {
    flags & 0x7 != 0
}

#[cfg(test)]
mod tests;

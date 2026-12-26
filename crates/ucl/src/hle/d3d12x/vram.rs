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
/// Non-blocking asynchronous wake of `ucl-local-reclaim` for post-handoff sparse/VRAM maintenance
/// strictly outside `STATE` and `GuardedTitleSubmission`.
pub(in crate::hle::d3d12x) fn request_async_reclaim_for_maintenance(
    dev: &ID3D12Device,
    alloc_bytes: u64,
) -> bool {
    local_budget::request_async_reclaim(dev, alloc_bytes, false)
}

/// True while the current thread is inside an inline render-thread `ReclaimCause::SoftBudget` pass.
#[inline]
pub(in crate::hle::d3d12x) fn in_soft_budget_reclaim() -> bool {
    retirement::in_soft_budget_reclaim()
}

pub(crate) use local_budget::{
    hard_total_pressure_active,
    host_phys_low,
    non_local_headroom_low,
};

pub(in crate::hle::d3d12x) use local_budget::{
    all_default_enabled as local_budget_all_default_enabled,
    any_active as local_budget_any_active,
    arm_os_trim_worker,
    cached_host_avail_phys,
    cached_local_usage_bytes,
    compact_enabled,
    fallback_heap_properties,
    hard_reclaim_active,
    live_l0_bytes,
    local_over_budget_active,
    local_pressure_active,
    mark_budget_refused_place as mark_local_budget_refused_place,
    note_buffer_tiles_refused as note_local_budget_buffer_tiles_refused,
    note_default_alloc as note_local_budget_default_alloc,
    note_fallback_committed as note_local_budget_fallback_committed,
    note_fallback_l0 as note_local_budget_fallback_l0,
    note_remap_refused_target as note_local_budget_remap_refused_target,
    notify_os_trim,
    reclaim_open_epoch as local_budget_reclaim_open_epoch,
    record_hard_reclaim,
    reserve as reserve_local_budget,
    small_tex_l0_heap_properties,
    sparse_l0_heap_properties,
    sparse_reclaim_open_epoch as local_budget_sparse_reclaim_open_epoch,
    take_budget_refused_place,
    track_live_l0_resource,
    track_small_tex_l0_resource,
    track_sparse_l0_resource,
    untrack_live_l0_resource,
    untrack_small_tex_l0_resource,
    untrack_sparse_l0_resource,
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
    small_tex_live_l0_bytes,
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
    drain_recycled, forget_for_recycle, forget_retiring_arena_user, park_recyclable, recycle_ready,
};

mod tracked_views;
use tracked_views::*;
pub(super) use tracked_views::{
    SharedViewEpoch, reserve_shared_view_epoch, cancel_shared_view_epoch, attach_shared_view_epoch,
    poison_shared_view_epoch, SrvSlot, TrackedSrvLifetimeGuard, TrackedSrvWriteGuard, lock_tracked_srv_write,
    lock_tracked_srv_lifetime, track_srv_with_lease_and_placeholder, clear_points_at_placeholder_for_slot, clear_tracked_srv, copy_tracked_srvs,
    untracked_deferred_copies, materialized_shared_deferred_copies, rebind_deferred_copies,
    forget_srv_heap, forget_srv_heap_after_release, try_tracked_srv_counts,
};
#[cfg(test)]
pub(super) use tracked_views::{is_srv_tracked_for_test, tracked_srv_count_for_test};

mod deferred;
use deferred::*;
pub use deferred::{deferred_materialized_va_line, deferred_memory_census, deferred_lazy_summary, small_committed_gauge_line};
pub(super) use deferred::{
    MaterializeWhy, any_deferred, is_deferred, deferred_state_name, is_small_deferred, is_small_tex_deferred, pages_exclusive_and_unique_bytes,
    check_deferred_placeholder_enabled, check_pc_resource_not_placeholder,
    deferred_materialized_backing_of, target_pages_bytes_of, deferred_small_committed_bytes_for,
    deferred_small_committed_entries_for,
    DEFERRED_WRITE_STATES, barrier_why, deferred_desc, deferred_upload_whole,
    deferred_uploaded_whole, deferred_needs_own_queue_upload, desc_subresource_count,
    any_owed_init, has_owed_init, owed_subresources, owed_init_keys, mark_owed_all, mark_owed_levels,
    clear_owed_subresources, clear_owed_all, clear_owed_all_for_submitted_write,
    clear_owed_subresources_for_submitted_write,
    note_owed_init_ok, note_owed_init_failed, note_owed_residual_ok, note_owed_residual_failed,
    note_owed_residual_put_off, note_owed_skip_non_cpu_backed,
    note_owed_skip_shadowed_shared, note_owed_skip_unmapped, note_gpu_write_first_submit,
    materialized_resource, DeferredSrvAction, resolve_deferred_for_srv,
    resolve_deferred_for_srv_counting, is_deferred_ended, srv_on_ended_placeholder_count,
    materialize_deferred, materialize_deferred_gpu_write, materialize_deferred_raw_or_self,
    deferred_gpu_write_copy_stats, flush_deferred_srv_rewrites,
    flush_deferred_srv_rewrites_at_present, enqueue_pending_deferred_rewrite,
    deferred_srv_rewrite_picture_stats,
    forget_deferred_with_bytes,
};
#[cfg(test)]
pub(super) use deferred::{
    clear_small_tex_oom_backoff_for_test, force_small_tex_oom_backoff_for_test,
    materialized_is_reserved, lazy_level_live_count, owed_init_stats, owed_residual_stats_for_test, owed_dropped_unpaid_for_test, should_requeue_materialized,
};
#[cfg(test)]
pub(super) use levels::target_min_srv_mip_for_test;
#[cfg(test)]
pub(super) use placement::{flush_cooling_tiles_for_test, pool_reused_tile_count_for_test};

pub(super) mod dead_textures;
mod upload_pins;
pub(super) use upload_pins::{
    UploadPinGuard, pin_upload, take_ready_pending_level_unmaps, unmap_put_off_stats,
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
    HARD_IDLE, TIGHT_VRAM_BUDGET_BYTES, adapter_is_ps5, pages_pool_heap_bytes, TOUCH_SRV, TOUCH_BARRIER, TOUCH_COPY, TOUCH_WRITE,
    clamp_srv_for_trimmed_target, has_any_refused_mip_clamp, level_pages, map_levels, map_levels_checked, MapLevelsOutcome,
    refused_mip_clamp_enabled, should_track_lazy_srv_for_refused_clamp,
    unmap_levels, unmap_levels_for, note_copy_source_read,
    note_srv, note_touch, prepare_and_note_srv_for_mip_trim, prepare_and_note_srv_for_mip_trim_status, target_va_bytes, has_lazy_levels, check_target_subresource_bound,
    check_target_diag,
    TargetDiagState,
    pin_upload_if_mapped,
    levels_for_upload_with_gen, levels_written, ReboundUploadDelta, take_rebound_upload_since, restore_owed_levels,
};
#[cfg(test)]
pub(in crate::hle::d3d12x) fn upload_skipped_while_unmapped_for_test(dev_key: usize, resource: usize) -> bool {
    let g = lock_pages();
    g.get(&dev_key)
        .and_then(Option::as_ref)
        .and_then(|pages| pages.targets.get(&resource))
        .is_some_and(|t| t.upload_skipped_while_unmapped)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn force_unmapped_for_test(dev_key: usize, resource: usize) {
    let mut g = lock_pages();
    if let Some(pages) = g.get_mut(&dev_key).and_then(Option::as_mut) {
        if let Some(t) = pages.targets.get_mut(&resource) {
            t.mapped = false;
            t.used.clear();
            t.used_extra.clear();
        }
    }
}

#[cfg(test)]
pub(super) use levels::{
    LEVEL_PAGES_FOR_TEST, has_unmapped_levels, level_mip_trim_state, levels_for_upload, mapped_level_tiles,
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
    alias_invalidate_enabled, coalesce_page_ranges, current_rebind_gen, current_remap_seq,
    forget_page_target_after_release, lock_page_target_lifetime, RebindReupload,
    remap_overlaps_any_since,
};

mod placement;
use placement::*;
pub use placement::{place_pages, place};
pub(super) use placement::{
    owned_pages, canonical_va, canonical_va_for_demote, unmap_superseded, unmap_superseded_target, RemapOutcome,
    remap_if_unmapped, remap_if_unmapped_with_ranges, place_pages_with_reason,
    place_in_existing_arena, bind_overlapping_lazy_sampled_for_resource,
};

mod retirement;
use retirement::*;
pub use retirement::{reclaim_by_cause_status_line, reclaim_soft_steps_status_line};
pub(super) use retirement::{
    BeforeExecuteTiming, begin_before_execute_timing, take_before_execute_timing, forget_queue,
    reclaim_for_soft_budget_refusal_for, reclaim_under_pressure_for, reclaim_and_retry_for, reclaim_unless_resting_for, before_execute,
    before_execute_for_upload,
};
#[cfg(test)]
pub(super) use retirement::{mapping_made_for_test, ordered_for_test};

static PLACED_TEXTURES: super::sharded::Sharded<()> = super::sharded::Sharded::new();

/// Tracked VA ranges of committed textures (`CreatePlacedResourceX` / display-target committed
/// allocations with `va != 0`), removed only at final disposal (`!held` in `res_release` or
/// `late_release::dispose_resource_final`) so live `PAGES` / arena / committed targets fail closed
/// across overlaps. Tuple is `(canon_va, clean_span, retiring)` where `retiring` is set when
/// released with `held == true` and cleared only at `late_release::dispose_resource_final`.
static COMMITTED_VA_RANGES: Mutex<Option<HashMap<usize, (usize, usize, bool)>>> = Mutex::new(None);
static COMMITTED_WITH_VA_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Track a committed non-buffer texture's console VA range (`(canonical_va(va), span)` for
/// `CreatePlacedResourceX` / display-target committed allocations). Passing `va == 0` clears any
/// prior VA record for `resource`.
pub(super) fn note_committed_texture(resource: usize, va: usize, span: usize) {
    if resource == 0 {
        return;
    }
    let canon_va = if va != 0 { canonical_va(va) } else { 0 };
    if canon_va != 0 {
        let clean_span = span.max(PAGE);
        let mut g = COMMITTED_VA_RANGES.lock().unwrap();
        let map = g.get_or_insert_with(HashMap::new);
        if map.insert(resource, (canon_va, clean_span, false)).is_none() {
            COMMITTED_WITH_VA_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    } else if COMMITTED_WITH_VA_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0 {
        forget_committed_texture(resource);
    }
}

/// Mark a tracked committed texture as retiring while held in `late_release` awaiting GPU
/// completion: its VA range stays guarded against overlaps until `forget_committed_texture` runs
/// at `late_release::dispose_resource_final`, while queries on the retiring handle fail closed.
pub(super) fn mark_committed_texture_retiring(resource: usize) {
    if resource == 0 || COMMITTED_WITH_VA_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let mut g = COMMITTED_VA_RANGES.lock().unwrap();
    if let Some(entry) = g.as_mut().and_then(|m| m.get_mut(&resource)) {
        entry.2 = true;
    }
}

/// Forget a tracked committed texture VA entry (on `!held` `res_release`, `late_release` final
/// disposal, or COM re-adoption).
pub(super) fn forget_committed_texture(resource: usize) {
    if resource == 0 || COMMITTED_WITH_VA_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let mut g = COMMITTED_VA_RANGES.lock().unwrap();
    if g.as_mut().and_then(|m| m.remove(&resource)).is_some() {
        COMMITTED_WITH_VA_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

fn try_lookup_committed_texture_va(
    resource: usize,
    backing_res: usize,
) -> Option<Option<(usize, usize, bool)>> {
    if COMMITTED_WITH_VA_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Some(None);
    }
    let g = COMMITTED_VA_RANGES.try_lock().ok()?;
    let Some(m) = g.as_ref() else {
        return Some(None);
    };
    let found = m
        .get(&backing_res)
        .copied()
        .or_else(|| (resource != backing_res).then(|| m.get(&resource).copied()).flatten());
    Some(found)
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
    let overlaps = m.iter().any(|(&res, &(r_va, r_len, _))| {
        (exclude1 == 0 || res != exclude1)
            && (exclude2 == 0 || res != exclude2)
            && r_len > 0
            && r_va < end
            && va < r_va.saturating_add(r_len)
    });
    Some(overlaps)
}

/// Non-blocking check whether any mapped `PAGES` tile or bucketed `PAGES` target other than
/// `exclude1` / `exclude2` overlaps `[va, va + len)`. Returns `None` on lock contention so callers
/// fail closed to `MayAliasBuffer`.
fn try_any_other_pages_target_overlaps_va(
    va: usize,
    len: usize,
    exclude1: usize,
    exclude2: usize,
) -> Option<bool> {
    if len == 0 {
        return Some(false);
    }
    let end = va.checked_add(len)?;
    let devs = pages::PAGES.try_lock().ok()?;
    let first_pg = va & !(PAGE - 1);
    let end_pg = end.checked_next_multiple_of(PAGE)?;
    let page_count = (end_pg - first_pg) / PAGE;
    for p in devs.values().flatten() {
        if page_count > 512 {
            // Very large span: avoid walking > 512 pages inline; if PAGES has any live pages or
            // targets, conservatively classify as texture-aliased.
            if !p.pages.is_empty() || !p.targets.is_empty() {
                return Some(true);
            }
            continue;
        }
        let mut pg = first_pg;
        while pg < end_pg {
            if p.pages.contains_key(&pg) {
                return Some(true);
            }
            pg += PAGE;
        }
        if !p.target_va_buckets.is_empty() {
            const BUCKET_SHIFT: usize = 26; // 64 MiB, matches `Pages::target_va_buckets`
            let b0 = va >> BUCKET_SHIFT;
            let b1 = end.saturating_sub(1) >> BUCKET_SHIFT;
            for b in b0..=b1 {
                if let Some(keys) = p.target_va_buckets.get(&b) {
                    for &k in keys {
                        if (exclude1 != 0 && k == exclude1) || (exclude2 != 0 && k == exclude2) {
                            continue;
                        }
                        if let Some(t) = p.targets.get(&k) {
                            let t_len = t
                                .console_bytes
                                .map_or((t.total as usize).saturating_mul(PAGE), |cb| cb as usize)
                                .max(PAGE);
                            if t.va < end && va < t.va.saturating_add(t_len) {
                                return Some(true);
                            }
                        }
                    }
                }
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

/// Aliasing classification for canonical texture `resource` under `UCL_SCOPED_BARRIERS=1`:
/// - `Unaliased`: exclusively backed by one PC `ID3D12Resource` (`PAGES` with `users == 1`,
///   `ARENA_OF` with `users == 1 && retiring_users == 0`, or VA-tracked live committed texture)
///   with zero overlapping textures, arenas, console buffers, mirrors, or physical-page aliasing.
/// - `TextureOnlyAlias`: shares physical pages/heaps or VA range strictly with other texture
///   resources (zero overlapping console buffers, mirrors, or physical-page aliasing). Under
///   Enhanced Barriers, emits a narrow texture-only `D3D12_GLOBAL_BARRIER` without flushing
///   `INDEX_INPUT`/`VERTEX_BUFFER`/`CONSTANT_BUFFER`/`INDIRECT`/`RAYTRACING` UMA buffer scopes.
/// - `MayAliasBuffer`: fail-closed default whenever any console buffer, mirror, physical-page
///   alias, castable alias handle, `depth_uav` twin, unmaterialized deferred entry, untracked
///   resource, retiring handle, or lock contention (`try_lock`) could exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TexAliasScope {
    Unaliased,
    TextureOnlyAlias,
    MayAliasBuffer,
}

impl TexAliasScope {
    #[inline]
    fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::MayAliasBuffer, _) | (_, Self::MayAliasBuffer) => Self::MayAliasBuffer,
            (Self::TextureOnlyAlias, _) | (_, Self::TextureOnlyAlias) => Self::TextureOnlyAlias,
            (Self::Unaliased, Self::Unaliased) => Self::Unaliased,
        }
    }
}

/// Non-blocking, strictly fail-closed aliasing classification for canonical texture `resource`.
pub(crate) fn texture_alias_scope(resource: usize) -> TexAliasScope {
    if resource == 0 {
        return TexAliasScope::MayAliasBuffer;
    }
    if castable_alias::try_is_castable_alias(resource).unwrap_or(true) {
        return TexAliasScope::MayAliasBuffer;
    }
    let backing_res = match deferred::try_resolve_deferred_for_unaliased(resource) {
        Some(None) => resource,
        Some(Some(real_raw)) => {
            if castable_alias::try_is_castable_alias(real_raw).unwrap_or(true) {
                return TexAliasScope::MayAliasBuffer;
            }
            real_raw
        }
        None => return TexAliasScope::MayAliasBuffer,
    };
    if super::depth_uav::any()
        && (super::depth_uav::try_has_twin_nonblocking(resource).unwrap_or(true)
            || (backing_res != resource
                && super::depth_uav::try_has_twin_nonblocking(backing_res).unwrap_or(true)))
    {
        return TexAliasScope::MayAliasBuffer;
    }

    let check_span = |s_va: usize,
                      s_len: usize,
                      exclude_arena_id: Option<u64>,
                      check_pages_overlap: bool|
     -> TexAliasScope {
        let Some(s_end) = s_va.checked_add(s_len) else {
            return TexAliasScope::MayAliasBuffer;
        };
        // Buffer, mirror, and physical-page aliasing hazards always fail closed to `MayAliasBuffer`.
        if crate::hle::kernelx::mirrors::blocks_scoped_barrier(s_va, s_len) {
            return TexAliasScope::MayAliasBuffer;
        }
        if super::real::try_any_console_buffer_overlaps_va(s_va, s_len).unwrap_or(true) {
            return TexAliasScope::MayAliasBuffer;
        }
        if crate::hle::kernelx::try_range_has_physical_alias_activity(s_va, s_end) != Some(false) {
            return TexAliasScope::MayAliasBuffer;
        }
        // Remaining overlap registries track textures only; lock contention still fails closed.
        let mut tex_aliased = false;
        match super::placements::try_any_other_placement_overlaps_va(s_va, s_len, resource, backing_res) {
            Some(true) => tex_aliased = true,
            Some(false) => {}
            None => return TexAliasScope::MayAliasBuffer,
        }
        match arenas::try_any_other_live_arena_overlaps_va(s_va, s_len, exclude_arena_id) {
            Some(true) => tex_aliased = true,
            Some(false) => {}
            None => return TexAliasScope::MayAliasBuffer,
        }
        match try_any_other_committed_texture_overlaps_va(s_va, s_len, resource, backing_res) {
            Some(true) => tex_aliased = true,
            Some(false) => {}
            None => return TexAliasScope::MayAliasBuffer,
        }
        if check_pages_overlap {
            match try_any_other_pages_target_overlaps_va(s_va, s_len, resource, backing_res) {
                Some(true) => tex_aliased = true,
                Some(false) => {}
                None => return TexAliasScope::MayAliasBuffer,
            }
        }
        if tex_aliased {
            TexAliasScope::TextureOnlyAlias
        } else {
            TexAliasScope::Unaliased
        }
    };

    // 1. `ARENA_OF` non-tiled textures: fail closed on lock contention, missing arena, or `users == 0`.
    match arenas::try_lookup_arena_for_scope(resource, backing_res) {
        None => return TexAliasScope::MayAliasBuffer,
        Some(Some(None)) => return TexAliasScope::MayAliasBuffer,
        Some(Some(Some((arena_id, base, size, users, retiring_users)))) => {
            if users == 0 || size == 0 {
                return TexAliasScope::MayAliasBuffer;
            }
            let mut scope = check_span(base, size, Some(arena_id), true);
            if scope == TexAliasScope::MayAliasBuffer {
                return TexAliasScope::MayAliasBuffer;
            }
            if let Some(Some((c_va, c_len))) = super::placements::try_placement_va(backing_res) {
                if c_va != base || c_len > size {
                    scope = scope.combine(check_span(c_va, c_len.max(size), Some(arena_id), true));
                }
            }
            if scope == TexAliasScope::MayAliasBuffer {
                return TexAliasScope::MayAliasBuffer;
            }
            return if users == 1 && retiring_users == 0 && scope == TexAliasScope::Unaliased {
                TexAliasScope::Unaliased
            } else {
                TexAliasScope::TextureOnlyAlias
            };
        }
        Some(None) => {}
    }

    // 2. `PAGES` reserved tiled textures (`users == 1` -> `Unaliased`, `users > 1` strictly texture
    //    co-users -> `TextureOnlyAlias` when zero buffer/mirror/physical-alias hazards exist).
    struct PagesBackingInfo {
        va: usize,
        console_bytes: Option<u64>,
        total: u32,
        span: usize,
        first: usize,
        owned_end: usize,
        shared_page: bool,
    }

    let info = {
        let Ok(devs) = pages::PAGES.try_lock() else {
            return TexAliasScope::MayAliasBuffer;
        };
        let mut found = None;
        for slot in devs.values() {
            let Some(p) = slot.as_ref() else { continue };
            let Some(t) = p.targets.get(&backing_res) else { continue };
            if !t.mapped || p.mapped_dirty.contains(&backing_res) {
                return TexAliasScope::MayAliasBuffer;
            }
            if p.alias_meta
                .get(&backing_res)
                .is_some_and(|m| m.phys_dirty || m.raw_va != t.va)
            {
                return TexAliasScope::MayAliasBuffer;
            }
            let Some((first, own)) = owned_pages(t.va, t.console_bytes, t.total as usize) else {
                return TexAliasScope::MayAliasBuffer;
            };
            if own == 0 || first != t.va {
                return TexAliasScope::MayAliasBuffer;
            }
            let Some(owned_end) = own.checked_mul(PAGE).and_then(|bytes| first.checked_add(bytes)) else {
                return TexAliasScope::MayAliasBuffer;
            };
            let mut any_tile = !t.used.is_empty() || !t.used_extra.is_empty();
            let mut shared_page = false;
            for &pk in &t.used {
                if pk < first || pk >= owned_end {
                    return TexAliasScope::MayAliasBuffer;
                }
                let Some(pg) = p.pages.get(&pk) else {
                    return TexAliasScope::MayAliasBuffer;
                };
                if pg.users == 0 {
                    return TexAliasScope::MayAliasBuffer;
                }
                if pg.users > 1 {
                    shared_page = true;
                }
            }
            for ek in &t.used_extra {
                let Some(pg) = p.extra_pages.get(ek) else {
                    return TexAliasScope::MayAliasBuffer;
                };
                if pg.users == 0 {
                    return TexAliasScope::MayAliasBuffer;
                }
                if pg.users > 1 {
                    shared_page = true;
                }
            }
            if let Some(lv) = &t.levels {
                for (u, ue) in &lv.group_tiles {
                    if !u.is_empty() || !ue.is_empty() {
                        any_tile = true;
                    }
                    for &pk in u {
                        if pk < first || pk >= owned_end {
                            return TexAliasScope::MayAliasBuffer;
                        }
                        let Some(pg) = p.pages.get(&pk) else {
                            return TexAliasScope::MayAliasBuffer;
                        };
                        if pg.users == 0 {
                            return TexAliasScope::MayAliasBuffer;
                        }
                        if pg.users > 1 {
                            shared_page = true;
                        }
                    }
                    for ek in ue {
                        let Some(pg) = p.extra_pages.get(ek) else {
                            return TexAliasScope::MayAliasBuffer;
                        };
                        if pg.users == 0 {
                            return TexAliasScope::MayAliasBuffer;
                        }
                        if pg.users > 1 {
                            shared_page = true;
                        }
                    }
                }
            }
            if !any_tile {
                return TexAliasScope::MayAliasBuffer;
            }
            let span = t
                .console_bytes
                .map_or((t.total as usize).saturating_mul(PAGE), |b| b as usize)
                .max(PAGE);
            found = Some(PagesBackingInfo {
                va: t.va,
                console_bytes: t.console_bytes,
                total: t.total,
                span,
                first,
                owned_end,
                shared_page,
            });
            break;
        }
        found
    };

    if let Some(info) = info {
        let Some(phys_ranges) =
            try_resolve_target_physical_ranges(info.va, info.va, info.console_bytes, info.total)
        else {
            return TexAliasScope::MayAliasBuffer;
        };
        if phys_ranges.as_slice() != [(info.first, info.owned_end)] {
            return TexAliasScope::MayAliasBuffer;
        }

        let canon_span = match super::placements::try_placement_va(backing_res) {
            Some(Some(s)) => Some(s),
            Some(None) if resource != backing_res => match super::placements::try_placement_va(resource) {
                Some(s) => s,
                None => return TexAliasScope::MayAliasBuffer,
            },
            Some(None) => None,
            None => return TexAliasScope::MayAliasBuffer,
        };
        let mut scope = check_span(info.va, info.span, None, false);
        if scope == TexAliasScope::MayAliasBuffer {
            return TexAliasScope::MayAliasBuffer;
        }
        for &(p_va, p_end) in &phys_ranges {
            let p_len = p_end.saturating_sub(p_va);
            if p_va != info.va || p_len != info.span {
                scope = scope.combine(check_span(p_va, p_len, None, false));
                if scope == TexAliasScope::MayAliasBuffer {
                    return TexAliasScope::MayAliasBuffer;
                }
            }
        }
        if let Some((c_va, c_len)) = canon_span {
            if c_va != info.va || c_len > info.span {
                scope = scope.combine(check_span(c_va, c_len.max(info.span), None, false));
                if scope == TexAliasScope::MayAliasBuffer {
                    return TexAliasScope::MayAliasBuffer;
                }
            }
        }
        return if info.shared_page {
            scope.combine(TexAliasScope::TextureOnlyAlias)
        } else {
            scope
        };
    }

    // 3. Committed textures with a tracked console VA range (`COMMITTED_VA_RANGES`), guarded across
    //    `late_release` until `dispose_resource_final` removes them. Untracked (`va == 0`) or
    //    retiring committed textures fail closed to `MayAliasBuffer`.
    match try_lookup_committed_texture_va(resource, backing_res) {
        Some(Some((c_va, c_len, false))) if c_va != 0 && c_len > 0 => {
            check_span(c_va, c_len, None, true)
        }
        _ => TexAliasScope::MayAliasBuffer,
    }
}

/// Conservative, non-blocking check whether canonical texture `resource` is provably unaliased
/// across all distinct PC `ID3D12Resource` backings.
pub(super) fn texture_is_known_unaliased(resource: usize) -> bool {
    matches!(texture_alias_scope(resource), TexAliasScope::Unaliased)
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

#[cfg(test)]
fn forget_resource_backing(resource: usize) {
    forget_committed_texture(resource);
    if let Some(real_res) = forget_deferred(resource) {
        super::small_tex::gone(real_res.as_raw() as usize);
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
            upload_skipped_while_unmapped: false,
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
        target_slack_cap_bytes: 0,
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

#[cfg(test)]
pub(in crate::hle::d3d12x) static DIAG_KEYS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
#[cfg(test)]
pub(in crate::hle::d3d12x) fn diag(key: usize, what: &str) {
    if std::env::var_os("UCL_DIAG").is_none() || !DIAG_KEYS.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
        return;
    }
    let bt = std::backtrace::Backtrace::force_capture().to_string();
    let who: Vec<&str> = bt.lines().map(str::trim).filter(|l| l.contains("ucl::") && !l.contains("diag")).take(9)
        .map(|l| l.rsplit_once("d3d12x::").map_or(l, |x| x.1)).collect();
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    println!("[diag] {:.3} ms {:?} {key:#x}: {what} <- {}", T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1e3, std::thread::current().id(), who.join(" < "));
}

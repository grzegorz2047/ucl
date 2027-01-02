//! Agility SDK `1.621.0` Enhanced Barriers (`ID3D12GraphicsCommandList7::Barrier`) for
//! non-texture global and UCL-private buffer barriers.
//!
//! **CRITICAL D3D12 MIXING INVARIANT:**
//! - This module NEVER emits `D3D12_TEXTURE_BARRIER`. All textures remain 100% on legacy
//!   `ID3D12GraphicsCommandList::ResourceBarrier`, completely eliminating texture layout-mixing
//!   errors.
//! - `D3D12_GLOBAL_BARRIER` carries no resource or layout references and is 100% legal alongside
//!   legacy texture barriers on the same command list.
//! - `D3D12_BUFFER_BARRIER` is used ONLY for UCL-private buffers created in
//!   `D3D12_RESOURCE_STATE_COMMON` that NEVER pass through legacy `ResourceBarrier`.
//!
//! Controlled by `UCL_ENHANCED_BARRIERS`: disabled by default (opt-in via `1`/`true`/`on`)
//! because live RTX 3060 + Agility SDK `1.621.0` testing showed `D3D12_BUFFER_BARRIER` silently
//! missing compute-UAV writebacks / two-pass mesh `records` sync with zero Debug Layer errors;
//! legacy `ResourceBarrier` is both faster and 100% artifact-free by default.

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::OnceLock;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::{LISTS, real};

/// PC vtable slot of `ID3D12GraphicsCommandList7::Barrier`.
pub(super) const PC_BARRIER: usize = 80;

const _: () = assert!(
    std::mem::offset_of!(ID3D12GraphicsCommandList7_Vtbl, Barrier)
        == PC_BARRIER * std::mem::size_of::<usize>()
);

/// Cached native `ID3D12GraphicsCommandList7::Barrier` dispatch state per command list.
/// Never retains an owned COM reference inside `LISTS` (avoiding COM reference cycles).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum NativeBarrierCache {
    /// Not yet probed via `QueryInterface(IID_ID3D12GraphicsCommandList7)`.
    #[default]
    Unprobed,
    /// Probed and unsupported on this list; skip `QueryInterface` on subsequent calls.
    Unsupported,
    /// Same-identity COM interface (`cl7.as_raw() == list`): invoke native slot 80 directly
    /// without per-call `QueryInterface` or hook re-entry, verifying the live vtable pointer to
    /// follow any `Reset()` vtable swap.
    DirectSlot { vtable: usize, barrier_fn: usize },
    /// Distinct COM tearoff (`cl7.as_raw() != list`, e.g. D3D12 debug layer): cast on demand.
    Tearoff,
}

/// Parse `UCL_ENHANCED_BARRIERS` (default OFF; `"1"`, `"true"`, or `"on"` enables).
pub(crate) fn parse_env_enhanced_barriers(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "on")
    )
}

/// Whether `UCL_ENHANCED_BARRIERS` allows Enhanced Barriers (independent of device capability).
pub(crate) fn env_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_env_enhanced_barriers(std::env::var("UCL_ENHANCED_BARRIERS").ok().as_deref());
        if on {
            crate::xlog_info!(
                "D3D12.X: UCL_ENHANCED_BARRIERS=1 – enabling opt-in Enhanced Barriers for global/buffer barriers"
            );
        }
        on
    })
}

#[cfg(test)]
std::thread_local! {
    static TEST_ENHANCED_BARRIERS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_DEVICE_ENHANCED_BARRIERS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_ENHANCED_TP_BUF_BARRIER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_BARRIER_SPY: std::cell::RefCell<Option<Box<dyn FnMut(usize, &[D3D12_BARRIER_GROUP]) -> bool>>> =
        const { std::cell::RefCell::new(None) };
}

/// Parse `UCL_ENHANCED_TP_BUF_BARRIER` (default OFF; `"1"`, `"true"`, or `"on"` re-enables scoped
/// `D3D12_BUFFER_BARRIER` for two-pass `records` barriers for A/B comparison).
pub(crate) fn parse_env_enhanced_tp_buf_barrier(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "on")
    )
}

#[cfg(test)]
pub(crate) struct EnhancedTpBufBarrierGuard(Option<bool>);

#[cfg(test)]
impl Drop for EnhancedTpBufBarrierGuard {
    fn drop(&mut self) {
        TEST_ENHANCED_TP_BUF_BARRIER.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(crate) fn set_enhanced_tp_buf_barrier_for_test(val: Option<bool>) -> EnhancedTpBufBarrierGuard {
    let prev = TEST_ENHANCED_TP_BUF_BARRIER.with(|c| c.replace(val));
    EnhancedTpBufBarrierGuard(prev)
}

/// Whether two-pass `records` barriers under `UCL_ENHANCED_BARRIERS=1` should use scoped
/// `D3D12_BUFFER_BARRIER` instead of `D3D12_GLOBAL_BARRIER` (`UCL_ENHANCED_TP_BUF_BARRIER=1`,
/// default OFF because live RTX 3060 + Agility SDK 1.621.0 testing showed `D3D12_BUFFER_BARRIER`
/// can drop L2 flush/invalidation between Pass-1 compute UAV writes and Pass-2 mesh shader reads).
pub(crate) fn enhanced_tp_buf_barrier_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ENHANCED_TP_BUF_BARRIER.with(|c| c.get()) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_env_enhanced_tp_buf_barrier(
            std::env::var("UCL_ENHANCED_TP_BUF_BARRIER").ok().as_deref(),
        )
    })
}

#[cfg(test)]
pub(crate) struct EnhancedBarriersGuard(Option<bool>);

#[cfg(test)]
impl Drop for EnhancedBarriersGuard {
    fn drop(&mut self) {
        TEST_ENHANCED_BARRIERS.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(crate) fn set_enhanced_barriers_for_test(val: Option<bool>) -> EnhancedBarriersGuard {
    let prev = TEST_ENHANCED_BARRIERS.with(|c| c.replace(val));
    EnhancedBarriersGuard(prev)
}

#[cfg(test)]
pub(crate) struct DeviceEnhancedBarriersGuard(Option<bool>);

#[cfg(test)]
impl Drop for DeviceEnhancedBarriersGuard {
    fn drop(&mut self) {
        TEST_DEVICE_ENHANCED_BARRIERS.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(crate) fn set_device_enhanced_barriers_for_test(
    val: Option<bool>,
) -> DeviceEnhancedBarriersGuard {
    let prev = TEST_DEVICE_ENHANCED_BARRIERS.with(|c| c.replace(val));
    DeviceEnhancedBarriersGuard(prev)
}

/// True when the primary Agility SDK device supports Enhanced Barriers, independent of
/// `UCL_ENHANCED_BARRIERS`.
#[inline]
pub(crate) fn device_supported() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_DEVICE_ENHANCED_BARRIERS.with(|c| c.get()) {
        return v;
    }
    super::super::agility_features::enhanced_barriers_supported()
}

#[cfg(test)]
pub(crate) struct BarrierSpyGuard(Option<Box<dyn FnMut(usize, &[D3D12_BARRIER_GROUP]) -> bool>>);

#[cfg(test)]
impl Drop for BarrierSpyGuard {
    fn drop(&mut self) {
        TEST_BARRIER_SPY.with(|s| *s.borrow_mut() = self.0.take());
    }
}

#[cfg(test)]
pub(crate) fn set_barrier_spy_for_test(
    spy: impl FnMut(usize, &[D3D12_BARRIER_GROUP]) -> bool + 'static,
) -> BarrierSpyGuard {
    let prev = TEST_BARRIER_SPY.with(|s| s.borrow_mut().replace(Box::new(spy)));
    BarrierSpyGuard(prev)
}

/// True when Enhanced Barriers are both allowed by `UCL_ENHANCED_BARRIERS` and supported by the
/// primary Agility SDK device.
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ENHANCED_BARRIERS.with(|c| c.get()) {
        return v;
    }
    env_enabled() && super::super::agility_features::enhanced_barriers_supported()
}

/// Read native `ID3D12GraphicsCommandList7::Barrier` (slot 80) from `list`'s native vtable
/// (`orig_fn` when UCL adopted `list`, otherwise `list`'s own vtable).
#[inline]
unsafe fn native_barrier_slot(list: *mut c_void) -> usize {
    if real::is_adopted(list) {
        real::orig_fn(list, PC_BARRIER)
    } else {
        let vt = *(list as *const *const usize);
        *vt.add(PC_BARRIER)
    }
}

/// Emit `groups` via `ID3D12GraphicsCommandList7::Barrier` on `list`.
///
/// Returns `true` if `Barrier` was invoked, or `false` if Enhanced Barriers are disabled, `list`
/// is null, `groups` is empty, or `list` does not expose `ID3D12GraphicsCommandList7` (callers
/// then fall back cleanly to legacy `ResourceBarrier`).
pub(crate) unsafe fn emit_barrier_groups(list: *mut c_void, groups: &[D3D12_BARRIER_GROUP]) -> bool {
    emit_groups_inner(list, groups, None, enabled())
}

unsafe fn emit_groups_inner(
    list: *mut c_void,
    groups: &[D3D12_BARRIER_GROUP],
    mut chain: Option<&mut SplitChainBarriers<'_>>,
    allow_enhanced: bool,
) -> bool {
    if list.is_null() || groups.is_empty() || !allow_enhanced {
        return false;
    }
    debug_assert!(
        groups.iter().all(|g| g.Type != D3D12_BARRIER_TYPE_TEXTURE),
        "enhanced_barriers must never emit D3D12_TEXTURE_BARRIER"
    );
    #[cfg(test)]
    if let Some(res) = TEST_BARRIER_SPY.with(|s| s.borrow_mut().as_mut().map(|f| f(list as usize, groups))) {
        return res;
    }
    type BarrierFn = unsafe extern "system" fn(*mut c_void, u32, *const D3D12_BARRIER_GROUP);
    let key = list as usize;
    // A chain never crosses a list lifetime or an API recording boundary. Keep
    // the enable check and the spy above even on hits. A vtable swap takes the
    // normal tracked path, including any native slot refresh or QI fallback.
    if let Some(local) = chain.as_deref_mut() {
        debug_assert_eq!(list, local.list.as_raw());
        if let Some((vtable, barrier_fn)) = local.direct {
            if *(list as *const usize) == vtable {
                let f: BarrierFn = std::mem::transmute(barrier_fn);
                f(list, groups.len() as u32, groups.as_ptr());
                return true;
            }
            local.direct = None;
        }
        #[cfg(test)]
        { local.lookups += 1; }
    }
    let tracked = LISTS.with_if_present(key, |s| s.native_barrier_cache);
    if let Some(cached) = tracked {
        match cached {
            NativeBarrierCache::DirectSlot { vtable, barrier_fn } => {
                let cur_vt = *(list as *const usize);
                let fn_ptr = if cur_vt == vtable {
                    barrier_fn
                } else {
                    let refreshed = native_barrier_slot(list);
                    if refreshed != 0 {
                        LISTS.with_if_present(key, |s| {
                            s.native_barrier_cache = NativeBarrierCache::DirectSlot {
                                vtable: cur_vt,
                                barrier_fn: refreshed,
                            };
                        });
                    }
                    refreshed
                };
                if fn_ptr != 0 {
                    if let Some(local) = chain {
                        local.direct = Some((cur_vt, fn_ptr));
                    }
                    let f: BarrierFn = std::mem::transmute(fn_ptr);
                    f(list, groups.len() as u32, groups.as_ptr());
                    return true;
                }
            }
            NativeBarrierCache::Unsupported => return false,
            NativeBarrierCache::Tearoff => {
                let Some(cl) = ID3D12GraphicsCommandList::from_raw_borrowed(&list) else {
                    return false;
                };
                let Ok(cl7) = cl.cast::<ID3D12GraphicsCommandList7>() else {
                    return false;
                };
                cl7.Barrier(groups);
                return true;
            }
            NativeBarrierCache::Unprobed => {}
        }
    }
    let vt = *(list as *const *const usize);
    if vt.is_null() || *vt == 0 {
        return false;
    }
    let Some(cl) = ID3D12GraphicsCommandList::from_raw_borrowed(&list) else {
        return false;
    };
    let Ok(cl7) = cl.cast::<ID3D12GraphicsCommandList7>() else {
        if tracked.is_some() {
            LISTS.with_if_present(key, |s| {
                s.native_barrier_cache = NativeBarrierCache::Unsupported;
            });
        }
        return false;
    };
    if tracked.is_none() {
        // Standalone/unadopted list (tests or internal helpers): invoke directly without
        // inserting a `ListState` entry.
        cl7.Barrier(groups);
        return true;
    }
    let next_cache = if cl7.as_raw() == list {
        let cur_vt = *(list as *const usize);
        let fn_ptr = native_barrier_slot(list);
        if fn_ptr != 0 {
            NativeBarrierCache::DirectSlot { vtable: cur_vt, barrier_fn: fn_ptr }
        } else {
            NativeBarrierCache::Tearoff
        }
    } else {
        NativeBarrierCache::Tearoff
    };
    match next_cache {
        NativeBarrierCache::DirectSlot { vtable, barrier_fn } => {
            if let Some(local) = chain {
                local.direct = Some((vtable, barrier_fn));
            }
            let f: BarrierFn = std::mem::transmute(barrier_fn);
            f(list, groups.len() as u32, groups.as_ptr());
        }
        _ => {
            cl7.Barrier(groups);
        }
    }
    drop(cl7);
    LISTS.with_if_present(key, |s| {
        s.native_barrier_cache = next_cache;
    });
    true
}

/// Full global barrier (`SYNC_ALL -> SYNC_ALL`, `ACCESS_COMMON -> ACCESS_COMMON`),
/// covering all shader, compute, RT, depth/stencil, resolve, stream-output, indirect, and copy work.
#[inline]
pub(crate) const fn full_global_barrier() -> D3D12_GLOBAL_BARRIER {
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    }
}

/// True iff `gb` covers a full global sync (`SYNC_ALL -> SYNC_ALL`), so marking a command list
/// UAV-clean after emitting `gb` cannot cause a later broader barrier to be elided.
#[inline]
pub(crate) fn is_full_global_sync(gb: &D3D12_GLOBAL_BARRIER) -> bool {
    let all = D3D12_BARRIER_SYNC_ALL.0;
    (gb.SyncBefore.0 & all) != 0
        && (gb.SyncAfter.0 & all) != 0
        && gb.AccessBefore == D3D12_BARRIER_ACCESS_COMMON
        && gb.AccessAfter == D3D12_BARRIER_ACCESS_COMMON
}

/// True iff `prev` completely covers `next` (`SyncBefore`, `SyncAfter`, `AccessBefore`,
/// `AccessAfter`) with neither carrying `SYNC_SPLIT`, so emitting `next` immediately after
/// `prev` with zero intervening GPU work is provably redundant.
#[inline]
pub(crate) fn global_barrier_subsumes(
    prev: &D3D12_GLOBAL_BARRIER,
    next: &D3D12_GLOBAL_BARRIER,
) -> bool {
    let split = D3D12_BARRIER_SYNC_SPLIT.0 as u32;
    let any_sync =
        (prev.SyncBefore.0 | prev.SyncAfter.0 | next.SyncBefore.0 | next.SyncAfter.0) as u32;
    if (any_sync & split) != 0 {
        return false;
    }
    if is_full_global_sync(prev) {
        return true;
    }
    let sync_all = D3D12_BARRIER_SYNC_ALL.0 as u32;
    let expand_sync = |mut s: u32| -> u32 {
        if (s & (D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32)) != 0 {
            s |= (D3D12_BARRIER_SYNC_VERTEX_SHADING.0
                | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
                | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                | D3D12_BARRIER_SYNC_RAYTRACING.0
                | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0) as u32;
        }
        if (s & (D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32)) != 0 {
            s |= D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32;
        }
        if (s & (D3D12_BARRIER_SYNC_DRAW.0 as u32)) != 0 {
            s |= (D3D12_BARRIER_SYNC_INDEX_INPUT.0
                | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
                | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
                | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
                | D3D12_BARRIER_SYNC_RENDER_TARGET.0) as u32;
        }
        s
    };
    let sync_covers = |p: i32, n: i32| -> bool {
        let pu = p as u32;
        let nu = n as u32;
        if (pu & sync_all) != 0 {
            return true;
        }
        (nu & sync_all) == 0
            && nu != 0
            && (expand_sync(nu) & !expand_sync(pu)) == 0
    };
    let access_covers = |p: i32, n: i32| -> bool {
        if n == D3D12_BARRIER_ACCESS_NO_ACCESS.0 {
            return true;
        }
        if p == D3D12_BARRIER_ACCESS_COMMON.0 {
            return n == D3D12_BARRIER_ACCESS_COMMON.0;
        }
        if p == D3D12_BARRIER_ACCESS_NO_ACCESS.0 || n == D3D12_BARRIER_ACCESS_COMMON.0 {
            return false;
        }
        ((n as u32) & !(p as u32)) == 0
    };
    sync_covers(prev.SyncBefore.0, next.SyncBefore.0)
        && sync_covers(prev.SyncAfter.0, next.SyncAfter.0)
        && access_covers(prev.AccessBefore.0, next.AccessBefore.0)
        && access_covers(prev.AccessAfter.0, next.AccessAfter.0)
}

/// True iff `gb` covers all queue-appropriate compute+graphics shader, clear-UAV, RT/BVH,
/// indirect, predication, index/vertex input (when `direct`), and copy UMA/UAV scopes so clearing
/// `uma_uav_dirty` after emitting `gb` is sound.
#[inline]
pub(in crate::hle::d3d12x) fn clears_uma_uav_dirty(
    gb: &D3D12_GLOBAL_BARRIER,
    direct: bool,
) -> bool {
    flushes_uma_buffer_scopes(gb, direct)
}

/// True iff `gb` covers full RT/DS/Resolve/StreamOutput synchronization (`SYNC_ALL` + `ACCESS_COMMON`,
/// or `flushes_uma_buffer_scopes` plus all RT/DS/Resolve/Draw syncs and RT/DS/Resolve/SO accesses on
/// `DIRECT`) so clearing `rt_ds_dirty` cannot cause a follow-up RT/DS/Resolve barrier to be elided.
#[inline]
pub(in crate::hle::d3d12x) fn clears_rt_ds_dirty(
    gb: &D3D12_GLOBAL_BARRIER,
    direct: bool,
) -> bool {
    if is_full_global_sync(gb) {
        return true;
    }
    if !direct || !flushes_uma_buffer_scopes(gb, true) {
        return false;
    }
    const RT_DS_SYNC: u32 = (D3D12_BARRIER_SYNC_RENDER_TARGET.0
        | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
        | D3D12_BARRIER_SYNC_RESOLVE.0
        | D3D12_BARRIER_SYNC_DRAW.0) as u32;
    const RT_DS_ACCESS: u32 = (D3D12_BARRIER_ACCESS_RENDER_TARGET.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
        | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
        | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
        | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0) as u32;
    let sb = gb.SyncBefore.0 as u32;
    let sa = gb.SyncAfter.0 as u32;
    let ab = gb.AccessBefore.0 as u32;
    let aa = gb.AccessAfter.0 as u32;
    let sb_ok = (sb & D3D12_BARRIER_SYNC_ALL.0 as u32) != 0 || (sb & RT_DS_SYNC) == RT_DS_SYNC;
    let sa_ok = (sa & D3D12_BARRIER_SYNC_ALL.0 as u32) != 0 || (sa & RT_DS_SYNC) == RT_DS_SYNC;
    let ab_ok = gb.AccessBefore == D3D12_BARRIER_ACCESS_COMMON
        || (ab & RT_DS_ACCESS) == RT_DS_ACCESS;
    let aa_ok = gb.AccessAfter == D3D12_BARRIER_ACCESS_COMMON
        || (aa & RT_DS_ACCESS) == RT_DS_ACCESS;
    sb_ok && sa_ok && ab_ok && aa_ok
}

/// True iff `gb` covers BOTH UMA/UAV and RT/DS/Resolve global synchronization, so clearing both
/// `uma_uav_dirty` and `rt_ds_dirty` after emitting `gb` cannot cause any follow-up `#146` / `#26`
/// barrier to be unsafely elided.
#[cfg(test)]
#[inline]
pub(in crate::hle::d3d12x) fn clears_uav_dirty(gb: &D3D12_GLOBAL_BARRIER, direct: bool) -> bool {
    clears_uma_uav_dirty(gb, direct) && clears_rt_ds_dirty(gb, direct)
}

/// True iff emitting `gb` requires flushing prior RT, depth/stencil, resolve, draw, or full
/// `SYNC_ALL / ACCESS_COMMON` state (so `rt_ds_dirty == true` must block clean-list elision).
#[inline]
pub(in crate::hle::d3d12x) fn global_barrier_requires_rt_ds_sync(
    gb: &D3D12_GLOBAL_BARRIER,
) -> bool {
    if is_full_global_sync(gb)
        || gb.AccessBefore == D3D12_BARRIER_ACCESS_COMMON
        || gb.AccessAfter == D3D12_BARRIER_ACCESS_COMMON
    {
        return true;
    }
    const RT_DS_SYNC: u32 = (D3D12_BARRIER_SYNC_ALL.0
        | D3D12_BARRIER_SYNC_DRAW.0
        | D3D12_BARRIER_SYNC_RENDER_TARGET.0
        | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
        | D3D12_BARRIER_SYNC_RESOLVE.0) as u32;
    const RT_DS_ACCESS: u32 = (D3D12_BARRIER_ACCESS_RENDER_TARGET.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
        | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
        | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
        | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0
        | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0) as u32;
    let sync = (gb.SyncBefore.0 | gb.SyncAfter.0) as u32;
    let access = (gb.AccessBefore.0 | gb.AccessAfter.0) as u32;
    (sync & RT_DS_SYNC) != 0 || (access & RT_DS_ACCESS) != 0
}

/// True iff `gb` globally synchronizes all queue-appropriate shader, clear-UAV, RT/BVH, indirect,
/// predication, index/vertex input (when `direct`), and copy buffer/UMA hazards (RAW, WAW, and
/// WAR).
///
/// Accepts `is_full_global_sync(gb)` as well as UCL's queue-appropriate buffer/UMA fallback global
/// barriers (`slot146_fallback_global_barrier(direct)`, `compute_flush_barrier()` on compute
/// lists, `emit_scaled_args_global_barrier()`), while deliberately rejecting narrower global
/// barriers such as `pre_compute_helper_global_barrier()`, `split_chain_*`,
/// `copy_queue_global_barrier()`, and partial `#146` globals missing `INDEX_INPUT` /
/// `VERTEX_BUFFER` / `INDEX_BUFFER` (on `DIRECT`), `PREDICATION`, `COPY_DEST`, `COPY_SOURCE`,
/// `EXECUTE_INDIRECT`, `COPY`, or `RAYTRACING_ACCELERATION_STRUCTURE_READ/WRITE`.
///
/// Note: because these explicit buffer/UMA barriers omit `RENDER_TARGET`, `DEPTH_STENCIL`,
/// `RESOLVE`, and `STREAM_OUTPUT`, they flush pending direct console-buffer writes
/// (`global_barrier_flushes_direct_buf_writes`) but MUST NOT clear list-wide `uav_dirty`
/// (`clears_uav_dirty` requires `is_full_global_sync`).
#[inline]
pub(in crate::hle::d3d12x) fn flushes_uma_buffer_scopes(
    gb: &D3D12_GLOBAL_BARRIER,
    direct: bool,
) -> bool {
    if is_full_global_sync(gb) {
        return true;
    }
    let sync_all = D3D12_BARRIER_SYNC_ALL.0 as u32;
    let sb = gb.SyncBefore.0 as u32;
    let sa = gb.SyncAfter.0 as u32;
    let ab = gb.AccessBefore.0 as u32;
    let aa = gb.AccessAfter.0 as u32;

    const BASE_SYNC: u32 = (D3D12_BARRIER_SYNC_ALL_SHADING.0
        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
        | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
        | D3D12_BARRIER_SYNC_COPY.0
        | D3D12_BARRIER_SYNC_PREDICATION.0) as u32;
    const DIRECT_SYNC: u32 = BASE_SYNC | (D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32);

    const BASE_ACCESS: u32 = (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
        | D3D12_BARRIER_ACCESS_COPY_DEST.0
        | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
        | D3D12_BARRIER_ACCESS_PREDICATION.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0) as u32;
    const DIRECT_ACCESS: u32 = BASE_ACCESS
        | (D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0) as u32;

    let req_sync = if direct { DIRECT_SYNC } else { BASE_SYNC };
    let req_access = if direct { DIRECT_ACCESS } else { BASE_ACCESS };

    let sb_ok = (sb & sync_all) != 0 || (sb & req_sync) == req_sync;
    let sa_ok = (sa & sync_all) != 0 || (sa & req_sync) == req_sync;
    let ab_ok = gb.AccessBefore == D3D12_BARRIER_ACCESS_COMMON
        || (ab & req_access) == req_access;
    let aa_ok = gb.AccessAfter == D3D12_BARRIER_ACCESS_COMMON
        || (aa & req_access) == req_access;
    sb_ok && sa_ok && ab_ok && aa_ok
}

/// Emit a single `D3D12_GLOBAL_BARRIER` via `ID3D12GraphicsCommandList7::Barrier` and record
/// `enhanced_global` telemetry.
pub(crate) unsafe fn emit_global_barrier(list: *mut c_void, barrier: D3D12_GLOBAL_BARRIER) -> bool {
    emit_global_inner(list, barrier, None)
}

/// Emit a single `D3D12_GLOBAL_BARRIER` via `ID3D12GraphicsCommandList7::Barrier` whenever the
/// device supports Enhanced Barriers (independent of `UCL_ENHANCED_BARRIERS`) and record
/// `enhanced_global` telemetry.
pub(crate) unsafe fn emit_global_barrier_if_supported(
    list: *mut c_void,
    barrier: D3D12_GLOBAL_BARRIER,
) -> bool {
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &barrier },
    };
    if emit_groups_inner(list, std::slice::from_ref(&group), None, device_supported()) {
        super::super::barrier_stats::note_enhanced_global(1);
        true
    } else {
        false
    }
}

unsafe fn emit_global_inner(
    list: *mut c_void, barrier: D3D12_GLOBAL_BARRIER, chain: Option<&mut SplitChainBarriers<'_>>,
) -> bool {
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &barrier },
    };
    if emit_groups_inner(list, std::slice::from_ref(&group), chain, enabled()) {
        super::super::barrier_stats::note_enhanced_global(1);
        true
    } else {
        false
    }
}

/// Emit a single `D3D12_BUFFER_BARRIER` (ONLY for UCL-private `COMMON`-initial buffers that never
/// go through legacy `ResourceBarrier`) and record `enhanced_buf` telemetry.
pub(crate) unsafe fn emit_buffer_barrier(
    list: *mut c_void,
    res: &ID3D12Resource,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) -> bool {
    let barrier = D3D12_BUFFER_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
        pResource: std::mem::transmute_copy(res),
        Offset: 0,
        Size: u64::MAX,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &barrier },
    };
    let ok = emit_barrier_groups(list, std::slice::from_ref(&group));
    // `barrier.pResource` is a non-owning bitwise borrow (`ManuallyDrop`), so no AddRef/Release.
    if ok {
        super::super::barrier_stats::note_enhanced_buf(1);
    }
    ok
}

/// Emit a batch of `D3D12_BUFFER_BARRIER`s in a single `ID3D12GraphicsCommandList7::Barrier` call
/// (ONLY for verified `COMMON`-initial buffers that are not in a non-`COMMON` legacy state) and
/// record `enhanced_buf` telemetry.
pub(crate) type BufferBarrierParams = (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_ACCESS,
);

#[inline]
unsafe fn build_buffer_barrier(res: &ID3D12Resource, params: BufferBarrierParams) -> D3D12_BUFFER_BARRIER {
    D3D12_BUFFER_BARRIER {
        SyncBefore: params.0,
        SyncAfter: params.1,
        AccessBefore: params.2,
        AccessAfter: params.3,
        pResource: std::mem::transmute_copy(res),
        Offset: 0,
        Size: u64::MAX,
    }
}

pub(crate) unsafe fn emit_buffer_barriers(
    list: *mut c_void,
    specs: &[(&ID3D12Resource, BufferBarrierParams)],
) -> bool {
    if specs.is_empty() || list.is_null() || !enabled() {
        return false;
    }
    const INLINE_BUFS: usize = 8;
    let ok = if specs.len() <= INLINE_BUFS {
        let mut buf: [std::mem::MaybeUninit<D3D12_BUFFER_BARRIER>; INLINE_BUFS] =
            [const { std::mem::MaybeUninit::uninit() }; INLINE_BUFS];
        for (i, &(res, params)) in specs.iter().enumerate() {
            buf[i].write(build_buffer_barrier(res, params));
        }
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: specs.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buf.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
            },
        };
        emit_barrier_groups(list, std::slice::from_ref(&group))
    } else {
        let barriers: Vec<D3D12_BUFFER_BARRIER> = specs
            .iter()
            .map(|&(res, params)| build_buffer_barrier(res, params))
            .collect();
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: barriers.as_ptr() },
        };
        emit_barrier_groups(list, std::slice::from_ref(&group))
    };
    if ok {
        super::super::barrier_stats::note_enhanced_buf(specs.len() as u64);
    }
    ok
}

/// Emit `specs` (`D3D12_BUFFER_BARRIER`s) and one `D3D12_GLOBAL_BARRIER` in a single
/// `ID3D12GraphicsCommandList7::Barrier` call, recording `enhanced_buf` and `enhanced_global`
/// telemetry. If `specs` is empty, emits only the global barrier.
pub(crate) unsafe fn emit_buffers_and_global_barrier(
    list: *mut c_void,
    specs: &[(&ID3D12Resource, BufferBarrierParams)],
    global: D3D12_GLOBAL_BARRIER,
) -> bool {
    if specs.is_empty() {
        return emit_global_barrier(list, global);
    }
    if list.is_null() || !enabled() {
        return false;
    }
    const INLINE_BUFS: usize = 8;
    let ok = if specs.len() <= INLINE_BUFS {
        let mut buf: [std::mem::MaybeUninit<D3D12_BUFFER_BARRIER>; INLINE_BUFS] =
            [const { std::mem::MaybeUninit::uninit() }; INLINE_BUFS];
        for (i, &(res, params)) in specs.iter().enumerate() {
            buf[i].write(build_buffer_barrier(res, params));
        }
        let groups = [
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: specs.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: buf.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
                },
            },
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
            },
        ];
        emit_barrier_groups(list, &groups)
    } else {
        let barriers: Vec<D3D12_BUFFER_BARRIER> = specs
            .iter()
            .map(|&(res, params)| build_buffer_barrier(res, params))
            .collect();
        let groups = [
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: barriers.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: barriers.as_ptr() },
            },
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
            },
        ];
        emit_barrier_groups(list, &groups)
    };
    if ok {
        super::super::barrier_stats::note_enhanced_buf(specs.len() as u64);
        super::super::barrier_stats::note_enhanced_global(1);
    }
    ok
}

/// Safely verify that `res` is a `D3D12_RESOURCE_DIMENSION_BUFFER` without crashing on minimal
/// mock vtables where `ID3D12Resource::GetDesc` (slot 10) is null.
const PC_RESOURCE_GET_DESC: usize = 10;
const _: () = assert!(
    std::mem::offset_of!(ID3D12Resource_Vtbl, GetDesc)
        == PC_RESOURCE_GET_DESC * std::mem::size_of::<usize>()
);

/// Verified `D3D12_RESOURCE_DIMENSION_BUFFER` that also carries
/// `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` (required whenever a `D3D12_BUFFER_BARRIER`
/// includes `D3D12_BARRIER_ACCESS_UNORDERED_ACCESS`).
#[inline]
pub(crate) unsafe fn is_verified_uav_buffer_resource(res: &ID3D12Resource) -> bool {
    let raw = res.as_raw();
    if raw.is_null() {
        return false;
    }
    let vt = *(raw as *const *const usize);
    if vt.is_null() || *vt.add(PC_RESOURCE_GET_DESC) == 0 {
        return false;
    }
    let d = res.GetDesc();
    d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        && (d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) != 0
}

/// Readability-safe single-`GetDesc()` check that a raw COM pointer `raw` points to a readable
/// `D3D12_RESOURCE_DIMENSION_BUFFER` with a non-null `GetDesc` vtable slot, returning its
/// `D3D12_RESOURCE_FLAGS` (safe on synthetic test addresses or raw resource pointers read from
/// console `#146` barrier structs).
#[inline]
pub(crate) unsafe fn read_verified_buffer_flags(raw: usize) -> Option<D3D12_RESOURCE_FLAGS> {
    if raw == 0 || !crate::gpu::shader::readable(raw, std::mem::size_of::<usize>()) {
        return None;
    }
    let vt = *(raw as *const *const usize);
    let vt_bytes = (PC_RESOURCE_GET_DESC + 1) * std::mem::size_of::<usize>();
    if vt.is_null() || !crate::gpu::shader::readable(vt as usize, vt_bytes) {
        return None;
    }
    if *vt.add(PC_RESOURCE_GET_DESC) == 0 {
        return None;
    }
    let p = raw as *mut c_void;
    let desc = ID3D12Resource::from_raw_borrowed(&p)?.GetDesc();
    (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER).then_some(desc.Flags)
}

/// Single-`GetDesc()` buffer verification for a live UCL-adopted `ID3D12Resource*` (skips
/// `K32QueryWorkingSetEx` syscalls because adoption already verified the object and vtable).
#[inline]
pub(crate) unsafe fn read_adopted_buffer_flags(raw: usize) -> Option<D3D12_RESOURCE_FLAGS> {
    if raw == 0 {
        return None;
    }
    let vt = *(raw as *const *const usize);
    if vt.is_null() || *vt.add(PC_RESOURCE_GET_DESC) == 0 {
        return None;
    }
    let p = raw as *mut c_void;
    let desc = ID3D12Resource::from_raw_borrowed(&p)?.GetDesc();
    (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER).then_some(desc.Flags)
}

/// Readability-safe check that `raw` points to a readable `ALLOW_UNORDERED_ACCESS` buffer.
#[inline]
pub(crate) unsafe fn is_readable_verified_uav_buffer_raw(raw: usize) -> bool {
    read_verified_buffer_flags(raw)
        .is_some_and(|flags| (flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) != 0)
}

/// Global barrier replacing `D3D12_BUFFER_BARRIER` on two-pass `records` buffers when
/// `UCL_ENHANCED_BARRIERS=1` and `UCL_ENHANCED_TP_BUF_BARRIER` is unset: `SYNC_ALL -> SYNC_ALL`,
/// `ACCESS_COMMON -> ACCESS_COMMON` (`full_global_barrier()`), ensuring solid L2 flush and
/// invalidation between Pass-1 compute UAV writes and Pass-2 MS/shading reads while staying 100%
/// in the enhanced barrier model.
#[inline]
pub(crate) const fn two_pass_records_global_barrier() -> D3D12_GLOBAL_BARRIER {
    full_global_barrier()
}

/// Conservative `D3D12_BUFFER_BARRIER` sync/access parameters for two-pass `records` after Pass 1
/// (compute shader UAV write) and before Pass 2 (`ms_6_6` / passthrough shading read).
/// Uses `ALL_SHADING` and `UNORDERED_ACCESS | SHADER_RESOURCE` on `DIRECT` so Mesh/Vertex/
/// Geometry/Pixel stages and UAV/SRV caches are all covered when opt-in `UCL_ENHANCED_BARRIERS=1`.
#[inline]
pub(crate) const fn two_pass_records_compute_to_mesh(direct: bool) -> BufferBarrierParams {
    const ACCESS_AFTER: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
    );
    if direct {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_ALL_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            ACCESS_AFTER,
        )
    } else {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            ACCESS_AFTER,
        )
    }
}

/// Conservative `D3D12_BUFFER_BARRIER` sync/access parameters for two-pass `records` after Pass 2
/// (`ms_6_6` / passthrough shading read) and before the next Pass 1 (compute shader UAV overwrite).
#[inline]
pub(crate) const fn two_pass_records_mesh_to_compute(direct: bool) -> BufferBarrierParams {
    const ACCESS_BEFORE: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
    );
    if direct {
        (
            D3D12_BARRIER_SYNC_ALL_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            ACCESS_BEFORE,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        )
    } else {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            ACCESS_BEFORE,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        )
    }
}

/// Conservative `D3D12_BUFFER_BARRIER` sync/access parameters for two-pass `records` in
/// `Records::Halves` when a single barrier simultaneously retires Pass 1 compute (on one half)
/// AND an earlier still-open Pass 2 mesh pass (on the other half).
#[inline]
pub(crate) const fn two_pass_records_halves_barrier(direct: bool) -> BufferBarrierParams {
    const ACCESS: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
    );
    if direct {
        const SYNC: D3D12_BARRIER_SYNC = D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_ALL_SHADING.0,
        );
        (SYNC, SYNC, ACCESS, ACCESS)
    } else {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            ACCESS,
            ACCESS,
        )
    }
}

/// Full queue-legal scoped buffer barrier parameters for a verified `COMMON` UAV buffer
/// (including shared UMA window buffers passed through `#146`, `#26`, `flush_cache_range_x`,
/// `probe_scaled_args_barriers`, or general two-pass `emit_uav_barrier(Some(buf))`): uses
/// **explicit** non-zero queue-legal buffer sync and access bitmasks (covering UAV, SRV, CBV,
/// VB/IB on `DIRECT`, `INDIRECT_ARGUMENT`, `COPY_DEST`, `COPY_SOURCE`, `PREDICATION`,
/// `BUILD_RT_AS`, and `EMIT_RT_POSTBUILD` without `RAYTRACING_ACCELERATION_STRUCTURE_READ/WRITE`,
/// which D3D12 forbids on non-AS `D3D12_BUFFER_BARRIER` resources).
///
/// Deliberately avoids `D3D12_BARRIER_ACCESS_COMMON` (`0`) in `D3D12_BUFFER_BARRIER`: live
/// NVIDIA RTX 3060 + Agility SDK 1.621.0 testing proved `D3D12_BUFFER_BARRIER(SYNC_ALL, SYNC_ALL,
/// ACCESS_COMMON, ACCESS_COMMON)` can fail to flush compute UAV writes before `CopyBufferRegion`
/// (`COPY_SOURCE`) while emitting zero Debug Layer diagnostics.
#[inline]
pub(crate) const fn two_pass_uav_buffer_params(direct: bool) -> BufferBarrierParams {
    if direct {
        const SYNC: D3D12_BARRIER_SYNC = D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_ALL_SHADING.0
                | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
                | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
                | D3D12_BARRIER_SYNC_INDEX_INPUT.0
                | D3D12_BARRIER_SYNC_COPY.0
                | D3D12_BARRIER_SYNC_PREDICATION.0,
        );
        const ACCESS: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
                | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
                | D3D12_BARRIER_ACCESS_COPY_DEST.0
                | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
                | D3D12_BARRIER_ACCESS_PREDICATION.0,
        );
        (SYNC, SYNC, ACCESS, ACCESS)
    } else {
        const SYNC: D3D12_BARRIER_SYNC = D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                | D3D12_BARRIER_SYNC_ALL_SHADING.0
                | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
                | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
                | D3D12_BARRIER_SYNC_COPY.0
                | D3D12_BARRIER_SYNC_PREDICATION.0,
        );
        const ACCESS: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
                | D3D12_BARRIER_ACCESS_COPY_DEST.0
                | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
                | D3D12_BARRIER_ACCESS_PREDICATION.0,
        );
        (SYNC, SYNC, ACCESS, ACCESS)
    }
}

/// Scoped `D3D12_BUFFER_BARRIER` parameters for `indirect_guard`'s pre-helper barrier on an
/// unaliased verified UMA window buffer: covers EVERY sync/access bit of
/// [`pre_compute_helper_global_barrier`] (`ALL_SHADING | EMIT_RT_POSTBUILD | CLEAR_UAV | COPY ->
/// COMPUTE_SHADING`, `UNORDERED_ACCESS | COPY_DEST -> UNORDERED_ACCESS | SHADER_RESOURCE`).
#[inline]
pub(crate) const fn pre_indirect_buffer_params(direct: bool) -> BufferBarrierParams {
    // `D3D12_BUFFER_BARRIER` on non-AS UMA window buffers cannot carry
    // `RAYTRACING_ACCELERATION_STRUCTURE_WRITE` (D3D12 Debug Layer rejects it on resources without
    // `D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE`); keep RT-AS sync on the global
    // `pre_compute_helper_global_barrier()` path only.
    let sb = if direct {
        D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_ALL_SHADING.0
                | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
                | D3D12_BARRIER_SYNC_COPY.0,
        )
    } else {
        D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                | D3D12_BARRIER_SYNC_ALL_SHADING.0
                | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
                | D3D12_BARRIER_SYNC_COPY.0,
        )
    };
    (
        sb,
        D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                | D3D12_BARRIER_SYNC_ALL_SHADING.0
                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0,
        ),
        D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0,
        ),
        D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0,
        ),
    )
}

/// Map a UCL-private two-pass argument-scratch buffer state transition (`before -> after`) to
/// exact `D3D12_BUFFER_BARRIER` parameters:
/// - `Some(params)`: exact `D3D12_BUFFER_BARRIER` sync/access pair (`COMPUTE_SHADING |
///   EXECUTE_INDIRECT -> COMPUTE_SHADING` for `COMMON -> UAV` so reusing a previously-accessed
///   scratch buffer on the same list stays 100% valid under D3D12 Debug Layer, or
///   `COMPUTE_SHADING <-> EXECUTE_INDIRECT`).
/// - `None`: unsupported or `COPY_*` state pair; caller must fail closed to legacy `ResourceBarrier`.
#[inline]
pub(crate) const fn two_pass_scratch_transition_params(
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> Option<BufferBarrierParams> {
    match (before, after) {
        (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) => Some((
            D3D12_BARRIER_SYNC(
                D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0,
            ),
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS(
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0,
            ),
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        )),
        (D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) => {
            Some((
                D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            ))
        }
        (D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT) => {
            Some((
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            ))
        }
        (D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON) => Some((
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0),
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            D3D12_BARRIER_ACCESS(
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
            ),
        )),
        _ => None,
    }
}

/// Emit one `D3D12_BUFFER_BARRIER` and one `D3D12_GLOBAL_BARRIER` in a single
/// `ID3D12GraphicsCommandList7::Barrier` call (used by `indirect_clamp::pass`).
pub(crate) unsafe fn emit_buffer_and_global_barrier(
    list: *mut c_void,
    res: &ID3D12Resource,
    buf_sync_before: D3D12_BARRIER_SYNC,
    buf_sync_after: D3D12_BARRIER_SYNC,
    buf_access_before: D3D12_BARRIER_ACCESS,
    buf_access_after: D3D12_BARRIER_ACCESS,
    global: D3D12_GLOBAL_BARRIER,
) -> bool {
    let params = (buf_sync_before, buf_sync_after, buf_access_before, buf_access_after);
    emit_buffers_and_global_barrier(list, &[(res, params)], global)
}

// ---------------------------------------------------------------------------
// Pre-built enhanced global barriers for UCL hot sites
// ---------------------------------------------------------------------------

/// Split-chain inter-piece compute UAV barrier: replaces `UAV(NULL)` between consecutive pieces
/// in `record_dispatch_chain_slabs`, `record_dispatch_chain_indirect`, and
/// `record_dispatch_chain_indirect_r1`.
#[inline]
pub(crate) const fn split_chain_inter_piece_barrier() -> D3D12_GLOBAL_BARRIER {
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
        ),
    }
}

/// Split-chain trailing barrier after the final piece: drains compute UAV writes for any
/// subsequent compute, shading, BVH build, indirect-argument, copy, or (on DIRECT lists)
/// vertex/index input consumer.
#[inline]
pub(crate) const fn split_chain_trailing_barrier(direct: bool) -> D3D12_GLOBAL_BARRIER {
    if direct {
        D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC(
                D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                    | D3D12_BARRIER_SYNC_ALL_SHADING.0
                    | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
                    | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
                    | D3D12_BARRIER_SYNC_INDEX_INPUT.0
                    | D3D12_BARRIER_SYNC_COPY.0,
            ),
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS(
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                    | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
                    | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
                    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
                    | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
            ),
        }
    } else {
        D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC(
                D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                    | D3D12_BARRIER_SYNC_ALL_SHADING.0
                    | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
                    | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
                    | D3D12_BARRIER_SYNC_COPY.0,
            ),
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS(
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
                    | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
            ),
        }
    }
}

/// Leading barrier before the indirect slicer / indirect guard / clamp compute dispatch reads
/// prior UAV, ClearUAV, RT-AS build/copy/postbuild-info, or copy writes from UMA windows or title
/// buffers. Covers `ALL_SHADING | EXECUTE_INDIRECT` on `After` (100% legal on both DIRECT and
/// COMPUTE lists) so subsequent guarded `ExecuteIndirect` draws/dispatches stay synchronized too.
#[inline]
pub(crate) const fn pre_compute_helper_global_barrier() -> D3D12_GLOBAL_BARRIER {
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_ALL_SHADING.0
                | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
                | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0
                | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
                | D3D12_BARRIER_SYNC_COPY.0,
        ),
        SyncAfter: D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                | D3D12_BARRIER_SYNC_ALL_SHADING.0
                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0,
        ),
        AccessBefore: D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                | D3D12_BARRIER_ACCESS_COPY_DEST.0
                | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0,
        ),
        AccessAfter: D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0,
        ),
    }
}

/// Global copy-only barrier legal on `D3D12_COMMAND_LIST_TYPE_COPY` lists (zero compute,
/// shading, indirect, or raytracing bits).
#[inline]
pub(crate) const fn copy_queue_global_barrier() -> D3D12_GLOBAL_BARRIER {
    const ACCESS: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
        D3D12_BARRIER_ACCESS_COPY_DEST.0 | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
    );
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COPY,
        SyncAfter: D3D12_BARRIER_SYNC_COPY,
        AccessBefore: ACCESS,
        AccessAfter: ACCESS,
    }
}

/// Compute-queue `FlushGpuCacheRangeX` / `FlushShaderCacheRangeX` / `FlushPipelineX` barrier
/// (also used as the compute-queue `#146`, legacy `#26`, and scaled-args fallback global barrier).
///
/// Covers both write-to-read / write-to-write and read-to-write (WAR) hazards across compute
/// shading, raytracing/BVH builds & copies, `ClearUnorderedAccessView`, `ExecuteIndirect`,
/// `Copy*`, and `Predication` on `COMMON` / UMA buffers without any direct-only bits.
#[inline]
pub(crate) const fn compute_flush_barrier() -> D3D12_GLOBAL_BARRIER {
    const SYNC: D3D12_BARRIER_SYNC = D3D12_BARRIER_SYNC(
        D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
            | D3D12_BARRIER_SYNC_ALL_SHADING.0
            | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
            | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0
            | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
            | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
            | D3D12_BARRIER_SYNC_COPY.0
            | D3D12_BARRIER_SYNC_PREDICATION.0,
    );
    const ACCESS: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
            | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
            | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
            | D3D12_BARRIER_ACCESS_COPY_DEST.0
            | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
            | D3D12_BARRIER_ACCESS_PREDICATION.0
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0,
    );
    D3D12_GLOBAL_BARRIER {
        SyncBefore: SYNC,
        SyncAfter: SYNC,
        AccessBefore: ACCESS,
        AccessAfter: ACCESS,
    }
}

/// Narrow texture-only global barrier for `TexAliasScope::TextureOnlyAlias` (textures sharing
/// physical pages/heaps strictly with other textures and ZERO overlapping console buffers,
/// mirrors, or physical-page aliasing).
///
/// D3D12 Enhanced Barriers forbid combining layout-exclusive texture accesses (`RENDER_TARGET`,
/// `DEPTH_STENCIL_*`, `RESOLVE_*`) with `UNORDERED_ACCESS`/`SHADER_RESOURCE`/`COPY_*` inside a
/// `D3D12_GLOBAL_BARRIER` (those layout transitions are expressed by the title's legacy
/// `D3D12_RESOURCE_BARRIER_TYPE_TRANSITION` emitted alongside this barrier). This preset mirrors
/// `slot146_fallback_global_barrier`'s proven layout-compatible texture UAV/SRV/COPY coverage
/// while omitting non-texture UMA buffer stages (`INDEX_INPUT`, `VERTEX_BUFFER`, `INDEX_BUFFER`,
/// `CONSTANT_BUFFER`, `EXECUTE_INDIRECT`, `INDIRECT_ARGUMENT`, `PREDICATION`, and
/// `RAYTRACING_ACCELERATION_STRUCTURE`).
#[inline]
pub(crate) const fn texture_only_alias_global_barrier(direct: bool) -> D3D12_GLOBAL_BARRIER {
    const ACCESS: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
            | D3D12_BARRIER_ACCESS_COPY_DEST.0
            | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
    );
    let sync = if direct {
        D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_ALL_SHADING.0
                | D3D12_BARRIER_SYNC_COPY.0
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0,
        )
    } else {
        D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                | D3D12_BARRIER_SYNC_COPY.0
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0,
        )
    };
    D3D12_GLOBAL_BARRIER {
        SyncBefore: sync,
        SyncAfter: sync,
        AccessBefore: ACCESS,
        AccessAfter: ACCESS,
    }
}

/// Union two global barriers conservatively.
///
/// D3D12 Enhanced Barriers forbid OR'ing `D3D12_BARRIER_SYNC_ALL` with other sync bits, forbid
/// asymmetric `AccessBefore == COMMON && AccessAfter != COMMON` (or vice versa), and forbid
/// mixing layout-exclusive texture accesses (`RENDER_TARGET`, `DEPTH_STENCIL_*`, `RESOLVE_*`)
/// with other access bits inside a `D3D12_GLOBAL_BARRIER`. Any such merge collapses/promotes
/// cleanly to `full_global_barrier()`.
#[inline]
pub(crate) const fn merge_global_barriers(
    a: D3D12_GLOBAL_BARRIER,
    b: D3D12_GLOBAL_BARRIER,
) -> D3D12_GLOBAL_BARRIER {
    const LAYOUT_EXCLUSIVE_ACCESS: u32 = (D3D12_BARRIER_ACCESS_RENDER_TARGET.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
        | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
        | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0) as u32;
    const fn merge_sync(x: D3D12_BARRIER_SYNC, y: D3D12_BARRIER_SYNC) -> D3D12_BARRIER_SYNC {
        let u = (x.0 | y.0) as u32;
        if (u & (D3D12_BARRIER_SYNC_ALL.0 as u32)) != 0 {
            D3D12_BARRIER_SYNC_ALL
        } else {
            D3D12_BARRIER_SYNC(u as i32)
        }
    }
    const fn merge_access(x: D3D12_BARRIER_ACCESS, y: D3D12_BARRIER_ACCESS) -> D3D12_BARRIER_ACCESS {
        if x.0 == D3D12_BARRIER_ACCESS_COMMON.0 || y.0 == D3D12_BARRIER_ACCESS_COMMON.0 {
            D3D12_BARRIER_ACCESS_COMMON
        } else if x.0 == D3D12_BARRIER_ACCESS_NO_ACCESS.0 {
            y
        } else if y.0 == D3D12_BARRIER_ACCESS_NO_ACCESS.0 {
            x
        } else {
            D3D12_BARRIER_ACCESS(x.0 | y.0)
        }
    }
    let split = D3D12_BARRIER_SYNC_SPLIT.0 as u32;
    let any_sync = (a.SyncBefore.0 | a.SyncAfter.0 | b.SyncBefore.0 | b.SyncAfter.0) as u32;
    if (any_sync & split) != 0 {
        return full_global_barrier();
    }
    let ab = merge_access(a.AccessBefore, b.AccessBefore);
    let aa = merge_access(a.AccessAfter, b.AccessAfter);
    if ab.0 == D3D12_BARRIER_ACCESS_COMMON.0 || aa.0 == D3D12_BARRIER_ACCESS_COMMON.0 {
        return full_global_barrier();
    }
    const fn has_mixed_layout_access(a: u32) -> bool {
        let excl = a & LAYOUT_EXCLUSIVE_ACCESS;
        excl != 0 && (a != excl || !excl.is_power_of_two())
    }
    let ab_u = ab.0 as u32;
    let aa_u = aa.0 as u32;
    if has_mixed_layout_access(ab_u)
        || has_mixed_layout_access(aa_u)
        || (((ab_u | aa_u) & LAYOUT_EXCLUSIVE_ACCESS) != 0 && ab_u != aa_u)
    {
        return full_global_barrier();
    }
    D3D12_GLOBAL_BARRIER {
        SyncBefore: merge_sync(a.SyncBefore, b.SyncBefore),
        SyncAfter: merge_sync(a.SyncAfter, b.SyncAfter),
        AccessBefore: ab,
        AccessAfter: aa,
    }
}

/// Conservative fallback global barrier replacing legacy `UAV(NULL)` for `#146`, legacy `#26`,
/// and two-pass / scaled-args calls.
///
/// Covers RAW, WAW, and WAR hazards across all shading stages (including raytracing via
/// `ALL_SHADING`), BVH acceleration-structure builds/copies/postbuild-info,
/// `ClearUnorderedAccessView`, `ExecuteIndirect`, `IndexInput` (on `DIRECT`), `Copy*` (both
/// `COPY_SOURCE` and `COPY_DEST`), and `Predication`.
#[inline]
pub(crate) const fn slot146_fallback_global_barrier(direct: bool) -> D3D12_GLOBAL_BARRIER {
    if direct {
        const SYNC: D3D12_BARRIER_SYNC = D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_ALL_SHADING.0
                | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
                | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0
                | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
                | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
                | D3D12_BARRIER_SYNC_INDEX_INPUT.0
                | D3D12_BARRIER_SYNC_COPY.0
                | D3D12_BARRIER_SYNC_PREDICATION.0,
        );
        const ACCESS: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
                | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
                | D3D12_BARRIER_ACCESS_COPY_DEST.0
                | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
                | D3D12_BARRIER_ACCESS_PREDICATION.0
                | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
                | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0,
        );
        D3D12_GLOBAL_BARRIER {
            SyncBefore: SYNC,
            SyncAfter: SYNC,
            AccessBefore: ACCESS,
            AccessAfter: ACCESS,
        }
    } else {
        compute_flush_barrier()
    }
}

/// Choose the `#146` `D3D12_GLOBAL_BARRIER` for a plan that needs global synchronization.
/// When the plan also carries a texture UAV transition, castable reconciliation UAV flush, or
/// aliased same-state UAV fallback (`need_texture_uav_sync`), widens `SyncBefore`/`SyncAfter` to
/// cover `ALL_SHADING | CLEAR_UNORDERED_ACCESS_VIEW` (and ensures `SHADER_RESOURCE` visibility on
/// non-`COMMON` access sides) and fails closed to full global sync if either access side does not
/// already cover `UNORDERED_ACCESS` (e.g. a `COPY`-only buffer group).
pub(crate) fn slot146_global_for_plan(
    enhanced_global: Option<D3D12_GLOBAL_BARRIER>,
    need_texture_uav_sync: bool,
    direct: bool,
) -> D3D12_GLOBAL_BARRIER {
    let Some(gb) = enhanced_global else {
        return slot146_fallback_global_barrier(direct);
    };
    if !need_texture_uav_sync || is_full_global_sync(&gb) {
        return gb;
    }
    let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0;
    let covers_before = gb.AccessBefore == D3D12_BARRIER_ACCESS_COMMON
        || (gb.AccessBefore.0 & uav) != 0;
    let covers_after = gb.AccessAfter == D3D12_BARRIER_ACCESS_COMMON
        || (gb.AccessAfter.0 & uav) != 0;
    if covers_before && covers_after {
        let sync_all = D3D12_BARRIER_SYNC_ALL.0 as u32;
        let uav_sync = (D3D12_BARRIER_SYNC_ALL_SHADING.0
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0) as u32;
        let sb = if (gb.SyncBefore.0 as u32 & sync_all) != 0 {
            gb.SyncBefore
        } else {
            D3D12_BARRIER_SYNC((gb.SyncBefore.0 as u32 | uav_sync) as i32)
        };
        let sa = if (gb.SyncAfter.0 as u32 & sync_all) != 0 {
            gb.SyncAfter
        } else {
            D3D12_BARRIER_SYNC((gb.SyncAfter.0 as u32 | uav_sync) as i32)
        };
        let ab = if gb.AccessBefore == D3D12_BARRIER_ACCESS_COMMON {
            gb.AccessBefore
        } else {
            D3D12_BARRIER_ACCESS(gb.AccessBefore.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0)
        };
        let aa = if gb.AccessAfter == D3D12_BARRIER_ACCESS_COMMON {
            gb.AccessAfter
        } else {
            D3D12_BARRIER_ACCESS(gb.AccessAfter.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0)
        };
        if ab == D3D12_BARRIER_ACCESS_COMMON || aa == D3D12_BARRIER_ACCESS_COMMON {
            return D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            };
        }
        return D3D12_GLOBAL_BARRIER {
            SyncBefore: sb,
            SyncAfter: sa,
            AccessBefore: ab,
            AccessAfter: aa,
        };
    }
    // Fail closed to full global sync if combining disjoint non-UAV global/buffer sync with a
    // texture UAV transition or aliased same-state UAV fallback.
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    }
}

/// Per-recording fast path. Only an already validated same-identity CL7 slot is
/// reusable. Never retain a list in TLS, across recordings or through Reset.
pub(crate) struct SplitChainBarriers<'a> {
    list: &'a ID3D12GraphicsCommandList,
    direct: Option<(usize, usize)>,
    #[cfg(test)]
    lookups: usize,
}

impl<'a> SplitChainBarriers<'a> {
    #[inline]
    pub(crate) fn new(list: &'a ID3D12GraphicsCommandList) -> Self {
        Self {
            list,
            direct: None,
            #[cfg(test)]
            lookups: 0,
        }
    }

    /// The caller records a single uninterrupted split chain on this list.
    #[inline]
    pub(crate) unsafe fn emit(&mut self) -> bool {
        emit_global_inner(self.list.as_raw(), split_chain_inter_piece_barrier(), Some(self))
    }
}

#[cfg(all(test, feature = "t-d3d12x-real"))]
/// Emit split-chain inter-piece `D3D12_GLOBAL_BARRIER`; returns `false` to fall back to `UAV(NULL)`.
#[inline]
pub(crate) unsafe fn emit_split_chain_inter_piece(list: &ID3D12GraphicsCommandList) -> bool {
    emit_global_barrier(list.as_raw(), split_chain_inter_piece_barrier())
}

/// Safely determine whether `list` is a `DIRECT` command list without calling `GetType()` on
/// minimal mock vtables where slot 8 is null.
#[inline]
pub(crate) unsafe fn is_direct_list(list: &ID3D12GraphicsCommandList) -> bool {
    let raw = list.as_raw();
    if let Some(ty) = super::tracked_list_type(raw) {
        ty == D3D12_COMMAND_LIST_TYPE_DIRECT
    } else {
        let vt = *(raw as *const *const usize);
        if vt.is_null() || *vt.add(8) == 0 {
            true
        } else {
            list.GetType() == D3D12_COMMAND_LIST_TYPE_DIRECT
        }
    }
}

/// Emit split-chain trailing `D3D12_GLOBAL_BARRIER`; returns `false` to fall back to `UAV(NULL)`.
#[inline]
pub(crate) unsafe fn emit_split_chain_trailing(list: &ID3D12GraphicsCommandList) -> bool {
    if !enabled() {
        return false;
    }
    let direct = is_direct_list(list);
    emit_global_barrier(list.as_raw(), split_chain_trailing_barrier(direct))
}

/// Emit a global `D3D12_GLOBAL_BARRIER` replacing legacy `UAV(NULL)` for two-pass / scaled-args
/// barriers (`Cmd::Barriers { all: true }`, `emit_uav_barrier(None)`, and
/// `emit_uav_and_transition(None, ...)`).
///
/// Covers `ALL_SHADING | CLEAR_UAV | COPY -> ALL_SHADING | CLEAR_UAV | EXECUTE_INDIRECT |
/// INDEX_INPUT | COPY` (`UAV | COPY_DEST -> UAV | SRV | CBV | INDIRECT_ARGUMENT | VERTEX_BUFFER |
/// INDEX_BUFFER | COPY_SOURCE`) on `DIRECT` lists and the compute-legal equivalent on `COMPUTE`
/// lists. Returns `false` if Enhanced Barriers are disabled or unsupported so callers fall back
/// cleanly to legacy `ResourceBarrier(UAV(NULL))`.
#[inline]
pub(crate) unsafe fn emit_scaled_args_global_barrier(list: &ID3D12GraphicsCommandList) -> bool {
    if !enabled() {
        return false;
    }
    let direct = is_direct_list(list);
    emit_global_barrier(list.as_raw(), slot146_fallback_global_barrier(direct))
}

/// Emit split-chain pre-slicer `D3D12_GLOBAL_BARRIER`; returns `false` to fall back to `UAV(NULL)`.
#[inline]
pub(crate) unsafe fn emit_split_chain_pre_slicer(list: &ID3D12GraphicsCommandList) -> bool {
    emit_global_barrier(list.as_raw(), pre_compute_helper_global_barrier())
}

/// Emit compute-only `flush_barrier` `D3D12_GLOBAL_BARRIER`; returns `false` to fall back to `UAV(NULL)`.
#[inline]
pub(crate) unsafe fn emit_compute_flush_barrier(list: *mut c_void) -> bool {
    emit_global_barrier(list, compute_flush_barrier())
}

/// Emit pre-indirect-guard / pre-clamp `D3D12_GLOBAL_BARRIER`; returns `false` to fall back to `UAV(NULL)`.
#[inline]
pub(crate) unsafe fn emit_pre_indirect_helper_barrier(list: *mut c_void) -> bool {
    emit_global_barrier(list, pre_compute_helper_global_barrier())
}

// ---------------------------------------------------------------------------
// Console #146 GLOBAL / BUFFER -> PC D3D12_GLOBAL_BARRIER translation
// ---------------------------------------------------------------------------

const SYNC_SPLIT_BITS: u32 = D3D12_BARRIER_SYNC_SPLIT.0 as u32;
const ACCESS_COMMON_BITS: u32 = D3D12_BARRIER_ACCESS_COMMON.0 as u32;
const ACCESS_NO_ACCESS_BITS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;

const SYNC_DIRECT_ONLY: u32 = (D3D12_BARRIER_SYNC_DRAW.0
    | D3D12_BARRIER_SYNC_INDEX_INPUT.0
    | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
    | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
    | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
    | D3D12_BARRIER_SYNC_RENDER_TARGET.0
    | D3D12_BARRIER_SYNC_RESOLVE.0
    | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0) as u32;

const SYNC_COMPUTE_LEGAL: u32 = (D3D12_BARRIER_SYNC_ALL.0
    | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
    | D3D12_BARRIER_SYNC_RAYTRACING.0
    | D3D12_BARRIER_SYNC_COPY.0
    | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
    | D3D12_BARRIER_SYNC_PREDICATION.0
    | D3D12_BARRIER_SYNC_ALL_SHADING.0
    | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
    | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
    | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
    | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0) as u32;

const SYNC_KNOWN_PC: u32 = SYNC_DIRECT_ONLY | SYNC_COMPUTE_LEGAL;

const SYNC_SHADING_ANY: u32 = (D3D12_BARRIER_SYNC_ALL.0
    | D3D12_BARRIER_SYNC_DRAW.0
    | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
    | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
    | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
    | D3D12_BARRIER_SYNC_RAYTRACING.0
    | D3D12_BARRIER_SYNC_ALL_SHADING.0
    | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0
    | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
    | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0) as u32;

const ACCESS_DIRECT_ONLY: u32 = (D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
    | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
    | D3D12_BARRIER_ACCESS_RENDER_TARGET.0
    | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
    | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
    | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0
    | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
    | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
    | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0) as u32;

const ACCESS_COMPUTE_LEGAL: u32 = (D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
    | D3D12_BARRIER_ACCESS_PREDICATION.0
    | D3D12_BARRIER_ACCESS_COPY_DEST.0
    | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0) as u32;

const ACCESS_KNOWN_PC: u32 = ACCESS_DIRECT_ONLY | ACCESS_COMPUTE_LEGAL;

/// Sync bits a `#146` `D3D12_BARRIER_TYPE_BUFFER` entry may carry on the producer (`Before`)
/// side while remaining strictly eligible for scoped UMA-window `D3D12_BUFFER_BARRIER` emission:
/// pure shader + VB/IB scopes (which all access the UMA window resource directly on PC); excludes
/// `SYNC_ALL`, `SYNC_DRAW`, `SYNC_COPY`, `SYNC_CLEAR_UNORDERED_ACCESS_VIEW`,
/// `SYNC_EXECUTE_INDIRECT`, `SYNC_PREDICATION`, `SYNC_SPLIT`, RT/BVH builds, RT/DSV/Resolve, and
/// unknown bits so any producer touching the console buffer handle directly fails closed cleanly
/// to `D3D12_GLOBAL_BARRIER`.
const SCOPED_SLOT146_BUF_SYNC_BEFORE_DIRECT: u32 = (D3D12_BARRIER_SYNC_VERTEX_SHADING.0
    | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
    | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
    | D3D12_BARRIER_SYNC_RAYTRACING.0
    | D3D12_BARRIER_SYNC_ALL_SHADING.0
    | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0
    | D3D12_BARRIER_SYNC_INDEX_INPUT.0) as u32;

const SCOPED_SLOT146_BUF_SYNC_BEFORE_COMPUTE: u32 =
    SCOPED_SLOT146_BUF_SYNC_BEFORE_DIRECT & SYNC_COMPUTE_LEGAL;

/// Sync bits allowed on the consumer (`After`) side of a scoped `#146` buffer barrier: must stay
/// strictly within pure-UMA shader / VB / IB accesses (matching `BEFORE`). Non-UMA console-buffer
/// consumers (`COPY`, `EXECUTE_INDIRECT`, `PREDICATION`) access `console_buf` rather than
/// `win_raw`, so emitting only `D3D12_BUFFER_BARRIER(win_raw)` would leave `console_buf`
/// unsynchronized; fail closed to `D3D12_GLOBAL_BARRIER` for those consumers.
const SCOPED_SLOT146_BUF_SYNC_AFTER_DIRECT: u32 = SCOPED_SLOT146_BUF_SYNC_BEFORE_DIRECT;

const SCOPED_SLOT146_BUF_SYNC_AFTER_COMPUTE: u32 = SCOPED_SLOT146_BUF_SYNC_BEFORE_COMPUTE;

/// Access bits allowed on the producer (`Before`) side of a scoped `#146` buffer barrier (pure
/// shader + VB/IB UMA accesses; strictly excludes `ACCESS_COMMON`, `COPY_*`, `INDIRECT_ARGUMENT`,
/// `PREDICATION`, `RT_AS_*`, `STREAM_OUTPUT`, RT/DSV/Resolve, and unknown bits so a direct write
/// or console-handle read can never bypass global sync).
const SCOPED_SLOT146_BUF_ACCESS_BEFORE_DIRECT: u32 = (D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
    | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0) as u32;

const SCOPED_SLOT146_BUF_ACCESS_BEFORE_COMPUTE: u32 =
    SCOPED_SLOT146_BUF_ACCESS_BEFORE_DIRECT & ACCESS_COMPUTE_LEGAL;

/// Access bits allowed on the consumer (`After`) side of a scoped `#146` buffer barrier: must
/// match `BEFORE` (pure shader / VB / IB UMA accesses only; excludes `COPY_*`,
/// `INDIRECT_ARGUMENT`, `PREDICATION`, `ACCESS_COMMON`, `RT_AS_*`, `STREAM_OUTPUT`, RT/DSV/Resolve,
/// and unknown bits).
const SCOPED_SLOT146_BUF_ACCESS_AFTER_DIRECT: u32 = SCOPED_SLOT146_BUF_ACCESS_BEFORE_DIRECT;

const SCOPED_SLOT146_BUF_ACCESS_AFTER_COMPUTE: u32 = SCOPED_SLOT146_BUF_ACCESS_BEFORE_COMPUTE;

/// True iff a console `#146` `D3D12_BARRIER_TYPE_BUFFER` entry's sync/access scopes are eligible
/// for scoped UMA-window `D3D12_BUFFER_BARRIER(two_pass_uav_buffer_params(direct))` emission:
/// - `Before` MUST be strictly pure shader / VB / IB (zero `COPY`, `CLEAR_UAV`,
///   `EXECUTE_INDIRECT`, `PREDICATION`, `COMMON`, `SYNC_ALL`, `SYNC_SPLIT`, `RT_AS`, or unknown
///   bits so the producer provably wrote the UMA window directly),
/// - `After` may include shader / VB / IB plus `COPY` (`COPY_SOURCE`/`COPY_DEST`),
///   `EXECUTE_INDIRECT` (`INDIRECT_ARGUMENT`), and `PREDICATION` (all covered by
///   `two_pass_uav_buffer_params(direct)`), while still rejecting `ACCESS_COMMON`, `SYNC_ALL`,
///   `SYNC_CLEAR_UAV`, `SYNC_SPLIT`, `RT_AS`, `STREAM_OUTPUT`, direct-only bits on compute, and
///   unknown bits.
#[inline]
pub(in crate::hle::d3d12x) const fn slot146_buffer_scopes_allow_scoped(
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    direct: bool,
) -> bool {
    let sb_allowed = if direct {
        SCOPED_SLOT146_BUF_SYNC_BEFORE_DIRECT
    } else {
        SCOPED_SLOT146_BUF_SYNC_BEFORE_COMPUTE
    };
    let sa_allowed = if direct {
        SCOPED_SLOT146_BUF_SYNC_AFTER_DIRECT
    } else {
        SCOPED_SLOT146_BUF_SYNC_AFTER_COMPUTE
    };
    let ab_allowed = if direct {
        SCOPED_SLOT146_BUF_ACCESS_BEFORE_DIRECT
    } else {
        SCOPED_SLOT146_BUF_ACCESS_BEFORE_COMPUTE
    };
    let aa_allowed = if direct {
        SCOPED_SLOT146_BUF_ACCESS_AFTER_DIRECT
    } else {
        SCOPED_SLOT146_BUF_ACCESS_AFTER_COMPUTE
    };
    let sb_ok = sync_before != 0 && (sync_before & !sb_allowed) == 0;
    let sa_ok = sync_after != 0 && (sync_after & !sa_allowed) == 0;
    let ab_ok = access_before == ACCESS_NO_ACCESS_BITS
        || (access_before != ACCESS_COMMON_BITS && (access_before & !ab_allowed) == 0);
    let aa_ok = access_after == ACCESS_NO_ACCESS_BITS
        || (access_after != ACCESS_COMMON_BITS && (access_after & !aa_allowed) == 0);
    sb_ok && sa_ok && ab_ok && aa_ok
}

/// Accumulator for translating console `#146` `GLOBAL` and `BUFFER` barrier groups into a single
/// conservative PC `D3D12_GLOBAL_BARRIER`.
///
/// Guarantees:
/// - Never narrows below what the console requested (`ACCESS_COMMON`, unknown console bits,
///   unreadable pointers, or `SYNC_SPLIT` end halves fail closed to `SYNC_ALL` / `ACCESS_COMMON`).
/// - Never corrupts `NO_ACCESS` (`0x8000_0000`) by OR-ing it with real access bits.
/// - Always includes `UNORDERED_ACCESS` on shader stages (because UCL translated shaders access
///   console buffers via UMA memory window UAVs) and conservatively ORs `EXECUTE_INDIRECT` /
///   `INDIRECT_ARGUMENT` whenever a `BUFFER` group or `ALL_SHADING`/`DRAW` is involved.
/// - Strips graphics-only sync/access bits on `COMPUTE` lists (widening to compute-legal scopes
///   rather than dropping synchronization) and guarantees every emitted access bit has a matching
///   compatible sync bit so D3D12 validation passes cleanly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct GlobalBarrierAccum {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    common_before: bool,
    common_after: bool,
    fail_closed_all: bool,
    any_buffer: bool,
    active: bool,
}

impl GlobalBarrierAccum {
    #[inline]
    pub(in crate::hle::d3d12x) const fn new() -> Self {
        Self {
            sync_before: 0,
            sync_after: 0,
            access_before: 0,
            access_after: 0,
            common_before: false,
            common_after: false,
            fail_closed_all: false,
            any_buffer: false,
            active: false,
        }
    }

    /// Force a fail-closed full global barrier (`SYNC_ALL -> SYNC_ALL`, `COMMON -> COMMON`), e.g.
    /// when a `#146` group pointer is unreadable or carries an unknown barrier type.
    #[inline]
    pub(in crate::hle::d3d12x) fn mark_fail_closed(&mut self) {
        self.active = true;
        self.fail_closed_all = true;
    }

    /// Accumulate one console `GLOBAL` (`is_buffer = false`) or `BUFFER` (`is_buffer = true`)
    /// barrier entry that requires synchronization (`group_sync_access_needs_uav`).
    pub(in crate::hle::d3d12x) fn push(
        &mut self,
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
        is_buffer: bool,
    ) {
        if sync_before == 0 || sync_after == 0 || sync_after == SYNC_SPLIT_BITS {
            return;
        }
        self.active = true;
        if is_buffer {
            self.any_buffer = true;
        }
        if sync_before == SYNC_SPLIT_BITS
            || (sync_before & !SYNC_KNOWN_PC) != 0
            || (sync_after & !SYNC_KNOWN_PC) != 0
        {
            self.fail_closed_all = true;
            return;
        }
        self.sync_before |= sync_before;
        self.sync_after |= sync_after;

        if access_before == ACCESS_NO_ACCESS_BITS {
            // Execution-only before-access: keep zero so any sibling barrier's access bits win,
            // and finalize to NO_ACCESS only if no barrier added access bits.
        } else if access_before == ACCESS_COMMON_BITS || (access_before & !ACCESS_KNOWN_PC) != 0 {
            self.common_before = true;
        } else {
            self.access_before |= access_before;
        }

        if access_after == ACCESS_NO_ACCESS_BITS {
            // Same handling for after-access.
        } else if access_after == ACCESS_COMMON_BITS || (access_after & !ACCESS_KNOWN_PC) != 0 {
            self.common_after = true;
        } else {
            self.access_after |= access_after;
        }
    }

    /// Finalize into a valid, conservative PC `D3D12_GLOBAL_BARRIER` for a `DIRECT` (`direct = true`)
    /// or `COMPUTE` (`direct = false`) command list.
    pub(in crate::hle::d3d12x) fn finish(self, direct: bool) -> Option<D3D12_GLOBAL_BARRIER> {
        if !self.active {
            return None;
        }
        if self.fail_closed_all {
            return Some(full_global_barrier());
        }
        let (sb, ab) = finalize_side(
            self.sync_before,
            self.access_before,
            self.common_before,
            false,
            self.any_buffer,
            direct,
        );
        let (sa, aa) = finalize_side(
            self.sync_after,
            self.access_after,
            self.common_after,
            true,
            self.any_buffer,
            direct,
        );
        // D3D12 Debug Layer forbids asymmetric `ACCESS_COMMON` on `D3D12_GLOBAL_BARRIER` (setting
        // `COMMON` on only one side causes validation errors and driver mis-flushes); promote
        // symmetrically to full global sync whenever either side resolved to `COMMON`.
        if ab == ACCESS_COMMON_BITS || aa == ACCESS_COMMON_BITS {
            return Some(full_global_barrier());
        }
        // Never emit an execution-only `ACCESS_NO_ACCESS` global barrier for `#146` shader/buffer
        // syncs (which skips cache writeback or read-cache invalidation on UMA windows); promote
        // symmetrically to full `SYNC_ALL / ACCESS_COMMON` so no original sync stage (such as
        // `SYNC_RENDER_TARGET`, `SYNC_DEPTH_STENCIL`, or `SYNC_RESOLVE`) is ever dropped.
        if ab == ACCESS_NO_ACCESS_BITS || aa == ACCESS_NO_ACCESS_BITS {
            return Some(full_global_barrier());
        }
        Some(D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(sb as i32),
            SyncAfter: D3D12_BARRIER_SYNC(sa as i32),
            AccessBefore: D3D12_BARRIER_ACCESS(ab as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(aa as i32),
        })
    }
}

fn finalize_side(
    raw_sync: u32,
    raw_access: u32,
    common: bool,
    is_after: bool,
    any_buffer: bool,
    direct: bool,
) -> (u32, u32) {
    let sync_all = D3D12_BARRIER_SYNC_ALL.0 as u32;
    if common || (raw_sync & sync_all) != 0 {
        return (sync_all, ACCESS_COMMON_BITS);
    }

    let mut sync = raw_sync;
    let mut access = raw_access;

    if !direct {
        // Strip graphics-only bits on COMPUTE command lists while preserving/widening compute sync.
        let had_gfx_sync = (sync & SYNC_DIRECT_ONLY) != 0;
        sync &= SYNC_COMPUTE_LEGAL;
        if had_gfx_sync {
            sync |= D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
        }
        let had_gfx_access = (access & ACCESS_DIRECT_ONLY) != 0;
        access &= ACCESS_COMPUTE_LEGAL;
        if had_gfx_access {
            access |= (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0) as u32;
        }
    }

    if sync == 0 {
        return (sync_all, ACCESS_COMMON_BITS);
    }

    // Console Mesh/Amplification shaders execute under `DRAW` / `VERTEX_SHADING` /
    // `NON_PIXEL_SHADING`, whereas UCL runs Pass 1 of two-pass mesh shaders as `Dispatch`
    // (`COMPUTE_SHADING`) on DIRECT lists. Include `COMPUTE_SHADING` whenever `DRAW`,
    // `VERTEX_SHADING`, or `NON_PIXEL_SHADING` is synchronized on DIRECT.
    if direct
        && (sync
            & (D3D12_BARRIER_SYNC_DRAW.0
                | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
                | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0) as u32)
            != 0
    {
        sync |= D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    }

    // Console BVH build/copy shaders run as translated compute shaders accessing UMA buffers via
    // UAV/SRV, so `BUILD_RT_AS` / `COPY_RT_AS` must also synchronize `COMPUTE_SHADING` (and
    // `UNORDERED_ACCESS | SHADER_RESOURCE` when RT-AS access bits are present).
    const SYNC_RT_AS_BUILD_OR_COPY: u32 = (D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0) as u32;
    const ACCESS_RT_AS_RW: u32 = (D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0) as u32;
    if (sync & SYNC_RT_AS_BUILD_OR_COPY) != 0 {
        sync |= D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
        if access != ACCESS_COMMON_BITS
            && access != ACCESS_NO_ACCESS_BITS
            && (access & ACCESS_RT_AS_RW) != 0
        {
            access |= (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0) as u32;
        }
    }

    // Console raytracing dispatches/inline RT shaders execute in compute (or pixel on DIRECT)
    // shaders reading/writing UMA buffers via UAV/SRV.
    if (sync & D3D12_BARRIER_SYNC_RAYTRACING.0 as u32) != 0 {
        sync |= D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
        if direct {
            sync |= D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
        }
        if access != ACCESS_COMMON_BITS && access != ACCESS_NO_ACCESS_BITS {
            access |= (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0) as u32;
        }
    }

    // Translated console shaders access title buffers through UCL's UMA memory window UAVs.
    // Whenever any shading stage is synchronized, ensure UNORDERED_ACCESS is covered (and
    // SHADER_RESOURCE on the after-side).
    if (sync & SYNC_SHADING_ANY) != 0 && access != 0 {
        access |= D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
        if is_after {
            access |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
        }
    }

    // Conservatively include EXECUTE_INDIRECT / INDIRECT_ARGUMENT on the after-side when buffer
    // barriers or broad shading stages are involved, so indirect draws/dispatches reading UMA
    // buffers written by compute never race.
    let broad_after = (sync
        & (D3D12_BARRIER_SYNC_ALL_SHADING.0
            | D3D12_BARRIER_SYNC_DRAW.0
            | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0) as u32)
        != 0
        || (access & D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32) != 0;
    if is_after && (any_buffer || broad_after) && access != 0 {
        sync |= D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32;
        access |= D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32;
    }

    // If no access bits were set (all constituent barriers were NO_ACCESS), keep execution-only
    // NO_ACCESS (valid with any non-zero Sync in D3D12).
    if access == 0 {
        return (sync, ACCESS_NO_ACCESS_BITS);
    }

    // Ensure every access bit has a compatible sync bit (D3D12 debug layer validation).
    if (access & D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32) != 0 {
        sync |= D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32;
    }
    if (access & (D3D12_BARRIER_ACCESS_COPY_DEST.0 | D3D12_BARRIER_ACCESS_COPY_SOURCE.0) as u32) != 0 {
        sync |= D3D12_BARRIER_SYNC_COPY.0 as u32;
    }
    if (access & D3D12_BARRIER_ACCESS_PREDICATION.0 as u32) != 0 {
        sync |= D3D12_BARRIER_SYNC_PREDICATION.0 as u32;
    }
    if (access
        & (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
            | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0) as u32)
        != 0
        && (sync
            & (SYNC_SHADING_ANY | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32))
            == 0
    {
        sync |= if direct {
            D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32
        } else {
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32
        };
    }
    if (access & D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32) != 0
        && (sync
            & (D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
                | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0) as u32)
            == 0
    {
        sync |= D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    }
    if (access & D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32) != 0
        && (sync
            & (D3D12_BARRIER_SYNC_RAYTRACING.0
                | D3D12_BARRIER_SYNC_ALL_SHADING.0
                | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
                | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0
                | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0) as u32)
            == 0
    {
        sync |= D3D12_BARRIER_SYNC_RAYTRACING.0 as u32;
    }
    if direct {
        if (access & D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32) != 0
            && (sync & (D3D12_BARRIER_SYNC_VERTEX_SHADING.0 | D3D12_BARRIER_SYNC_DRAW.0) as u32) == 0
        {
            sync |= D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32;
        }
        if (access & D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32) != 0
            && (sync & (D3D12_BARRIER_SYNC_INDEX_INPUT.0 | D3D12_BARRIER_SYNC_DRAW.0) as u32) == 0
        {
            sync |= D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32;
        }
        if (access & D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32) != 0
            && (sync & (D3D12_BARRIER_SYNC_RENDER_TARGET.0 | D3D12_BARRIER_SYNC_DRAW.0) as u32) == 0
        {
            sync |= D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32;
        }
        if (access
            & (D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
                | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0) as u32)
            != 0
            && (sync & (D3D12_BARRIER_SYNC_DEPTH_STENCIL.0 | D3D12_BARRIER_SYNC_DRAW.0) as u32) == 0
        {
            sync |= D3D12_BARRIER_SYNC_DEPTH_STENCIL.0 as u32;
        }
        if (access & D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0 as u32) != 0
            && (sync & (D3D12_BARRIER_SYNC_VERTEX_SHADING.0 | D3D12_BARRIER_SYNC_DRAW.0) as u32) == 0
        {
            sync |= D3D12_BARRIER_SYNC_DRAW.0 as u32;
        }
        if (access
            & (D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0) as u32)
            != 0
        {
            sync |= D3D12_BARRIER_SYNC_RESOLVE.0 as u32;
        }
        if (access & D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0 as u32) != 0
            && (sync & (D3D12_BARRIER_SYNC_PIXEL_SHADING.0 | D3D12_BARRIER_SYNC_DRAW.0) as u32) == 0
        {
            sync |= D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
        }
    }

    // `D3D12_BARRIER_ACCESS_CLEAR_UNORDERED_ACCESS_VIEW` only allows UNORDERED_ACCESS; if sync is
    // strictly CLEAR_UAV without shading, ensure compatibility when SHADER_RESOURCE was added.
    if sync == D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32
        && (access & !D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32) != 0
    {
        sync |= D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    }

    (sync, access)
}

/// Ensure `ManuallyDrop` stays used (for `D3D12_BUFFER_BARRIER` non-owning handle clarity).
const _: () = {
    let _ = std::mem::size_of::<ManuallyDrop<Option<ID3D12Resource>>>();
};

#[cfg(test)]
mod tests;

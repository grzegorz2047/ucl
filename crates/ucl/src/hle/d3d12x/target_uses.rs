//! Uses of a target that no barrier or copy names: bound as a render target or depth buffer,
//! cleared, discarded, resolved, or copied by a console-recorded list.
//!
//! Two placements over one memory: the older one gives its pages back (`placements`: superseded)
//! until the title uses it again. Without a barrier in front, such a use was not seen, and the
//! GPU wrote to a range with no pages.

use super::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
};

#[derive(Clone, Copy)]
pub(super) enum By {
    RenderTarget,
    DepthTarget,
    Clear,
    Discard,
    Resolve,
    ConsoleList,
    Tiles,
    CpuWrite,
    SubmitRecheck,
}

const NAMES: [&str; 9] = ["render target", "depth target", "clear", "discard", "resolve", "console list", "tile copy", "cpu write", "submit recheck"];

static AGAIN: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// The title's resource each depth view names (and optional materialized PC resource).
/// Only a name for lookup in `placements` / `late_release`, never followed as a pointer.
static DEPTH_VIEWS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
/// Optional materialized PC resource paired with a depth view handle when deferred.
static DEPTH_VIEW_PCS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// Unconditional non-owning RTV handle map (`handle -> (title_res, pc_res)`). Unlike
/// `present::note_rtv`, this stays active even when `present::enabled()` is false and takes
/// no COM `AddRef`.
static RTV_VIEWS: Mutex<Option<HashMap<usize, (usize, usize)>>> = Mutex::new(None);

pub(super) fn note_depth_view(handle: usize, res: usize) {
    note_depth_view_with_pc(handle, res, res);
}

pub(super) fn note_depth_view_with_pc(handle: usize, res: usize, pc_res: usize) {
    {
        let mut g = DEPTH_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let views = g.get_or_insert_with(HashMap::new);
        if res == 0 {
            views.remove(&handle);
        } else {
            views.insert(handle, res);
        }
    }
    if res == 0 || pc_res == res {
        if let Some(m) = DEPTH_VIEW_PCS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            m.remove(&handle);
        }
    } else {
        DEPTH_VIEW_PCS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(handle, pc_res);
    }
}

pub(super) fn note_rtv_view(handle: usize, res: usize, pc_res: usize) {
    let mut g = RTV_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let views = g.get_or_insert_with(HashMap::new);
    if res == 0 {
        views.remove(&handle);
    } else {
        views.insert(handle, (res, pc_res));
    }
}

fn rtv_view(handle: usize) -> Option<(usize, usize)> {
    RTV_VIEWS.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&handle).copied()
}

fn depth_view(handle: usize) -> Option<usize> {
    DEPTH_VIEWS.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&handle).copied()
}

fn depth_view_with_pc(handle: usize) -> Option<(usize, usize)> {
    let res = depth_view(handle)?;
    let pc = DEPTH_VIEW_PCS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&handle).copied())
        .unwrap_or(res);
    Some((res, pc))
}

/// The RTV handle increment of `dev`, read once.
unsafe fn rtv_increment(dev: *mut c_void) -> u64 {
    static INC: AtomicU32 = AtomicU32::new(0);
    let mut inc = INC.load(Ordering::Relaxed);
    if inc == 0 {
        let Some(d) = ID3D12Device::from_raw_borrowed(&dev) else { return 0 };
        inc = d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        INC.store(inc, Ordering::Relaxed);
    }
    inc as u64
}

fn copy_rtv_views_in(views: &mut HashMap<usize, (usize, usize)>, n: u32, dst: u64, src: u64, inc: u64) {
    if n == 0 || inc == 0 {
        return;
    }
    let mut snapshot = Vec::with_capacity(n as usize);
    for k in 0..n as u64 {
        let to = (dst + k * inc) as usize;
        let from = (src + k * inc) as usize;
        snapshot.push((to, views.get(&from).copied()));
    }
    for (to, val) in snapshot {
        match val {
            Some(pair) => {
                views.insert(to, pair);
            }
            None => {
                views.remove(&to);
            }
        }
    }
}

/// Mirror `CopyDescriptorsSimple` for RTV handles tracked in `RTV_VIEWS`.
pub(super) unsafe fn rtvs_copied(dev: *mut c_void, n: u32, dst: u64, src: u64) {
    if n == 0 {
        return;
    }
    let inc = rtv_increment(dev);
    if inc == 0 {
        return;
    }
    let mut g = RTV_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(views) = g.as_mut() else { return };
    if views.is_empty() {
        return;
    }
    copy_rtv_views_in(views, n, dst, src, inc);
}

/// Mirror `CopyDescriptors` for RTV descriptor ranges tracked in `RTV_VIEWS`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn rtv_ranges_copied(
    dev: *mut c_void,
    nd: u32,
    dsts: *const u64,
    dsizes: *const u32,
    ns: u32,
    srcs: *const u64,
    ssizes: *const u32,
) {
    if nd == 0 || ns == 0 || dsts.is_null() || srcs.is_null() {
        return;
    }
    let inc = rtv_increment(dev);
    if inc == 0 {
        return;
    }
    let ranges = |starts: *const u64, sizes: *const u32, count: u32| -> Vec<(u64, u32)> {
        (0..count as usize)
            .map(|r| (*starts.add(r), if sizes.is_null() { 1 } else { *sizes.add(r) }))
            .collect()
    };
    let pieces = copy_pieces(&ranges(dsts, dsizes, nd), &ranges(srcs, ssizes, ns), inc);
    if pieces.is_empty() {
        return;
    }
    let mut g = RTV_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(views) = g.as_mut() else { return };
    if views.is_empty() {
        return;
    }
    for (dst, src, n) in pieces {
        copy_rtv_views_in(views, n, dst, src, inc);
    }
}

/// The DSV handle increment of `dev`, read once.
unsafe fn dsv_increment(dev: *mut c_void) -> u64 {
    static INC: AtomicU32 = AtomicU32::new(0);
    let mut inc = INC.load(Ordering::Relaxed);
    if inc == 0 {
        let Some(d) = ID3D12Device::from_raw_borrowed(&dev) else { return 0 };
        inc = d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        INC.store(inc, Ordering::Relaxed);
    }
    inc as u64
}

/// Overlapping-safe copy of `n` depth-view entries inside `views`.
fn copy_depth_views_in(views: &mut HashMap<usize, usize>, n: u32, dst: u64, src: u64, inc: u64) {
    if n == 0 || inc == 0 {
        return;
    }
    let mut snapshot = Vec::with_capacity(n as usize);
    for k in 0..n as u64 {
        let to = (dst + k * inc) as usize;
        let from = (src + k * inc) as usize;
        snapshot.push((to, views.get(&from).copied()));
    }
    for (to, val) in snapshot {
        match val {
            Some(r) => {
                views.insert(to, r);
            }
            None => {
                views.remove(&to);
            }
        }
    }
}

/// Destination and source descriptor ranges cut where either one ends: `(dst, src, n)` runs.
fn copy_pieces(dsts: &[(u64, u32)], srcs: &[(u64, u32)], inc: u64) -> Vec<(u64, u64, u32)> {
    let (mut out, mut d, mut s, mut dk, mut sk) = (Vec::new(), 0, 0, 0u32, 0u32);
    while d < dsts.len() && s < srcs.len() {
        let n = (dsts[d].1 - dk).min(srcs[s].1 - sk);
        if n > 0 {
            out.push((dsts[d].0 + dk as u64 * inc, srcs[s].0 + sk as u64 * inc, n));
        }
        dk += n;
        sk += n;
        if dk == dsts[d].1 {
            (d, dk) = (d + 1, 0);
        }
        if sk == srcs[s].1 {
            (s, sk) = (s + 1, 0);
        }
    }
    out
}

/// Mirror `CopyDescriptorsSimple` for DSV handles tracked in `DEPTH_VIEWS`.
pub(super) unsafe fn dsvs_copied(dev: *mut c_void, n: u32, dst: u64, src: u64) {
    if n == 0 {
        return;
    }
    let inc = dsv_increment(dev);
    if inc == 0 {
        return;
    }
    {
        let mut g = DEPTH_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(views) = g.as_mut() else { return };
        if views.is_empty() {
            return;
        }
        copy_depth_views_in(views, n, dst, src, inc);
    }
    let mut gp = DEPTH_VIEW_PCS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pcs) = gp.as_mut().filter(|m| !m.is_empty()) {
        copy_depth_views_in(pcs, n, dst, src, inc);
    }
}

/// Mirror `CopyDescriptors` for DSV descriptor ranges tracked in `DEPTH_VIEWS`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dsv_ranges_copied(
    dev: *mut c_void,
    nd: u32,
    dsts: *const u64,
    dsizes: *const u32,
    ns: u32,
    srcs: *const u64,
    ssizes: *const u32,
) {
    if nd == 0 || ns == 0 || dsts.is_null() || srcs.is_null() {
        return;
    }
    let inc = dsv_increment(dev);
    if inc == 0 {
        return;
    }
    let ranges = |starts: *const u64, sizes: *const u32, count: u32| -> Vec<(u64, u32)> {
        (0..count as usize)
            .map(|r| (*starts.add(r), if sizes.is_null() { 1 } else { *sizes.add(r) }))
            .collect()
    };
    let pieces = copy_pieces(&ranges(dsts, dsizes, nd), &ranges(srcs, ssizes, ns), inc);
    if pieces.is_empty() {
        return;
    }
    {
        let mut g = DEPTH_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(views) = g.as_mut() else { return };
        if views.is_empty() {
            return;
        }
        for &(dst, src, n) in &pieces {
            copy_depth_views_in(views, n, dst, src, inc);
        }
    }
    let mut gp = DEPTH_VIEW_PCS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pcs) = gp.as_mut().filter(|m| !m.is_empty()) {
        for &(dst, src, n) in &pieces {
            copy_depth_views_in(pcs, n, dst, src, inc);
        }
    }
}

fn note_canonical(res: usize, by: By) {
    if !super::placements::note_use_again(res) {
        return;
    }
    let n = AGAIN[by as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        let all: Vec<String> = NAMES.iter().zip(&AGAIN).map(|(name, n)| format!("{name} {}", n.load(Ordering::Relaxed))).collect();
        crate::xlog_info!("D3D12.X: a superseded texture ({res:#x}) got its pages again for a use as {}, with no barrier before; so far: {}", NAMES[by as usize], all.join(", "));
    }
}

/// The title uses `res` in the way `by`: a superseded target gets its pages again.
pub(super) fn note(res: usize, by: By) {
    if res == 0 {
        return;
    }
    let res = super::barrier_groups::cached_castable_barrier_info(res).canonical_or(res);
    note_canonical(res, by);
}

/// Record `res` unconditionally on `list` (so a supersede between record and execute is caught
/// at submit) and also re-map immediately if already superseded.
pub(super) fn note_on(list: *mut c_void, res: usize, by: By) {
    if res == 0 {
        return;
    }
    let res = super::barrier_groups::cached_castable_barrier_info(res).canonical_or(res);
    if !list.is_null() {
        let uses = match by {
            By::RenderTarget | By::Clear | By::Discard => super::late_release::list_use::RTV,
            By::DepthTarget => super::late_release::list_use::DSV,
            By::Resolve | By::ConsoleList | By::Tiles => super::late_release::list_use::COPY,
            By::CpuWrite | By::SubmitRecheck => 0,
        };
        super::list_x::record_target_use_with_kind(list as usize, res, uses);
    }
    note_canonical(res, by);
}

pub(super) fn note_rtv_on(list: *mut c_void, handle: usize, by: By) {
    if let Some((res, pc_res)) = rtv_view(handle).or_else(|| super::present::rtv_resource(handle).map(|r| (r, r))) {
        if !list.is_null() {
            if pc_res != 0 && pc_res != res {
                super::list_x::note_list_named_many_use(list as usize, &[res, pc_res], super::late_release::list_use::RTV);
            } else {
                super::list_x::note_list_named_use(list as usize, res, super::late_release::list_use::RTV);
            }
        }
        note_on(list, res, by);
    }
}

pub(super) fn note_dsv_on(list: *mut c_void, handle: usize, by: By) {
    if let Some((res, pc_res)) = depth_view_with_pc(handle) {
        if !list.is_null() {
            if pc_res != 0 && pc_res != res {
                super::list_x::note_list_named_many_use(list as usize, &[res, pc_res], super::late_release::list_use::DSV);
            } else {
                super::list_x::note_list_named_use(list as usize, res, super::late_release::list_use::DSV);
            }
        }
        note_on(list, res, by);
    }
}

/// OMSetRenderTargets: every target `list` now has bound (`list_x::note_render_targets` first).
/// Records unconditionally into `list`'s per-list target set; re-maps immediately only when any
/// placement is currently superseded.
pub(super) unsafe fn note_bound(list: *mut c_void) {
    let mut recorded: Vec<(usize, By)> = Vec::new();
    let mut rtv_raws: Vec<usize> = Vec::new();
    let mut dsv_raws: Vec<usize> = Vec::new();
    for handle in super::list_x::bound_render_targets(list) {
        if let Some((res, pc_res)) = rtv_view(handle).or_else(|| super::present::rtv_resource(handle).map(|r| (r, r))) {
            rtv_raws.push(res);
            if pc_res != 0 && pc_res != res {
                rtv_raws.push(pc_res);
            }
            let c = super::barrier_groups::cached_castable_barrier_info(res).canonical_or(res);
            recorded.push((c, By::RenderTarget));
        }
    }
    if let Some(handle) = super::list_x::bound_dsv(list) {
        if let Some((res, pc_res)) = depth_view_with_pc(handle) {
            dsv_raws.push(res);
            if pc_res != 0 && pc_res != res {
                dsv_raws.push(pc_res);
            }
            let c = super::barrier_groups::cached_castable_barrier_info(res).canonical_or(res);
            recorded.push((c, By::DepthTarget));
        }
    }
    if recorded.is_empty() {
        return;
    }
    if !list.is_null() {
        if !rtv_raws.is_empty() {
            super::list_x::note_list_named_many_use(list as usize, &rtv_raws, super::late_release::list_use::RTV);
        }
        if !dsv_raws.is_empty() {
            super::list_x::note_list_named_many_use(list as usize, &dsv_raws, super::late_release::list_use::DSV);
        }
        let keys: Vec<usize> = recorded.iter().map(|&(r, _)| r).collect();
        super::list_x::record_target_uses(list as usize, &keys);
    }
    if super::placements::any_superseded() {
        for (res, by) in recorded {
            note_canonical(res, by);
        }
    }
}

/// Re-seed `list`'s recorded target set from currently bound RTVs/DSV (e.g. after a mid-list
/// split hands `bindings_copy` to the continuation segment) without triggering an immediate remap.
pub(super) unsafe fn reseed_bound_targets(list: *mut c_void) {
    if list.is_null() {
        return;
    }
    let mut keys: Vec<usize> = Vec::new();
    let mut rtv_raws: Vec<usize> = Vec::new();
    let mut dsv_raws: Vec<usize> = Vec::new();
    for handle in super::list_x::bound_render_targets(list) {
        if let Some((res, pc_res)) = rtv_view(handle).or_else(|| super::present::rtv_resource(handle).map(|r| (r, r))) {
            rtv_raws.push(res);
            if pc_res != 0 && pc_res != res {
                rtv_raws.push(pc_res);
            }
            keys.push(super::barrier_groups::cached_castable_barrier_info(res).canonical_or(res));
        }
    }
    if let Some(handle) = super::list_x::bound_dsv(list) {
        if let Some((res, pc_res)) = depth_view_with_pc(handle) {
            dsv_raws.push(res);
            if pc_res != 0 && pc_res != res {
                dsv_raws.push(pc_res);
            }
            keys.push(super::barrier_groups::cached_castable_barrier_info(res).canonical_or(res));
        }
    }
    if !rtv_raws.is_empty() {
        super::list_x::note_list_named_many_use(list as usize, &rtv_raws, super::late_release::list_use::RTV);
    }
    if !dsv_raws.is_empty() {
        super::list_x::note_list_named_many_use(list as usize, &dsv_raws, super::late_release::list_use::DSV);
    }
    if !keys.is_empty() {
        super::list_x::record_target_uses(list as usize, &keys);
    }
}

/// Recheck all targets recorded on `lists` right before `begin_guarded_title_submission` so a
/// target superseded between command recording and execute gets its pages again and is ordered
/// by `vram::before_execute`.
pub(super) fn recheck_lists_before_submit(lists: impl IntoIterator<Item = *mut c_void>) {
    if !super::placements::any_superseded() {
        return;
    }
    let mut keys = Vec::new();
    for list in lists {
        if !list.is_null() {
            super::list_x::collect_target_uses_into(list as usize, &mut keys);
        }
    }
    if keys.is_empty() {
        return;
    }
    if keys.len() > 1 {
        keys.sort_unstable();
        keys.dedup();
    }
    for res in keys {
        note_canonical(res, By::SubmitRecheck);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT;

    #[test]
    fn a_depth_view_names_the_resource_made_last_at_its_handle() {
        note_depth_view(0x7001, 0x10);
        note_depth_view(0x7001, 0x20);
        assert_eq!(depth_view(0x7001), Some(0x20));
        note_depth_view(0x7001, 0);
        assert_eq!(depth_view(0x7001), None);
    }

    #[test]
    fn copied_depth_views_handle_empty_overwrite_overlap_and_ranges() {
        let mut views = HashMap::new();
        views.insert(0x100, 11);
        views.insert(0x110, 22);
        views.insert(0x200, 99);

        // Populated copy overwrites dst.
        copy_depth_views_in(&mut views, 1, 0x200, 0x100, 0x10);
        assert_eq!(views.get(&0x200), Some(&11));

        // Empty source clears dst.
        copy_depth_views_in(&mut views, 1, 0x200, 0x120, 0x10);
        assert_eq!(views.get(&0x200), None);

        // Overlapping forward copy preserves original [0x110]=22 into [0x120].
        copy_depth_views_in(&mut views, 2, 0x110, 0x100, 0x10);
        assert_eq!(views.get(&0x100), Some(&11));
        assert_eq!(views.get(&0x110), Some(&11));
        assert_eq!(views.get(&0x120), Some(&22));

        // Multi-range copy piece splitting.
        let pieces = copy_pieces(&[(0x300, 2), (0x400, 1)], &[(0x100, 1), (0x110, 2)], 0x10);
        assert_eq!(pieces, vec![(0x300, 0x100, 1), (0x310, 0x110, 1), (0x400, 0x120, 1)]);
        for (dst, src, n) in pieces {
            copy_depth_views_in(&mut views, n, dst, src, 0x10);
        }
        assert_eq!(views.get(&0x300), Some(&11));
        assert_eq!(views.get(&0x310), Some(&11));
        assert_eq!(views.get(&0x400), Some(&22));
    }

    #[test]
    fn list_reset_clears_recorded_targets_so_stale_uses_are_not_revived() {
        let list = 0xDEAD_1001usize;
        unsafe { super::super::list_x::on_create(list as *mut c_void, 0, 0, D3D12_COMMAND_LIST_TYPE_DIRECT) };
        super::super::list_x::record_target_use(list, 0xAAAA_0001);
        super::super::list_x::record_target_use(list, 0xAAAA_0001); // deduped
        super::super::list_x::record_target_use(list, 0xAAAA_0002);

        let mut collected = Vec::new();
        super::super::list_x::collect_target_uses_into(list, &mut collected);
        assert_eq!(collected, vec![0xAAAA_0001, 0xAAAA_0002]);

        // Re-collecting without reset keeps entries for re-executed lists.
        let mut again = Vec::new();
        super::super::list_x::collect_target_uses_into(list, &mut again);
        assert_eq!(again, vec![0xAAAA_0001, 0xAAAA_0002]);

        // Reset clears the recorded set so stale targets are never revived.
        super::super::list_x::clear_target_uses_for_test(list);
        let mut after_reset = Vec::new();
        super::super::list_x::collect_target_uses_into(list, &mut after_reset);
        assert!(after_reset.is_empty());

        super::super::list_x::on_release(list);
    }

    #[test]
    fn bench_150_lists_collect_and_dedup() {
        let lists: Vec<usize> = (0..150).map(|i| 0xBEEF_0000usize + i * 0x10).collect();
        for (i, &l) in lists.iter().enumerate() {
            unsafe { super::super::list_x::on_create(l as *mut c_void, 0, 0, D3D12_COMMAND_LIST_TYPE_DIRECT) };
            for j in 0..8usize {
                let res = 0xCAFE_0000usize + ((i * 3 + j) % 32) * 0x100;
                super::super::list_x::record_target_use(l, res);
            }
        }

        // Fast-path when !any_superseded()
        let t_fast = std::time::Instant::now();
        let fast_hit = super::super::placements::any_superseded();
        let fast_ns = t_fast.elapsed().as_nanos();

        // Active collect + sort + dedup over 150 lists x 8 targets (32 unique)
        let t_act = std::time::Instant::now();
        let mut keys = Vec::new();
        for &l in &lists {
            super::super::list_x::collect_target_uses_into(l, &mut keys);
        }
        keys.sort_unstable();
        keys.dedup();
        let act_us = t_act.elapsed().as_micros();
        assert_eq!(keys.len(), 32);
        println!(
            "target_uses bench (150 lists x 8 targets -> 32 unique): fast_path(superseded={fast_hit})={fast_ns}ns, collect+sort+dedup={act_us}us"
        );

        for &l in &lists {
            super::super::list_x::on_release(l);
        }
    }
}

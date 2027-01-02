//! The buffers of two-pass draws: their sizes and caps, the fences they wait for, and what is counted of them.
use super::*;

/// A recording's blocks of rewritten indirect arguments, and most bytes of them (past it, its
/// two-pass ExecuteIndirects are skipped)
pub(super) const SCRATCH_BLOCK: u64 = 256 << 10;
pub(super) const SCRATCH_CAP: u64 = 16 << 20;
/// Most bytes of buffers kept for reuse (`FREE_RES`)
pub(super) const FREE_RES_CAP: u64 = 1 << 30;
/// How long a buffer no recording took again stays in `FREE_RES`. Recordings take them again
/// within a frame or so, and the GPU is done with one there already (its allocator was reset):
/// only video memory waits on this.
pub(super) const FREE_RES_IDLE: std::time::Duration = std::time::Duration::from_secs(2);
/// … and when `two_pass_keep` keeps it longer, at the latest (a loading screen may not present).
pub(super) const FREE_RES_LATEST: std::time::Duration = std::time::Duration::from_secs(30);

/// Default presents to retain idle two-pass buffers in `FREE_RES` when VRAM is healthy and the
/// title is actively presenting (still capped at `FREE_RES_LATEST` = 30 s and `two_pass_cap()`,
/// and drops immediately to `0` under severe/OOM VRAM pressure so VRAM never grows under pressure).
pub(super) const HEALTHY_KEEP_PRESENTS: u64 = 240;
/// Bounded working-set floor retained in `FREE_RES` when local VRAM sits over its budget
/// (`local_over_budget_active()` / `LocalOverOsBudget`) without total-residency or host-RAM
/// exhaustion: ~1% of a 6 GiB GPU prevents per-frame `CreateCommittedResource` churn while still
/// trimming excess idle scratch immediately and letting explicit `drain_free_res()` reclaim 100%.
pub(super) const OVER_BUDGET_KEEP_BYTES: u64 = 64 << 20;
/// Present-frame retention floor for the `OVER_BUDGET_KEEP_BYTES` working set under ordinary
/// local over-budget so slow frames (< 4 FPS) still reuse their active two-pass buffers across
/// consecutive presents without recreating them every frame.
pub(super) const OVER_BUDGET_KEEP_PRESENTS: u64 = 8;

/// Under hard pressure the idle buffers are kept for this many presents, at most
/// `HARD_KEEP_BYTES` of them. A frame takes about 15 blocks of arguments (256 KiB) and is longer
/// than `HARD_IDLE`, so without this each frame made its own. vkd3d clears each new one in a
/// submit of its own, and a submit waits (a frame of the GPU's, about a second) once 16 of those
/// are not done.
pub(super) const HARD_KEEP_PRESENTS: u64 = 3;
pub(super) const HARD_KEEP_BYTES: u64 = 8 << 20;

/// `UCL_TWO_PASS_HARD_KEEP=<presents>`: instead of `HARD_KEEP_PRESENTS`; 0 keeps none.
fn hard_keep_presents() -> u64 {
    static KEEP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        let keep = parse_keep_override(std::env::var("UCL_TWO_PASS_HARD_KEEP").ok().as_deref()).unwrap_or(HARD_KEEP_PRESENTS);
        crate::xlog_info!("D3D12.X: under hard pressure up to {} MiB of idle two-pass buffers are kept for {keep} presents (UCL_TWO_PASS_HARD_KEEP)", HARD_KEEP_BYTES >> 20);
        keep
    })
}

/// How many presents the idle buffers are kept for under hard pressure: `hard`, not longer than
/// the title's setting says for a healthy time, and none before it presents.
pub(super) fn hard_keep(hard: u64, explicit_keep: Option<u64>, active_presenting: bool) -> u64 {
    if active_presenting { explicit_keep.map_or(hard, |k| k.min(hard)) } else { 0 }
}

pub(super) fn hard_keep_now() -> u64 {
    hard_keep(hard_keep_presents(), two_pass_keep_override(), active_presenting(super::super::present::counters()))
}

fn active_presenting((presents, boundaries): (u64, u64)) -> bool {
    boundaries > 0 || presents >= 4
}

/// `FreePool::keep` and `keep_bytes`: `keep` presents, under hard pressure `hard_keep`.
fn keep_limits(hard: bool, keep: u64, hard_keep: u64) -> (u64, u64) {
    if hard { (hard_keep, HARD_KEEP_BYTES) } else { (keep, u64::MAX) }
}

pub(super) fn parse_keep_override(env: Option<&str>) -> Option<u64> {
    env.and_then(|v| v.trim().parse().ok())
}

/// `UCL_TWO_PASS_KEEP=<presents>`: explicit override for how many presented frames an idle buffer
/// stays in `FREE_RES` while VRAM is healthy (`FREE_RES_LATEST` at most). When unset and VRAM is
/// healthy on an actively presenting title, defaults to `HEALTHY_KEEP_PRESENTS` so slow or
/// intermittent frames reuse buffers instead of churning `CreateCommittedResource`/`Release`.
fn two_pass_keep_override() -> Option<u64> {
    static KEEP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        let keep = parse_keep_override(std::env::var("UCL_TWO_PASS_KEEP").ok().as_deref());
        if let Some(k) = keep {
            crate::xlog_info!(
                "D3D12.X: idle two-pass buffers are kept for {k} presents, {} s at most (UCL_TWO_PASS_KEEP)",
                FREE_RES_LATEST.as_secs()
            );
        }
        keep
    })
}

#[cfg(test)]
pub(super) fn keep_from(env: Option<&str>) -> u64 {
    parse_keep_override(env).unwrap_or(0)
}

// Only completed, idle buffers are affected. Read host counters before taking
// any pool lock and never call the memory tracker from an allocation hot path.
static SCRATCH_PRESSURE: AtomicU64 = AtomicU64::new(0);

/// Parse `UCL_ADAPTIVE_SCRATCH`: explicit `"0"`/`"false"`/`"off"` disables, explicit
/// `"1"`/`"true"`/`"on"` enables, and unset defaults ON under unified-memory Wine hosts
/// (keeping native Windows strictly default OFF).
pub(super) fn parse_adaptive_scratch(env: Option<&str>, under_wine: bool) -> bool {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => true,
        _ => under_wine,
    }
}

pub(in crate::hle::d3d12x) fn sample_scratch_pressure() {
    use super::super::{governor, vram};
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| {
        parse_adaptive_scratch(
            std::env::var("UCL_ADAPTIVE_SCRATCH").ok().as_deref(),
            crate::util::under_wine(),
        )
    }) {
        return;
    }
    let level = governor::level();
    // Hard (2) is reserved for total/host OOM pressure (`governor::Level::Hard`, combined OS
    // residency near ceiling, or low physical RAM); ordinary local-only over-budget maps to soft
    // (1) so `resolve_free_res_policy` still retains the bounded 64 MiB / 8-present working set.
    let pressure = if level >= governor::Level::Hard || vram::hard_total_pressure_active() || vram::host_phys_low() {
        2
    } else if level >= governor::Level::Soft || vram::non_local_headroom_low()
        || vram::local_over_budget_active() || vram::local_pressure_active()
        || vram::hard_reclaim_active()
    {
        1
    } else {
        0
    };
    if SCRATCH_PRESSURE.swap(pressure, Ordering::Relaxed) != pressure {
        crate::xlog_info!("D3D12.X: idle two-pass scratch pressure={pressure}");
    }
}

fn idle_policy(cap: u64, keep: u64, pressure: u64) -> (u64, u64) {
    match pressure {
        0 => (cap, keep),
        1 => (cap.min(256 << 20), keep.min(8)),
        _ => (cap.min(64 << 20), 0),
    }
}

/// Effective present-retention count for `FREE_RES`: drops immediately to `0` under hard VRAM
/// pressure, honors explicit `UCL_TWO_PASS_KEEP` when VRAM is healthy, and otherwise keeps idle
/// buffers for `HEALTHY_KEEP_PRESENTS` presents once the title is presenting (`active_presenting`).
pub(super) fn effective_two_pass_keep(
    explicit_keep: Option<u64>,
    active_presenting: bool,
    vram_pressured: bool,
) -> u64 {
    if vram_pressured {
        return 0;
    }
    match explicit_keep {
        Some(k) => k,
        None if active_presenting => HEALTHY_KEEP_PRESENTS,
        None => 0,
    }
}

/// Resolve `(cap_bytes, keep_presents, idle_age)` for `FREE_RES` across healthy, adaptive-soft,
/// ordinary local-over-budget, and severe/hard OOM pressure tiers:
/// - Healthy (`!local_over_budget && !severe_pressure`, `adaptive_pressure == 0`): full `free_cap`,
///   `effective_two_pass_keep(explicit_keep, active_presenting, false)`, `FREE_RES_IDLE`.
/// - Adaptive soft (`UCL_ADAPTIVE_SCRATCH=1`, `adaptive_pressure == 1`, not local over-budget):
///   `idle_policy(..., 1)` (`<= 256 MiB / <= 8 presents`, `FREE_RES_IDLE`).
/// - Ordinary local over-budget (`local_over_budget && !severe_pressure && adaptive_pressure < 2`):
///   bounded working-set floor `<= 64 MiB` (`OVER_BUDGET_KEEP_BYTES`) / `<= 8` presents
///   (`OVER_BUDGET_KEEP_PRESENTS`, still `0` when not presenting or `UCL_TWO_PASS_KEEP=0`), with
///   `HARD_IDLE` (`250 ms`) expiry once unused past `keep` presents.
/// - Severe / hard pressure (`severe_pressure` = total residency near OS wall or low host RAM, or
///   `adaptive_pressure >= 2` from `governor::Level::Hard`): `<= 64 MiB` / `0` extra presents /
///   `HARD_IDLE` (`250 ms`). (`free_res_with_policy` keeps the few of `hard_keep` longer.)
/// - Explicit OOM recovery (`reclaim_under_pressure` -> `drain_free_res()`) always calls
///   `drain_all()` to release 100% down to `0 MiB` immediately.
pub(super) fn resolve_free_res_policy(
    free_cap: u64,
    explicit_keep: Option<u64>,
    active_presenting: bool,
    local_over_budget: bool,
    severe_pressure: bool,
    adaptive_pressure: u64,
) -> (u64, u64, std::time::Duration) {
    let hard = severe_pressure || adaptive_pressure >= 2;
    let pressured = hard || local_over_budget;
    let idle = effective_free_res_idle(pressured);
    if hard {
        let cap = idle_policy(free_cap, 0, 2).0;
        return (cap, 0, idle);
    }
    let healthy_keep = effective_two_pass_keep(explicit_keep, active_presenting, false);
    let (mut cap, mut keep) = idle_policy(free_cap, healthy_keep, adaptive_pressure);
    if local_over_budget {
        cap = cap.min(OVER_BUDGET_KEEP_BYTES);
        keep = keep.min(OVER_BUDGET_KEEP_PRESENTS);
    }
    (cap, keep, idle)
}

pub(super) static ALLOC_RES: Mutex<Option<HashMap<usize, Vec<TwoPassBuf>>>> = Mutex::new(None);
pub(super) static FREE_RES: Mutex<FreePool<TwoPassBuf>> = Mutex::new(FreePool::new(FREE_RES_CAP));

/// Lock `FREE_RES` after reading counters outside the lock and apply the active retention policy
/// (`presents`, `cap`, `keep`), returning the guard plus the active idle-expiry duration.
pub(super) fn free_res_with_policy(
    free_cap: u64,
) -> (std::sync::MutexGuard<'static, FreePool<TwoPassBuf>>, std::time::Duration) {
    use super::super::vram;
    let (presents, boundaries) = super::super::present::counters();
    let active_presenting = active_presenting((presents, boundaries));
    let local_over_budget = vram::local_over_budget_active()
        || vram::local_pressure_active()
        || vram::hard_reclaim_active();
    let severe_pressure = vram::hard_total_pressure_active() || vram::host_phys_low();
    let adaptive_pressure = SCRATCH_PRESSURE.load(Ordering::Relaxed);
    let (cap, keep, idle) = resolve_free_res_policy(
        free_cap,
        two_pass_keep_override(),
        active_presenting,
        local_over_budget,
        severe_pressure,
        adaptive_pressure,
    );
    let hard = severe_pressure || adaptive_pressure >= 2;
    let (keep, keep_bytes) = keep_limits(hard, keep, hard_keep_now());
    let mut free = FREE_RES.lock().unwrap();
    free.presents = presents.max(boundaries);
    free.cap = cap;
    free.keep = keep;
    free.keep_bytes = keep_bytes;
    (free, idle)
}

pub(super) static TWO_PASS_LIST_COUNT: AtomicU64 = AtomicU64::new(0);
pub(super) static TWO_PASS_LISTS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
pub(super) static TWO_PASS_QUEUES_LOGGED: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
pub(super) static FENCED_RES: Mutex<VecDeque<FencedBatch>> = Mutex::new(VecDeque::new());
pub(super) static FENCED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Two-pass buffers left by a retired recording, waiting on the GPU fence mark(s) from the
/// submit(s) of that command list before returning to `FREE_RES`.
pub(super) struct FencedBatch {
    pub(super) marks: Vec<(ID3D12Fence, u64)>,
    pub(super) bytes: u64,
    pub(super) bufs: Vec<TwoPassBuf>,
}

/// Record that `list` holds two-pass buffers in this recording so `two_pass_submitted` only
/// inspects submits touching two-pass command lists.
pub(super) fn track_two_pass_list(list: usize) {
    let mut g = TWO_PASS_LISTS.lock().unwrap();
    let set = g.get_or_insert_with(HashSet::new);
    if set.insert(list) {
        TWO_PASS_LIST_COUNT.store(set.len() as u64, Ordering::Release);
    }
}

/// Drop `list` from `TWO_PASS_LISTS` when its recording ends or is destroyed.
pub(super) fn untrack_two_pass_list(list: usize) {
    if TWO_PASS_LIST_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut g = TWO_PASS_LISTS.lock().unwrap();
    if let Some(set) = g.as_mut() {
        if set.remove(&list) {
            TWO_PASS_LIST_COUNT.store(set.len() as u64, Ordering::Release);
        }
    }
}

/// Mark whether `this` can track two-pass lifetimes via queue submit fences.
pub(super) fn mark_two_pass_tracking(this: *mut c_void, untracked_out: &mut bool) {
    if !super::super::alloc_pool::enabled() || super::super::list_x::tracked_list_type(this) == Some(D3D12_COMMAND_LIST_TYPE_BUNDLE) {
        *untracked_out = true;
    }
}

pub(super) fn record_queue_fence(marks: &mut Vec<(usize, ID3D12Fence, u64)>, queue: usize, fence: &ID3D12Fence, value: u64) {
    if let Some((_, _, recorded)) = marks.iter_mut().find(|(q, f, _)| *q == queue && f.as_raw() == fence.as_raw()) {
        // Concurrent submit callbacks can arrive out of Signal order.
        *recorded = (*recorded).max(value);
    } else {
        marks.push((queue, fence.clone(), value));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FenceState {
    Pending,
    Completed,
    Removed,
}

/// D3D12 returns `u64::MAX` from `GetCompletedValue()` on device removal; treat that sentinel
/// as `Removed` so outstanding work cannot look complete and re-enter the free pool.
pub(super) unsafe fn fence_state(fence: &ID3D12Fence, target: u64) -> FenceState {
    let value = super::super::real::fence_completed(fence);
    if value == u64::MAX {
        FenceState::Removed
    } else if value >= target {
        FenceState::Completed
    } else {
        FenceState::Pending
    }
}

/// `lists` were just submitted on `queue` (`alloc_pool::executed` outside `alloc_pool::STATE`).
/// Attach the queue fence mark to any recording holding two-pass buffers; when `fence` is `None`,
/// mark those recordings untracked so they fall back to allocator/age holding.
pub(in crate::hle::d3d12x) unsafe fn two_pass_submitted(queue: *mut c_void, fence: Option<&ID3D12Fence>, value: u64, lists: &[*mut c_void]) {
    if TWO_PASS_LIST_COUNT.load(Ordering::Acquire) == 0 || lists.is_empty() {
        return;
    }
    let tracked: Vec<*mut c_void> = {
        let g = TWO_PASS_LISTS.lock().unwrap();
        let Some(set) = g.as_ref() else { return };
        lists.iter().copied().filter(|&l| set.contains(&(l as usize))).collect()
    };
    if tracked.is_empty() {
        return;
    }
    let q = queue as usize;
    let check_holders = super::super::dred::dred_ei();
    let mut submit_checks: Vec<(usize, u64, Vec<usize>)> = Vec::new();
    let mut fb_pending = Vec::new();
    let mut learned_devs: Vec<usize> = Vec::new();
    let mut saw_two_pass_buf = false;
    for l in tracked {
        with(l, |s| {
            if check_holders {
                let mut refs = s.ei_refs.clone();
                if let Some(b) = &s.res_buf {
                    refs.push(b.res.as_raw() as usize);
                }
                if let Some(b) = &s.batch_buf {
                    refs.push(b.res.as_raw() as usize);
                }
                for b in &s.res_retired {
                    refs.push(b.res.as_raw() as usize);
                }
                if !refs.is_empty() {
                    submit_checks.push((l as usize, s.serial, refs));
                }
            }
            if !s.fb_uses.is_empty() {
                fb_pending.extend_from_slice(&s.fb_uses);
            }
            let has_shared = s.shared.is_some();
            let has_private = s.res_buf.is_some() || s.batch_buf.is_some() || !s.res_retired.is_empty();
            if !has_private && !has_shared {
                return;
            }
            saw_two_pass_buf = true;
            let dev_key = s
                .shared
                .as_ref()
                .map(|sh| sh.buf.dev)
                .or_else(|| s.res_buf.as_ref().map(|b| b.dev))
                .or_else(|| s.batch_buf.as_ref().map(|b| b.dev))
                .or_else(|| s.res_retired.first().map(|b| b.dev))
                .unwrap_or(0);
            if dev_key != 0 {
                learned_devs.push(dev_key);
            }
            if has_private {
                match fence {
                    Some(f) => record_queue_fence(&mut s.res_marks, q, f, value),
                    None => s.res_untracked = true,
                }
            }
        });
    }
    if check_holders && !submit_checks.is_empty() {
        check_submitted(q, value, &submit_checks);
    }
    if q != 0 && two_pass_shared() && (!two_pass_batch() || two_pass_defer()) && super::super::alloc_pool::enabled() {
        for dev_key in learned_devs {
            note_two_pass_queue_use(dev_key, q);
        }
    }
    if saw_two_pass_buf && q != 0 {
        let first = TWO_PASS_QUEUES_LOGGED
            .lock()
            .unwrap()
            .get_or_insert_with(HashSet::new)
            .insert(q);
        if first {
            crate::xlog_info!(
                "D3D12.X: command queue q{} (type {}) first received a list holding two-pass buffers (raw {q:#x})",
                super::super::list_x::queue_id(q),
                super::super::list_x::queue_type_str(q)
            );
        }
    }
    if !fb_pending.is_empty() {
        let fb_fence = fence.map(|f| (f, value));
        for (dev_key, fb_slot, cap, _generation) in fb_pending {
            mark_indirect_feedback_used(dev_key, fb_slot, cap, q, fb_fence);
        }
    }
}

/// A two-pass buffer (records or argument scratch), its bytes, its device, and (under
/// `UCL_DRED_EI=1`) its `gpu_history` id and let-go path tag.
pub(super) struct TwoPassBuf {
    pub(super) res: ID3D12Resource,
    pub(super) bytes: u64,
    pub(super) dev: usize,
    pub(super) id: u64,
    pub(super) path: Option<&'static str>,
}

impl TwoPassBuf {
    /// A new buffer of `bytes`, if the two-pass buffers alive stay within `two_pass_cap` with it
    /// (the free ones in `FREE_RES` go first to make room, when they are enough). Past it: an
    /// error, and the draw that asked is skipped.
    #[cfg(test)]
    pub(super) unsafe fn make(dev: &ID3D12Device, bytes: u64, what: &str) -> Result<Self, String> {
        let cap = two_pass_cap();
        match Self::try_make_with_cap(dev, bytes, what, cap)? {
            Some(b) => Ok(b),
            None => Err(refuse_two_pass(what, bytes, cap, cap)),
        }
    }

    pub(super) unsafe fn try_make_with_cap(dev: &ID3D12Device, bytes: u64, what: &str, cap: u64) -> Result<Option<Self>, String> {
        let _def_span = super::super::barrier_stats::title_other_span(
            super::super::barrier_stats::TitleOtherPart::DefDraw,
        );
        if !reserve(&TWO_PASS[TP_ALIVE], bytes, cap) {
            reclaim_fenced();
            if !reserve(&TWO_PASS[TP_ALIVE], bytes, cap) {
                // (counted with `FREE_RES` locked, so its bytes are in the load; none go when they
                // cannot make the room: the draw is skipped either way, and the recordings after it
                // can still take them)
                let gone = {
                    let mut free = FREE_RES.lock().unwrap();
                    let over = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed).saturating_add(bytes).saturating_sub(cap);
                    free.take_room(over)
                };
                // (the GPU is done with those: let go outside the lock)
                let made_room = gone.is_some();
                let_go_tagged(gone.unwrap_or_default(), "make room (take_room)");
                if !made_room || !reserve(&TWO_PASS[TP_ALIVE], bytes, cap) {
                    return Ok(None);
                }
            }
        }
        let res = match default_uav_buffer(dev, bytes, what) {
            Ok(r) => r,
            Err(e) => {
                TWO_PASS[TP_ALIVE].fetch_sub(bytes, Ordering::Relaxed);
                return Err(e);
            }
        };
        note_two_pass(TP_MADE);
        let dev_key = dev.as_raw() as usize;
        let id = if super::super::dred::dred_ei() {
            super::super::gpu_history::number(res.as_raw() as usize).unwrap_or(0)
        } else {
            0
        };
        Ok(Some(TwoPassBuf { res, bytes, dev: dev_key, id, path: None }))
    }
}

pub(super) fn refuse_two_pass(what: &str, bytes: u64, cap: u64, total_cap: u64) -> String {
    note_two_pass(TP_REFUSED);
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        if cap < total_cap {
            crate::xlog_warn!(
                "D3D12.X: a {what} of {} KiB would take the two-pass buffers alive past the {} MiB record cap ({} MiB total, UCL_TWO_PASS_MB): its draw is skipped",
                bytes >> 10,
                cap >> 20,
                total_cap >> 20,
            );
        } else {
            crate::xlog_warn!(
                "D3D12.X: a {what} of {} KiB would take the two-pass buffers alive past {} MiB (UCL_TWO_PASS_MB): its draw is skipped",
                bytes >> 10,
                cap >> 20,
            );
        }
    }
    two_pass_full(cap, total_cap)
}

/// (the figure in parentheses: the cap moves with the video memory's budget, see `indirect_skip_to_log`)
pub(super) fn two_pass_full(cap: u64, total_cap: u64) -> String {
    if cap < total_cap {
        format!("the two-pass buffers alive are at their cap ({} MiB record cap of {} MiB, UCL_TWO_PASS_MB)", cap >> 20, total_cap >> 20)
    } else {
        format!("the two-pass buffers alive are at their cap ({} MiB, UCL_TWO_PASS_MB)", cap >> 20)
    }
}

/// Cap two-pass buffers dynamically to 25% of remaining local VRAM headroom, with a
/// `(local_budget / 32).clamp(256 MiB, 512 MiB)` floor (bounded by `ceiling`) and a
/// `min(local_budget / 4, 2048 MiB)` ceiling. Falls back to 1024 MiB when DXGI budget is unknown.
pub(super) fn budget_two_pass_cap(non_two_pass_used: u64, local_budget: u64) -> u64 {
    if local_budget == 0 {
        return 1024 << 20;
    }
    let ceiling = (local_budget / 4).min(2048 << 20);
    let floor = (local_budget / 32).clamp(256 << 20, 512 << 20).min(ceiling);
    (local_budget.saturating_sub(non_two_pass_used) / 4).clamp(floor, ceiling)
}

/// `UCL_TWO_PASS_NO_MESH=1` (diagnostic): a two-pass DispatchMesh runs its compute pass and
/// leaves out its mesh draw, to tell a GPU hang in one pass from one in the other.
pub(super) fn two_pass_no_mesh() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = no_mesh_from(std::env::var("UCL_TWO_PASS_NO_MESH").ok().as_deref());
        if on {
            crate::xlog_warn!("D3D12.X: two-pass DispatchMesh draws only its compute pass (UCL_TWO_PASS_NO_MESH=1): its mesh draws are left out");
        }
        on
    })
}

pub(super) fn no_mesh_from(env: Option<&str>) -> bool {
    env.is_some_and(|v| v.trim() == "1")
}

/// `UCL_TWO_PASS_SLICE=<groups>` (diagnostic): a two-pass DispatchMesh draws at most this many
/// groups a mesh draw, in slices, to find the size from which a mesh draw hangs the GPU.
pub(super) fn two_pass_slice() -> Option<u32> {
    static MOST: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let most = slice_from(std::env::var("UCL_TWO_PASS_SLICE").ok().as_deref());
        if let Some(m) = most {
            crate::xlog_warn!("D3D12.X: two-pass DispatchMesh draws at most {m} groups a mesh draw (UCL_TWO_PASS_SLICE)");
        }
        most
    })
}

pub(super) fn slice_from(env: Option<&str>) -> Option<u32> {
    env.and_then(|v| v.trim().parse::<u32>().ok()).filter(|&m| m > 0)
}

/// Most bytes of two-pass buffers alive at once (`UCL_TWO_PASS_MB`, else DXGI budget headroom
/// via `budget_two_pass_cap` cached for 250 ms).
pub(super) fn two_pass_cap() -> u64 {
    #[cfg(test)]
    if let Some(cap) = TWO_PASS_CAP_OVERRIDE.with(|c| c.get()) {
        return cap;
    }
    static ENV_CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    if let Some(cap) = *ENV_CAP.get_or_init(|| {
        std::env::var("UCL_TWO_PASS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb.saturating_mul(1 << 20))
    }) {
        return cap;
    }
    static CACHED: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);
    let now = std::time::Instant::now();
    if let Ok(g) = CACHED.try_lock() {
        if let Some((at, cap)) = *g {
            if now.saturating_duration_since(at) < std::time::Duration::from_millis(250) {
                return cap;
            }
        }
    }
    let cap = super::super::real::video_memory().map_or(1024 << 20, |(used, _, budget)| {
        let non_tp = used.saturating_sub(TWO_PASS[TP_ALIVE].load(Ordering::Relaxed));
        budget_two_pass_cap(non_tp, budget)
    });
    if let Ok(mut g) = CACHED.try_lock() {
        *g = Some((now, cap));
    }
    cap
}

/// `bytes` more counted in `alive` if it stays within `cap` (whether it did).
pub(super) fn reserve(alive: &AtomicU64, bytes: u64, cap: u64) -> bool {
    let mut a = alive.load(Ordering::Relaxed);
    loop {
        let Some(n) = a.checked_add(bytes).filter(|&n| n <= cap) else { return false };
        match alive.compare_exchange_weak(a, n, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(now) => a = now,
        }
    }
}

impl TwoPassBuf {
    /// Its resource, the buffer counted as gone.
    fn into_resource(self) -> ID3D12Resource {
        self.res.clone()
    }
}

pub(super) fn end_path(path: Option<&'static str>) -> &'static str {
    path.unwrap_or("dropped in place")
}

impl Drop for TwoPassBuf {
    fn drop(&mut self) {
        TWO_PASS[TP_ALIVE].fetch_sub(self.bytes, Ordering::Relaxed);
        note_two_pass(TP_GONE);
        if super::super::dred::dred_ei() {
            let path = end_path(self.path);
            if self.id != 0 {
                super::super::gpu_history::note_let_go(self.id, path);
            }
            unsafe { on_let_go(self.res.as_raw() as usize, path) };
        }
    }
}

/// Two-pass buffers made, taken again from `FREE_RES`, let go, alive bytes, refused past cap,
/// indirect clamp / direct cut counts and dropped groups, fence waits / timeouts, and shrunk
/// record buffers.
pub(super) static TWO_PASS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
pub(super) const TP_MADE: usize = 0;
pub(super) const TP_REUSED: usize = 1;
pub(super) const TP_GONE: usize = 2;
pub(super) const TP_ALIVE: usize = 3;
pub(super) const TP_REFUSED: usize = 4;
pub(super) const TP_INDIRECT_CLAMPED: usize = 5;
pub(super) const TP_INDIRECT_GROUPS_DROPPED: usize = 6;
pub(super) const TP_WAITED: usize = 7;
pub(super) const TP_WAIT_TIMEOUTS: usize = 8;
pub(super) const TP_SHRUNK: usize = 9;
pub(super) const TP_DIRECT_CUT: usize = 10;
pub(super) const TP_DIRECT_GROUPS_DROPPED: usize = 11;

/// One more of `TWO_PASS[k]`.
pub(super) fn note_two_pass(k: usize) {
    note_two_pass_add(k, 1);
}

/// Add `delta` to `TWO_PASS[k]`. Logged at most every 2 s while they change (always: each buffer
/// made or let go is the driver's memory manager at work, in video memory that may be short).
pub(super) fn note_two_pass_add(k: usize, delta: u64) {
    use std::sync::atomic::AtomicI64;
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST: AtomicI64 = AtomicI64::new(i64::MIN);
    TWO_PASS[k].fetch_add(delta, Ordering::Relaxed);
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as i64;
    let last = LAST.load(Ordering::Relaxed);
    if now < last.saturating_add(2000) {
        return;
    }
    // (a buffer is let go while `FREE_RES` is locked on this thread too: no line then, the next
    // change logs)
    let Ok(free) = FREE_RES.try_lock() else { return };
    let (kept, kept_bytes) = (free.free.len(), free.bytes);
    drop(free);
    // (what waits for allocator resets, and for time: bytes that stay there hold the cap; tried
    // only, as `FREE_RES`)
    let Ok(held) = ALLOC_RES.try_lock() else { return };
    let held_bytes: u64 = held.as_ref().map_or(0, |m| m.values().flatten().map(|b| b.bytes).sum());
    drop(held);
    let Ok(unknown) = UNKNOWN_RES.try_lock() else { return };
    let unknown_bytes = unknown.bytes;
    drop(unknown);
    let fenced_bytes = FENCED_BYTES.load(Ordering::Relaxed);
    if LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let [made, reused, gone, alive, refused, clamped, clamped_groups, waited, wait_timeouts, shrunk, direct_cut, direct_dropped] =
        std::array::from_fn(|i| TWO_PASS[i].load(Ordering::Relaxed));
    crate::xlog_info!(
        "D3D12.X: two-pass buffers: {made} made, {reused} taken again, {gone} let go; {} alive ({} MiB), {kept} of them kept for reuse ({} MiB), {} MiB waiting for GPU fences, {} MiB waiting for allocator resets, {} MiB for no known allocator; {refused} not made past {} MiB (UCL_TWO_PASS_MB); {clamped} indirect cmds clamped ({clamped_groups} groups dropped), {direct_cut} direct cut ({direct_dropped} groups dropped), {waited} waited ({wait_timeouts} timed out), {shrunk} shrunk",
        made.saturating_sub(gone),
        alive >> 20,
        kept_bytes >> 20,
        fenced_bytes >> 20,
        held_bytes >> 20,
        unknown_bytes >> 20,
        two_pass_cap() >> 20
    );
}

/// Two-pass buffers made, taken again and let go so far.
pub(in crate::hle::d3d12x) fn two_pass_counts() -> [u64; 3] {
    [TP_MADE, TP_REUSED, TP_GONE].map(|k| TWO_PASS[k].load(Ordering::Relaxed))
}

pub(super) fn hold_res_until_reset(allocator: usize, mut bufs: Vec<TwoPassBuf>) {
    if bufs.is_empty() {
        return;
    }
    if allocator == 0 {
        let over = UNKNOWN_RES.lock().unwrap().hold(std::time::Instant::now(), bufs.into_iter().map(|b| (b.bytes, b)).collect());
        if over > 0 {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: two-pass buffers of recordings with no known allocator past {} MiB: {over} of the oldest let go early", UNKNOWN_RES_CAP >> 20);
            }
        }
        return;
    }
    ALLOC_RES.lock().unwrap().get_or_insert_with(HashMap::new).entry(allocator).or_default().append(&mut bufs);
}

#[cfg(test)]
pub(super) fn put_free_bufs(bufs: Vec<TwoPassBuf>) {
    put_free_bufs_tagged(bufs, "free pool idle/over cap");
}

pub(super) fn put_free_bufs_tagged(bufs: Vec<TwoPassBuf>, path: &'static str) {
    let_go_tagged(add_free_bufs(bufs), path);
}

#[cfg(test)]
pub(super) fn let_go(bufs: Vec<TwoPassBuf>) {
    let_go_tagged(bufs, "test let_go");
}

/// `bufs` go: counted so now, and released by the late-release thread (a recording is a title's
/// thread, and a free can stand in the driver for long).
pub(super) fn let_go_tagged(bufs: Vec<TwoPassBuf>, path: &'static str) {
    for mut b in bufs {
        let dev = b.dev;
        let bytes = b.bytes;
        b.path = Some(path);
        super::super::real::claim_committed_default(b.res.as_raw() as usize, super::super::real::CommittedOwner::LetGo);
        let r = b.into_resource();
        super::super::late_release::let_go_with_bytes("a two-pass buffer", r, dev, bytes);
    }
}

/// `bufs` into `FREE_RES`: those that go for them, for the caller to `let_go` outside its locks.
pub(super) fn add_free_bufs(bufs: Vec<TwoPassBuf>) -> Vec<TwoPassBuf> {
    if bufs.is_empty() {
        return Vec::new();
    }
    if super::super::dred::dred_ei() {
        note_freed(&bufs);
    }
    #[cfg(test)]
    tests::BEFORE_FREE.with_borrow(|f| if let Some(f) = f { f() });
    let free_cap = two_pass_cap().min(FREE_RES_CAP);
    let (mut free, idle) = free_res_with_policy(free_cap);
    let now = std::time::Instant::now();
    let mut gone = free.take_idle(now, idle);
    for b in bufs {
        gone.extend(free.put(now, b.bytes, b.dev, b));
    }
    gone
}

#[cfg(test)]
mod healthy_reuse_tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn adaptive_scratch_cannot_raise_a_cap_or_retain_inflight_work() {
        let mb = 1u64 << 20;
        assert_eq!(idle_policy(1024 * mb, 240, 0), (1024 * mb, 240));
        assert_eq!(idle_policy(1024 * mb, 240, 1), (256 * mb, 8));
        assert_eq!(idle_policy(1024 * mb, 240, 2), (64 * mb, 0));
        assert_eq!(idle_policy(16 * mb, 1, 1), (16 * mb, 1));
        let mut pool = FreePool::new(1024 * mb);
        let now = Instant::now();
        assert!(pool.put(now, 128 * mb, 1, 1usize).is_empty());
        pool.cap = idle_policy(1024 * mb, 240, 2).0;
        assert_eq!(pool.put(now, 32 * mb, 1, 2), vec![1]);
        assert_eq!(pool.take(1, 32 * mb, 32 * mb), Some(2));
    }

    #[test]
    fn healthy_two_pass_keep_extends_reuse_and_drops_to_zero_under_vram_pressure() {
        assert_eq!(effective_two_pass_keep(None, false, false), 0);
        assert_eq!(effective_two_pass_keep(None, true, false), HEALTHY_KEEP_PRESENTS);
        assert_eq!(effective_two_pass_keep(Some(0), true, false), 0);
        assert_eq!(effective_two_pass_keep(Some(12), false, false), 12);
        // Under VRAM pressure, retention always collapses to 0 immediately.
        assert_eq!(effective_two_pass_keep(None, true, true), 0);
        assert_eq!(effective_two_pass_keep(Some(500), true, true), 0);

        let t0 = Instant::now();
        let mib = 1u64 << 20;
        let mut pool: FreePool<u32> = FreePool::new(FREE_RES_CAP);
        pool.presents = 10;
        pool.keep = effective_two_pass_keep(None, true, false);
        assert!(pool.put(t0, 4 * mib, 1, 42).is_empty());

        // Healthy VRAM: buffer survives slow-frame gaps well past 2 s `FREE_RES_IDLE` for reuse.
        pool.presents = 25;
        assert!(pool.take_idle(t0 + Duration::from_secs(10), FREE_RES_IDLE).is_empty());
        assert_eq!(pool.take(1, 4 * mib, 4 * mib), Some(42));

        // Re-park at `t0`, then verify VRAM pressure immediately expires idle buffers on `HARD_IDLE`
        // AND `drain_all` (used by `drain_free_res` / `reclaim_under_pressure`) reclaims 100% at t0.
        assert!(pool.put(t0, 4 * mib, 1, 77).is_empty());
        assert!(pool.put(t0, 8 * mib, 1, 88).is_empty());
        pool.keep = effective_two_pass_keep(None, true, true);
        let pressure_idle = effective_free_res_idle(true);
        assert!(pool.take_idle(t0 + pressure_idle - Duration::from_millis(1), pressure_idle).is_empty());
        assert_eq!(pool.take_idle(t0 + pressure_idle, pressure_idle), vec![77, 88]);
        assert_eq!((pool.bytes, pool.free.len()), (0, 0));

        // Fresh buffers under healthy keep still drain 100% immediately on `drain_all()`.
        pool.keep = effective_two_pass_keep(None, true, false);
        assert!(pool.put(t0, 4 * mib, 1, 91).is_empty());
        assert!(pool.put(t0, 8 * mib, 1, 92).is_empty());
        let (drained, freed) = pool.drain_all();
        assert_eq!(drained, vec![91, 92]);
        assert_eq!(freed, 12 * mib);
        assert_eq!((pool.bytes, pool.free.len()), (0, 0));
    }

    /// Pressure 2, frames of 800 ms, 16 blocks a frame, two frames not done on the GPU, and the
    /// reclaim worker at every fifth frame: the blocks made for the first frames go round. What no
    /// frame takes goes after 3 presents, and past 8 MiB as soon as it is idle.
    #[test]
    fn hard_pressure_keeps_the_blocks_the_next_frames_take() {
        assert_eq!(hard_keep(3, None, true), 3);
        assert_eq!(hard_keep(3, None, false), 0);
        assert_eq!(hard_keep(3, Some(0), true), 0);
        assert_eq!(hard_keep(0, Some(240), true), 0);
        assert_eq!(keep_limits(false, 240, 3), (240, u64::MAX));
        const BLOCK: u64 = 256 << 10;
        let slow = Duration::from_millis(800);
        let mut now = Instant::now();
        let mut run = |hard: u64, worker: bool| {
            let (cap, keep, idle) = resolve_free_res_policy(FREE_RES_CAP, None, true, true, false, 2);
            let mut pool: FreePool<u32> = FreePool::new(cap);
            (pool.keep, pool.keep_bytes) = keep_limits(true, keep, hard);
            let (mut made, mut per_frame) = (0, Vec::new());
            let mut on_gpu = std::collections::VecDeque::new();
            for frame in 0..40 {
                pool.presents += 1;
                now += slow;
                pool.take_idle(now, idle);
                if worker && frame % 5 == 4 {
                    pool.take_all_but(now, hard, HARD_KEEP_BYTES);
                }
                let before = made;
                let bufs: Vec<u32> = (0..16).map(|_| pool.take(1, BLOCK, BLOCK).unwrap_or_else(|| { made += 1; made })).collect();
                per_frame.push(made - before);
                on_gpu.push_back(bufs);
                if on_gpu.len() > 2 {
                    for b in on_gpu.pop_front().unwrap() {
                        assert!(pool.put(now, BLOCK, 1, b).is_empty());
                    }
                }
            }
            (per_frame, pool, idle)
        };
        for worker in [false, true] {
            let (per_frame, ..) = run(0, worker);
            assert!(per_frame.iter().all(|&n| n == 16), "UCL_TWO_PASS_HARD_KEEP=0: as it was, {per_frame:?}");
            let (per_frame, ..) = run(HARD_KEEP_PRESENTS, worker);
            assert_eq!(per_frame[..3], [16; 3]);
            assert!(per_frame[3..].iter().all(|&n| n == 0), "worker {worker}: {per_frame:?}");
        }

        // (frames that need 5 leave the other 11: they go at the third present)
        let (_, mut pool, idle) = run(HARD_KEEP_PRESENTS, false);
        for k in 1..=3 {
            pool.presents += 1;
            now += slow;
            assert_eq!(pool.take_idle(now, idle).len(), if k == 3 { 11 } else { 0 }, "present {k}");
            let used: Vec<u32> = (0..5).map(|_| pool.take(1, BLOCK, BLOCK).unwrap()).collect();
            for b in used {
                pool.put(now, BLOCK, 1, b);
            }
        }
        for b in 100..140 {
            pool.put(now, BLOCK, 1, b);
        }
        assert_eq!(pool.take_idle(now + idle, idle).len(), 45 - 32);
        assert_eq!(pool.bytes, HARD_KEEP_BYTES);
    }

    #[test]
    fn the_reclaim_worker_leaves_what_the_next_frames_take() {
        let mib = 1u64 << 20;
        let t = Instant::now();
        let mut pool: FreePool<u32> = FreePool::new(1 << 30);
        (pool.keep, pool.presents) = (240, 10);
        pool.put(t, 4 * mib, 1, 1);
        pool.presents = 12;
        for b in [2, 3, 4] {
            pool.put(t, 4 * mib, 1, b);
        }
        assert!(pool.take_all_but(t, 3, 16 * mib).is_empty());
        pool.presents = 13;
        assert_eq!(pool.take_all_but(t, 3, 16 * mib), vec![1]);
        assert_eq!(pool.take_all_but(t, 3, 8 * mib), vec![2]);
        assert_eq!((pool.keep, pool.keep_bytes), (240, u64::MAX), "the policy stays");
        assert_eq!(pool.take_all_but(t, 0, 8 * mib), vec![3, 4], "UCL_TWO_PASS_HARD_KEEP=0: all, as it was");
        assert_eq!(pool.bytes, 0);
    }

    #[test]
    fn local_over_budget_keeps_64mib_working_set_across_slow_frames_while_severe_and_drain_reclaim() {
        let mib = 1u64 << 20;
        let hard_idle = super::super::super::vram::HARD_IDLE;

        // 1. Healthy VRAM: full cap, HEALTHY_KEEP_PRESENTS, FREE_RES_IDLE.
        assert_eq!(
            resolve_free_res_policy(512 * mib, None, true, false, false, 0),
            (512 * mib, HEALTHY_KEEP_PRESENTS, FREE_RES_IDLE)
        );
        // 2. Adaptive soft without local over-budget: Codex's 256 MiB / 8 presents tier.
        assert_eq!(
            resolve_free_res_policy(512 * mib, None, true, false, false, 1),
            (256 * mib, 8, FREE_RES_IDLE)
        );
        // 3. Ordinary local over-budget under BOTH UCL_ADAPTIVE_SCRATCH=0 (adaptive=0) and =1
        //    (adaptive=1): bounded 64 MiB / 8 presents working set, HARD_IDLE once past 8 presents.
        for adaptive in [0u64, 1] {
            assert_eq!(
                resolve_free_res_policy(512 * mib, None, true, true, false, adaptive),
                (OVER_BUDGET_KEEP_BYTES, OVER_BUDGET_KEEP_PRESENTS, hard_idle)
            );
            // Never raises a smaller free_cap or explicit UCL_TWO_PASS_KEEP=0 / non-presenting 0.
            assert_eq!(
                resolve_free_res_policy(32 * mib, Some(4), true, true, false, adaptive),
                (32 * mib, 4, hard_idle)
            );
            assert_eq!(
                resolve_free_res_policy(512 * mib, Some(0), true, true, false, adaptive),
                (OVER_BUDGET_KEEP_BYTES, 0, hard_idle)
            );
            assert_eq!(
                resolve_free_res_policy(512 * mib, None, false, true, false, adaptive),
                (OVER_BUDGET_KEEP_BYTES, 0, hard_idle)
            );
        }
        // 4. Severe total/host pressure or adaptive hard (pressure >= 2): 64 MiB cap, 0 extra presents.
        assert_eq!(
            resolve_free_res_policy(512 * mib, None, true, true, true, 0),
            (OVER_BUDGET_KEEP_BYTES, 0, hard_idle)
        );
        assert_eq!(
            resolve_free_res_policy(512 * mib, None, true, false, false, 2),
            (OVER_BUDGET_KEEP_BYTES, 0, hard_idle)
        );

        // 5. Behavioral pool simulation: under local over-budget at 2 FPS (500 ms/frame > 250 ms
        //    HARD_IDLE), a <= 64 MiB working set survives consecutive slow frames for reuse, excess
        //    above 64 MiB trims immediately, idle buffers expire after 8 presents, and explicit OOM
        //    `drain_all()` still releases 100% down to 0 MiB immediately.
        let t0 = Instant::now();
        let (cap, keep, idle) = resolve_free_res_policy(512 * mib, None, true, true, false, 0);
        let mut pool: FreePool<u32> = FreePool::new(512 * mib);
        pool.presents = 100;
        // Start with 96 MiB (three 32 MiB buffers) accumulated while healthy, then apply over-budget policy.
        assert!(pool.put(t0, 32 * mib, 1, 1).is_empty());
        assert!(pool.put(t0, 32 * mib, 1, 2).is_empty());
        assert!(pool.put(t0, 32 * mib, 1, 3).is_empty());
        pool.cap = cap;
        pool.keep = keep;
        // Excess above 64 MiB trims oldest buffer #1 immediately, leaving 64 MiB working set (#2, #3).
        assert_eq!(pool.trim_to_cap(), vec![1]);
        assert_eq!(pool.bytes, 64 * mib);

        // Slow frame (+500 ms > 250 ms HARD_IDLE, +1 present < 8): working set stays intact for reuse!
        pool.presents = 101;
        assert!(
            pool.take_idle(t0 + Duration::from_millis(500), idle).is_empty(),
            "<= 64 MiB working set must survive slow frames under ordinary local over-budget"
        );
        assert_eq!(pool.take(1, 32 * mib, 32 * mib), Some(3));
        assert!(pool.put(t0 + Duration::from_millis(500), 32 * mib, 1, 3).is_empty());

        // Buffer #2 (unused since present 100) expires cleanly at present 108 (8 presents >= 8),
        // while recently-reused buffer #3 (present 101, 7 presents elapsed) remains available!
        pool.presents = 108;
        assert_eq!(pool.take_idle(t0 + Duration::from_secs(4), idle), vec![2]);
        assert_eq!(pool.bytes, 32 * mib);

        // Explicit OOM reclaim (`drain_free_res` -> `drain_all`) immediately drains to 0 MiB.
        let (drained, freed) = pool.drain_all();
        assert_eq!(drained, vec![3]);
        assert_eq!(freed, 32 * mib);
        assert_eq!((pool.bytes, pool.free.len()), (0, 0));
    }
}

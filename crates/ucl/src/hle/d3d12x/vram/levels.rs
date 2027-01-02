//! Page-table eligibility policy, per-mip-level residency (`Levels`), and texel/touch accounting.

use super::*;

/// bytes of a page – of the title's addresses and of a tile
pub(super) const PAGE: usize = 0x1_0000;
/// default pages of a video-memory pool heap (64 MiB) on >= 9 GiB DXGI local budget
pub(super) const POOL_PAGES: u32 = 1024;
/// medium pool heap (32 MiB) on native Windows adapters with < 9 GiB DXGI local budget
pub(super) const LOW_VRAM_POOL_PAGES: u32 = 512;
/// smaller pool heap (16 MiB) under Wine
pub(super) const WINE_POOL_PAGES: u32 = 256;
/// fine-grained pool heap (4 MiB) on very tight (< 6.5 GiB) native Windows budgets
pub(super) const TIGHT_VRAM_POOL_PAGES: u32 = 64;
/// DXGI local budget threshold below which native Windows defaults to 32 MiB pools (9 GiB)
pub(super) const LOW_VRAM_BUDGET_BYTES: u64 = 9 << 30;
/// DXGI local budget threshold below which native Windows defaults to 4 MiB pools (6.5 GiB)
pub(in crate::hle::d3d12x) const TIGHT_VRAM_BUDGET_BYTES: u64 = (13 << 30) / 2;
/// DXGI local budget threshold (6 GiB) at or below which native Windows defaults to tightening
/// target-pool slack (idle + cooling + partial free tiles) via `UCL_TARGET_SLACK_CAP_MB`.
pub(super) const TARGET_SLACK_TIGHT_BUDGET_BYTES: u64 = 6_144 << 20;
/// Default target-pool slack cap (128 MiB) on tight (`<= 6 GiB`) native Windows VRAM budgets.
pub(super) const DEFAULT_TARGET_SLACK_CAP_MB: usize = 128;

/// Resolve `UCL_TARGET_SLACK_CAP_MB` (bytes; `0` = unbounded) from env, Wine/PS5 flag, and
/// adapter OS local VRAM budget:
/// - Explicit `"0"` / `"off"` / `"false"` disables the cap (`0`).
/// - Explicit positive integer MiB sets that exact cap in bytes.
/// - Unset defaults to `128 MiB` when `!under_wine` and `local_vram_budget` is `<= 6,144 MiB`
///   (`> 0`); unbounded (`0`) on `> 6 GiB` VRAM or Wine/PS5.
pub(super) fn parse_target_slack_cap_bytes(
    env: Option<&str>,
    under_wine: bool,
    local_vram_budget: Option<u64>,
) -> usize {
    if let Some(raw) = env.map(str::trim).filter(|s| !s.is_empty()) {
        if raw == "0" || raw.eq_ignore_ascii_case("off") || raw.eq_ignore_ascii_case("false") {
            return 0;
        }
        if let Ok(mb) = raw.parse::<usize>() {
            return mb.saturating_mul(1 << 20);
        }
    }
    if !under_wine
        && local_vram_budget.is_some_and(|b| b > 0 && b <= TARGET_SLACK_TIGHT_BUDGET_BYTES)
    {
        DEFAULT_TARGET_SLACK_CAP_MB << 20
    } else {
        0
    }
}

pub(super) fn resolved_target_slack_cap_bytes_for(dev: Option<&ID3D12Device>) -> usize {
    let env = std::env::var("UCL_TARGET_SLACK_CAP_MB").ok();
    let under_wine = crate::util::under_wine();
    let budget = if env.as_deref().map(str::trim).is_some_and(|s| !s.is_empty()) || under_wine {
        None
    } else {
        super::super::memory_report::local_vram_budget_for(dev)
    };
    parse_target_slack_cap_bytes(env.as_deref(), under_wine, budget)
}
/// default minimum sampled-texture size on Tier-1 Wine hosts before using reserved pages unless
/// aliasing an already-resident page (`u64::MAX` = only aliasing sampled textures use reserved
/// pages unless Tier-1 shared-zero-tile lazy mip-level residency is active)
pub(super) const WINE_TIER1_SAMPLED_PAGES_MIN_BYTES: u64 = u64::MAX;
/// Minimum size of sampled 2D textures (single-mip, multi-mip, and 2D arrays) routed to Tier-1
/// Minimum texture size (bytes) eligible for Tier-1 Wine lazy residency when
/// `UCL_VRAM_SAMPLED_PAGES_MIN_KB` is unset: on hosts where each `CreateReservedResource` rounds
/// up to a 2 MiB granule and consumes one hardware CPU page table per 2 MiB VA block, packing
/// `< 512 KiB` textures into vkd3d's buddy suballocator saves 4x-16x CPU page tables at modest
/// VRAM cost while `>= 512 KiB` streamed textures still avoid GiBs of unpopulated mip chains.
pub(super) const WINE_TIER1_LAZY_SAMPLED_MIN_BYTES: u64 = 512 * 1024;
/// Elevated minimum size once live Tier-1 lazy reserved textures pass 7/8 of the hard cap:
/// reserve the remaining slots for large `>= 1 MiB` streamed textures while smaller textures
/// suballocate cleanly in the driver's buddy chunks.
pub(super) const WINE_TIER1_LAZY_HIGH_MIN_BYTES: u64 = 1024 * 1024;
/// Default hard cap on concurrently live Tier-1 lazy reserved textures under Wine to preserve
/// hardware CPU page-table headroom for GPU targets, driver buddy chunks, and streaming buffers
/// (override with `UCL_VRAM_TIER1_LAZY_MAX`; `0` disables the cap). With the contiguous multi-tile
/// zero heap or intact driver zero-block superpages, each unpopulated lazy texture consumes one
/// 2 MiB granule (1 hardware CPU page table on PS5) instead of full committed VRAM.
pub(super) const WINE_TIER1_LAZY_MAX_TEXTURES: usize = 8192;
/// Runtime OOM backoff ceiling tightened if `CreateReservedResource` ever returns `E_OUTOFMEMORY`
/// for a sampled texture on Tier 1.
pub(super) static TIER1_LAZY_OOM_CAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
/// a page no target uses any more is kept this long for the next target at its address (with
/// what it holds – a title may make a target again over memory it rendered to)
pub(super) const IDLE: std::time::Duration = std::time::Duration::from_secs(2);
/// Shortened idle-page / idle-arena / idle-buffer eviction window under hard over-budget VRAM
/// pressure (`UCL_HARD_VRAM_RECLAIM`, default on).
pub(in crate::hle::d3d12x) const HARD_IDLE: std::time::Duration = std::time::Duration::from_millis(250);
/// a pool tile given back is not reused before this (the GPU may still be at work on what the
/// title released)
pub(super) const COOL: std::time::Duration = std::time::Duration::from_secs(2);

/// Minimum mip count for a lazy-level sampled texture to participate in mip trimming under
/// VRAM pressure (protects tiny 1-3 mip UI/icon/LUT textures).
pub(super) const MIN_TRIM_MIPS: u32 = 4;
/// Default number of finest mip levels trimmed/clamped under hard over-budget VRAM pressure
/// (`UCL_PRESSURE_MIP_CLAMP`; mip 0 alone is ~75% of a 2D mip chain's VRAM).
pub(super) const DEFAULT_PRESSURE_MIP_CLAMP: u32 = 1;
/// Hard ceiling for `UCL_PRESSURE_MIP_CLAMP` so even aggressive settings preserve coarse mips.
pub(super) const MAX_PRESSURE_MIP_CLAMP: u32 = 4;

pub(super) fn parse_mip_trim_pressure(val: Option<&str>) -> bool {
    match val.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        _ => true,
    }
}

pub(super) fn parse_pressure_mip_clamp(val: Option<&str>) -> u32 {
    match val.map(str::trim).filter(|s| !s.is_empty()) {
        None => DEFAULT_PRESSURE_MIP_CLAMP,
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => 0,
        Some(v) => v
            .parse::<u32>()
            .map(|n| n.min(MAX_PRESSURE_MIP_CLAMP))
            .unwrap_or(DEFAULT_PRESSURE_MIP_CLAMP),
    }
}

#[cfg(test)]
thread_local! {
    static TEST_MIP_TRIM_PRESSURE_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_PRESSURE_MIP_CLAMP: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestMipTrimPressureGuard(Option<bool>);

#[cfg(test)]
impl Drop for TestMipTrimPressureGuard {
    fn drop(&mut self) {
        TEST_MIP_TRIM_PRESSURE_ENABLED.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_mip_trim_pressure_enabled(enabled: bool) -> TestMipTrimPressureGuard {
    let prev = TEST_MIP_TRIM_PRESSURE_ENABLED.with(|c| c.replace(Some(enabled)));
    TestMipTrimPressureGuard(prev)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestPressureMipClampGuard(Option<u32>);

#[cfg(test)]
impl Drop for TestPressureMipClampGuard {
    fn drop(&mut self) {
        TEST_PRESSURE_MIP_CLAMP.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_pressure_mip_clamp(clamp: u32) -> TestPressureMipClampGuard {
    let prev = TEST_PRESSURE_MIP_CLAMP.with(|c| c.replace(Some(clamp.min(MAX_PRESSURE_MIP_CLAMP))));
    TestPressureMipClampGuard(prev)
}

/// Kill switch for general kept-mips trimming under VRAM pressure (`UCL_MIP_TRIM_PRESSURE=0`
/// disables both lossless unread-top-mip trim and hard-pressure mip clamping; default ON).
pub(in crate::hle::d3d12x) fn mip_trim_pressure_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_MIP_TRIM_PRESSURE_ENABLED.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_mip_trim_pressure(std::env::var("UCL_MIP_TRIM_PRESSURE").ok().as_deref());
        if !on {
            crate::xlog_info!("D3D12.X: UCL_MIP_TRIM_PRESSURE=0 - mip trimming under VRAM pressure disabled");
        }
        on
    })
}

fn explicit_pressure_mip_clamp() -> Option<u32> {
    #[cfg(test)]
    if let Some(v) = TEST_PRESSURE_MIP_CLAMP.with(|c| c.get()) {
        return Some(v);
    }
    static CLAMP: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *CLAMP.get_or_init(|| {
        std::env::var("UCL_PRESSURE_MIP_CLAMP")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| parse_pressure_mip_clamp(Some(&v)))
    })
}

/// Number of finest mip levels clamped/skipped under hard over-budget VRAM pressure
/// (`UCL_PRESSURE_MIP_CLAMP`, default `1`; `0` disables hard-pressure clamping while keeping
/// lossless unread-top-mip trim).
pub(in crate::hle::d3d12x) fn pressure_mip_clamp() -> u32 {
    let explicit = explicit_pressure_mip_clamp();
    let depth = if local_budget::extra_mip_pressure() { 2 } else { 0 };
    admission_clamp(explicit, super::super::governor::level(), depth)
}

/// Shared admission clamp policy (Codex Slice D): explicit env override (including `0`) always wins.
pub(super) fn admission_clamp(explicit: Option<u32>, level: super::super::governor::Level, depth: u32) -> u32 {
    explicit.unwrap_or_else(|| pressure_clamp_for(None, level).max(depth.min(MAX_PRESSURE_MIP_CLAMP)))
}

fn pressure_clamp_for(explicit: Option<u32>, level: super::super::governor::Level) -> u32 {
    explicit.unwrap_or(if level == super::super::governor::Level::Critical { 2 } else { DEFAULT_PRESSURE_MIP_CLAMP })
}

/// Size-aware proactive mip-clamp depth for a sampled 2D texture of `(width, height)`:
/// - HARD safety guard: returns `0` whenever `(width < 512 && height < 512)` or thin LUT strip (`min < 64`).
/// - Explicit `UCL_PRESSURE_MIP_CLAMP` (including `0`) ALWAYS wins.
/// - Under proactive `local_pressure_only` (before crossing `local_budget` / `os_budget`), clamps
///   1 mip (`mip 0`, before `min_srv_mip = Some(0)` pins it) on `>= 1024x1024` sampled 2D textures.
/// - Under hard/over-budget pressure, applies `admission_clamp` (`1`, or `2` with
///   `UCL_ADAPTIVE_MIP_PRESSURE=1` / `Critical`) and escalates `>= 4096` textures to 2 mips when
///   still over OS local VRAM budget.
pub(super) fn pressure_clamp_for_dims(
    width: u64,
    height: u32,
    explicit: Option<u32>,
    level: super::super::governor::Level,
    extra_mip_pressure: bool,
    local_pressure_only: bool,
    over_os_budget: bool,
) -> u32 {
    if !is_pressure_clamp_dims_eligible(width, height) {
        return 0;
    }
    if let Some(v) = explicit {
        return v.min(MAX_PRESSURE_MIP_CLAMP);
    }
    if local_pressure_only {
        return if width >= 1024 && u64::from(height) >= 1024 { 1 } else { 0 };
    }
    let depth = if extra_mip_pressure { 2 } else { 0 };
    let base = admission_clamp(None, level, depth);
    if over_os_budget && width.max(u64::from(height)) >= 4096 {
        base.max(2).min(MAX_PRESSURE_MIP_CLAMP)
    } else {
        base
    }
}

fn live_pressure_clamp_for_dims(width: u64, height: u32) -> u32 {
    let explicit = explicit_pressure_mip_clamp();
    let level = super::super::governor::level();
    let hard_or_over = local_budget::hard_reclaim_active()
        || local_budget::local_over_budget_active()
        || level >= super::super::governor::Level::Hard;
    let local_pressure_only = !hard_or_over && local_budget::local_pressure_active();
    let over_os_budget = matches!(
        local_budget::hard_pressure_level(),
        local_budget::HardPressureLevel::LocalOverOsBudget | local_budget::HardPressureLevel::Both
    );
    pressure_clamp_for_dims(
        width,
        height,
        explicit,
        level,
        local_budget::extra_mip_pressure(),
        local_pressure_only,
        over_os_budget,
    )
}

/// Live lazy-level textures with `trimmed_min_mip > 0` (O(1) fast-path gate for SRV clamping).
pub(super) static TRIMMED_TEXTURE_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Live lazy-level textures with `refused_min_mip > 0` after `UCL_LOCAL_BUDGET` refused fine mips.
pub(super) static REFUSED_CLAMP_TEXTURE_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// SRVs clamped due to budget-refused fine mips (`UCL_REFUSED_MIP_CLAMP=1`).
pub(super) static REFUSED_CLAMP_SRVS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Refusals in `map_levels_checked` where zero mip groups remained mapped (`finest_mapped_mip().is_none()`).
pub(super) static ZERO_MAPPED_REFUSALS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Maximum tile count (`4 * 64 KiB = 256 KiB`) eligible for [`PoolBudgetPolicy::CoarseTailEmergency`]
/// when a lazy-level texture currently has zero mapped mips (`!has_any_mapped_mip`), covering both
/// single-tile packed mip tails and multi-tile coarse tails (`n <= 4`).
pub(super) const COARSE_TAIL_EMERGENCY_MAX_TILES: u32 = 4;

/// Choose [`PoolBudgetPolicy`] for a lazy-level mip group of `group_tiles` 64 KiB tiles:
/// widens `CoarseTailEmergency` to cover `1..=COARSE_TAIL_EMERGENCY_MAX_TILES` (`n <= 4`) when
/// the texture currently has zero mapped mips so coarse tails draw from [`COARSE_RESERVE_TILES`]
/// and Layer 4C bounded over-OS quota instead of starving to zero mapped tiles.
#[inline]
pub(super) const fn pool_budget_policy_for_level_group(
    has_any_mapped_mip: bool,
    group_tiles: u32,
) -> PoolBudgetPolicy {
    if !has_any_mapped_mip && group_tiles > 0 && group_tiles <= COARSE_TAIL_EMERGENCY_MAX_TILES {
        PoolBudgetPolicy::CoarseTailEmergency
    } else {
        PoolBudgetPolicy::Normal
    }
}

/// Minimum idle age (ms) since last mip-map / SRV creation / copy-source read before a live
/// tiled texture is considered cold enough for Layer 4B Phase-1 live fine-mip eviction.
pub(super) const LIVE_MIP_EVICT_MIN_COLD_MS: u64 = 1_000;
/// Maximum live tiled textures queued for Phase-1 live fine-mip eviction per pressure pass.
pub(super) const LIVE_MIP_EVICT_MAX_PER_PASS: usize = 8;
pub(super) const LIVE_MIP_EVICT_SRV_CHECK_BATCH: usize = 64;

pub(super) fn select_live_evict_eligible<T, F>(
    candidates: Vec<T>,
    max_per_pass: usize,
    mut is_eligible: F,
) -> Vec<T>
where
    F: FnMut(&T) -> bool,
{
    if max_per_pass == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let mut eligible = Vec::with_capacity(max_per_pass.min(candidates.len()));
    for c in candidates {
        if is_eligible(&c) {
            eligible.push(c);
            if eligible.len() >= max_per_pass {
                break;
            }
        }
    }
    eligible
}
/// Escalated Phase-1 live fine-mip eviction cap per pass while adapter local VRAM strictly
/// exceeds OS `local.Budget` (`UCL_LIVE_MIP_EVICT=1`, opt-in default OFF).
pub(super) const LIVE_MIP_EVICT_OVER_OS_MAX_PER_PASS: usize = 32;
/// Minimum interval between Phase-1 live fine-mip eviction scans so background reclaim never
/// continuously locks `PAGES` + `TRACKED_SRVS` + `SHARED_VIEW_EPOCHS`.
pub(super) const LIVE_MIP_EVICT_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(500);
/// Maximum `SHARED_VIEW_EPOCHS` quiescence drain wait per Phase-1 eviction pass (`<= 4 ms`) so
/// the drain gate never stalls active title submissions.
pub(super) const LIVE_MIP_EVICT_QUIESCE_MAX_WAIT: std::time::Duration = std::time::Duration::from_millis(4);
/// Maximum completed Phase-2 eviction unmaps processed inline per `map_levels_checked` call on
/// the hot texture-upload path (`<= 4` textures / `<= 1 ms`).
pub(super) const MAP_LEVELS_POLL_EVICT_MAX_TEXTURES: usize = 4;
pub(super) const MAP_LEVELS_POLL_EVICT_MAX_WALL: std::time::Duration = std::time::Duration::from_millis(1);

static LAST_LIVE_EVICT_AT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
/// Records whether a mid-frame Phase-1 eviction pass timed out waiting for `SHARED_VIEW_EPOCHS`
/// quiescence so the immediately following quiet `PresentX` drain can run without waiting out the
/// full 500 ms mid-frame cooldown.
static LIVE_EVICT_MIDFRAME_TIMED_OUT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Pure Phase-1 live fine-mip eviction per-pass cap: scales `8 -> 32` while `local > os_budget`
/// (strictly under opt-in `UCL_LIVE_MIP_EVICT=1`), keeping all `< 512x512` / `mips - 3` /
/// `ResourceMinLODClamp` guards unchanged.
#[inline]
pub(super) const fn live_mip_evict_max_per_pass_for(over_os_budget: bool) -> usize {
    if over_os_budget {
        LIVE_MIP_EVICT_OVER_OS_MAX_PER_PASS
    } else {
        LIVE_MIP_EVICT_MAX_PER_PASS
    }
}

#[inline]
pub(super) const fn live_mip_evict_escalated_for(
    over_os_budget: bool,
    dmem_level: super::super::governor::Level,
) -> bool {
    over_os_budget
        || matches!(
            dmem_level,
            super::super::governor::Level::Hard | super::super::governor::Level::Critical
        )
}

#[inline]
pub(super) fn live_mip_evict_local_over_os_budget() -> bool {
    matches!(
        local_budget::hard_pressure_level(),
        local_budget::HardPressureLevel::LocalOverOsBudget
            | local_budget::HardPressureLevel::Both
    )
}

/// Pure wall-clock cooldown check for Phase-1 live fine-mip eviction passes.
#[inline]
pub(super) fn should_run_live_mip_evict(
    last_at: Option<std::time::Instant>,
    now: std::time::Instant,
    min_interval: std::time::Duration,
) -> bool {
    last_at.is_none_or(|t| now.saturating_duration_since(t) >= min_interval)
}

/// Per-cause execution and CPU-budget policy for `trim_levels_under_pressure_with_cause`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TrimLevelsPolicy {
    pub(super) allow_live_evict_phase1: bool,
    pub(super) allow_pool_compact: bool,
    pub(super) phase2_max_textures: usize,
    pub(super) pass12_max_textures: usize,
    pub(super) max_wall: std::time::Duration,
}

/// Resolve per-call work caps for `trim_levels_under_pressure_with_cause`:
/// - `SoftBudget` (render thread inside `GuardedTitleSubmission`, holding
///   `VRAM_COMPACTION_HANDOFF_GATE`): skips `compact_draining_pools` (which would always fail
///   `handoff gate busy`) and skips Phase-1 `begin_live_fine_mip_eviction` (which contends on
///   `SHARED_VIEW_EPOCHS` and rewrites SRVs), bounding inline Phase-2 / Pass-1/2 work to `<= 3 ms`.
/// - `Worker` / `OsTrim` (background thread outside `GuardedTitleSubmission`): allows bounded
///   Phase-1 live fine-mip eviction and draining-pool compaction within a `<= 4 ms` CPU cap.
/// - `Oom` (real driver `E_OUTOFMEMORY`): full recovery budgets.
pub(super) const fn trim_levels_policy_for_cause(cause: ReclaimCause) -> TrimLevelsPolicy {
    match cause {
        ReclaimCause::SoftBudget => TrimLevelsPolicy {
            allow_live_evict_phase1: false,
            allow_pool_compact: false,
            phase2_max_textures: 4,
            pass12_max_textures: 8,
            max_wall: std::time::Duration::from_millis(3),
        },
        ReclaimCause::Worker | ReclaimCause::OsTrim => TrimLevelsPolicy {
            allow_live_evict_phase1: true,
            allow_pool_compact: true,
            phase2_max_textures: 16,
            pass12_max_textures: 32,
            max_wall: std::time::Duration::from_millis(4),
        },
        ReclaimCause::Oom => TrimLevelsPolicy {
            allow_live_evict_phase1: true,
            allow_pool_compact: true,
            phase2_max_textures: usize::MAX,
            pass12_max_textures: usize::MAX,
            max_wall: std::time::Duration::from_millis(100),
        },
    }
}

/// Monotonic process-relative millisecond clock for cold-texture aging in Layer 4B live fine-mip
/// eviction and draining-pool compaction. Never returns `0` so `0` cleanly represents "never set".
pub(super) fn live_evict_clock_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    let start = *EPOCH.get_or_init(std::time::Instant::now);
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX).saturating_add(1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LiveMipEvictMode {
    ExplicitOff,
    Auto,
    ExplicitOn,
}

pub(super) fn parse_live_mip_evict_mode(val: Option<&str>) -> LiveMipEvictMode {
    match val.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => {
            LiveMipEvictMode::ExplicitOn
        }
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => {
            LiveMipEvictMode::ExplicitOff
        }
        _ => LiveMipEvictMode::Auto,
    }
}

pub(super) fn parse_live_mip_evict(val: Option<&str>) -> bool {
    matches!(parse_live_mip_evict_mode(val), LiveMipEvictMode::ExplicitOn)
}

pub(super) fn live_mip_evict_active_for(
    mode: LiveMipEvictMode,
    level: super::super::governor::Level,
) -> bool {
    match mode {
        LiveMipEvictMode::ExplicitOn => true,
        LiveMipEvictMode::ExplicitOff => false,
        LiveMipEvictMode::Auto => level >= super::super::governor::Level::Hard,
    }
}

pub(super) fn should_track_lazy_srv_for_live_evict(
    mode: LiveMipEvictMode,
    governor_acting: bool,
) -> bool {
    match mode {
        LiveMipEvictMode::ExplicitOn => true,
        LiveMipEvictMode::ExplicitOff => false,
        LiveMipEvictMode::Auto => governor_acting,
    }
}

#[cfg(test)]
thread_local! {
    static TEST_LIVE_MIP_EVICT_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestLiveMipEvictGuard(Option<bool>);

#[cfg(test)]
impl Drop for TestLiveMipEvictGuard {
    fn drop(&mut self) {
        TEST_LIVE_MIP_EVICT_ENABLED.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_test_live_mip_evict_enabled(enabled: bool) -> TestLiveMipEvictGuard {
    TestLiveMipEvictGuard(TEST_LIVE_MIP_EVICT_ENABLED.with(|c| c.replace(Some(enabled))))
}

fn live_mip_evict_mode() -> LiveMipEvictMode {
    static MODE: OnceLock<LiveMipEvictMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_live_mip_evict_mode(std::env::var("UCL_LIVE_MIP_EVICT").ok().as_deref());
        match mode {
            LiveMipEvictMode::ExplicitOn => {
                crate::xlog_info!("D3D12.X: UCL_LIVE_MIP_EVICT=1 - 2-phase live fine-mip eviction enabled");
            }
            LiveMipEvictMode::ExplicitOff => {
                crate::xlog_info!("D3D12.X: UCL_LIVE_MIP_EVICT=0 - 2-phase live fine-mip eviction disabled");
            }
            LiveMipEvictMode::Auto => {}
        }
        mode
    })
}

/// Gate for Layer 4B 2-phase live fine-mip eviction under VRAM/direct-memory pressure
/// (`UCL_LIVE_MIP_EVICT`: `1`/`true`/`on` forces ON, `0`/`false`/`off` forces OFF, unset/`auto`
/// engages automatically when `dmem_governor` reaches `Hard` or `Critical`).
pub(super) fn live_mip_evict_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_LIVE_MIP_EVICT_ENABLED.with(|c| c.get()) {
        return v;
    }
    live_mip_evict_active_for(live_mip_evict_mode(), super::super::governor::level())
}

fn live_mip_evict_srv_tracking_active() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_LIVE_MIP_EVICT_ENABLED.with(|c| c.get()) {
        return v;
    }
    should_track_lazy_srv_for_live_evict(
        live_mip_evict_mode(),
        super::super::governor::is_acting(),
    )
}

/// Lock-free per-interval delta tracker for `ZERO_MAPPED_REFUSALS` (Codex #2288).
pub(super) struct ZeroMappedRefusalDeltaTracker {
    prev: std::sync::atomic::AtomicU64,
}

impl ZeroMappedRefusalDeltaTracker {
    pub(super) const fn new() -> Self {
        Self { prev: std::sync::atomic::AtomicU64::new(0) }
    }

    /// Advance the interval baseline to `total` and return `(total, delta_since_prev)`.
    pub(super) fn snapshot_for(&self, total: u64) -> (u64, u64) {
        let prev = self.prev.swap(total, std::sync::atomic::Ordering::AcqRel);
        (total, total.saturating_sub(prev))
    }

    #[cfg(test)]
    pub(super) fn reset(&self, baseline: u64) {
        self.prev.store(baseline, std::sync::atomic::Ordering::Release);
    }
}

static ZERO_MAPPED_REFUSALS_SNAPSHOT_TRACKER: ZeroMappedRefusalDeltaTracker =
    ZeroMappedRefusalDeltaTracker::new();
static LEVEL_LOG_ZERO_REFUSALS_TRACKER: ZeroMappedRefusalDeltaTracker =
    ZeroMappedRefusalDeltaTracker::new();

#[allow(dead_code)]
pub(in crate::hle::d3d12x) fn zero_mapped_refusals() -> u64 {
    ZERO_MAPPED_REFUSALS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Cumulative count of `map_levels_checked` budget refusals that left a texture with zero mapped mips.
#[allow(dead_code)]
pub(super) fn zero_mapped_refusals_total() -> u64 {
    ZERO_MAPPED_REFUSALS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Per-interval `(total, delta_since_last_call)` snapshot of `zero_mapped_refusals` (Codex #2288)
/// for periodic VRAM/residency log output (e.g. `local_budget::status_line`).
pub(super) fn zero_mapped_refusals_snapshot() -> (u64, u64) {
    ZERO_MAPPED_REFUSALS_SNAPSHOT_TRACKER
        .snapshot_for(ZERO_MAPPED_REFUSALS.load(std::sync::atomic::Ordering::Relaxed))
}
/// Cumulative mip-trim diagnostics: `[0]` textures trimmed in reclaim, `[1]` tiles freed in reclaim,
/// `[2]` upload mip groups skipped under pressure, `[3]` SRVs clamped to avoid unmapped mips.
pub(super) static MIP_TRIM_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether SRVs of lazy-level textures whose fine mips were refused by `UCL_LOCAL_BUDGET` clamp
/// `ResourceMinLODClamp` to the finest mapped mip so shaders sample coarse resident mips instead
/// of unmapped zero tiles (default on; `UCL_REFUSED_MIP_CLAMP=0` disables).
pub(in crate::hle::d3d12x) fn refused_mip_clamp_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = match std::env::var("UCL_REFUSED_MIP_CLAMP").ok().as_deref().map(str::trim) {
            Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
            _ => true,
        };
        if !on {
            crate::xlog_info!("D3D12.X: UCL_REFUSED_MIP_CLAMP=0 - budget-refused fine-mip SRV clamping disabled");
        }
        on
    })
}

/// Lock-free check whether any live lazy-level texture currently has a temporary budget-refused
/// fine-mip SRV clamp (`refused_min_mip > 0`).
#[inline]
pub(in crate::hle::d3d12x) fn has_any_refused_mip_clamp() -> bool {
    refused_mip_clamp_enabled()
        && REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed) != 0
}

pub(super) fn parse_tier1_pages(val: Option<&str>) -> bool {
    match val.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        _ => true,
    }
}

/// Whether `Pages` may run on `D3D12_TILED_RESOURCES_TIER_1` hosts (with all tiles eagerly mapped
/// and 3D/depth-stencil routed to arenas). Default on; `UCL_VRAM_PAGES_TIER1=0` restores Tier-2 minimum.
pub(super) fn tier1_pages_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_tier1_pages(std::env::var("UCL_VRAM_PAGES_TIER1").ok().as_deref()))
}

/// On the PS5's RADV under Wine (where `CreateReservedResource` and `FLAG_NULL` back unbound
/// ranges with a driver-managed 2 MiB shared zero block using 2 MiB superpages), avoid eagerly
/// binding unpopulated lazy texture regions onto a separate zero heap. Binding sub-2 MiB
/// regions shatters each 2 MiB superpage into full L1 CPU+GPU hardware page tables, exhausting the
/// process page-table pool across thousands of unpopulated lazy textures.
/// Only there: other Tier-1 drivers do not promise what an unbound tile reads, and even the PS5's
/// zero block reads what was last written to it (one writable block for the whole process), so
/// only read-only sampled textures use it (`sparse` keeps its own zero heap for the title's windows).
/// Default on for the PS5; `UCL_VRAM_TIER1_BIND_ZERO=1` forces explicit zero-heap binding there,
/// `=0` forces the driver zero block on any host.
pub(super) fn tier1_null_tiles_safe_for(env: Option<&str>, ps5: bool) -> bool {
    match env.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => false,
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => true,
        _ => ps5,
    }
}

/// The PS5's RADV through vkd3d-proton: its adapter is named "PS5"
/// (`real::adapter_name`: "PS5 (8160 MiB VRAM), feature level 11_0").
pub(in crate::hle::d3d12x) fn adapter_is_ps5(name: &str) -> bool {
    name == "PS5" || name.starts_with("PS5 (")
}

/// Asked once per device (`Pages::new`), after the device and its adapter's name exist.
pub(super) fn tier1_null_tiles_safe() -> bool {
    tier1_null_tiles_safe_for(
        std::env::var("UCL_VRAM_TIER1_BIND_ZERO").ok().as_deref(),
        crate::util::under_wine() && adapter_is_ps5(&super::super::real::adapter_name()),
    )
}

pub(super) fn pool_pages_for_budget(
    env: Option<&str>,
    under_wine: bool,
    local_budget_bytes: Option<u64>,
) -> u32 {
    if let Some(mb) = env.and_then(|v| v.trim().parse::<u32>().ok()).filter(|&mb| mb > 0) {
        return mb.clamp(4, 256) * 16;
    }
    if under_wine {
        return WINE_POOL_PAGES;
    }
    match local_budget_bytes {
        Some(b) if b > 0 && b < TIGHT_VRAM_BUDGET_BYTES => TIGHT_VRAM_POOL_PAGES,
        Some(b) if b > 0 && b < LOW_VRAM_BUDGET_BYTES => LOW_VRAM_POOL_PAGES,
        _ => POOL_PAGES,
    }
}

#[cfg(test)]
pub(super) fn pool_pages_for(env: Option<&str>, under_wine: bool) -> u32 {
    pool_pages_for_budget(env, under_wine, None)
}

/// Caches the resolved pool heap size (in 64 KiB pages) once a real `ID3D12Device` is observed.
///
/// Pre-device fallback queries (`has_device == false`, e.g. `pages_pool_heap_bytes()` invoked
/// before `Pages::new(dev)`) return the current env/platform fallback WITHOUT populating the
/// cache, so a later `Pages::new(dev)` still queries that adapter's live DXGI local budget and
/// latches the low-VRAM pool size for all subsequent callers.
pub(super) struct PoolPagesCache {
    resolved: std::sync::OnceLock<u32>,
}

impl PoolPagesCache {
    pub(super) const fn new() -> Self {
        Self { resolved: std::sync::OnceLock::new() }
    }

    pub(super) fn resolve(
        &self,
        env: Option<&str>,
        under_wine: bool,
        has_device: bool,
        query_budget: impl FnOnce() -> Option<u64>,
    ) -> u32 {
        if let Some(&cached) = self.resolved.get() {
            return cached;
        }
        let explicit = env.and_then(|v| v.trim().parse::<u32>().ok()).is_some_and(|mb| mb > 0);
        let budget = if !has_device || explicit || under_wine {
            None
        } else {
            query_budget()
        };
        let pages = pool_pages_for_budget(env, under_wine, budget);
        if has_device {
            *self.resolved.get_or_init(|| pages)
        } else {
            pages
        }
    }
}

#[cfg(test)]
static TEST_POOL_PAGES_OVERRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestPoolPagesGuard(u32);

#[cfg(test)]
impl Drop for TestPoolPagesGuard {
    fn drop(&mut self) {
        TEST_POOL_PAGES_OVERRIDE.store(self.0, std::sync::atomic::Ordering::Release);
    }
}

/// Temporarily override `resolved_pool_pages_for` across threads (including background reclaim
/// workers) so unit tests that depend on a specific `pages_pool_heap_bytes` stay deterministic
/// on GPUs with different DXGI local budgets. Restored on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_pool_pages_override(pages: u32) -> TestPoolPagesGuard {
    let prev = TEST_POOL_PAGES_OVERRIDE.swap(pages, std::sync::atomic::Ordering::AcqRel);
    TestPoolPagesGuard(prev)
}

pub(super) fn resolved_pool_pages_for(dev: Option<&ID3D12Device>) -> u32 {
    #[cfg(test)]
    {
        let ov = TEST_POOL_PAGES_OVERRIDE.load(std::sync::atomic::Ordering::Acquire);
        if ov > 0 {
            return ov;
        }
    }
    static CACHE: PoolPagesCache = PoolPagesCache::new();
    if let Some(&cached) = CACHE.resolved.get() {
        return cached;
    }
    let env = std::env::var("UCL_VRAM_POOL_MB").ok();
    CACHE.resolve(env.as_deref(), crate::util::under_wine(), dev.is_some(), || {
        super::super::memory_report::local_vram_budget_for(dev)
    })
}

pub(super) fn resolved_pool_pages() -> u32 {
    resolved_pool_pages_for(None)
}

pub(in crate::hle::d3d12x) fn pages_pool_heap_bytes() -> u64 {
    resolved_pool_pages() as u64 * PAGE as u64
}

pub(super) fn sampled_pages_min_bytes_for(env: Option<&str>, tiled_tier: i32, under_wine: bool) -> u64 {
    if let Some(kb) = env.and_then(|v| v.trim().parse::<u64>().ok()) {
        return kb.saturating_mul(1024);
    }
    if under_wine && tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0 {
        WINE_TIER1_SAMPLED_PAGES_MIN_BYTES
    } else {
        0
    }
}

pub(super) fn tier1_lazy_max_textures_for(env: Option<&str>, under_wine: bool) -> usize {
    if let Some(n) = env.and_then(|v| v.trim().parse::<usize>().ok()) {
        return n;
    }
    if under_wine { WINE_TIER1_LAZY_MAX_TEXTURES } else { 0 }
}

pub(super) fn resolved_tier1_lazy_max_textures() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let base = *CAP.get_or_init(|| {
        tier1_lazy_max_textures_for(
            std::env::var("UCL_VRAM_TIER1_LAZY_MAX").ok().as_deref(),
            crate::util::under_wine(),
        )
    });
    let oom = TIER1_LAZY_OOM_CAP.load(std::sync::atomic::Ordering::Relaxed);
    if base == 0 {
        if oom == usize::MAX { 0 } else { oom }
    } else {
        base.min(oom)
    }
}

/// Parse `UCL_VRAM_TIER1_LAZY_MIN_KB` (in KiB) to override only the Wine Tier-1 lazy threshold
/// `(base_min, high_min)` while preserving the 8192 hard cap, OOM backoff, 7/8 elevated tier, and
/// `effective_lazy && has_zero_heap` guard.
pub(super) fn tier1_lazy_min_bytes_for(env: Option<&str>) -> (u64, u64) {
    if let Some(kb) = env.and_then(|v| v.trim().parse::<u64>().ok()) {
        let min = kb.saturating_mul(1024);
        let high = min.saturating_mul(2).max(256 * 1024);
        return (min, high);
    }
    (WINE_TIER1_LAZY_SAMPLED_MIN_BYTES, WINE_TIER1_LAZY_HIGH_MIN_BYTES)
}

pub(super) fn resolved_tier1_lazy_min_bytes() -> (u64, u64) {
    static VAL: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        tier1_lazy_min_bytes_for(std::env::var("UCL_VRAM_TIER1_LAZY_MIN_KB").ok().as_deref())
    })
}

/// Effective minimum sampled-texture byte threshold for reserved pages: when Tier-1 Wine defaults
/// to aliasing-only (`u64::MAX`) and shared-zero-tile lazy residency is active for a sampled 2D
/// texture (single-mip, multi-mip, or 2D array), admit textures >= `lazy_min` up to 7/8 of
/// `hard_cap`, then >= `lazy_high` up to `hard_cap`, and aliasing-only (`u64::MAX`) once
/// `hard_cap` is reached so hardware CPU page tables never exhaust.
pub(super) fn sampled_pages_min_bytes_effective_with(
    configured_min: u64,
    effective_lazy: bool,
    has_zero_heap: bool,
    live_lazy: usize,
    hard_cap: usize,
    lazy_min: u64,
    lazy_high: u64,
) -> u64 {
    if configured_min != u64::MAX {
        return configured_min;
    }
    if !(effective_lazy && has_zero_heap) {
        return u64::MAX;
    }
    if hard_cap > 0 {
        if live_lazy >= hard_cap {
            return u64::MAX;
        }
        if live_lazy >= (hard_cap * 7) / 8 {
            return lazy_high;
        }
    }
    lazy_min
}

#[cfg(test)]
pub(super) fn sampled_pages_min_bytes_effective(
    configured_min: u64,
    effective_lazy: bool,
    has_zero_heap: bool,
    live_lazy: usize,
    hard_cap: usize,
) -> u64 {
    sampled_pages_min_bytes_effective_with(
        configured_min,
        effective_lazy,
        has_zero_heap,
        live_lazy,
        hard_cap,
        WINE_TIER1_LAZY_SAMPLED_MIN_BYTES,
        WINE_TIER1_LAZY_HIGH_MIN_BYTES,
    )
}

/// Strip non-write flags (`ALLOW_SIMULTANEOUS_ACCESS`, `ALLOW_CROSS_ADAPTER`) from read-only
/// sampled textures (`!gpu_owned`) before routing them to `CreateReservedResource` + lazy `Pages`:
/// D3D12/vkd3d-proton rejects `ALLOW_SIMULTANEOUS_ACCESS` on some reserved/BCn formats and the
/// flag is unnecessary on read-only sampled textures.
pub(super) fn sampled_reserved_flags(flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_FLAGS {
    if gpu_owned(flags.0 as u32) {
        flags
    } else {
        flags & !(D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER)
    }
}

/// Classify why a sampled texture skipped reserved shared `Pages` and fell back to committed VRAM.
pub(super) fn classify_skipped_pages_reason(
    desc: &D3D12_RESOURCE_DESC,
    effective_lazy: bool,
    has_zero_heap: bool,
    live_lazy: usize,
    hard_cap: usize,
    configured_min: u64,
) -> super::super::title_textures::CommittedReason {
    use super::super::title_textures::CommittedReason;
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1 {
        return CommittedReason::Non2dArray;
    }
    if desc.Flags != D3D12_RESOURCE_FLAG_NONE {
        return CommittedReason::TargetFlags;
    }
    if configured_min == u64::MAX {
        if !has_zero_heap {
            return CommittedReason::NoZeroHeap;
        }
        if !effective_lazy {
            return CommittedReason::LazyNotAllowed;
        }
        if hard_cap > 0 && live_lazy >= hard_cap {
            return CommittedReason::LazyCap;
        }
    }
    CommittedReason::BelowThreshold
}

/// Whether `desc` may be placed as a reserved tiled resource at `tiled_tier`, and whether lazy
/// mip-level residency (`UCL_TEXTURE_LEVEL_PAGES`) is permitted at that tier.
/// On Tier 1, read-only sampled textures (`Flags == NONE`) may use lazy mip levels when backed
/// by a shared 64 KiB zero tile (`has_zero_heap`) instead of NULL tiles.
pub(super) fn pages_eligible_with_zero(desc: &D3D12_RESOURCE_DESC, tiled_tier: i32, has_zero_heap: bool) -> (bool, bool, &'static str) {
    if desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        return (false, false, "unsupported layout or 1D dimension");
    }
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && tiled_tier < D3D12_TILED_RESOURCES_TIER_3.0 {
        return (false, false, "3D textures require tiled resources tier 3");
    }
    if tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0
        && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL).0 != 0
    {
        return (false, false, "depth-stencil textures stay in arenas on tiled resources tier 1");
    }
    let clean_flags = sampled_reserved_flags(desc.Flags);
    let allow_lazy = tiled_tier >= D3D12_TILED_RESOURCES_TIER_2.0
        || (has_zero_heap && clean_flags == D3D12_RESOURCE_FLAG_NONE);
    (true, allow_lazy, "")
}

#[cfg(test)]
pub(super) fn pages_eligible(desc: &D3D12_RESOURCE_DESC, tiled_tier: i32) -> (bool, bool, &'static str) {
    pages_eligible_with_zero(desc, tiled_tier, false)
}

/// Whether `[va, va + console_bytes)` overlaps any currently live shared 64 KiB VRAM page (either
/// at the same virtual address, via `MapTitlePhysicalPages` physical-page home, or via
/// `CopyPageMappingsBatchX` GPU-view mappings when `raw_va != va`).
pub(super) fn aliases_existing_pages_for(
    raw_va: usize,
    va: usize,
    console_bytes: Option<u64>,
    pages: &std::collections::HashMap<usize, Page>,
) -> bool {
    if pages.is_empty() {
        return false;
    }
    let Some(bytes) = console_bytes.and_then(|b| usize::try_from(b).ok()).filter(|&b| b > 0) else {
        return false;
    };
    let first = va & !(PAGE - 1);
    let raw_first = if raw_va == va { first } else { raw_va & !(PAGE - 1) };
    let end = va.saturating_add(bytes);
    let count = end.saturating_sub(first).div_ceil(PAGE);
    if count == 0 {
        return false;
    }
    let keys = crate::hle::kernelx::resolve_title_page_homes_for(raw_first, first, count);
    keys.iter().enumerate().any(|(i, &k)| {
        let a = first.saturating_add(i.saturating_mul(PAGE));
        pages.contains_key(&k) || (k != a && pages.contains_key(&a))
    })
}

/// Like [`aliases_existing_pages_for`], restricted to live pages that were bound by a GPU-owned
/// target (`Pages::gpu_pages`). Two CPU-sampled format aliases (e.g. UNORM + sRGB over the same
/// CPU texture) do NOT match here and stay lazy level-by-level, whereas a sampled format alias
/// over a GPU-owned RT/DS/UAV writer (e.g. `R9G9B9E5_SHAREDEXP` over `R32_UINT` UAV) matches and
/// binds eagerly.
pub(super) fn aliases_gpu_pages_for(
    raw_va: usize,
    va: usize,
    console_bytes: Option<u64>,
    pages: &std::collections::HashMap<usize, Page>,
    gpu_pages: &HashSet<usize>,
) -> bool {
    aliases_gpu_pages_with_scratch(raw_va, va, console_bytes, pages, gpu_pages, &mut Default::default())
}

#[track_caller]
pub(super) fn aliases_gpu_pages_with_scratch(
    raw_va: usize,
    va: usize,
    console_bytes: Option<u64>,
    pages: &std::collections::HashMap<usize, Page>,
    gpu_pages: &HashSet<usize>,
    scratch: &mut crate::hle::kernelx::PageHomeScratch,
) -> bool {
    if gpu_pages.is_empty() || pages.is_empty() {
        return false;
    }
    let Some(bytes) = console_bytes.and_then(|b| usize::try_from(b).ok()).filter(|&b| b > 0) else {
        return false;
    };
    let first = va & !(PAGE - 1);
    let raw_first = if raw_va == va { first } else { raw_va & !(PAGE - 1) };
    let end = va.saturating_add(bytes);
    let count = end.saturating_sub(first).div_ceil(PAGE);
    if count == 0 {
        return false;
    }
    let _level_alias = super::super::texture_cost::level_part(Part::LevelAlias);
    scratch.with_homes(raw_first, first, count, |keys| {
        keys.iter().enumerate().any(|(i, &k)| {
            let a = first.saturating_add(i.saturating_mul(PAGE));
            (pages.contains_key(&k) && gpu_pages.contains(&k))
                || (k != a && pages.contains_key(&a) && gpu_pages.contains(&a))
        })
    })
}

/// Whether a sampled texture at `[va, va + console_bytes)` should use reserved shared `Pages`.
/// When `min_bytes > 0` (e.g. Tier-1 Wine hosts conserving kernel VM map entries), small textures
/// below `min_bytes` skip reserved pages unless they alias an already-mapped 64 KiB page (either
/// at the same virtual address or via `MapTitlePhysicalPages` / `CopyPageMappingsBatchX`).
pub(super) fn sampled_pages_eligible_for(
    raw_va: usize,
    va: usize,
    console_bytes: Option<u64>,
    min_bytes: u64,
    pages: &std::collections::HashMap<usize, Page>,
) -> bool {
    if min_bytes == 0 || (min_bytes != u64::MAX && console_bytes.is_some_and(|b| b >= min_bytes)) {
        return true;
    }
    aliases_existing_pages_for(raw_va, va, console_bytes, pages)
}

#[cfg(test)]
pub(super) fn sampled_pages_eligible(
    va: usize,
    console_bytes: Option<u64>,
    min_bytes: u64,
    pages: &std::collections::HashMap<usize, Page>,
) -> bool {
    sampled_pages_eligible_for(va, va, console_bytes, min_bytes, pages)
}

/// A pool tile: (pool heap, tile in it).
pub(super) type Tile = (u32, u32);

pub(super) struct Page {
    pub(super) tile: Tile,
    /// targets using the page
    pub(super) users: u32,
    /// when the last of them went
    pub(super) idle_since: Option<std::time::Instant>,
}

/// A page of `Pages::pages` (its title address) or of `Pages::extra_pages` (its key there).
#[derive(Clone, Copy)]
pub(super) enum PageKey {
    Own(usize),
    Extra(usize, usize),
}

/// The pages of `idle` – those whose last user went, oldest first, each with when – that no
/// resource has used for `idle_age` go back to the pools: out of their map, their tile to `cooling`.
/// An entry whose page was used again since (in use now, or idle again from a later moment, with
/// a later entry) is dropped. Only the queue is looked at: every page of both maps, looked at at
/// every placement, grew with the square of what a title streams.
pub(super) fn sweep_idle_with_age(
    idle: &mut std::collections::VecDeque<(PageKey, std::time::Instant)>,
    pages: &mut std::collections::HashMap<usize, Page>,
    extra_pages: &mut std::collections::HashMap<(usize, usize), Page>,
    cooling: &mut std::collections::VecDeque<CoolingEntry>,
    now: std::time::Instant,
    idle_age: std::time::Duration,
) -> usize {
    let mut swept = 0usize;
    while idle.front().is_some_and(|&(_, since)| now.duration_since(since) >= idle_age) {
        let Some((key, since)) = idle.pop_front() else { break };
        let still_idle = |p: &Page| p.idle_since == Some(since);
        let page = match key {
            PageKey::Own(a) if pages.get(&a).is_some_and(still_idle) => pages.remove(&a),
            PageKey::Extra(va, i) if extra_pages.get(&(va, i)).is_some_and(still_idle) => extra_pages.remove(&(va, i)),
            _ => None,
        };
        if let Some(p) = page {
            cooling.push_back(CoolingEntry(p.tile, now, None));
            swept += 1;
        }
    }
    swept
}

/// `sweep_idle_with_age` using the standard `IDLE` age.
#[cfg(test)]
pub(super) fn sweep_idle(
    idle: &mut std::collections::VecDeque<(PageKey, std::time::Instant)>,
    pages: &mut std::collections::HashMap<usize, Page>,
    extra_pages: &mut std::collections::HashMap<(usize, usize), Page>,
    cooling: &mut std::collections::VecDeque<CoolingEntry>,
    now: std::time::Instant,
) {
    let _ = sweep_idle_with_age(idle, pages, extra_pages, cooling, now, IDLE);
}

/// Under VRAM pressure after waiting for all GPU work submitted prior to `cutoff`, immediately
/// retire every idle page stamped `<= cutoff` into `cooling` (stamped `cutoff`) without waiting
/// for `IDLE`.
pub(super) fn sweep_idle_before(
    idle: &mut std::collections::VecDeque<(PageKey, std::time::Instant)>,
    pages: &mut std::collections::HashMap<usize, Page>,
    extra_pages: &mut std::collections::HashMap<(usize, usize), Page>,
    cooling: &mut std::collections::VecDeque<CoolingEntry>,
    cutoff: std::time::Instant,
) {
    while idle.front().is_some_and(|&(_, since)| since <= cutoff) {
        let Some((key, since)) = idle.pop_front() else { break };
        let still_idle = |p: &Page| p.idle_since == Some(since);
        let page = match key {
            PageKey::Own(a) if pages.get(&a).is_some_and(still_idle) => pages.remove(&a),
            PageKey::Extra(va, i) if extra_pages.get(&(va, i)).is_some_and(still_idle) => extra_pages.remove(&(va, i)),
            _ => None,
        };
        if let Some(p) = page {
            cooling.push_back(CoolingEntry(p.tile, cutoff, None));
        }
    }
}

/// `UCL_ACTIVITY=1` bitmask flags recording how the title touched a placed texture before it was
/// uploaded or destroyed (informs whether deferred `CreateReservedResource` is viable).
pub(in crate::hle::d3d12x) const TOUCH_SRV: u8 = 1 << 0;
pub(in crate::hle::d3d12x) const TOUCH_BARRIER: u8 = 1 << 1;
pub(in crate::hle::d3d12x) const TOUCH_COPY: u8 = 1 << 2;
pub(in crate::hle::d3d12x) const TOUCH_WRITE: u8 = 1 << 3;
/// Internal flag bit passed via `vram::note_touch(resource, TOUCH_UNTRACKED_SRV)` whenever an SRV
/// for a texture escapes tracked `ResourceMinLODClamp` rewriting (e.g. non-shared descriptor slot,
/// null console slot, raw overwrite, missing T#, or companion UAV SRV). Handled unconditionally
/// even when `UCL_TILE_TELEMETRY=0` and stripped before `touch_mask` accounting.
pub(super) const TOUCH_UNTRACKED_SRV: u8 = 1 << 7;

/// Resource keys known to have at least one untracked or unclampable SRV (fail-closed pinned
/// against Layer 4B live fine-mip eviction). Strict leaf lock via `Sharded<()>`.
static UNTRACKED_SRV_RESOURCES: super::super::sharded::Sharded<()> = super::super::sharded::Sharded::new();
static UNTRACKED_SRV_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Mark `resource` as having an untracked SRV escape hatch (fail-closed pin against Layer 4B live
/// fine-mip eviction). Safe to call from any lock context (`Sharded` is a strict leaf lock).
#[track_caller]
pub(super) fn mark_untracked_srv(resource: usize) {
    if resource == 0 || !srv_tracking_enabled() {
        return;
    }
    if UNTRACKED_SRV_RESOURCES.insert(resource, ()).is_none() {
        let n = UNTRACKED_SRV_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release) + 1;
        note_untracked_by(std::panic::Location::caller(), n as u64);
    }
}

/// Which places pin textures as untracked: a pinned one never gives fine levels back, so this says
/// what holds the memory the live mip eviction cannot get.
fn note_untracked_by(at: &'static std::panic::Location<'static>, live: u64) {
    static BY: std::sync::Mutex<std::collections::BTreeMap<(&'static str, u32), u64>> =
        std::sync::Mutex::new(std::collections::BTreeMap::new());
    static MARKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut by = BY.lock().unwrap_or_else(|e| e.into_inner());
    *by.entry((at.file(), at.line())).or_default() += 1;
    let n = MARKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n >= 64 && (n.is_power_of_two() || n % 4096 == 0) {
        let each: Vec<String> = by
            .iter()
            .map(|((f, l), c)| format!("{}:{l} {c}", f.rsplit(['/', '\\']).next().unwrap_or(f)))
            .collect();
        let (queued, tex, tiles, rejected) = live_mip_evict_stats_snapshot();
        crate::xlog_info!(
            "D3D12.X: textures no longer able to give fine levels back: {n} so far, {live} live; by place: {}; live mip eviction: queued {queued}, unmapped {tex} ({tiles} tiles), rejected {rejected}",
            each.join(", ")
        );
    }
}

/// Remove `resource` from `UNTRACKED_SRV_RESOURCES` on final resource `Release` so reused COM
/// addresses never inherit a stale pin.
pub(super) fn clear_untracked_srv(resource: usize) {
    if resource == 0 || UNTRACKED_SRV_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    if UNTRACKED_SRV_RESOURCES.remove(resource).is_some() {
        UNTRACKED_SRV_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

#[inline]
pub(super) fn is_untracked_srv_resource(resource: usize) -> bool {
    resource != 0
        && UNTRACKED_SRV_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0
        && UNTRACKED_SRV_RESOURCES.contains(resource)
}

#[inline]
pub(super) fn is_untracked_srv_target(key: usize, placement_key: usize, lv: &Levels) -> bool {
    lv.untracked_srv
        || is_untracked_srv_resource(key)
        || (placement_key != key && is_untracked_srv_resource(placement_key))
}

/// Lifetime counters for destroyed lazy sampled textures (`UCL_ACTIVITY=1` telemetry):
/// `[0]` total destroyed, `[1]` destroyed with 0 resident pages, `[2]` destroyed with 0 pages and
/// zero title touches (`touch_mask == 0`), `[3]` destroyed with 0 pages and SRV-only touch,
/// `[4]` estimated 2 MiB VA blocks (`ceil(tiles / 32)`) of destroyed 0-page lazy textures.
pub(super) static DESTROYED_LAZY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Live tiled resource tracked in `Pages::targets`.
///
/// Invariant: `va`, `console_bytes`, and `total` are **immutable after `Pages::insert_target`**
/// because `Pages::target_va_buckets` indexes their 64 MiB VA spans (alongside
/// `TargetAliasMeta::raw_va`). Any change must go through `remove_target` + `insert_target`.
pub(super) struct Target {
    pub(super) va: usize,
    pub(super) console_bytes: Option<u64>,
    pub(super) total: u32,
    pub(super) mapped: bool,
    pub(super) used: Vec<usize>,
    pub(super) used_extra: Vec<(usize, usize)>,
    /// its levels get their pages one by one (`map_levels`); None: all of it has pages
    pub(super) levels: Option<Levels>,
    /// virtual, resident, and SRV-sampled texel accounting for sampled placed textures (`None` for GPU-owned targets)
    pub(super) texels: Option<TexelMeta>,
    pub(super) recycle: Option<ReservedKey>,
    /// bitmask of `TOUCH_*` operations observed on this resource while `UCL_ACTIVITY=1` is enabled
    pub(super) touch_mask: u8,
    /// Set if an upload was skipped while `!mapped`; triggers whole re-upload if a `HeldUnmap`
    /// is cancelled during `remap_if_unmapped_inner`.
    pub(super) upload_skipped_while_unmapped: bool,
}

impl Target {
    /// Whether this target is a CPU-owned lazy-level sampled texture isolated in private
    /// `extra_pages` tile keys (`raw_va | PRIVATE_LEVEL_EXTRA_BIT`) rather than global
    /// `Pages::pages` physical-home sharing.
    #[inline]
    pub(super) fn is_private_cpu_levels(&self) -> bool {
        self.levels.as_ref().is_some_and(|lv| lv.private_cpu_levels)
    }
}

/// The tiles of a texture whose levels get video memory when an upload first has texels for
/// them (`level_pages`): a group for each level with tiles of its own, in order, then one for
/// the packed levels.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Levels {
    /// (the group's first subresource, its first tile in the resource, its tiles, mapped)
    pub(super) groups: Vec<(u32, u32, u32, bool)>,
    /// Physical-page keys owned by each mapped group.
    pub(super) group_tiles: Vec<(Vec<usize>, Vec<(usize, usize)>)>,
    /// the texture's levels (the last group's go up to here)
    pub(super) mips: u32,
    /// The GPU writes the texture (`map_levels` of all of it, before a GPU write): its texels are
    /// not in the title's memory, so no level gives its pages back when that memory reads as
    /// zeros (`unmap_levels`).
    pub(super) gpu_written: bool,
    /// The groups (a bit each) that got pages for a GPU write (`map_levels` of all of it) that was
    /// not submitted yet, and no texels since: those pages may hold another texture's
    /// (`levels_for_upload`, `levels_written`).
    pub(super) owed: u64,
    /// Smallest mip index readable by any SRV created on this texture so far (`None` if no
    /// mipmapped SRV has been observed yet). Always recorded when `mip_trim_pressure_enabled()`.
    pub(super) min_srv_mip: Option<u32>,
    /// Finest mip index guaranteed to remain mapped/untrimmed (`> 0` means mips `0..trimmed_min_mip`
    /// were trimmed or skipped under pressure, so uploads skip them and new SRVs clamp to at least
    /// `trimmed_min_mip` to prevent sampling unmapped zero tiles).
    pub(super) trimmed_min_mip: u32,
    /// Finest currently mapped mip when `UCL_LOCAL_BUDGET` refused a finer mip group (`> 0` causes
    /// SRVs to clamp `ResourceMinLODClamp` to at least `refused_min_mip` until finer mips map).
    pub(super) refused_min_mip: u32,
    /// Creation texture width in texels (immutable; captured from `D3D12_RESOURCE_DESC`).
    pub(super) width: u32,
    /// Creation texture height in texels (immutable; captured from `D3D12_RESOURCE_DESC`).
    pub(super) height: u32,
    /// Hard safety flag captured from `D3D12_RESOURCE_DESC`: `true` only for sampled single-slice
    /// 2D non-MSAA non-RT/DS/UAV textures `>= 512` (and non-thin-LUT `min >= 64`) with `>= 4` mips.
    pub(super) pressure_clamp_eligible: bool,
    /// Fail-closed pin: `true` if any SRV for this texture escaped tracked `ResourceMinLODClamp`
    /// rewriting (or was created as an unclampable single-mip mip-0 view), blocking Layer 4B live
    /// fine-mip eviction permanently for this texture.
    pub(super) untracked_srv: bool,
    /// Finest mip kept resident after Layer 4B Phase-2 live fine-mip eviction (`> 0` means mips
    /// `0..evicted_min_mip` were live-evicted after tracked SRV clamping; cleared/lowered when
    /// finer mips re-stream in `map_levels_checked`).
    pub(super) evicted_min_mip: u32,
    /// Active Phase-1 -> Phase-2 live fine-mip eviction cutoff (`> 0` while tracked SRVs are
    /// clamped and waiting on a GPU `CoolingFence` before Phase 2 unmaps `0..pending_evict_cutoff`).
    pub(super) pending_evict_cutoff: u32,
    /// Monotonic process-relative timestamp (ms) of last mip map, SRV creation, or copy-source
    /// read (`live_evict_clock_ms()`), used to pick cold live textures for eviction and compaction.
    pub(super) last_activity_ms: u64,
    /// Monotonic per-texture residency generation incremented on every mip map/unmap/live-evict
    /// (logged on `zero_mapped_refusal` for Codex #2288 correlation).
    pub(super) residency_gen: u64,
    /// True while this lazy-level sampled texture's tiles are isolated in private `extra_pages`
    /// keys (`raw_va | PRIVATE_LEVEL_EXTRA_BIT`) so neither global physical-home sharing nor
    /// `rebind_target_phys` can swap its PC tiles (whose mip-0-first tiling disagrees with
    /// Console GFX10 mip-tail-first byte order). Cleared only after a group successfully binds or
    /// promotes onto shared `Pages::pages` keys; individual unpromoted groups remain tracked in
    /// `private_groups`.
    pub(super) private_cpu_levels: bool,
    /// Per-group bitmask (`1 << k` for group `k < 32`) of mapped mip groups currently backed by
    /// private `PRIVATE_LEVEL_EXTRA_BIT` keys in `extra_pages`. Set when group `k` binds privately
    /// and cleared ONLY after group `k` is unmapped or its shared bind + swap succeeds.
    pub(super) private_groups: u32,
    /// Global `REBIND_GEN` value from the most recent `rebind_target_phys` / `rebind_levels_groups`
    /// tile swap on this target (0 if never rebound).
    pub(super) rebind_gen: u64,
}

impl Levels {
    /// From the resource's tiling: `standard` (first tile, tiles) of each level with tiles of
    /// its own, `packed` the same of the packed levels, `total` tiles in all. None: they do not
    /// add up to the resource (it then gets all its pages at once).
    pub(super) fn new(standard: &[(u32, u32)], packed: Option<(u32, u32)>, total: u32, mips: u32) -> Option<Levels> {
        let mut groups: Vec<(u32, u32, u32, bool)> = standard.iter().enumerate().map(|(i, &(first, n))| (i as u32, first, n, false)).collect();
        if let Some((first, n)) = packed {
            groups.push((standard.len() as u32, first, n, false));
        }
        let mut next = 0u32;
        let mut by_tile = groups.clone();
        by_tile.sort_by_key(|g| g.1);
        for g in &by_tile {
            if g.2 == 0 || g.1 != next {
                return None;
            }
            next = g.1.checked_add(g.2)?;
        }
        let group_tiles = vec![(Vec::new(), Vec::new()); groups.len()];
        (next == total && !groups.is_empty()).then_some(Levels {
            groups,
            group_tiles,
            mips,
            gpu_written: false,
            owed: 0,
            min_srv_mip: None,
            trimmed_min_mip: 0,
            refused_min_mip: 0,
            width: 1024,
            height: 1024,
            pressure_clamp_eligible: true,
            untracked_srv: false,
            evicted_min_mip: 0,
            pending_evict_cutoff: 0,
            last_activity_ms: 0,
            residency_gen: 0,
            private_cpu_levels: true,
            private_groups: 0,
            rebind_gen: 0,
        })
    }

    /// Capture immutable creation descriptor geometry and hard pressure-clamp eligibility.
    pub(super) fn with_desc(mut self, desc: &D3D12_RESOURCE_DESC) -> Self {
        self.width = desc.Width.min(u64::from(u32::MAX)) as u32;
        self.height = desc.Height;
        self.pressure_clamp_eligible = is_pressure_clamp_desc_eligible(desc);
        self
    }

    /// Whole-resource lazy residency as a single group covering all `total` tiles and `0..mips`:
    /// used for sampled 2D arrays / cubemaps where packed mip-tail layouts vary across array slices.
    pub(super) fn whole(total: u32, mips: u32) -> Option<Levels> {
        (total > 0 && mips > 0).then(|| Levels {
            groups: vec![(0, 0, total, false)],
            group_tiles: vec![(Vec::new(), Vec::new())],
            mips,
            gpu_written: false,
            owed: 0,
            min_srv_mip: None,
            trimmed_min_mip: 0,
            refused_min_mip: 0,
            width: 0,
            height: 0,
            pressure_clamp_eligible: false,
            untracked_srv: false,
            evicted_min_mip: 0,
            pending_evict_cutoff: 0,
            last_activity_ms: 0,
            residency_gen: 0,
            private_cpu_levels: true,
            private_groups: 0,
            rebind_gen: 0,
        })
    }

    #[inline]
    pub(super) const fn group_private_bit(k: usize) -> u32 {
        if k < 32 { 1u32 << k } else { 0 }
    }

    /// Record that mapped group `k` holds private (`PRIVATE_LEVEL_EXTRA_BIT`) `extra_pages` tiles.
    #[inline]
    pub(super) fn mark_group_private(&mut self, k: usize) {
        self.private_groups |= Self::group_private_bit(k);
    }

    /// Clear private status for group `k` (called ONLY after group `k` is unmapped or its shared
    /// bind + tile swap succeeds).
    #[inline]
    pub(super) fn clear_group_private(&mut self, k: usize) {
        self.private_groups &= !Self::group_private_bit(k);
    }

    /// Whether group `k`'s `extra_pages` list contains any tagged `PRIVATE_LEVEL_EXTRA_BIT` key
    /// (as opposed to genuine non-private overflow `extra_pages` tiles).
    #[inline]
    pub(super) fn group_has_private_extra_keys(&self, k: usize) -> bool {
        k < self.group_tiles.len()
            && self.group_tiles[k].1.iter().any(|&ek| Pages::is_private_level_extra_key(ek))
    }

    /// Whether mapped group `k` is currently backed by private `PRIVATE_LEVEL_EXTRA_BIT` tiles.
    #[inline]
    pub(super) fn group_is_private(&self, k: usize) -> bool {
        k < self.groups.len()
            && self.groups[k].3
            && ((self.private_groups & Self::group_private_bit(k)) != 0
                || self.group_has_private_extra_keys(k))
    }

    /// Whether any mapped group still carries private `PRIVATE_LEVEL_EXTRA_BIT` tiles.
    #[inline]
    pub(super) fn has_any_private_group(&self) -> bool {
        self.private_groups != 0
            || (0..self.groups.len()).any(|k| self.groups[k].3 && self.group_has_private_extra_keys(k))
    }

    /// Whether mapped group `k` must be promoted onto shared `Pages::pages` keys when
    /// `promote_private` is active. Requires tagged `PRIVATE_LEVEL_EXTRA_BIT` keys so genuine
    /// non-private `extra_pages` overflow tiles are never touched or removed.
    #[inline]
    pub(super) fn group_needs_private_promotion_when(&self, k: usize, promote_private: bool) -> bool {
        promote_private && self.group_is_private(k) && self.group_has_private_extra_keys(k)
    }

    /// Whether this texture still has mapped private groups waiting to promote onto shared keys.
    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn has_pending_private_promotion(&self, aliases_gpu: bool) -> bool {
        (aliases_gpu || !self.private_cpu_levels) && self.has_any_private_group()
    }

    /// Finest mip level whose group currently has physical pages mapped (`None` if 0 groups mapped).
    pub(super) fn finest_mapped_mip(&self) -> Option<u32> {
        self.groups.iter().find(|g| g.3).map(|g| g.0)
    }

    /// Update `refused_min_mip` and keep `REFUSED_CLAMP_TEXTURE_COUNT` balanced.
    /// Returns `true` when `refused_min_mip` changed so callers can enqueue an SRV rewrite.
    pub(super) fn set_refused_min_mip(&mut self, next: u32) -> bool {
        let prev = self.refused_min_mip;
        if prev == next {
            return false;
        }
        if prev == 0 && next > 0 {
            REFUSED_CLAMP_TEXTURE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else if prev > 0 && next == 0 {
            REFUSED_CLAMP_TEXTURE_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.refused_min_mip = next;
        true
    }

    /// The levels of group `k`.
    pub(super) fn levels_of(&self, k: usize) -> std::ops::Range<u32> {
        self.groups[k].0..self.groups.get(k + 1).map_or(self.mips, |g| g.0)
    }

    /// The group level `level` is in (the packed levels share the last one).
    pub(super) fn group_of(&self, level: u32) -> usize {
        self.groups.partition_point(|g| g.0 <= level).saturating_sub(1)
    }
}

pub(super) fn take_level_tiles(levels: Option<&mut Levels>) -> Vec<(Vec<usize>, Vec<(usize, usize)>)> {
    levels
        .map(|levels| levels.group_tiles.iter_mut().map(std::mem::take).collect())
        .unwrap_or_default()
}

pub(super) fn level_pages_for(env: Option<&str>, under_wine: bool) -> bool {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => true,
        _ => under_wine,
    }
}

/// `UCL_TEXTURE_LEVEL_PAGES=1` (default on under Wine, off on native Windows; `=0` disables):
/// a sampled 2D texture of one slice on the shared pages gets the pages of a level when an upload
/// first has texels for it. A retail game places its streamed textures at full size and maps
/// memory under their levels as it loads them, the small ones first; with a page for every 64 KiB
/// a texture covers most of the pages are for levels that are not loaded.
pub(in crate::hle::d3d12x) fn level_pages() -> bool {
    #[cfg(test)]
    if LEVEL_PAGES_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = level_pages_for(std::env::var("UCL_TEXTURE_LEVEL_PAGES").ok().as_deref(), crate::util::under_wine());
        if on {
            crate::xlog_info!("D3D12.X: lazy texture level pages enabled - a sampled texture's levels get their video memory pages when an upload first has texels for them");
        }
        on
    })
}

/// `level_pages` for a test (under `VRAM_TEST_LOCK`)
#[cfg(test)]
pub(in crate::hle::d3d12x) static LEVEL_PAGES_FOR_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Of the textures with lazy levels there are now: how many, the tiles they stand for, and the
/// tiles of them that have pages; and the level groups given pages so far.
pub(super) static LEVEL_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// (textures with lazy levels, the tiles they stand for, the tiles of them with pages, level
/// groups given pages so far)
fn level_stats() -> (u64, u64, u64, u64) {
    let l = |k: usize| LEVEL_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    (l(0), l(1), l(2), l(3))
}

/// Snapshot of placed sampled-texture residency and SRV mip coverage (`UCL_ACTIVITY`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TexelStats {
    pub sampled_textures: u64,
    pub srv_textures: u64,
    pub total_texels: u64,
    pub resident_texels: u64,
    pub srv_sampled_texels: u64,
}

pub(super) static TEXEL_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub fn texel_stats() -> TexelStats {
    let l = |k: usize| TEXEL_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    TexelStats {
        sampled_textures: l(0),
        srv_textures: l(1),
        total_texels: l(2),
        resident_texels: l(3),
        srv_sampled_texels: l(4),
    }
}

pub(super) fn mip_texels(width: u64, height: u32, depth: u16, dim: i32, mip: u32) -> u64 {
    let shift = mip.min(63);
    let w = (width >> shift).max(1);
    let slices = (depth as u64).max(1);
    if dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 {
        let h = ((height as u64) >> shift).max(1);
        let d = ((depth as u64) >> shift).max(1);
        w.saturating_mul(h).saturating_mul(d)
    } else if dim == D3D12_RESOURCE_DIMENSION_TEXTURE1D.0 {
        w.saturating_mul(slices)
    } else {
        let h = ((height as u64) >> shift).max(1);
        w.saturating_mul(h).saturating_mul(slices)
    }
}

pub(super) fn range_texels(width: u64, height: u32, depth: u16, dim: i32, mips: std::ops::Range<u32>) -> u64 {
    mips.fold(0u64, |acc, m| acc.saturating_add(mip_texels(width, height, depth, dim, m)))
}

pub(super) fn srv_mip_range(res_mips: u32, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> std::ops::Range<u32> {
    let Some(v) = desc else { return 0..res_mips };
    // SAFETY: each branch reads only the union field named by `v.ViewDimension`.
    let (most_detailed, mip_levels, min_lod_clamp) = unsafe {
        match v.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D => {
                let s = &v.Anonymous.Texture1D;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let s = &v.Anonymous.Texture1DArray;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let s = &v.Anonymous.Texture2D;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE2DMS | D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => (0, 1, 0.0),
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let s = &v.Anonymous.Texture2DArray;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => {
                let s = &v.Anonymous.Texture3D;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let s = &v.Anonymous.TextureCube;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let s = &v.Anonymous.TextureCubeArray;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            _ => return 0..0,
        }
    };
    let end = if mip_levels == 0 || mip_levels == u32::MAX {
        res_mips
    } else {
        most_detailed.saturating_add(mip_levels).min(res_mips)
    };
    let clamp_mip = if min_lod_clamp.is_finite() && min_lod_clamp > 0.0 {
        min_lod_clamp.floor() as u32
    } else {
        0
    };
    let start = most_detailed.max(clamp_mip).min(end);
    start..end
}

fn srv_slice_range(res_slices: u32, dim: i32, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> std::ops::Range<u32> {
    if dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 {
        return 0..1;
    }
    let limit = res_slices.max(1);
    let Some(v) = desc else { return 0..limit };
    // SAFETY: each branch reads only the union field named by `v.ViewDimension`.
    let (first, count) = unsafe {
        match v.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D | D3D12_SRV_DIMENSION_TEXTURE2D | D3D12_SRV_DIMENSION_TEXTURE2DMS => (0, 1),
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let s = &v.Anonymous.Texture1DArray;
                (s.FirstArraySlice, s.ArraySize)
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let s = &v.Anonymous.Texture2DArray;
                (s.FirstArraySlice, s.ArraySize)
            }
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                let s = &v.Anonymous.Texture2DMSArray;
                (s.FirstArraySlice, s.ArraySize)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => (0, 6),
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let s = &v.Anonymous.TextureCubeArray;
                (s.First2DArrayFace, s.NumCubes.saturating_mul(6))
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => (0, 1),
            _ => return 0..0,
        }
    };
    let start = first.min(limit);
    start..first.saturating_add(count).min(limit)
}

/// Add `new` to sorted, disjoint half-open ranges and return how many indices were new.
fn union_range(ranges: &mut Vec<std::ops::Range<u32>>, new: std::ops::Range<u32>) -> u32 {
    if new.is_empty() {
        return 0;
    }
    let before = ranges.iter().map(|r| r.end - r.start).sum::<u32>();
    let first = ranges.partition_point(|range| range.end < new.start);
    let mut end = first;
    let mut merged = new;
    while end < ranges.len() && ranges[end].start <= merged.end {
        merged.start = merged.start.min(ranges[end].start);
        merged.end = merged.end.max(ranges[end].end);
        end += 1;
    }
    if first == end {
        ranges.insert(first, merged);
    } else {
        ranges[first] = merged;
        ranges.drain(first + 1..end);
    }
    let after = ranges.iter().map(|r| r.end - r.start).sum::<u32>();
    after - before
}

pub(super) struct TexelMeta {
    pub(super) width: u64,
    pub(super) height: u32,
    pub(super) depth: u16,
    pub(super) mips: u16,
    pub(super) dim: i32,
    pub(super) total_texels: u64,
    pub(super) resident_texels: u64,
    pub(super) srv_slices: Vec<Vec<std::ops::Range<u32>>>,
    pub(super) srv_sampled_texels: u64,
}

impl TexelMeta {
    pub(super) fn from_desc(desc: &D3D12_RESOURCE_DESC, resident: bool) -> Self {
        let mips = desc.MipLevels.max(1);
        let total_texels = range_texels(desc.Width, desc.Height, desc.DepthOrArraySize, desc.Dimension.0, 0..mips as u32);
        TexelMeta {
            width: desc.Width,
            height: desc.Height,
            depth: desc.DepthOrArraySize,
            mips,
            dim: desc.Dimension.0,
            total_texels,
            resident_texels: if resident { total_texels } else { 0 },
            srv_slices: vec![Vec::new(); mips as usize],
            srv_sampled_texels: 0,
        }
    }

    pub(super) fn record_srv(&mut self, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> (bool, u64) {
        let first_srv = self.srv_sampled_texels == 0;
        let mips = srv_mip_range(self.mips as u32, desc);
        let slices = srv_slice_range(self.depth as u32, self.dim, desc);
        let mut added = 0u64;
        for mip in mips {
            let new_slices = union_range(&mut self.srv_slices[mip as usize], slices.clone()) as u64;
            if new_slices == 0 {
                continue;
            }
            let per_slice = if self.dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 {
                mip_texels(self.width, self.height, self.depth, self.dim, mip)
            } else {
                mip_texels(self.width, self.height, 1, self.dim, mip)
            };
            added = added.saturating_add(per_slice.saturating_mul(new_slices));
        }
        self.srv_sampled_texels = self.srv_sampled_texels.saturating_add(added);
        (first_srv && added != 0, added)
    }
}

pub(super) fn record_texel_insert(texels: &Option<TexelMeta>) {
    let Some(tm) = texels.as_ref() else { return };
    TEXEL_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if tm.total_texels > 0 {
        TEXEL_STATS[2].fetch_add(tm.total_texels, std::sync::atomic::Ordering::Relaxed);
    }
    if tm.resident_texels > 0 {
        TEXEL_STATS[3].fetch_add(tm.resident_texels, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(super) fn record_texel_remove(texels: &Option<TexelMeta>) {
    let Some(tm) = texels.as_ref() else { return };
    TEXEL_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    if tm.srv_sampled_texels != 0 {
        TEXEL_STATS[1].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        TEXEL_STATS[4].fetch_sub(tm.srv_sampled_texels, std::sync::atomic::Ordering::Relaxed);
    }
    if tm.total_texels > 0 {
        TEXEL_STATS[2].fetch_sub(tm.total_texels, std::sync::atomic::Ordering::Relaxed);
    }
    if tm.resident_texels > 0 {
        TEXEL_STATS[3].fetch_sub(tm.resident_texels, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Levels {
    /// Its tiles that have pages.
    pub(super) fn mapped_tiles(&self) -> u64 {
        self.groups.iter().filter(|g| g.3).map(|g| g.2 as u64).sum()
    }
}

/// Hard dimension guard for pressure mip clamping: never clamp `< 512x512` textures
/// (`width < 512 && height < 512`) or thin LUT/lookup strips (`min(width, height) < 64`).
#[inline]
pub(super) fn is_pressure_clamp_dims_eligible(width: u64, height: u32) -> bool {
    let h = u64::from(height);
    (width >= 512 || h >= 512) && width.min(h) >= 64
}

/// Hard descriptor guard for pressure mip clamping: returns `false` (ZERO clamping ever) for
/// `< 512x512`, thin LUT strips, 1D/3D textures, arrays/cubemaps, MSAA, RT/DS/UAV, or `< 4` mips.
#[inline]
pub(super) fn is_pressure_clamp_desc_eligible(desc: &D3D12_RESOURCE_DESC) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count == 1
        && desc.Flags == D3D12_RESOURCE_FLAG_NONE
        && (desc.MipLevels as u32) >= MIN_TRIM_MIPS
        && is_pressure_clamp_dims_eligible(desc.Width, desc.Height)
}

/// Effective pressure mip-clamp depth for a lazy-level sampled texture:
/// - `0` whenever disabled, GPU-written, fewer than `MIN_TRIM_MIPS` (4) mips, fewer than 2 tile
///   groups, or the last (packed-tail) group already starts at mip 0;
/// - otherwise bounded strictly by `last_group_first_mip` (never trims the packed mip tail) and
///   `mips - 3` (always preserves at least the 3 coarsest mips).
pub(super) fn effective_pressure_clamp(
    mips: u32,
    group_count: usize,
    gpu_written: bool,
    last_group_first_mip: u32,
    clamp: u32,
) -> u32 {
    if clamp == 0 || gpu_written || mips < MIN_TRIM_MIPS || group_count < 2 || last_group_first_mip == 0 {
        return 0;
    }
    clamp.min(last_group_first_mip).min(mips - 3)
}

/// [`effective_pressure_clamp`] with the hard `< 512` / LUT / non-2D / array / cube / RT / DS / UAV
/// safety guard enforced before any clamping can occur.
pub(super) fn effective_pressure_clamp_guarded(
    width: u64,
    height: u32,
    desc_eligible: bool,
    mips: u32,
    group_count: usize,
    gpu_written: bool,
    last_group_first_mip: u32,
    clamp: u32,
) -> u32 {
    if !desc_eligible || !is_pressure_clamp_dims_eligible(width, height) {
        return 0;
    }
    effective_pressure_clamp(mips, group_count, gpu_written, last_group_first_mip, clamp)
}

#[inline]
fn effective_pressure_clamp_for_levels(lv: &Levels, last_group_first_mip: u32, clamp: u32) -> u32 {
    effective_pressure_clamp_guarded(
        u64::from(lv.width),
        lv.height,
        lv.pressure_clamp_eligible,
        lv.mips,
        lv.groups.len(),
        lv.gpu_written,
        last_group_first_mip,
        clamp,
    )
}

/// Effective pressure mip-clamp depth for an unmaterialized deferred sampled 2D texture (before
/// `GetResourceTiling` is available). Small (`< 512x512` or `prefer_committed`), thin LUT strips,
/// 1D/3D, arrays/cubemaps, MSAA, target-flagged resources, and `< MIN_TRIM_MIPS` textures return `0`.
pub(super) fn deferred_pressure_clamp(
    desc: &D3D12_RESOURCE_DESC,
    prefer_committed: bool,
    clamp: u32,
) -> u32 {
    let mips = desc.MipLevels as u32;
    if clamp == 0 || prefer_committed || !is_pressure_clamp_desc_eligible(desc) {
        return 0;
    }
    clamp.min(mips - 3)
}

/// Exclusive upper mip bound `cutoff` for `trim_levels_under_pressure`: mapped groups whose
/// `levels_of(k).end <= cutoff` may be unmapped safely without ever causing black/zero reads.
///
/// - **Pass 1 (Lossless):** mips strictly below `lv.min_srv_mip` were never readable by any SRV.
/// - **Pass 2 (Hard pressure):** when `hard_active`, mips strictly below `effective_pressure_clamp`
///   are trimmed when no live unclamped SRV reads them (`lv.min_srv_mip.is_none_or(|m| m >= pclamp)`).
///   Any SRV created or rewritten later unconditionally clamps `ResourceMinLODClamp`/`MostDetailedMip`
///   to `>= lv.trimmed_min_mip`, so `min_srv_mip == None` cannot cause black zero-tile reads.
/// - Never trims `gpu_written`, `owed != 0`, `< MIN_TRIM_MIPS`, `< 2` groups, or the packed tail.
pub(super) fn trim_cutoff_mip(lv: &Levels, hard_active: bool, pressure_clamp: u32) -> u32 {
    if lv.gpu_written || lv.owed != 0 || lv.mips < MIN_TRIM_MIPS || lv.groups.len() < 2 {
        return 0;
    }
    let last_first = lv.groups.last().map_or(0, |g| g.0);
    if last_first == 0 {
        return 0;
    }
    let lossless = lv.min_srv_mip.unwrap_or(0).min(last_first);
    let pclamp = if hard_active {
        effective_pressure_clamp_for_levels(lv, last_first, pressure_clamp)
    } else {
        0
    };
    let pressure = if pclamp > 0 && lv.min_srv_mip.is_none_or(|m| m >= pclamp) {
        pclamp
    } else {
        0
    };
    let existing = lv.trimmed_min_mip.min(last_first);
    lossless.max(pressure).max(existing)
}

/// Exclusive upper mip bound `skip` for CPU-upload `map_levels(res, Some(levels))`:
/// - outside hard pressure, only skips mips already recorded as trimmed (`lv.trimmed_min_mip`);
/// - under hard pressure, also skips mips strictly below `pclamp` when `min_srv_mip` is `None`
///   or `>= pclamp`, and skips mips strictly below any observed `lv.min_srv_mip`.
pub(super) fn upload_skip_below_mip(
    lv: &Levels,
    enabled: bool,
    hard_active: bool,
    pressure_clamp: u32,
) -> u32 {
    if !enabled || lv.gpu_written || lv.mips < MIN_TRIM_MIPS || lv.groups.len() < 2 {
        return 0;
    }
    let last_first = lv.groups.last().map_or(0, |g| g.0);
    if last_first == 0 {
        return 0;
    }
    let mut skip = lv.trimmed_min_mip.min(last_first);
    if hard_active {
        let pclamp = effective_pressure_clamp_for_levels(lv, last_first, pressure_clamp);
        if pclamp > 0 && lv.min_srv_mip.is_none_or(|m| m >= pclamp) {
            skip = skip.max(pclamp);
        }
        if let Some(m) = lv.min_srv_mip {
            skip = skip.max(m.min(last_first));
        }
    }
    skip
}

/// Clamp `desc` so shaders cannot sample mips below `min_mip` (strictly `< view_end` so the SRV
/// stays D3D12-valid with at least one visible mip). Respects the D3D12 rule against setting both
/// `MostDetailedMip != 0` and `ResourceMinLODClamp != 0.0` on the same SRV:
/// - when `MostDetailedMip == 0`, raises `ResourceMinLODClamp` to `>= target as f32` (preserving
///   `MostDetailedMip`, `MipLevels`, and shader `GetDimensions`);
/// - when `0 < MostDetailedMip < target`, advances `MostDetailedMip = target`, reduces finite
///   `MipLevels` by the delta, and keeps `ResourceMinLODClamp = 0.0`.
/// Returns `true` iff `desc` was modified.
pub(super) fn clamp_srv_desc_min_lod(
    desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC,
    res_mips: u32,
    min_mip: u32,
) -> bool {
    if min_mip == 0 || res_mips <= 1 {
        return false;
    }
    // SAFETY: each arm touches only the union member selected by `desc.ViewDimension`.
    let (most_detailed, mip_levels, min_lod_clamp): (&mut u32, &mut u32, &mut f32) = unsafe {
        match desc.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D => {
                let s = &mut desc.Anonymous.Texture1D;
                (&mut s.MostDetailedMip, &mut s.MipLevels, &mut s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let s = &mut desc.Anonymous.Texture1DArray;
                (&mut s.MostDetailedMip, &mut s.MipLevels, &mut s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let s = &mut desc.Anonymous.Texture2D;
                (&mut s.MostDetailedMip, &mut s.MipLevels, &mut s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let s = &mut desc.Anonymous.Texture2DArray;
                (&mut s.MostDetailedMip, &mut s.MipLevels, &mut s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => {
                let s = &mut desc.Anonymous.Texture3D;
                (&mut s.MostDetailedMip, &mut s.MipLevels, &mut s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let s = &mut desc.Anonymous.TextureCube;
                (&mut s.MostDetailedMip, &mut s.MipLevels, &mut s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let s = &mut desc.Anonymous.TextureCubeArray;
                (&mut s.MostDetailedMip, &mut s.MipLevels, &mut s.ResourceMinLODClamp)
            }
            _ => return false,
        }
    };
    let end = if *mip_levels == 0 || *mip_levels == u32::MAX {
        res_mips
    } else {
        most_detailed.saturating_add(*mip_levels).min(res_mips)
    };
    if end <= 1 {
        return false;
    }
    let target = min_mip.min(end - 1);
    if target == 0 {
        return false;
    }
    if *most_detailed == 0 {
        let cur = if min_lod_clamp.is_finite() && *min_lod_clamp > 0.0 {
            *min_lod_clamp
        } else {
            0.0
        };
        if cur >= target as f32 {
            return false;
        }
        *min_lod_clamp = target as f32;
        true
    } else if *most_detailed < target {
        let delta = target - *most_detailed;
        *most_detailed = target;
        if *mip_levels != 0 && *mip_levels != u32::MAX {
            *mip_levels = (*mip_levels).saturating_sub(delta).max(1);
        }
        *min_lod_clamp = 0.0;
        true
    } else {
        false
    }
}

/// Format the currently mapped mip range of `lv` for Codex #2288 refusal/residency correlation
/// telemetry (`"none"` when zero mip groups are mapped, else `"min..max"`).
pub(super) fn format_mapped_mip_range(lv: &Levels) -> String {
    let mut min_mip: Option<u32> = None;
    let mut max_end: u32 = 0;
    for (k, grp) in lv.groups.iter().enumerate() {
        if grp.3 {
            let r = lv.levels_of(k);
            min_mip = Some(min_mip.map_or(r.start, |m| m.min(r.start)));
            max_end = max_end.max(r.end);
        }
    }
    match min_mip {
        Some(lo) => format!("{lo}..{max_end}"),
        None => "none".to_string(),
    }
}

/// Whether `desc` can be safely clamped via `clamp_srv_desc_min_lod` for Layer 4B live fine-mip
/// eviction so shaders sample only mips `>= target_min_mip` while keeping at least one valid
/// visible mip (`target_min_mip < view_end`) and preserving shader-visible mip indices.
/// Fails closed (`false`) for ANY SRV with `MostDetailedMip > 0` (live eviction must never advance
/// `MostDetailedMip` or shrink `MipLevels`), single-mip mip-0 SRVs (`end <= target_min_mip`),
/// MSAA/buffer/BVH views, and unknown dimensions.
pub(super) fn srv_can_clamp_to(
    res_mips: u32,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    target_min_mip: u32,
) -> bool {
    if target_min_mip == 0 || res_mips <= 1 {
        return false;
    }
    let Some(v) = desc else {
        return target_min_mip < res_mips;
    };
    // SAFETY: each branch reads only the union member named by `v.ViewDimension`.
    let (most_detailed, mip_levels) = unsafe {
        match v.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D => (v.Anonymous.Texture1D.MostDetailedMip, v.Anonymous.Texture1D.MipLevels),
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => (v.Anonymous.Texture1DArray.MostDetailedMip, v.Anonymous.Texture1DArray.MipLevels),
            D3D12_SRV_DIMENSION_TEXTURE2D => (v.Anonymous.Texture2D.MostDetailedMip, v.Anonymous.Texture2D.MipLevels),
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => (v.Anonymous.Texture2DArray.MostDetailedMip, v.Anonymous.Texture2DArray.MipLevels),
            D3D12_SRV_DIMENSION_TEXTURE3D => (v.Anonymous.Texture3D.MostDetailedMip, v.Anonymous.Texture3D.MipLevels),
            D3D12_SRV_DIMENSION_TEXTURECUBE => (v.Anonymous.TextureCube.MostDetailedMip, v.Anonymous.TextureCube.MipLevels),
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => (v.Anonymous.TextureCubeArray.MostDetailedMip, v.Anonymous.TextureCubeArray.MipLevels),
            _ => return false,
        }
    };
    if most_detailed > 0 {
        return false;
    }
    let end = if mip_levels == 0 || mip_levels == u32::MAX {
        res_mips
    } else {
        mip_levels.min(res_mips)
    };
    target_min_mip < end
}

/// Compute the exclusive upper mip cutoff `Some(cutoff)` for Layer 4B Phase-1 live fine-mip
/// eviction on a cold tiled texture:
/// - Fail-closed `None` whenever `untracked_srv` is `true`, `clamp_depth == 0`, `gpu_written`,
///   `owed != 0`, `pending_evict_cutoff != 0`, `!pressure_clamp_eligible`, `< MIN_TRIM_MIPS`,
///   `< 2` groups, or texture was active within `min_cold_ms`.
/// - Strictly preserves the coarsest mapped mip group (100% resident!) AND the `mips - 3`
///   `min_lod_clamp` floor; returns `None` if zero finer mapped groups exist above the coarsest
///   resident group.
pub(super) fn live_evict_target_cutoff(
    lv: &Levels,
    untracked_srv: bool,
    now_ms: u64,
    min_cold_ms: u64,
    clamp_depth: u32,
) -> Option<u32> {
    if untracked_srv
        || clamp_depth == 0
        || lv.gpu_written
        || lv.owed != 0
        || lv.pending_evict_cutoff != 0
        || !lv.pressure_clamp_eligible
        || lv.mips < MIN_TRIM_MIPS
        || lv.groups.len() < 2
    {
        return None;
    }
    if lv.last_activity_ms != 0 && now_ms.saturating_sub(lv.last_activity_ms) < min_cold_ms {
        return None;
    }
    let coarsest_idx = lv.groups.iter().rposition(|g| g.3)?;
    let coarsest_first_mip = lv.groups[coarsest_idx].0;
    if coarsest_first_mip == 0 {
        return None;
    }
    let pclamp = effective_pressure_clamp_for_levels(lv, coarsest_first_mip, clamp_depth);
    if pclamp == 0 {
        return None;
    }
    let mut max_evict_end = 0u32;
    for k in 0..coarsest_idx {
        if !lv.groups[k].3 {
            continue;
        }
        let end = lv.levels_of(k).end;
        if end <= pclamp {
            max_evict_end = max_evict_end.max(end);
        }
    }
    (max_evict_end > 0).then_some(max_evict_end)
}

/// Pure testable state machine for Layer 4B 2-phase live fine-mip eviction
/// (`Idle -> ClampedWaitingFence -> Evicted -> Idle` on re-stream, preserving coarsest mip).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum LiveEvictPhase {
    Idle,
    ClampedWaitingFence { target_cutoff: u32 },
    Evicted { evicted_min_mip: u32 },
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct LiveEvictStateMachine {
    pub(super) phase: LiveEvictPhase,
    pub(super) cooling_fence: Option<CoolingFence>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl LiveEvictStateMachine {
    pub(super) const fn new() -> Self {
        Self { phase: LiveEvictPhase::Idle, cooling_fence: None }
    }

    /// Phase 1: check `live_evict_target_cutoff` + clamp every tracked SRV desc, arm `refused_min_mip`
    /// & `pending_evict_cutoff`, and attach `cooling_fence`. Fails closed if `untracked_srv` or any
    /// SRV is unclampable.
    pub(super) fn begin_phase1(
        &mut self,
        lv: &mut Levels,
        untracked_srv: bool,
        srvs: &mut [D3D12_SHADER_RESOURCE_VIEW_DESC],
        now_ms: u64,
        min_cold_ms: u64,
        clamp_depth: u32,
        cooling_fence: CoolingFence,
    ) -> Option<u32> {
        if !matches!(self.phase, LiveEvictPhase::Idle) || srvs.is_empty() {
            return None;
        }
        let cutoff = live_evict_target_cutoff(lv, untracked_srv, now_ms, min_cold_ms, clamp_depth)?;
        if srvs.iter().any(|d| !srv_can_clamp_to(lv.mips, Some(d), cutoff)) {
            return None;
        }
        for d in srvs.iter_mut() {
            let _ = clamp_srv_desc_min_lod(d, lv.mips, cutoff);
        }
        lv.pending_evict_cutoff = cutoff;
        lv.set_refused_min_mip(lv.refused_min_mip.max(cutoff));
        self.phase = LiveEvictPhase::ClampedWaitingFence { target_cutoff: cutoff };
        self.cooling_fence = Some(cooling_fence);
        Some(cutoff)
    }

    /// Phase 2: once `cooling_fence` completes, unmap fine groups `< coarsest_idx` strictly below
    /// `target_cutoff` while keeping the coarsest mapped mip 100% resident. Returns freed tiles.
    pub(super) fn poll_phase2(&mut self, lv: &mut Levels, untracked_srv: bool) -> u64 {
        let LiveEvictPhase::ClampedWaitingFence { target_cutoff } = self.phase else {
            return 0;
        };
        if !self.cooling_fence.as_ref().is_some_and(CoolingFence::is_complete) {
            return 0;
        }
        self.cooling_fence = None;
        if untracked_srv || lv.pending_evict_cutoff != target_cutoff || lv.gpu_written || lv.owed != 0 {
            lv.pending_evict_cutoff = 0;
            self.phase = LiveEvictPhase::Idle;
            return 0;
        }
        let Some(coarsest_idx) = lv.groups.iter().rposition(|g| g.3) else {
            lv.pending_evict_cutoff = 0;
            self.phase = LiveEvictPhase::Idle;
            return 0;
        };
        if lv.groups[coarsest_idx].0 < target_cutoff {
            lv.pending_evict_cutoff = 0;
            self.phase = LiveEvictPhase::Idle;
            return 0;
        }
        let mut freed = 0u64;
        for k in 0..coarsest_idx {
            if lv.groups[k].3 && lv.levels_of(k).end <= target_cutoff {
                lv.groups[k].3 = false;
                lv.clear_group_private(k);
                freed = freed.saturating_add(lv.groups[k].2 as u64);
            }
        }
        lv.pending_evict_cutoff = 0;
        lv.evicted_min_mip = lv.evicted_min_mip.max(target_cutoff);
        lv.residency_gen = lv.residency_gen.wrapping_add(1);
        self.phase = LiveEvictPhase::Evicted { evicted_min_mip: lv.evicted_min_mip };
        freed
    }

    /// Re-stream finer mips: after fine tiles are mapped and uploaded, restore SRV clamps from
    /// `original_srvs` down to the new `finest_mapped_mip()`.
    pub(super) fn finish_restream(
        &mut self,
        lv: &mut Levels,
        original_srvs: &[D3D12_SHADER_RESOURCE_VIEW_DESC],
        live_srvs: &mut [D3D12_SHADER_RESOURCE_VIEW_DESC],
    ) {
        let finest = lv.finest_mapped_mip().unwrap_or(0);
        lv.pending_evict_cutoff = 0;
        lv.evicted_min_mip = lv.evicted_min_mip.min(finest);
        lv.set_refused_min_mip(finest.min(lv.refused_min_mip));
        for (live, orig) in live_srvs.iter_mut().zip(original_srvs.iter()) {
            *live = *orig;
            if lv.refused_min_mip > 0 {
                let _ = clamp_srv_desc_min_lod(live, lv.mips, lv.refused_min_mip);
            }
        }
        if lv.evicted_min_mip == 0 {
            self.phase = LiveEvictPhase::Idle;
        } else {
            self.phase = LiveEvictPhase::Evicted { evicted_min_mip: lv.evicted_min_mip };
        }
    }
}

/// Phase-1 -> Phase-2 in-flight live fine-mip eviction entry awaiting GPU `CoolingFence`.
struct PendingLiveMipUnmap {
    dev_key: usize,
    key: usize,
    placement_key: usize,
    adopted: bool,
    target_cutoff: u32,
    residency_gen: u64,
    cooling_fence: CoolingFence,
}

static PENDING_LIVE_MIP_UNMAPS: Mutex<Vec<PendingLiveMipUnmap>> = Mutex::new(Vec::new());
static PENDING_LIVE_MIP_UNMAPS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LIVE_EVICT_IN_FLIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Layer 4B live fine-mip eviction telemetry:
/// `[0]` Phase-1 textures clamped, `[1]` Phase-2 textures unmapped, `[2]` Phase-2 fine tiles freed,
/// `[3]` fail-closed skips (untracked/unclampable/raw overwrite/quiesce fail).
static LIVE_MIP_EVICT_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[allow(dead_code)]
pub(super) fn live_mip_evict_stats_snapshot() -> (u64, u64, u64, u64) {
    let l = |i: usize| LIVE_MIP_EVICT_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
    (l(0), l(1), l(2), l(3))
}

/// Synthesize a default single-slice `TEXTURE2D` SRV description for a `NULL`-desc SRV so a
/// non-zero mip clamp can still be applied cleanly without modifying the caller's pointer.
pub(super) fn default_tex2d_srv_desc(rdesc: &D3D12_RESOURCE_DESC) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    if rdesc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || rdesc.DepthOrArraySize != 1
        || rdesc.SampleDesc.Count != 1
        || rdesc.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN
    {
        return None;
    }
    Some(D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: rdesc.Format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: if rdesc.MipLevels == 0 { u32::MAX } else { rdesc.MipLevels as u32 },
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    })
}

/// Compute the mip range to record into `Levels::min_srv_mip` inside
/// `prepare_and_note_srv_for_mip_trim`. Deliberate `trim_only_clamp` (`trimmed_min_mip` /
/// `UCL_PRESSURE_MIP_CLAMP`) raises the recorded start mip, whereas temporary `refused_min_mip`
/// clamping is excluded so transient budget refusals never poison `min_srv_mip` and permanently
/// suppress fine-mip retries once headroom returns.
pub(super) fn srv_recorded_mip_range(
    res_mips: u32,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    was_clamped: bool,
    trim_only_clamp: u32,
) -> std::ops::Range<u32> {
    let raw = srv_mip_range(res_mips, desc);
    if !was_clamped || raw.is_empty() {
        raw
    } else {
        raw.start.max(trim_only_clamp).min(raw.end - 1)..raw.end
    }
}

/// Whether proactive mip-clamp / mip-trim pressure is active: engages as soon as adapter local
/// usage crosses `UCL_LOCAL_BUDGET` (`local_over_budget_active`) OR OS hard VRAM reclaim engages
/// (`hard_reclaim_active`), matching `present`, `view_at`, `retirement`, and `TilePool` so newly
/// streamed textures clamp and skip mip 0 BEFORE local VRAM hits the OS paging cliff.
#[inline]
fn mip_pressure_active() -> bool {
    // Shared direct memory can be exhausted even while LOCAL is below its ceiling.
    // Observe-only mode reports Green through level(). Soft only trims idle pools.
    local_budget::hard_reclaim_active()
        || local_budget::local_over_budget_active()
        || local_budget::local_pressure_active()
        || super::super::governor::level() >= super::super::governor::Level::Hard
}

/// Whether proactive mip pressure is active solely due to transient local VRAM pressure /
/// `UCL_LOCAL_BUDGET` overshoot (without OS hard reclaim or governor `Hard`/`Critical`).
/// Fine mips skipped or clamped under transient local pressure stay recoverable (`refused_min_mip`
/// + incremental retry, preserving unclamped `min_srv_mip` and `TRACKED_SRVS` base desc) rather
/// than irreversibly locking `trimmed_min_mip`.
#[inline]
fn transient_local_pressure_only() -> bool {
    !local_budget::hard_reclaim_active()
        && super::super::governor::level() < super::super::governor::Level::Hard
        && (local_budget::local_pressure_active() || local_budget::local_over_budget_active())
}

/// Atomically prepare a mip-clamped SRV description (when `trimmed_min_mip > 0` or hard VRAM
/// pressure is active) AND record the resulting SRV's minimum readable mip (`min_srv_mip`) under
/// the same `DEFERRED` or `PAGES` lock. Combining both eliminates the race where a concurrent
/// `map_levels` or `trim_levels_under_pressure` trims mip 0 between clamp-check and usage-note.
/// Never invokes COM calls while holding `DEFERRED` or `PAGES`.
pub(in crate::hle::d3d12x) fn prepare_and_note_srv_for_mip_trim(
    resource: usize,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    res_desc: impl FnOnce() -> Option<D3D12_RESOURCE_DESC>,
) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    prepare_and_note_srv_for_mip_trim_status(resource, desc, res_desc).0
}

/// Like [`prepare_and_note_srv_for_mip_trim`], also returning `true` in `.1` whenever the SRV was
/// clamped specifically because of a temporary `refused_min_mip > 0` budget refusal (so callers
/// keep the slot in `TRACKED_SRVS` and restore `ResourceMinLODClamp` once retry maps fine mips).
pub(in crate::hle::d3d12x) fn prepare_and_note_srv_for_mip_trim_status(
    resource: usize,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    res_desc: impl FnOnce() -> Option<D3D12_RESOURCE_DESC>,
) -> (Option<D3D12_SHADER_RESOURCE_VIEW_DESC>, bool) {
    let mip_trim = mip_trim_pressure_enabled();
    let refused_on = refused_mip_clamp_enabled();
    let refused_any = refused_on && REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed) != 0;
    if (!mip_trim && !refused_any) || resource == 0 {
        return (None, false);
    }
    if desc.is_some_and(|v| v.ViewDimension == D3D12_SRV_DIMENSION_BUFFER) {
        return (None, false);
    }
    if LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) == 0 && !any_deferred() {
        return (None, false);
    }
    let hard_active = mip_trim && mip_pressure_active();
    let base_pclamp = if hard_active { pressure_mip_clamp() } else { 0 };
    let may_clamp = hard_active
        || base_pclamp > 0
        || (mip_trim && TRIMMED_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed) != 0)
        || refused_any;

    let mut target_key = resource;
    let mut deferred_rdesc: Option<D3D12_RESOURCE_DESC> = None;
    let mut resolved_from_deferred = false;
    if any_deferred() {
        let mut d = lock_deferred();
        if let Some(entry) = d.as_mut().and_then(|m| m.get_mut(&resource)) {
            if let Some(real_res) = &entry.materialized {
                if entry.materialized_reserved {
                    target_key = real_res.as_raw() as usize;
                    deferred_rdesc = Some(entry.desc);
                    resolved_from_deferred = true;
                } else {
                    return (None, false);
                }
            } else {
                let transient_pressure = hard_active && transient_local_pressure_only();
                let res_mips = entry.desc.MipLevels.max(1) as u32;
                let dim_pclamp = if hard_active {
                    live_pressure_clamp_for_dims(entry.desc.Width, entry.desc.Height)
                } else {
                    0
                };
                let clamp = if dim_pclamp > 0 {
                    deferred_pressure_clamp(&entry.desc, entry.prefer_committed || entry.prefer_small_tex, dim_pclamp)
                } else {
                    0
                };
                let mut clamped_out = None;
                if clamp > 0 {
                    let candidate = match desc {
                        Some(v) => Some(*v),
                        None => default_tex2d_srv_desc(&entry.desc),
                    };
                    if let Some(mut out) = candidate {
                        if clamp_srv_desc_min_lod(&mut out, res_mips, clamp) {
                            MIP_TRIM_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            clamped_out = Some(out);
                        }
                    }
                }
                let effective = if transient_pressure { desc } else { clamped_out.as_ref().or(desc) };
                let range = srv_mip_range(res_mips, effective);
                if !range.is_empty() {
                    entry.min_srv_mip = Some(entry.min_srv_mip.map_or(range.start, |prev| prev.min(range.start)));
                }
                return (clamped_out, transient_pressure && clamped_out.is_some());
            }
        }
    }
    if !resolved_from_deferred && !is_adopted_page_target(target_key) {
        return (None, false);
    }
    // Fetch `ID3D12Resource::GetDesc` strictly outside `PAGES` when a NULL-desc SRV might need
    // clamping so no COM call ever runs under `PAGES`.
    let fallback_rdesc = if desc.is_none() && may_clamp {
        deferred_rdesc.or_else(res_desc)
    } else {
        deferred_rdesc
    };
    let mut g = lock_pages();
    for pages in g.values_mut().flatten() {
        let Some(t) = pages.targets.get_mut(&target_key) else { continue };
        let Some(lv) = t.levels.as_mut() else { return (None, false) };
        lv.last_activity_ms = live_evict_clock_ms();
        // Fail closed against Layer 4B live fine-mip eviction if an explicit non-null texture SRV
        // views only mip 0 (`end <= 1`), starts at `MostDetailedMip > 0` (clamping would shift
        // shader-visible mip indices), or uses an unclampable view dimension.
        if let Some(v) = desc {
            if !srv_can_clamp_to(lv.mips, Some(v), 1) {
                lv.untracked_srv = true;
            }
        }
        let mut clamped_out = None;
        let mut trim_only_clamp = 0u32;
        let mut refused_clamped = false;
        if may_clamp {
            let transient_pressure = hard_active && transient_local_pressure_only();
            let last_first = lv.groups.last().map_or(0, |grp| grp.0);
            let trimmed_clamp = if mip_trim { lv.trimmed_min_mip } else { 0 };
            let mut refused_clamp = if refused_on { lv.refused_min_mip } else { 0 };
            trim_only_clamp = trimmed_clamp.min(last_first);
            let dim_pclamp = if hard_active {
                live_pressure_clamp_for_dims(u64::from(lv.width), lv.height)
            } else {
                0
            };
            if dim_pclamp > 0 {
                let pc = effective_pressure_clamp_for_levels(lv, last_first, dim_pclamp);
                if transient_pressure {
                    // Keep transient local-pressure clamps recoverable: exclude from
                    // `trim_only_clamp` so `min_srv_mip` is not poisoned and `TRACKED_SRVS` keeps
                    // the unclamped base descriptor for automatic sharpening once pressure subsides.
                    refused_clamp = refused_clamp.max(pc);
                } else {
                    trim_only_clamp = trim_only_clamp.max(pc);
                }
            }
            let clamp = trim_only_clamp.max(refused_clamp).min(last_first);
            if clamp > 0 {
                let candidate = match desc {
                    Some(v) => Some(*v),
                    None => fallback_rdesc.as_ref().and_then(default_tex2d_srv_desc),
                };
                if let Some(mut out) = candidate {
                    if clamp_srv_desc_min_lod(&mut out, lv.mips, clamp) {
                        MIP_TRIM_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if refused_clamp > trim_only_clamp {
                            refused_clamped = true;
                            let n = REFUSED_CLAMP_SRVS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                            if n == 1 || n.is_power_of_two() {
                                crate::xlog_info!("D3D12.X: refused-mip SRV clamp: {n} SRV(s) clamped to finest mapped mip (last clamp={clamp})");
                            }
                        }
                        clamped_out = Some(out);
                    }
                }
            }
        }
        if mip_trim {
            let range = srv_recorded_mip_range(lv.mips, desc, clamped_out.is_some(), trim_only_clamp);
            if !range.is_empty() {
                lv.min_srv_mip = Some(lv.min_srv_mip.map_or(range.start, |prev| prev.min(range.start)));
            }
        }
        return (clamped_out, refused_clamped);
    }
    (None, false)
}

/// Belt-and-suspenders clamp for deferred SRV rewrites (`flush_deferred_srv_rewrites`,
/// `copy_console_slots`, `rebind_deferred_copies`): ensures a materialized reserved target whose
/// `trimmed_min_mip > 0` never gets an unclamped SRV written.
pub(in crate::hle::d3d12x) fn clamp_srv_for_trimmed_target(
    real_key: usize,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    res_desc: impl FnOnce() -> Option<D3D12_RESOURCE_DESC>,
) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    clamp_srv_for_trimmed_target_status(real_key, desc, res_desc).0
}

/// Like [`clamp_srv_for_trimmed_target`], also returning `true` in `.1` when a temporary
/// `refused_min_mip > 0` clamp contributed to the effective clamp (so `flush_deferred_srv_rewrites`
/// retains the slot in `TRACKED_SRVS` until `refused_min_mip == 0`).
pub(super) fn clamp_srv_for_trimmed_target_status(
    real_key: usize,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    res_desc: impl FnOnce() -> Option<D3D12_RESOURCE_DESC>,
) -> (Option<D3D12_SHADER_RESOURCE_VIEW_DESC>, bool) {
    let mip_trim = mip_trim_pressure_enabled();
    let refused_on = refused_mip_clamp_enabled();
    if real_key == 0
        || ((!mip_trim || TRIMMED_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0)
            && (!refused_on || REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0))
    {
        return (None, false);
    }
    let Some((res_mips, clamp, refused_active)) = ({
        let g = lock_pages();
        let mut found = None;
        for pages in g.values().flatten() {
            let Some(t) = pages.targets.get(&real_key) else { continue };
            let Some(lv) = t.levels.as_ref() else { break };
            let trimmed_c = if mip_trim { lv.trimmed_min_mip } else { 0 };
            let refused_c = if refused_on { lv.refused_min_mip } else { 0 };
            let c = trimmed_c.max(refused_c);
            if c > 0 {
                found = Some((lv.mips, c, refused_c > trimmed_c));
            }
            break;
        }
        found
    }) else {
        return (None, false);
    };
    let Some(mut out) = (match desc {
        Some(v) => Some(*v),
        None => res_desc().as_ref().and_then(default_tex2d_srv_desc),
    }) else {
        return (None, refused_active);
    };
    if clamp_srv_desc_min_lod(&mut out, res_mips, clamp) {
        MIP_TRIM_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (Some(out), refused_active)
    } else {
        (None, refused_active)
    }
}

/// Fast check whether `real_key` (a materialized reserved target or directly adopted page target)
/// currently has an active `trimmed_min_mip > 0` or `refused_min_mip > 0` SRV mip clamp.
pub(super) fn target_has_active_mip_clamp(real_key: usize) -> bool {
    let mip_trim = mip_trim_pressure_enabled();
    let refused_on = refused_mip_clamp_enabled();
    if real_key == 0
        || ((!mip_trim || TRIMMED_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0)
            && (!refused_on || REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0))
    {
        return false;
    }
    let g = lock_pages();
    for pages in g.values().flatten() {
        let Some(t) = pages.targets.get(&real_key) else { continue };
        let Some(lv) = t.levels.as_ref() else { return false };
        let trimmed_c = if mip_trim { lv.trimmed_min_mip } else { 0 };
        let refused_c = if refused_on { lv.refused_min_mip } else { 0 };
        return trimmed_c.max(refused_c) > 0;
    }
    false
}

/// Like [`target_has_active_mip_clamp`], also returning `true` when proactive pressure clamping
/// (`mip_pressure_active`) currently applies to this lazy-level target (so a staging SRV created
/// under transient pressure is re-created cleanly if copied into a shader-visible slot later).
pub(super) fn target_has_active_mip_clamp_or_pressure(real_key: usize) -> bool {
    let mip_trim = mip_trim_pressure_enabled();
    let refused_on = refused_mip_clamp_enabled();
    let pressure_on = mip_trim && mip_pressure_active();
    if real_key == 0
        || (!pressure_on
            && (!mip_trim || TRIMMED_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0)
            && (!refused_on || REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0))
    {
        return false;
    }
    let g = lock_pages();
    for pages in g.values().flatten() {
        let Some(t) = pages.targets.get(&real_key) else { continue };
        let Some(lv) = t.levels.as_ref() else { return false };
        let trimmed_c = if mip_trim { lv.trimmed_min_mip } else { 0 };
        let refused_c = if refused_on { lv.refused_min_mip } else { 0 };
        if trimmed_c.max(refused_c) > 0 {
            return true;
        }
        if pressure_on {
            let last_first = lv.groups.last().map_or(0, |grp| grp.0);
            let dim_pclamp = live_pressure_clamp_for_dims(u64::from(lv.width), lv.height);
            return effective_pressure_clamp_for_levels(lv, last_first, dim_pclamp) > 0;
        }
        return false;
    }
    false
}

/// Protect mips read by GPU copy/resolve operations (`CopyTextureRegion`, `CopyResource`,
/// `ResolveSubresource`, `ResolveSubresourceRegion`) on lazy-level or deferred sampled textures.
/// Pass the title's resource key (`placeholder_raw` for deferred, `raw` for direct) and the
/// accessed subresource (`None` for whole-resource copies -> mip 0).
pub(in crate::hle::d3d12x) fn note_copy_source_read(resource: usize, subresource: Option<u32>) {
    if !mip_trim_pressure_enabled() || resource == 0 {
        return;
    }
    if LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) == 0 && !any_deferred() {
        return;
    }
    let mut target_key = resource;
    let mut resolved_from_deferred = false;
    if any_deferred() {
        let mut d = lock_deferred();
        if let Some(entry) = d.as_mut().and_then(|m| m.get_mut(&resource)) {
            if let Some(real_res) = &entry.materialized {
                if entry.materialized_reserved {
                    target_key = real_res.as_raw() as usize;
                    resolved_from_deferred = true;
                } else {
                    return;
                }
            } else {
                let res_mips = entry.desc.MipLevels.max(1) as u32;
                let mip = subresource.map_or(0, |s| s % res_mips);
                entry.min_srv_mip = Some(entry.min_srv_mip.map_or(mip, |prev| prev.min(mip)));
                return;
            }
        }
    }
    if !resolved_from_deferred && !is_adopted_page_target(target_key) {
        return;
    }
    let mut g = lock_pages();
    for pages in g.values_mut().flatten() {
        let Some(t) = pages.targets.get_mut(&target_key) else { continue };
        if let Some(lv) = t.levels.as_mut() {
            lv.last_activity_ms = live_evict_clock_ms();
            let mip = subresource.map_or(0, |s| s % lv.mips.max(1));
            lv.min_srv_mip = Some(lv.min_srv_mip.map_or(mip, |prev| prev.min(mip)));
            if mip < lv.pending_evict_cutoff {
                lv.pending_evict_cutoff = 0;
            }
            if mip < lv.trimmed_min_mip {
                if mip == 0 {
                    TRIMMED_TEXTURE_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                }
                lv.trimmed_min_mip = mip;
            }
        }
        return;
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn target_min_srv_mip_for_test(target_key: usize) -> Option<u32> {
    let g = lock_pages();
    for pages in g.values().flatten() {
        if let Some(t) = pages.targets.get(&target_key) {
            return t.levels.as_ref().and_then(|lv| lv.min_srv_mip);
        }
    }
    None
}

/// Layer 4B Phase 2: poll queued `PendingLiveMipUnmap` entries whose GPU `CoolingFence` has
/// completed and unmap their evicted fine mip groups (`0..target_cutoff`) via `UpdateTileMappings`
/// (`NULL` or `zero_heap`), strictly preserving the coarsest resident mip group 100% resident.
/// Never polls fences or drops COM owners while holding `PAGES`.
pub(super) unsafe fn poll_live_fine_mip_eviction_bounded(
    dev_filter: Option<usize>,
    max_textures: usize,
    max_wall: Option<std::time::Duration>,
) -> (u64, u64) {
    if max_textures == 0
        || PENDING_LIVE_MIP_UNMAPS_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0
    {
        return (0, 0);
    }
    let started = std::time::Instant::now();
    let deadline = max_wall.map(|w| started + w);
    let taken = {
        let mut q = PENDING_LIVE_MIP_UNMAPS.lock().unwrap_or_else(|e| e.into_inner());
        let v = std::mem::take(&mut *q);
        PENDING_LIVE_MIP_UNMAPS_COUNT.store(0, std::sync::atomic::Ordering::Release);
        v
    };
    let mut ready = Vec::new();
    let mut keep = Vec::new();
    for entry in taken {
        if ready.len() < max_textures
            && dev_filter.is_none_or(|d| d == entry.dev_key)
            && entry.cooling_fence.is_complete()
        {
            ready.push(entry);
        } else {
            keep.push(entry);
        }
    }
    if !keep.is_empty() {
        let mut q = PENDING_LIVE_MIP_UNMAPS.lock().unwrap_or_else(|e| e.into_inner());
        q.extend(keep);
        PENDING_LIVE_MIP_UNMAPS_COUNT.store(q.len(), std::sync::atomic::Ordering::Release);
    }
    if ready.is_empty() {
        return (0, 0);
    }
    let adopted_keys: Vec<usize> = ready.iter().filter(|e| e.adopted).map(|e| e.key).collect();
    let leased_adopted: HashMap<usize, ID3D12Resource> =
        lease_adopted_page_targets(&adopted_keys).into_iter().collect();
    let mut leased_unadopted: Vec<ID3D12Resource> = Vec::new();
    let mut unclamp_rewrites: Vec<usize> = Vec::new();
    let mut deferred_back: Vec<PendingLiveMipUnmap> = Vec::new();
    let now = std::time::Instant::now();
    let mut evicted_textures = 0u64;
    let mut evicted_tiles = 0u64;
    {
        let mut g = lock_pages();
        let mut iter = ready.into_iter();
        while let Some(entry) = iter.next() {
            if evicted_textures > 0 && deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
                deferred_back.push(entry);
                deferred_back.extend(iter);
                break;
            }
            let Some(Some(pages)) = g.get_mut(&entry.dev_key) else { continue };
            let res: &ID3D12Resource = if entry.adopted {
                let Some(r) = leased_adopted.get(&entry.key) else { continue };
                r
            } else {
                // (gone from the targets it may be a freed object: `dead_textures` ends them)
                if !pages.targets.contains_key(&entry.key) {
                    continue;
                }
                let raw = entry.key as *mut c_void;
                let Some(r) = ID3D12Resource::from_raw_borrowed(&raw).cloned() else { continue };
                leased_unadopted.push(r);
                leased_unadopted.last().unwrap()
            };
            let Some(t) = pages.targets.get_mut(&entry.key) else { continue };
            let Some(lv) = t.levels.as_mut() else { continue };
            let stale_or_unsafe = !t.mapped
                || lv.pending_evict_cutoff != entry.target_cutoff
                || lv.residency_gen != entry.residency_gen
                || lv.gpu_written
                || lv.owed != 0
                || upload_pins::is_upload_busy(entry.key)
                || is_untracked_srv_target(entry.key, entry.placement_key, lv);
            if stale_or_unsafe {
                if upload_pins::is_upload_busy(entry.key) {
                    upload_pins::note_unmap_put_off_once();
                    deferred_back.push(entry);
                    continue;
                }
                if lv.pending_evict_cutoff == entry.target_cutoff {
                    lv.pending_evict_cutoff = 0;
                    if let Some(fm) = lv.finest_mapped_mip() {
                        if fm < lv.refused_min_mip && lv.set_refused_min_mip(fm) {
                            unclamp_rewrites.push(entry.placement_key);
                        }
                    }
                }
                continue;
            }
            let Some(coarsest_idx) = lv.groups.iter().rposition(|grp| grp.3) else {
                lv.pending_evict_cutoff = 0;
                continue;
            };
            if lv.groups[coarsest_idx].0 < entry.target_cutoff {
                lv.pending_evict_cutoff = 0;
                continue;
            }
            let mut ranges = Vec::new();
            let (mut gone, mut gone_extra) = (Vec::new(), Vec::new());
            let mut freed_tiles = 0u64;
            let mut removed_ranges = Vec::new();
            for k in 0..coarsest_idx {
                let r = lv.levels_of(k);
                if !lv.groups[k].3 || r.end > entry.target_cutoff {
                    continue;
                }
                let (sub, _, n, _) = lv.groups[k];
                lv.groups[k].3 = false;
                lv.clear_group_private(k);
                lv.owed &= !(1u64.checked_shl(k as u32).unwrap_or(0));
                ranges.push((sub, n));
                freed_tiles = freed_tiles.saturating_add(n as u64);
                removed_ranges.push(r);
                let (used, used_extra) = std::mem::take(&mut lv.group_tiles[k]);
                gone.extend(used);
                gone_extra.extend(used_extra);
            }
            lv.pending_evict_cutoff = 0;
            if ranges.is_empty() {
                continue;
            }
            lv.evicted_min_mip = lv.evicted_min_mip.max(entry.target_cutoff);
            lv.residency_gen = lv.residency_gen.wrapping_add(1);
            let _ = lv.set_refused_min_mip(lv.refused_min_mip.max(entry.target_cutoff));
            let mut freed_texels = 0u64;
            if let Some(tm) = t.texels.as_mut() {
                for r in removed_ranges {
                    let sub_texels = range_texels(tm.width, tm.height, tm.depth, tm.dim, r);
                    let delta = tm.resident_texels.min(sub_texels);
                    tm.resident_texels -= delta;
                    freed_texels = freed_texels.saturating_add(delta);
                }
            }
            let new_mapped_bytes = target_mapped_bytes(t);
            let mut last_signaled = false;
            for (sub, n) in ranges {
                if n == 0 {
                    continue;
                }
                last_signaled = if pages.zero_heap.is_some() {
                    pages.map_zero_range(res, sub, n)
                } else {
                    pages.unmap_range(res, sub, n)
                };
            }
            let proof = last_signaled.then(|| CoolingFence::from_pages_fence(&pages.fence, pages.value));
            pages.release_tiles_with_fence(gone, gone_extra, now, true, proof.as_ref());
            if freed_texels > 0 {
                TEXEL_STATS[3].fetch_sub(freed_texels, std::sync::atomic::Ordering::Relaxed);
            }
            LEVEL_STATS[2].fetch_sub(freed_tiles, std::sync::atomic::Ordering::Relaxed);
            if super::super::real::view_at_release_active() {
                super::super::real::note_view_at_pages_bytes(entry.key, new_mapped_bytes);
            }
            evicted_textures += 1;
            evicted_tiles = evicted_tiles.saturating_add(freed_tiles);
        }
    }
    drop(leased_adopted);
    drop(leased_unadopted);
    if !deferred_back.is_empty() {
        let mut q = PENDING_LIVE_MIP_UNMAPS.lock().unwrap_or_else(|e| e.into_inner());
        q.extend(deferred_back);
        PENDING_LIVE_MIP_UNMAPS_COUNT.store(q.len(), std::sync::atomic::Ordering::Release);
    }
    for pk in unclamp_rewrites {
        enqueue_pending_deferred_rewrite(pk);
    }
    if evicted_textures > 0 {
        let tot_tex = LIVE_MIP_EVICT_STATS[1].fetch_add(evicted_textures, std::sync::atomic::Ordering::Relaxed)
            + evicted_textures;
        let tot_tiles = LIVE_MIP_EVICT_STATS[2].fetch_add(evicted_tiles, std::sync::atomic::Ordering::Relaxed)
            + evicted_tiles;
        if tot_tex <= 8 || tot_tex.is_power_of_two() {
            crate::xlog_info!(
                "D3D12.X: live fine-mip eviction phase 2: unmapped {evicted_textures} texture(s), freed {evicted_tiles} fine tiles ({} MiB; cumulative {tot_tex} textures, {tot_tiles} tiles)",
                (evicted_tiles * PAGE as u64) >> 20,
            );
        }
    }
    (evicted_textures, evicted_tiles)
}

struct LiveEvictCandidate {
    key: usize,
    placement_key: usize,
    adopted: bool,
    target_cutoff: u32,
    mips: u32,
    last_activity_ms: u64,
    residency_gen: u64,
    mapped_fine_tiles: u64,
    prev_refused_min_mip: u32,
}

/// Layer 4B Phase 1: under local VRAM pressure, select cold live tiled textures with
/// `!untracked_srv` and `mapped_fine_mips > 0` (preserving coarsest resident mip & `min_lod_clamp`
/// floor), rewrite all tracked SRVs under shared-view quiescence to raise `ResourceMinLODClamp`
/// past evicted fine mips, signal all active GPU queues, and enqueue Phase 2 unmap behind the
/// resulting `CoolingFence`. Fails closed on any untracked/unclampable SRV, raw overwrite,
/// quiescence timeout, or signal failure.
pub(super) unsafe fn begin_live_fine_mip_eviction_with_deadline(
    dev: &ID3D12Device,
    dev_key: usize,
    queue_wait: std::time::Duration,
    deadline: Option<std::time::Instant>,
) -> u64 {
    begin_live_fine_mip_eviction_inner(dev, dev_key, queue_wait, deadline, false)
}

unsafe fn begin_live_fine_mip_eviction_inner(
    dev: &ID3D12Device,
    dev_key: usize,
    queue_wait: std::time::Duration,
    deadline: Option<std::time::Instant>,
    from_present_drain: bool,
) -> u64 {
    if !live_mip_evict_enabled()
        || !refused_mip_clamp_enabled()
        || !srv_tracking_enabled()
        || !mip_pressure_active()
        || LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) == 0
        || dev.GetDeviceRemovedReason().is_err()
    {
        return 0;
    }
    if LIVE_EVICT_IN_FLIGHT
        .compare_exchange(
            false,
            true,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        )
        .is_err()
    {
        return 0;
    }
    struct InFlightGuard;
    impl Drop for InFlightGuard {
        fn drop(&mut self) {
            LIVE_EVICT_IN_FLIGHT.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    let _in_flight = InFlightGuard;

    let now = std::time::Instant::now();
    if deadline.is_some_and(|dl| now >= dl) {
        return 0;
    }
    let bypass_midframe_timeout_cooldown = from_present_drain
        && LIVE_EVICT_MIDFRAME_TIMED_OUT.swap(false, std::sync::atomic::Ordering::AcqRel);
    {
        let mut last = LAST_LIVE_EVICT_AT.lock().unwrap_or_else(|e| e.into_inner());
        if !bypass_midframe_timeout_cooldown
            && !should_run_live_mip_evict(*last, now, LIVE_MIP_EVICT_MIN_INTERVAL)
        {
            return 0;
        }
        *last = Some(now);
    }

    let now_ms = live_evict_clock_ms();

    // Step 1: Under `PAGES`, collect cold live candidates with `!untracked_srv` and mapped fine mips.
    let mut candidates: Vec<LiveEvictCandidate> = {
        let g = lock_pages();
        let Some(Some(pages)) = g.get(&dev_key) else { return 0 };
        let mut out = Vec::new();
        for (scanned, (&key, t)) in pages.targets.iter().enumerate() {
            if (scanned & 1023) == 1023
                && deadline.is_some_and(|dl| std::time::Instant::now() >= dl)
            {
                break;
            }
            if !t.mapped || pages.mapped_dirty.contains(&key) {
                continue;
            }
            let Some(lv) = t.levels.as_ref() else { continue };
            // Textures with `min_srv_mip == None` are already handled by lossless/Pass-2 trim.
            if lv.min_srv_mip.is_none() {
                continue;
            }
            let meta = pages.target_meta(key, t.va);
            let untracked = is_untracked_srv_target(key, meta.placement_key, lv);
            let dim_pclamp = live_pressure_clamp_for_dims(u64::from(lv.width), lv.height);
            let Some(target_cutoff) = live_evict_target_cutoff(
                lv,
                untracked,
                now_ms,
                LIVE_MIP_EVICT_MIN_COLD_MS,
                dim_pclamp,
            ) else {
                continue;
            };
            let mapped_fine_tiles: u64 = lv
                .groups
                .iter()
                .enumerate()
                .filter(|&(k, grp)| grp.3 && lv.levels_of(k).end <= target_cutoff)
                .map(|(_, grp)| grp.2 as u64)
                .sum();
            if mapped_fine_tiles == 0 {
                continue;
            }
            out.push(LiveEvictCandidate {
                key,
                placement_key: meta.placement_key,
                adopted: meta.adopted,
                target_cutoff,
                mips: lv.mips,
                last_activity_ms: lv.last_activity_ms,
                residency_gen: lv.residency_gen,
                mapped_fine_tiles,
                prev_refused_min_mip: lv.refused_min_mip,
            });
        }
        out
    };
    if candidates.is_empty() {
        return 0;
    }
    candidates.sort_unstable_by_key(|c| (c.last_activity_ms, std::cmp::Reverse(c.mapped_fine_tiles)));
    let max_per_pass = live_mip_evict_max_per_pass_for(live_mip_evict_escalated_for(
        live_mip_evict_local_over_os_budget(),
        super::super::governor::level(),
    ));

    // Step 2: Strictly outside `PAGES`, verify candidates in bounded chunks until `max_per_pass`
    // eligible textures are gathered (avoiding head-of-line starvation when the oldest entries are
    // unclampable or untracked). Fail closed if a viewed texture has zero tracked SRVs.
    let mut eligible: Vec<LiveEvictCandidate> = Vec::with_capacity(max_per_pass.min(candidates.len()));
    let mut cand_iter = candidates.into_iter();
    let mut chunk: Vec<LiveEvictCandidate> = Vec::with_capacity(LIVE_MIP_EVICT_SRV_CHECK_BATCH);
    while eligible.len() < max_per_pass {
        if deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
            break;
        }
        chunk.clear();
        for _ in 0..LIVE_MIP_EVICT_SRV_CHECK_BATCH {
            let Some(c) = cand_iter.next() else { break };
            chunk.push(c);
        }
        if chunk.is_empty() {
            break;
        }
        let tracked_guard = TRACKED_SRVS.lock().unwrap();
        let Some(tracked) = tracked_guard.as_ref() else { return 0 };
        let remaining = max_per_pass - eligible.len();
        let picked = select_live_evict_eligible(std::mem::take(&mut chunk), remaining, |c| {
            if is_untracked_srv_resource(c.key) || is_untracked_srv_resource(c.placement_key) {
                LIVE_MIP_EVICT_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return false;
            }
            let entries = tracked.collect_entries_for_resource(c.placement_key);
            if entries.is_empty() {
                mark_untracked_srv(c.placement_key);
                LIVE_MIP_EVICT_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return false;
            }
            if entries
                .iter()
                .any(|(_, e)| !srv_can_clamp_to(c.mips, e.desc.as_ref(), c.target_cutoff))
            {
                LIVE_MIP_EVICT_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return false;
            }
            true
        });
        eligible.extend(picked);
    }
    if eligible.is_empty() {
        return 0;
    }

    // Step 2.5: Arm `pending_evict_cutoff` and raise `refused_min_mip` BEFORE rewriting existing
    // SRVs so any concurrent `CreateShaderResourceView` is immediately clamped too (zero race).
    let mut armed: Vec<LiveEvictCandidate> = Vec::with_capacity(eligible.len());
    {
        let mut g = lock_pages();
        let Some(Some(pages)) = g.get_mut(&dev_key) else { return 0 };
        for mut c in eligible {
            let Some(t) = pages.targets.get_mut(&c.key) else { continue };
            let Some(lv) = t.levels.as_mut() else { continue };
            if !t.mapped
                || lv.pending_evict_cutoff != 0
                || lv.residency_gen != c.residency_gen
                || lv.gpu_written
                || lv.owed != 0
                || is_untracked_srv_target(c.key, c.placement_key, lv)
            {
                continue;
            }
            c.prev_refused_min_mip = lv.refused_min_mip;
            lv.pending_evict_cutoff = c.target_cutoff;
            let _ = lv.set_refused_min_mip(lv.refused_min_mip.max(c.target_cutoff));
            armed.push(c);
        }
    }
    if armed.is_empty() {
        return 0;
    }

    let cutoff_by_pk: HashMap<usize, (u32, u32)> = armed
        .iter()
        .map(|c| (c.placement_key, (c.target_cutoff, c.mips)))
        .collect();

    // Step 3: Under shared-view quiescence, revalidate and rewrite ALL tracked SRVs of each armed
    // texture to raise `ResourceMinLODClamp >= target_cutoff` while keeping every slot tracked.
    let mut limit = queue_wait.min(LIVE_MIP_EVICT_QUIESCE_MAX_WAIT);
    if let Some(dl) = deadline {
        limit = limit.min(dl.saturating_duration_since(std::time::Instant::now()));
    }
    let quiesce_res = with_quiescent_epochs_wait_with(
        srv_tracking_enabled(),
        &SHARED_VIEW_EPOCHS,
        Some(&SHARED_VIEW_EPOCHS_CV),
        super::super::alloc_pool::SubmissionReceipt::is_complete,
        super::super::alloc_pool::wait_all_receipts_until,
        true,
        || super::super::deferred_queue::has_held_queues() || super::super::list_x::has_armed_gpu_waits(),
        limit,
        || {
            let mut slot_candidates: Vec<(SrvSlot, u64)> = Vec::new();
            let mut expected_counts: HashMap<usize, usize> = HashMap::new();
            {
                let tracked_guard = TRACKED_SRVS.lock().unwrap();
                let Some(tracked) = tracked_guard.as_ref() else {
                    return HashSet::new();
                };
                for (&pk, &(cutoff, mips)) in &cutoff_by_pk {
                    if is_untracked_srv_resource(pk) {
                        continue;
                    }
                    let entries = tracked.collect_entries_for_resource(pk);
                    if entries.is_empty()
                        || entries
                            .iter()
                            .any(|(_, e)| !srv_can_clamp_to(mips, e.desc.as_ref(), cutoff))
                    {
                        continue;
                    }
                    expected_counts.insert(pk, entries.len());
                    for (slot, e) in entries {
                        slot_candidates.push((slot, e.generation));
                    }
                }
            }
            if slot_candidates.is_empty() {
                return HashSet::new();
            }
            run_exact_tracked_srv_mutations_locked_keeping(
                slot_candidates,
                lease_tracked_srv_resource,
                |slots| super::super::console_heap::view_slot_words(slots),
                false,
                |mutations, _keep_slots| {
                    let mut by_pk: HashMap<usize, Vec<usize>> = HashMap::new();
                    for (idx, m) in mutations.iter().enumerate() {
                        by_pk.entry(m.entry.resource).or_default().push(idx);
                    }
                    // Under `TRACKED_SRV_WRITES` (held by caller), verify zero new slots were
                    // inserted for `pk` between snapshot and write lock.
                    let live_counts: HashMap<usize, usize> = {
                        let tracked_guard = TRACKED_SRVS.lock().unwrap();
                        by_pk
                            .keys()
                            .map(|&pk| {
                                let cnt = tracked_guard
                                    .as_ref()
                                    .map_or(0, |tr| tr.slot_count_for_resource(pk));
                                (pk, cnt)
                            })
                            .collect()
                    };
                    let mut clamped_pks: HashSet<usize> = HashSet::new();
                    let mut real_cache: HashMap<usize, Option<ID3D12Resource>> = HashMap::new();
                    for (pk, idxs) in by_pk {
                        let Some(&(cutoff, mips)) = cutoff_by_pk.get(&pk) else { continue };
                        if is_untracked_srv_resource(pk)
                            || expected_counts.get(&pk).copied() != Some(idxs.len())
                            || live_counts.get(&pk).copied() != Some(idxs.len())
                        {
                            LIVE_MIP_EVICT_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            continue;
                        }
                        let mut prepared: Vec<(usize, D3D12_SHADER_RESOURCE_VIEW_DESC)> =
                            Vec::with_capacity(idxs.len());
                        let mut all_ok = true;
                        for &idx in &idxs {
                            let m = &mutations[idx];
                            let cached = real_cache
                                .entry(m.entry.resource)
                                .or_insert_with(|| materialized_resource(m.entry.resource));
                            let real_res: &ID3D12Resource = match cached.as_ref() {
                                Some(r) => r,
                                None if !is_deferred(m.entry.resource) => m.resource,
                                None => {
                                    all_ok = false;
                                    break;
                                }
                            };
                            let Some(mut desc) = (match m.entry.desc {
                                Some(v) => Some(v),
                                None => default_tex2d_srv_desc(&real_res.GetDesc()),
                            }) else {
                                all_ok = false;
                                break;
                            };
                            if !srv_can_clamp_to(mips, Some(&desc), cutoff) {
                                all_ok = false;
                                break;
                            }
                            let _ = clamp_srv_desc_min_lod(&mut desc, mips, cutoff);
                            if srv_mip_range(mips, Some(&desc)).start < cutoff {
                                all_ok = false;
                                break;
                            }
                            prepared.push((idx, desc));
                        }
                        if !all_ok || prepared.is_empty() {
                            LIVE_MIP_EVICT_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            continue;
                        }
                        for (idx, desc) in prepared {
                            let m = &mutations[idx];
                            let real_res: &ID3D12Resource = match real_cache.get(&m.entry.resource).and_then(Option::as_ref) {
                                Some(r) => r,
                                None => m.resource,
                            };
                            super::super::real::native_create_srv(
                                m.heap.device(),
                                real_res.as_raw(),
                                Some(&desc),
                                m.heap.pc_srv,
                            );
                            if super::super::console_heap::republish_leased_srv(m.heap, m.entry.resource) {
                                super::dead_textures::note_view_restored();
                            }
                        }
                        clamped_pks.insert(pk);
                    }
                    clamped_pks
                },
            )
            .unwrap_or_default()
        },
    );

    let clamped_pks: HashSet<usize> = match quiesce_res {
        Ok(set) => {
            LIVE_EVICT_MIDFRAME_TIMED_OUT.store(false, std::sync::atomic::Ordering::Release);
            set
        }
        Err(_) => {
            if !from_present_drain {
                LIVE_EVICT_MIDFRAME_TIMED_OUT.store(true, std::sync::atomic::Ordering::Release);
            }
            LIVE_MIP_EVICT_STATS[3].fetch_add(armed.len() as u64, std::sync::atomic::Ordering::Relaxed);
            HashSet::new()
        }
    };

    // Step 4: Signal every active/retiring GPU queue strictly outside `PAGES` so Phase 2 cannot
    // unmap any fine tile until all GPU work submitted before the SRV clamp rewrite finishes.
    let queue_marks = if !clamped_pks.is_empty() && dev.GetDeviceRemovedReason().is_ok() {
        signal_device_queues_cooling_fences(dev, dev_key)
    } else {
        None
    };

    // Step 5: Re-lock `PAGES` to enqueue verified Phase-2 unmaps and cleanly roll back any
    // candidate whose SRV rewrite, queue signal, or concurrent residency check did not pass.
    let mut to_enqueue: Vec<PendingLiveMipUnmap> = Vec::new();
    let mut rewrites_to_restore: Vec<usize> = Vec::new();
    {
        let mut g = lock_pages();
        if let Some(Some(pages)) = g.get_mut(&dev_key) {
            for c in armed {
                let was_clamped = clamped_pks.contains(&c.placement_key);
                let Some(t) = pages.targets.get_mut(&c.key) else { continue };
                let Some(lv) = t.levels.as_mut() else { continue };
                let still_armed = t.mapped
                    && lv.pending_evict_cutoff == c.target_cutoff
                    && lv.residency_gen == c.residency_gen
                    && !lv.gpu_written
                    && lv.owed == 0
                    && !is_untracked_srv_target(c.key, c.placement_key, lv);
                if was_clamped && still_armed {
                    if let Some(ref marks) = queue_marks {
                        let cooling_fence = if !marks.is_empty() {
                            CoolingFence::from_fences(marks.clone())
                        } else {
                            CoolingFence::from_pages_fence(&pages.fence, pages.value)
                        };
                        to_enqueue.push(PendingLiveMipUnmap {
                            dev_key,
                            key: c.key,
                            placement_key: c.placement_key,
                            adopted: c.adopted,
                            target_cutoff: c.target_cutoff,
                            residency_gen: c.residency_gen,
                            cooling_fence,
                        });
                        continue;
                    }
                }
                // Roll back armed state when quiescence, SRV clamp, or queue signal failed.
                if lv.pending_evict_cutoff == c.target_cutoff {
                    lv.pending_evict_cutoff = 0;
                    let restore = lv.finest_mapped_mip().map_or(c.prev_refused_min_mip, |fm| {
                        c.prev_refused_min_mip.max(fm)
                    });
                    let _ = lv.set_refused_min_mip(restore);
                }
                if was_clamped {
                    rewrites_to_restore.push(c.placement_key);
                }
            }
        }
    }
    let queued = to_enqueue.len() as u64;
    if !to_enqueue.is_empty() {
        let mut q = PENDING_LIVE_MIP_UNMAPS.lock().unwrap_or_else(|e| e.into_inner());
        q.extend(to_enqueue);
        PENDING_LIVE_MIP_UNMAPS_COUNT.store(q.len(), std::sync::atomic::Ordering::Release);
        LIVE_MIP_EVICT_STATS[0].fetch_add(queued, std::sync::atomic::Ordering::Relaxed);
    }
    for pk in rewrites_to_restore {
        enqueue_pending_deferred_rewrite(pk);
    }
    queued
}

/// Frame-boundary (`PresentX`) Phase-1 + Phase-2 live fine-mip eviction drain (`UCL_LIVE_MIP_EVICT=1`,
/// opt-in default OFF). Intended to be invoked inside `flush_deferred_srv_rewrites_at_present()`
/// where shared-view epochs are quiescent across frame boundaries, keeping all `< 512x512`,
/// `mips - 3`, `MostDetailedMip > 0`, `untracked_srv`, and `ResourceMinLODClamp` guards intact.
/// Returns immediately with zero lock/DXGI traffic when `UCL_LIVE_MIP_EVICT` is off or VRAM is healthy.
pub(crate) fn run_present_drain_live_mip_evict() {
    if !live_mip_evict_enabled()
        || !refused_mip_clamp_enabled()
        || !srv_tracking_enabled()
        || !mip_pressure_active()
        || LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) == 0
    {
        return;
    }
    if super::super::deferred_queue::has_held_queues()
        || super::super::list_x::has_armed_gpu_waits()
    {
        return;
    }
    let raw_dev = super::super::real::device_raw();
    if raw_dev.is_null() {
        return;
    }
    let dev_key = raw_dev as usize;
    let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw_dev) }).cloned() else {
        return;
    };
    if unsafe { dev.GetDeviceRemovedReason() }.is_err() {
        return;
    }
    let now = std::time::Instant::now();
    let deadline = now + LIVE_MIP_EVICT_QUIESCE_MAX_WAIT;
    if PENDING_LIVE_MIP_UNMAPS_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
        let _ = unsafe {
            poll_live_fine_mip_eviction_bounded(
                Some(dev_key),
                16,
                Some(std::time::Duration::from_millis(2)),
            )
        };
    }
    let rem = deadline.saturating_duration_since(std::time::Instant::now());
    if !rem.is_zero() {
        let _ = unsafe {
            begin_live_fine_mip_eviction_inner(&dev, dev_key, rem, Some(deadline), true)
        };
    }
}

/// Reclaim mapped top mip groups from lazy-level sampled textures on `dev_key`:
/// - Phase 2 poll (Layer 4B): finishes any pending live fine-mip unmaps whose GPU `CoolingFence`
///   has completed, returning fine tiles to the pool while keeping coarsest mips 100% resident.
/// - Pass 1 (lossless): unmaps mapped groups strictly below `min_srv_mip`.
/// - Pass 2 (hard pressure): when `mip_pressure_active()`, unmaps mapped groups strictly below
///   `effective_pressure_clamp` ONLY for textures without any live unclamped SRV.
/// - Phase 1 trigger (Layer 4B): under local pressure, clamps tracked SRVs on cold live textures
///   and queues their fine mips for Phase 2 unmap behind a GPU `CoolingFence`.
/// - Draining-pool compaction (`UCL_VRAM_POOL_COMPACT=1`, default OFF): evacuates remaining live
///   tiles out of `>= 75%` free pools into denser pools after draining all active queues &
///   `pages.fence` so emptied heaps seal back to the OS.
///
/// Returns `(trimmed_plus_evicted_textures, trimmed_plus_evicted_tiles)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) unsafe fn trim_levels_under_pressure(dev: &ID3D12Device, dev_key: usize) -> (u64, u64) {
    trim_levels_under_pressure_with_wait(dev, dev_key, std::time::Duration::from_millis(100))
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) unsafe fn trim_levels_under_pressure_with_wait(
    dev: &ID3D12Device,
    dev_key: usize,
    queue_wait: std::time::Duration,
) -> (u64, u64) {
    trim_levels_under_pressure_with_cause(dev, dev_key, ReclaimCause::Worker, queue_wait, None)
}

pub(super) unsafe fn trim_levels_under_pressure_with_cause(
    dev: &ID3D12Device,
    dev_key: usize,
    cause: ReclaimCause,
    queue_wait: std::time::Duration,
    total_deadline: Option<std::time::Instant>,
) -> (u64, u64) {
    let policy = trim_levels_policy_for_cause(cause);
    let now = std::time::Instant::now();
    let pass_deadline = Some(match total_deadline {
        Some(dl) => dl.min(now + policy.max_wall),
        None => now + policy.max_wall,
    });
    let rem_pass = |cap: std::time::Duration| -> std::time::Duration {
        match pass_deadline {
            Some(dl) => cap.min(dl.saturating_duration_since(std::time::Instant::now())),
            None => cap,
        }
    };

    let (evicted_textures, evicted_tiles) = poll_live_fine_mip_eviction_bounded(
        Some(dev_key),
        policy.phase2_max_textures,
        Some(policy.max_wall),
    );
    let (trimmed_textures, trimmed_tiles) = if pass_deadline.is_none_or(|dl| std::time::Instant::now() < dl) {
        run_pass1_pass2_mip_trim_bounded(
            dev,
            dev_key,
            rem_pass(queue_wait),
            policy.pass12_max_textures,
            pass_deadline,
        )
    } else {
        (0, 0)
    };
    if mip_pressure_active() {
        if policy.allow_live_evict_phase1
            && pass_deadline.is_none_or(|dl| std::time::Instant::now() < dl)
        {
            let _ = begin_live_fine_mip_eviction_with_deadline(
                dev,
                dev_key,
                rem_pass(queue_wait),
                pass_deadline,
            );
        }
        if policy.allow_pool_compact && vram_pool_compact_enabled() {
            let compact_now = std::time::Instant::now();
            let compact_wait = match total_deadline {
                Some(dl) => queue_wait.min(dl.saturating_duration_since(compact_now)),
                None => queue_wait,
            };
            if !compact_wait.is_zero() {
                let compact_deadline = Some(compact_now + compact_wait);
                let _ = compact_draining_pools_with_deadline(dev, dev_key, compact_wait, compact_deadline);
            }
        }
    }
    (
        trimmed_textures.saturating_add(evicted_textures),
        trimmed_tiles.saturating_add(evicted_tiles),
    )
}

unsafe fn run_pass1_pass2_mip_trim_bounded(
    dev: &ID3D12Device,
    dev_key: usize,
    queue_wait: std::time::Duration,
    max_textures: usize,
    deadline: Option<std::time::Instant>,
) -> (u64, u64) {
    if max_textures == 0
        || !mip_trim_pressure_enabled()
        || LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) == 0
    {
        return (0, 0);
    }
    let _levels = part(Part::Levels);
    let hard_active = mip_pressure_active();
    let (mut leased, adopted_keys) = {
        let g = lock_pages();
        let Some(Some(pages)) = g.get(&dev_key) else {
            return (0, 0);
        };
        let mut unadopted = Vec::new();
        let mut adopted = Vec::new();
        for (scanned, (&key, t)) in pages.targets.iter().enumerate() {
            if unadopted.len().saturating_add(adopted.len()) >= max_textures {
                break;
            }
            if (scanned & 1023) == 1023
                && deadline.is_some_and(|dl| std::time::Instant::now() >= dl)
            {
                break;
            }
            if !t.mapped {
                continue;
            }
            let Some(lv) = t.levels.as_ref() else { continue };
            let dim_pclamp = if hard_active {
                live_pressure_clamp_for_dims(u64::from(lv.width), lv.height)
            } else {
                0
            };
            let cutoff = trim_cutoff_mip(lv, hard_active, dim_pclamp);
            if cutoff == 0 {
                continue;
            }
            let has_mapped_below = lv
                .groups
                .iter()
                .enumerate()
                .any(|(k, grp)| grp.3 && lv.levels_of(k).end <= cutoff);
            if !has_mapped_below {
                continue;
            }
            let meta = pages.target_meta(key, t.va);
            if !meta.adopted {
                let raw = key as *mut c_void;
                if let Some(res) = ID3D12Resource::from_raw_borrowed(&raw).cloned() {
                    unadopted.push((key, res));
                }
            } else {
                adopted.push(key);
            }
        }
        (unadopted, adopted)
    };
    if leased.is_empty() && adopted_keys.is_empty() {
        return (0, 0);
    }
    // Drain active/retiring device queues strictly outside `PAGES` before submitting
    // `UpdateTileMappings` on live resources. Fail closed if queues cannot be drained cleanly.
    let effective_wait = match deadline {
        Some(dl) => queue_wait.min(dl.saturating_duration_since(std::time::Instant::now())),
        None => queue_wait,
    };
    let _level_wait = super::super::texture_cost::level_part(Part::LevelWait);
    let (barrier_ok, queues_done) = wait_device_queues_idle(dev, dev_key, effective_wait);
    drop(_level_wait);
    if !(barrier_ok && queues_done) {
        drop(leased);
        return (0, 0);
    }
    leased.extend(lease_adopted_page_targets(&adopted_keys));
    if leased.is_empty() {
        return (0, 0);
    }
    let now = std::time::Instant::now();
    let mut trimmed_textures = 0u64;
    let mut trimmed_tiles = 0u64;
    {
        let mut g = lock_pages();
        if let Some(Some(pages)) = g.get_mut(&dev_key) {
            for (key, res) in &leased {
                if trimmed_textures > 0
                    && deadline.is_some_and(|dl| std::time::Instant::now() >= dl)
                {
                    break;
                }
                let (ranges, gone, gone_extra, freed_tiles, freed_texels, new_mapped_bytes) = {
                    let Some(t) = pages.targets.get_mut(key) else { continue };
                    if !t.mapped {
                        continue;
                    }
                    if upload_pins::is_upload_busy(*key) {
                        upload_pins::note_unmap_put_off_once();
                        continue;
                    }
                    let Some(lv) = t.levels.as_mut() else { continue };
                    let dim_pclamp = if hard_active {
                        live_pressure_clamp_for_dims(u64::from(lv.width), lv.height)
                    } else {
                        0
                    };
                    let cutoff = trim_cutoff_mip(lv, hard_active, dim_pclamp);
                    if cutoff == 0 {
                        continue;
                    }
                    let mut ranges = Vec::new();
                    let (mut gone, mut gone_extra) = (Vec::new(), Vec::new());
                    let mut freed_tiles = 0u64;
                    let mut trimmed_end = 0u32;
                    let mut removed_ranges = Vec::new();
                    for k in 0..lv.groups.len() {
                        let level_range = lv.levels_of(k);
                        if !lv.groups[k].3 || level_range.end > cutoff {
                            continue;
                        }
                        let (sub, _, n, _) = lv.groups[k];
                        lv.groups[k].3 = false;
                        lv.clear_group_private(k);
                        lv.owed &= !(1u64.checked_shl(k as u32).unwrap_or(0));
                        ranges.push((sub, n));
                        freed_tiles = freed_tiles.saturating_add(n as u64);
                        trimmed_end = trimmed_end.max(level_range.end);
                        removed_ranges.push(level_range);
                        let (used, used_extra) = std::mem::take(&mut lv.group_tiles[k]);
                        gone.extend(used);
                        gone_extra.extend(used_extra);
                    }
                    if ranges.is_empty() {
                        continue;
                    }
                    if trimmed_end > lv.trimmed_min_mip {
                        if lv.trimmed_min_mip == 0 {
                            TRIMMED_TEXTURE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        lv.trimmed_min_mip = trimmed_end;
                    }
                    lv.residency_gen = lv.residency_gen.wrapping_add(1);
                    let mut freed_texels = 0u64;
                    if let Some(tm) = t.texels.as_mut() {
                        for r in removed_ranges {
                            let sub_texels = range_texels(tm.width, tm.height, tm.depth, tm.dim, r);
                            let delta = tm.resident_texels.min(sub_texels);
                            tm.resident_texels -= delta;
                            freed_texels = freed_texels.saturating_add(delta);
                        }
                    }
                    let new_mapped_bytes = target_mapped_bytes(t);
                    (ranges, gone, gone_extra, freed_tiles, freed_texels, new_mapped_bytes)
                };
                let mut last_signaled = false;
                for (sub, n) in ranges {
                    if n == 0 {
                        continue;
                    }
                    last_signaled = if pages.zero_heap.is_some() {
                        pages.map_zero_range(res, sub, n)
                    } else {
                        pages.unmap_range(res, sub, n)
                    };
                }
                let proof = last_signaled.then(|| CoolingFence::from_pages_fence(&pages.fence, pages.value));
                pages.release_tiles_with_fence(gone, gone_extra, now, true, proof.as_ref());
                if freed_texels > 0 {
                    TEXEL_STATS[3].fetch_sub(freed_texels, std::sync::atomic::Ordering::Relaxed);
                }
                LEVEL_STATS[2].fetch_sub(freed_tiles, std::sync::atomic::Ordering::Relaxed);
                if super::super::real::view_at_release_active() {
                    super::super::real::note_view_at_pages_bytes(*key, new_mapped_bytes);
                }
                trimmed_textures += 1;
                trimmed_tiles = trimmed_tiles.saturating_add(freed_tiles);
            }
        }
    }
    drop(leased);
    if trimmed_textures > 0 {
        MIP_TRIM_STATS[0].fetch_add(trimmed_textures, std::sync::atomic::Ordering::Relaxed);
        MIP_TRIM_STATS[1].fetch_add(trimmed_tiles, std::sync::atomic::Ordering::Relaxed);
    }
    (trimmed_textures, trimmed_tiles)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn level_mip_trim_state(resource: usize) -> Option<(Option<u32>, u32)> {
    let key = materialized_resource(resource).map_or(resource, |r| r.as_raw() as usize);
    PAGES
        .lock()
        .unwrap()
        .values()
        .flatten()
        .find_map(|p| p.targets.get(&key).and_then(|t| t.levels.as_ref()).map(|l| (l.min_srv_mip, l.trimmed_min_mip)))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn trimmed_texture_count_for_test() -> u64 {
    TRIMMED_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The tiling of reserved texture `res` of `mips` levels as `Levels`, and its tiles in all.
pub(super) unsafe fn level_tiling(
    dev: &ID3D12Device,
    res: &ID3D12Resource,
    desc: &D3D12_RESOURCE_DESC,
    mips: u32,
) -> (Option<Levels>, u32) {
    let mut total = 0u32;
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    let mut n = mips;
    let mut tilings = vec![D3D12_SUBRESOURCE_TILING::default(); mips as usize];
    let _driver = part(Part::Driver);
    dev.GetResourceTiling(res, Some(&mut total), Some(&mut packed), None, Some(&mut n), 0, tilings.as_mut_ptr());
    let standard: Vec<(u32, u32)> = tilings
        .iter()
        .take((packed.NumStandardMips as usize).min(n as usize))
        .map(|t| (t.StartTileIndexInOverallResource, t.WidthInTiles * t.HeightInTiles as u32 * t.DepthInTiles as u32))
        .collect();
    let tail = (packed.NumPackedMips > 0).then_some((packed.StartTileIndexInOverallResource, packed.NumTilesForPackedMips));
    let whole = standard.len() == packed.NumStandardMips as usize && packed.NumStandardMips as u32 + packed.NumPackedMips as u32 == mips;
    (if whole { Levels::new(&standard, tail, total, mips).map(|lv| lv.with_desc(desc)) } else { None }, total)
}

/// Result of [`map_levels_checked`]: the mip levels newly given pages, whether any requested,
/// non-trimmed level group was refused by `UCL_LOCAL_BUDGET` / total residency ceilings, whether
/// zero mip groups remain mapped after refusal (`finest_mapped_mip() == None`), and the exact tile
/// count of the coarsest refused group needed to move past `finest_mapped_mip() == None`.
#[derive(Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct MapLevelsOutcome {
    pub(in crate::hle::d3d12x) fresh: Vec<u32>,
    pub(in crate::hle::d3d12x) refused_budget: bool,
    pub(in crate::hle::d3d12x) unmapped_coarse: bool,
    pub(in crate::hle::d3d12x) coarsest_tiles: usize,
    /// Placement key whose `refused_min_mip` decreased while newly mapped `fresh` mip levels still
    /// need their texels uploaded; upload callers enqueue `enqueue_pending_deferred_rewrite(key)`
    /// only after `submit_on` succeeds so shaders never sample uninitialized finer mips.
    pub(in crate::hle::d3d12x) refused_unclamp_key: Option<usize>,
}

/// The levels `levels` of `res` (None: all of them) get their pages if they have none yet: a
/// texture placed with lazy levels (any other: nothing to do). Returns the levels that got pages
/// by this call - the queue the texture is used on next has to wait for that (`before_execute`),
/// and what the pages held before is another texture's.
pub(in crate::hle::d3d12x) unsafe fn map_levels(res: &ID3D12Resource, levels: Option<&[u32]>) -> Vec<u32> {
    let outcome = map_levels_checked(res, levels);
    if let Some(key) = outcome.refused_unclamp_key {
        enqueue_pending_deferred_rewrite(key);
    }
    outcome.fresh
}

/// Pure planner for `map_levels_checked`: determines whether fresh binds should use private
/// `PRIVATE_LEVEL_EXTRA_BIT` keys (`use_private_keys`) and builds the ordered list of groups to
/// bind/promote without mutating `lv.private_cpu_levels` or `lv.private_groups` up front.
/// Whenever `aliases_gpu` is true (or `lv` already entered shared mode with remaining
/// `private_groups`), EVERY still-private mapped group is included for shared-key promotion even on
/// partial `levels = Some(...)` calls, while genuine non-private `extra_pages` tiles are untouched.
pub(super) fn collect_map_levels_todo(
    lv: &Levels,
    levels: Option<&[u32]>,
    aliases_gpu: bool,
    skip_below: u32,
) -> (bool, Vec<(usize, u32, u32, u32, std::ops::Range<u32>, bool)>, u32, u64) {
    let promote_private = aliases_gpu || !lv.private_cpu_levels;
    let use_private_keys = lv.private_cpu_levels && !aliases_gpu;
    let mut wanted: Vec<usize> = match levels {
        Some(l) => l.iter().map(|&x| lv.group_of(x)).collect(),
        None => (0..lv.groups.len()).collect(),
    };
    if promote_private && lv.has_any_private_group() {
        for k in 0..lv.groups.len() {
            if lv.group_needs_private_promotion_when(k, promote_private) {
                wanted.push(k);
            }
        }
    }
    wanted.sort_unstable();
    wanted.dedup();
    let mut skipped_end = 0u32;
    let mut skipped_groups = 0u64;
    let mut todo = Vec::with_capacity(wanted.len());
    for k in wanted {
        if lv.groups[k].3 {
            if lv.group_needs_private_promotion_when(k, promote_private) {
                todo.push((k, lv.groups[k].0, lv.groups[k].1, lv.groups[k].2, lv.levels_of(k), true));
            }
            continue;
        }
        let range = lv.levels_of(k);
        if skip_below > 0 && range.end <= skip_below {
            skipped_end = skipped_end.max(range.end);
            skipped_groups += 1;
            continue;
        }
        todo.push((k, lv.groups[k].0, lv.groups[k].1, lv.groups[k].2, range, false));
    }
    (use_private_keys, todo, skipped_end, skipped_groups)
}

/// Commit a successfully bound shared replacement for a previously private mapped group `k`:
/// replaces `l.group_tiles[k]` with `(used, used_extra)`, clears bit `k` in `l.private_groups`
/// ONLY now that the shared bind succeeded, transitions `l.private_cpu_levels = false`, and returns
/// `(old_used, release_extra)` containing ONLY replaced owned keys and tagged
/// `PRIVATE_LEVEL_EXTRA_BIT` extra keys (preserving any genuine non-private `extra_pages` tiles).
pub(super) fn commit_promoted_level_group(
    l: &mut Levels,
    k: usize,
    used: Vec<usize>,
    used_extra: Vec<(usize, usize)>,
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let (old_used, old_extra) = std::mem::replace(&mut l.group_tiles[k], (used, used_extra));
    let mut release_extra = Vec::with_capacity(old_extra.len());
    for ek in old_extra {
        if Pages::is_private_level_extra_key(ek) || l.group_tiles[k].1.contains(&ek) {
            release_extra.push(ek);
        } else {
            l.group_tiles[k].1.push(ek);
        }
    }
    l.clear_group_private(k);
    l.private_cpu_levels = false;
    (old_used, release_extra)
}

/// Like [`map_levels`], also reporting whether any requested, non-trimmed level group was refused
/// by `UCL_LOCAL_BUDGET` / total residency ceilings so callers can retry on the next reclaim-open
/// edge instead of leaving those levels permanently unmapped.
pub(in crate::hle::d3d12x) unsafe fn map_levels_checked(res: &ID3D12Resource, levels: Option<&[u32]>) -> MapLevelsOutcome {
    let _ = poll_live_fine_mip_eviction_bounded(
        None,
        MAP_LEVELS_POLL_EVICT_MAX_TEXTURES,
        Some(MAP_LEVELS_POLL_EVICT_MAX_WALL),
    );
    let _levels = part(Part::Levels);
    let gpu_write = levels.is_none();
    let orig_key = res.as_raw() as usize;
    let deferred_real = if is_deferred(orig_key) {
        match materialized_resource(orig_key) {
            Some(real_res) => Some(real_res),
            None if levels.is_none() => materialize_deferred(orig_key, false, MaterializeWhy::GpuWrite),
            None => return MapLevelsOutcome::default(),
        }
    } else {
        None
    };
    let res = deferred_real.as_ref().unwrap_or(res);
    let key = res.as_raw() as usize;
    let mut owed_for_gpu_write: Option<(usize, u32, u32)> = None;
    let (fresh, refused_budget, unmapped_coarse, coarsest_tiles, pending_prio, refused_rewrite_key, refused_decreased) = {
        let mut g = lock_pages();
        let mut result: Option<(Vec<u32>, bool, bool, usize, Option<(ID3D12Device, Vec<(ID3D12Heap, super::super::residency_priority::ResidencyTier)>)>, Option<usize>, bool)> = None;
        for (&dev_key, pages) in g.iter_mut() {
            let Some(pages) = pages.as_mut() else { continue };
            let Some(target) = pages.targets.get(&key) else { continue };
            let (va, console_bytes, total) = (target.va, target.console_bytes, target.total);
            let meta = pages.target_meta(key, va);
            let raw_va = meta.raw_va;
            let placement_key = meta.placement_key;
            // The probe can block on physical remaps while PAGES is held.
            // No planner runs for unmapped or non-level targets. In shared
            // mode it promotes all remaining private groups unconditionally.
            let aliases_gpu = target.mapped
                && target.is_private_cpu_levels()
                && aliases_gpu_pages_for(raw_va, va, console_bytes, &pages.pages, &pages.gpu_pages);
            let Some(t) = pages.targets.get_mut(&key) else { continue };
            let mut refused_changed = false;
            let mut refused_decreased = false;
            if levels.is_none() {
                let lv_mips = t.levels.as_ref().map_or(1, |lv| lv.mips.max(1));
                let total_subs = res.GetDesc().DepthOrArraySize.max(1) as u32;
                let arr = if res.GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { total_subs };
                owed_for_gpu_write = Some((placement_key, lv_mips, arr));
                // (all of it before a GPU write: what the GPU writes is not in the title's memory)
                if let Some(lv) = t.levels.as_mut() {
                    lv.gpu_written = true;
                    lv.pending_evict_cutoff = 0;
                    lv.evicted_min_mip = 0;
                    lv.last_activity_ms = live_evict_clock_ms();
                    lv.residency_gen = lv.residency_gen.wrapping_add(1);
                    if lv.trimmed_min_mip > 0 {
                        lv.trimmed_min_mip = 0;
                        TRIMMED_TEXTURE_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    let prev_refused = lv.refused_min_mip;
                    if lv.set_refused_min_mip(0) {
                        refused_changed = true;
                        refused_decreased |= prev_refused > 0;
                    }
                }
            }
            if !t.mapped {
                result = Some((Vec::new(), false, false, 0, None, refused_changed.then_some(placement_key), refused_decreased));
                break;
            }
            let (lv_gpu_written, use_private_keys, todo, transient_skipped_tiles, finest_if_empty) = {
                let Some(lv) = t.levels.as_mut() else {
                    result = Some((Vec::new(), false, false, 0, None, refused_changed.then_some(placement_key), refused_decreased));
                    break;
                };
                // Isolate CPU-owned (`!aliases_gpu`) lazy-level sampled textures in private
                // `extra_pages` tile keys so PC mip-0-first tiles never alias foreign resources or
                // get swapped by `rebind_target_phys`. If the texture now aliases GPU-owned pages
                // (e.g. reverse-order RT/DS/UAV alias), promote still-private groups onto shared
                // `self.pages` one group at a time, clearing each group's `private_groups` bit
                // ONLY after its shared bind succeeds.
                let hard_active = levels.is_some() && mip_pressure_active();
                let transient_pressure = hard_active && transient_local_pressure_only();
                let dim_pclamp = if hard_active {
                    live_pressure_clamp_for_dims(u64::from(lv.width), lv.height)
                } else {
                    0
                };
                let mut skip_below = if levels.is_some() {
                    upload_skip_below_mip(
                        lv,
                        mip_trim_pressure_enabled(),
                        hard_active,
                        dim_pclamp,
                    )
                } else {
                    0
                };
                let last_first = lv.groups.last().map_or(0, |grp| grp.0);
                let permanent_skip = lv.trimmed_min_mip.max(lv.min_srv_mip.unwrap_or(0)).min(last_first);
                if transient_pressure && skip_below > permanent_skip && lv.refused_min_mip > 0 {
                    // Retry wake-up while transient local pressure is still active: promote
                    // transiently skipped fine mips strictly within already-free `TilePool` tiles
                    // (zero new VRAM heap allocation) so free-tile retry makes forward progress.
                    let evict_now = !gpu_write && !lv.gpu_written && super::super::residency_priority::enabled();
                    let mut free_avail = pages.pool.free_tiles_for_class(evict_now);
                    let mut next_skip = skip_below;
                    for k in (0..lv.groups.len()).rev() {
                        let r = lv.levels_of(k);
                        if r.end <= permanent_skip || r.end > skip_below {
                            continue;
                        }
                        if lv.groups[k].3 {
                            continue;
                        }
                        let need = lv.groups[k].2 as usize;
                        if need <= free_avail {
                            free_avail -= need;
                            next_skip = next_skip.min(r.start);
                        } else {
                            break;
                        }
                    }
                    skip_below = next_skip.max(permanent_skip);
                }
                let (use_private_keys, todo, skipped_end, skipped_groups) =
                    collect_map_levels_todo(lv, levels, aliases_gpu, skip_below);
                let mut transient_skipped_tiles = 0usize;
                if transient_pressure && skipped_end > permanent_skip {
                    // Transient local pressure skip stays recoverable (`refused_min_mip` + retry)
                    // instead of irreversibly locking `lv.trimmed_min_mip`.
                    transient_skipped_tiles = (0..lv.groups.len())
                        .rev()
                        .find(|&k| {
                            !lv.groups[k].3
                                && lv.levels_of(k).end <= skipped_end
                                && lv.levels_of(k).end > permanent_skip
                        })
                        .map_or(0, |k| lv.groups[k].2 as usize);
                } else if skipped_end > lv.trimmed_min_mip {
                    if lv.trimmed_min_mip == 0 {
                        TRIMMED_TEXTURE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    lv.trimmed_min_mip = skipped_end;
                }
                if skipped_groups > 0 {
                    MIP_TRIM_STATS[2].fetch_add(skipped_groups, std::sync::atomic::Ordering::Relaxed);
                }
                let finest_now = lv.finest_mapped_mip();
                if todo.is_empty() && !lv.gpu_written {
                    if transient_skipped_tiles > 0 {
                        if let Some(fm) = finest_now {
                            let prev_refused = lv.refused_min_mip;
                            if lv.set_refused_min_mip(fm) {
                                refused_changed = true;
                                if fm < prev_refused {
                                    refused_decreased = true;
                                }
                            }
                        }
                    } else if lv.refused_min_mip > 0
                        && finest_now.is_some_and(|fm| fm == 0 || fm <= lv.trimmed_min_mip)
                    {
                        let prev_refused = lv.refused_min_mip;
                        if lv.set_refused_min_mip(0) {
                            refused_changed = true;
                            refused_decreased |= prev_refused > 0;
                        }
                    }
                }
                (lv.gpu_written, use_private_keys, todo, transient_skipped_tiles, finest_now)
            };
            if todo.is_empty() {
                let tr_refused = transient_skipped_tiles > 0;
                let tr_unmapped = tr_refused && finest_if_empty.is_none();
                result = Some((
                    Vec::new(),
                    tr_refused,
                    tr_unmapped,
                    transient_skipped_tiles,
                    None,
                    refused_changed.then_some(placement_key),
                    refused_decreased,
                ));
                break;
            }
            // Map coarsest mip groups first (packed mip tail -> coarse -> mip 0) so under tight
            // `UCL_LOCAL_BUDGET` a texture always gets resident coarse mips rather than failing on
            // large mip 0 and sampling all-zero NULL tiles.
            let mut todo = todo;
            todo.reverse();
            let d = dev_key as *mut c_void;
            let Some(dev) = ID3D12Device::from_raw_borrowed(&d) else {
                result = Some((Vec::new(), false, false, 0, None, refused_changed.then_some(placement_key), refused_decreased));
                break;
            };
            let evictable = !gpu_write && !lv_gpu_written && super::super::residency_priority::enabled();
            let mut has_any_mapped_mip = t.levels.as_ref().is_some_and(|l| l.finest_mapped_mip().is_some());
            let mut fresh = Vec::new();
            let mut refused_budget = false;
            let mut refused_group_tiles = 0usize;
            let mut target_gone = false;
            for (k, sub, first, n, levels, was_mapped) in todo {
                let policy = pool_budget_policy_for_level_group(has_any_mapped_mip, n);
                let bind_outcome = if use_private_keys {
                    pages.bind_range_private_with_policy(
                        dev,
                        res,
                        raw_va,
                        va,
                        console_bytes,
                        total,
                        sub,
                        first as usize..(first + n) as usize,
                        evictable,
                        policy,
                    )
                } else {
                    pages.bind_range_with_raw_policy(
                        dev,
                        res,
                        raw_va,
                        va,
                        console_bytes,
                        total,
                        sub,
                        first as usize..(first + n) as usize,
                        evictable,
                        policy,
                    )
                };
                let (used, used_extra) = match bind_outcome {
                    BindOutcome::Bound(used, used_extra) => (used, used_extra),
                    BindOutcome::RefusedBudget => {
                        refused_budget = true;
                        refused_group_tiles = n as usize;
                        // `todo` is ordered coarsest -> finest; once a coarser mip hits local
                        // budget refusal, larger finer mips will also refuse, so break early to
                        // avoid hammering `local_budget::reserve` across the rest of the chain.
                        break;
                    }
                    BindOutcome::Failed => continue,
                };
                has_any_mapped_mip = true;
                let mut replaced_tiles: Option<(Vec<usize>, Vec<(usize, usize)>)> = None;
                {
                    let Some(t) = pages.targets.get_mut(&key) else {
                        pages.release_tiles(used, used_extra, std::time::Instant::now(), false);
                        target_gone = true;
                        break;
                    };
                    if was_mapped {
                        if let Some(l) = t.levels.as_mut() {
                            replaced_tiles = Some(commit_promoted_level_group(l, k, used, used_extra));
                            if gpu_write && k < 64 {
                                l.owed |= 1 << k;
                            }
                            l.last_activity_ms = live_evict_clock_ms();
                            l.residency_gen = l.residency_gen.wrapping_add(1);
                            if levels.start < l.pending_evict_cutoff {
                                l.pending_evict_cutoff = 0;
                            }
                            if levels.start < l.evicted_min_mip {
                                l.evicted_min_mip = levels.start;
                            }
                        } else {
                            replaced_tiles = Some((used, used_extra));
                        }
                    } else {
                        if let Some(l) = t.levels.as_mut() {
                            l.groups[k].3 = true;
                            if gpu_write && k < 64 {
                                l.owed |= 1 << k;
                            }
                            l.group_tiles[k].0.extend(used);
                            l.group_tiles[k].1.extend(used_extra);
                            if use_private_keys {
                                l.mark_group_private(k);
                            } else {
                                l.clear_group_private(k);
                                l.private_cpu_levels = false;
                            }
                            l.last_activity_ms = live_evict_clock_ms();
                            l.residency_gen = l.residency_gen.wrapping_add(1);
                            if levels.start < l.pending_evict_cutoff {
                                l.pending_evict_cutoff = 0;
                            }
                            if levels.start < l.evicted_min_mip {
                                l.evicted_min_mip = levels.start;
                            }
                        }
                        if let Some(tm) = t.texels.as_mut() {
                            let added = range_texels(tm.width, tm.height, tm.depth, tm.dim, levels.clone());
                            let delta = tm.total_texels.saturating_sub(tm.resident_texels).min(added);
                            if delta > 0 {
                                tm.resident_texels += delta;
                                TEXEL_STATS[3].fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        LEVEL_STATS[2].fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
                        let groups = LEVEL_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        if groups >= 64 && groups.is_power_of_two() {
                            let (textures, stand, mapped, _) = level_stats();
                            let (zero_ref, zero_delta) = LEVEL_LOG_ZERO_REFUSALS_TRACKER
                                .snapshot_for(ZERO_MAPPED_REFUSALS.load(std::sync::atomic::Ordering::Relaxed));
                            let (put_off, longest_ms) = upload_pins::unmap_put_off_stats();
                            crate::xlog_info!(
                                "D3D12.X: level pages: {textures} textures standing for {} MB have pages for {} MB ({groups} levels given pages so far, zero_mapped_refusals={zero_ref} (+{zero_delta}); unmaps put off={put_off} (max {longest_ms} ms))",
                                stand >> 4,
                                mapped >> 4,
                            );
                        }
                    }
                }
                if let Some((old_used, old_extra)) = replaced_tiles {
                    pages.release_tiles(old_used, old_extra, std::time::Instant::now(), false);
                }
                fresh.extend(levels);
            }
            fresh.sort_unstable();
            if !fresh.is_empty() {
                upload_pins::cancel_pending_levels(key, &fresh);
            }
            let mut unmapped_coarse = false;
            let mut coarsest_tiles = 0usize;
            if !target_gone {
                let coarse_reserve_free = pages.pool.coarse_reserve_free_for_class(evictable);
                if let Some(t) = pages.targets.get_mut(&key) {
                    if let Some(l) = t.levels.as_mut() {
                        if !l.gpu_written {
                            let finest = l.finest_mapped_mip();
                            let pool_refused = refused_budget;
                            if pool_refused || transient_skipped_tiles > 0 {
                                refused_budget = true;
                                unmapped_coarse = finest.is_none();
                                if unmapped_coarse {
                                    coarsest_tiles = if refused_group_tiles > 0 {
                                        refused_group_tiles
                                    } else if transient_skipped_tiles > 0 {
                                        transient_skipped_tiles
                                    } else {
                                        l.groups.last().map_or(1, |g| g.2 as usize).max(1)
                                    };
                                    if pool_refused {
                                        let zero_ref = ZERO_MAPPED_REFUSALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                                        if zero_ref <= 8 || zero_ref.is_power_of_two() {
                                            let mapped_mip_range = format_mapped_mip_range(l);
                                            let srv_min_lod_clamp = l.trimmed_min_mip.max(l.refused_min_mip);
                                            let untracked_srv = is_untracked_srv_target(key, placement_key, l);
                                            crate::xlog_info!(
                                                "D3D12.X: zero_mapped_refusal #{zero_ref}: resource_id={placement_key:#x} generation={} mapped_mip_range={mapped_mip_range} srv_min_lod_clamp={srv_min_lod_clamp} requested_tiles={coarsest_tiles} coarse_reserve_free={coarse_reserve_free} untracked_srv={untracked_srv}",
                                                l.residency_gen,
                                            );
                                        }
                                    }
                                } else {
                                    coarsest_tiles = if refused_group_tiles > 0 {
                                        refused_group_tiles
                                    } else {
                                        transient_skipped_tiles
                                    };
                                }
                                if let Some(fm) = finest {
                                    let prev_refused = l.refused_min_mip;
                                    if l.set_refused_min_mip(fm) {
                                        refused_changed = true;
                                        if fm < prev_refused {
                                            refused_decreased = true;
                                        }
                                    }
                                }
                            } else if l.refused_min_mip > 0 {
                                let prev_refused = l.refused_min_mip;
                                let next = match finest {
                                    Some(0) | None => 0,
                                    Some(fm) => fm.min(l.refused_min_mip),
                                };
                                if l.set_refused_min_mip(next) {
                                    refused_changed = true;
                                    if next < prev_refused {
                                        refused_decreased = true;
                                    }
                                }
                            }
                        }
                    }
                    if !fresh.is_empty() && super::super::real::view_at_release_active() {
                        super::super::real::note_view_at_pages_bytes(key, target_mapped_bytes(t));
                    }
                }
            }
            let pending = pages.take_pending_priorities();
            let prio = (!pending.is_empty()).then(|| (dev.clone(), pending));
            result = Some((fresh, refused_budget, unmapped_coarse, coarsest_tiles, prio, refused_changed.then_some(placement_key), refused_decreased));
            break;
        }
        result.unwrap_or_else(|| (Vec::new(), false, false, 0, None, None, false))
    };
    if let Some((dev, pending)) = pending_prio {
        let _level_priority = super::super::texture_cost::level_part(Part::LevelPriority);
        super::super::residency_priority::apply_heaps(&dev, &pending);
        drop(_level_priority);
    }
    let mut refused_unclamp_key = None;
    if let Some(rewrite_key) = refused_rewrite_key {
        if refused_decreased && !fresh.is_empty() {
            refused_unclamp_key = Some(rewrite_key);
        } else {
            enqueue_pending_deferred_rewrite(rewrite_key);
        }
    }
    if let Some((owed_key, lv_mips, arr)) = owed_for_gpu_write {
        if !fresh.is_empty() {
            mark_owed_levels(owed_key, lv_mips, arr, &fresh);
        }
    }
    MapLevelsOutcome { fresh, refused_budget, unmapped_coarse, coarsest_tiles, refused_unclamp_key }
}

/// The levels `zero` of `res` hold no texels now: the title took the memory from under them, as
/// a streaming title does with the levels of a texture it no longer shows at that size. A
/// texture placed with lazy levels gives back the pages of each group of levels that has pages
/// and whose levels are all in `zero`, as it had none before their first texels (`map_levels`
/// gives them pages again with their next ones): tiles without memory read as zeros, as those
/// levels would with it (tiled resources tier 2). Its pages go back to the pools when no other
/// texture uses them (`release_tiles`, `IDLE`). Returns the tiles that lost their pages.
pub(in crate::hle::d3d12x) unsafe fn unmap_levels(res: &ID3D12Resource, zero: &[u32]) -> u64 {
    unmap_levels_for(res.as_raw() as usize, res, zero, 0)
}

/// Like [`unmap_levels`], checking upload pins/fences first (`own_pins` excludes the caller's own
/// active pin count). If an upload is planned or in flight, records `(title_key, res, zero)` in
/// the pending list so pages are returned once the upload finishes and the levels are still zero.
pub(in crate::hle::d3d12x) unsafe fn unmap_levels_for(
    title_key: usize,
    res: &ID3D12Resource,
    zero: &[u32],
    own_pins: u32,
) -> u64 {
    if zero.is_empty() {
        return 0;
    }
    let key = res.as_raw() as usize;
    if upload_pins::is_upload_busy_excluding(key, own_pins) {
        upload_pins::defer_level_unmap(title_key, res, zero);
        return 0;
    }
    let _levels = part(Part::Levels);
    let mut g = lock_pages();
    for pages in g.values_mut().flatten() {
        let Some(t) = pages.targets.get_mut(&key) else { continue };
        let Some(lv) = t.levels.as_mut().filter(|_| t.mapped) else { return 0 };
        if lv.gpu_written {
            // (its texels are the GPU's: zeros in the title's memory say nothing about them)
            return 0;
        }
        let mut ranges = Vec::new();
        let (mut gone, mut gone_extra) = (Vec::new(), Vec::new());
        for k in 0..lv.groups.len() {
            if !lv.groups[k].3 || !lv.levels_of(k).all(|l| zero.contains(&l)) {
                continue;
            }
            let (sub, _, n, _) = lv.groups[k];
            lv.groups[k].3 = false;
            lv.clear_group_private(k);
            lv.owed &= !(1u64.checked_shl(k as u32).unwrap_or(0));
            ranges.push((sub, n));
            // (the pages the group owns)
            let (used, used_extra) = std::mem::take(&mut lv.group_tiles[k]);
            gone.extend(used);
            gone_extra.extend(used_extra);
        }
        if ranges.is_empty() {
            return 0;
        }
        let placement_key = pages.alias_meta.get(&key).map_or(key, |m| m.placement_key);
        lv.residency_gen = lv.residency_gen.wrapping_add(1);
        if lv.finest_mapped_mip().is_none() {
            lv.evicted_min_mip = 0;
            lv.pending_evict_cutoff = 0;
        }
        let refused_changed = lv.refused_min_mip > 0
            && lv.finest_mapped_mip().is_none()
            && lv.set_refused_min_mip(0);
        let freed: u64 = ranges.iter().map(|&(_, n)| n as u64).sum();
        for (sub, n) in ranges {
            if pages.zero_heap.is_some() {
                pages.map_zero_range(res, sub, n);
            } else {
                pages.unmap_range(res, sub, n);
            }
        }
        pages.release_tiles(gone, gone_extra, std::time::Instant::now(), false);
        if super::super::real::view_at_release_active() {
            if let Some(t) = pages.targets.get(&key) {
                super::super::real::note_view_at_pages_bytes(key, target_mapped_bytes(t));
            }
        }
        LEVEL_STATS[2].fetch_sub(freed, std::sync::atomic::Ordering::Relaxed);
        let n = LEVELS_GIVEN_BACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let sample_info = (n <= 8).then(|| {
            pages.targets.get(&key).map(|t| {
                let dims = t.texels.as_ref().map(|tm| (tm.width, tm.height));
                let rem_finest = t.levels.as_ref().and_then(Levels::finest_mapped_mip);
                let total_mips = t.levels.as_ref().map_or(0, |l| l.mips);
                (dims, rem_finest, total_mips, t.va)
            })
        }).flatten();
        drop(g);
        if refused_changed {
            enqueue_pending_deferred_rewrite(placement_key);
        }
        if let Some((dims, rem_finest, total_mips, va)) = sample_info {
            let rd = res.GetDesc();
            let (w, h) = dims.unwrap_or((rd.Width, rd.Height));
            crate::xlog_info!(
                "D3D12.X: level pages unmap #{n}: {w}x{h} ({total_mips} mips, fmt {}, flags {:#x}, va {va:#x}) freed {freed} tiles; zero={zero:?}, remaining_finest_mapped={rem_finest:?}",
                rd.Format.0,
                rd.Flags.0,
            );
        }
        if n.is_power_of_two() && n >= 64 {
            let (textures, stand, mapped, _) = level_stats();
            let (zero_ref, zero_delta) = LEVEL_LOG_ZERO_REFUSALS_TRACKER
                .snapshot_for(ZERO_MAPPED_REFUSALS.load(std::sync::atomic::Ordering::Relaxed));
            let (put_off, longest_ms) = upload_pins::unmap_put_off_stats();
            crate::xlog_info!(
                "D3D12.X: level pages: {n} times a texture's levels lost their texels and gave their pages back; {textures} textures standing for {} MB have pages for {} MB (zero_mapped_refusals={zero_ref} (+{zero_delta}); unmaps put off={put_off} (max {longest_ms} ms))",
                stand >> 4,
                mapped >> 4,
            );
        }
        return freed;
    }
    0
}

/// The times `unmap_levels` gave pages back.
static LEVELS_GIVEN_BACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The tiles of texture `resource` (lazy levels) that have pages: for a test.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn mapped_level_tiles(resource: usize) -> Option<u64> {
    let key = materialized_resource(resource).map_or(resource, |r| r.as_raw() as usize);
    PAGES.lock().unwrap().values().flatten().find_map(|p| p.targets.get(&key).and_then(|t| t.levels.as_ref()).map(|l| l.mapped_tiles()))
}

/// Record which mip levels of placed sampled texture `resource` an SRV can sample.
/// Runs under `UCL_ACTIVITY=1` to maintain `TEXEL_STATS` (`sampled texels`), while the
/// `TOUCH_SRV` bit used by `lazy sampled breakdown` is gated on `UCL_TILE_TELEMETRY=1`
/// alongside `note_touch`.
pub(in crate::hle::d3d12x) fn note_srv(resource: usize, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) {
    // (a small deferred texture is no placed one: its views count all the same)
    if !super::super::memory_report::enabled() || resource == 0 || !(is_placed_texture(resource) || is_small_deferred(resource)) {
        return;
    }
    let record_touch = super::super::memory_report::tile_telemetry_enabled();
    let mut target_key = resource;
    if any_deferred() {
        let mut d = DEFERRED.lock().unwrap();
        if let Some(entry) = d.as_mut().and_then(|m| m.get_mut(&resource)) {
            if let Some(real_res) = &entry.materialized {
                if entry.materialized_reserved {
                    target_key = real_res.as_raw() as usize;
                } else {
                    if record_touch {
                        entry.touch_mask |= TOUCH_SRV;
                    }
                    if let Some(tm) = entry.texels.as_mut() {
                        let (first_srv, added) = tm.record_srv(desc);
                        if first_srv {
                            TEXEL_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if added > 0 {
                            TEXEL_STATS[4].fetch_add(added, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    return;
                }
            } else {
                if record_touch {
                    entry.touch_mask |= TOUCH_SRV;
                }
                if let Some(tm) = entry.texels.as_mut() {
                    let (first_srv, added) = tm.record_srv(desc);
                    if first_srv {
                        TEXEL_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    if added > 0 {
                        TEXEL_STATS[4].fetch_add(added, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                return;
            }
        }
    }
    let mut g = PAGES.lock().unwrap();
    for pages in g.values_mut().flatten() {
        let Some(t) = pages.targets.get_mut(&target_key) else { continue };
        if record_touch {
            t.touch_mask |= TOUCH_SRV;
        }
        let Some(tm) = t.texels.as_mut() else { return };
        let (first_srv, added) = tm.record_srv(desc);
        if first_srv {
            TEXEL_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if added > 0 {
            TEXEL_STATS[4].fetch_add(added, std::sync::atomic::Ordering::Relaxed);
        }
        return;
    }
}

/// Record a `TOUCH_*` interaction on placed texture `resource` (`UCL_TILE_TELEMETRY=1` only),
/// and unconditionally handle [`TOUCH_UNTRACKED_SRV`] escape-hatch pinning even before placement
/// registration or when tile telemetry is off.
#[track_caller]
pub(in crate::hle::d3d12x) fn note_touch(resource: usize, bits: u8) {
    if resource == 0 || bits == 0 {
        return;
    }
    if (bits & TOUCH_UNTRACKED_SRV) != 0 {
        mark_untracked_srv(resource);
    }
    let telemetry_bits = bits & !TOUCH_UNTRACKED_SRV;
    if telemetry_bits == 0 || !super::super::memory_report::tile_telemetry_enabled() || !is_placed_texture(resource) {
        return;
    }
    let mut target_key = resource;
    if any_deferred() {
        let mut d = DEFERRED.lock().unwrap();
        if let Some(entry) = d.as_mut().and_then(|m| m.get_mut(&resource)) {
            entry.touch_mask |= telemetry_bits;
            match &entry.materialized {
                Some(real_res) if entry.materialized_reserved => target_key = real_res.as_raw() as usize,
                _ => return,
            }
        }
    }
    let mut g = PAGES.lock().unwrap();
    for pages in g.values_mut().flatten() {
        if let Some(t) = pages.targets.get_mut(&target_key) {
            t.touch_mask |= telemetry_bits;
            return;
        }
    }
}

/// For `UCL_UNBOUND_WRITE_CHECK=1`: returns `Some((mapped_tiles, total_tiles, target_mapped))`
/// if `resource` (resolving deferred placeholders to their materialized backing) is a placed VRAM
/// target that is unmapped or whose checked subresource(s) lie in an unmapped lazy-level group.
/// Does not gate on `is_placed_texture(resource)` because `texture_upload` passes unadopted
/// materialized resources directly.
pub(in crate::hle::d3d12x) fn check_target_subresource_bound(resource: usize, sub: Option<u32>) -> Option<(u32, u32, bool)> {
    if resource == 0 {
        return None;
    }
    let key = materialized_resource(resource).map_or(resource, |r| r.as_raw() as usize);
    let g = PAGES.lock().unwrap();
    for pages in g.values().flatten() {
        if let Some(t) = pages.targets.get(&key) {
            if !t.mapped {
                if pages.held_unmaps.iter().any(|h| h.res.as_raw() as usize == key) {
                    return None;
                }
                return Some((0, t.total, false));
            }
            if let Some(l) = t.levels.as_ref() {
                let is_unbound = if let Some(sub_idx) = sub {
                    let mip = sub_idx % l.mips.max(1);
                    let grp = l.group_of(mip);
                    l.groups.get(grp).is_some_and(|x| !x.3)
                } else {
                    l.groups.iter().any(|x| !x.3)
                };
                if is_unbound {
                    let mapped: u32 = l.groups.iter().filter(|x| x.3).map(|x| x.2).sum();
                    return Some((mapped, t.total, true));
                }
            }
            return None;
        }
    }
    None
}

/// Atomically check `target.mapped` AND pin `real_key` under the single `PAGES` lock
/// (lock order `PAGES -> PINS`). If the target is currently unmapped, marks
/// `upload_skipped_while_unmapped = true` and returns `None` so the caller calls
/// `texture_upload::unknown(&d.known)` without pushing to `RETRY`.
pub(in crate::hle::d3d12x) fn pin_upload_if_mapped(real_key: usize) -> Option<upload_pins::UploadPinGuard> {
    if real_key == 0 {
        return Some(upload_pins::UploadPinGuard::empty());
    }
    let mut g = lock_pages();
    for pages in g.values_mut().flatten() {
        if let Some(t) = pages.targets.get_mut(&real_key) {
            if !t.mapped {
                t.upload_skipped_while_unmapped = true;
                return None;
            }
            return Some(upload_pins::pin_upload(real_key));
        }
    }
    Some(upload_pins::pin_upload(real_key))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum TargetDiagState {
    HeldBound,
    Unmapped,
    HeldUnmapPastHold,
    UnbackedLevel,
}

impl TargetDiagState {
    pub(in crate::hle::d3d12x) fn as_str(self) -> &'static str {
        match self {
            Self::HeldBound => "held_bound",
            Self::Unmapped => "unmapped",
            Self::HeldUnmapPastHold => "held_unmap_past_hold",
            Self::UnbackedLevel => "unbacked_level",
        }
    }
}

/// Phase-2 diagnostic classification for `UCL_UNBOUND_WRITE_CHECK=1` (`kind=table_uav`):
/// distinguishes active `HeldUnmap` (`HeldBound`, so callers stop and do NOT fall through to
/// `placements::is_superseded`), `HeldUnmap` stuck past a 500 ms hold, unmapped targets, and
/// mapped targets with an unbacked lazy level group for a **known** `mip` only.
pub(in crate::hle::d3d12x) fn check_target_diag(
    resource: usize,
    mip: Option<u32>,
) -> Option<(TargetDiagState, String)> {
    if resource == 0 {
        return None;
    }
    let key = materialized_resource(resource).map_or(resource, |r| r.as_raw() as usize);
    let g = PAGES.lock().unwrap();
    for pages in g.values().flatten() {
        if let Some(t) = pages.targets.get(&key) {
            if !t.mapped {
                if let Some(h) = pages.held_unmaps.iter().find(|h| h.res.as_raw() as usize == key) {
                    if h.put_off_since.is_some_and(|s| s.elapsed() >= std::time::Duration::from_millis(500)) {
                        return Some((
                            TargetDiagState::HeldUnmapPastHold,
                            format!("tiles=0/{}", t.total),
                        ));
                    }
                    return Some((TargetDiagState::HeldBound, String::new()));
                }
                return Some((TargetDiagState::Unmapped, format!("tiles=0/{}", t.total)));
            }
            if let (Some(l), Some(m)) = (t.levels.as_ref(), mip) {
                let grp = l.group_of(m % l.mips.max(1));
                if l.groups.get(grp).is_some_and(|x| !x.3) {
                    let mapped: u32 = l.groups.iter().filter(|x| x.3).map(|x| x.2).sum();
                    return Some((
                        TargetDiagState::UnbackedLevel,
                        format!("mips={} tiles={mapped}/{}", l.mips, t.total),
                    ));
                }
            }
            return None;
        }
    }
    None
}

/// Title VA and byte span of a placed `vram` texture (used by `UCL_TILE_TELEMETRY=1` GPU-write telemetry).
pub(in crate::hle::d3d12x) fn target_va_bytes(resource: usize) -> Option<(usize, usize)> {
    if resource == 0 || !is_placed_texture(resource) {
        return None;
    }
    if any_deferred() {
        let d = DEFERRED.lock().unwrap();
        if let Some(entry) = d.as_ref().and_then(|m| m.get(&resource)) {
            let bytes = entry
                .console_bytes
                .or_else(|| least_texture_bytes(&entry.desc))
                .unwrap_or(PAGE as u64)
                .max(PAGE as u64);
            return Some((entry.va, usize::try_from(bytes).unwrap_or(usize::MAX)));
        }
    }
    let g = PAGES.lock().unwrap();
    for pages in g.values().flatten() {
        if let Some(t) = pages.targets.get(&resource) {
            let bytes = t.console_bytes.unwrap_or(t.total as u64 * PAGE as u64).max(PAGE as u64);
            return Some((t.va, usize::try_from(bytes).unwrap_or(usize::MAX)));
        }
    }
    None
}

/// Whether `real_key` (an already-resolved PC resource key) is a live lazy-level reserved texture.
pub(super) fn has_lazy_levels_raw(real_key: usize) -> bool {
    if real_key == 0 || LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return false;
    }
    let _levels = part(Part::Levels);
    lock_pages().values().flatten().any(|p| p.targets.get(&real_key).is_some_and(|t| t.levels.is_some()))
}

/// Whether `resource` is a texture whose levels get their pages one by one (`map_levels`).
pub(in crate::hle::d3d12x) fn has_lazy_levels(resource: usize) -> bool {
    let key = materialized_resource(resource).map_or(resource, |r| r.as_raw() as usize);
    has_lazy_levels_raw(key)
}

/// Whether SRVs of `resource` should remain registered in `TRACKED_SRVS` while
/// `UCL_REFUSED_MIP_CLAMP` and either a residency budget, an active refused clamp, or Layer 4B
/// live fine-mip eviction (`UCL_LIVE_MIP_EVICT=1`, or `auto` with an acting `dmem_governor`) are
/// enabled, so later clamp/unclamp rewrites can always find and update every tracked SRV.
pub(in crate::hle::d3d12x) fn should_track_lazy_srv_for_refused_clamp(resource: usize) -> bool {
    lazy_srvs_stay_tracked() && has_lazy_levels(resource)
}

/// The part of [`should_track_lazy_srv_for_refused_clamp`] that does not look at the resource:
/// takes no lock, so the rewrite of deferred SRVs can ask under its own.
pub(super) fn lazy_srvs_stay_tracked() -> bool {
    lazy_srvs_stay_tracked_for(
        refused_mip_clamp_enabled(),
        local_budget::any_active() || has_any_refused_mip_clamp(),
        live_mip_evict_srv_tracking_active() && srv_tracking_enabled(),
    )
}

/// A budget or a refused clamp, or the live eviction alone, is enough; the clamp must be on.
pub(super) const fn lazy_srvs_stay_tracked_for(clamp: bool, budget_or_refused: bool, live_evict: bool) -> bool {
    clamp && (budget_or_refused || live_evict)
}

/// Whether `resource` is a texture with lazy levels of which some have no pages yet.
pub(in crate::hle::d3d12x) fn has_unmapped_levels(resource: usize) -> bool {
    let _levels = part(Part::Levels);
    let key = materialized_resource(resource).map_or(resource, |r| r.as_raw() as usize);
    lock_pages().values().flatten().any(|p| p.targets.get(&key).and_then(|t| t.levels.as_ref()).is_some_and(|l| l.groups.iter().any(|g| !g.3)))
}

/// Bitmask of mip levels currently backed by private pool pages for a lazy-level texture
/// (`None` when `resource` does not use lazy levels, meaning all levels are writable normally).
/// Skipping subresources with bit 0 in `texture_upload` prevents copies from touching unmapped
/// tiles or the Tier-1 shared zero tile and avoids staging megabytes of zero mips.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn mapped_level_mask(resource: usize) -> Option<u64> {
    level_mask(resource, false).map(|m| m.0)
}

/// For an upload of `resource` (lazy levels; else None): a bit for each level with pages, the
/// others are left out of it, and the levels whose pages it has to fill whatever changed of them.
/// They were given to a GPU write (`Levels::owed`) and count as filled from here on.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn levels_for_upload(resource: usize) -> Option<(u64, Vec<u32>)> {
    level_mask(resource, true).map(|(mask, fill, _)| (mask, fill))
}

/// Like `levels_for_upload`, also returning the target's `Levels::rebind_gen` snapshot so
/// `title_textures::queue_uploads::submit_on_planned` can detect any `rebind_target_phys` that
/// runs inside `before_execute_for_upload` between upload planning and `submit_prepared`.
pub(in crate::hle::d3d12x) fn levels_for_upload_with_gen(resource: usize) -> Option<(u64, Vec<u32>, u64)> {
    level_mask(resource, true)
}

/// Outcome of checking whether `resource` had tiles rebound by `rebind_target_phys` after upload
/// planning observed `planned_rebind_gen` (Codex #2304).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum ReboundUploadDelta {
    /// Target was not rebound since `planned_rebind_gen`, or has a newer GPU write that must not
    /// be overwritten by stale CPU bytes.
    Unchanged,
    /// Lazy-level target was rebound and is NOT GPU-written: contains `(mapped_mask,
    /// newly_owed_levels, new_rebind_gen)` with `Levels::owed` consumed for replanning.
    Levels {
        mapped_mask: u64,
        owed_levels: Vec<u32>,
        rebind_gen: u64,
    },
    /// Non-levels target was rebound: re-upload whole texture if CPU-backed and `!gpu_written`.
    Whole {
        rebind_gen: u64,
    },
}

/// Pure core for [`take_rebound_upload_since`] on a `Levels` target.
pub(super) fn take_rebound_levels_in(lv: &mut Levels, planned_rebind_gen: u64) -> ReboundUploadDelta {
    if lv.rebind_gen <= planned_rebind_gen || lv.gpu_written {
        return ReboundUploadDelta::Unchanged;
    }
    let owed = std::mem::take(&mut lv.owed);
    let mut mapped_mask = 0u64;
    for (k, group) in lv.groups.iter().enumerate() {
        if group.3 {
            for l in lv.levels_of(k) {
                if l < 64 {
                    mapped_mask |= 1u64 << l;
                }
            }
        }
    }
    let owed_levels: Vec<u32> = (0..lv.groups.len().min(64))
        .filter(|k| owed & (1u64 << k) != 0)
        .flat_map(|k| lv.levels_of(k))
        .collect();
    ReboundUploadDelta::Levels {
        mapped_mask,
        owed_levels,
        rebind_gen: lv.rebind_gen,
    }
}

/// Pure core for [`restore_owed_levels`]: restores `Levels::owed` bits for mapped groups covering
/// `levels` after an upload batch or item fails, strictly skipping if `lv.gpu_written` became true.
pub(super) fn restore_owed_levels_in(lv: &mut Levels, levels: &[u32]) {
    if lv.gpu_written || levels.is_empty() {
        return;
    }
    for &level in levels {
        let k = lv.group_of(level);
        if k < 64 && lv.groups.get(k).is_some_and(|g| g.3) {
            lv.owed |= 1u64 << k;
        }
    }
}

/// Check whether `resource` had tiles rebound by `rebind_target_phys` after upload planning
/// observed `planned_rebind_gen`, consuming any newly owed level groups on `!gpu_written`
/// lazy-level targets so `title_textures::submit_on_planned` can replan before `submit_prepared`.
pub(in crate::hle::d3d12x) fn take_rebound_upload_since(
    resource: usize,
    planned_rebind_gen: u64,
) -> ReboundUploadDelta {
    let _levels = part(Part::Levels);
    let key = materialized_resource(resource).map_or(resource, |r| r.as_raw() as usize);
    let mut g = lock_pages();
    for pages in g.values_mut().flatten() {
        let Some(t) = pages.targets.get_mut(&key) else { continue };
        if let Some(lv) = t.levels.as_mut() {
            return take_rebound_levels_in(lv, planned_rebind_gen);
        }
        let cur_gen = pages.alias_meta.get(&key).map_or(0, |m| m.rebind_gen);
        return if cur_gen > planned_rebind_gen {
            ReboundUploadDelta::Whole { rebind_gen: cur_gen }
        } else {
            ReboundUploadDelta::Unchanged
        };
    }
    ReboundUploadDelta::Unchanged
}

/// Restore `Levels::owed` retry debt for `resource` after an upload batch or item fails,
/// strictly preserving newer GPU writes (`lv.gpu_written == true`).
pub(in crate::hle::d3d12x) fn restore_owed_levels(resource: usize, levels: &[u32]) {
    if levels.is_empty() {
        return;
    }
    let _levels = part(Part::Levels);
    let key = materialized_resource(resource).map_or(resource, |r| r.as_raw() as usize);
    let mut g = lock_pages();
    for pages in g.values_mut().flatten() {
        let Some(t) = pages.targets.get_mut(&key) else { continue };
        if let Some(lv) = t.levels.as_mut() {
            restore_owed_levels_in(lv, levels);
        }
        return;
    }
}

/// The GPU wrote `resource`: the pages its levels got for that are its own.
pub(in crate::hle::d3d12x) fn levels_written(resource: usize) {
    level_mask(resource, true);
}

fn level_mask(resource: usize, fill: bool) -> Option<(u64, Vec<u32>, u64)> {
    let _levels = part(Part::Levels);
    let key = materialized_resource(resource).map_or(resource, |r| r.as_raw() as usize);
    let mut g = lock_pages();
    for pages in g.values_mut().flatten() {
        let Some(t) = pages.targets.get_mut(&key) else { continue };
        if !t.mapped {
            let rebind_gen = t.levels.as_ref().map_or(0, |lv| lv.rebind_gen);
            return Some((0, Vec::new(), rebind_gen));
        }
        let lv = t.levels.as_mut()?;
        let owed = if fill { std::mem::take(&mut lv.owed) } else { 0 };
        let rebind_gen = lv.rebind_gen;
        let mut mask = 0u64;
        for (k, group) in lv.groups.iter().enumerate() {
            if group.3 {
                for l in lv.levels_of(k) {
                    if l < 64 {
                        mask |= 1u64 << l;
                    }
                }
            }
        }
        let fill = (0..lv.groups.len().min(64)).filter(|k| owed & (1 << k) != 0).flat_map(|k| lv.levels_of(k)).collect();
        return Some((mask, fill, rebind_gen));
    }
    None
}

#[cfg(test)]
mod level_retry_clamp_tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use super::*;

    #[test]
    fn temporary_refused_clamp_does_not_poison_recorded_min_srv_mip() {
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        // Default NULL-desc SRV on a 6-mip texture clamped ONLY by temporary `refused_min_mip = 3`
        // (`trim_only_clamp == 0`, `was_clamped == true`) must still record mip 0 so retry maps
        // fine mips 0..3 once headroom returns.
        assert_eq!(srv_recorded_mip_range(6, None, true, 0), 0..6);

        // Deliberate `trim_only_clamp = 1` (e.g. `UCL_PRESSURE_MIP_CLAMP=1` or `trimmed_min_mip`)
        // must still raise the recorded start mip to 1.
        assert_eq!(srv_recorded_mip_range(6, None, true, 1), 1..6);

        // Explicit `MostDetailedMip = 2` stays 2 even when `trim_only_clamp = 1`.
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 2,
                    MipLevels: 4,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
            ..Default::default()
        };
        assert_eq!(srv_recorded_mip_range(6, Some(&srv), true, 1), 2..6);

        // Verify `upload_skip_below_mip` and `trim_cutoff_mip` do NOT skip/trim mips 0..3 when
        // `min_srv_mip` was preserved as `Some(0)` despite `refused_min_mip == 3`.
        let mut lv = Levels::new(&[(0, 16), (16, 4), (20, 1)], Some((21, 1)), 22, 6).unwrap();
        lv.groups[3].3 = true; // packed tail mapped, fine mips 0..3 temporarily refused
        lv.set_refused_min_mip(3);
        let recorded = srv_recorded_mip_range(lv.mips, None, true, 0);
        lv.min_srv_mip = Some(recorded.start);
        assert_eq!(upload_skip_below_mip(&lv, true, false, 0), 0);
        assert_eq!(trim_cutoff_mip(&lv, false, 0), 0);
        assert_eq!(trim_cutoff_mip(&lv, true, 0), 0);
        lv.set_refused_min_mip(0);
    }

    #[test]
    fn refused_min_mip_tracks_coarse_unmapped_to_full_retry_cleanly() {
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed);
        let mut lv = Levels::new(&[(0, 16), (16, 4), (20, 1)], Some((21, 1)), 22, 6).unwrap();

        // All groups unmapped -> finest_mapped_mip() is None (`unmapped_coarse == true`).
        assert_eq!(lv.finest_mapped_mip(), None);
        assert_eq!(lv.refused_min_mip, 0);

        // Step 1: free-tile recovery maps packed tail (group 3, first mip 3), fine mips still refused.
        lv.groups[3].3 = true;
        assert_eq!(lv.finest_mapped_mip(), Some(3));
        lv.set_refused_min_mip(3);
        assert_eq!(REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed), base + 1);

        // Step 2: retry maps mip 1..2 while mip 0 still refused -> clamp lowers to 1.
        lv.groups[2].3 = true;
        lv.groups[1].3 = true;
        assert_eq!(lv.finest_mapped_mip(), Some(1));
        lv.set_refused_min_mip(1);
        assert_eq!(REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed), base + 1);

        // Step 3: full retry maps mip 0 -> clamp clears to 0 and global count returns to base.
        lv.groups[0].3 = true;
        assert_eq!(lv.finest_mapped_mip(), Some(0));
        lv.set_refused_min_mip(0);
        assert_eq!(REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed), base);
    }

    #[test]
    fn pt12_adaptive_depth_preserves_explicit_choices_writers_and_tail() {
        use crate::hle::d3d12x::governor::Level;
        assert_eq!(admission_clamp(Some(0), Level::Green, 2), 0);
        assert_eq!(admission_clamp(Some(1), Level::Green, 2), 1);
        let depth = admission_clamp(None, Level::Green, 2);
        assert_eq!(depth, 2);
        assert_eq!(effective_pressure_clamp(8, 4, true, 3, depth), 0);
        assert_eq!(effective_pressure_clamp(8, 4, false, 1, depth), 1);
        assert_eq!(effective_pressure_clamp(4, 4, false, 3, depth), 1);
    }

    #[test]
    fn dmem_critical_clamp_respects_overrides_and_live_fine_views() {
        use crate::hle::d3d12x::governor::Level;
        assert_eq!(pressure_clamp_for(None, Level::Hard), 1);
        assert_eq!(pressure_clamp_for(None, Level::Critical), 2);
        assert_eq!(pressure_clamp_for(Some(0), Level::Critical), 0);
        assert_eq!(pressure_clamp_for(Some(1), Level::Critical), 1);
        let mut lv = Levels::new(&[(0, 16), (16, 4), (20, 1)], Some((21, 1)), 22, 6).unwrap();
        assert_eq!(upload_skip_below_mip(&lv, true, true, 2), 2);
        lv.min_srv_mip = Some(0);
        assert_eq!(upload_skip_below_mip(&lv, true, true, 2), 0);
        assert_eq!(trim_cutoff_mip(&lv, true, 2), 0);
    }

    #[test]
    fn local_over_budget_engages_proactive_mip_pressure_while_preserving_unclamped_srv_safety() {
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _hard_off = local_budget::set_test_hard_pressure_level(local_budget::HardPressureLevel::None);
        let _over_off = local_budget::set_test_local_over_budget(false);
        let _pressure_off = local_budget::set_test_local_pressure(false);
        assert!(!mip_pressure_active(), "idle local & hard state must not engage mip pressure");

        {
            let _pressure_on = local_budget::set_test_local_pressure(true);
            assert!(
                mip_pressure_active(),
                "local_pressure_active (local > os_budget - 256 MB) must engage proactive mip pressure"
            );
        }
        assert!(!mip_pressure_active());

        let _over_on = local_budget::set_test_local_over_budget(true);
        assert!(
            mip_pressure_active(),
            "local_over_budget_active must engage proactive mip pressure before crossing OS budget"
        );

        // Fresh unviewed texture skips mip 0 under proactive local-over-budget pressure when
        // pressure clamp >= 1, while an already-viewed texture with live unclamped `min_srv_mip == Some(0)`
        // stays strictly protected (zero black tiles).
        let mut lv = Levels::new(&[(0, 16), (16, 4), (20, 1)], Some((21, 1)), 22, 6).unwrap();
        assert_eq!(upload_skip_below_mip(&lv, true, mip_pressure_active(), 1), 1);
        lv.min_srv_mip = Some(0);
        assert_eq!(upload_skip_below_mip(&lv, true, mip_pressure_active(), 1), 0);
        assert_eq!(trim_cutoff_mip(&lv, mip_pressure_active(), 1), 0);
    }

    #[test]
    fn transient_local_pressure_skip_is_recoverable_without_locking_trimmed_min_mip() {
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _trim = set_test_mip_trim_pressure_enabled(true);
        let _clamp = set_test_pressure_mip_clamp(1);
        let _hard_off = local_budget::set_test_hard_pressure_level(local_budget::HardPressureLevel::None);
        let _reclaim_off = local_budget::set_test_hard_reclaim_enabled(false);
        let _over_off = local_budget::set_test_local_over_budget(false);
        let _pressure_on = local_budget::set_test_local_pressure(true);
        assert!(transient_local_pressure_only());

        #[repr(C)]
        struct FakeTex {
            #[allow(dead_code)]
            vt: *const usize,
            refs: std::sync::atomic::AtomicUsize,
        }
        unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
            (*(this as *const FakeTex)).refs.fetch_add(1, std::sync::atomic::Ordering::SeqCst) as u32 + 1
        }
        unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
            ((*(this as *const FakeTex)).refs.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) - 1) as u32
        }
        let mut vt = Box::new([0usize; 16]);
        vt[1] = fake_add_ref as usize;
        vt[2] = fake_release as usize;
        let tex_obj = Box::new(FakeTex {
            vt: vt.as_ptr(),
            refs: std::sync::atomic::AtomicUsize::new(1),
        });
        let tex_raw = &*tex_obj as *const FakeTex as usize;
        let _pages_guard = unsafe { register_test_page_target_for_unaliased(tex_raw, 0x7E57_6200_0000, 1) };
        {
            let mut g = lock_pages();
            for p in g.values_mut().flatten() {
                if let Some(t) = p.targets.get_mut(&tex_raw) {
                    let mut lv = Levels::new(&[(0, 16), (16, 4), (20, 1)], Some((21, 1)), 22, 6).unwrap();
                    lv.groups[1].3 = true;
                    lv.groups[2].3 = true;
                    lv.groups[3].3 = true;
                    t.levels = Some(lv);
                }
            }
        }
        LEVEL_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        register_adopted_page_target(tex_raw);

        // 1. Transient local pressure SRV clamp stays recoverable (`refused_clamped == true`) and
        //    preserves `min_srv_mip == Some(0)` without setting `trimmed_min_mip`.
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 6,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        let (clamped, refused_clamped) =
            prepare_and_note_srv_for_mip_trim_status(tex_raw, Some(&srv_desc), || None);
        assert!(refused_clamped, "transient pressure SRV clamp must stay recoverable");
        assert_eq!(unsafe { clamped.expect("clamped desc").Anonymous.Texture2D.ResourceMinLODClamp }, 1.0);
        assert_eq!(level_mip_trim_state(tex_raw), Some((Some(0), 0)));

        // 2. Transient `upload_skip_below_mip` skip on unviewed texture records recoverable
        //    `refused_min_mip = 1` + retry `coarsest_tiles = 16`, NOT irreversible `trimmed_min_mip`.
        {
            let mut g = lock_pages();
            for p in g.values_mut().flatten() {
                if let Some(t) = p.targets.get_mut(&tex_raw) {
                    t.levels.as_mut().unwrap().min_srv_mip = None;
                }
            }
        }
        let res_ptr = tex_raw as *mut c_void;
        let fake_res = unsafe { ID3D12Resource::from_raw_borrowed(&res_ptr).unwrap().clone() };
        let out = unsafe { map_levels_checked(&fake_res, Some(&[0, 1, 2, 3, 4, 5])) };
        drop(fake_res);
        assert!(out.refused_budget, "transient pressure skip must register recoverable retry");
        assert!(!out.unmapped_coarse);
        assert_eq!(out.coarsest_tiles, 16, "retry cost must equal skipped mip-0 group tile count");
        assert_eq!(level_mip_trim_state(tex_raw), Some((None, 0)), "trimmed_min_mip must remain 0");
        {
            let mut g = lock_pages();
            for p in g.values_mut().flatten() {
                if let Some(t) = p.targets.get_mut(&tex_raw) {
                    let lv = t.levels.as_mut().unwrap();
                    assert_eq!(lv.refused_min_mip, 1);
                    let _ = lv.set_refused_min_mip(0);
                }
            }
        }
        if let Some(map) = PENDING_DEFERRED_REWRITES.lock().unwrap().as_mut() {
            map.remove(&tex_raw);
            if map.is_empty() {
                PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
            }
        }
        forget_adopted_page_target(tex_raw);
        LEVEL_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(tex_obj.refs.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn live_evict_selection_skips_head_of_line_unclampable_candidates_until_max_per_pass() {
        // 64 unclampable oldest entries followed by 40 clampable entries: selecting 32 must
        // skip all 64 HOL entries, return the first 32 clampable (ids 64..96), and stop at 96.
        let candidates: Vec<usize> = (0..104).collect();
        let mut checked = 0usize;
        let picked = select_live_evict_eligible(candidates, 32, |&id| {
            checked += 1;
            id >= 64
        });
        assert_eq!(picked, (64..96).collect::<Vec<_>>());
        assert_eq!(checked, 96, "must stop immediately once max_per_pass eligible items are found");
    }

    #[test]
    fn live_evict_selection_handles_zero_cap_and_all_rejected() {
        let mut checked = 0usize;
        assert!(select_live_evict_eligible(vec![1, 2, 3], 0, |_| {
            checked += 1;
            true
        })
        .is_empty());
        assert_eq!(checked, 0);
        assert!(select_live_evict_eligible(vec![1, 2, 3], 4, |_| false).is_empty());
    }

    #[test]
    fn live_mip_evict_mode_activates_auto_under_hard_dmem_pressure() {
        use super::super::super::governor::Level;

        assert_eq!(parse_live_mip_evict_mode(None), LiveMipEvictMode::Auto);
        assert_eq!(parse_live_mip_evict_mode(Some("")), LiveMipEvictMode::Auto);
        assert_eq!(parse_live_mip_evict_mode(Some("auto")), LiveMipEvictMode::Auto);
        assert_eq!(parse_live_mip_evict_mode(Some("1")), LiveMipEvictMode::ExplicitOn);
        assert_eq!(parse_live_mip_evict_mode(Some("TRUE")), LiveMipEvictMode::ExplicitOn);
        assert_eq!(parse_live_mip_evict_mode(Some("on")), LiveMipEvictMode::ExplicitOn);
        assert_eq!(parse_live_mip_evict_mode(Some("0")), LiveMipEvictMode::ExplicitOff);
        assert_eq!(parse_live_mip_evict_mode(Some("false")), LiveMipEvictMode::ExplicitOff);
        assert_eq!(parse_live_mip_evict_mode(Some("OFF")), LiveMipEvictMode::ExplicitOff);

        assert!(!live_mip_evict_active_for(LiveMipEvictMode::Auto, Level::Green));
        assert!(!live_mip_evict_active_for(LiveMipEvictMode::Auto, Level::Soft));
        assert!(live_mip_evict_active_for(LiveMipEvictMode::Auto, Level::Hard));
        assert!(live_mip_evict_active_for(LiveMipEvictMode::Auto, Level::Critical));

        assert!(live_mip_evict_active_for(LiveMipEvictMode::ExplicitOn, Level::Green));
        assert!(!live_mip_evict_active_for(LiveMipEvictMode::ExplicitOff, Level::Critical));

        assert!(!should_track_lazy_srv_for_live_evict(LiveMipEvictMode::Auto, false));
        assert!(should_track_lazy_srv_for_live_evict(LiveMipEvictMode::Auto, true));
        assert!(should_track_lazy_srv_for_live_evict(LiveMipEvictMode::ExplicitOn, false));
        assert!(!should_track_lazy_srv_for_live_evict(LiveMipEvictMode::ExplicitOff, true));

        assert!(!live_mip_evict_escalated_for(false, Level::Green));
        assert!(!live_mip_evict_escalated_for(false, Level::Soft));
        assert!(live_mip_evict_escalated_for(false, Level::Hard));
        assert!(live_mip_evict_escalated_for(false, Level::Critical));
        assert!(live_mip_evict_escalated_for(true, Level::Green));
        assert_eq!(
            live_mip_evict_max_per_pass_for(live_mip_evict_escalated_for(false, Level::Hard)),
            LIVE_MIP_EVICT_OVER_OS_MAX_PER_PASS
        );
        assert_eq!(
            live_mip_evict_max_per_pass_for(live_mip_evict_escalated_for(false, Level::Soft)),
            LIVE_MIP_EVICT_MAX_PER_PASS
        );
    }
}

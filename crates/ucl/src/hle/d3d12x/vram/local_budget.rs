//! Video-memory residency ceiling (`UCL_LOCAL_BUDGET=<MB>`, `UCL_RESIDENCY_HEADROOM_MB=<MB>`,
//! and `UCL_LOCAL_BUDGET_PRERESERVE=<0|1>`) for UCL pool-heap growth.
//!
//! On drivers where `CreateHeap` succeeds well past Windows' video-memory budgets and the kernel's
//! VidMm either removes the device (`0x887A0007`, Reason 12/23) trying to page in/defragment or
//! fails `MakeResident` (`STATUS_NO_MEMORY`) inside driver-internal command-buffer allocation
//! rollback (`NtGdiDdDDIDestroyAllocation2`), UCL's post-OOM `reclaim_under_pressure` never runs.
//! This module gates new pool heap allocations in `vram::alloc_pool_heap` and
//! `sparse::State::take_tile` against cached (~100 ms) `QueryVideoMemoryInfo(LOCAL)` and
//! `QueryVideoMemoryInfo(NON_LOCAL)` readings (plus atomic in-flight pre-reservations unless
//! disabled via `UCL_LOCAL_BUDGET_PRERESERVE=0`):
//! - under both the optional local ceiling (`UCL_LOCAL_BUDGET`) and the combined OS residency
//!   ceiling (`local.Budget + non_local.Budget - headroom`): allow immediately;
//! - over either ceiling: refuse cleanly through the existing "no video memory" `None` path and
//!   wake the dedicated `ucl-local-reclaim` thread. Reclaim NEVER runs inline from a gate, so
//!   callers holding `PAGES`, `sparse::STATE`, `placements::REGISTRY`, or queue leases cannot
//!   deadlock.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE, D3D12_FEATURE_ARCHITECTURE,
    D3D12_FEATURE_DATA_ARCHITECTURE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_L0, D3D12_RESOURCE_FLAGS,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
};

use super::super::memory_report::Segment;

/// Emergency soft-local budget reserve (`32 MiB` = 512 x 64 KiB tiles) allowed solely when
/// binding the 1-tile coarsest packed mip tail of a lazy-level texture with zero resident mips,
/// while still strictly respecting OS hard local budget and total OS residency ceilings.
pub(super) const COARSE_TAIL_RESERVE_MAX_BYTES: u64 = 32 << 20;

/// Default headroom kept below the OS combined segment budgets
/// (`QueryVideoMemoryInfo(LOCAL).Budget + QueryVideoMemoryInfo(NON_LOCAL).Budget`) when
/// total-residency capping is active, so Windows `dxgmms2` keeps room for driver-internal
/// command-buffer allocations without hitting `MakeResident -> STATUS_NO_MEMORY`.
pub(super) const DEFAULT_RESIDENCY_HEADROOM_MB: u64 = 512;
pub(super) const DEFAULT_RESIDENCY_HEADROOM_BYTES: u64 = DEFAULT_RESIDENCY_HEADROOM_MB << 20;

/// OS local VRAM budget threshold (`<= 6 GiB`) below/at which tighter proactive margins engage
/// automatically unless explicitly overridden via env vars.
pub(super) const TIGHT_LOCAL_OS_BUDGET_BYTES: u64 = 6 << 30;

/// Default margin kept below OS `QueryVideoMemoryInfo(LOCAL).Budget` when `UCL_LOCAL_BUDGET=auto`
/// is configured on > 6 GiB GPUs.
pub(super) const DEFAULT_LOCAL_OS_MARGIN_MB: u64 = 192;
pub(super) const DEFAULT_LOCAL_OS_MARGIN_BYTES: u64 = DEFAULT_LOCAL_OS_MARGIN_MB << 20;
/// Tight-VRAM margin kept below OS `local.Budget` (`<= 6 GiB` GPUs: e.g. 5226 - 256 = 4970 MB)
/// when `UCL_LOCAL_BUDGET=auto` is used without an explicit `UCL_LOCAL_OS_MARGIN_MB` override.
pub(super) const TIGHT_LOCAL_OS_MARGIN_MB: u64 = 256;
pub(super) const TIGHT_LOCAL_OS_MARGIN_BYTES: u64 = TIGHT_LOCAL_OS_MARGIN_MB << 20;

/// Proactive local-VRAM pressure threshold margin (`256 MiB` below OS `QueryVideoMemoryInfo(LOCAL).Budget`
/// on > 6 GiB GPUs; `384 MiB` on `<= 6 GiB` tight-VRAM GPUs, e.g. 5226 - 384 = 4842 MB).
/// Engages earlier sparse draining (`PARKED_MAX=128`, `COOL=250 ms`), mip-clamp pressure, pool/arena
/// trimming, and strict L0 cap enforcement BEFORE local VRAM crosses `os_budget` or `auto` budget.
pub(super) const LOCAL_PRESSURE_MARGIN_MB: u64 = 256;
pub(super) const LOCAL_PRESSURE_MARGIN_BYTES: u64 = LOCAL_PRESSURE_MARGIN_MB << 20;
pub(super) const TIGHT_LOCAL_PRESSURE_MARGIN_MB: u64 = 384;
pub(super) const TIGHT_LOCAL_PRESSURE_MARGIN_BYTES: u64 = TIGHT_LOCAL_PRESSURE_MARGIN_MB << 20;

#[inline]
pub(super) const fn is_tight_local_os_budget(local_os_budget: u64) -> bool {
    local_os_budget > 0 && local_os_budget <= TIGHT_LOCAL_OS_BUDGET_BYTES
}

#[inline]
pub(super) const fn local_pressure_margin_bytes_for(local_os_budget: u64) -> u64 {
    if is_tight_local_os_budget(local_os_budget) {
        TIGHT_LOCAL_PRESSURE_MARGIN_BYTES
    } else {
        LOCAL_PRESSURE_MARGIN_BYTES
    }
}

/// Proactive local-VRAM compaction escalation margin (`128 MiB` below OS `QueryVideoMemoryInfo(LOCAL).Budget`).
/// Resets local reclaim zero-yield backoff BEFORE foreground allocations cross `os_budget` and hit
/// synchronous `E_OUTOFMEMORY` pauses, without shortening un-fenced `Pages` idle/cooling lifetimes.
pub(super) const PROACTIVE_COMPACT_MARGIN_MB: u64 = 128;
pub(super) const PROACTIVE_COMPACT_MARGIN_BYTES: u64 = PROACTIVE_COMPACT_MARGIN_MB << 20;

/// Local-VRAM allocation / usage growth jump above the last low-yield worker reclaim pass that resets
/// `LocalBudgetTracker`'s zero-yield backoff streak so sudden streaming spikes reclaim promptly.
pub(super) const LOCAL_SPIKE_RESET_BYTES: u64 = 64 << 20;

/// Default proactive margin below the effective local ceiling where newly materialized cold
/// sampled textures (no RT/DS/UAV) spill directly into `CUSTOM(L0)` non-local RAM so hot
/// targets, depth/UAV buffers, and tiled pools keep local VRAM headroom (`UCL_LOCAL_SOFT_L0_MARGIN_MB`).
pub(super) const DEFAULT_SOFT_L0_MARGIN_MB: u64 = 192;
pub(super) const DEFAULT_SOFT_L0_MARGIN_BYTES: u64 = DEFAULT_SOFT_L0_MARGIN_MB << 20;
/// Tight-VRAM proactive soft-L0 margin (`256 MiB` on `<= 6 GiB` GPUs when `UCL_LOCAL_SOFT_L0_MARGIN_MB`
/// is not explicitly overridden).
pub(super) const TIGHT_SOFT_L0_MARGIN_MB: u64 = 256;
pub(super) const TIGHT_SOFT_L0_MARGIN_BYTES: u64 = TIGHT_SOFT_L0_MARGIN_MB << 20;

#[inline]
pub(super) const fn default_soft_l0_margin_bytes_for(local_os_budget: u64) -> u64 {
    if is_tight_local_os_budget(local_os_budget) {
        TIGHT_SOFT_L0_MARGIN_BYTES
    } else {
        DEFAULT_SOFT_L0_MARGIN_BYTES
    }
}

/// Minimum available physical host RAM required before spilling cold sampled textures into
/// `CUSTOM(L0)` non-local RAM (`UCL_LOCAL_SOFT_L0_HOST_FLOOR_MB`, default 256 MB; `0` disables).
/// Normal gameplay on a 16 GiB PC sits around 400-900 MB free physical RAM while commit headroom
/// is 9-11 GiB, so the physical floor guards against acute paging while the commit floor and
/// live soft-L0 cap bound total system-RAM usage.
pub(super) const DEFAULT_SOFT_L0_HOST_FLOOR_MB: u64 = 256;
pub(super) const DEFAULT_SOFT_L0_HOST_FLOOR_BYTES: u64 = DEFAULT_SOFT_L0_HOST_FLOOR_MB << 20;

/// Minimum available system commit (`MEMORYSTATUSEX::ullAvailPageFile`) required before spilling
/// cold sampled textures into `CUSTOM(L0)` (`UCL_LOCAL_SOFT_L0_COMMIT_FLOOR_MB`, default 4096 MB;
/// `0` disables).
pub(super) const DEFAULT_SOFT_L0_COMMIT_FLOOR_MB: u64 = 4096;
pub(super) const DEFAULT_SOFT_L0_COMMIT_FLOOR_BYTES: u64 = DEFAULT_SOFT_L0_COMMIT_FLOOR_MB << 20;

/// Maximum live bytes of proactively soft-spilled `CUSTOM(L0)` cold sampled textures allowed at
/// once (`UCL_LOCAL_SOFT_L0_CAP_MB`, default 512 MB; `0` disables).
pub(super) const DEFAULT_SOFT_L0_CAP_MB: u64 = 512;
pub(super) const DEFAULT_SOFT_L0_CAP_BYTES: u64 = DEFAULT_SOFT_L0_CAP_MB << 20;

/// Maximum live bytes of dedicated `small_tex` `CUSTOM(L0)` heaps allowed at once
/// (`UCL_SMALL_TEX_L0_CAP_MB`, default 384 MB; `0` disables). Tracked separately from
/// `DEFAULT_SOFT_L0_CAP_MB` so small read-only texture packing never cannibalizes deferred
/// cold-texture soft-L0 headroom.
pub(super) const DEFAULT_SMALL_TEX_L0_CAP_MB: u64 = 384;
pub(super) const DEFAULT_SMALL_TEX_L0_CAP_BYTES: u64 = DEFAULT_SMALL_TEX_L0_CAP_MB << 20;

/// Maximum live bytes of dedicated sparse `CUSTOM(L0)` mirror heaps allowed at once
/// (`UCL_SPARSE_L0_MIRROR_CAP_MB`, default 512 MB; `0` disables). Tracked separately from both
/// `DEFAULT_SOFT_L0_CAP_MB` (`deferred`) and `DEFAULT_SMALL_TEX_L0_CAP_MB` (`small_tex`).
pub(super) const DEFAULT_SPARSE_L0_MIRROR_CAP_MB: u64 = 512;
pub(super) const DEFAULT_SPARSE_L0_MIRROR_CAP_BYTES: u64 = DEFAULT_SPARSE_L0_MIRROR_CAP_MB << 20;

/// Default dynamic burst added above `UCL_LOCAL_SOFT_L0_CAP_MB` (`0` = opt-in disabled by
/// default; set `UCL_LOCAL_SOFT_L0_BURST_MB=256` to opt into dynamic bursting when local VRAM
/// strictly exceeds `local_os_budget` while non-local headroom `>= 512 MiB` and the strict host
/// safety gate `avail_phys >= 1024 MiB` AND `commit_pct < 92%` hold).
pub(super) const DEFAULT_SOFT_L0_BURST_MB: u64 = 0;
pub(super) const DEFAULT_SOFT_L0_BURST_BYTES: u64 = DEFAULT_SOFT_L0_BURST_MB << 20;

/// Default strict host available physical RAM floor (MiB) required before proactive L0 spills,
/// L1->L0 migrations, or dynamic soft-L0 cap bursting (`UCL_L0_SPILL_HOST_FLOOR_MB`, default `1024`).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_L0_SPILL_HOST_FLOOR_MB: u64 =
    crate::ram_telemetry::DEFAULT_L0_SPILL_HOST_FLOOR_MB;
/// Default strict system commit ceiling (%) required before proactive L0 spills, L1->L0
/// migrations, or dynamic soft-L0 cap bursting (`UCL_L0_SPILL_COMMIT_PCT`, default `92`).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_L0_SPILL_COMMIT_PCT: u64 =
    crate::ram_telemetry::DEFAULT_L0_SPILL_COMMIT_PCT;

/// Minimum DXGI non-local segment headroom (`non_local_os_budget - non_local_usage`) required
/// before dynamically boosting the soft-L0 cap above its configured base.
pub(super) const SOFT_L0_BURST_NON_LOCAL_HEADROOM_BYTES: u64 = 512 << 20;

/// Cache TTL for `GlobalMemoryStatusEx().ullAvailPhys` host-RAM safety checks.
pub(super) const HOST_RAM_CACHE_TTL: Duration = Duration::from_millis(250);

/// Proactive margin below `OS local.Budget + OS non_local.Budget` where the hard over-budget
/// reclaim tier activates BEFORE hitting the residency ceiling or the `dxgmms2` cliff (768 MiB
/// default, or `total_headroom + 256 MiB`, whichever is larger).
pub(super) const PROACTIVE_TOTAL_MARGIN_BYTES: u64 = 768 << 20;
pub(super) const PROACTIVE_EXTRA_HEADROOM_BYTES: u64 = 256 << 20;

/// Cache TTL for `IDXGIAdapter3::QueryVideoMemoryInfo` so hot paths never query per page.
pub(super) const CACHE_TTL: Duration = Duration::from_millis(100);

/// Minimum interval between `reclaim_under_pressure` runs while usage remains continuously over
/// a residency ceiling. Cleared immediately as soon as any sample drops back under all ceilings.
pub(super) const RECLAIM_COOLDOWN: Duration = Duration::from_secs(1);
/// Maximum exponential-backoff cooldown after repeated zero/low-yield local reclaim passes.
pub(super) const RECLAIM_COOLDOWN_MAX: Duration = Duration::from_secs(15);
/// Local-VRAM freed threshold below which a reclaim pass advances exponential backoff.
pub(super) const RECLAIM_LOW_YIELD_BYTES: u64 = 8 << 20;
/// Local-VRAM freed threshold at or above which a reclaim pass resets exponential backoff.
pub(super) const RECLAIM_GOOD_YIELD_BYTES: u64 = 16 << 20;

/// Exponential backoff cooldown for consecutive zero/low-yield local reclaim passes:
/// `0 -> 1 s`, `1 -> 2 s`, `2 -> 4 s`, `3 -> 8 s`, `>= 4 -> 15 s`.
pub(super) const fn reclaim_backoff_cooldown(zero_yield_streak: u32) -> Duration {
    match zero_yield_streak {
        0 => RECLAIM_COOLDOWN,
        1 => Duration::from_secs(2),
        2 => Duration::from_secs(4),
        3 => Duration::from_secs(8),
        _ => RECLAIM_COOLDOWN_MAX,
    }
}

/// Exponential backoff cooldown for consecutive zero/low-yield WDDM `OS_TRIM` passes so
/// continuous `TRIM_TO_BUDGET` callbacks while over OS budget cannot stall every 250 ms holding
/// `stall_hold()` when nothing remains reclaimable:
/// - `TRIM_TO_BUDGET`: `0 -> 250 ms`, `1 -> 1 s`, `2 -> 2 s`, `3 -> 4 s`, `>= 4 -> 8 s`;
/// - periodic OS trim: follows `reclaim_backoff_cooldown`.
pub(super) const fn os_trim_backoff_cooldown(is_budget_trim: bool, zero_yield_streak: u32) -> Duration {
    if is_budget_trim {
        match zero_yield_streak {
            0 => Duration::from_millis(250),
            1 => Duration::from_secs(1),
            2 => Duration::from_secs(2),
            3 => Duration::from_secs(4),
            _ => Duration::from_secs(8),
        }
    } else {
        reclaim_backoff_cooldown(zero_yield_streak)
    }
}

/// Local-VRAM allocation / usage jump above the last low-yield `OS_TRIM` pass that resets
/// `os_trim_zero_yield_streak` immediately so legitimate new pressure spikes are never suppressed
/// behind an 8–15 s zero-yield backoff.
pub(super) const OS_TRIM_SPIKE_RESET_BYTES: u64 = 64 << 20;

/// Outcome of probing a fresh DXGI sample while `OsTrimBackoffState` is inside a zero-yield
/// backoff window (`base_cooldown <= elapsed < backoff_cooldown`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FreshProbeAction {
    /// Local usage dropped back under both OS and local ceilings; streak cleared and stale wake skipped.
    RecoveredUnderCeiling,
    /// Local usage jumped by at least `OS_TRIM_SPIKE_RESET_BYTES` above the last low-yield trim;
    /// streak cleared and the wake should run immediately using the probed sample.
    SpikeDetected,
    /// Still over ceiling without a meaningful jump; remain in zero-yield backoff.
    StayInBackoff,
}

/// Worker-side backoff state for WDDM `OS_TRIM` callbacks, pairing exponential zero-yield backoff
/// with automatic reset on under-ceiling recovery (via reset epoch) or `>= 64 MiB` local-VRAM
/// growth since the last low-yield trim.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct OsTrimBackoffState {
    last_reclaim: Option<Instant>,
    zero_yield_streak: u32,
    seen_reset_epoch: u64,
    last_zero_yield_local: Option<u64>,
    last_zero_yield_committed_seq: u64,
}

impl OsTrimBackoffState {
    pub(super) const fn zero_yield_streak(&self) -> u32 {
        self.zero_yield_streak
    }

    /// Observe tracker recovery epoch, cumulative committed-alloc sequence, and latest cached
    /// local usage before evaluating `os_trim_backoff_cooldown`. Resets `zero_yield_streak` to `0`
    /// on any under-ceiling recovery / explicit reset OR `>= 64 MiB` local allocation/usage jump.
    pub(super) fn sync_reset_signals(
        &mut self,
        reset_epoch: u64,
        committed_seq: u64,
        observed_local: Option<u64>,
    ) -> bool {
        let mut reset = false;
        if reset_epoch != self.seen_reset_epoch {
            self.seen_reset_epoch = reset_epoch;
            if self.zero_yield_streak > 0 {
                self.zero_yield_streak = 0;
                self.last_zero_yield_local = None;
                reset = true;
            }
        }
        if self.zero_yield_streak > 0 {
            let alloc_jump = committed_seq.wrapping_sub(self.last_zero_yield_committed_seq)
                >= OS_TRIM_SPIKE_RESET_BYTES;
            let usage_jump = self.last_zero_yield_local.zip(observed_local).is_some_and(
                |(base, cur)| cur >= base.saturating_add(OS_TRIM_SPIKE_RESET_BYTES),
            );
            if alloc_jump || usage_jump {
                self.zero_yield_streak = 0;
                self.last_zero_yield_local = None;
                self.last_zero_yield_committed_seq = committed_seq;
                reset = true;
            }
        }
        reset
    }

    pub(super) fn should_run(&self, now: Instant, is_budget_trim: bool) -> bool {
        let cooldown = os_trim_backoff_cooldown(is_budget_trim, self.zero_yield_streak);
        self.last_reclaim
            .is_none_or(|t| now.saturating_duration_since(t) >= cooldown)
    }

    /// Whether a fresh unlocked DXGI sample should be queried to check for untracked recovery or
    /// a `>= 64 MiB` spike while suppressed inside `base_cooldown <= elapsed < backoff_cooldown`.
    pub(super) fn should_probe_fresh_sample(&self, now: Instant, is_budget_trim: bool) -> bool {
        if self.zero_yield_streak == 0 {
            return false;
        }
        let Some(last) = self.last_reclaim else {
            return false;
        };
        let elapsed = now.saturating_duration_since(last);
        elapsed >= os_trim_backoff_cooldown(is_budget_trim, 0)
            && elapsed < os_trim_backoff_cooldown(is_budget_trim, self.zero_yield_streak)
    }

    /// Evaluate a fresh DXGI sample probed while in backoff.
    pub(super) fn apply_fresh_probe(
        &mut self,
        sample: MemorySample,
        config: BudgetConfig,
    ) -> FreshProbeAction {
        let still_over = (sample.local_os_budget > 0 && sample.local_usage > sample.local_os_budget)
            || evaluate_local_over_budget(sample, config);
        if !still_over {
            self.zero_yield_streak = 0;
            self.last_zero_yield_local = None;
            return FreshProbeAction::RecoveredUnderCeiling;
        }
        if self.last_zero_yield_local.is_some_and(|base| {
            sample.local_usage >= base.saturating_add(OS_TRIM_SPIKE_RESET_BYTES)
        }) {
            self.zero_yield_streak = 0;
            self.last_zero_yield_local = None;
            return FreshProbeAction::SpikeDetected;
        }
        FreshProbeAction::StayInBackoff
    }

    pub(super) fn record_outcome(
        &mut self,
        now: Instant,
        still_over: bool,
        effective_freed: u64,
        after_local: Option<u64>,
        reset_epoch: u64,
        committed_seq: u64,
    ) {
        self.last_reclaim = Some(now);
        self.seen_reset_epoch = reset_epoch;
        if !still_over || effective_freed >= RECLAIM_GOOD_YIELD_BYTES {
            self.zero_yield_streak = 0;
            self.last_zero_yield_local = None;
            self.last_zero_yield_committed_seq = committed_seq;
        } else if effective_freed < RECLAIM_LOW_YIELD_BYTES {
            self.zero_yield_streak = self.zero_yield_streak.saturating_add(1);
            self.last_zero_yield_local = after_local;
            self.last_zero_yield_committed_seq = committed_seq;
        } else if self.zero_yield_streak > 0 {
            self.last_zero_yield_local = after_local;
            self.last_zero_yield_committed_seq = committed_seq;
        }
    }

    #[cfg(test)]
    pub(super) fn record_test_hook_run(&mut self, now: Instant) {
        self.last_reclaim = Some(now);
    }
}

/// Proactive margin below `effective_local_ceiling` where `observe_segments` begins trimming
/// unreferenced `view-at` textures BEFORE local VRAM hits `local_budget` / `os_budget` (384 MiB).
pub(super) const PROACTIVE_VIEW_AT_MARGIN_BYTES: u64 = 384 << 20;
/// Fraction of `soft_l0_cap` (`3/4`) above which proactive `view-at` trimming reclaims idle
/// `CUSTOM(L0)` textures ahead of `l0_withheld(cap)` pressure.
pub(super) const PROACTIVE_L0_CAP_NUM: u64 = 3;
pub(super) const PROACTIVE_L0_CAP_DEN: u64 = 4;
/// Conservative idle age (ms) used for proactive `view-at` trim while local VRAM is approaching
/// soft budget (before crossing `local_budget`).
const PROACTIVE_VIEW_AT_SOFT_IDLE: Duration = Duration::from_millis(2500);
/// Idle age (ms) used for urgent `view-at` trim once local VRAM exceeds `local_budget` / `os_budget`.
const PROACTIVE_VIEW_AT_OVER_IDLE: Duration = Duration::from_millis(1500);

/// Proactive `view-at` trim tier resolved from a periodic DXGI segment observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProactiveViewAtTrim {
    None,
    SoftApproach,
    OverBudget,
}

/// Pure classifier deciding whether periodic `observe_segments` should proactively trim idle,
/// unnamed, fence-retired `view-at` textures:
/// - `OverBudget` when `hard_level` is active or `local_usage > effective_local_ceiling`;
/// - `SoftApproach` when `evaluate_local_pressure` holds (`local_usage > os_budget - 256 MiB`),
///   `local_usage` enters `[effective_local_ceiling - margin, ceiling]`
///   (`margin = max(PROACTIVE_VIEW_AT_MARGIN_BYTES, soft_l0_margin + 192 MiB)`), OR `live_l0_bytes`
///   reaches `>= 75%` of `soft_l0_cap`;
/// - `None` otherwise.
pub(super) fn evaluate_proactive_view_at_trim(
    sample: MemorySample,
    config: BudgetConfig,
    hard_level: HardPressureLevel,
    live_l0_bytes: u64,
    soft_l0_cap: Option<u64>,
    soft_l0_margin: Option<u64>,
) -> ProactiveViewAtTrim {
    if hard_level.is_active() || evaluate_local_over_budget(sample, config) {
        return ProactiveViewAtTrim::OverBudget;
    }
    if evaluate_local_pressure(sample, config) {
        return ProactiveViewAtTrim::SoftApproach;
    }
    let near_local = effective_local_ceiling(sample, config).is_some_and(|ceiling| {
        let from_soft = soft_l0_margin
            .unwrap_or(DEFAULT_SOFT_L0_MARGIN_BYTES)
            .saturating_add(DEFAULT_SOFT_L0_MARGIN_BYTES);
        let margin = from_soft.max(PROACTIVE_VIEW_AT_MARGIN_BYTES);
        let threshold = ceiling.saturating_sub(margin);
        threshold > 0 && sample.local_usage >= threshold
    });
    let near_l0_cap = soft_l0_cap.is_some_and(|cap| {
        cap > 0
            && live_l0_bytes.saturating_mul(PROACTIVE_L0_CAP_DEN)
                >= cap.saturating_mul(PROACTIVE_L0_CAP_NUM)
    });
    if near_local || near_l0_cap {
        ProactiveViewAtTrim::SoftApproach
    } else {
        ProactiveViewAtTrim::None
    }
}

/// Minimum interval between refusal warning log lines.
pub(super) const REFUSAL_LOG_INTERVAL: Duration = Duration::from_secs(1);

/// Poll interval for `ucl-local-reclaim` while any deferred remap or owed placed-buffer queue is
/// non-empty, so pending entries recover cleanly if usage drops later without a new refusal.
const PENDING_RETRY_POLL: Duration = Duration::from_millis(250);

#[cfg(test)]
static TEST_PENDING_POLL_MS: AtomicU64 = AtomicU64::new(0);

fn pending_poll_interval() -> Duration {
    #[cfg(test)]
    {
        let ms = TEST_PENDING_POLL_MS.load(Ordering::Acquire);
        if ms > 0 {
            return Duration::from_millis(ms);
        }
    }
    PENDING_RETRY_POLL
}

/// Parse `UCL_LOCAL_BUDGET=<MB>` into bytes. Unset, empty, `"0"`, `"auto"`, or invalid returns `None`.
pub(super) fn parse_budget_bytes(raw: Option<&str>) -> Option<u64> {
    let s = raw?.trim();
    if s.is_empty() || s == "0" {
        return None;
    }
    let mb = s.parse::<u64>().ok()?;
    if mb == 0 {
        return None;
    }
    mb.checked_mul(1u64 << 20)
}

/// True when `UCL_LOCAL_BUDGET=auto` (case-insensitive) requests dynamic tracking of the OS
/// local video-memory budget (`QueryVideoMemoryInfo(LOCAL).Budget - margin`).
pub(super) fn parse_local_budget_auto(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|s| s.eq_ignore_ascii_case("auto"))
}

/// Parse `UCL_LOCAL_SOFT_L0_MARGIN_MB=<MB>` for a specific adapter OS budget: explicit env values
/// (including `"0"` -> `None`) always win; unset/empty/invalid uses `TIGHT_SOFT_L0_MARGIN_BYTES`
/// (`256 MiB`) on `<= 6 GiB` GPUs and `DEFAULT_SOFT_L0_MARGIN_BYTES` (`192 MiB`) otherwise.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn parse_soft_l0_margin_for(raw: Option<&str>, local_os_budget: u64) -> Option<u64> {
    let default = default_soft_l0_margin_bytes_for(local_os_budget);
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(default);
    };
    match s.parse::<u64>() {
        Ok(0) => None,
        Ok(mb) => mb.checked_mul(1u64 << 20).or(Some(default)),
        Err(_) => Some(default),
    }
}

/// Parse `UCL_LOCAL_SOFT_L0_MARGIN_MB=<MB>`: unset/empty/invalid uses `DEFAULT_SOFT_L0_MARGIN_BYTES`,
/// `"0"` disables proactive soft `CUSTOM(L0)` spilling for cold sampled textures.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn parse_soft_l0_margin(raw: Option<&str>) -> Option<u64> {
    parse_soft_l0_margin_for(raw, 0)
}

/// Parse `UCL_LOCAL_SOFT_L0_HOST_FLOOR_MB=<MB>`: unset/empty/invalid uses
/// `DEFAULT_SOFT_L0_HOST_FLOOR_BYTES` (256 MB), `"0"` disables the host physical-RAM floor.
pub(super) fn parse_soft_l0_host_floor(raw: Option<&str>) -> Option<u64> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(DEFAULT_SOFT_L0_HOST_FLOOR_BYTES);
    };
    match s.parse::<u64>() {
        Ok(0) => None,
        Ok(mb) => mb.checked_mul(1u64 << 20).or(Some(DEFAULT_SOFT_L0_HOST_FLOOR_BYTES)),
        Err(_) => Some(DEFAULT_SOFT_L0_HOST_FLOOR_BYTES),
    }
}

/// Parse `UCL_LOCAL_SOFT_L0_COMMIT_FLOOR_MB=<MB>`: unset/empty/invalid uses
/// `DEFAULT_SOFT_L0_COMMIT_FLOOR_BYTES` (4096 MB), `"0"` disables the host commit floor.
pub(super) fn parse_soft_l0_commit_floor(raw: Option<&str>) -> Option<u64> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(DEFAULT_SOFT_L0_COMMIT_FLOOR_BYTES);
    };
    match s.parse::<u64>() {
        Ok(0) => None,
        Ok(mb) => mb.checked_mul(1u64 << 20).or(Some(DEFAULT_SOFT_L0_COMMIT_FLOOR_BYTES)),
        Err(_) => Some(DEFAULT_SOFT_L0_COMMIT_FLOOR_BYTES),
    }
}

/// Parse `UCL_LOCAL_SOFT_L0_CAP_MB=<MB>`: unset/empty/invalid uses `DEFAULT_SOFT_L0_CAP_BYTES`
/// (512 MB), `"0"` disables the live soft-L0 cap.
pub(super) fn parse_soft_l0_cap(raw: Option<&str>) -> Option<u64> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(DEFAULT_SOFT_L0_CAP_BYTES);
    };
    match s.parse::<u64>() {
        Ok(0) => None,
        Ok(mb) => mb.checked_mul(1u64 << 20).or(Some(DEFAULT_SOFT_L0_CAP_BYTES)),
        Err(_) => Some(DEFAULT_SOFT_L0_CAP_BYTES),
    }
}

/// Parse `UCL_SMALL_TEX_L0_CAP_MB=<MB>`: unset/empty/invalid uses `DEFAULT_SMALL_TEX_L0_CAP_BYTES`
/// (384 MB), `"0"` disables dedicated `small_tex` L0 heaps.
pub(super) fn parse_small_tex_l0_cap_mb(raw: Option<&str>) -> Option<u64> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(DEFAULT_SMALL_TEX_L0_CAP_BYTES);
    };
    match s.parse::<u64>() {
        Ok(0) => None,
        Ok(mb) => Some(mb.saturating_mul(1u64 << 20)),
        Err(_) => Some(DEFAULT_SMALL_TEX_L0_CAP_BYTES),
    }
}

/// Parse `UCL_SPARSE_L0_MIRROR_CAP_MB=<MB>`: unset/empty/invalid uses
/// `DEFAULT_SPARSE_L0_MIRROR_CAP_BYTES` (512 MB), `"0"` disables dedicated sparse L0 mirror heaps.
pub(super) fn parse_sparse_l0_mirror_cap_mb(raw: Option<&str>) -> Option<u64> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(DEFAULT_SPARSE_L0_MIRROR_CAP_BYTES);
    };
    match s.parse::<u64>() {
        Ok(0) => None,
        Ok(mb) => Some(mb.saturating_mul(1u64 << 20)),
        Err(_) => Some(DEFAULT_SPARSE_L0_MIRROR_CAP_BYTES),
    }
}

/// Parse `UCL_LOCAL_SOFT_L0_BURST_MB=<MB>`: unset/empty/invalid uses `DEFAULT_SOFT_L0_BURST_BYTES`
/// (`0`, opt-in disabled by default); set e.g. `UCL_LOCAL_SOFT_L0_BURST_MB=256` to opt in.
pub(super) fn parse_soft_l0_burst(raw: Option<&str>) -> u64 {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_SOFT_L0_BURST_BYTES;
    };
    match s.parse::<u64>() {
        Ok(0) => 0,
        Ok(mb) => mb.checked_mul(1u64 << 20).unwrap_or(DEFAULT_SOFT_L0_BURST_BYTES),
        Err(_) => DEFAULT_SOFT_L0_BURST_BYTES,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HeadroomSetting {
    Default,
    Disabled,
    Explicit(u64),
    Invalid,
}

/// Parse `UCL_RESIDENCY_HEADROOM_MB=<MB>`: unset/empty uses default (512 MB when `UCL_LOCAL_BUDGET`
/// is set), `"0"` disables total-residency capping explicitly, and positive integers enable it with
/// that headroom below `OS local.Budget + OS non_local.Budget` even when `UCL_LOCAL_BUDGET` is unset.
pub(super) fn parse_residency_headroom(raw: Option<&str>) -> HeadroomSetting {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return HeadroomSetting::Default;
    };
    match s.parse::<u64>() {
        Ok(0) => HeadroomSetting::Disabled,
        Ok(mb) => mb.checked_mul(1u64 << 20).map_or(HeadroomSetting::Invalid, HeadroomSetting::Explicit),
        Err(_) => HeadroomSetting::Invalid,
    }
}

fn parse_default_on_flag(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        _ => true,
    }
}

/// Parse `UCL_LOCAL_BUDGET_PRERESERVE` (default `true`; `"0"`, `"false"`, or `"off"` disables
/// atomic in-flight pre-reservation and falls back to the original check + post-alloc `note_alloc`
/// path so pre-reservation can be bisected without rebuilding).
pub(super) fn parse_prereserve_enabled(raw: Option<&str>) -> bool {
    parse_default_on_flag(raw)
}

/// Parse `UCL_HARD_VRAM_RECLAIM` (default `true`; `"0"`, `"false"`, or `"off"` disables the hard
/// over-budget reclaim tier and restores prior idle/spare-pool thresholds for clean A/B testing).
pub(super) fn parse_hard_reclaim_enabled(raw: Option<&str>) -> bool {
    parse_default_on_flag(raw)
}

/// Parse `UCL_LOCAL_BUDGET_ALL_DEFAULT` (default `true`; `"0"`, `"false"`, or `"off"` disables
/// gating/accounting of `arenas`, `small_tex`, committed `deferred`/`device_x`, `scratch_pool`,
/// and `bind/resource_barriers` `DEFAULT` allocations against `local_budget`).
pub(super) fn parse_all_default_enabled(raw: Option<&str>) -> bool {
    parse_default_on_flag(raw)
}

/// Parse `UCL_LOCAL_BUDGET_L0_FALLBACK` (default `true`; `"0"`, `"false"`, or `"off"` disables
/// spilling budget-refused committed fallbacks into `CUSTOM(L0)` non-local system RAM on discrete
/// GPUs and keeps them on `DEFAULT`).
pub(super) fn parse_l0_fallback_enabled(raw: Option<&str>) -> bool {
    parse_default_on_flag(raw)
}

/// Parse `UCL_VRAM_COMPACT` (default `true`; `"0"`, `"false"`, or `"off"` disables pressure-aware
/// target/small-tex heap compaction, early GPU-fenced sparse demotion, and proactive
/// `os_budget - 128 MiB` backoff resets).
pub(super) fn parse_vram_compact_enabled(raw: Option<&str>) -> bool {
    parse_default_on_flag(raw)
}

const HOT_GPU_RESOURCE_FLAGS: i32 = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0
    | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0
    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;

/// Only cold sampled textures (non-buffer, no RT/DS/UAV flags) may spill to `CUSTOM(L0)`.
/// Hot render targets, depth/stencil targets, UAV textures, and GPU buffers must never be placed
/// on L0 over PCIe (trim/reclaim first instead).
pub(super) const fn is_cold_l0_eligible(is_buffer: bool, flags: D3D12_RESOURCE_FLAGS) -> bool {
    !is_buffer && (flags.0 & HOT_GPU_RESOURCE_FLAGS) == 0
}

/// Pure check of whether `local + non_local + in_flight + alloc_bytes` fits under the OS total
/// residency ceiling (`local_os_budget + non_local_os_budget - headroom`).
pub(super) fn total_residency_fits(
    sample: MemorySample,
    in_flight: u64,
    alloc_bytes: u64,
    config: BudgetConfig,
) -> bool {
    let Some(headroom) = config.total_headroom_bytes else {
        return true;
    };
    if sample.local_os_budget == 0 || sample.non_local_os_budget == 0 {
        return true;
    }
    let ceiling = sample.total_os_budget().saturating_sub(headroom);
    if ceiling == 0 {
        return true;
    }
    let projected_total = sample
        .total_usage()
        .saturating_add(in_flight)
        .saturating_add(alloc_bytes);
    projected_total <= ceiling
}

/// Pure policy deciding whether a committed resource fallback should use `CUSTOM(L0)` non-local
/// system RAM rather than `DEFAULT` local VRAM.
pub(super) const fn should_use_l0_fallback(
    budget_active: bool,
    budget_refused: bool,
    l0_enabled: bool,
    is_uma: bool,
    is_buffer: bool,
    flags: D3D12_RESOURCE_FLAGS,
    total_fits: bool,
) -> bool {
    budget_active
        && budget_refused
        && l0_enabled
        && !is_uma
        && is_cold_l0_eligible(is_buffer, flags)
        && total_fits
}

pub(super) fn default_heap_properties() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
}

pub(in crate::hle::d3d12x) fn l0_heap_properties() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    }
}

/// Cached host available memory snapshot returned by `GlobalMemoryStatusEx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct HostMemoryAvail {
    pub(in crate::hle::d3d12x) avail_phys: u64,
    pub(in crate::hle::d3d12x) avail_commit: u64,
}

/// Reason a cold sampled texture was withheld from spilling into `CUSTOM(L0)` non-local RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum L0WithholdReason {
    Phys,
    Commit,
    Cap,
}

static L0_WITHHELD_PHYS: AtomicU64 = AtomicU64::new(0);
static L0_WITHHELD_COMMIT: AtomicU64 = AtomicU64::new(0);
static L0_WITHHELD_CAP: AtomicU64 = AtomicU64::new(0);

#[inline]
fn l0_withheld_counts() -> (u64, u64, u64) {
    (
        L0_WITHHELD_PHYS.load(Ordering::Relaxed),
        L0_WITHHELD_COMMIT.load(Ordering::Relaxed),
        L0_WITHHELD_CAP.load(Ordering::Relaxed),
    )
}

#[inline]
fn note_l0_withheld(reason: L0WithholdReason) {
    match reason {
        L0WithholdReason::Phys => L0_WITHHELD_PHYS.fetch_add(1, Ordering::Relaxed),
        L0WithholdReason::Commit => L0_WITHHELD_COMMIT.fetch_add(1, Ordering::Relaxed),
        L0WithholdReason::Cap => L0_WITHHELD_CAP.fetch_add(1, Ordering::Relaxed),
    };
}

/// Pure check returning why host memory withholds a `CUSTOM(L0)` spill (`Phys` or `Commit`), or
/// `None` if both floors are satisfied (or disabled / unavailable).
pub(super) const fn host_memory_withhold_reason(
    host_mem: Option<HostMemoryAvail>,
    alloc_bytes: u64,
    phys_floor_bytes: Option<u64>,
    commit_floor_bytes: Option<u64>,
) -> Option<L0WithholdReason> {
    let Some(mem) = host_mem else {
        return None;
    };
    if let Some(floor) = phys_floor_bytes {
        if floor > 0 && mem.avail_phys < floor.saturating_add(alloc_bytes) {
            return Some(L0WithholdReason::Phys);
        }
    }
    if let Some(floor) = commit_floor_bytes {
        if floor > 0 && mem.avail_commit > 0 && mem.avail_commit < floor.saturating_add(alloc_bytes) {
            return Some(L0WithholdReason::Commit);
        }
    }
    None
}

/// Pure check whether available host physical RAM and system commit stay at or above their
/// configured floors after placing `alloc_bytes` in `CUSTOM(L0)` non-local RAM. Fails open if a
/// floor is disabled (`None`) or the OS memory query is unavailable (`None`).
pub(super) const fn host_memory_allows_l0(
    host_mem: Option<HostMemoryAvail>,
    alloc_bytes: u64,
    phys_floor_bytes: Option<u64>,
    commit_floor_bytes: Option<u64>,
) -> bool {
    host_memory_withhold_reason(host_mem, alloc_bytes, phys_floor_bytes, commit_floor_bytes).is_none()
}

/// Pure check whether available host physical RAM stays at or above `host_floor_bytes` after
/// placing `alloc_bytes` in `CUSTOM(L0)` non-local RAM.
#[cfg(test)]
pub(super) const fn host_ram_allows_l0(
    avail_phys_bytes: Option<u64>,
    alloc_bytes: u64,
    host_floor_bytes: Option<u64>,
) -> bool {
    let host_mem = match avail_phys_bytes {
        Some(avail_phys) => Some(HostMemoryAvail { avail_phys, avail_commit: 0 }),
        None => None,
    };
    host_memory_allows_l0(host_mem, alloc_bytes, host_floor_bytes, None)
}

/// Pure check whether live `CUSTOM(L0)` residency stays within `soft_cap_bytes` after spilling
/// `alloc_bytes`.
pub(super) const fn soft_l0_cap_allows(
    live_l0_bytes: u64,
    alloc_bytes: u64,
    soft_cap_bytes: Option<u64>,
) -> bool {
    match soft_cap_bytes {
        Some(cap) if cap > 0 => live_l0_bytes.saturating_add(alloc_bytes) <= cap,
        _ => true,
    }
}

#[inline]
const fn min_u64(a: u64, b: u64) -> u64 {
    if a < b { a } else { b }
}

/// Pure strict host-pressure gate for ALL proactive L0 spills, migrations, and soft-L0 cap burst:
/// requires `avail_phys >= floor_mb MiB` (default 1024 MiB) AND `total_commit_used_pct < commit_pct`
/// (default 92%). Fails closed (`false`) if either memory reading is unavailable (`None`).
#[inline]
pub(super) const fn l0_spill_host_headroom_ok_for(
    avail_phys: Option<u64>,
    total_commit_used_pct: Option<u64>,
    floor_mb: u64,
    commit_pct: u64,
) -> bool {
    crate::ram_telemetry::l0_spill_host_headroom_ok_for(
        avail_phys,
        total_commit_used_pct,
        floor_mb,
        commit_pct,
    )
}

/// Unified strict host-pressure gate (`avail_phys >= 1024 MiB` AND `commit_pct < 92%`;
/// fail-closed if memory query fails) for proactive L0 spills, migrations, and cap bursting.
#[inline]
pub(in crate::hle::d3d12x) fn l0_spill_host_headroom_ok() -> bool {
    l0_spill_host_headroom_ok_for(
        cached_host_avail_phys(),
        crate::ram_telemetry::cached_host_commit_used_pct(),
        crate::ram_telemetry::l0_spill_host_floor_mb(),
        crate::ram_telemetry::l0_spill_commit_pct(),
    )
}

/// Effective live-L0 cap for proactive cold-texture spilling and fallback placement with an
/// explicit `burst_bytes` ceiling (`UCL_LOCAL_SOFT_L0_BURST_MB`, default `0`, opt-in e.g. `256`).
///
/// - Stays strictly at the configured base `soft_cap_bytes` (`UCL_LOCAL_SOFT_L0_CAP_MB`, default
///   512 MiB) whenever local VRAM is at or below `sample.local_os_budget` (`local <= budget`),
///   when `burst_bytes == 0`, when `host_spill_headroom_ok` is `false` (`avail_phys < 1024 MiB`
///   or `commit_pct >= 92%` or OS query failure), when DXGI segment budgets are unknown, or when
///   non-local headroom drops below `SOFT_L0_BURST_NON_LOCAL_HEADROOM_BYTES` (512 MiB).
/// - When `sample.local_usage > sample.local_os_budget` (active local VRAM overflow) AND
///   `host_spill_headroom_ok` holds AND non-local headroom >= 512 MiB AND host physical-RAM /
///   commit safety floors hold, dynamically raises the effective soft-L0 cap up to
///   `base + burst_bytes` (e.g. `512 -> 768 MiB`), bounded by non-local headroom, total OS
///   residency headroom (`total_os_budget - 512 MiB`), and host physical-RAM / system-commit
///   surplus above their configured floors so it NEVER breaches host RAM, commit, or total OS
///   residency ceilings.
/// - Immediately falls back to base cap whenever host RAM or commit floors are breached.
#[allow(clippy::too_many_arguments)]
pub(super) const fn effective_soft_l0_cap_bytes_with_burst(
    sample: MemorySample,
    alloc_bytes: u64,
    soft_cap_bytes: Option<u64>,
    burst_bytes: u64,
    host_mem: Option<HostMemoryAvail>,
    host_floor_bytes: Option<u64>,
    commit_floor_bytes: Option<u64>,
    host_spill_headroom_ok: bool,
) -> Option<u64> {
    let Some(cap) = soft_cap_bytes else {
        return None;
    };
    if cap == 0 || burst_bytes == 0 || !host_spill_headroom_ok || sample.local_os_budget == 0 {
        return Some(cap);
    }
    if sample.local_usage <= sample.local_os_budget {
        return Some(cap);
    }
    if sample.non_local_os_budget == 0 {
        return Some(cap);
    }
    let non_local_headroom = sample.non_local_os_budget.saturating_sub(sample.non_local_usage);
    if non_local_headroom < SOFT_L0_BURST_NON_LOCAL_HEADROOM_BYTES {
        return Some(cap);
    }
    if !host_memory_allows_l0(host_mem, alloc_bytes, host_floor_bytes, commit_floor_bytes) {
        return Some(cap);
    }
    let total_os_budget = sample.local_os_budget.saturating_add(sample.non_local_os_budget);
    let total_ceiling = total_os_budget.saturating_sub(DEFAULT_RESIDENCY_HEADROOM_BYTES);
    let total_usage = sample.local_usage.saturating_add(sample.non_local_usage);
    let total_headroom = total_ceiling.saturating_sub(total_usage);
    if total_headroom == 0 {
        return Some(cap);
    }
    let mut allowed_burst = min_u64(burst_bytes, min_u64(non_local_headroom, total_headroom));
    let phys_floor = match host_floor_bytes {
        Some(f) if f > 0 => f,
        _ => 0,
    };
    let commit_floor = match commit_floor_bytes {
        Some(f) if f > 0 => f,
        _ => 0,
    };
    if phys_floor > 0 || commit_floor > 0 {
        let Some(mem) = host_mem else {
            return Some(cap);
        };
        if phys_floor > 0 {
            let phys_surplus = mem.avail_phys.saturating_sub(phys_floor);
            allowed_burst = min_u64(allowed_burst, phys_surplus);
        }
        if commit_floor > 0 && mem.avail_commit > 0 {
            let commit_surplus = mem.avail_commit.saturating_sub(commit_floor);
            allowed_burst = min_u64(allowed_burst, commit_surplus);
        }
    }
    Some(cap.saturating_add(allowed_burst))
}

/// Pure split helper for `note_fallback_l0`: returns the portion of `alloc_bytes` that lands
/// strictly above the configured base `soft_cap_bytes` ONLY when Wave 2 soft-L0 burst is enabled
/// (`burst_bytes > 0`). When `burst_bytes == 0` (Variant A), always returns `0` so pre-existing
/// soft-L0 fallback placement is never conflated with Wave 2 active spills/migrations.
pub(super) const fn soft_l0_burst_delta_bytes(
    live_before: u64,
    alloc_bytes: u64,
    base_cap: Option<u64>,
    burst_bytes: u64,
) -> u64 {
    if burst_bytes == 0 || alloc_bytes == 0 {
        return 0;
    }
    let Some(cap) = base_cap else {
        return 0;
    };
    if cap == 0 {
        return 0;
    }
    let after = live_before.saturating_add(alloc_bytes);
    let over = after.saturating_sub(cap);
    if over < alloc_bytes { over } else { alloc_bytes }
}

/// Effective live-L0 cap for proactive cold-texture spilling and fallback placement using
/// `DEFAULT_SOFT_L0_BURST_BYTES` (`0` by default).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const fn effective_soft_l0_cap_bytes(
    sample: MemorySample,
    alloc_bytes: u64,
    soft_cap_bytes: Option<u64>,
    host_mem: Option<HostMemoryAvail>,
    host_floor_bytes: Option<u64>,
    commit_floor_bytes: Option<u64>,
) -> Option<u64> {
    effective_soft_l0_cap_bytes_with_burst(
        sample,
        alloc_bytes,
        soft_cap_bytes,
        DEFAULT_SOFT_L0_BURST_BYTES,
        host_mem,
        host_floor_bytes,
        commit_floor_bytes,
        false,
    )
}

/// Pure policy deciding whether a newly materialized cold sampled texture should proactively
/// spill into `CUSTOM(L0)` non-local RAM once projected local usage enters the soft margin
/// (`effective_local_ceiling - soft_margin_bytes`) while combined OS residency, the effective
/// live soft-L0 cap (with `burst_bytes`), and the host physical-RAM + system-commit safety floors
/// all hold.
#[allow(clippy::too_many_arguments)]
pub(super) fn should_soft_spill_to_l0_with_burst(
    sample: MemorySample,
    in_flight: u64,
    alloc_bytes: u64,
    config: BudgetConfig,
    soft_margin_bytes: Option<u64>,
    l0_enabled: bool,
    is_uma: bool,
    is_buffer: bool,
    flags: D3D12_RESOURCE_FLAGS,
    live_l0_bytes: u64,
    soft_cap_bytes: Option<u64>,
    burst_bytes: u64,
    host_mem: Option<HostMemoryAvail>,
    host_floor_bytes: Option<u64>,
    commit_floor_bytes: Option<u64>,
    host_spill_headroom_ok: bool,
) -> bool {
    let Some(soft_margin) = soft_margin_bytes.filter(|&m| m > 0) else {
        return false;
    };
    if !l0_enabled || is_uma || !is_cold_l0_eligible(is_buffer, flags) {
        return false;
    }
    let effective_cap = effective_soft_l0_cap_bytes_with_burst(
        sample,
        alloc_bytes,
        soft_cap_bytes,
        burst_bytes,
        host_mem,
        host_floor_bytes,
        commit_floor_bytes,
        host_spill_headroom_ok,
    );
    if !soft_l0_cap_allows(live_l0_bytes, alloc_bytes, effective_cap)
        || !host_memory_allows_l0(host_mem, alloc_bytes, host_floor_bytes, commit_floor_bytes)
    {
        return false;
    }
    let Some(local_ceiling) = effective_local_ceiling(sample, config) else {
        return false;
    };
    let soft_ceiling = local_ceiling.saturating_sub(soft_margin);
    if soft_ceiling == 0 {
        return false;
    }
    let projected_local = sample
        .local_usage
        .saturating_add(in_flight)
        .saturating_add(alloc_bytes);
    projected_local > soft_ceiling && total_residency_fits(sample, in_flight, alloc_bytes, config)
}

/// Pure policy deciding whether a `small_tex` `CUSTOM(L0)` heap allocation fits within its
/// dedicated `UCL_SMALL_TEX_L0_CAP_MB` quota (independent of `deferred`'s `live_l0_bytes`) while
/// respecting UMA exclusion, cold-RO flags, combined OS residency, and host RAM/commit floors.
#[allow(clippy::too_many_arguments)]
pub(super) fn should_allow_small_tex_l0_heap(
    l0_enabled: bool,
    is_uma: bool,
    flags: D3D12_RESOURCE_FLAGS,
    small_tex_live_l0_bytes: u64,
    alloc_bytes: u64,
    small_tex_cap_bytes: Option<u64>,
    total_fits: bool,
    host_mem: Option<HostMemoryAvail>,
    host_floor_bytes: Option<u64>,
    commit_floor_bytes: Option<u64>,
) -> bool {
    let Some(cap) = small_tex_cap_bytes.filter(|&c| c > 0) else {
        return false;
    };
    l0_enabled
        && !is_uma
        && is_cold_l0_eligible(false, flags)
        && total_fits
        && soft_l0_cap_allows(small_tex_live_l0_bytes, alloc_bytes, Some(cap))
        && host_memory_withhold_reason(host_mem, alloc_bytes, host_floor_bytes, commit_floor_bytes)
            .is_none()
}

/// Pure policy deciding whether a dedicated sparse `CUSTOM(L0)` mirror heap fits within its
/// separate `UCL_SPARSE_L0_MIRROR_CAP_MB` quota (independent of `deferred` and `small_tex`) while
/// respecting UMA exclusion, combined OS residency, and host RAM/commit floors.
#[allow(clippy::too_many_arguments)]
pub(super) fn should_allow_sparse_l0_heap(
    l0_enabled: bool,
    is_uma: bool,
    sparse_live_l0_bytes: u64,
    alloc_bytes: u64,
    sparse_cap_bytes: Option<u64>,
    total_fits: Option<bool>,
    host_mem: Option<HostMemoryAvail>,
    host_floor_bytes: Option<u64>,
    commit_floor_bytes: Option<u64>,
) -> bool {
    let Some(cap) = sparse_cap_bytes.filter(|&c| c > 0) else {
        return false;
    };
    l0_enabled
        && !is_uma
        && total_fits == Some(true)
        && soft_l0_cap_allows(sparse_live_l0_bytes, alloc_bytes, Some(cap))
        && host_memory_withhold_reason(host_mem, alloc_bytes, host_floor_bytes, commit_floor_bytes)
            .is_none()
}

/// Pure policy deciding whether an always-proactive `prefer_committed` cold sampled texture may
/// spill directly to `CUSTOM(L0)` from startup (bypassing the `soft_ceiling` wait) while strictly
/// enforcing UMA exclusion, cold-RO flags, combined OS residency, `effective_soft_l0_cap_bytes`,
/// host RAM/commit floors, and the strict `1024 MiB / 92%` host spill headroom gate.
#[allow(clippy::too_many_arguments)]
pub(super) fn should_soft_spill_to_l0_proactive_always(
    sample: MemorySample,
    in_flight: u64,
    alloc_bytes: u64,
    config: BudgetConfig,
    l0_enabled: bool,
    is_uma: bool,
    is_buffer: bool,
    flags: D3D12_RESOURCE_FLAGS,
    live_l0_bytes: u64,
    soft_cap_bytes: Option<u64>,
    burst_bytes: u64,
    host_mem: Option<HostMemoryAvail>,
    host_floor_bytes: Option<u64>,
    commit_floor_bytes: Option<u64>,
    host_spill_headroom_ok: bool,
) -> bool {
    if !l0_enabled || is_uma || !host_spill_headroom_ok || !is_cold_l0_eligible(is_buffer, flags) {
        return false;
    }
    let effective_cap = effective_soft_l0_cap_bytes_with_burst(
        sample,
        alloc_bytes,
        soft_cap_bytes,
        burst_bytes,
        host_mem,
        host_floor_bytes,
        commit_floor_bytes,
        host_spill_headroom_ok,
    );
    soft_l0_cap_allows(live_l0_bytes, alloc_bytes, effective_cap)
        && host_memory_allows_l0(host_mem, alloc_bytes, host_floor_bytes, commit_floor_bytes)
        && total_residency_fits(sample, in_flight, alloc_bytes, config)
}

/// Pure policy deciding whether a newly materialized cold sampled texture should proactively
/// spill into `CUSTOM(L0)` non-local RAM using `DEFAULT_SOFT_L0_BURST_BYTES` (`0` by default).
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(super) fn should_soft_spill_to_l0(
    sample: MemorySample,
    in_flight: u64,
    alloc_bytes: u64,
    config: BudgetConfig,
    soft_margin_bytes: Option<u64>,
    l0_enabled: bool,
    is_uma: bool,
    is_buffer: bool,
    flags: D3D12_RESOURCE_FLAGS,
    live_l0_bytes: u64,
    soft_cap_bytes: Option<u64>,
    host_mem: Option<HostMemoryAvail>,
    host_floor_bytes: Option<u64>,
    commit_floor_bytes: Option<u64>,
) -> bool {
    should_soft_spill_to_l0_with_burst(
        sample,
        in_flight,
        alloc_bytes,
        config,
        soft_margin_bytes,
        l0_enabled,
        is_uma,
        is_buffer,
        flags,
        live_l0_bytes,
        soft_cap_bytes,
        DEFAULT_SOFT_L0_BURST_BYTES,
        host_mem,
        host_floor_bytes,
        commit_floor_bytes,
        false,
    )
}

/// Which OS residency pressure condition activated the hard over-budget reclaim tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub(in crate::hle::d3d12x) enum HardPressureLevel {
    #[default]
    None = 0,
    LocalOverOsBudget = 1,
    TotalNearOsBudget = 2,
    Both = 3,
}

impl HardPressureLevel {
    #[inline]
    pub(in crate::hle::d3d12x) const fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }

    pub(in crate::hle::d3d12x) const fn label(self) -> &'static str {
        match self {
            Self::None => "idle",
            Self::LocalOverOsBudget => "local>os-budget",
            Self::TotalNearOsBudget => "total-near-os-budget",
            Self::Both => "local+total-pressure",
        }
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::LocalOverOsBudget,
            2 => Self::TotalNearOsBudget,
            3 => Self::Both,
            _ => Self::None,
        }
    }
}

/// Proactive byte margin below `OS local.Budget + OS non_local.Budget` at which the hard reclaim
/// tier engages ahead of the configured residency ceiling and OS commit wall.
pub(super) const fn proactive_total_margin_bytes(config: BudgetConfig) -> u64 {
    let from_headroom = match config.total_headroom_bytes {
        Some(h) => h.saturating_add(PROACTIVE_EXTRA_HEADROOM_BYTES),
        None => PROACTIVE_TOTAL_MARGIN_BYTES,
    };
    if from_headroom > PROACTIVE_TOTAL_MARGIN_BYTES {
        from_headroom
    } else {
        PROACTIVE_TOTAL_MARGIN_BYTES
    }
}

/// Hysteresis band below the `TotalNearOsBudget` threshold: once `total_near` engages, it stays
/// engaged until `local + non_local < threshold - HARD_TOTAL_HYSTERESIS_BYTES`, preventing rapid
/// every-2-s toggling at the OS total residency wall.
pub(super) const HARD_TOTAL_HYSTERESIS_BYTES: u64 = 256 << 20;

/// Pure hard-pressure classification for a DXGI `MemorySample` with optional hysteresis on
/// `TotalNearOsBudget`:
/// - `LocalOverOsBudget`: adapter local usage strictly exceeds OS `local.Budget` (`local_os_budget > 0`).
/// - `TotalNearOsBudget`: engages when `local + non_local >= total_os_budget - margin`; once active
///   (`prev_total_active == true`), releases only when `local + non_local < threshold - 256 MiB`.
/// - Returns `HardPressureLevel::None` whenever `enabled` is `false` (`UCL_HARD_VRAM_RECLAIM=0`).
pub(super) fn evaluate_hard_pressure_with_hysteresis(
    sample: MemorySample,
    config: BudgetConfig,
    enabled: bool,
    prev_total_active: bool,
) -> HardPressureLevel {
    if !enabled {
        return HardPressureLevel::None;
    }
    let local_over = sample.local_os_budget > 0 && sample.local_usage > sample.local_os_budget;
    let total_near = if sample.local_os_budget > 0 && sample.non_local_os_budget > 0 {
        let total_os_budget = sample.total_os_budget();
        let margin = proactive_total_margin_bytes(config);
        let threshold = total_os_budget.saturating_sub(margin);
        let effective = if prev_total_active {
            threshold.saturating_sub(HARD_TOTAL_HYSTERESIS_BYTES)
        } else {
            threshold
        };
        threshold > 0 && sample.total_usage() >= effective
    } else {
        false
    };
    match (local_over, total_near) {
        (false, false) => HardPressureLevel::None,
        (true, false) => HardPressureLevel::LocalOverOsBudget,
        (false, true) => HardPressureLevel::TotalNearOsBudget,
        (true, true) => HardPressureLevel::Both,
    }
}

/// Pure stateless hard-pressure classification (fresh engagement boundary, `prev_total_active = false`).
#[cfg(test)]
pub(super) fn evaluate_hard_pressure(
    sample: MemorySample,
    config: BudgetConfig,
    enabled: bool,
) -> HardPressureLevel {
    evaluate_hard_pressure_with_hysteresis(sample, config, enabled, false)
}

/// Lock-free telemetry snapshot for the hard over-budget VRAM reclaim tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct HardReclaimSnapshot {
    pub(in crate::hle::d3d12x) triggers: u64,
    pub(in crate::hle::d3d12x) pool_arena_heaps_bytes: u64,
    pub(in crate::hle::d3d12x) view_at_count: u64,
    pub(in crate::hle::d3d12x) view_at_bytes: u64,
    pub(in crate::hle::d3d12x) sparse_bytes: u64,
    pub(in crate::hle::d3d12x) staging_bytes: u64,
}

impl HardReclaimSnapshot {
    pub(in crate::hle::d3d12x) const fn total_reclaimed_bytes(self) -> u64 {
        self.pool_arena_heaps_bytes
            .saturating_add(self.view_at_bytes)
            .saturating_add(self.sparse_bytes)
            .saturating_add(self.staging_bytes)
    }
}

static HARD_PRESSURE_LEVEL: AtomicU8 = AtomicU8::new(0);
static LOCAL_OVER_BUDGET: AtomicBool = AtomicBool::new(false);
static LOCAL_PRESSURE: AtomicBool = AtomicBool::new(false);
static NON_LOCAL_LOW_HEADROOM: AtomicBool = AtomicBool::new(false);
static HARD_LOGGED_ACTIVE: AtomicBool = AtomicBool::new(false);
static HARD_RECLAIM_TRIGGERS: AtomicU64 = AtomicU64::new(0);
static HARD_POOL_ARENA_BYTES: AtomicU64 = AtomicU64::new(0);
static HARD_VIEW_AT_COUNT: AtomicU64 = AtomicU64::new(0);
static HARD_VIEW_AT_BYTES: AtomicU64 = AtomicU64::new(0);
static HARD_SPARSE_BYTES: AtomicU64 = AtomicU64::new(0);
static HARD_STAGING_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE_L0_BYTES: AtomicU64 = AtomicU64::new(0);
static SMALL_TEX_LIVE_L0_BYTES: AtomicU64 = AtomicU64::new(0);
static SPARSE_LIVE_L0_BYTES: AtomicU64 = AtomicU64::new(0);
static SPARSE_PEAK_L0_BYTES: AtomicU64 = AtomicU64::new(0);
static LAST_LOCAL_USAGE_BYTES: AtomicU64 = AtomicU64::new(0);
static LAST_REPORT_L0_SPILL_BYTES: AtomicU64 = AtomicU64::new(0);
static OS_TRIM_BACKOFF_RESET_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Active video-memory ceiling configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct BudgetConfig {
    /// Optional explicit local-segment ceiling in bytes (`UCL_LOCAL_BUDGET=<MB>`).
    pub(in crate::hle::d3d12x) local_bytes: Option<u64>,
    /// Optional dynamic margin kept below OS `local.Budget` in bytes
    /// (`UCL_LOCAL_BUDGET=auto` defaults to `DEFAULT_LOCAL_OS_MARGIN_BYTES` on > 6 GiB GPUs or
    /// `TIGHT_LOCAL_OS_MARGIN_BYTES` on `<= 6 GiB` GPUs, or explicit `UCL_LOCAL_OS_MARGIN_MB=<MB>`
    /// clamps any local ceiling to `OS local.Budget - margin`).
    pub(in crate::hle::d3d12x) local_os_margin_bytes: Option<u64>,
    /// True when `local_os_margin_bytes` came from `UCL_LOCAL_BUDGET=auto` with no explicit
    /// `UCL_LOCAL_OS_MARGIN_MB` override, allowing automatic tight-VRAM scaling on `<= 6 GiB` GPUs.
    pub(in crate::hle::d3d12x) local_os_margin_auto: bool,
    /// Optional headroom kept below `OS local.Budget + OS non_local.Budget` in bytes
    /// (`UCL_RESIDENCY_HEADROOM_MB=<MB>`; defaults to 512 MB whenever `UCL_LOCAL_BUDGET` is set).
    pub(in crate::hle::d3d12x) total_headroom_bytes: Option<u64>,
}

impl BudgetConfig {
    #[cfg(test)]
    pub(in crate::hle::d3d12x) const fn disabled() -> Self {
        Self {
            local_bytes: None,
            local_os_margin_bytes: None,
            local_os_margin_auto: false,
            total_headroom_bytes: None,
        }
    }

    #[cfg(test)]
    pub(in crate::hle::d3d12x) const fn local_only(local_bytes: u64) -> Self {
        Self {
            local_bytes: Some(local_bytes),
            local_os_margin_bytes: None,
            local_os_margin_auto: false,
            total_headroom_bytes: None,
        }
    }

    pub(in crate::hle::d3d12x) const fn is_active(self) -> bool {
        self.local_bytes.is_some()
            || self.local_os_margin_bytes.is_some()
            || self.total_headroom_bytes.is_some()
    }
}

/// Resolve `UCL_LOCAL_BUDGET`, `UCL_RESIDENCY_HEADROOM_MB`, and `UCL_LOCAL_OS_MARGIN_MB` into an
/// active `BudgetConfig`.
pub(super) fn resolve_config_with_os_margin(
    local_raw: Option<&str>,
    headroom_raw: Option<&str>,
    os_margin_raw: Option<&str>,
) -> BudgetConfig {
    let is_auto = parse_local_budget_auto(local_raw);
    let local_bytes = parse_budget_bytes(local_raw);
    let (local_os_margin_bytes, local_os_margin_auto) = match parse_residency_headroom(os_margin_raw) {
        HeadroomSetting::Explicit(bytes) => (Some(bytes), false),
        HeadroomSetting::Disabled => (None, false),
        HeadroomSetting::Default | HeadroomSetting::Invalid => {
            (is_auto.then_some(DEFAULT_LOCAL_OS_MARGIN_BYTES), is_auto)
        }
    };
    let total_headroom_bytes = match parse_residency_headroom(headroom_raw) {
        HeadroomSetting::Explicit(bytes) => Some(bytes),
        HeadroomSetting::Disabled => None,
        HeadroomSetting::Default | HeadroomSetting::Invalid => {
            (local_bytes.is_some() || local_os_margin_bytes.is_some())
                .then_some(DEFAULT_RESIDENCY_HEADROOM_BYTES)
        }
    };
    BudgetConfig { local_bytes, local_os_margin_bytes, local_os_margin_auto, total_headroom_bytes }
}

/// Resolve `UCL_LOCAL_BUDGET` and `UCL_RESIDENCY_HEADROOM_MB` into an active `BudgetConfig`.
#[cfg(test)]
pub(super) fn resolve_config(local_raw: Option<&str>, headroom_raw: Option<&str>) -> BudgetConfig {
    resolve_config_with_os_margin(local_raw, headroom_raw, None)
}

/// Snapshot of both DXGI video-memory segments returned by `QueryVideoMemoryInfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct MemorySample {
    pub(in crate::hle::d3d12x) local_usage: u64,
    pub(in crate::hle::d3d12x) local_os_budget: u64,
    pub(in crate::hle::d3d12x) non_local_usage: u64,
    pub(in crate::hle::d3d12x) non_local_os_budget: u64,
}

impl MemorySample {
    #[cfg(test)]
    pub(in crate::hle::d3d12x) const fn local_only(local_usage: u64) -> Self {
        Self { local_usage, local_os_budget: 0, non_local_usage: 0, non_local_os_budget: 0 }
    }

    pub(super) fn total_usage(self) -> u64 {
        self.local_usage.saturating_add(self.non_local_usage)
    }

    pub(super) fn total_os_budget(self) -> u64 {
        self.local_os_budget.saturating_add(self.non_local_os_budget)
    }
}

#[cfg(test)]
thread_local! {
    /// Per-thread override for `configured_config()` so tests can toggle ceilings without mutating
    /// process-wide environment variables. `Some(cfg)` forces `cfg`, `None` reads real env vars.
    static TEST_BUDGET_OVERRIDE: std::cell::Cell<Option<BudgetConfig>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `prereserve_enabled()` (`UCL_LOCAL_BUDGET_PRERESERVE`).
    static TEST_PRERESERVE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `hard_reclaim_enabled()` (`UCL_HARD_VRAM_RECLAIM`).
    static TEST_HARD_RECLAIM_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `hard_reclaim_active()` so parallel unit tests never race on the
    /// process-wide `HARD_PRESSURE_LEVEL` atomic.
    static TEST_HARD_PRESSURE_OVERRIDE: std::cell::Cell<Option<HardPressureLevel>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `local_over_budget_active()` so parallel unit tests never race on
    /// the process-wide `LOCAL_OVER_BUDGET` atomic.
    static TEST_LOCAL_OVER_BUDGET_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `local_pressure_active()` so parallel unit tests never race on the
    /// process-wide `LOCAL_PRESSURE` atomic.
    static TEST_LOCAL_PRESSURE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `compact_enabled()` (`UCL_VRAM_COMPACT`).
    static TEST_VRAM_COMPACT_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_ALL_DEFAULT_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `l0_fallback_enabled()` (`UCL_LOCAL_BUDGET_L0_FALLBACK`).
    static TEST_L0_FALLBACK_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `soft_l0_margin_bytes()` (`UCL_LOCAL_SOFT_L0_MARGIN_MB`).
    static TEST_SOFT_L0_MARGIN_OVERRIDE: std::cell::Cell<Option<Option<u64>>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `soft_l0_cap_bytes()` (`UCL_LOCAL_SOFT_L0_CAP_MB`).
    static TEST_SOFT_L0_CAP_OVERRIDE: std::cell::Cell<Option<Option<u64>>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `small_tex_l0_cap_bytes()` (`UCL_SMALL_TEX_L0_CAP_MB`).
    static TEST_SMALL_TEX_L0_CAP_OVERRIDE: std::cell::Cell<Option<Option<u64>>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `sparse_l0_mirror_cap_bytes()` (`UCL_SPARSE_L0_MIRROR_CAP_MB`).
    static TEST_SPARSE_L0_MIRROR_CAP_OVERRIDE: std::cell::Cell<Option<Option<u64>>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `soft_l0_burst_bytes()` (`UCL_LOCAL_SOFT_L0_BURST_MB`).
    static TEST_SOFT_L0_BURST_OVERRIDE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `cached_host_memory_avail()` during unit tests.
    static TEST_HOST_MEM_OVERRIDE: std::cell::Cell<Option<Option<HostMemoryAvail>>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `device_is_uma()` during unit tests.
    static TEST_DEVICE_UMA_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread override for `query_memory_sample()` during real call-site tests.
    static TEST_USAGE_QUERY: std::cell::RefCell<Option<Box<dyn FnMut() -> Option<MemorySample>>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) struct TestPrereserveGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestPrereserveGuard {
    fn drop(&mut self) {
        TEST_PRERESERVE_OVERRIDE.with(|c| c.set(self.prev));
    }
}

/// Override `UCL_LOCAL_BUDGET_PRERESERVE` on the current test thread; restored on drop.
#[cfg(test)]
pub(super) fn set_test_prereserve_enabled(enabled: bool) -> TestPrereserveGuard {
    let prev = TEST_PRERESERVE_OVERRIDE.with(|c| c.replace(Some(enabled)));
    TestPrereserveGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestHardReclaimGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestHardReclaimGuard {
    fn drop(&mut self) {
        TEST_HARD_RECLAIM_OVERRIDE.with(|c| c.set(self.prev));
    }
}

/// Override `UCL_HARD_VRAM_RECLAIM` on the current test thread; restored on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_hard_reclaim_enabled(enabled: bool) -> TestHardReclaimGuard {
    let prev = TEST_HARD_RECLAIM_OVERRIDE.with(|c| c.replace(Some(enabled)));
    TestHardReclaimGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestHardPressureGuard {
    prev: Option<HardPressureLevel>,
}

#[cfg(test)]
impl Drop for TestHardPressureGuard {
    fn drop(&mut self) {
        TEST_HARD_PRESSURE_OVERRIDE.with(|c| c.set(self.prev));
    }
}

/// Override active hard-pressure level on the current test thread; restored on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_hard_pressure_level(
    level: HardPressureLevel,
) -> TestHardPressureGuard {
    let prev = TEST_HARD_PRESSURE_OVERRIDE.with(|c| c.replace(Some(level)));
    TestHardPressureGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestLocalOverBudgetGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestLocalOverBudgetGuard {
    fn drop(&mut self) {
        TEST_LOCAL_OVER_BUDGET_OVERRIDE.with(|c| c.set(self.prev));
    }
}

/// Override `local_over_budget_active()` on the current test thread; restored on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_local_over_budget(active: bool) -> TestLocalOverBudgetGuard {
    let prev = TEST_LOCAL_OVER_BUDGET_OVERRIDE.with(|c| c.replace(Some(active)));
    TestLocalOverBudgetGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestLocalPressureGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestLocalPressureGuard {
    fn drop(&mut self) {
        TEST_LOCAL_PRESSURE_OVERRIDE.with(|c| c.set(self.prev));
    }
}

/// Override `local_pressure_active()` on the current test thread; restored on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_local_pressure(active: bool) -> TestLocalPressureGuard {
    let prev = TEST_LOCAL_PRESSURE_OVERRIDE.with(|c| c.replace(Some(active)));
    TestLocalPressureGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestVramCompactGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestVramCompactGuard {
    fn drop(&mut self) {
        TEST_VRAM_COMPACT_OVERRIDE.with(|c| c.set(self.prev));
    }
}

/// Override `UCL_VRAM_COMPACT` on the current test thread; restored on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_vram_compact_enabled(enabled: bool) -> TestVramCompactGuard {
    let prev = TEST_VRAM_COMPACT_OVERRIDE.with(|c| c.replace(Some(enabled)));
    TestVramCompactGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestAllDefaultGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestAllDefaultGuard {
    fn drop(&mut self) {
        TEST_ALL_DEFAULT_OVERRIDE.with(|c| c.set(self.prev));
    }
}

/// Override `UCL_LOCAL_BUDGET_ALL_DEFAULT` on the current test thread; restored on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_all_default_enabled(enabled: bool) -> TestAllDefaultGuard {
    let prev = TEST_ALL_DEFAULT_OVERRIDE.with(|c| c.replace(Some(enabled)));
    TestAllDefaultGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestL0FallbackGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestL0FallbackGuard {
    fn drop(&mut self) {
        TEST_L0_FALLBACK_OVERRIDE.with(|c| c.set(self.prev));
    }
}

/// Override `UCL_LOCAL_BUDGET_L0_FALLBACK` on the current test thread; restored on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_l0_fallback_enabled(enabled: bool) -> TestL0FallbackGuard {
    let prev = TEST_L0_FALLBACK_OVERRIDE.with(|c| c.replace(Some(enabled)));
    TestL0FallbackGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestDeviceUmaGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestDeviceUmaGuard {
    fn drop(&mut self) {
        TEST_DEVICE_UMA_OVERRIDE.with(|c| c.set(self.prev));
    }
}

/// Override `device_is_uma` on the current test thread; restored on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_device_uma(is_uma: bool) -> TestDeviceUmaGuard {
    let prev = TEST_DEVICE_UMA_OVERRIDE.with(|c| c.replace(Some(is_uma)));
    TestDeviceUmaGuard { prev }
}

#[cfg(test)]
type TestReclaimHook =
    std::sync::Arc<Mutex<Box<dyn Fn(std::thread::ThreadId, MemorySample, u64) -> Option<MemorySample> + Send>>>;

#[cfg(test)]
static TEST_RECLAIM_HOOK: Mutex<Option<TestReclaimHook>> = Mutex::new(None);

#[cfg(test)]
type TestPollUsageHook = Box<dyn Fn() -> Option<MemorySample> + Send>;

#[cfg(test)]
static TEST_POLL_USAGE_HOOK: Mutex<Option<TestPollUsageHook>> = Mutex::new(None);

#[cfg(test)]
static TEST_BUDGET_ACTIVE_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestBudgetGuard {
    prev_budget: Option<BudgetConfig>,
    prev_query: Option<Box<dyn FnMut() -> Option<MemorySample>>>,
    counted: bool,
}

#[cfg(test)]
impl Drop for TestBudgetGuard {
    fn drop(&mut self) {
        if self.counted && TEST_BUDGET_ACTIVE_COUNT.fetch_sub(1, Ordering::AcqRel) == 1 {
            LOCAL_OVER_BUDGET.store(false, Ordering::Release);
            LOCAL_PRESSURE.store(false, Ordering::Release);
            HARD_PRESSURE_LEVEL.store(0, Ordering::Release);
            NON_LOCAL_LOW_HEADROOM.store(false, Ordering::Release);
        }
        TEST_BUDGET_OVERRIDE.with(|c| c.set(self.prev_budget));
        TEST_USAGE_QUERY.with(|q| *q.borrow_mut() = self.prev_query.take());
    }
}

/// Enable or disable local/total residency capping on the current test thread with an optional
/// segment-sample query override. Restored automatically on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_residency_budget(
    config: BudgetConfig,
    usage_query: Option<Box<dyn FnMut() -> Option<MemorySample>>>,
) -> TestBudgetGuard {
    let counted = config.is_active();
    if counted {
        TEST_BUDGET_ACTIVE_COUNT.fetch_add(1, Ordering::AcqRel);
    }
    let prev_budget = TEST_BUDGET_OVERRIDE.with(|c| c.replace(Some(config)));
    let prev_query = TEST_USAGE_QUERY.with(|q| q.replace(usage_query));
    TestBudgetGuard { prev_budget, prev_query, counted }
}

/// Enable or disable `UCL_LOCAL_BUDGET` (local-only ceiling) on the current test thread with an
/// optional local-usage query override. Restored automatically on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_budget(
    budget_bytes: Option<u64>,
    usage_query: Option<Box<dyn FnMut() -> Option<u64>>>,
) -> TestBudgetGuard {
    let config = budget_bytes.map_or(BudgetConfig::disabled(), BudgetConfig::local_only);
    let mapped = usage_query.map(|mut q| {
        Box::new(move || q().map(MemorySample::local_only)) as Box<dyn FnMut() -> Option<MemorySample>>
    });
    set_test_residency_budget(config, mapped)
}

/// Reset the global tracker state for isolated real-call-site tests (hold a test mutex around
/// tests that inspect global `TRACKER` / `TEST_RECLAIM_HOOK`).
#[cfg(test)]
pub(in crate::hle::d3d12x) fn reset_global_tracker_for_test() {
    *TRACKER.lock().unwrap() = LocalBudgetTracker::new();
    HARD_PRESSURE_LEVEL.store(0, Ordering::Release);
    LOCAL_OVER_BUDGET.store(false, Ordering::Release);
    LOCAL_PRESSURE.store(false, Ordering::Release);
    NON_LOCAL_LOW_HEADROOM.store(false, Ordering::Release);
    HARD_LOGGED_ACTIVE.store(false, Ordering::Release);
    HARD_RECLAIM_TRIGGERS.store(0, Ordering::Release);
    HARD_POOL_ARENA_BYTES.store(0, Ordering::Release);
    HARD_VIEW_AT_COUNT.store(0, Ordering::Release);
    HARD_VIEW_AT_BYTES.store(0, Ordering::Release);
    HARD_SPARSE_BYTES.store(0, Ordering::Release);
    HARD_STAGING_BYTES.store(0, Ordering::Release);
    LIVE_L0_BYTES.store(0, Ordering::Release);
    SMALL_TEX_LIVE_L0_BYTES.store(0, Ordering::Release);
    SPARSE_LIVE_L0_BYTES.store(0, Ordering::Release);
    SPARSE_PEAK_L0_BYTES.store(0, Ordering::Release);
    LAST_LOCAL_USAGE_BYTES.store(0, Ordering::Release);
    LAST_REPORT_L0_SPILL_BYTES.store(0, Ordering::Release);
    crate::ram_telemetry::reset_l0_spill_bytes_for_test();
    OS_TRIM_BACKOFF_RESET_EPOCH.store(0, Ordering::Release);
    L0_WITHHELD_PHYS.store(0, Ordering::Release);
    L0_WITHHELD_COMMIT.store(0, Ordering::Release);
    L0_WITHHELD_CAP.store(0, Ordering::Release);
    OS_TRIM_PENDING.store(false, Ordering::SeqCst);
    OS_TRIM_PENDING_FLAGS.store(0, Ordering::Release);
    OS_TRIM_PENDING_BYTES.store(0, Ordering::Release);
    OS_TRIM_COUNT.store(0, Ordering::Release);
    OS_TRIM_LAST_FLAGS.store(0, Ordering::Release);
    OS_TRIM_HANDLED_COUNT.store(0, Ordering::Release);
    let old_poll = {
        let sig = reclaim_signal();
        let mut st = sig.state.lock().unwrap_or_else(|e| e.into_inner());
        POLL_ARMED.store(false, Ordering::SeqCst);
        st.poll.take()
    };
    drop(old_poll);
    let old_dev = {
        let mut guard = LAST_DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        LAST_DEVICE_RAW.store(0, Ordering::Release);
        guard.take()
    };
    drop(old_dev);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestReclaimHookGuard;

#[cfg(test)]
impl Drop for TestReclaimHookGuard {
    fn drop(&mut self) {
        *TEST_RECLAIM_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// Intercept the `ucl-local-reclaim` worker's reclaim step with full segment samples.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_residency_reclaim_hook(
    hook: impl Fn(std::thread::ThreadId, MemorySample, u64) -> Option<MemorySample> + Send + 'static,
) -> TestReclaimHookGuard {
    *TEST_RECLAIM_HOOK.lock().unwrap() = Some(std::sync::Arc::new(Mutex::new(Box::new(hook))));
    TestReclaimHookGuard
}

/// Intercept the `ucl-local-reclaim` worker's reclaim step, receiving the worker's `ThreadId`,
/// `before_local_usage`, and `alloc_bytes`, and returning the simulated post-reclaim local usage.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_reclaim_hook(
    hook: impl Fn(std::thread::ThreadId, u64, u64) -> Option<u64> + Send + 'static,
) -> TestReclaimHookGuard {
    set_test_residency_reclaim_hook(move |tid, before, alloc| {
        hook(tid, before.local_usage, alloc).map(MemorySample::local_only)
    })
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestPollUsageGuard {
    prev_ms: u64,
}

#[cfg(test)]
impl Drop for TestPollUsageGuard {
    fn drop(&mut self) {
        *TEST_POLL_USAGE_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = None;
        TEST_PENDING_POLL_MS.store(self.prev_ms, Ordering::Release);
    }
}

/// Override the worker's timer-poll segment sample query and poll interval (ms).
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_residency_poll_usage(
    poll_ms: u64,
    query: impl Fn() -> Option<MemorySample> + Send + 'static,
) -> TestPollUsageGuard {
    let prev_ms = TEST_PENDING_POLL_MS.swap(poll_ms, Ordering::AcqRel);
    *TEST_POLL_USAGE_HOOK.lock().unwrap() = Some(Box::new(query));
    TestPollUsageGuard { prev_ms }
}

/// Override the worker's timer-poll local-usage query and poll interval (ms) for deterministic timer tests.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_poll_usage(
    poll_ms: u64,
    query: impl Fn() -> Option<u64> + Send + 'static,
) -> TestPollUsageGuard {
    set_test_residency_poll_usage(poll_ms, move || query().map(MemorySample::local_only))
}

/// Serialization lock for tests that touch the global `TRACKER` / `ucl-local-reclaim` worker.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_global_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
struct TestReclaimDone {
    count: Mutex<u64>,
    cv: Condvar,
}

#[cfg(test)]
fn test_reclaim_done() -> &'static TestReclaimDone {
    static DONE: OnceLock<TestReclaimDone> = OnceLock::new();
    DONE.get_or_init(|| TestReclaimDone { count: Mutex::new(0), cv: Condvar::new() })
}

#[cfg(test)]
fn notify_test_reclaim_finished() {
    let done = test_reclaim_done();
    let mut c = done.count.lock().unwrap_or_else(|e| e.into_inner());
    *c = c.saturating_add(1);
    done.cv.notify_all();
}

/// Number of completed `ucl-local-reclaim` iterations so far (strictly after `finish_reclaim_sample`
/// and any post-reclaim retries).
#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_reclaim_finished_count() -> u64 {
    *test_reclaim_done().count.lock().unwrap_or_else(|e| e.into_inner())
}

/// Block until `ucl-local-reclaim` finishes at least one iteration past `prev_count`.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn wait_for_test_reclaim_finish(prev_count: u64, timeout: Duration) {
    let done = test_reclaim_done();
    let deadline = Instant::now() + timeout;
    let mut c = done.count.lock().unwrap_or_else(|e| e.into_inner());
    while *c <= prev_count {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            panic!("timed out waiting for ucl-local-reclaim iteration past {prev_count} (at {})", *c);
        };
        let (guard, _) = done.cv.wait_timeout(c, rem).unwrap_or_else(|e| e.into_inner());
        c = guard;
    }
}

#[cfg(test)]
fn test_os_trim_done() -> &'static TestReclaimDone {
    static DONE: OnceLock<TestReclaimDone> = OnceLock::new();
    DONE.get_or_init(|| TestReclaimDone { count: Mutex::new(0), cv: Condvar::new() })
}

#[cfg(test)]
fn notify_test_os_trim_handled() {
    let done = test_os_trim_done();
    let mut c = done.count.lock().unwrap_or_else(|e| e.into_inner());
    *c = c.saturating_add(1);
    done.cv.notify_all();
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_os_trim_handled_seq() -> u64 {
    *test_os_trim_done().count.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn wait_for_test_os_trim_handled(prev_count: u64, timeout: Duration) -> u64 {
    let done = test_os_trim_done();
    let deadline = Instant::now() + timeout;
    let mut c = done.count.lock().unwrap_or_else(|e| e.into_inner());
    while *c <= prev_count {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            panic!(
                "timed out waiting for ucl-local-reclaim OS trim pass past {prev_count} (at {})",
                *c
            );
        };
        let (guard, _) = done.cv.wait_timeout(c, rem).unwrap_or_else(|e| e.into_inner());
        c = guard;
    }
    *c
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn os_trim_pending_for_test() -> bool {
    OS_TRIM_PENDING.load(Ordering::SeqCst)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn start_os_trim_worker_for_test() -> bool {
    let _ = reclaim_signal();
    ensure_reclaim_worker()
}

/// Configured video-memory ceilings (`UCL_LOCAL_BUDGET`, `UCL_LOCAL_OS_MARGIN_MB`, and
/// `UCL_RESIDENCY_HEADROOM_MB`). Resolved and logged once per process.
pub(super) fn configured_config() -> BudgetConfig {
    #[cfg(test)]
    if let Some(ov) = TEST_BUDGET_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static CONFIG: OnceLock<BudgetConfig> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let local_raw = std::env::var("UCL_LOCAL_BUDGET").ok();
        let headroom_raw = std::env::var("UCL_RESIDENCY_HEADROOM_MB").ok();
        let os_margin_raw = std::env::var("UCL_LOCAL_OS_MARGIN_MB").ok();
        let cfg = resolve_config_with_os_margin(
            local_raw.as_deref(),
            headroom_raw.as_deref(),
            os_margin_raw.as_deref(),
        );
        if cfg.local_bytes.is_none() && !parse_local_budget_auto(local_raw.as_deref()) {
            if let Some(v) = local_raw.as_deref().map(str::trim).filter(|s| !s.is_empty() && *s != "0") {
                crate::xlog_warn!("D3D12.X: ignoring invalid UCL_LOCAL_BUDGET={v:?} (expected positive integer MB or 'auto')");
            }
        }
        if parse_residency_headroom(os_margin_raw.as_deref()) == HeadroomSetting::Invalid {
            if let Some(v) = os_margin_raw.as_deref().map(str::trim) {
                crate::xlog_warn!(
                    "D3D12.X: ignoring invalid UCL_LOCAL_OS_MARGIN_MB={v:?} (expected non-negative integer MB)"
                );
            }
        }
        if parse_residency_headroom(headroom_raw.as_deref()) == HeadroomSetting::Invalid {
            if let Some(v) = headroom_raw.as_deref().map(str::trim) {
                crate::xlog_warn!(
                    "D3D12.X: ignoring invalid UCL_RESIDENCY_HEADROOM_MB={v:?} (expected non-negative integer MB)"
                );
            }
        }
        match (cfg.local_bytes, cfg.local_os_margin_bytes, cfg.total_headroom_bytes) {
            (Some(local), Some(margin), Some(headroom)) => {
                crate::xlog_info!(
                    "D3D12.X: UCL_LOCAL_BUDGET={} MB clamped to OS local.Budget - {} MB + total residency ceiling ({} MB headroom)",
                    local >> 20,
                    margin >> 20,
                    headroom >> 20,
                );
            }
            (Some(local), Some(margin), None) => {
                crate::xlog_info!(
                    "D3D12.X: UCL_LOCAL_BUDGET={} MB clamped to OS local.Budget - {} MB (total residency ceiling disabled via UCL_RESIDENCY_HEADROOM_MB=0)",
                    local >> 20,
                    margin >> 20,
                );
            }
            (None, Some(margin), Some(headroom)) => {
                crate::xlog_info!(
                    "D3D12.X: UCL_LOCAL_BUDGET=auto (OS local.Budget - {} MB) + total residency ceiling ({} MB headroom below OS local + non-local budgets)",
                    margin >> 20,
                    headroom >> 20,
                );
            }
            (None, Some(margin), None) => {
                crate::xlog_info!(
                    "D3D12.X: UCL_LOCAL_BUDGET=auto (OS local.Budget - {} MB; total residency ceiling disabled via UCL_RESIDENCY_HEADROOM_MB=0)",
                    margin >> 20,
                );
            }
            (Some(local), None, Some(headroom)) => {
                crate::xlog_info!(
                    "D3D12.X: UCL_LOCAL_BUDGET={} MB + total residency ceiling ({} MB headroom below OS local + non-local budgets)",
                    local >> 20,
                    headroom >> 20,
                );
            }
            (Some(local), None, None) => {
                crate::xlog_info!(
                    "D3D12.X: UCL_LOCAL_BUDGET={} MB - capping target-page and sparse pool heap growth at {} MB local video memory (total residency ceiling disabled via UCL_RESIDENCY_HEADROOM_MB=0)",
                    local >> 20,
                    local >> 20,
                );
            }
            (None, None, Some(headroom)) => {
                crate::xlog_info!(
                    "D3D12.X: total residency ceiling active ({} MB headroom below OS local + non-local budgets via UCL_RESIDENCY_HEADROOM_MB)",
                    headroom >> 20,
                );
            }
            (None, None, None) => {}
        }
        cfg
    })
}

/// Whether atomic in-flight pre-reservation is enabled (`UCL_LOCAL_BUDGET_PRERESERVE`, default
/// `true`). Setting `UCL_LOCAL_BUDGET_PRERESERVE=0` bypasses `in_flight_bytes` pre-reservation
/// and falls back to the original check + post-alloc `note_alloc` path.
pub(super) fn prereserve_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_PRERESERVE_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = std::env::var("UCL_LOCAL_BUDGET_PRERESERVE").ok();
        let on = parse_prereserve_enabled(raw.as_deref());
        if !on {
            crate::xlog_info!(
                "D3D12.X: UCL_LOCAL_BUDGET_PRERESERVE=0 - bypassing atomic in-flight pre-reservation (using legacy check + note_alloc fallback)"
            );
        }
        on
    })
}

/// Whether the hard over-budget VRAM reclaim tier is enabled (`UCL_HARD_VRAM_RECLAIM`, default
/// `true`; `"0"`, `"false"`, or `"off"` disables it for clean A/B comparison).
pub fn hard_reclaim_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_HARD_RECLAIM_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = std::env::var("UCL_HARD_VRAM_RECLAIM").ok();
        let on = parse_hard_reclaim_enabled(raw.as_deref());
        if !on {
            crate::xlog_info!(
                "D3D12.X: UCL_HARD_VRAM_RECLAIM=0 - hard over-budget VRAM reclaim tier disabled"
            );
        }
        on
    })
}

/// Whether `local_budget` covers remaining `DEFAULT` allocations (`arenas`, `small_tex`, committed
/// `deferred`/`device_x`, `scratch_pool`, `bind/resource_barriers`; `UCL_LOCAL_BUDGET_ALL_DEFAULT`,
/// default `true`).
pub(in crate::hle::d3d12x) fn all_default_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_ALL_DEFAULT_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = std::env::var("UCL_LOCAL_BUDGET_ALL_DEFAULT").ok();
        let on = parse_all_default_enabled(raw.as_deref());
        if !on {
            crate::xlog_info!(
                "D3D12.X: UCL_LOCAL_BUDGET_ALL_DEFAULT=0 - remaining DEFAULT allocs bypass local_budget"
            );
        }
        on
    })
}

/// Whether VRAM pool compaction and proactive pressure reclaiming enhancements are enabled
/// (`UCL_VRAM_COMPACT=1`, default `true`; `"0"`, `"false"`, or `"off"` disables).
#[inline]
pub(in crate::hle::d3d12x) fn compact_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_VRAM_COMPACT_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = std::env::var("UCL_VRAM_COMPACT").ok();
        let on = parse_vram_compact_enabled(raw.as_deref());
        if !on {
            crate::xlog_info!(
                "D3D12.X: UCL_VRAM_COMPACT=0 - VRAM pool compaction and proactive pressure reclaiming disabled"
            );
        }
        on
    })
}

/// Whether budget-refused committed fallbacks spill into `CUSTOM(L0)` non-local RAM on discrete
/// GPUs (`UCL_LOCAL_BUDGET_L0_FALLBACK`, default `true`).
pub(super) fn l0_fallback_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_L0_FALLBACK_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = std::env::var("UCL_LOCAL_BUDGET_L0_FALLBACK").ok();
        let on = parse_l0_fallback_enabled(raw.as_deref());
        if !on {
            crate::xlog_info!(
                "D3D12.X: UCL_LOCAL_BUDGET_L0_FALLBACK=0 - budget-refused fallbacks stay on DEFAULT heap"
            );
        }
        on
    })
}

static UMA_CACHE: OnceLock<Mutex<std::collections::HashMap<(u32, i32), bool>>> = OnceLock::new();

unsafe fn device_is_uma(dev: &ID3D12Device) -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_DEVICE_UMA_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    let luid = dev.GetAdapterLuid();
    let key = (luid.LowPart, luid.HighPart);
    let cache = UMA_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    if let Some(&uma) = cache.lock().unwrap().get(&key) {
        return uma;
    }
    let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    let is_uma = dev
        .CheckFeatureSupport(
            D3D12_FEATURE_ARCHITECTURE,
            (&mut arch as *mut D3D12_FEATURE_DATA_ARCHITECTURE).cast(),
            std::mem::size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>() as u32,
        )
        .is_ok()
        && arch.UMA.as_bool();
    cache.lock().unwrap().insert(key, is_uma);
    is_uma
}

/// Heap properties for a committed resource fallback, returning `(props, used_l0, total_over)`:
/// - Hot resources (buffers, RT/DS/UAV) ALWAYS stay on `DEFAULT` (`used_l0 = false`); callers
///   reclaim first when `budget_refused` is true.
/// - Cold sampled textures (`!is_buffer && no RT/DS/UAV`) spill to `CUSTOM(NOT_AVAILABLE, L0)`
///   on discrete GPUs when `budget_refused` is true, `UCL_LOCAL_BUDGET_L0_FALLBACK` is enabled,
///   `local + non_local + alloc_bytes` fits under the OS total residency ceiling, live `CUSTOM(L0)`
///   bytes fit within `effective_soft_l0_cap_bytes`, and host physical-RAM / commit floors hold.
/// - When `total_over` is `true`, either the combined OS `local + non_local` ceiling is full or an
///   L0 cap/RAM safety guard withheld L0, so callers reclaim cold pools / `view-at` textures first
///   before falling back.
pub(in crate::hle::d3d12x) unsafe fn fallback_heap_properties(
    dev: &ID3D12Device,
    budget_refused: bool,
    is_buffer: bool,
    flags: D3D12_RESOURCE_FLAGS,
    alloc_bytes: u64,
) -> (D3D12_HEAP_PROPERTIES, bool, bool) {
    remember_device(dev);
    let config = configured_config();
    let active = config.is_active();
    let l0_on = l0_fallback_enabled();
    if !active || !budget_refused {
        return (default_heap_properties(), false, false);
    }
    let now = Instant::now();
    let cached_state = {
        let tracker = TRACKER.lock().unwrap();
        match tracker.cached {
            Some(c) if now.saturating_duration_since(c.at) < CACHE_TTL => Some((
                c.sample,
                total_residency_fits(c.sample, tracker.in_flight_bytes, alloc_bytes, config),
                tracker.live_l0_bytes,
            )),
            _ => None,
        }
    };
    let (sample_opt, total_fits, live_l0) = match cached_state {
        Some((s, fits, l0)) => (Some(s), fits, l0),
        None => match query_memory_sample(dev) {
            Some(sample) => {
                let tracker = TRACKER.lock().unwrap();
                let fits = total_residency_fits(sample, tracker.in_flight_bytes, alloc_bytes, config);
                (Some(sample), fits, tracker.live_l0_bytes)
            }
            None => {
                let l0 = TRACKER.lock().unwrap().live_l0_bytes;
                (None, true, l0)
            }
        },
    };
    if !l0_on || !is_cold_l0_eligible(is_buffer, flags) {
        return (default_heap_properties(), false, !total_fits);
    }
    let soft_cap = soft_l0_cap_bytes();
    let burst = soft_l0_burst_bytes();
    let phys_floor = soft_l0_host_floor_bytes();
    let commit_floor = soft_l0_commit_floor_bytes();
    let host_mem = if phys_floor.is_some() || commit_floor.is_some() {
        cached_host_memory_avail(now)
    } else {
        None
    };
    let host_spill_ok = burst > 0 && l0_spill_host_headroom_ok();
    let effective_cap = match sample_opt {
        Some(sample) => effective_soft_l0_cap_bytes_with_burst(
            sample,
            alloc_bytes,
            soft_cap,
            burst,
            host_mem,
            phys_floor,
            commit_floor,
            host_spill_ok,
        ),
        None => soft_cap,
    };
    let cap_ok = soft_l0_cap_allows(live_l0, alloc_bytes, effective_cap);
    let withhold = if !cap_ok {
        Some(L0WithholdReason::Cap)
    } else {
        host_memory_withhold_reason(host_mem, alloc_bytes, phys_floor, commit_floor)
    };
    let l0_guards_ok = withhold.is_none();
    let is_uma = device_is_uma(dev);
    if should_use_l0_fallback(
        active,
        budget_refused,
        l0_on,
        is_uma,
        is_buffer,
        flags,
        total_fits && l0_guards_ok,
    ) {
        (l0_heap_properties(), true, false)
    } else {
        if !is_uma && total_fits {
            if let Some(reason) = withhold {
                note_l0_withheld(reason);
            }
        }
        (default_heap_properties(), false, !total_fits || !l0_guards_ok)
    }
}

/// Lock-free read of the current hard over-budget pressure level.
#[inline]
pub(in crate::hle::d3d12x) fn hard_pressure_level() -> HardPressureLevel {
    if !hard_reclaim_enabled() {
        return HardPressureLevel::None;
    }
    #[cfg(test)]
    if let Some(ov) = TEST_HARD_PRESSURE_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    HardPressureLevel::from_u8(HARD_PRESSURE_LEVEL.load(Ordering::Acquire))
}

/// Lock-free check for subsystems (`before_execute`, `sparse`, `view_at`, upload/scratch pools)
/// asking whether hard over-budget VRAM reclaim thresholds are currently active.
#[inline]
pub(in crate::hle::d3d12x) fn hard_reclaim_active() -> bool {
    hard_pressure_level().is_active()
}

/// Host commit-left threshold below which non-local `UPLOAD` staging caches trim aggressively
/// even if DXGI `local + non_local` has not yet reached the combined OS residency wall.
pub(super) const HARD_COMMIT_LOW_BYTES: u64 = 2048 << 20;

/// Host available physical RAM threshold below which idle non-local caches (such as texture
/// upload staging and the sparse readback staging pool) are trimmed/drained even when combined
/// DXGI residency is still below the OS wall. Aligned with `HOST_RAM_STAGING_KEEP_FLOOR` (256 MiB).
pub(super) const HOST_PHYS_LOW_BYTES: u64 = 256 << 20;

/// Lock-free (250 ms cached) check whether available host physical RAM has dropped below
/// `HOST_PHYS_LOW_BYTES` (256 MiB).
#[inline]
pub(crate) fn host_phys_low() -> bool {
    cached_host_memory_avail(Instant::now())
        .is_some_and(|m| m.avail_phys < HOST_PHYS_LOW_BYTES)
}

/// Lock-free (cached) available physical host RAM in bytes, if queryable.
#[inline]
pub(in crate::hle::d3d12x) fn cached_host_avail_phys() -> Option<u64> {
    cached_host_memory_avail(Instant::now()).map(|m| m.avail_phys)
}

/// Lock-free check for non-local system-RAM caches (such as `D3D12_HEAP_TYPE_UPLOAD` texture
/// staging buffers and their command allocators/lists) that live outside local VRAM: only trim
/// them aggressively when combined OS residency (`local + non_local`) approaches the OS ceiling
/// OR host available commit drops below `HARD_COMMIT_LOW_BYTES`, never merely because local VRAM
/// exceeded its budget while gigabytes of non-local RAM and commit are free.
#[inline]
pub(crate) fn hard_total_pressure_active() -> bool {
    if matches!(
        hard_pressure_level(),
        HardPressureLevel::TotalNearOsBudget | HardPressureLevel::Both
    ) {
        return true;
    }
    hard_reclaim_enabled()
        && cached_host_memory_avail(Instant::now())
            .is_some_and(|m| m.avail_commit < HARD_COMMIT_LOW_BYTES)
}

/// Lock-free check whether the DXGI non-local segment headroom has dropped below
/// `NON_LOCAL_STAGING_KEEP_HEADROOM` (512 MiB) while hard reclaim is enabled.
#[inline]
pub(crate) fn non_local_headroom_low() -> bool {
    if !hard_reclaim_enabled() {
        return false;
    }
    #[cfg(test)]
    if TEST_HARD_PRESSURE_OVERRIDE.with(|c| c.get()).is_some() {
        return false;
    }
    NON_LOCAL_LOW_HEADROOM.load(Ordering::Acquire)
}

/// Pure check whether `sample.local_usage` strictly exceeds the configured effective local
/// ceiling (`UCL_LOCAL_BUDGET` / `UCL_LOCAL_BUDGET=auto`), even before crossing OS `local.Budget`.
pub(super) fn evaluate_local_over_budget(sample: MemorySample, config: BudgetConfig) -> bool {
    effective_local_ceiling(sample, config).is_some_and(|ceiling| sample.local_usage > ceiling)
}

/// Lock-free check whether adapter local usage currently exceeds the configured effective
/// `UCL_LOCAL_BUDGET` ceiling so periodic reclaim drops spare pool heaps (`keep_spare = 0`) and
/// expires idle pages gently BEFORE crossing OS `local.Budget` where Windows WDDM starts paging.
#[inline]
pub(in crate::hle::d3d12x) fn local_over_budget_active() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_LOCAL_OVER_BUDGET_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    LOCAL_OVER_BUDGET.load(Ordering::Acquire)
}

// Optional adaptive mip-pressure mode for discrete PC adapters (`UCL_ADAPTIVE_MIP_PRESSURE=1`).
// Only fresh observations above the OS budget count, never an application's lower soft ceiling.
#[derive(Default)]
struct SustainedOverrun {
    since: Option<Instant>,
    last: Option<Instant>,
}

impl SustainedOverrun {
    fn sample(&mut self, now: Instant, over: bool) -> bool {
        if !over || self.last.is_none_or(|t| now.saturating_duration_since(t) > Duration::from_secs(5)) {
            self.since = None;
        }
        self.last = Some(now);
        over && now.saturating_duration_since(*self.since.get_or_insert(now)) >= Duration::from_secs(4)
    }
}

static EXTRA_MIP_UNTIL: AtomicU64 = AtomicU64::new(0);

fn overrun_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

pub(super) fn extra_mip_pressure() -> bool {
    let until = EXTRA_MIP_UNTIL.load(Ordering::Relaxed);
    until != 0 && overrun_ms() < until && hard_reclaim_active()
}

fn track_local_overrun(sample: MemorySample, level: HardPressureLevel) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var("UCL_ADAPTIVE_MIP_PRESSURE").is_ok_and(|s| s.trim() == "1")) {
        return;
    }
    static STATE: Mutex<SustainedOverrun> = Mutex::new(SustainedOverrun { since: None, last: None });
    let is_ps5 = crate::util::under_wine() && super::adapter_is_ps5(&super::super::real::adapter_name());
    let over = !is_ps5 && sample.non_local_os_budget != 0
        && matches!(level, HardPressureLevel::LocalOverOsBudget | HardPressureLevel::Both);
    let mut state = STATE.lock().unwrap();
    let active = state.sample(Instant::now(), over);
    let now = overrun_ms();
    let until = if active { now + 5000 } else { 0 };
    let changed = (EXTRA_MIP_UNTIL.swap(until, Ordering::Relaxed) > now) != active;
    drop(state);
    if changed {
        crate::xlog_info!(
            "D3D12.X: PT12 sustained local VRAM pressure={active} used_mib={} budget_mib={}",
            sample.local_usage >> 20,
            sample.local_os_budget >> 20,
        );
    }
}

/// Pure check whether local VRAM is under proactive pressure: either `sample.local_usage` exceeds
/// `sample.local_os_budget - local_pressure_margin_bytes_for(sample.local_os_budget)` (`512 MiB`
/// below OS budget on `<= 6 GiB` GPUs, `256 MiB` otherwise) OR
/// `evaluate_local_over_budget(sample, config)` holds.
pub(super) fn evaluate_local_pressure(sample: MemorySample, config: BudgetConfig) -> bool {
    let margin = local_pressure_margin_bytes_for(sample.local_os_budget);
    let near_os_local = sample.local_os_budget > 0
        && sample.local_usage > sample.local_os_budget.saturating_sub(margin);
    near_os_local || evaluate_local_over_budget(sample, config)
}

/// Pure check whether local VRAM entered the severe compaction band (`sample.local_usage >
/// sample.local_os_budget - PROACTIVE_COMPACT_MARGIN_BYTES`, i.e., `128 MiB` below OS budget).
pub(super) fn evaluate_severe_local_pressure(sample: MemorySample) -> bool {
    sample.local_os_budget > 0
        && sample.local_usage
            > sample.local_os_budget.saturating_sub(PROACTIVE_COMPACT_MARGIN_BYTES)
}

/// Lock-free check whether proactive local VRAM pressure is active (`local > os_budget - 256 MiB`,
/// `local_over_budget_active()`, or `hard_reclaim_active()`).
#[inline]
pub(in crate::hle::d3d12x) fn local_pressure_active() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_LOCAL_PRESSURE_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    LOCAL_PRESSURE.load(Ordering::Acquire)
        || local_over_budget_active()
        || hard_reclaim_active()
}

/// Update the lock-free hard-pressure state from a fresh DXGI `MemorySample`.
pub(super) fn update_hard_pressure(sample: MemorySample, config: BudgetConfig) -> HardPressureLevel {
    let prev = HardPressureLevel::from_u8(HARD_PRESSURE_LEVEL.load(Ordering::Acquire));
    let prev_total = matches!(prev, HardPressureLevel::TotalNearOsBudget | HardPressureLevel::Both);
    let level = evaluate_hard_pressure_with_hysteresis(sample, config, hard_reclaim_enabled(), prev_total);
    HARD_PRESSURE_LEVEL.store(level as u8, Ordering::Release);
    track_local_overrun(sample, level);
    LOCAL_OVER_BUDGET.store(evaluate_local_over_budget(sample, config), Ordering::Release);
    LOCAL_PRESSURE.store(evaluate_local_pressure(sample, config), Ordering::Release);
    LAST_LOCAL_USAGE_BYTES.store(sample.local_usage, Ordering::Release);
    let non_local_low = sample.non_local_os_budget > 0
        && sample.non_local_os_budget.saturating_sub(sample.non_local_usage)
            < super::NON_LOCAL_STAGING_KEEP_HEADROOM;
    NON_LOCAL_LOW_HEADROOM.store(non_local_low, Ordering::Release);
    if level.is_active() && !HARD_LOGGED_ACTIVE.swap(true, Ordering::AcqRel) {
        crate::xlog_info!(
            "D3D12.X: hard VRAM reclaim tier engaged ({}; local {} / {} MB, non-local {} / {} MB, total {} / {} MB)",
            level.label(),
            sample.local_usage >> 20,
            sample.local_os_budget >> 20,
            sample.non_local_usage >> 20,
            sample.non_local_os_budget >> 20,
            sample.total_usage() >> 20,
            sample.total_os_budget() >> 20,
        );
    }
    level
}

#[cfg(test)]
thread_local! {
    static TEST_OBSERVE_ALLOC_TRIM_HOOK: std::cell::RefCell<Option<Box<dyn FnMut(bool)>>> =
        const { std::cell::RefCell::new(None) };
    static TEST_OBSERVE_HOST_STAGING_DRAIN_HOOK: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) struct TestObserveAllocTrimGuard;

#[cfg(test)]
impl Drop for TestObserveAllocTrimGuard {
    fn drop(&mut self) {
        TEST_OBSERVE_ALLOC_TRIM_HOOK.with(|h| *h.borrow_mut() = None);
    }
}

#[cfg(test)]
pub(super) fn set_test_observe_alloc_trim_hook(
    hook: impl FnMut(bool) + 'static,
) -> TestObserveAllocTrimGuard {
    TEST_OBSERVE_ALLOC_TRIM_HOOK.with(|h| *h.borrow_mut() = Some(Box::new(hook)));
    TestObserveAllocTrimGuard
}

#[cfg(test)]
pub(super) struct TestObserveHostStagingDrainGuard;

#[cfg(test)]
impl Drop for TestObserveHostStagingDrainGuard {
    fn drop(&mut self) {
        TEST_OBSERVE_HOST_STAGING_DRAIN_HOOK.with(|h| *h.borrow_mut() = None);
    }
}

#[cfg(test)]
pub(super) fn set_test_observe_host_staging_drain_hook(
    hook: impl FnMut() + 'static,
) -> TestObserveHostStagingDrainGuard {
    TEST_OBSERVE_HOST_STAGING_DRAIN_HOOK.with(|h| *h.borrow_mut() = Some(Box::new(hook)));
    TestObserveHostStagingDrainGuard
}

/// Trim/drain idle host-RAM upload/staging/readback pools from the 2 s background sampler thread
/// whenever available physical host RAM drops below `HOST_PHYS_LOW_BYTES` (256 MiB):
/// - `< HOST_RAM_CRITICAL_BYTES` (128 MiB): drain all idle upload staging & GPU uploaders;
/// - `< HOST_PHYS_LOW_BYTES` (256 MiB): trim idle upload staging down to 32 MiB and drain readback pool.
fn maybe_drain_host_staging_from_observe() {
    let Some(avail_phys) = cached_host_avail_phys() else {
        return;
    };
    if avail_phys >= HOST_PHYS_LOW_BYTES {
        return;
    }
    #[cfg(test)]
    {
        TEST_OBSERVE_HOST_STAGING_DRAIN_HOOK.with(|h| {
            if let Some(f) = h.borrow_mut().as_mut() {
                f();
            }
        });
    }
    #[cfg(not(test))]
    {
        let upload_freed = if avail_phys < super::HOST_RAM_CRITICAL_BYTES {
            super::super::texture_upload::drain_free()
                .saturating_add(crate::gpu::texture::drain_uploaders())
        } else {
            super::super::texture_upload::trim_free_to(32 << 20)
        };
        let rb_freed = super::super::sparse::drain_rb_pool() as u64;
        let total = upload_freed.saturating_add(rb_freed);
        if total > 0 {
            record_hard_reclaim(false, 0, 0, 0, 0, total);
        }
    }
}

/// Run periodic non-backoff `alloc_pool::trim_idle_aside` from `observe_segments` (the 2 s
/// background sampler thread, never on title/render threads and strictly outside `TRACKER`).
/// In unit tests, dispatches to a thread-local hook so parallel `alloc_pool` tests that inject
/// synthetic non-COM pointers into global `alloc_pool::STATE` cannot be raced by unrelated
/// `local_budget` tests.
fn maybe_trim_alloc_pool_from_observe(hard: bool) {
    #[cfg(test)]
    {
        TEST_OBSERVE_ALLOC_TRIM_HOOK.with(|h| {
            if let Some(f) = h.borrow_mut().as_mut() {
                f(hard);
            }
        });
    }
    #[cfg(not(test))]
    unsafe {
        let _ = super::super::alloc_pool::trim_idle_aside(hard);
    }
}

/// Feed a periodic DXGI segment observation (called only from `host.rs`'s 2 s background sampler
/// thread, never from the present path) into both the lock-free hard-pressure state and
/// `TRACKER.cached`, waking `ucl-local-reclaim` asynchronously (strictly respecting
/// `RECLAIM_COOLDOWN` and never blocking on `TRACKER` via `try_lock`) when usage exceeds an active
/// residency ceiling or OS hard-pressure threshold.
pub fn observe_segments(live_local: Option<Segment>, live_non_local: Option<Segment>) -> bool {
    let _ = super::super::memory_report::va_sweep::maybe_run_growth_sweep(
        live_local,
        live_non_local,
    );
    let Some(local) = live_local else {
        let active = hard_reclaim_active();
        maybe_trim_alloc_pool_from_observe(active);
        maybe_drain_host_staging_from_observe();
        return active;
    };
    let sample = MemorySample {
        local_usage: local.usage,
        local_os_budget: local.budget,
        non_local_usage: live_non_local.map_or(0, |s| s.usage),
        non_local_os_budget: live_non_local.map_or(0, |s| s.budget),
    };
    let config = configured_config();
    let level = update_hard_pressure(sample, config);
    // Drain aged idle put-aside PC command allocators steadily from this 2 s background sampler
    // thread without gating on `os_trim_backoff` or `reclaim_backoff`.
    let hard_alloc_trim = level.is_active() || evaluate_local_pressure(sample, config);
    maybe_trim_alloc_pool_from_observe(hard_alloc_trim);
    maybe_drain_host_staging_from_observe();
    // Proactively trim idle, unnamed, fence-retired `view-at` textures once local VRAM approaches
    // soft budget or `live_l0_bytes` nears `soft_l0_cap` so dead `no descriptor` textures release
    // BEFORE hitting `local_budget` / `os_budget` and triggering WDDM paging or L0 cap starvation.
    if hard_reclaim_enabled() && super::super::real::view_at_release_active() {
        let trim = evaluate_proactive_view_at_trim(
            sample,
            config,
            level,
            live_l0_bytes(),
            soft_l0_cap_bytes(),
            soft_l0_margin_bytes_for(sample.local_os_budget),
        );
        let (swept, bytes) = match trim {
            ProactiveViewAtTrim::None => (0, 0),
            ProactiveViewAtTrim::SoftApproach => {
                super::super::real::sweep_view_at_under_pressure_bounded(
                    PROACTIVE_VIEW_AT_SOFT_IDLE,
                    512,
                    false,
                    Some(Instant::now() + Duration::from_millis(15)),
                )
            }
            ProactiveViewAtTrim::OverBudget => {
                super::super::real::sweep_view_at_under_pressure_bounded(
                    PROACTIVE_VIEW_AT_OVER_IDLE,
                    super::super::real::VIEW_AT_HARD_SWEEP_BATCH,
                    true,
                    Some(Instant::now() + Duration::from_millis(20)),
                )
            }
        };
        if swept > 0 {
            unsafe {
                super::super::late_release::flush_wait_bounded(
                    Duration::ZERO,
                    Instant::now() + Duration::from_millis(5),
                );
            }
            if matches!(trim, ProactiveViewAtTrim::OverBudget) {
                record_hard_reclaim(false, 0, swept as u64, bytes, 0, 0);
            }
        }
    }
    let dev = observe_device();
    let now = Instant::now();
    let wake = match TRACKER.try_lock() {
        Ok(mut tracker) => {
            tracker.observe_sample_and_check(now, sample, config, level, dev.is_none())
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            e.into_inner().observe_sample_and_check(now, sample, config, level, dev.is_none())
        }
        Err(std::sync::TryLockError::WouldBlock) => {
            if !level.is_active()
                && !evaluate_local_pressure(sample, config)
                && check_ceilings(sample, 0, config).is_none()
            {
                OS_TRIM_BACKOFF_RESET_EPOCH.fetch_add(1, Ordering::AcqRel);
                BACKOFF_RESET_EPOCH.fetch_add(1, Ordering::AcqRel);
            }
            None
        }
    };
    if let (Some(dev), Some((reason, wake_config))) = (dev.as_ref(), wake) {
        signal_reclaim_worker(dev, sample, 1, wake_config, Some(reason));
    } else if let Some(dev) = dev.as_ref() {
        if cached_host_avail_phys().is_some_and(|p| p < super::HOST_RAM_EMERGENCY_BYTES) {
            request_async_reclaim(dev, 1, true);
        }
    }
    level.is_active()
}

/// Record lock-free telemetry for one hard-tier reclaim or trim pass.
pub(in crate::hle::d3d12x) fn record_hard_reclaim(
    count_trigger: bool,
    pool_arena_bytes: u64,
    view_at_count: u64,
    view_at_bytes: u64,
    sparse_bytes: u64,
    staging_bytes: u64,
) {
    if count_trigger {
        HARD_RECLAIM_TRIGGERS.fetch_add(1, Ordering::Relaxed);
    }
    if pool_arena_bytes > 0 {
        HARD_POOL_ARENA_BYTES.fetch_add(pool_arena_bytes, Ordering::Relaxed);
    }
    if view_at_count > 0 {
        HARD_VIEW_AT_COUNT.fetch_add(view_at_count, Ordering::Relaxed);
    }
    if view_at_bytes > 0 {
        HARD_VIEW_AT_BYTES.fetch_add(view_at_bytes, Ordering::Relaxed);
    }
    if sparse_bytes > 0 {
        HARD_SPARSE_BYTES.fetch_add(sparse_bytes, Ordering::Relaxed);
    }
    if staging_bytes > 0 {
        HARD_STAGING_BYTES.fetch_add(staging_bytes, Ordering::Relaxed);
    }
}

pub(in crate::hle::d3d12x) fn hard_reclaim_snapshot() -> HardReclaimSnapshot {
    HardReclaimSnapshot {
        triggers: HARD_RECLAIM_TRIGGERS.load(Ordering::Relaxed),
        pool_arena_heaps_bytes: HARD_POOL_ARENA_BYTES.load(Ordering::Relaxed),
        view_at_count: HARD_VIEW_AT_COUNT.load(Ordering::Relaxed),
        view_at_bytes: HARD_VIEW_AT_BYTES.load(Ordering::Relaxed),
        sparse_bytes: HARD_SPARSE_BYTES.load(Ordering::Relaxed),
        staging_bytes: HARD_STAGING_BYTES.load(Ordering::Relaxed),
    }
}

/// Pure formatter for the periodic hard-reclaim telemetry line (`None` when disabled or never
/// activated/used so healthy runs stay quiet).
pub(super) fn format_hard_reclaim_status_line(
    level: HardPressureLevel,
    snap: HardReclaimSnapshot,
    enabled: bool,
) -> Option<String> {
    if !enabled {
        return None;
    }
    if !level.is_active()
        && snap.triggers == 0
        && snap.total_reclaimed_bytes() == 0
        && snap.view_at_count == 0
    {
        return None;
    }
    Some(format!(
        "hard VRAM reclaim ({}): triggers {}, pool/arena heaps {} MB, view-at {} ({} MB), sparse {} MB, staging/transient {} MB",
        level.label(),
        snap.triggers,
        snap.pool_arena_heaps_bytes >> 20,
        snap.view_at_count,
        snap.view_at_bytes >> 20,
        snap.sparse_bytes >> 20,
        snap.staging_bytes >> 20,
    ))
}

/// Periodic 2-second status line for the hard over-budget VRAM reclaim tier.
pub fn hard_reclaim_status_line() -> Option<String> {
    format_hard_reclaim_status_line(
        hard_pressure_level(),
        hard_reclaim_snapshot(),
        hard_reclaim_enabled(),
    )
}

/// Whether `UCL_LOCAL_BUDGET` or `UCL_RESIDENCY_HEADROOM_MB` is active.
pub fn enabled() -> bool {
    configured_config().is_active()
}

/// Whether any residency budget is active anywhere in the process (in tests, also true across
/// spawned threads while another test thread holds an active `TestBudgetGuard`).
pub(in crate::hle::d3d12x) fn any_active() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_BUDGET_OVERRIDE.with(|c| c.get()) {
        return ov.is_active();
    }
    #[cfg(test)]
    if TEST_BUDGET_ACTIVE_COUNT.load(Ordering::Acquire) > 0 {
        return true;
    }
    configured_config().is_active()
}

/// Pure single-ceiling decision: true when adding `alloc_bytes` to `usage_bytes` exceeds
/// `budget_bytes`. A zero budget disables capping.
pub(super) fn exceeds_budget(usage_bytes: u64, alloc_bytes: u64, budget_bytes: u64) -> bool {
    budget_bytes > 0 && usage_bytes.saturating_add(alloc_bytes) > budget_bytes
}

/// Which residency ceiling was crossed by a pool-heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum RefusalReason {
    Local {
        local_usage: u64,
        local_budget: u64,
    },
    TotalResidency {
        local_usage: u64,
        non_local_usage: u64,
        total_usage: u64,
        total_os_budget: u64,
        headroom: u64,
        effective_ceiling: u64,
    },
}

impl RefusalReason {
    pub(in crate::hle::d3d12x) fn describe(self, alloc_bytes: u64) -> String {
        match self {
            Self::Local { local_usage, local_budget } => format!(
                "local budget: {} MB + {} MB > {} MB",
                local_usage >> 20,
                alloc_bytes >> 20,
                local_budget >> 20,
            ),
            Self::TotalResidency {
                local_usage,
                non_local_usage,
                total_usage,
                total_os_budget,
                headroom,
                effective_ceiling,
            } => format!(
                "total residency ceiling: {} MB (local {} + non-local {}) + {} MB > {} MB (os budget {} MB - {} MB headroom)",
                total_usage >> 20,
                local_usage >> 20,
                non_local_usage >> 20,
                alloc_bytes >> 20,
                effective_ceiling >> 20,
                total_os_budget >> 20,
                headroom >> 20,
            ),
        }
    }

    fn kind_label(self) -> &'static str {
        match self {
            Self::Local { .. } => "local budget",
            Self::TotalResidency { .. } => "total residency",
        }
    }

    fn ceiling_bytes(self) -> u64 {
        match self {
            Self::Local { local_budget, .. } => local_budget,
            Self::TotalResidency { effective_ceiling, .. } => effective_ceiling,
        }
    }

    fn freed_bytes(self, before: MemorySample, after: MemorySample) -> u64 {
        match self {
            Self::Local { .. } => before.local_usage.saturating_sub(after.local_usage),
            Self::TotalResidency { .. } => before.total_usage().saturating_sub(after.total_usage()),
        }
    }
}

/// Project currently in-flight (pre-reserved, not yet committed) local allocations onto a
/// `MemorySample` so both local and combined total-residency ceiling checks account for them.
fn with_in_flight(mut sample: MemorySample, in_flight_bytes: u64) -> MemorySample {
    sample.local_usage = sample.local_usage.saturating_add(in_flight_bytes);
    sample
}

/// Explicit `UCL_LOCAL_SOFT_L0_MARGIN_MB` override (`None` = unset/default, `Some(None)` = `"0"`,
/// `Some(Some(bytes))` = explicit margin).
fn configured_soft_l0_margin_override() -> Option<Option<u64>> {
    static EXPLICIT: OnceLock<Option<Option<u64>>> = OnceLock::new();
    *EXPLICIT.get_or_init(|| {
        let raw = std::env::var("UCL_LOCAL_SOFT_L0_MARGIN_MB").ok()?;
        let s = raw.trim();
        if s.is_empty() {
            return None;
        }
        match s.parse::<u64>() {
            Ok(0) => Some(None),
            Ok(mb) => mb.checked_mul(1u64 << 20).map(Some),
            Err(_) => None,
        }
    })
}

/// Proactive soft margin below the effective local ceiling where newly materialized cold sampled
/// textures spill to `CUSTOM(L0)` non-local RAM (`UCL_LOCAL_SOFT_L0_MARGIN_MB`; defaults to
/// `256 MiB` on `<= 6 GiB` tight-VRAM GPUs and `192 MiB` otherwise; `"0"` disables).
pub(super) fn soft_l0_margin_bytes_for(local_os_budget: u64) -> Option<u64> {
    #[cfg(test)]
    if let Some(ov) = TEST_SOFT_L0_MARGIN_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    match configured_soft_l0_margin_override() {
        Some(explicit) => explicit,
        None => Some(default_soft_l0_margin_bytes_for(local_os_budget)),
    }
}

/// Minimum available physical host RAM required before L0 spills (`UCL_LOCAL_SOFT_L0_HOST_FLOOR_MB`,
/// default 256 MB; `0` disables).
pub(super) fn soft_l0_host_floor_bytes() -> Option<u64> {
    static FLOOR: OnceLock<Option<u64>> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        let raw = std::env::var("UCL_LOCAL_SOFT_L0_HOST_FLOOR_MB").ok();
        parse_soft_l0_host_floor(raw.as_deref())
    })
}

/// Minimum available system commit required before L0 spills (`UCL_LOCAL_SOFT_L0_COMMIT_FLOOR_MB`,
/// default 4096 MB; `0` disables).
pub(super) fn soft_l0_commit_floor_bytes() -> Option<u64> {
    static FLOOR: OnceLock<Option<u64>> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        let raw = std::env::var("UCL_LOCAL_SOFT_L0_COMMIT_FLOOR_MB").ok();
        parse_soft_l0_commit_floor(raw.as_deref())
    })
}

/// Maximum live bytes of soft-spilled `CUSTOM(L0)` cold sampled textures (`UCL_LOCAL_SOFT_L0_CAP_MB`,
/// default 512 MB; `0` disables; honors any user-configured MiB ceiling without hidden clamping).
pub(super) fn soft_l0_cap_bytes() -> Option<u64> {
    #[cfg(test)]
    if let Some(ov) = TEST_SOFT_L0_CAP_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let raw = std::env::var("UCL_LOCAL_SOFT_L0_CAP_MB").ok();
        parse_soft_l0_cap(raw.as_deref())
    })
}

#[cfg(test)]
pub(super) struct TestSoftL0CapGuard {
    prev: Option<Option<u64>>,
}

#[cfg(test)]
impl Drop for TestSoftL0CapGuard {
    fn drop(&mut self) {
        TEST_SOFT_L0_CAP_OVERRIDE.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(super) fn set_test_soft_l0_cap_bytes(cap: Option<u64>) -> TestSoftL0CapGuard {
    let prev = TEST_SOFT_L0_CAP_OVERRIDE.with(|c| c.replace(Some(cap)));
    TestSoftL0CapGuard { prev }
}

/// Maximum live bytes of dedicated `small_tex` `CUSTOM(L0)` heaps (`UCL_SMALL_TEX_L0_CAP_MB`,
/// default 384 MB; `0` disables).
pub(super) fn small_tex_l0_cap_bytes() -> Option<u64> {
    #[cfg(test)]
    if let Some(ov) = TEST_SMALL_TEX_L0_CAP_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let raw = std::env::var("UCL_SMALL_TEX_L0_CAP_MB").ok();
        parse_small_tex_l0_cap_mb(raw.as_deref())
    })
}

#[cfg(test)]
pub(super) struct TestSmallTexL0CapGuard {
    prev: Option<Option<u64>>,
}

#[cfg(test)]
impl Drop for TestSmallTexL0CapGuard {
    fn drop(&mut self) {
        TEST_SMALL_TEX_L0_CAP_OVERRIDE.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(super) fn set_test_small_tex_l0_cap_bytes(cap: Option<u64>) -> TestSmallTexL0CapGuard {
    let prev = TEST_SMALL_TEX_L0_CAP_OVERRIDE.with(|c| c.replace(Some(cap)));
    TestSmallTexL0CapGuard { prev }
}

/// Return `CUSTOM(L0)` heap properties for a dedicated `small_tex` heap if its separate
/// `UCL_SMALL_TEX_L0_CAP_MB` quota, combined OS residency, UMA exclusion, and host RAM/commit
/// floors all permit allocation.
pub(in crate::hle::d3d12x) unsafe fn small_tex_l0_heap_properties(
    dev: &ID3D12Device,
    flags: D3D12_RESOURCE_FLAGS,
    alloc_bytes: u64,
) -> Option<D3D12_HEAP_PROPERTIES> {
    remember_device(dev);
    let l0_on = l0_fallback_enabled();
    let cap = small_tex_l0_cap_bytes()?;
    if !l0_on || device_is_uma(dev) || !is_cold_l0_eligible(false, flags) {
        return None;
    }
    let config = configured_config();
    let now = Instant::now();
    let cached_state = {
        let tracker = TRACKER.lock().unwrap();
        match tracker.cached {
            Some(c) if now.saturating_duration_since(c.at) < CACHE_TTL => Some((
                total_residency_fits(c.sample, tracker.in_flight_bytes, alloc_bytes, config),
                tracker.small_tex_live_l0_bytes,
            )),
            _ => None,
        }
    };
    let (total_fits, small_live_l0) = match cached_state {
        Some(pair) => pair,
        None => match query_memory_sample(dev) {
            Some(sample) => {
                let tracker = TRACKER.lock().unwrap();
                let fits = total_residency_fits(sample, tracker.in_flight_bytes, alloc_bytes, config);
                (fits, tracker.small_tex_live_l0_bytes)
            }
            None => {
                let l0 = TRACKER.lock().unwrap().small_tex_live_l0_bytes;
                (true, l0)
            }
        },
    };
    let phys_floor = soft_l0_host_floor_bytes();
    let commit_floor = soft_l0_commit_floor_bytes();
    let host_mem = if phys_floor.is_some() || commit_floor.is_some() {
        cached_host_memory_avail(now)
    } else {
        None
    };
    if should_allow_small_tex_l0_heap(
        l0_on,
        false,
        flags,
        small_live_l0,
        alloc_bytes,
        Some(cap),
        total_fits,
        host_mem,
        phys_floor,
        commit_floor,
    ) {
        Some(l0_heap_properties())
    } else {
        None
    }
}

/// Maximum live bytes of dedicated sparse `CUSTOM(L0)` mirror heaps (`UCL_SPARSE_L0_MIRROR_CAP_MB`,
/// default 512 MB; `0` disables).
pub(super) fn sparse_l0_mirror_cap_bytes() -> Option<u64> {
    #[cfg(test)]
    if let Some(ov) = TEST_SPARSE_L0_MIRROR_CAP_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let raw = std::env::var("UCL_SPARSE_L0_MIRROR_CAP_MB").ok();
        parse_sparse_l0_mirror_cap_mb(raw.as_deref())
    })
}

#[cfg(test)]
pub(super) struct TestSparseL0MirrorCapGuard {
    prev: Option<Option<u64>>,
}

#[cfg(test)]
impl Drop for TestSparseL0MirrorCapGuard {
    fn drop(&mut self) {
        TEST_SPARSE_L0_MIRROR_CAP_OVERRIDE.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(super) fn set_test_sparse_l0_mirror_cap_bytes(cap: Option<u64>) -> TestSparseL0MirrorCapGuard {
    let prev = TEST_SPARSE_L0_MIRROR_CAP_OVERRIDE.with(|c| c.replace(Some(cap)));
    TestSparseL0MirrorCapGuard { prev }
}

/// Return `CUSTOM(L0)` heap properties for a dedicated sparse mirror pool heap if its separate
/// `UCL_SPARSE_L0_MIRROR_CAP_MB` quota, combined OS residency, UMA exclusion, and host RAM/commit
/// floors all permit allocation.
pub(in crate::hle::d3d12x) unsafe fn sparse_l0_heap_properties(
    dev: &ID3D12Device,
    alloc_bytes: u64,
) -> Option<D3D12_HEAP_PROPERTIES> {
    remember_device(dev);
    let l0_on = l0_fallback_enabled();
    let cap = sparse_l0_mirror_cap_bytes()?;
    if !l0_on || device_is_uma(dev) {
        return None;
    }
    let config = configured_config();
    let now = Instant::now();
    let cached_state = {
        let tracker = TRACKER.lock().unwrap();
        match tracker.cached {
            Some(c) if now.saturating_duration_since(c.at) < CACHE_TTL => Some((
                total_residency_fits(c.sample, tracker.in_flight_bytes, alloc_bytes, config),
                tracker.sparse_live_l0_bytes,
            )),
            _ => None,
        }
    };
    let (total_fits, sparse_live_l0) = match cached_state {
        Some((fits, l0)) => (Some(fits), l0),
        None => match query_memory_sample(dev) {
            Some(sample) => {
                let tracker = TRACKER.lock().unwrap();
                let fits = total_residency_fits(sample, tracker.in_flight_bytes, alloc_bytes, config);
                (Some(fits), tracker.sparse_live_l0_bytes)
            }
            // Fail closed when neither cached nor refreshed DXGI sample is available:
            // defer allocating a proactive sparse L0 heap and fall back to the standard path.
            None => return None,
        },
    };
    let phys_floor = soft_l0_host_floor_bytes();
    let commit_floor = soft_l0_commit_floor_bytes();
    let host_mem = if phys_floor.is_some() || commit_floor.is_some() {
        cached_host_memory_avail(now)
    } else {
        None
    };
    if should_allow_sparse_l0_heap(
        l0_on,
        false,
        sparse_live_l0,
        alloc_bytes,
        Some(cap),
        total_fits,
        host_mem,
        phys_floor,
        commit_floor,
    ) {
        Some(l0_heap_properties())
    } else {
        None
    }
}

/// Lock-free cached DXGI local VRAM usage from the latest `update_hard_pressure` sample.
#[inline]
pub(in crate::hle::d3d12x) fn cached_local_usage_bytes() -> Option<u64> {
    let v = LAST_LOCAL_USAGE_BYTES.load(Ordering::Acquire);
    (v > 0).then_some(v)
}

/// Dynamic burst ceiling above `soft_l0_cap_bytes()` under active local VRAM overflow
/// (`UCL_LOCAL_SOFT_L0_BURST_MB`, default `0`, opt-in e.g. `256` MiB).
pub(super) fn soft_l0_burst_bytes() -> u64 {
    #[cfg(test)]
    if let Some(ov) = TEST_SOFT_L0_BURST_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static BURST: OnceLock<u64> = OnceLock::new();
    *BURST.get_or_init(|| {
        let raw = std::env::var("UCL_LOCAL_SOFT_L0_BURST_MB").ok();
        parse_soft_l0_burst(raw.as_deref())
    })
}

#[cfg(test)]
pub(super) struct TestSoftL0BurstGuard {
    prev: Option<u64>,
}

#[cfg(test)]
impl Drop for TestSoftL0BurstGuard {
    fn drop(&mut self) {
        TEST_SOFT_L0_BURST_OVERRIDE.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(super) fn set_test_soft_l0_burst_bytes(bytes: u64) -> TestSoftL0BurstGuard {
    let prev = TEST_SOFT_L0_BURST_OVERRIDE.with(|c| c.replace(Some(bytes)));
    TestSoftL0BurstGuard { prev }
}

fn query_host_memory_avail() -> Option<HostMemoryAvail> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.ullAvailPhys > 0).then_some(HostMemoryAvail {
        avail_phys: m.ullAvailPhys,
        avail_commit: m.ullAvailPageFile,
    })
}

fn cached_host_memory_avail(now: Instant) -> Option<HostMemoryAvail> {
    #[cfg(test)]
    if let Some(ov) = TEST_HOST_MEM_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    if let Some((at, mem)) = TRACKER.lock().unwrap().cached_host_mem {
        if now.saturating_duration_since(at) < HOST_RAM_CACHE_TTL {
            return Some(mem);
        }
    }
    let mem = query_host_memory_avail();
    if let Some(m) = mem {
        TRACKER.lock().unwrap().cached_host_mem = Some((now, m));
    }
    mem
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestHostMemGuard {
    prev: Option<Option<HostMemoryAvail>>,
}

#[cfg(test)]
impl Drop for TestHostMemGuard {
    fn drop(&mut self) {
        TEST_HOST_MEM_OVERRIDE.with(|c| c.set(self.prev));
    }
}

/// Override cached `GlobalMemoryStatusEx` host memory snapshot on the current test thread; restored on drop.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_host_memory_avail(mem: Option<HostMemoryAvail>) -> TestHostMemGuard {
    let prev = TEST_HOST_MEM_OVERRIDE.with(|c| c.replace(Some(mem)));
    TestHostMemGuard { prev }
}

/// Whether a newly materialized cold sampled texture should proactively spill to `CUSTOM(L0)`
/// non-local RAM before local VRAM hits the hard ceiling and causes pool refusals.
pub(in crate::hle::d3d12x) unsafe fn prefer_soft_l0_for_cold_texture_with_proactive(
    dev: &ID3D12Device,
    flags: D3D12_RESOURCE_FLAGS,
    alloc_bytes: u64,
    force_proactive: bool,
) -> bool {
    let config = configured_config();
    if !config.is_active() || !l0_fallback_enabled() || !is_cold_l0_eligible(false, flags) {
        return false;
    }
    if !force_proactive && configured_soft_l0_margin_override() == Some(None) {
        #[cfg(not(test))]
        return false;
        #[cfg(test)]
        if TEST_SOFT_L0_MARGIN_OVERRIDE.with(|c| c.get()).is_none() {
            return false;
        }
    }
    if device_is_uma(dev) {
        return false;
    }
    let now = Instant::now();
    let cached_state = {
        let tracker = TRACKER.lock().unwrap();
        match tracker.cached {
            Some(c) if now.saturating_duration_since(c.at) < CACHE_TTL => {
                Some((c.sample, tracker.in_flight_bytes, tracker.live_l0_bytes))
            }
            _ => None,
        }
    };
    let (sample, in_flight, live_l0) = match cached_state {
        Some(triple) => triple,
        None => match query_memory_sample(dev) {
            Some(s) => {
                update_hard_pressure(s, config);
                let mut tracker = TRACKER.lock().unwrap();
                tracker.cached = Some(CachedSample { sample: s, at: now, estimated: false });
                (s, tracker.in_flight_bytes, tracker.live_l0_bytes)
            }
            None => return false,
        },
    };
    let soft_cap = soft_l0_cap_bytes();
    let soft_burst = soft_l0_burst_bytes();
    let host_floor = soft_l0_host_floor_bytes();
    let commit_floor = soft_l0_commit_floor_bytes();
    let host_mem = if host_floor.is_some() || commit_floor.is_some() {
        cached_host_memory_avail(now)
    } else {
        None
    };
    if force_proactive {
        let host_spill_ok = l0_spill_host_headroom_ok();
        if !host_spill_ok || !total_residency_fits(sample, in_flight, alloc_bytes, config) {
            return false;
        }
        let effective_cap = effective_soft_l0_cap_bytes_with_burst(
            sample,
            alloc_bytes,
            soft_cap,
            soft_burst,
            host_mem,
            host_floor,
            commit_floor,
            host_spill_ok,
        );
        if !soft_l0_cap_allows(live_l0, alloc_bytes, effective_cap) {
            note_l0_withheld(L0WithholdReason::Cap);
            return false;
        }
        if let Some(reason) = host_memory_withhold_reason(host_mem, alloc_bytes, host_floor, commit_floor) {
            note_l0_withheld(reason);
            return false;
        }
        return should_soft_spill_to_l0_proactive_always(
            sample,
            in_flight,
            alloc_bytes,
            config,
            true,
            false,
            false,
            flags,
            live_l0,
            soft_cap,
            soft_burst,
            host_mem,
            host_floor,
            commit_floor,
            host_spill_ok,
        );
    }
    let Some(soft_margin) = soft_l0_margin_bytes_for(sample.local_os_budget) else {
        return false;
    };
    // Only evaluate & count L0 withhold guards when local usage actually enters the soft-L0 zone
    // and combined OS residency still fits, so early loading stays silent.
    let Some(local_ceiling) = effective_local_ceiling(sample, config) else {
        return false;
    };
    let soft_ceiling = local_ceiling.saturating_sub(soft_margin);
    if soft_ceiling == 0 {
        return false;
    }
    let projected_local = sample
        .local_usage
        .saturating_add(in_flight)
        .saturating_add(alloc_bytes);
    if projected_local <= soft_ceiling || !total_residency_fits(sample, in_flight, alloc_bytes, config) {
        return false;
    }
    let host_spill_ok = soft_burst > 0 && l0_spill_host_headroom_ok();
    let effective_cap = effective_soft_l0_cap_bytes_with_burst(
        sample,
        alloc_bytes,
        soft_cap,
        soft_burst,
        host_mem,
        host_floor,
        commit_floor,
        host_spill_ok,
    );
    if !soft_l0_cap_allows(live_l0, alloc_bytes, effective_cap) {
        note_l0_withheld(L0WithholdReason::Cap);
        return false;
    }
    if let Some(reason) = host_memory_withhold_reason(host_mem, alloc_bytes, host_floor, commit_floor) {
        note_l0_withheld(reason);
        return false;
    }
    should_soft_spill_to_l0_with_burst(
        sample,
        in_flight,
        alloc_bytes,
        config,
        Some(soft_margin),
        true,
        false,
        false,
        flags,
        live_l0,
        soft_cap,
        soft_burst,
        host_mem,
        host_floor,
        commit_floor,
        host_spill_ok,
    )
}

#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::hle::d3d12x) unsafe fn prefer_soft_l0_for_cold_texture(
    dev: &ID3D12Device,
    flags: D3D12_RESOURCE_FLAGS,
    alloc_bytes: u64,
) -> bool {
    prefer_soft_l0_for_cold_texture_with_proactive(dev, flags, alloc_bytes, false)
}

/// Effective OS-budget safety margin in bytes for `local_os_budget` under `config`:
/// explicit `UCL_LOCAL_OS_MARGIN_MB` always wins; `UCL_LOCAL_BUDGET=auto` widens from `192 MiB`
/// to `384 MiB` on `<= 6 GiB` tight-VRAM GPUs.
pub(super) const fn effective_local_os_margin_bytes(
    local_os_budget: u64,
    config: BudgetConfig,
) -> Option<u64> {
    match config.local_os_margin_bytes {
        Some(margin) => {
            if config.local_os_margin_auto && is_tight_local_os_budget(local_os_budget) {
                Some(TIGHT_LOCAL_OS_MARGIN_BYTES)
            } else {
                Some(margin)
            }
        }
        None => None,
    }
}

/// Effective local-segment ceiling in bytes for `sample` under `config`: combines an optional
/// explicit `UCL_LOCAL_BUDGET=<MB>` with an optional dynamic `OS local.Budget - margin` clamp
/// (`UCL_LOCAL_BUDGET=auto` or `UCL_LOCAL_OS_MARGIN_MB=<MB>`).
pub(super) fn effective_local_ceiling(sample: MemorySample, config: BudgetConfig) -> Option<u64> {
    let os_cap = effective_local_os_margin_bytes(sample.local_os_budget, config).and_then(|margin| {
        (sample.local_os_budget > 0)
            .then(|| sample.local_os_budget.saturating_sub(margin))
            .filter(|&c| c > 0)
    });
    match (config.local_bytes, os_cap) {
        (Some(explicit), Some(os)) => Some(explicit.min(os)),
        (Some(explicit), None) => Some(explicit),
        (None, Some(os)) => Some(os),
        (None, None) => None,
    }
}

/// Pure combined decision checking both the optional local-segment ceiling (`UCL_LOCAL_BUDGET` /
/// `UCL_LOCAL_OS_MARGIN_MB`) and the combined OS residency ceiling
/// (`local.Budget + non_local.Budget - headroom`).
pub(super) fn check_ceilings(
    sample: MemorySample,
    alloc_bytes: u64,
    config: BudgetConfig,
) -> Option<RefusalReason> {
    check_ceilings_with_local_extra(sample, alloc_bytes, config, 0)
}

/// Like [`check_ceilings`], optionally extending the soft local ceiling by `local_extra_bytes`
/// (capped at OS hard `sample.local_os_budget` when known, and never bypassing total residency).
pub(super) fn check_ceilings_with_local_extra(
    sample: MemorySample,
    alloc_bytes: u64,
    config: BudgetConfig,
    local_extra_bytes: u64,
) -> Option<RefusalReason> {
    if let Some(soft_local) = effective_local_ceiling(sample, config) {
        let local_budget = if local_extra_bytes > 0 {
            let boosted = soft_local.saturating_add(local_extra_bytes);
            if sample.local_os_budget > 0 {
                boosted.min(sample.local_os_budget.max(soft_local))
            } else {
                boosted
            }
        } else {
            soft_local
        };
        if exceeds_budget(sample.local_usage, alloc_bytes, local_budget) {
            return Some(RefusalReason::Local { local_usage: sample.local_usage, local_budget });
        }
    }
    if let Some(headroom) = config.total_headroom_bytes {
        // Skip the combined local + non-local check unless both OS segment budgets are known
        // (> 0). If `QueryVideoMemoryInfo(NON_LOCAL)` fails (recorded as 0) or a DXGI layer
        // (e.g. vkd3d-proton/DXVK) reports `non_local.Budget == 0`, computing with 0 would compare
        // `local` alone against `local.Budget - headroom` and falsely refuse pool heaps below
        // `UCL_LOCAL_BUDGET`.
        if sample.local_os_budget > 0 && sample.non_local_os_budget > 0 {
            let total_os_budget = sample.total_os_budget();
            let effective_ceiling = total_os_budget.saturating_sub(headroom);
            let total_usage = sample.total_usage();
            if exceeds_budget(total_usage, alloc_bytes, effective_ceiling) {
                return Some(RefusalReason::TotalResidency {
                    local_usage: sample.local_usage,
                    non_local_usage: sample.non_local_usage,
                    total_usage,
                    total_os_budget,
                    headroom,
                    effective_ceiling,
                });
            }
        }
    }
    None
}

/// Whether a completed reclaim pass freed enough room to wake pending remap/buffer retries:
/// either the triggering `alloc_bytes` now fits under every active ceiling, or at least 1 byte
/// was freed on the triggered metric and at least 1 byte fits below every active ceiling (strict
/// `<`, avoiding spurious wakes on exact-ceiling ties or local-to-non-local spills with zero net
/// bytes freed).
pub(super) fn should_open_budget_retries(
    before: MemorySample,
    after: MemorySample,
    alloc_bytes: u64,
    config: BudgetConfig,
    reason: RefusalReason,
) -> bool {
    check_ceilings(after, alloc_bytes, config).is_none()
        || (reason.freed_bytes(before, after) > 0 && check_ceilings(after, 1, config).is_none())
}

/// Rate-limited log metadata returned when a refusal should emit a warning line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct RefusalLog {
    pub(in crate::hle::d3d12x) refusals: u64,
    pub(in crate::hle::d3d12x) suppressed: u64,
}

/// Decision returned before creating a new target-page or sparse pool heap.
/// Reclaim NEVER runs inline from a gate; `request_reclaim` wakes `ucl-local-reclaim` instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum CheckDecision {
    Allow,
    Refuse {
        before: MemorySample,
        reason: RefusalReason,
        refusals: u64,
        log_refusal: Option<RefusalLog>,
        request_reclaim: bool,
    },
}

#[derive(Clone, Copy, Debug)]
struct CachedSample {
    sample: MemorySample,
    at: Instant,
    /// True when `sample.local_usage` includes optimistic local bumps from `note_alloc` since the
    /// last real DXGI query; if that bump crosses a ceiling, one confirmation query runs before
    /// refusing.
    estimated: bool,
}

/// Internal split so callers can perform the DXGI COM query without holding `TRACKER`'s mutex.
enum CachedProbe {
    Decided(CheckDecision),
    NeedFreshQuery,
}

/// Clock-injectable residency-ceiling cache, async reclaim gate/cooldown, refusal rate-limiter,
/// fallback counters (committed / arena), and 2 s telemetry formatter.
pub(super) struct LocalBudgetTracker {
    cached: Option<CachedSample>,
    /// Bytes pre-reserved by live [`BudgetReservation`] guards for concurrent `CreateHeap` calls
    /// currently in flight outside `TRACKER`. Included in projected local and total-residency
    /// ceiling checks so concurrent threads cannot pass the gate simultaneously and overshoot.
    in_flight_bytes: u64,
    /// Monotonic wrapping byte sum passed to `note_alloc` / `commit_reservation`, used to avoid
    /// overwriting concurrent commits with a stale pre-commit DXGI reading.
    committed_bytes_seq: u64,
    reclaim_pending: bool,
    reclaim_in_flight: bool,
    reclaim_blocked_at: Option<Instant>,
    zero_yield_streak: u32,
    last_zero_yield_local: Option<u64>,
    last_zero_yield_committed_seq: u64,
    last_zero_yield_os_over: bool,
    last_zero_yield_severe: bool,
    reclaim_backoff_reset_epoch: u64,
    reclaimed_bytes: u64,
    refusals: u64,
    total_refusals: u64,
    last_refusal_log: Option<Instant>,
    suppressed_refusals: u64,
    last_report_reclaimed: u64,
    last_report_refusals: u64,
    fallback_committed_count: u64,
    fallback_committed_bytes: u64,
    fallback_arena_count: u64,
    fallback_arena_bytes: u64,
    fallback_l0_count: u64,
    fallback_l0_bytes: u64,
    live_l0_bytes: u64,
    live_l0_resources: Option<std::collections::HashMap<usize, u64>>,
    small_tex_live_l0_bytes: u64,
    small_tex_live_l0_resources: Option<std::collections::HashMap<usize, u64>>,
    sparse_live_l0_bytes: u64,
    sparse_live_l0_resources: Option<std::collections::HashMap<usize, u64>>,
    cached_host_mem: Option<(Instant, HostMemoryAvail)>,
    remap_refused_targets: u64,
    remap_refused_attempts: u64,
    buffer_tiles_refused_count: u64,
}

impl LocalBudgetTracker {
    pub(super) const fn new() -> Self {
        Self {
            cached: None,
            in_flight_bytes: 0,
            committed_bytes_seq: 0,
            reclaim_pending: false,
            reclaim_in_flight: false,
            reclaim_blocked_at: None,
            zero_yield_streak: 0,
            last_zero_yield_local: None,
            last_zero_yield_committed_seq: 0,
            last_zero_yield_os_over: false,
            last_zero_yield_severe: false,
            reclaim_backoff_reset_epoch: 0,
            reclaimed_bytes: 0,
            refusals: 0,
            total_refusals: 0,
            last_refusal_log: None,
            suppressed_refusals: 0,
            last_report_reclaimed: 0,
            last_report_refusals: 0,
            fallback_committed_count: 0,
            fallback_committed_bytes: 0,
            fallback_arena_count: 0,
            fallback_arena_bytes: 0,
            fallback_l0_count: 0,
            fallback_l0_bytes: 0,
            live_l0_bytes: 0,
            live_l0_resources: None,
            small_tex_live_l0_bytes: 0,
            small_tex_live_l0_resources: None,
            sparse_live_l0_bytes: 0,
            sparse_live_l0_resources: None,
            cached_host_mem: None,
            remap_refused_targets: 0,
            remap_refused_attempts: 0,
            buffer_tiles_refused_count: 0,
        }
    }

    fn current_reclaim_cooldown(&self) -> Duration {
        reclaim_backoff_cooldown(self.zero_yield_streak)
    }

    fn bump_backoff_reset_epoch(&mut self) {
        self.reclaim_backoff_reset_epoch = self.reclaim_backoff_reset_epoch.wrapping_add(1);
        BACKOFF_RESET_EPOCH.fetch_add(1, Ordering::AcqRel);
    }

    pub(super) const fn reclaim_backoff_reset_epoch(&self) -> u64 {
        self.reclaim_backoff_reset_epoch
    }

    fn clear_reclaim_cooldown(&mut self) {
        self.reclaim_blocked_at = None;
        self.reset_reclaim_backoff();
    }

    pub(super) fn reset_reclaim_backoff(&mut self) {
        self.zero_yield_streak = 0;
        self.last_zero_yield_local = None;
        self.last_zero_yield_os_over = false;
        self.last_zero_yield_severe = false;
        self.bump_backoff_reset_epoch();
    }

    fn record_low_yield_snapshot(&mut self, effective: MemorySample) {
        self.last_zero_yield_local = Some(effective.local_usage);
        self.last_zero_yield_committed_seq = self.committed_bytes_seq;
        self.last_zero_yield_os_over =
            effective.local_os_budget > 0 && effective.local_usage > effective.local_os_budget;
        self.last_zero_yield_severe = evaluate_severe_local_pressure(effective);
    }

    /// Reset exponential zero-yield backoff when usage crosses into the severe compaction band
    /// (`os_budget - 128 MiB`), crosses `os_budget`, or jumps by `>= 64 MiB` since the last
    /// low-yield reclaim pass, ensuring `ucl-local-reclaim` does not sleep into OOM cliffs.
    fn maybe_reset_backoff_on_escalation(&mut self, effective: MemorySample, compact: bool) {
        if !compact || self.zero_yield_streak == 0 {
            return;
        }
        let severe_now = evaluate_severe_local_pressure(effective);
        let os_over_now =
            effective.local_os_budget > 0 && effective.local_usage > effective.local_os_budget;
        let escalated =
            (!self.last_zero_yield_severe && severe_now) || (!self.last_zero_yield_os_over && os_over_now);
        let alloc_jump =
            self.committed_bytes_seq.wrapping_sub(self.last_zero_yield_committed_seq) >= LOCAL_SPIKE_RESET_BYTES;
        let usage_jump = self
            .last_zero_yield_local
            .is_some_and(|base| effective.local_usage >= base.saturating_add(LOCAL_SPIKE_RESET_BYTES));
        if escalated || alloc_jump || usage_jump {
            self.reset_reclaim_backoff();
        }
    }

    #[cfg(test)]
    pub(super) const fn zero_yield_streak(&self) -> u32 {
        self.zero_yield_streak
    }

    fn probe_cached(
        &mut self,
        now: Instant,
        alloc_bytes: u64,
        config: BudgetConfig,
        suppress_reclaim: bool,
    ) -> CachedProbe {
        if !config.is_active() {
            return CachedProbe::Decided(CheckDecision::Allow);
        }
        let Some(cached) = self.cached else {
            return CachedProbe::NeedFreshQuery;
        };
        if now.saturating_duration_since(cached.at) >= CACHE_TTL {
            return CachedProbe::NeedFreshQuery;
        }
        let effective = with_in_flight(cached.sample, self.in_flight_bytes);
        let Some(reason) = check_ceilings(effective, alloc_bytes, config) else {
            if !cached.estimated && !suppress_reclaim {
                self.clear_reclaim_cooldown();
            }
            return CachedProbe::Decided(CheckDecision::Allow);
        };
        if cached.estimated {
            // Confirm an optimistic `note_alloc` crossing with a real DXGI query before refusing.
            return CachedProbe::NeedFreshQuery;
        }
        let total_over = !total_residency_fits(cached.sample, self.in_flight_bytes, alloc_bytes, config);
        CachedProbe::Decided(self.decide_over_budget(now, cached.sample, reason, total_over, suppress_reclaim))
    }

    fn apply_fresh_sample_since(
        &mut self,
        now: Instant,
        sample: Option<MemorySample>,
        alloc_bytes: u64,
        config: BudgetConfig,
        suppress_reclaim: bool,
        committed_before: u64,
    ) -> CheckDecision {
        let Some(mut sample) = sample else {
            // Fail open when DXGI cannot report video-memory usage.
            return CheckDecision::Allow;
        };
        let concurrent_committed = self.committed_bytes_seq.wrapping_sub(committed_before);
        let estimated = concurrent_committed > 0;
        if estimated {
            sample.local_usage = sample.local_usage.saturating_add(concurrent_committed);
        }
        self.cached = Some(CachedSample { sample, at: now, estimated });
        let effective = with_in_flight(sample, self.in_flight_bytes);
        let Some(reason) = check_ceilings(effective, alloc_bytes, config) else {
            if !estimated && !suppress_reclaim {
                self.clear_reclaim_cooldown();
            }
            return CheckDecision::Allow;
        };
        let total_over = !total_residency_fits(sample, self.in_flight_bytes, alloc_bytes, config);
        self.decide_over_budget(now, sample, reason, total_over, suppress_reclaim)
    }

    fn decide_over_budget(
        &mut self,
        now: Instant,
        before: MemorySample,
        reason: RefusalReason,
        total_over: bool,
        suppress_reclaim: bool,
    ) -> CheckDecision {
        self.refusals = self.refusals.saturating_add(1);
        if matches!(reason, RefusalReason::TotalResidency { .. }) {
            self.total_refusals = self.total_refusals.saturating_add(1);
            self.reset_reclaim_backoff();
        } else if total_over {
            // `check_ceilings` reports `Local` first when both ceilings are exceeded; never let
            // local-only zero-yield backoff suppress a needed total/non-local reclaim.
            self.reset_reclaim_backoff();
        } else {
            self.maybe_reset_backoff_on_escalation(with_in_flight(before, self.in_flight_bytes), compact_enabled());
        }
        let should_log = self
            .last_refusal_log
            .is_none_or(|t| now.saturating_duration_since(t) >= REFUSAL_LOG_INTERVAL);
        let log_refusal = if should_log {
            let suppressed = std::mem::take(&mut self.suppressed_refusals);
            self.last_refusal_log = Some(now);
            Some(RefusalLog { refusals: self.refusals, suppressed })
        } else {
            self.suppressed_refusals = self.suppressed_refusals.saturating_add(1);
            None
        };
        let cooldown = self.current_reclaim_cooldown();
        let in_cooldown = suppress_reclaim
            || self.reclaim_pending
            || self.reclaim_in_flight
            || self
                .reclaim_blocked_at
                .is_some_and(|t| now.saturating_duration_since(t) < cooldown);
        let request_reclaim = !in_cooldown;
        if request_reclaim {
            self.reclaim_pending = true;
        }
        CheckDecision::Refuse {
            before,
            reason,
            refusals: self.refusals,
            log_refusal,
            request_reclaim,
        }
    }

    /// Evaluate the local-only budget decision at `now`, querying DXGI at most once per `CACHE_TTL`.
    #[cfg(test)]
    pub(super) fn check(
        &mut self,
        now: Instant,
        alloc_bytes: u64,
        budget_bytes: u64,
        query: impl FnOnce() -> Option<u64>,
    ) -> CheckDecision {
        let config = if budget_bytes == 0 { BudgetConfig::disabled() } else { BudgetConfig::local_only(budget_bytes) };
        self.check_residency(now, alloc_bytes, config, || query().map(MemorySample::local_only))
    }

    /// Evaluate both local and total-residency ceilings at `now`, querying DXGI at most once per
    /// `CACHE_TTL` (plus confirmation if optimistic `note_alloc` bumps crossed a ceiling).
    #[cfg(test)]
    pub(super) fn check_residency(
        &mut self,
        now: Instant,
        alloc_bytes: u64,
        config: BudgetConfig,
        query: impl FnOnce() -> Option<MemorySample>,
    ) -> CheckDecision {
        match self.probe_cached(now, alloc_bytes, config, false) {
            CachedProbe::Decided(d) => d,
            CachedProbe::NeedFreshQuery => {
                let seq = self.committed_bytes_seq;
                self.apply_fresh_sample_since(now, query(), alloc_bytes, config, false, seq)
            }
        }
    }

    fn begin_reservation(&mut self, alloc_bytes: u64) {
        self.in_flight_bytes = self.in_flight_bytes.saturating_add(alloc_bytes);
    }

    pub(super) fn commit_reservation(&mut self, reserved_bytes: u64, actual_bytes: u64) {
        self.in_flight_bytes = self.in_flight_bytes.saturating_sub(reserved_bytes);
        self.note_alloc(actual_bytes);
    }

    pub(super) fn cancel_reservation(&mut self, reserved_bytes: u64) {
        self.in_flight_bytes = self.in_flight_bytes.saturating_sub(reserved_bytes);
    }

    pub(super) fn in_flight_bytes(&self) -> u64 {
        self.in_flight_bytes
    }

    /// Pure clock-injectable pre-reservation check for unit tests: when `prereserve` and `config`
    /// are active and ceilings allow `alloc_bytes`, atomically adds `alloc_bytes` to
    /// `in_flight_bytes`; when `prereserve` is `false`, evaluates ceilings without reserving.
    #[cfg(test)]
    pub(super) fn try_reserve_residency_with(
        &mut self,
        now: Instant,
        alloc_bytes: u64,
        config: BudgetConfig,
        prereserve: bool,
        query: impl FnOnce() -> Option<MemorySample>,
    ) -> CheckDecision {
        let decision = self.check_residency(now, alloc_bytes, config, query);
        if prereserve && config.is_active() && matches!(decision, CheckDecision::Allow) {
            self.begin_reservation(alloc_bytes);
        }
        decision
    }

    /// Pure clock-injectable pre-reservation check for unit tests with pre-reservation enabled.
    #[cfg(test)]
    pub(super) fn try_reserve_residency(
        &mut self,
        now: Instant,
        alloc_bytes: u64,
        config: BudgetConfig,
        query: impl FnOnce() -> Option<MemorySample>,
    ) -> CheckDecision {
        self.try_reserve_residency_with(now, alloc_bytes, config, true, query)
    }

    fn mark_reclaim_started(&mut self) {
        self.reclaim_pending = false;
        self.reclaim_in_flight = true;
    }

    fn clear_reclaim_flags(&mut self) {
        self.reclaim_pending = false;
        self.reclaim_in_flight = false;
    }

    /// Record the fresh post-reclaim `MemorySample` accounting for any concurrent local commits
    /// recorded since `committed_before`, update cumulative reclaimed bytes, update exponential
    /// zero/low-yield backoff state, and arm or clear the reclaim cooldown depending on whether
    /// `alloc_bytes` now fits under all active ceilings.
    /// Returns `(measured_freed_bytes, effective_after_sample)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_reclaim_sample_since_with_reported(
        &mut self,
        now: Instant,
        before: MemorySample,
        alloc_bytes: u64,
        config: BudgetConfig,
        reason: RefusalReason,
        after_sample: Option<MemorySample>,
        committed_before: u64,
        reported_local_freed: u64,
    ) -> (u64, Option<MemorySample>) {
        self.reclaim_pending = false;
        self.reclaim_in_flight = false;
        let total_over_before = matches!(reason, RefusalReason::TotalResidency { .. })
            || !total_residency_fits(before, self.in_flight_bytes, alloc_bytes, config);
        let Some(mut after) = after_sample else {
            self.reclaim_blocked_at = Some(now);
            if !total_over_before && matches!(reason, RefusalReason::Local { .. }) {
                if reported_local_freed < RECLAIM_LOW_YIELD_BYTES {
                    self.zero_yield_streak = self.zero_yield_streak.saturating_add(1);
                    self.record_low_yield_snapshot(with_in_flight(before, self.in_flight_bytes));
                } else if reported_local_freed >= RECLAIM_GOOD_YIELD_BYTES {
                    self.reset_reclaim_backoff();
                }
            } else {
                self.reset_reclaim_backoff();
            }
            return (0, None);
        };
        let concurrent_committed = self.committed_bytes_seq.wrapping_sub(committed_before);
        let estimated = concurrent_committed > 0;
        if estimated {
            after.local_usage = after.local_usage.saturating_add(concurrent_committed);
        }
        self.cached = Some(CachedSample { sample: after, at: now, estimated });
        let freed = reason.freed_bytes(before, after);
        self.reclaimed_bytes = self.reclaimed_bytes.saturating_add(freed);
        let effective_after = with_in_flight(after, self.in_flight_bytes);
        if check_ceilings(effective_after, alloc_bytes, config).is_some() {
            self.reclaim_blocked_at = Some(now);
            let local_still_over = effective_local_ceiling(effective_after, config)
                .is_some_and(|b| exceeds_budget(effective_after.local_usage, alloc_bytes, b));
            let total_still_over = !total_residency_fits(after, self.in_flight_bytes, alloc_bytes, config);
            if total_over_before || total_still_over || !local_still_over {
                self.reset_reclaim_backoff();
            } else {
                let local_freed = before
                    .local_usage
                    .saturating_sub(after.local_usage)
                    .max(reported_local_freed);
                if local_freed < RECLAIM_LOW_YIELD_BYTES {
                    self.zero_yield_streak = self.zero_yield_streak.saturating_add(1);
                    self.record_low_yield_snapshot(effective_after);
                } else if local_freed >= RECLAIM_GOOD_YIELD_BYTES {
                    self.reset_reclaim_backoff();
                }
            }
        } else {
            self.clear_reclaim_cooldown();
        }
        (freed, Some(after))
    }

    /// Record the fresh post-reclaim `MemorySample` accounting for any concurrent local commits
    /// recorded since `committed_before`, update cumulative reclaimed bytes, and arm or clear the
    /// reclaim cooldown depending on whether `alloc_bytes` now fits under all active ceilings.
    /// Returns `(measured_freed_bytes, effective_after_sample)`.
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    pub(super) fn finish_reclaim_sample_since(
        &mut self,
        now: Instant,
        before: MemorySample,
        alloc_bytes: u64,
        config: BudgetConfig,
        reason: RefusalReason,
        after_sample: Option<MemorySample>,
        committed_before: u64,
    ) -> (u64, Option<MemorySample>) {
        self.finish_reclaim_sample_since_with_reported(
            now,
            before,
            alloc_bytes,
            config,
            reason,
            after_sample,
            committed_before,
            0,
        )
    }

    /// Record the fresh post-reclaim `MemorySample`, update cumulative reclaimed bytes, and arm or
    /// clear the reclaim cooldown depending on whether `alloc_bytes` now fits under all active
    /// ceilings. Returns the measured freed bytes.
    #[cfg(test)]
    pub(super) fn finish_reclaim_sample(
        &mut self,
        now: Instant,
        before: MemorySample,
        alloc_bytes: u64,
        config: BudgetConfig,
        reason: RefusalReason,
        after_sample: Option<MemorySample>,
    ) -> u64 {
        let seq = self.committed_bytes_seq;
        self.finish_reclaim_sample_since(now, before, alloc_bytes, config, reason, after_sample, seq).0
    }

    /// Apply a fresh timer-poll usage reading to the cache while preserving any concurrent local
    /// commits recorded since `committed_before` and without clearing `reclaim_blocked_at`.
    pub(super) fn apply_poll_sample_since(
        &mut self,
        now: Instant,
        sample: Option<MemorySample>,
        committed_before: u64,
    ) -> Option<MemorySample> {
        let mut sample = sample?;
        let concurrent_committed = self.committed_bytes_seq.wrapping_sub(committed_before);
        let estimated = concurrent_committed > 0;
        if estimated {
            sample.local_usage = sample.local_usage.saturating_add(concurrent_committed);
        }
        self.cached = Some(CachedSample { sample, at: now, estimated });
        Some(sample)
    }

    /// Reset exponential zero-yield backoff (while preserving any active base `reclaim_blocked_at`
    /// timestamp) when a timer poll observes usage back below all ceilings or over the combined
    /// total-residency ceiling.
    pub(super) fn note_poll_under_ceiling(&mut self, sample: MemorySample, config: BudgetConfig) {
        let effective = with_in_flight(sample, self.in_flight_bytes);
        let under_os_local =
            sample.local_os_budget == 0 || effective.local_usage <= sample.local_os_budget;
        if (check_ceilings(effective, 0, config).is_none()
            && !evaluate_local_pressure(effective, config)
            && under_os_local)
            || !total_residency_fits(sample, self.in_flight_bytes, 0, config)
        {
            self.reset_reclaim_backoff();
        }
    }

    /// Apply a fresh timer-poll usage reading to the cache without clearing `reclaim_blocked_at`,
    /// returning the observed sample so the worker can check each pending queue against its own size.
    #[cfg(test)]
    pub(super) fn apply_poll_sample(&mut self, now: Instant, sample: Option<MemorySample>) -> Option<MemorySample> {
        let seq = self.committed_bytes_seq;
        self.apply_poll_sample_since(now, sample, seq)
    }

    /// Optimistically account for a newly created local allocation inside the current 100 ms cache
    /// window so back-to-back allocations cannot silently overshoot either ceiling before TTL expiry.
    pub(super) fn note_alloc(&mut self, alloc_bytes: u64) {
        self.committed_bytes_seq = self.committed_bytes_seq.wrapping_add(alloc_bytes);
        if let Some(cached) = self.cached.as_mut() {
            cached.sample.local_usage = cached.sample.local_usage.saturating_add(alloc_bytes);
            cached.estimated = true;
        }
    }

    /// Drop the cached DXGI sample so an immediate post-reclaim retry queries fresh video-memory
    /// usage instead of reusing a pre-reclaim reading within `CACHE_TTL` (100 ms).
    pub(super) fn invalidate_cache(&mut self) {
        self.cached = None;
    }

    pub(super) fn note_fallback_committed(&mut self, bytes: u64) {
        self.fallback_committed_count = self.fallback_committed_count.saturating_add(1);
        self.fallback_committed_bytes = self.fallback_committed_bytes.saturating_add(bytes);
        self.note_alloc(bytes);
    }

    pub(super) fn note_fallback_arena(&mut self, bytes: u64) {
        self.fallback_arena_count = self.fallback_arena_count.saturating_add(1);
        self.fallback_arena_bytes = self.fallback_arena_bytes.saturating_add(bytes);
        self.note_alloc(bytes);
    }

    /// Record a committed-resource fallback placed on `CUSTOM(L0)` non-local RAM after a local
    /// budget refusal: updates non-local estimated usage (never local usage) and counters.
    pub(super) fn note_fallback_l0(&mut self, bytes: u64) {
        self.fallback_l0_count = self.fallback_l0_count.saturating_add(1);
        self.fallback_l0_bytes = self.fallback_l0_bytes.saturating_add(bytes);
        if let Some(cached) = self.cached.as_mut() {
            cached.sample.non_local_usage = cached.sample.non_local_usage.saturating_add(bytes);
            cached.estimated = true;
        }
    }

    /// Track a live `CUSTOM(L0)` resource so `UCL_LOCAL_SOFT_L0_CAP_MB` bounds resident L0 bytes
    /// rather than cumulative lifetime allocations.
    pub(super) fn note_live_l0(&mut self, key: usize, bytes: u64) {
        if key == 0 || bytes == 0 {
            return;
        }
        let map = self.live_l0_resources.get_or_insert_with(std::collections::HashMap::new);
        if let Some(prev) = map.insert(key, bytes) {
            self.live_l0_bytes = self.live_l0_bytes.saturating_sub(prev);
        }
        self.live_l0_bytes = self.live_l0_bytes.saturating_add(bytes);
    }

    /// Release a tracked live `CUSTOM(L0)` resource when the texture is destroyed.
    pub(super) fn release_live_l0(&mut self, key: usize) -> u64 {
        if key == 0 {
            return 0;
        }
        let Some(prev) = self.live_l0_resources.as_mut().and_then(|m| m.remove(&key)) else {
            return 0;
        };
        self.live_l0_bytes = self.live_l0_bytes.saturating_sub(prev);
        prev
    }

    #[cfg(test)]
    pub(super) const fn live_l0_bytes(&self) -> u64 {
        self.live_l0_bytes
    }

    /// Track a dedicated `small_tex` `CUSTOM(L0)` heap separately from `live_l0_bytes`.
    pub(super) fn note_small_tex_l0(&mut self, key: usize, bytes: u64) {
        if key == 0 || bytes == 0 {
            return;
        }
        let map = self.small_tex_live_l0_resources.get_or_insert_with(std::collections::HashMap::new);
        if let Some(prev) = map.insert(key, bytes) {
            self.small_tex_live_l0_bytes = self.small_tex_live_l0_bytes.saturating_sub(prev);
        }
        self.small_tex_live_l0_bytes = self.small_tex_live_l0_bytes.saturating_add(bytes);
    }

    /// Release a tracked dedicated `small_tex` `CUSTOM(L0)` heap when reclaimed.
    pub(super) fn release_small_tex_l0(&mut self, key: usize) -> u64 {
        if key == 0 {
            return 0;
        }
        let Some(prev) = self.small_tex_live_l0_resources.as_mut().and_then(|m| m.remove(&key)) else {
            return 0;
        };
        self.small_tex_live_l0_bytes = self.small_tex_live_l0_bytes.saturating_sub(prev);
        prev
    }

    /// Track a dedicated sparse `CUSTOM(L0)` mirror heap separately from `live_l0_bytes` and `small_tex`.
    pub(super) fn note_sparse_l0(&mut self, key: usize, bytes: u64) {
        if key == 0 || bytes == 0 {
            return;
        }
        let map = self.sparse_live_l0_resources.get_or_insert_with(std::collections::HashMap::new);
        if let Some(prev) = map.insert(key, bytes) {
            self.sparse_live_l0_bytes = self.sparse_live_l0_bytes.saturating_sub(prev);
        }
        self.sparse_live_l0_bytes = self.sparse_live_l0_bytes.saturating_add(bytes);
    }

    /// Release a tracked dedicated sparse `CUSTOM(L0)` mirror heap when retired or dropped.
    pub(super) fn release_sparse_l0(&mut self, key: usize) -> u64 {
        if key == 0 {
            return 0;
        }
        let Some(prev) = self.sparse_live_l0_resources.as_mut().and_then(|m| m.remove(&key)) else {
            return 0;
        };
        self.sparse_live_l0_bytes = self.sparse_live_l0_bytes.saturating_sub(prev);
        prev
    }

    /// Account for a non-failing internal `DEFAULT` allocation and return `(before, reason)` if
    /// cached usage now exceeds an active ceiling and async reclaim is eligible to run.
    pub(super) fn note_default_alloc_and_check(
        &mut self,
        now: Instant,
        bytes: u64,
        config: BudgetConfig,
        suppress_reclaim: bool,
    ) -> Option<(MemorySample, RefusalReason)> {
        self.note_alloc(bytes);
        let sample = self.cached?.sample;
        let reason = check_ceilings(sample, self.in_flight_bytes, config)?;
        if matches!(reason, RefusalReason::TotalResidency { .. })
            || !total_residency_fits(sample, self.in_flight_bytes, 0, config)
        {
            self.reset_reclaim_backoff();
        } else {
            self.maybe_reset_backoff_on_escalation(with_in_flight(sample, self.in_flight_bytes), compact_enabled());
        }
        if suppress_reclaim || self.reclaim_pending || self.reclaim_in_flight {
            return None;
        }
        let cooldown = self.current_reclaim_cooldown();
        if let Some(blocked_at) = self.reclaim_blocked_at {
            if now.saturating_duration_since(blocked_at) < cooldown {
                return None;
            }
        }
        self.reclaim_pending = true;
        Some((sample, reason))
    }

    /// Refresh `self.cached` from a periodic DXGI segment observation (e.g. `host.rs` every 2 s)
    /// so `note_default_alloc_and_check` never checks a stale pre-spike cached reading, and return
    /// `Some((reason, wake_config))` when usage exceeds an active residency ceiling (or hard OS
    /// over-budget pressure) and async reclaim is eligible under the active cooldown.
    pub(super) fn observe_sample_and_check(
        &mut self,
        now: Instant,
        sample: MemorySample,
        config: BudgetConfig,
        hard_level: HardPressureLevel,
        suppress_reclaim: bool,
    ) -> Option<(RefusalReason, BudgetConfig)> {
        self.cached = Some(CachedSample { sample, at: now, estimated: false });
        let effective = with_in_flight(sample, self.in_flight_bytes);
        let (reason, wake_config) = if let Some(r) = check_ceilings(effective, 0, config) {
            (r, config)
        } else {
            match hard_level {
                HardPressureLevel::None => {
                    let threshold = (sample.local_os_budget > 0)
                        .then(|| {
                            sample
                                .local_os_budget
                                .saturating_sub(local_pressure_margin_bytes_for(sample.local_os_budget))
                        })
                        .filter(|&t| t > 0);
                    if let Some(pressure_ceiling) = threshold.filter(|&t| effective.local_usage > t) {
                        let pressure_cfg = BudgetConfig {
                            local_bytes: Some(pressure_ceiling),
                            local_os_margin_bytes: config.local_os_margin_bytes,
                            local_os_margin_auto: config.local_os_margin_auto,
                            total_headroom_bytes: config.total_headroom_bytes,
                        };
                        (
                            RefusalReason::Local {
                                local_usage: effective.local_usage,
                                local_budget: pressure_ceiling,
                            },
                            pressure_cfg,
                        )
                    } else {
                        self.clear_reclaim_cooldown();
                        return None;
                    }
                }
                HardPressureLevel::LocalOverOsBudget | HardPressureLevel::Both => {
                    if sample.local_os_budget == 0 {
                        return None;
                    }
                    let hard_cfg = BudgetConfig {
                        local_bytes: Some(sample.local_os_budget),
                        local_os_margin_bytes: None,
                        local_os_margin_auto: false,
                        total_headroom_bytes: (sample.non_local_os_budget > 0)
                            .then(|| proactive_total_margin_bytes(config)),
                    };
                    (
                        RefusalReason::Local {
                            local_usage: effective.local_usage,
                            local_budget: sample.local_os_budget,
                        },
                        hard_cfg,
                    )
                }
                HardPressureLevel::TotalNearOsBudget => {
                    if sample.local_os_budget == 0 || sample.non_local_os_budget == 0 {
                        return None;
                    }
                    let total_os_budget = sample.total_os_budget();
                    let headroom = proactive_total_margin_bytes(config);
                    let effective_ceiling = total_os_budget.saturating_sub(headroom);
                    if effective_ceiling == 0 || effective.total_usage() < effective_ceiling {
                        return None;
                    }
                    let hard_cfg = BudgetConfig {
                        local_bytes: config.local_bytes,
                        local_os_margin_bytes: config.local_os_margin_bytes,
                        local_os_margin_auto: config.local_os_margin_auto,
                        total_headroom_bytes: Some(headroom),
                    };
                    (
                        RefusalReason::TotalResidency {
                            local_usage: effective.local_usage,
                            non_local_usage: effective.non_local_usage,
                            total_usage: effective.total_usage(),
                            total_os_budget,
                            headroom,
                            effective_ceiling,
                        },
                        hard_cfg,
                    )
                }
            }
        };
        if matches!(reason, RefusalReason::TotalResidency { .. })
            || matches!(hard_level, HardPressureLevel::TotalNearOsBudget | HardPressureLevel::Both)
            || !total_residency_fits(sample, self.in_flight_bytes, 0, wake_config)
        {
            self.reset_reclaim_backoff();
        } else {
            self.maybe_reset_backoff_on_escalation(effective, compact_enabled());
        }
        if suppress_reclaim || self.reclaim_pending || self.reclaim_in_flight {
            return None;
        }
        let cooldown = self.current_reclaim_cooldown();
        if let Some(blocked_at) = self.reclaim_blocked_at {
            if now.saturating_duration_since(blocked_at) < cooldown {
                return None;
            }
        }
        self.reclaim_pending = true;
        Some((reason, wake_config))
    }

    pub(super) fn note_remap_refused_attempt(&mut self) {
        self.remap_refused_attempts = self.remap_refused_attempts.saturating_add(1);
    }

    pub(super) fn note_remap_refused_target(&mut self) {
        self.remap_refused_targets = self.remap_refused_targets.saturating_add(1);
    }

    pub(super) fn note_buffer_tiles_refused(&mut self, tiles: u64) {
        self.buffer_tiles_refused_count = self.buffer_tiles_refused_count.saturating_add(tiles);
    }

    /// Format the 2-second periodic residency-budget telemetry line (`None` before any local usage
    /// is known, e.g. before the D3D12 device exists). Isolated `LocalBudgetTracker` tests use
    /// zero global withhold counts; production `status_line` passes `l0_withheld_counts()`.
    #[cfg(test)]
    pub(super) fn status_line(
        &mut self,
        config: BudgetConfig,
        live_local: Option<Segment>,
        live_non_local: Option<Segment>,
    ) -> Option<String> {
        self.status_line_with_l0_state(config, live_local, live_non_local, (0, 0, 0), None)
    }

    pub(super) fn status_line_with_l0_state(
        &mut self,
        config: BudgetConfig,
        live_local: Option<Segment>,
        live_non_local: Option<Segment>,
        l0_withheld: (u64, u64, u64),
        l0_cap_boost: Option<(u64, u64)>,
    ) -> Option<String> {
        if !config.is_active() {
            return None;
        }
        let (local_bytes, local_os_budget, non_local_bytes, non_local_os_budget) = match live_local {
            Some(local) => (
                local.usage,
                local.budget,
                live_non_local.map_or(0, |s| s.usage),
                live_non_local.map_or(0, |s| s.budget),
            ),
            None => {
                let c = self.cached?.sample;
                (c.local_usage, c.local_os_budget, c.non_local_usage, c.non_local_os_budget)
            }
        };
        let reclaimed_delta = self.reclaimed_bytes.saturating_sub(self.last_report_reclaimed);
        let refusals_delta = self.refusals.saturating_sub(self.last_report_refusals);
        self.last_report_reclaimed = self.reclaimed_bytes;
        self.last_report_refusals = self.refusals;
        let sample_for_label = MemorySample {
            local_usage: local_bytes,
            local_os_budget,
            non_local_usage: non_local_bytes,
            non_local_os_budget,
        };
        let budget_label = match (
            effective_local_ceiling(sample_for_label, config),
            effective_local_os_margin_bytes(local_os_budget, config),
        ) {
            (Some(eff), Some(margin)) if local_os_budget > 0 => format!(
                "{} MB (os {} - {} MB)",
                eff >> 20,
                local_os_budget >> 20,
                margin >> 20,
            ),
            (Some(eff), _) => format!("{} MB", eff >> 20),
            (None, Some(margin)) => format!("auto (os - {} MB)", margin >> 20),
            (None, None) => "none".to_string(),
        };
        let total_suffix = match config.total_headroom_bytes {
            Some(headroom) if local_os_budget > 0 && non_local_os_budget > 0 => {
                let total_os_budget = local_os_budget.saturating_add(non_local_os_budget);
                let ceiling = total_os_budget.saturating_sub(headroom);
                if ceiling > 0 {
                    let total_usage = local_bytes.saturating_add(non_local_bytes);
                    format!(
                        "; total {} / {} MB (non-local {} MB, os {} - {} MB, total refusals {})",
                        total_usage >> 20,
                        ceiling >> 20,
                        non_local_bytes >> 20,
                        total_os_budget >> 20,
                        headroom >> 20,
                        self.total_refusals,
                    )
                } else {
                    String::new()
                }
            }
            _ => String::new(),
        };
        let mut l0_suffix = if self.fallback_l0_count > 0 || self.live_l0_bytes > 0 {
            if self.live_l0_bytes > 0 {
                format!(
                    ", l0 {} / {} MB ({} MB live)",
                    self.fallback_l0_count,
                    self.fallback_l0_bytes >> 20,
                    self.live_l0_bytes >> 20,
                )
            } else {
                format!(", l0 {} / {} MB", self.fallback_l0_count, self.fallback_l0_bytes >> 20)
            }
        } else {
            String::new()
        };
        if let Some((eff_cap, base_cap)) = l0_cap_boost.filter(|&(eff, base)| eff > base) {
            l0_suffix.push_str(&format!(
                ", l0_cap {} MB (base {} +{} MB)",
                eff_cap >> 20,
                base_cap >> 20,
                (eff_cap - base_cap) >> 20,
            ));
        }
        let (w_phys, w_commit, w_cap) = l0_withheld;
        if (w_phys | w_commit | w_cap) > 0 {
            l0_suffix.push_str(&format!(
                ", l0_withheld(phys={w_phys}, commit={w_commit}, cap={w_cap})"
            ));
        }
        Some(format!(
            "local budget: local {} MB, budget {budget_label}, reclaimed {} MB (+{} MB), refusals {} (+{}); fallback committed {} / {} MB, arena {} / {} MB{l0_suffix}; refused remap {} ({} attempts), buffer tiles {}{total_suffix}",
            local_bytes >> 20,
            self.reclaimed_bytes >> 20,
            reclaimed_delta >> 20,
            self.refusals,
            refusals_delta,
            self.fallback_committed_count,
            self.fallback_committed_bytes >> 20,
            self.fallback_arena_count,
            self.fallback_arena_bytes >> 20,
            self.remap_refused_targets,
            self.remap_refused_attempts,
            self.buffer_tiles_refused_count,
        ))
    }

    #[cfg(test)]
    pub(super) fn totals(&self) -> (u64, u64) {
        (self.reclaimed_bytes, self.refusals)
    }

    #[cfg(test)]
    pub(super) fn total_residency_refusals(&self) -> u64 {
        self.total_refusals
    }
}

static TRACKER: Mutex<LocalBudgetTracker> = Mutex::new(LocalBudgetTracker::new());

/// Monotonic counter incremented with `SeqCst` each time `ucl-local-reclaim` opens budget for
/// pages-pool remaps (`placements` / `title_textures`), strictly BEFORE scanning those retry
/// queues. Kept separate from `SPARSE_RECLAIM_OPEN_EPOCH` so sparse-only poll ticks (usage in
/// `(budget - pages_heap, budget - sparse_heap]`) never wake pages-pool title retries.
static RECLAIM_OPEN_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Monotonic counter incremented with `SeqCst` each time `ucl-local-reclaim` opens budget for
/// sparse-pool owed buffer tiles, strictly BEFORE scanning `sparse::OWED_BUFFERS`.
static SPARSE_RECLAIM_OPEN_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Lock-free monotonic epoch incremented whenever local VRAM drops back under budget or reclaim
/// backoff is explicitly reset (e.g. fresh recovery or direct `E_OUTOFMEMORY`).
static BACKOFF_RESET_EPOCH: AtomicU64 = AtomicU64::new(0);

pub(in crate::hle::d3d12x) fn reclaim_open_epoch() -> u64 {
    RECLAIM_OPEN_EPOCH.load(Ordering::SeqCst)
}

pub(in crate::hle::d3d12x) fn sparse_reclaim_open_epoch() -> u64 {
    SPARSE_RECLAIM_OPEN_EPOCH.load(Ordering::SeqCst)
}

pub(in crate::hle::d3d12x) fn backoff_reset_epoch() -> u64 {
    BACKOFF_RESET_EPOCH.load(Ordering::Acquire)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_bump_reclaim_open_epoch() -> u64 {
    RECLAIM_OPEN_EPOCH.fetch_add(1, Ordering::SeqCst) + 1
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_bump_sparse_reclaim_open_epoch() -> u64 {
    SPARSE_RECLAIM_OPEN_EPOCH.fetch_add(1, Ordering::SeqCst) + 1
}

struct SendAdapter {
    luid: (u32, i32),
    adapter: windows::Win32::Graphics::Dxgi::IDXGIAdapter3,
}
// DXGI adapter COM interfaces are free-threaded.
unsafe impl Send for SendAdapter {}

static ADAPTER_CACHE: Mutex<Option<SendAdapter>> = Mutex::new(None);

unsafe fn query_memory_sample(dev: &ID3D12Device) -> Option<MemorySample> {
    #[cfg(test)]
    {
        let test_val = TEST_USAGE_QUERY.with(|q| q.borrow_mut().as_mut().map(|f| f()));
        if let Some(val) = test_val {
            return val;
        }
    }
    use windows::Win32::Graphics::Dxgi::*;
    let luid = dev.GetAdapterLuid();
    let key = (luid.LowPart, luid.HighPart);
    let adapter = {
        let cached = ADAPTER_CACHE.lock().unwrap();
        cached.as_ref().filter(|c| c.luid == key).map(|c| c.adapter.clone())
    };
    let adapter = match adapter {
        Some(a) => a,
        None => {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
            let a: IDXGIAdapter3 = factory.EnumAdapterByLuid(luid).ok()?;
            *ADAPTER_CACHE.lock().unwrap() = Some(SendAdapter { luid: key, adapter: a.clone() });
            a
        }
    };
    let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    if adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local).is_err() {
        let mut cached = ADAPTER_CACHE.lock().unwrap();
        if cached.as_ref().is_some_and(|c| c.luid == key) {
            *cached = None;
        }
        return None;
    }
    let mut non_local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let (non_local_usage, non_local_os_budget) =
        if adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut non_local).is_ok() {
            (non_local.CurrentUsage, non_local.Budget)
        } else {
            (0, 0)
        };
    Some(MemorySample {
        local_usage: local.CurrentUsage,
        local_os_budget: local.Budget,
        non_local_usage,
        non_local_os_budget,
    })
}

struct SendDevice(ID3D12Device);
// D3D12 devices are free-threaded COM objects.
unsafe impl Send for SendDevice {}

static LAST_DEVICE_RAW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LAST_DEVICE: Mutex<Option<SendDevice>> = Mutex::new(None);

fn remember_device(dev: &ID3D12Device) {
    let raw = dev.as_raw() as usize;
    if raw == 0 || LAST_DEVICE_RAW.load(Ordering::Acquire) == raw {
        return;
    }
    let old = {
        let mut guard = LAST_DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        LAST_DEVICE_RAW.store(raw, Ordering::Release);
        guard.replace(SendDevice(dev.clone()))
    };
    drop(old);
}

fn observe_device() -> Option<ID3D12Device> {
    if LAST_DEVICE_RAW.load(Ordering::Acquire) != 0 {
        if let Ok(guard) = LAST_DEVICE.try_lock() {
            if let Some(dev) = guard.as_ref() {
                return Some(dev.0.clone());
            }
        }
    }
    #[cfg(not(test))]
    {
        let raw = super::super::real::device_raw();
        if !raw.is_null() {
            return unsafe { ID3D12Device::from_raw_borrowed(&raw).cloned() };
        }
    }
    None
}

struct ReclaimRequest {
    dev: SendDevice,
    before: MemorySample,
    alloc_bytes: u64,
    config: BudgetConfig,
    reason: RefusalReason,
}

struct PollTarget {
    dev: SendDevice,
    config: BudgetConfig,
    /// Snapshot of `POLL_REFUSAL_SEQ` last observed by the worker (prevents disarming across a
    /// concurrent refusal that took the `POLL_ARMED` fast path).
    last_refusal_seq: u64,
    /// Quiet poll ticks elapsed while `!any_pending_retries()` and `POLL_REFUSAL_SEQ` did not move.
    idle_ticks: u8,
}

struct ReclaimSignalState {
    req: Option<ReclaimRequest>,
    poll: Option<PollTarget>,
}

struct ReclaimSignal {
    state: Mutex<ReclaimSignalState>,
    /// Process-lifetime Win32 auto-reset Event handle (`HANDLE as usize`), signaled both by
    /// `signal_reclaim_worker` and lock-freely from `notify_os_trim` (inside WDDM's
    /// `ID3D12Device15` trim callback). `0` only if `CreateEventW` failed (falls back to `cv`).
    wake_event: usize,
    cv: Condvar,
}

static POLL_ARMED: AtomicBool = AtomicBool::new(false);
static POLL_REFUSAL_SEQ: AtomicU64 = AtomicU64::new(0);

/// Lock-free signaling state for WDDM `ID3D12Device15::RegisterTrimNotificationCallback`.
/// Updated strictly with atomics inside the OS callback; never acquires any lock or calls D3D12.
static OS_TRIM_WAKE_EVENT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static OS_TRIM_PENDING: AtomicBool = AtomicBool::new(false);
static OS_TRIM_PENDING_FLAGS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static OS_TRIM_PENDING_BYTES: AtomicU64 = AtomicU64::new(0);
static OS_TRIM_COUNT: AtomicU64 = AtomicU64::new(0);
static OS_TRIM_LAST_FLAGS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static OS_TRIM_HANDLED_COUNT: AtomicU64 = AtomicU64::new(0);

/// Non-blocking, lock-free wakeup invoked from `ID3D12Device15`'s WDDM trim notification callback
/// (`D3D12_PFN_TRIM_NOTIFICATION_CALLBACK`).
///
/// Never acquires any lock, allocates memory, logs, or calls D3D12/DXGI on the callback thread.
/// Records the OS trim signal atomically and sets `ucl-local-reclaim`'s Win32 auto-reset Event so
/// proactive VRAM reclamation runs asynchronously before WDDM pages allocations over PCIe.
pub(in crate::hle::d3d12x) fn notify_os_trim(flags: u32, num_bytes_to_trim: u64) {
    OS_TRIM_COUNT.fetch_add(1, Ordering::Relaxed);
    OS_TRIM_LAST_FLAGS.store(flags, Ordering::Relaxed);
    // `RESTART_PERIODIC_TRIM` (0x2) alone only resets periodic trim tracking; wake reclaim when
    // `PERIODIC_TRIM` (0x1) or `TRIM_TO_BUDGET` (0x4) is set, bytes are requested, or flags == 0.
    let actionable = (flags & (0x1 | 0x4)) != 0 || num_bytes_to_trim > 0 || flags == 0;
    if !actionable {
        return;
    }
    OS_TRIM_PENDING_FLAGS.fetch_or(flags, Ordering::AcqRel);
    let mut prev = OS_TRIM_PENDING_BYTES.load(Ordering::Relaxed);
    while num_bytes_to_trim > prev {
        match OS_TRIM_PENDING_BYTES.compare_exchange_weak(
            prev,
            num_bytes_to_trim,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(cur) => prev = cur,
        }
    }
    // Dekker pair with `reclaim_signal()` initialization: store `OS_TRIM_PENDING` before loading
    // `OS_TRIM_WAKE_EVENT` so a callback racing with worker startup never loses a wakeup.
    OS_TRIM_PENDING.store(true, Ordering::SeqCst);
    let ev = OS_TRIM_WAKE_EVENT.load(Ordering::SeqCst);
    if ev != 0 {
        // SAFETY: `ev` is a valid process-lifetime Win32 auto-reset Event handle from `CreateEventW`.
        unsafe {
            windows_sys::Win32::System::Threading::SetEvent(ev as _);
        }
    }
}

/// Ensure `ucl-local-reclaim` is started and holds `dev` so future lock-free WDDM trim callbacks
/// can wake it immediately without spawning threads or taking locks inside the OS callback.
pub(in crate::hle::d3d12x) fn arm_os_trim_worker(dev: &ID3D12Device) {
    remember_device(dev);
    let _ = reclaim_signal();
    let _ = ensure_reclaim_worker();
}

/// Lock-free WDDM trim notification telemetry: `(callbacks_received, last_flags, worker_passes_handled)`.
pub fn os_trim_stats() -> (u64, u32, u64) {
    (
        OS_TRIM_COUNT.load(Ordering::Acquire),
        OS_TRIM_LAST_FLAGS.load(Ordering::Acquire),
        OS_TRIM_HANDLED_COUNT.load(Ordering::Acquire),
    )
}

thread_local! {
    /// True on `ucl-local-reclaim` while running timer-poll retries: `check()` must neither clear
    /// `reclaim_blocked_at` nor request a new `reclaim_under_pressure` from a poll-driven retry.
    static IN_POLL_RETRY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct PollRetryGuard(bool);

impl PollRetryGuard {
    fn enter(active: bool) -> Self {
        let prev = if active { IN_POLL_RETRY.with(|c| c.replace(true)) } else { IN_POLL_RETRY.with(|c| c.get()) };
        Self(prev)
    }
}

impl Drop for PollRetryGuard {
    fn drop(&mut self) {
        IN_POLL_RETRY.with(|c| c.set(self.0));
    }
}

fn reclaim_signal() -> &'static ReclaimSignal {
    static SIGNAL: OnceLock<ReclaimSignal> = OnceLock::new();
    SIGNAL.get_or_init(|| {
        // SAFETY: creating an anonymous auto-reset Win32 Event with default security attributes.
        let wake_event = unsafe {
            windows_sys::Win32::System::Threading::CreateEventW(
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
            ) as usize
        };
        // Dekker pair with `notify_os_trim`: publish handle before checking `OS_TRIM_PENDING`.
        OS_TRIM_WAKE_EVENT.store(wake_event, Ordering::SeqCst);
        if wake_event != 0 && OS_TRIM_PENDING.load(Ordering::SeqCst) {
            unsafe {
                windows_sys::Win32::System::Threading::SetEvent(wake_event as _);
            }
        }
        ReclaimSignal {
            state: Mutex::new(ReclaimSignalState { req: None, poll: None }),
            wake_event,
            cv: Condvar::new(),
        }
    })
}

fn any_pending_retries() -> bool {
    super::super::placements::has_pending_remaps()
        || super::super::title_textures::has_pending_remaps()
        || super::super::sparse::has_owed_buffers()
}

#[cfg(test)]
static TEST_OPEN_RETRIES_FINISHED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(super) fn test_open_retries_finished() -> u64 {
    TEST_OPEN_RETRIES_FINISHED.load(Ordering::Acquire)
}

fn run_budget_open_retries(config: BudgetConfig, retry_pages: bool, retry_sparse: bool, from_poll: bool) {
    let _poll_guard = PollRetryGuard::enter(from_poll);
    #[cfg(test)]
    let _worker_budget = {
        let has_poll_hook = TEST_POLL_USAGE_HOOK.lock().unwrap_or_else(|e| e.into_inner()).is_some();
        let query = has_poll_hook.then(|| {
            Box::new(|| {
                let g = TEST_POLL_USAGE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
                g.as_ref().and_then(|f| f())
            }) as Box<dyn FnMut() -> Option<MemorySample>>
        });
        set_test_residency_budget(config, query)
    };
    #[cfg(not(test))]
    let _ = config;
    // Usage dropped below the ceilings for each kind: bump its Dekker epoch strictly BEFORE
    // scanning its pending queue while holding zero UCL locks.
    if retry_pages {
        RECLAIM_OPEN_EPOCH.fetch_add(1, Ordering::SeqCst);
        super::super::placements::retry_pending_remaps();
        super::super::title_textures::retry_pending_remaps();
    }
    if retry_sparse {
        SPARSE_RECLAIM_OPEN_EPOCH.fetch_add(1, Ordering::SeqCst);
        super::super::sparse::retry_owed_buffers(true);
    }
    #[cfg(test)]
    TEST_OPEN_RETRIES_FINISHED.fetch_add(1, Ordering::Release);
}

enum WorkerWake {
    Request(ReclaimRequest),
    OsTrim {
        flags: u32,
        num_bytes_to_trim: u64,
    },
    Poll {
        dev: SendDevice,
        config: BudgetConfig,
    },
    Disarm,
}

fn ensure_reclaim_worker() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| {
        match std::thread::Builder::new().name("ucl-local-reclaim".into()).spawn(reclaim_worker_loop) {
            Ok(_) => true,
            Err(e) => {
                crate::xlog_warn!("D3D12.X: could not start ucl-local-reclaim thread ({e})");
                false
            }
        }
    })
}

/// Local VRAM bytes needed by a pressure reclaim pass to clear the triggering budget refusal.
pub(super) fn local_reclaim_need_bytes(
    before: MemorySample,
    in_flight: u64,
    alloc_bytes: u64,
    config: BudgetConfig,
    reason: RefusalReason,
) -> u64 {
    match reason {
        RefusalReason::Local { local_usage, local_budget } => local_usage
            .saturating_add(alloc_bytes)
            .saturating_sub(local_budget),
        RefusalReason::TotalResidency { total_usage, effective_ceiling, .. } => {
            let total_need = total_usage
                .saturating_add(alloc_bytes)
                .saturating_sub(effective_ceiling);
            let local_need = effective_local_ceiling(before, config).map_or(0, |ceiling| {
                before
                    .local_usage
                    .saturating_add(in_flight)
                    .saturating_add(alloc_bytes)
                    .saturating_sub(ceiling)
            });
            total_need.max(local_need)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reclaim_scope_for_sample(
    is_uma: bool,
    before: MemorySample,
    in_flight: u64,
    alloc_bytes: u64,
    config: BudgetConfig,
    reason: RefusalReason,
    host_avail_phys: Option<u64>,
    hard_total_active: bool,
) -> super::ReclaimScope {
    if is_uma {
        return super::ReclaimScope::ALL;
    }
    let non_local_headroom = before.non_local_os_budget.saturating_sub(before.non_local_usage);
    let mut scope = super::ReclaimScope::from_pressure(
        non_local_headroom,
        host_avail_phys.unwrap_or(u64::MAX),
        reason,
    );
    if hard_total_active || !total_residency_fits(before, in_flight, alloc_bytes, config) {
        scope.non_local = true;
    }
    scope
}

/// Pure helper resolving segment scope for a soft `budget_refused_bind` reclaim from actual
/// segment budgets and host-RAM / commit headroom (strictly independent of L0 cap withholding in
/// `fallback_heap_properties`, which also sets its third return flag when `live_l0 >= cap`).
pub(super) fn soft_reclaim_scope_for_sample(
    is_uma: bool,
    sample: Option<MemorySample>,
    in_flight: u64,
    alloc_bytes: u64,
    config: BudgetConfig,
    host_mem: Option<HostMemoryAvail>,
    hard_total_active: bool,
    non_local_low_flag: bool,
) -> super::ReclaimScope {
    if is_uma {
        return super::ReclaimScope::ALL;
    }
    let host_phys_low = host_mem.is_some_and(|m| m.avail_phys < super::HOST_RAM_STAGING_KEEP_FLOOR);
    let host_commit_low = host_mem.is_some_and(|m| m.avail_commit < HARD_COMMIT_LOW_BYTES);
    let sample_non_local_low = sample.is_some_and(|s| {
        s.non_local_os_budget > 0
            && s.non_local_os_budget.saturating_sub(s.non_local_usage)
                < super::NON_LOCAL_STAGING_KEEP_HEADROOM
    });
    let sample_total_over = sample.is_some_and(|s| !total_residency_fits(s, in_flight, alloc_bytes, config));
    let non_local_pressure = hard_total_active
        || host_commit_low
        || sample_total_over
        || if sample.is_some() { sample_non_local_low } else { non_local_low_flag };
    super::ReclaimScope {
        local: true,
        non_local: non_local_pressure,
        host_ram: host_phys_low,
    }
}

/// Choose the reclaim segment scope for a soft `budget_refused_bind` reclaim (non-OOM).
/// Keeps non-local `UPLOAD` staging rings warm (`local-only`) on discrete GPUs whenever actual
/// combined OS residency fits, non-local headroom is healthy (`>= 512 MiB`), and host physical
/// RAM (`>= 256 MiB`, `HOST_RAM_STAGING_KEEP_FLOOR`) + system commit (`>= 2048 MiB`) hold.
pub(super) unsafe fn soft_reclaim_scope(dev: &ID3D12Device, alloc_bytes: u64) -> super::ReclaimScope {
    let is_uma = device_is_uma(dev);
    if is_uma {
        return super::ReclaimScope::ALL;
    }
    let now = Instant::now();
    let config = configured_config();
    let (cached_sample, in_flight) = TRACKER
        .try_lock()
        .ok()
        .map_or((None, 0), |t| {
            let fresh = t
                .cached
                .filter(|c| now.saturating_duration_since(c.at) < CACHE_TTL)
                .map(|c| c.sample);
            (fresh, t.in_flight_bytes)
        });
    let sample = cached_sample.or_else(|| query_memory_sample(dev));
    soft_reclaim_scope_for_sample(
        false,
        sample,
        in_flight,
        alloc_bytes,
        config,
        cached_host_memory_avail(now),
        hard_total_pressure_active(),
        non_local_headroom_low(),
    )
}

unsafe fn reclaim_scope_for_request(
    dev: &ID3D12Device,
    before: MemorySample,
    in_flight: u64,
    alloc_bytes: u64,
    config: BudgetConfig,
    reason: RefusalReason,
) -> super::ReclaimScope {
    reclaim_scope_for_sample(
        device_is_uma(dev),
        before,
        in_flight,
        alloc_bytes,
        config,
        reason,
        cached_host_avail_phys(),
        hard_total_pressure_active(),
    )
}

/// Bounded upfront `view-at` sweep run on `ucl-local-reclaim` strictly BEFORE
/// `reclaim_under_pressure_scoped_with_need` on `local-only` passes so unreferenced `no descriptor`
/// `view-at` textures (both `Pages`-backed and `CUSTOM(L0)` / committed) drop and flush into
/// `late_release` BEFORE `barrier_cutoff` and `force_reclaim_before_class` run, allowing emptied
/// pool heaps to seal in the same pass and relieving `live_l0_bytes` immediately.
unsafe fn pre_sweep_view_at_for_local_reclaim(scope: super::ReclaimScope) -> u64 {
    if !scope.local
        || scope.trims_non_local()
        || !hard_reclaim_enabled()
        || !super::super::real::view_at_release_active()
    {
        return 0;
    }
    let (swept, bytes) = super::super::real::sweep_view_at_under_pressure_bounded(
        PROACTIVE_VIEW_AT_OVER_IDLE,
        super::super::real::VIEW_AT_HARD_SWEEP_BATCH / 2,
        true,
        Some(Instant::now() + Duration::from_millis(12)),
    );
    if swept > 0 {
        super::super::late_release::flush_wait_bounded(
            Duration::ZERO,
            Instant::now() + Duration::from_millis(5),
        );
        record_hard_reclaim(false, 0, swept as u64, bytes, 0, 0);
    }
    bytes
}

fn reclaim_worker_loop() {
    let sig = reclaim_signal();
    let mut last_small_retry: Option<Instant> = None;
    let mut os_trim_backoff = OsTrimBackoffState::default();
    let mut poll_deadline: Option<Instant> = None;
    loop {
        let mut dropped_poll: Option<PollTarget> = None;
        let wake = {
            let mut st = sig.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(req) = st.req.take() {
                    poll_deadline = None;
                    break WorkerWake::Request(req);
                }
                if OS_TRIM_PENDING.swap(false, Ordering::SeqCst) {
                    poll_deadline = None;
                    let flags = OS_TRIM_PENDING_FLAGS.swap(0, Ordering::AcqRel);
                    let num_bytes_to_trim = OS_TRIM_PENDING_BYTES.swap(0, Ordering::AcqRel);
                    break WorkerWake::OsTrim { flags, num_bytes_to_trim };
                }
                if st.poll.is_some() {
                    let seq_now = POLL_REFUSAL_SEQ.load(Ordering::Acquire);
                    let has_pending = any_pending_retries();
                    if has_pending {
                        if let Some(p) = st.poll.as_mut() {
                            p.last_refusal_seq = seq_now;
                            p.idle_ticks = 0;
                        }
                    } else if let Some(p) = st.poll.as_mut() {
                        if seq_now != p.last_refusal_seq {
                            p.last_refusal_seq = seq_now;
                            p.idle_ticks = 0;
                        } else if p.idle_ticks >= 2 {
                            // Dekker pair with `signal_reclaim_worker`: disarm `POLL_ARMED` before
                            // re-checking `POLL_REFUSAL_SEQ` and pending queues so no concurrent
                            // refusal taking the fast path can leave the worker asleep.
                            POLL_ARMED.store(false, Ordering::SeqCst);
                            let seq_after = POLL_REFUSAL_SEQ.load(Ordering::SeqCst);
                            if seq_after != p.last_refusal_seq || any_pending_retries() {
                                p.last_refusal_seq = seq_after;
                                p.idle_ticks = 0;
                                POLL_ARMED.store(true, Ordering::SeqCst);
                            } else {
                                dropped_poll = st.poll.take();
                                poll_deadline = None;
                                break WorkerWake::Disarm;
                            }
                        }
                    }
                    let interval = pending_poll_interval();
                    let now = Instant::now();
                    let max_deadline = now + interval;
                    let deadline = poll_deadline.map_or(max_deadline, |d| d.min(max_deadline));
                    poll_deadline = Some(deadline);
                    let rem = deadline.saturating_duration_since(now);
                    let timed_out = if sig.wake_event != 0 {
                        drop(st);
                        let wait_ms = rem.as_millis().min((u32::MAX - 1) as u128) as u32;
                        let w = unsafe {
                            windows_sys::Win32::System::Threading::WaitForSingleObject(
                                sig.wake_event as _,
                                wait_ms,
                            )
                        };
                        st = sig.state.lock().unwrap_or_else(|e| e.into_inner());
                        w == windows_sys::Win32::Foundation::WAIT_TIMEOUT || Instant::now() >= deadline
                    } else {
                        let (guard, timeout) = sig
                            .cv
                            .wait_timeout(st, rem)
                            .unwrap_or_else(|e| e.into_inner());
                        st = guard;
                        timeout.timed_out() || Instant::now() >= deadline
                    };
                    if let Some(req) = st.req.take() {
                        poll_deadline = None;
                        break WorkerWake::Request(req);
                    }
                    if OS_TRIM_PENDING.swap(false, Ordering::SeqCst) {
                        poll_deadline = None;
                        let flags = OS_TRIM_PENDING_FLAGS.swap(0, Ordering::AcqRel);
                        let num_bytes_to_trim = OS_TRIM_PENDING_BYTES.swap(0, Ordering::AcqRel);
                        break WorkerWake::OsTrim { flags, num_bytes_to_trim };
                    }
                    if timed_out {
                        poll_deadline = None;
                        let seq_now = POLL_REFUSAL_SEQ.load(Ordering::Acquire);
                        if any_pending_retries() {
                            if let Some(p) = st.poll.as_mut() {
                                p.last_refusal_seq = seq_now;
                                p.idle_ticks = 0;
                                break WorkerWake::Poll {
                                    dev: SendDevice(p.dev.0.clone()),
                                    config: p.config,
                                };
                            }
                        } else if let Some(p) = st.poll.as_mut() {
                            if seq_now != p.last_refusal_seq {
                                p.last_refusal_seq = seq_now;
                                p.idle_ticks = 0;
                            } else {
                                p.idle_ticks = p.idle_ticks.saturating_add(1);
                            }
                        }
                    }
                } else {
                    poll_deadline = None;
                    POLL_ARMED.store(false, Ordering::SeqCst);
                    if sig.wake_event != 0 {
                        drop(st);
                        unsafe {
                            windows_sys::Win32::System::Threading::WaitForSingleObject(
                                sig.wake_event as _,
                                windows_sys::Win32::System::Threading::INFINITE,
                            );
                        }
                        st = sig.state.lock().unwrap_or_else(|e| e.into_inner());
                    } else {
                        st = sig.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                }
            }
        };

        drop(dropped_poll);

        match wake {
            WorkerWake::Disarm => continue,
            WorkerWake::OsTrim { flags, num_bytes_to_trim } => {
                let is_budget_trim = (flags & 0x4) != 0; // D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET
                let now = Instant::now();
                let (cur_reset_epoch, cur_committed_seq, cached_local) = {
                    let tracker = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
                    (
                        tracker
                            .reclaim_backoff_reset_epoch()
                            .wrapping_add(OS_TRIM_BACKOFF_RESET_EPOCH.load(Ordering::Acquire)),
                        tracker.committed_bytes_seq,
                        tracker.cached.map(|c| c.sample.local_usage),
                    )
                };
                os_trim_backoff.sync_reset_signals(cur_reset_epoch, cur_committed_seq, cached_local);
                let mut pre_probed_before: Option<MemorySample> = None;
                let mut run_reclaim = os_trim_backoff.should_run(now, is_budget_trim);
                let mut dev_opt = None;
                if !run_reclaim && os_trim_backoff.should_probe_fresh_sample(now, is_budget_trim) {
                    #[cfg(test)]
                    let has_test_hook = TEST_RECLAIM_HOOK
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_some();
                    #[cfg(not(test))]
                    let has_test_hook = false;
                    if !has_test_hook {
                        if let Some(dev) = observe_device() {
                            let config = configured_config();
                            let fresh = unsafe { query_memory_sample(&dev) };
                            if let Some(s) = fresh {
                                let _ = update_hard_pressure(s, config);
                                {
                                    let mut tracker = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
                                    tracker.cached = Some(CachedSample {
                                        sample: s,
                                        at: Instant::now(),
                                        estimated: false,
                                    });
                                    tracker.note_poll_under_ceiling(s, config);
                                }
                                match os_trim_backoff.apply_fresh_probe(s, config) {
                                    FreshProbeAction::RecoveredUnderCeiling => {}
                                    FreshProbeAction::SpikeDetected => {
                                        pre_probed_before = Some(s);
                                        run_reclaim = os_trim_backoff.should_run(now, is_budget_trim);
                                    }
                                    FreshProbeAction::StayInBackoff => {}
                                }
                            }
                            if run_reclaim {
                                dev_opt = Some(dev);
                            }
                        }
                    }
                }
                if run_reclaim {
                    if let Some(dev) = dev_opt.or_else(observe_device) {
                        #[cfg(test)]
                        let hooked = {
                            let hook = TEST_RECLAIM_HOOK.lock().unwrap_or_else(|e| e.into_inner()).clone();
                            hook.map(|h| {
                                let sample = TRACKER
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .cached
                                    .map(|c| c.sample)
                                    .unwrap_or_default();
                                h.lock().unwrap_or_else(|e| e.into_inner())(
                                    std::thread::current().id(),
                                    sample,
                                    num_bytes_to_trim,
                                )
                            })
                        };
                        #[cfg(not(test))]
                        let hooked: Option<Option<MemorySample>> = None;

                        match hooked {
                            Some(_) => {
                                #[cfg(test)]
                                os_trim_backoff.record_test_hook_run(Instant::now());
                            }
                            None => unsafe {
                                let config = configured_config();
                                let before = pre_probed_before.or_else(|| query_memory_sample(&dev));
                                if let Some(s) = before {
                                    let _ = update_hard_pressure(s, config);
                                }
                                let is_uma = device_is_uma(&dev);
                                let non_local_low = before.is_some_and(|s| {
                                    s.non_local_os_budget > 0
                                        && s.non_local_os_budget.saturating_sub(s.non_local_usage)
                                            < super::NON_LOCAL_STAGING_KEEP_HEADROOM
                                });
                                let host_low = cached_host_avail_phys()
                                    .is_some_and(|p| p < super::HOST_RAM_STAGING_KEEP_FLOOR);
                                let scope = if is_uma {
                                    super::ReclaimScope::ALL
                                } else if is_budget_trim {
                                    super::ReclaimScope {
                                        local: true,
                                        non_local: hard_total_pressure_active() || non_local_low,
                                        host_ram: host_low,
                                    }
                                } else {
                                    super::ReclaimScope {
                                        local: true,
                                        non_local: false,
                                        host_ram: false,
                                    }
                                };
                                if is_budget_trim && os_trim_backoff.zero_yield_streak() == 0 {
                                    TRACKER.lock().unwrap_or_else(|e| e.into_inner()).reset_reclaim_backoff();
                                }
                                let over_need = before
                                    .and_then(|s| {
                                        effective_local_ceiling(s, config)
                                            .map(|c| s.local_usage.saturating_sub(c))
                                    })
                                    .unwrap_or(0);
                                let local_need = if is_budget_trim
                                    || local_over_budget_active()
                                    || hard_reclaim_active()
                                {
                                    num_bytes_to_trim.max(over_need).max(1)
                                } else {
                                    num_bytes_to_trim
                                };
                                let local = {
                                    let _stall_hold = super::super::present::stall_hold();
                                    let pre_va = pre_sweep_view_at_for_local_reclaim(scope);
                                    super::reclaim_under_pressure_scoped_with_cause(
                                        &dev,
                                        dev.as_raw() as usize,
                                        scope,
                                        local_need,
                                        super::ReclaimCause::OsTrim,
                                    )
                                    .with_pre_sweep(pre_va)
                                };
                                let after = query_memory_sample(&dev);
                                if let Some(s) = after {
                                    let _ = update_hard_pressure(s, config);
                                }
                                let (after_reset_epoch, after_committed_seq) = {
                                    let mut tracker = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some(s) = after {
                                        tracker.cached = Some(CachedSample {
                                            sample: s,
                                            at: Instant::now(),
                                            estimated: false,
                                        });
                                        tracker.note_poll_under_ceiling(s, config);
                                    } else {
                                        tracker.invalidate_cache();
                                    }
                                    (
                                        tracker
                                            .reclaim_backoff_reset_epoch()
                                            .wrapping_add(OS_TRIM_BACKOFF_RESET_EPOCH.load(Ordering::Acquire)),
                                        tracker.committed_bytes_seq,
                                    )
                                };
                                let measured_drop = before
                                    .zip(after)
                                    .map_or(0, |(b, a)| b.local_usage.saturating_sub(a.local_usage));
                                let effective_freed = local.background_hint.max(measured_drop);
                                let still_over = after.is_none_or(|s| {
                                    (s.local_os_budget > 0 && s.local_usage > s.local_os_budget)
                                        || evaluate_local_over_budget(s, config)
                                });
                                os_trim_backoff.record_outcome(
                                    Instant::now(),
                                    still_over,
                                    effective_freed,
                                    after.map(|s| s.local_usage),
                                    after_reset_epoch,
                                    after_committed_seq,
                                );
                                crate::xlog_info!(
                                    "D3D12.X: OS trim reclaim (flags={flags:#x}, requested={} MB, scope={}) freed {} MB local",
                                    num_bytes_to_trim >> 20,
                                    scope.label(),
                                    local.reported >> 20,
                                );
                            },
                        }
                        drop(dev);
                    }
                }
                OS_TRIM_HANDLED_COUNT.fetch_add(1, Ordering::AcqRel);
                #[cfg(test)]
                notify_test_os_trim_handled();
            }
            WorkerWake::Request(req) => {
                TRACKER.lock().unwrap_or_else(|e| e.into_inner()).mark_reclaim_started();
                struct InFlightGuard {
                    active: bool,
                }
                impl Drop for InFlightGuard {
                    fn drop(&mut self) {
                        if self.active {
                            TRACKER.lock().unwrap_or_else(|e| e.into_inner()).clear_reclaim_flags();
                        }
                        #[cfg(test)]
                        notify_test_reclaim_finished();
                    }
                }
                let mut guard = InFlightGuard { active: true };

                // Run with NO UCL locks held (never `PAGES`, `sparse::STATE`, `placements::REGISTRY`,
                // `ARENAS`, `TEXTURES`, or any queue lease).
                let (after, committed_before_query, local_reclaimed_bytes) = {
                    #[cfg(test)]
                    let hooked = {
                        let hook = TEST_RECLAIM_HOOK.lock().unwrap_or_else(|e| e.into_inner()).clone();
                        hook.map(|h| {
                            let seq = TRACKER.lock().unwrap_or_else(|e| e.into_inner()).committed_bytes_seq;
                            (
                                h.lock().unwrap_or_else(|e| e.into_inner())(std::thread::current().id(), req.before, req.alloc_bytes),
                                seq,
                                0u64,
                            )
                        })
                    };
                    #[cfg(not(test))]
                    let hooked: Option<(Option<MemorySample>, u64, u64)> = None;

                    match hooked {
                        Some(simulated) => simulated,
                        None => unsafe {
                            let in_flight = TRACKER.lock().unwrap_or_else(|e| e.into_inner()).in_flight_bytes();
                            let scope = reclaim_scope_for_request(
                                &req.dev.0,
                                req.before,
                                in_flight,
                                req.alloc_bytes,
                                req.config,
                                req.reason,
                            );
                            let local_need = local_reclaim_need_bytes(
                                req.before,
                                in_flight,
                                req.alloc_bytes,
                                req.config,
                                req.reason,
                            );
                            let local_freed = {
                                let _stall_hold = super::super::present::stall_hold();
                                let pre_va = pre_sweep_view_at_for_local_reclaim(scope);
                                super::reclaim_under_pressure_scoped_with_cause(
                                    &req.dev.0,
                                    req.dev.0.as_raw() as usize,
                                    scope,
                                    local_need,
                                    super::ReclaimCause::Worker,
                                )
                                .with_pre_sweep(pre_va)
                                .background_hint
                            };
                            let seq = TRACKER.lock().unwrap_or_else(|e| e.into_inner()).committed_bytes_seq;
                            (query_memory_sample(&req.dev.0), seq, local_freed)
                        },
                    }
                };
                let (freed, after_effective, in_flight) = {
                    let mut tracker = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
                    let (freed, effective_after) = tracker.finish_reclaim_sample_since_with_reported(
                        Instant::now(),
                        req.before,
                        req.alloc_bytes,
                        req.config,
                        req.reason,
                        after,
                        committed_before_query,
                        local_reclaimed_bytes,
                    );
                    (freed, effective_after, tracker.in_flight_bytes())
                };
                if let Some(after_sample) = after_effective {
                    let after_level = update_hard_pressure(after_sample, req.config);
                    if matches!(after_level, HardPressureLevel::TotalNearOsBudget | HardPressureLevel::Both) {
                        TRACKER.lock().unwrap_or_else(|e| e.into_inner()).reset_reclaim_backoff();
                    }
                }
                guard.active = false;
                let budget_open = after_effective.is_some_and(|after_sample| {
                    should_open_budget_retries(
                        req.before,
                        with_in_flight(after_sample, in_flight),
                        req.alloc_bytes,
                        req.config,
                        req.reason,
                    )
                });
                let req_config = req.config;
                if let Some(after_sample) = after_effective {
                    crate::xlog_info!(
                        "D3D12.X: residency reclaim ({}) freed {} MB (local {} -> {} MB, non-local {} -> {} MB, total {} -> {} MB, ceiling {} MB)",
                        req.reason.kind_label(),
                        freed >> 20,
                        req.before.local_usage >> 20,
                        after_sample.local_usage >> 20,
                        req.before.non_local_usage >> 20,
                        after_sample.non_local_usage >> 20,
                        req.before.total_usage() >> 20,
                        after_sample.total_usage() >> 20,
                        req.reason.ceiling_bytes() >> 20,
                    );
                } else {
                    crate::xlog_info!(
                        "D3D12.X: residency reclaim ({}) finished; post-reclaim DXGI query unavailable (before local {} MB, non-local {} MB, ceiling {} MB)",
                        req.reason.kind_label(),
                        req.before.local_usage >> 20,
                        req.before.non_local_usage >> 20,
                        req.reason.ceiling_bytes() >> 20,
                    );
                }
                // Release the cloned `ID3D12Device` before retrying deferred remaps or sleeping.
                drop(req);
                if budget_open {
                    run_budget_open_retries(req_config, true, true, false);
                } else if super::super::title_textures::has_small_pending_level_retries() {
                    let free_tiles = super::pages_evictable_free_tiles();
                    if free_tiles > 0
                        && super::super::title_textures::retry_small_pending_level_retries(free_tiles) > 0
                    {
                        last_small_retry = Some(Instant::now());
                    }
                }
                // `guard` drops here, notifying test waiters strictly after `finish_reclaim_sample` and
                // post-reclaim retries complete.
                drop(guard);
            }
            WorkerWake::Poll { dev, config } => {
                // Lightweight sample-only check while pending retries exist so entries recover even
                // if usage drops later with no further budget refusals. Never clears the reclaim
                // cooldown and never triggers `reclaim_under_pressure`; each pending kind is
                // checked against its own pool heap size and all active ceilings.
                let committed_before_poll = TRACKER.lock().unwrap_or_else(|e| e.into_inner()).committed_bytes_seq;
                let sample = {
                    #[cfg(test)]
                    let test_poll = {
                        let polled = {
                            let poll_hook = TEST_POLL_USAGE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
                            poll_hook.as_ref().map(|f| f())
                        };
                        if let Some(v) = polled {
                            Some(v)
                        } else if TEST_RECLAIM_HOOK.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                            // Do not query live DXGI while a test reclaim hook is mocking usage.
                            Some(None)
                        } else {
                            None
                        }
                    };
                    #[cfg(not(test))]
                    let test_poll: Option<Option<MemorySample>> = None;

                    match test_poll {
                        Some(v) => v,
                        None => unsafe { query_memory_sample(&dev.0) },
                    }
                };
                drop(dev);
                let (observed, in_flight) = {
                    let mut tracker = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
                    let obs = tracker.apply_poll_sample_since(Instant::now(), sample, committed_before_poll);
                    if let Some(s) = obs {
                        tracker.note_poll_under_ceiling(s, config);
                    }
                    (obs, tracker.in_flight_bytes())
                };
                if let Some(sample) = observed {
                    let _ = update_hard_pressure(sample, config);
                }
                // Fast atomic no-op when no pending-remap entry was retired or shadowed since the
                // last poll; when stale entries exist, drop only those exact `(res, pgen)` pairs
                // before checking whether any live pages-pool remap still needs retrying.
                super::super::title_textures::prune_stale_pending_remaps();
                let pages_pending = super::super::placements::has_pending_remaps()
                    || super::super::title_textures::has_pending_remaps();
                let sparse_pending = super::super::sparse::has_owed_buffers();
                let (pages_fit, sparse_fit) = match observed {
                    Some(sample) => {
                        let effective = with_in_flight(sample, in_flight);
                        (
                            pages_pending && check_ceilings(effective, super::pages_pool_heap_bytes(), config).is_none(),
                            sparse_pending && check_ceilings(effective, super::super::sparse::pool_heap_bytes(), config).is_none(),
                        )
                    }
                    None => (false, false),
                };
                if pages_fit || sparse_fit {
                    run_budget_open_retries(config, pages_fit, sparse_fit, true);
                }
                if !pages_fit
                    && super::super::title_textures::has_small_pending_level_retries()
                    && last_small_retry.is_none_or(|t| t.elapsed() >= RECLAIM_COOLDOWN)
                {
                    let free_tiles = super::pages_evictable_free_tiles();
                    if free_tiles > 0
                        && super::super::title_textures::retry_small_pending_level_retries(free_tiles) > 0
                    {
                        last_small_retry = Some(Instant::now());
                    }
                }
            }
        }
    }
}

/// Non-blocking asynchronous wake of `ucl-local-reclaim` when proactive local pressure (e.g.
/// pre-soft-L0 spill) or acute host-RAM emergency (`avail_phys < HOST_RAM_EMERGENCY_BYTES`)
/// warrants background reclamation off the render thread. Uses `try_lock()` and respects the
/// tracker's active cooldown and in-flight guards so hot callers never block or storm the worker.
/// Returns `true` iff a reclaim wake was accepted and handed off to `ucl-local-reclaim`.
pub(super) fn request_async_reclaim(
    dev: &ID3D12Device,
    alloc_bytes: u64,
    host_ram_emergency: bool,
) -> bool {
    if IN_POLL_RETRY.with(|c| c.get()) {
        return false;
    }
    let config = configured_config();
    let now = Instant::now();
    let wake = match TRACKER.try_lock() {
        Ok(mut tracker) => {
            if tracker.reclaim_pending || tracker.reclaim_in_flight {
                None
            } else {
                let cooldown = if host_ram_emergency {
                    RECLAIM_COOLDOWN
                } else {
                    tracker.current_reclaim_cooldown()
                };
                let cooled = tracker
                    .reclaim_blocked_at
                    .is_none_or(|t| now.saturating_duration_since(t) >= cooldown);
                if !cooled {
                    None
                } else {
                    let sample = tracker.cached.map(|c| c.sample).unwrap_or_default();
                    let effective = with_in_flight(sample, tracker.in_flight_bytes);
                    let reason = check_ceilings(effective, alloc_bytes, config).unwrap_or_else(|| {
                        let budget = effective_local_ceiling(sample, config)
                            .or_else(|| (sample.local_os_budget > 0).then_some(sample.local_os_budget))
                            .unwrap_or(0);
                        RefusalReason::Local {
                            local_usage: effective.local_usage,
                            local_budget: budget,
                        }
                    });
                    tracker.reclaim_pending = true;
                    Some((sample, reason))
                }
            }
        }
        Err(_) => None,
    };
    if let Some((before, reason)) = wake {
        signal_reclaim_worker(dev, before, alloc_bytes.max(1), config, Some(reason))
    } else {
        false
    }
}

/// Arm `ucl-local-reclaim` for polling (and optionally queue an immediate reclaim pass) without
/// blocking or running any reclaim work on the calling thread.
fn signal_reclaim_worker(
    dev: &ID3D12Device,
    before: MemorySample,
    alloc_bytes: u64,
    config: BudgetConfig,
    reclaim_reason: Option<RefusalReason>,
) -> bool {
    remember_device(dev);
    let seq = POLL_REFUSAL_SEQ.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
    if reclaim_reason.is_none() && POLL_ARMED.load(Ordering::SeqCst) {
        return true;
    }
    if !ensure_reclaim_worker() {
        if reclaim_reason.is_some() {
            TRACKER.lock().unwrap_or_else(|e| e.into_inner()).clear_reclaim_flags();
        }
        return false;
    }
    let sig = reclaim_signal();
    let (old_poll, old_req) = {
        let mut st = sig.state.lock().unwrap_or_else(|e| e.into_inner());
        let old_poll = st.poll.replace(PollTarget {
            dev: SendDevice(dev.clone()),
            config,
            last_refusal_seq: seq,
            idle_ticks: 0,
        });
        POLL_ARMED.store(true, Ordering::SeqCst);
        let old_req = reclaim_reason.and_then(|reason| {
            st.req.replace(ReclaimRequest {
                dev: SendDevice(dev.clone()),
                before,
                alloc_bytes,
                config,
                reason,
            })
        });
        if sig.wake_event == 0 {
            sig.cv.notify_one();
        }
        (old_poll, old_req)
    };
    if sig.wake_event != 0 {
        unsafe {
            windows_sys::Win32::System::Threading::SetEvent(sig.wake_event as _);
        }
    }
    drop((old_poll, old_req));
    true
}

/// Refusal details returned by [`reserve`] after asynchronously waking `ucl-local-reclaim` when
/// appropriate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct BudgetRefusal {
    pub(in crate::hle::d3d12x) reason: RefusalReason,
    pub(in crate::hle::d3d12x) log_refusal: Option<RefusalLog>,
}

/// RAII pre-reservation of `reserved_bytes` against `TRACKER.in_flight_bytes` across an unlocked
/// `CreateHeap` call (or post-alloc-only commit handle when `UCL_LOCAL_BUDGET_PRERESERVE=0`).
///
/// - Calling [`commit`](Self::commit) atomically decrements `in_flight_bytes` by any reserved size
///   and records `actual_bytes` in the cached usage estimate in one `TRACKER` lock acquisition.
/// - Dropping without committing (e.g. if `CreateHeap` fails, returns early, or unwinds) rolls
///   back any pre-reserved `in_flight_bytes` automatically.
#[must_use = "dropping BudgetReservation immediately releases the pre-reserved budget"]
pub(in crate::hle::d3d12x) struct BudgetReservation {
    reserved_bytes: u64,
    record_on_commit: bool,
}

impl BudgetReservation {
    const fn noop() -> Self {
        Self { reserved_bytes: 0, record_on_commit: false }
    }

    const fn active(reserved_bytes: u64) -> Self {
        Self { reserved_bytes, record_on_commit: true }
    }

    const fn post_alloc_only() -> Self {
        Self { reserved_bytes: 0, record_on_commit: true }
    }

    /// Commit a completed allocation: decrements `in_flight_bytes` by any pre-reserved size and
    /// notes `actual_bytes` in one `TRACKER` lock acquisition.
    pub(in crate::hle::d3d12x) fn commit(mut self, actual_bytes: u64) {
        if !self.record_on_commit {
            return;
        }
        self.record_on_commit = false;
        let reserved = self.reserved_bytes;
        self.reserved_bytes = 0;
        let mut tracker = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
        if reserved > 0 {
            tracker.commit_reservation(reserved, actual_bytes);
        } else {
            tracker.note_alloc(actual_bytes);
        }
    }
}

impl Drop for BudgetReservation {
    fn drop(&mut self) {
        if self.reserved_bytes > 0 {
            let reserved = self.reserved_bytes;
            self.reserved_bytes = 0;
            TRACKER
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .cancel_reservation(reserved);
        }
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn in_flight_bytes_for_test() -> u64 {
    TRACKER.lock().unwrap_or_else(|e| e.into_inner()).in_flight_bytes()
}

unsafe fn evaluate_with_config(
    dev: &ID3D12Device,
    alloc_bytes: u64,
    config: BudgetConfig,
    reserve_on_allow: bool,
) -> CheckDecision {
    remember_device(dev);
    let suppress_reclaim = IN_POLL_RETRY.with(|c| c.get());
    let now = Instant::now();
    let (decision, committed_before) = {
        let mut tracker = TRACKER.lock().unwrap();
        match tracker.probe_cached(now, alloc_bytes, config, suppress_reclaim) {
            CachedProbe::Decided(d) => {
                if reserve_on_allow && matches!(d, CheckDecision::Allow) {
                    tracker.begin_reservation(alloc_bytes);
                }
                (Some(d), 0)
            }
            CachedProbe::NeedFreshQuery => (None, tracker.committed_bytes_seq),
        }
    };
    let decision = match decision {
        Some(d) => d,
        None => {
            let sample = query_memory_sample(dev);
            if let Some(s) = sample {
                let _ = update_hard_pressure(s, config);
            }
            let refreshed_at = Instant::now();
            let mut tracker = TRACKER.lock().unwrap();
            let d = tracker.apply_fresh_sample_since(
                refreshed_at,
                sample,
                alloc_bytes,
                config,
                suppress_reclaim,
                committed_before,
            );
            if reserve_on_allow && matches!(d, CheckDecision::Allow) {
                tracker.begin_reservation(alloc_bytes);
            }
            d
        }
    };
    if let CheckDecision::Refuse { before, reason, request_reclaim, .. } = decision {
        let reclaim_reason = (request_reclaim && !suppress_reclaim).then_some(reason);
        signal_reclaim_worker(dev, before, alloc_bytes, config, reclaim_reason);
    }
    decision
}

unsafe fn reserve_with(
    dev: &ID3D12Device,
    alloc_bytes: u64,
    config: BudgetConfig,
    prereserve: bool,
) -> Result<BudgetReservation, BudgetRefusal> {
    if !config.is_active() {
        return Ok(BudgetReservation::noop());
    }
    match evaluate_with_config(dev, alloc_bytes, config, prereserve) {
        CheckDecision::Allow => Ok(if prereserve {
            BudgetReservation::active(alloc_bytes)
        } else {
            BudgetReservation::post_alloc_only()
        }),
        CheckDecision::Refuse { reason, log_refusal, .. } => Err(BudgetRefusal { reason, log_refusal }),
    }
}

/// Atomically check active video-memory ceilings (including in-flight reservations unless
/// `UCL_LOCAL_BUDGET_PRERESERVE=0`) and reserve `alloc_bytes` before calling `CreateHeap`.
///
/// When `UCL_LOCAL_BUDGET_PRERESERVE=0`, bypasses `in_flight_bytes` pre-reservation and falls back
/// to the legacy ceiling check + post-alloc `note_alloc` on [`BudgetReservation::commit`].
///
/// Never holds `TRACKER`'s mutex across DXGI COM calls or `CreateHeap`, and never runs
/// `reclaim_under_pressure` inline on the calling thread (wakes `ucl-local-reclaim` asynchronously
/// on over-ceiling refusal).
pub(in crate::hle::d3d12x) unsafe fn reserve(
    dev: &ID3D12Device,
    alloc_bytes: u64,
) -> Result<BudgetReservation, BudgetRefusal> {
    reserve_with(dev, alloc_bytes, configured_config(), prereserve_enabled())
}

/// Like [`reserve`], but for the 1-tile coarsest packed mip tail of a brand-new lazy-level
/// texture (`finest_mapped_mip().is_none() && tiles_needed == 1`): if refused solely on the soft
/// local ceiling, permits dipping up to [`COARSE_TAIL_RESERVE_MAX_BYTES`] (`32 MiB`) over the soft
/// local ceiling while still strictly respecting OS hard local budget and total OS residency
/// (and leaving the background reclaim wake triggered by the soft refusal intact).
pub(in crate::hle::d3d12x) unsafe fn reserve_coarse_tail(
    dev: &ID3D12Device,
    alloc_bytes: u64,
) -> Result<BudgetReservation, BudgetRefusal> {
    let config = configured_config();
    let prereserve = prereserve_enabled();
    match reserve_with(dev, alloc_bytes, config, prereserve) {
        Ok(r) => Ok(r),
        Err(refusal) => {
            if matches!(refusal.reason, RefusalReason::TotalResidency { .. }) {
                return Err(refusal);
            }
            let mut tracker = TRACKER.lock().unwrap();
            let Some(cached) = tracker.cached else {
                return Err(refusal);
            };
            let effective = with_in_flight(cached.sample, tracker.in_flight_bytes);
            if check_ceilings_with_local_extra(effective, alloc_bytes, config, COARSE_TAIL_RESERVE_MAX_BYTES).is_none() {
                if prereserve {
                    tracker.begin_reservation(alloc_bytes);
                    return Ok(BudgetReservation::active(alloc_bytes));
                }
                return Ok(BudgetReservation::post_alloc_only());
            }
            Err(refusal)
        }
    }
}

/// Check active video-memory ceilings without reserving `in_flight_bytes` (kept for existing
/// direct ceiling tests).
#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn check(dev: &ID3D12Device, alloc_bytes: u64) -> CheckDecision {
    let config = configured_config();
    if !config.is_active() {
        return CheckDecision::Allow;
    }
    evaluate_with_config(dev, alloc_bytes, config, false)
}

thread_local! {
    /// Thread-local flag set when `place_on_pages_reason` refused a binding due to residency
    /// ceilings, consumed by `vram::place` (arena fallback) or `device_x` (committed fallback)
    /// for telemetry.
    static BUDGET_REFUSED_PLACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn clear_budget_refused_place() {
    BUDGET_REFUSED_PLACE.with(|f| f.set(false));
}

pub(in crate::hle::d3d12x) fn mark_budget_refused_place() {
    BUDGET_REFUSED_PLACE.with(|f| f.set(true));
}

pub(in crate::hle::d3d12x) fn take_budget_refused_place() -> bool {
    BUDGET_REFUSED_PLACE.with(|f| f.replace(false))
}

/// Record a committed-resource allocation that ran as a fallback after a budget refusal.
pub(in crate::hle::d3d12x) fn note_fallback_committed(bytes: u64) {
    if !configured_config().is_active() {
        return;
    }
    TRACKER.lock().unwrap().note_fallback_committed(bytes);
}

/// Record an arena placement that ran as a fallback after a budget refusal.
pub(super) fn note_fallback_arena(bytes: u64) {
    if !configured_config().is_active() {
        return;
    }
    TRACKER.lock().unwrap().note_fallback_arena(bytes);
}

/// Clear the cached DXGI memory sample after synchronous `reclaim_under_pressure` so `< 100 ms`
/// post-reclaim retries observe freed VRAM immediately.
pub(super) fn invalidate_cache() {
    TRACKER.lock().unwrap().invalidate_cache();
}

/// Reset the exponential zero-yield reclaim backoff streak (e.g. on a fresh direct OOM failure).
pub(super) fn reset_reclaim_backoff() {
    TRACKER.lock().unwrap_or_else(|e| e.into_inner()).reset_reclaim_backoff();
}

/// Record a committed-resource fallback placed on `CUSTOM(L0)` non-local RAM.
///
/// Pre-existing soft-L0 / budget-refused fallback placement is recorded into
/// `ram_telemetry::note_l0_fallback_placed_bytes`. Only the portion exceeding `soft_l0_cap_bytes`
/// while Wave 2 soft-L0 burst (`UCL_LOCAL_SOFT_L0_BURST_MB > 0`) is enabled is credited to Wave 2
/// `ram_telemetry::note_l0_spill_bytes`, so baseline runs with all Wave 2 gates off cleanly
/// report `l0_moved=0 MB (+0 MB)` and `l0_spill_bytes_total_mb=0.0`.
pub(in crate::hle::d3d12x) fn note_fallback_l0(bytes: u64) {
    let base_cap = soft_l0_cap_bytes();
    let burst = soft_l0_burst_bytes();
    let burst_delta = if configured_config().is_active() {
        let mut tracker = TRACKER.lock().unwrap();
        let delta = soft_l0_burst_delta_bytes(tracker.live_l0_bytes, bytes, base_cap, burst);
        tracker.note_fallback_l0(bytes);
        delta
    } else {
        soft_l0_burst_delta_bytes(LIVE_L0_BYTES.load(Ordering::Acquire), bytes, base_cap, burst)
    };
    let fallback_delta = bytes.saturating_sub(burst_delta);
    if fallback_delta > 0 {
        crate::ram_telemetry::note_l0_fallback_placed_bytes(fallback_delta);
    }
    if burst_delta > 0 {
        crate::ram_telemetry::note_l0_spill_bytes(burst_delta);
    }
}

/// Cumulative bytes actively spilled or migrated into `CUSTOM(L0)` non-local RAM by Wave 2 paths.
#[inline]
pub(crate) fn l0_spill_bytes_total() -> u64 {
    crate::ram_telemetry::l0_spill_bytes_total()
}

fn l0_spill_bytes_snapshot() -> (u64, u64) {
    let total = l0_spill_bytes_total();
    let prev = LAST_REPORT_L0_SPILL_BYTES.swap(total, Ordering::Relaxed);
    (total, total.saturating_sub(prev))
}

/// Register a live `CUSTOM(L0)` cold texture against `UCL_LOCAL_SOFT_L0_CAP_MB`.
pub(in crate::hle::d3d12x) fn note_live_l0(key: usize, bytes: u64) {
    if key == 0 || bytes == 0 || !configured_config().is_active() {
        return;
    }
    let mut tracker = TRACKER.lock().unwrap();
    tracker.note_live_l0(key, bytes);
    LIVE_L0_BYTES.store(tracker.live_l0_bytes, Ordering::Release);
}

/// Release a tracked live `CUSTOM(L0)` cold texture on final resource destroy.
pub(in crate::hle::d3d12x) fn release_live_l0(key: usize) {
    if key == 0 || LIVE_L0_BYTES.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut tracker = TRACKER.lock().unwrap();
    if tracker.release_live_l0(key) > 0 {
        LIVE_L0_BYTES.store(tracker.live_l0_bytes, Ordering::Release);
    }
}

/// Track a non-deferred committed `CUSTOM(L0)` fallback resource (e.g. `device_x`
/// `CreatePlacedResourceX`) against `effective_soft_l0_cap_bytes`. Any prior entry at `raw`
/// (ABA address reuse) is replaced cleanly without double-counting or underflow.
#[inline]
pub(in crate::hle::d3d12x) fn track_live_l0_resource(raw: usize, bytes: u64) {
    super::super::real::exclude_committed_non_default(raw);
    note_live_l0(raw, bytes);
}

/// Untrack a committed `CUSTOM(L0)` resource on final `Release` or `adopt` ABA reuse.
/// Idempotent: no-op if `raw` was not tracked or was already released by `deferred.rs`.
#[inline]
pub(in crate::hle::d3d12x) fn untrack_live_l0_resource(raw: usize) {
    release_live_l0(raw);
}

/// Total bytes currently held by live tracked `CUSTOM(L0)` cold textures (`memory_report`).
#[inline]
pub(in crate::hle::d3d12x) fn live_l0_bytes() -> u64 {
    LIVE_L0_BYTES.load(Ordering::Acquire)
}

/// Track a dedicated `small_tex` `CUSTOM(L0)` heap against `UCL_SMALL_TEX_L0_CAP_MB` without
/// consuming `deferred`'s `UCL_LOCAL_SOFT_L0_CAP_MB` budget.
pub(in crate::hle::d3d12x) fn track_small_tex_l0_resource(raw: usize, bytes: u64) {
    if raw == 0 || bytes == 0 {
        return;
    }
    let mut tracker = TRACKER.lock().unwrap();
    tracker.note_small_tex_l0(raw, bytes);
    SMALL_TEX_LIVE_L0_BYTES.store(tracker.small_tex_live_l0_bytes, Ordering::Release);
}

/// Untrack a dedicated `small_tex` `CUSTOM(L0)` heap on empty-heap retirement.
pub(in crate::hle::d3d12x) fn untrack_small_tex_l0_resource(raw: usize) {
    if raw == 0 || SMALL_TEX_LIVE_L0_BYTES.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut tracker = TRACKER.lock().unwrap();
    if tracker.release_small_tex_l0(raw) > 0 {
        SMALL_TEX_LIVE_L0_BYTES.store(tracker.small_tex_live_l0_bytes, Ordering::Release);
    }
}

/// Total bytes currently held by dedicated `small_tex` `CUSTOM(L0)` heaps.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::hle::d3d12x) fn small_tex_live_l0_bytes() -> u64 {
    SMALL_TEX_LIVE_L0_BYTES.load(Ordering::Acquire)
}

/// Track a dedicated sparse `CUSTOM(L0)` mirror heap against `UCL_SPARSE_L0_MIRROR_CAP_MB` without
/// consuming `deferred`'s `UCL_LOCAL_SOFT_L0_CAP_MB` or `small_tex`'s `UCL_SMALL_TEX_L0_CAP_MB`.
pub(in crate::hle::d3d12x) fn track_sparse_l0_resource(raw: usize, bytes: u64) {
    if raw == 0 || bytes == 0 {
        return;
    }
    let mut tracker = TRACKER.lock().unwrap();
    tracker.note_sparse_l0(raw, bytes);
    SPARSE_LIVE_L0_BYTES.store(tracker.sparse_live_l0_bytes, Ordering::Release);
    SPARSE_PEAK_L0_BYTES.fetch_max(tracker.sparse_live_l0_bytes, Ordering::AcqRel);
}

/// Untrack a dedicated sparse `CUSTOM(L0)` mirror heap on retirement or pool drop.
pub(in crate::hle::d3d12x) fn untrack_sparse_l0_resource(raw: usize) {
    if raw == 0 || SPARSE_LIVE_L0_BYTES.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut tracker = TRACKER.lock().unwrap();
    if tracker.release_sparse_l0(raw) > 0 {
        SPARSE_LIVE_L0_BYTES.store(tracker.sparse_live_l0_bytes, Ordering::Release);
    }
}

/// Total bytes currently held by dedicated sparse `CUSTOM(L0)` mirror heaps.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::hle::d3d12x) fn sparse_live_l0_bytes() -> u64 {
    SPARSE_LIVE_L0_BYTES.load(Ordering::Acquire)
}

/// Peak live bytes reached by dedicated sparse `CUSTOM(L0)` mirror heaps.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::hle::d3d12x) fn sparse_peak_l0_bytes() -> u64 {
    SPARSE_PEAK_L0_BYTES.load(Ordering::Acquire)
}

/// Account for a non-failing internal `DEFAULT` allocation (e.g. split scratch, indirect command
/// storage, two-pass UAV buffers) in `local_budget`'s optimistic local-usage cache and wake
/// `ucl-local-reclaim` asynchronously if cached usage is now over ceiling.
pub(in crate::hle::d3d12x) unsafe fn note_default_alloc(dev: &ID3D12Device, bytes: u64) {
    let config = configured_config();
    if !config.is_active() || !all_default_enabled() || bytes == 0 {
        return;
    }
    let suppress_reclaim = IN_POLL_RETRY.with(|c| c.get());
    let wake = TRACKER
        .lock()
        .unwrap()
        .note_default_alloc_and_check(Instant::now(), bytes, config, suppress_reclaim);
    if let Some((before, reason)) = wake {
        signal_reclaim_worker(dev, before, bytes, config, Some(reason));
    }
}

/// Record a refused `vram::remap_if_unmapped` attempt under active residency capping.
pub(super) fn note_remap_refused_attempt() {
    if !configured_config().is_active() {
        return;
    }
    TRACKER.lock().unwrap().note_remap_refused_attempt();
}

/// Record a distinct target or sampled texture whose remap was refused and queued for retry.
pub(in crate::hle::d3d12x) fn note_remap_refused_target() {
    if !configured_config().is_active() {
        return;
    }
    TRACKER.lock().unwrap().note_remap_refused_target();
}

/// Record placed-buffer tiles refused under residency capping (or missed via a real `CreateHeap`
/// failure while capping is active) and ensure the worker poll is armed so owed tiles retry even
/// when no budget refusal preceded them.
pub(in crate::hle::d3d12x) fn note_buffer_tiles_refused(dev: &ID3D12Device, tiles: u64) {
    let config = configured_config();
    if !config.is_active() || tiles == 0 {
        return;
    }
    TRACKER.lock().unwrap().note_buffer_tiles_refused(tiles);
    signal_reclaim_worker(
        dev,
        MemorySample::default(),
        super::super::sparse::pool_heap_bytes(),
        config,
        None,
    );
}

/// Periodic 2-second status line while local or total residency capping is active.
pub fn status_line(live_local: Option<Segment>, live_non_local: Option<Segment>) -> Option<String> {
    let _ = super::super::memory_report::va_sweep::maybe_run_growth_sweep(
        live_local,
        live_non_local,
    );
    let config = configured_config();
    if !config.is_active() {
        return None;
    }
    let host_floor = soft_l0_host_floor_bytes();
    let commit_floor = soft_l0_commit_floor_bytes();
    // Query cached host memory strictly BEFORE acquiring `TRACKER` (which `cached_host_memory_avail`
    // locks internally).
    let host_mem = if host_floor.is_some() || commit_floor.is_some() {
        cached_host_memory_avail(Instant::now())
    } else {
        None
    };
    let base_cap = soft_l0_cap_bytes();
    let burst = soft_l0_burst_bytes();
    let host_spill_ok = burst > 0 && l0_spill_host_headroom_ok();
    let mut tracker = TRACKER.lock().unwrap();
    let sample_for_cap = match live_local {
        Some(local) => Some(MemorySample {
            local_usage: local.usage,
            local_os_budget: local.budget,
            non_local_usage: live_non_local.map_or(0, |s| s.usage),
            non_local_os_budget: live_non_local.map_or(0, |s| s.budget),
        }),
        None => tracker.cached.map(|c| c.sample),
    };
    let l0_cap_boost = sample_for_cap.and_then(|sample| {
        let base = base_cap?;
        let eff = effective_soft_l0_cap_bytes_with_burst(
            sample,
            0,
            Some(base),
            burst,
            host_mem,
            host_floor,
            commit_floor,
            host_spill_ok,
        )?;
        (eff > base).then_some((eff, base))
    });
    let mut line = tracker.status_line_with_l0_state(
        config,
        live_local,
        live_non_local,
        l0_withheld_counts(),
        l0_cap_boost,
    )?;
    drop(tracker);
    let (pending, unmapped) = super::super::title_textures::level_retry_depth();
    let (zero_total, zero_delta) = super::levels::zero_mapped_refusals_snapshot();
    let (l0_moved_total, l0_moved_delta) = l0_spill_bytes_snapshot();
    line.push_str(&format!(
        "; level retries pending={pending} no_mip={unmapped} zero_mapped={zero_total} (+{zero_delta}); l0_moved={} MB (+{} MB)",
        l0_moved_total >> 20,
        l0_moved_delta >> 20,
    ));
    Some(line)
}

#[cfg(test)]
mod scratch_backoff_tests {
    use super::*;

    #[test]
    fn backoff65_worker_waits_for_measured_scratch_progress() {
        use super::super::retirement::LocalReclaimBytes;
        const MIB: u64 = 1 << 20;
        let before = MemorySample::local_only(7450 * MIB);
        let budget = 7400 * MIB;
        let cfg = BudgetConfig::local_only(budget);
        let reason = RefusalReason::Local { local_usage: before.local_usage, local_budget: budget };
        let mut tracker = LocalBudgetTracker::new();
        let mut now = Instant::now();
        let scratch = LocalReclaimBytes::from_pools(0, 8 * MIB, 8 * MIB);
        assert_eq!(scratch.reported, RECLAIM_GOOD_YIELD_BYTES);
        let views = LocalReclaimBytes::from_pools(6 * MIB, 0, 0).with_pre_sweep(10 * MIB);
        for (sample, bytes, streak) in [
            (Some(before), scratch, 1),
            (None, scratch, 2),
            (Some(MemorySample::local_only(before.local_usage - 16 * MIB)), scratch, 0),
            (Some(before), scratch, 1),
            (Some(before), views, 0),
        ] {
            let _ = tracker.finish_reclaim_sample_since_with_reported(
                now, before, 16 * MIB, cfg, reason, sample, 0, bytes.background_hint,
            );
            assert_eq!(tracker.zero_yield_streak(), streak);
            now += RECLAIM_COOLDOWN_MAX;
        }
    }

    #[test]
    fn backoff65_os_trim_retains_telemetry_and_measured_progress() {
        use super::super::retirement::LocalReclaimBytes;
        let good = RECLAIM_GOOD_YIELD_BYTES;
        let mut state = OsTrimBackoffState::default();
        let now = Instant::now();
        for (two_pass, split) in [(good, 0), (0, good)] {
            let bytes = LocalReclaimBytes::from_pools(0, two_pass, split);
            assert_eq!(bytes.reported, good);
            for (measured_drop, streak) in [(0, 1), (good, 0)] {
                state.record_outcome(now, true, bytes.background_hint.max(measured_drop), None, 0, 0);
                assert_eq!(state.zero_yield_streak(), streak);
            }
        }
        let mixed = LocalReclaimBytes::from_pools(5, u64::MAX, 1).with_pre_sweep(11);
        assert_eq!(mixed.reported, u64::MAX);
        assert_eq!(mixed.background_hint, 16);
    }
}

#[cfg(test)]
mod over_budget_policy_tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use super::*;

    #[test]
    fn pt12_repeated_overrun_resets_on_recovery_or_lost_samples() {
        let t = Instant::now();
        let mut b = SustainedOverrun::default();
        for (s, over, active) in [
            (0, true, false),
            (3, true, false),
            (4, true, true),
            (6, false, false),
            (7, true, false),
            (11, true, true),
            (17, true, false),
        ] {
            assert_eq!(b.sample(t + Duration::from_secs(s), over), active);
        }
    }

    #[test]
    fn evaluate_local_over_budget_triggers_between_local_budget_and_os_budget() {
        let cfg = BudgetConfig {
            local_bytes: Some(5034 << 20),
            local_os_margin_bytes: Some(192 << 20),
            local_os_margin_auto: false,
            total_headroom_bytes: Some(512 << 20),
        };
        let os_local = 5226u64 << 20;
        let os_non_local = 7500u64 << 20;

        // At or below effective local ceiling (5034 MB): not over budget.
        let at_budget = MemorySample {
            local_usage: 5034 << 20,
            local_os_budget: os_local,
            non_local_usage: 2000 << 20,
            non_local_os_budget: os_non_local,
        };
        assert!(!evaluate_local_over_budget(at_budget, cfg));

        // Between local_budget (5034 MB) and os_budget (5226 MB): local_over_budget triggers
        // proactively BEFORE hard_pressure_level crosses os_budget!
        let proactive_band = MemorySample {
            local_usage: 5100 << 20,
            local_os_budget: os_local,
            non_local_usage: 2000 << 20,
            non_local_os_budget: os_non_local,
        };
        assert!(evaluate_local_over_budget(proactive_band, cfg));
        assert_eq!(
            evaluate_hard_pressure_with_hysteresis(proactive_band, cfg, true, false),
            HardPressureLevel::None
        );

        // Above os_budget (5271 MB > 5226 MB): both local_over_budget and hard pressure are active.
        let over_os = MemorySample {
            local_usage: 5271 << 20,
            local_os_budget: os_local,
            non_local_usage: 2000 << 20,
            non_local_os_budget: os_non_local,
        };
        assert!(evaluate_local_over_budget(over_os, cfg));
        assert_eq!(
            evaluate_hard_pressure_with_hysteresis(over_os, cfg, true, false),
            HardPressureLevel::LocalOverOsBudget
        );

        // Default soft L0 cap remains 512 MiB to keep 16 GiB host RAM safe.
        assert_eq!(DEFAULT_SOFT_L0_CAP_MB, 512);
        assert_eq!(parse_soft_l0_cap(None), Some(512 << 20));
    }

    #[test]
    fn update_hard_pressure_updates_local_over_budget_flag_and_thread_guard_overrides() {
        let _vram = super::super::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _global = test_global_lock();
        reset_global_tracker_for_test();
        let cfg = BudgetConfig {
            local_bytes: Some(5034 << 20),
            local_os_margin_bytes: None,
            local_os_margin_auto: false,
            total_headroom_bytes: Some(512 << 20),
        };
        let band = MemorySample {
            local_usage: 5100 << 20,
            local_os_budget: 5226 << 20,
            non_local_usage: 1000 << 20,
            non_local_os_budget: 7500 << 20,
        };
        assert_eq!(update_hard_pressure(band, cfg), HardPressureLevel::None);
        assert!(local_over_budget_active());

        // Thread-local guard overrides without clobbering the process-wide atomic.
        {
            let _off = set_test_local_over_budget(false);
            assert!(!local_over_budget_active());
        }
        assert!(local_over_budget_active());

        let under = MemorySample { local_usage: 4900 << 20, ..band };
        assert_eq!(update_hard_pressure(under, cfg), HardPressureLevel::None);
        assert!(!local_over_budget_active());
        reset_global_tracker_for_test();
    }

    #[test]
    fn proactive_view_at_trim_engages_before_local_budget_and_on_l0_cap_approach() {
        const MB: u64 = 1 << 20;
        let cfg = resolve_config_with_os_margin(Some("auto"), None, None);
        // Tight-VRAM OS local budget 5226 MB (<= 6 GiB) -> auto ceiling 4970 MB (5226 - 256);
        // proactive margin 384 MB -> engage at 4586 MB.
        let make = |local_mb: u64| MemorySample {
            local_usage: local_mb * MB,
            local_os_budget: 5226 * MB,
            non_local_usage: 2000 * MB,
            non_local_os_budget: 7395 * MB,
        };
        let cap = Some(DEFAULT_SOFT_L0_CAP_BYTES);
        let soft_margin = Some(DEFAULT_SOFT_L0_MARGIN_BYTES);

        // Well under budget and under 75% L0 cap -> None.
        assert_eq!(
            evaluate_proactive_view_at_trim(make(4200), cfg, HardPressureLevel::None, 200 * MB, cap, soft_margin),
            ProactiveViewAtTrim::None
        );
        assert_eq!(
            evaluate_proactive_view_at_trim(make(4585), cfg, HardPressureLevel::None, 383 * MB, cap, soft_margin),
            ProactiveViewAtTrim::None
        );

        // Approaching local budget (4586..4970 MB) -> SoftApproach BEFORE crossing 4970 MB / 5226 MB!
        assert_eq!(
            evaluate_proactive_view_at_trim(make(4586), cfg, HardPressureLevel::None, 0, cap, soft_margin),
            ProactiveViewAtTrim::SoftApproach
        );
        assert_eq!(
            evaluate_proactive_view_at_trim(make(4970), cfg, HardPressureLevel::None, 0, cap, soft_margin),
            ProactiveViewAtTrim::SoftApproach
        );

        // Reaching 75% of soft-L0 cap (384 MB / 512 MB) triggers SoftApproach even with low local VRAM.
        assert_eq!(
            evaluate_proactive_view_at_trim(make(4000), cfg, HardPressureLevel::None, 384 * MB, cap, soft_margin),
            ProactiveViewAtTrim::SoftApproach
        );

        // Over effective local budget (4971 MB) or over OS budget (5318 MB) -> OverBudget.
        assert_eq!(
            evaluate_proactive_view_at_trim(make(4971), cfg, HardPressureLevel::None, 0, cap, soft_margin),
            ProactiveViewAtTrim::OverBudget
        );
        assert_eq!(
            evaluate_proactive_view_at_trim(
                make(5318),
                cfg,
                HardPressureLevel::LocalOverOsBudget,
                512 * MB,
                cap,
                soft_margin,
            ),
            ProactiveViewAtTrim::OverBudget
        );

        // Non-tight (> 6 GiB) GPU keeps the classic 192 MB OS margin (8192 -> 8000 MB ceiling,
        // 384 MB proactive margin -> engage at 7616 MB).
        let make_wide = |local_mb: u64| MemorySample {
            local_usage: local_mb * MB,
            local_os_budget: 8192 * MB,
            non_local_usage: 2000 * MB,
            non_local_os_budget: 8192 * MB,
        };
        assert_eq!(
            evaluate_proactive_view_at_trim(make_wide(7615), cfg, HardPressureLevel::None, 0, cap, soft_margin),
            ProactiveViewAtTrim::None
        );
        assert_eq!(
            evaluate_proactive_view_at_trim(make_wide(7616), cfg, HardPressureLevel::None, 0, cap, soft_margin),
            ProactiveViewAtTrim::SoftApproach
        );
        assert_eq!(
            evaluate_proactive_view_at_trim(make_wide(8001), cfg, HardPressureLevel::None, 0, cap, soft_margin),
            ProactiveViewAtTrim::OverBudget
        );
    }

    #[test]
    fn soft_l0_cap_bursts_cleanly_under_local_overflow_and_respects_all_floors() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_NONE;
        const MB: u64 = 1 << 20;
        let cfg = resolve_config_with_os_margin(Some("auto"), None, None);
        let cap = Some(512 * MB);
        let phys_floor = Some(256 * MB);
        let commit_floor = Some(4096 * MB);
        let soft_margin = Some(192 * MB);
        let healthy_mem = Some(HostMemoryAvail { avail_phys: 700 * MB, avail_commit: 9000 * MB });
        let moderate_phys = Some(HostMemoryAvail { avail_phys: 420 * MB, avail_commit: 9000 * MB });
        let tight_phys = Some(HostMemoryAvail { avail_phys: 340 * MB, avail_commit: 9000 * MB });
        let critical_phys = Some(HostMemoryAvail { avail_phys: 260 * MB, avail_commit: 9000 * MB });
        let low_commit = Some(HostMemoryAvail { avail_phys: 700 * MB, avail_commit: 3500 * MB });

        // Parser coverage for UCL_LOCAL_SOFT_L0_BURST_MB (default 0 = opt-in disabled).
        assert_eq!(DEFAULT_SOFT_L0_BURST_MB, 0);
        assert_eq!(parse_soft_l0_burst(None), 0);
        assert_eq!(parse_soft_l0_burst(Some("")), 0);
        assert_eq!(parse_soft_l0_burst(Some("0")), 0);
        assert_eq!(parse_soft_l0_burst(Some("128")), 128 * MB);
        assert_eq!(parse_soft_l0_burst(Some("256")), 256 * MB);
        assert_eq!(parse_soft_l0_burst(Some("bogus")), 0);

        // At and below OS local.Budget (`<= 5226 MB`): stays strictly at base 512 MB cap!
        let at_pressure_wall = MemorySample {
            local_usage: (5226 - TIGHT_LOCAL_PRESSURE_MARGIN_MB) * MB,
            local_os_budget: 5226 * MB,
            non_local_usage: 2000 * MB,
            non_local_os_budget: 7395 * MB,
        };
        let under_os = MemorySample { local_usage: 5100 * MB, ..at_pressure_wall };
        let at_os_budget = MemorySample { local_usage: 5226 * MB, ..at_pressure_wall };
        let burst_256 = 256 * MB;
        for sample in [at_pressure_wall, under_os, at_os_budget] {
            for mem in [healthy_mem, moderate_phys, tight_phys] {
                assert_eq!(
                    effective_soft_l0_cap_bytes_with_burst(
                        sample, 16 * MB, cap, burst_256, mem, phys_floor, commit_floor, true
                    ),
                    Some(512 * MB),
                    "local <= os_budget must stay strictly at base cap"
                );
            }
            assert!(!should_soft_spill_to_l0_with_burst(
                sample, 0, 16 * MB, cfg, soft_margin, true, false, false, D3D12_RESOURCE_FLAG_NONE,
                512 * MB, cap, burst_256, healthy_mem, phys_floor, commit_floor, true,
            ));
        }

        // Default burst=0 keeps cap strictly at 512 MB even under active local VRAM overflow!
        let over_os = MemorySample { local_usage: 5318 * MB, ..at_pressure_wall };
        assert_eq!(
            effective_soft_l0_cap_bytes(over_os, 16 * MB, cap, healthy_mem, phys_floor, commit_floor),
            Some(512 * MB),
            "default burst=0 must keep strict 512 MB cap"
        );
        assert!(!should_soft_spill_to_l0(
            over_os, 0, 16 * MB, cfg, soft_margin, true, false, false, D3D12_RESOURCE_FLAG_NONE,
            512 * MB, cap, healthy_mem, phys_floor, commit_floor,
        ));

        // Explicit opt-in burst (`burst = 256 MiB`) under active local VRAM overflow
        // (`5318 MB > 5226 MB`) with ample non-local (>= 512 MB), total residency, strict host
        // headroom (`host_spill_headroom_ok = true`), and host RAM/commit floors -> boosts up to
        // base + 256 MB = 768 MB, smoothly tapered by host phys surplus above floor.
        assert_eq!(
            effective_soft_l0_cap_bytes_with_burst(
                over_os, 16 * MB, cap, burst_256, healthy_mem, phys_floor, commit_floor, true
            ),
            Some(768 * MB)
        );
        // Moderate phys (420 - 256 = 164 MB surplus) tapers cleanly to 512 + 164 = 676 MB.
        assert_eq!(
            effective_soft_l0_cap_bytes_with_burst(
                over_os, 16 * MB, cap, burst_256, moderate_phys, phys_floor, commit_floor, true
            ),
            Some((512 + 164) * MB)
        );
        // Tight phys (340 - 256 = 84 MB surplus) tapers cleanly to 512 + 84 = 596 MB.
        assert_eq!(
            effective_soft_l0_cap_bytes_with_burst(
                over_os, 16 * MB, cap, burst_256, tight_phys, phys_floor, commit_floor, true
            ),
            Some((512 + 84) * MB)
        );
        // Strict host floor failure (`host_spill_headroom_ok = false`, e.g. avail < 1024 MiB or
        // commit >= 92%) clamps immediately back to base 512 MB cap!
        assert_eq!(
            effective_soft_l0_cap_bytes_with_burst(
                over_os, 16 * MB, cap, burst_256, healthy_mem, phys_floor, commit_floor, false
            ),
            Some(512 * MB)
        );
        // At 512 MB live L0 with healthy host memory under overflow -> opt-in burst allows spill up to 768 MB.
        assert!(should_soft_spill_to_l0_with_burst(
            over_os, 0, 16 * MB, cfg, soft_margin, true, false, false, D3D12_RESOURCE_FLAG_NONE,
            512 * MB, cap, burst_256, healthy_mem, phys_floor, commit_floor, true,
        ));
        assert!(should_soft_spill_to_l0_with_burst(
            over_os, 0, 16 * MB, cfg, soft_margin, true, false, false, D3D12_RESOURCE_FLAG_NONE,
            752 * MB, cap, burst_256, healthy_mem, phys_floor, commit_floor, true,
        ));
        // Exceeding 768 MB is strictly refused (bounded at base + burst).
        assert!(!should_soft_spill_to_l0_with_burst(
            over_os, 0, 16 * MB, cfg, soft_margin, true, false, false, D3D12_RESOURCE_FLAG_NONE,
            768 * MB, cap, burst_256, healthy_mem, phys_floor, commit_floor, true,
        ));

        // Non-local headroom < 512 MB clamps immediately back to base 512 MB cap.
        let low_non_local = MemorySample { non_local_usage: (7395 - 511) * MB, ..over_os };
        assert_eq!(
            effective_soft_l0_cap_bytes_with_burst(
                low_non_local, 16 * MB, cap, burst_256, healthy_mem, phys_floor, commit_floor, true
            ),
            Some(512 * MB)
        );

        // Total OS residency headroom bounds burst so combined local + non-local never crosses
        // `total_os_budget - DEFAULT_RESIDENCY_HEADROOM_BYTES` (12621 - 512 = 12109 MB).
        let near_total = MemorySample {
            local_usage: 5318 * MB,
            local_os_budget: 5226 * MB,
            non_local_usage: 6691 * MB, // headroom = 704 MB >= 512 MB; total = 12009 MB -> 100 MB total headroom
            non_local_os_budget: 7395 * MB,
        };
        assert_eq!(
            effective_soft_l0_cap_bytes_with_burst(
                near_total, 16 * MB, cap, burst_256, healthy_mem, phys_floor, commit_floor, true
            ),
            Some((512 + 100) * MB)
        );

        // Custom burst=0 disables dynamic burst; unknown host_mem with active floors fails closed to base.
        assert_eq!(
            effective_soft_l0_cap_bytes_with_burst(
                over_os, 16 * MB, cap, 0, healthy_mem, phys_floor, commit_floor, true
            ),
            Some(512 * MB)
        );
        assert_eq!(
            effective_soft_l0_cap_bytes_with_burst(
                over_os, 16 * MB, cap, burst_256, None, phys_floor, commit_floor, true
            ),
            Some(512 * MB)
        );

        // Critical physical RAM (< 256 MB floor + alloc) and low commit (< 4096 MB) immediately
        // clamp back to base cap AND withhold L0 completely.
        assert_eq!(
            effective_soft_l0_cap_bytes_with_burst(
                over_os, 16 * MB, cap, burst_256, critical_phys, phys_floor, commit_floor, true
            ),
            Some(512 * MB)
        );
        assert_eq!(
            effective_soft_l0_cap_bytes_with_burst(
                over_os, 16 * MB, cap, burst_256, low_commit, phys_floor, commit_floor, true
            ),
            Some(512 * MB)
        );
        assert!(!should_soft_spill_to_l0_with_burst(
            over_os, 0, 16 * MB, cfg, soft_margin, true, false, false, D3D12_RESOURCE_FLAG_NONE,
            0, cap, burst_256, critical_phys, phys_floor, commit_floor, true,
        ));
        assert!(!should_soft_spill_to_l0_with_burst(
            over_os, 0, 16 * MB, cfg, soft_margin, true, false, false, D3D12_RESOURCE_FLAG_NONE,
            256 * MB, cap, burst_256, low_commit, phys_floor, commit_floor, true,
        ));

        // Status line telemetry surfaces boosted effective cap ONLY when boosted.
        let mut tracker = LocalBudgetTracker::new();
        tracker.note_fallback_l0(64 * MB);
        let unboosted = tracker
            .status_line_with_l0_state(
                cfg,
                Some(Segment { usage: 4900 * MB, budget: 5226 * MB }),
                Some(Segment { usage: 2000 * MB, budget: 7395 * MB }),
                (0, 0, 0),
                None,
            )
            .expect("status line");
        assert!(!unboosted.contains("l0_cap"), "unboosted status line must stay quiet: {unboosted}");
        let boosted = tracker
            .status_line_with_l0_state(
                cfg,
                Some(Segment { usage: 5318 * MB, budget: 5226 * MB }),
                Some(Segment { usage: 2000 * MB, budget: 7395 * MB }),
                (0, 0, 0),
                Some((768 * MB, 512 * MB)),
            )
            .expect("status line");
        assert!(
            boosted.contains(", l0_cap 768 MB (base 512 +256 MB)"),
            "boosted status line must report effective L0 cap: {boosted}"
        );
    }

    #[test]
    fn local_pressure_threshold_engages_at_os_budget_minus_256_mb() {
        let _vram = super::super::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _global = test_global_lock();
        reset_global_tracker_for_test();

        let cfg = BudgetConfig::disabled();
        // Tight-VRAM GPU (`<= 6 GiB`, e.g. 5226 MiB): proactive pressure triggers at os_budget - 512 MiB (4714 MiB).
        let at_wall = MemorySample {
            local_usage: (5226 - TIGHT_LOCAL_PRESSURE_MARGIN_MB) << 20,
            local_os_budget: 5226 << 20,
            non_local_usage: 2000 << 20,
            non_local_os_budget: 7395 << 20,
        };
        assert!(!evaluate_local_pressure(at_wall, cfg));
        let _ = update_hard_pressure(at_wall, cfg);
        assert!(!local_pressure_active());

        let just_over = MemorySample {
            local_usage: ((5226 - TIGHT_LOCAL_PRESSURE_MARGIN_MB) << 20) + 1,
            ..at_wall
        };
        assert!(evaluate_local_pressure(just_over, cfg));
        let _ = update_hard_pressure(just_over, cfg);
        assert!(local_pressure_active());
        assert!(!local_over_budget_active());

        // Larger GPU (`> 6 GiB`, e.g. 8192 MiB): keeps standard os_budget - 256 MiB (7936 MiB).
        let big_at_wall = MemorySample {
            local_usage: (8192 - LOCAL_PRESSURE_MARGIN_MB) << 20,
            local_os_budget: 8192 << 20,
            non_local_usage: 2000 << 20,
            non_local_os_budget: 7395 << 20,
        };
        assert!(!evaluate_local_pressure(big_at_wall, cfg));
        let big_just_over = MemorySample {
            local_usage: ((8192 - LOCAL_PRESSURE_MARGIN_MB) << 20) + 1,
            ..big_at_wall
        };
        assert!(evaluate_local_pressure(big_just_over, cfg));

        {
            let _off = set_test_local_pressure(false);
            assert!(!local_pressure_active());
        }
        assert!(local_pressure_active());

        let _ = update_hard_pressure(at_wall, cfg);
        assert!(!local_pressure_active());
        reset_global_tracker_for_test();
    }

    #[test]
    fn os_trim_backoff_cooldown_prevents_250ms_zero_yield_stall_storms() {
        assert_eq!(os_trim_backoff_cooldown(true, 0), Duration::from_millis(250));
        assert_eq!(os_trim_backoff_cooldown(true, 1), Duration::from_secs(1));
        assert_eq!(os_trim_backoff_cooldown(true, 2), Duration::from_secs(2));
        assert_eq!(os_trim_backoff_cooldown(true, 3), Duration::from_secs(4));
        assert_eq!(os_trim_backoff_cooldown(true, 4), Duration::from_secs(8));
        assert_eq!(os_trim_backoff_cooldown(true, 99), Duration::from_secs(8));
        assert_eq!(os_trim_backoff_cooldown(false, 0), RECLAIM_COOLDOWN);
        assert_eq!(os_trim_backoff_cooldown(false, 4), RECLAIM_COOLDOWN_MAX);
    }

    #[test]
    fn fallback_heap_properties_respects_soft_l0_cap_consistently() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_NONE;
        const MB: u64 = 1 << 20;

        let Ok(dev) = crate::gpu::agility::create_device(
            None,
            windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
        ) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let _vram = super::super::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _global = test_global_lock();
        reset_global_tracker_for_test();

        let cfg = BudgetConfig {
            local_bytes: Some(5000 * MB),
            local_os_margin_bytes: None,
            local_os_margin_auto: false,
            total_headroom_bytes: Some(512 * MB),
        };
        let under_os = MemorySample {
            local_usage: 5100 * MB,
            local_os_budget: 5226 * MB,
            non_local_usage: 2000 * MB,
            non_local_os_budget: 7395 * MB,
        };
        let _budget = set_test_residency_budget(cfg, Some(Box::new(move || Some(under_os))));
        let _l0_on = set_test_l0_fallback_enabled(true);
        let _discrete = set_test_device_uma(false);
        let _ok_ram = set_test_host_memory_avail(Some(HostMemoryAvail {
            avail_phys: 1200 * MB,
            avail_commit: 9000 * MB,
        }));
        let _ok_commit = crate::ram_telemetry::set_test_host_commit_pct(Some(80));

        // At 512 MB live L0 while <= OS local.Budget: fallback_heap_properties MUST withhold L0
        // (matching prefer_soft_l0_for_cold_texture), flag pressure so callers reclaim first,
        // and count L0WithholdReason::Cap instead of silently overshooting live_l0 past 512 MB.
        note_live_l0(0xB101, 512 * MB);
        let (props, used_l0, pressure) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
        assert!(!used_l0 && pressure, "fallback_heap_properties must respect soft_l0_cap at <= OS budget");
        assert_eq!(props.Type, D3D12_HEAP_TYPE_DEFAULT);
        assert_eq!(l0_withheld_counts().2, 1);

        // Once dead L0 textures are released below cap, fallback_heap_properties allows L0 cleanly.
        release_live_l0(0xB101);
        let (props2, used_l0_2, pressure2) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
        assert!(used_l0_2 && !pressure2, "releasing live L0 must re-open fallback L0");
        assert_eq!(props2.Type, D3D12_HEAP_TYPE_CUSTOM);

        // Over OS local.Budget (5318 > 5226) with healthy host RAM and >= 512 MB non-local headroom
        // dynamically boosts the effective soft-L0 cap from 512 MB -> 768 MB (base + 256 MB burst).
        let over_os = MemorySample { local_usage: 5318 * MB, ..under_os };
        let _budget_over = set_test_residency_budget(cfg, Some(Box::new(move || Some(over_os))));
        let _burst_256 = set_test_soft_l0_burst_bytes(256 * MB);
        note_live_l0(0xB102, 512 * MB);
        let (props_burst, used_l0_burst, pressure_burst) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
        assert!(used_l0_burst && !pressure_burst, "over OS budget with headroom must allow L0 burst up to 768 MB");
        assert_eq!(props_burst.Type, D3D12_HEAP_TYPE_CUSTOM);

        // Reaching the 768 MB burst cap withholds L0 cleanly (bounded, never unbounded/doubled to 1024 MB).
        note_live_l0(0xB102, 768 * MB);
        let (props3, used_l0_3, pressure3) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
        assert!(!used_l0_3 && pressure3, "reaching 768 MB burst ceiling must withhold L0 and reclaim local");
        assert_eq!(props3.Type, D3D12_HEAP_TYPE_DEFAULT);
        assert_eq!(l0_withheld_counts().2, 2);

        // Disabling burst (`UCL_LOCAL_SOFT_L0_BURST_MB=0`) or breaching host RAM floor immediately
        // clamps back to the 512 MB base cap / withholds L0.
        note_live_l0(0xB102, 512 * MB);
        {
            let _burst_off = set_test_soft_l0_burst_bytes(0);
            let (props_off, used_l0_off, pressure_off) =
                unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
            assert!(!used_l0_off && pressure_off, "burst=0 must keep strict 512 MB cap even over OS budget");
            assert_eq!(props_off.Type, D3D12_HEAP_TYPE_DEFAULT);
            assert_eq!(l0_withheld_counts().2, 3);
        }
        {
            let _low_phys = set_test_host_memory_avail(Some(HostMemoryAvail {
                avail_phys: 200 * MB,
                avail_commit: 9000 * MB,
            }));
            let (props_low, used_l0_low, pressure_low) =
                unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
            assert!(!used_l0_low && pressure_low, "low host RAM must withhold burst L0 immediately");
            assert_eq!(props_low.Type, D3D12_HEAP_TYPE_DEFAULT);
        }
        {
            let _below_1024 = set_test_host_memory_avail(Some(HostMemoryAvail {
                avail_phys: 900 * MB,
                avail_commit: 9000 * MB,
            }));
            let (props_900, used_l0_900, pressure_900) =
                unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
            assert!(!used_l0_900 && pressure_900, "avail_phys = 900 MiB (< 1024 MiB) must clamp burst back to 512 MB cap");
            assert_eq!(props_900.Type, D3D12_HEAP_TYPE_DEFAULT);
        }
        {
            let _high_commit = crate::ram_telemetry::set_test_host_commit_pct(Some(93));
            let (props_93, used_l0_93, pressure_93) =
                unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
            assert!(!used_l0_93 && pressure_93, "commit = 93% (>= 92%) must clamp burst back to 512 MB cap");
            assert_eq!(props_93.Type, D3D12_HEAP_TYPE_DEFAULT);
        }

        // Once live L0 drops below cap, L0 fallback opens again cleanly.
        release_live_l0(0xB102);
        let (props4, used_l0_4, pressure4) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
        assert!(used_l0_4 && !pressure4, "releasing L0 below cap must re-open fallback L0");
        assert_eq!(props4.Type, D3D12_HEAP_TYPE_CUSTOM);

        // Boosted status_line reports effective L0 cap when over OS budget with headroom.
        let boosted_line = status_line(
            Some(Segment { usage: 5318 * MB, budget: 5226 * MB }),
            Some(Segment { usage: 2000 * MB, budget: 7395 * MB }),
        )
        .expect("status line");
        assert!(
            boosted_line.contains("l0_cap 768 MB (base 512 +256 MB)"),
            "expected boosted L0 cap telemetry in status_line, got: {boosted_line}"
        );

        reset_global_tracker_for_test();
    }

    #[test]
    fn track_and_untrack_live_l0_resource_enforces_cap_and_handles_aba_reuse() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_NONE;
        const MB: u64 = 1 << 20;

        let Ok(dev) = crate::gpu::agility::create_device(
            None,
            windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
        ) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let _vram = super::super::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _global = test_global_lock();
        reset_global_tracker_for_test();

        let cfg = BudgetConfig {
            local_bytes: Some(5000 * MB),
            local_os_margin_bytes: None,
            local_os_margin_auto: false,
            total_headroom_bytes: Some(512 * MB),
        };
        let under_os = MemorySample {
            local_usage: 5100 * MB,
            local_os_budget: 5226 * MB,
            non_local_usage: 1500 * MB,
            non_local_os_budget: 7395 * MB,
        };
        let _budget = set_test_residency_budget(cfg, Some(Box::new(move || Some(under_os))));
        let _l0_on = set_test_l0_fallback_enabled(true);
        let _discrete = set_test_device_uma(false);
        let _ok_ram = set_test_host_memory_avail(Some(HostMemoryAvail {
            avail_phys: 1200 * MB,
            avail_commit: 9000 * MB,
        }));
        let _ok_commit = crate::ram_telemetry::set_test_host_commit_pct(Some(80));

        // 1. Track two non-deferred committed L0 resources up to the 512 MiB cap.
        track_live_l0_resource(0xD001, 256 * MB);
        track_live_l0_resource(0xD002, 256 * MB);
        assert_eq!(live_l0_bytes(), 512 * MB);
        let (_, used_l0, pressure) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
        assert!(!used_l0 && pressure, "tracked non-deferred L0 resources must enforce soft_l0_cap");

        // 2. ABA address reuse overwrite: re-tracking 0xD001 with 64 MiB replaces 256 MiB cleanly
        //    without double-counting or underflowing, reopening headroom below 512 MiB.
        track_live_l0_resource(0xD001, 64 * MB);
        assert_eq!(live_l0_bytes(), 320 * MB);
        let (_, used_l0_reopened, pressure_reopened) =
            unsafe { fallback_heap_properties(&dev, true, false, D3D12_RESOURCE_FLAG_NONE, 16 * MB) };
        assert!(used_l0_reopened && !pressure_reopened);

        // 3. Adopt-style ABA clear + release idempotency (e.g. deferred forget followed by res_release).
        untrack_live_l0_resource(0xD001);
        assert_eq!(live_l0_bytes(), 256 * MB);
        untrack_live_l0_resource(0xD001); // idempotent double untrack
        assert_eq!(live_l0_bytes(), 256 * MB);
        untrack_live_l0_resource(0xD002);
        assert_eq!(live_l0_bytes(), 0);
        untrack_live_l0_resource(0xD002); // idempotent at zero
        assert_eq!(live_l0_bytes(), 0);

        reset_global_tracker_for_test();
    }

    #[test]
    fn os_trim_zero_yield_streak_resets_on_recovery_and_significant_vram_spike() {
        const MB: u64 = 1 << 20;
        let cfg = BudgetConfig {
            local_bytes: Some(5034 * MB),
            local_os_margin_bytes: Some(192 * MB),
            local_os_margin_auto: false,
            total_headroom_bytes: Some(512 * MB),
        };
        let over_sample = MemorySample {
            local_usage: 5300 * MB,
            local_os_budget: 5226 * MB,
            non_local_usage: 1500 * MB,
            non_local_os_budget: 7395 * MB,
        };
        let recovered_sample = MemorySample {
            local_usage: 4600 * MB,
            ..over_sample
        };

        let mut tracker = LocalBudgetTracker::new();
        let mut backoff = OsTrimBackoffState::default();
        let t0 = Instant::now();

        // Climb to streak=4 (8s TRIM_TO_BUDGET / 15s periodic cooldown) via 4 zero-yield trims.
        for i in 0..4u64 {
            let ti = t0 + Duration::from_secs(i * 10);
            assert!(backoff.should_run(ti, true));
            backoff.record_outcome(
                ti,
                true,
                0,
                Some(over_sample.local_usage),
                tracker.reclaim_backoff_reset_epoch(),
                tracker.committed_bytes_seq,
            );
        }
        assert_eq!(backoff.zero_yield_streak(), 4);
        let t_base = t0 + Duration::from_secs(30);
        // 500 ms later with no recovery and only tiny 64 KiB alloc: stays suppressed (cooldown 8 s).
        tracker.note_alloc(64 << 10);
        assert!(!backoff.sync_reset_signals(
            tracker.reclaim_backoff_reset_epoch(),
            tracker.committed_bytes_seq,
            Some(over_sample.local_usage + (64 << 10)),
        ));
        assert_eq!(backoff.zero_yield_streak(), 4);
        assert!(!backoff.should_run(t_base + Duration::from_millis(500), true));
        assert!(backoff.should_probe_fresh_sample(t_base + Duration::from_millis(500), true));

        // 1. Under-ceiling recovery via note_poll_under_ceiling bumps reset epoch -> immediate reset!
        tracker.note_poll_under_ceiling(recovered_sample, cfg);
        assert!(backoff.sync_reset_signals(
            tracker.reclaim_backoff_reset_epoch(),
            tracker.committed_bytes_seq,
            Some(over_sample.local_usage),
        ));
        assert_eq!(backoff.zero_yield_streak(), 0);
        // Fresh TRIM_TO_BUDGET at +500 ms now runs immediately (>= 250 ms base cooldown, NOT 8 s)!
        assert!(backoff.should_run(t_base + Duration::from_millis(500), true));

        // 2. Climb back to streak=4, then verify >= 64 MiB committed alloc jump resets immediately.
        for i in 0..4u64 {
            let ti = t_base + Duration::from_secs(10 + i * 10);
            backoff.record_outcome(
                ti,
                true,
                0,
                Some(over_sample.local_usage),
                tracker.reclaim_backoff_reset_epoch(),
                tracker.committed_bytes_seq,
            );
        }
        assert_eq!(backoff.zero_yield_streak(), 4);
        let t_base2 = t_base + Duration::from_secs(40);
        tracker.note_alloc(32 * MB); // < 64 MiB: still suppressed
        assert!(!backoff.sync_reset_signals(
            tracker.reclaim_backoff_reset_epoch(),
            tracker.committed_bytes_seq,
            Some(over_sample.local_usage + 32 * MB),
        ));
        assert!(!backoff.should_run(t_base2 + Duration::from_millis(500), true));

        tracker.note_alloc(32 * MB); // cumulative +64 MiB -> resets streak immediately!
        assert!(backoff.sync_reset_signals(
            tracker.reclaim_backoff_reset_epoch(),
            tracker.committed_bytes_seq,
            Some(over_sample.local_usage + 64 * MB),
        ));
        assert_eq!(backoff.zero_yield_streak(), 0);
        assert!(backoff.should_run(t_base2 + Duration::from_millis(500), true));

        // 3. Fresh DXGI probe during backoff: +16 MiB stays in backoff; +64 MiB triggers SpikeDetected;
        //    under-ceiling returns RecoveredUnderCeiling and resets streak without stalling.
        backoff.record_outcome(
            t_base2 + Duration::from_secs(1),
            true,
            0,
            Some(5300 * MB),
            tracker.reclaim_backoff_reset_epoch(),
            tracker.committed_bytes_seq,
        );
        assert_eq!(backoff.zero_yield_streak(), 1);
        assert_eq!(
            backoff.apply_fresh_probe(MemorySample { local_usage: 5316 * MB, ..over_sample }, cfg),
            FreshProbeAction::StayInBackoff
        );
        assert_eq!(backoff.zero_yield_streak(), 1);
        assert_eq!(
            backoff.apply_fresh_probe(MemorySample { local_usage: 5364 * MB, ..over_sample }, cfg),
            FreshProbeAction::SpikeDetected
        );
        assert_eq!(backoff.zero_yield_streak(), 0);

        backoff.record_outcome(
            t_base2 + Duration::from_secs(2),
            true,
            0,
            Some(5364 * MB),
            tracker.reclaim_backoff_reset_epoch(),
            tracker.committed_bytes_seq,
        );
        assert_eq!(backoff.zero_yield_streak(), 1);
        assert_eq!(
            backoff.apply_fresh_probe(recovered_sample, cfg),
            FreshProbeAction::RecoveredUnderCeiling
        );
        assert_eq!(backoff.zero_yield_streak(), 0);
    }

    #[test]
    fn vram_compact_toggle_and_severe_threshold_reset_local_backoff() {
        const MB: u64 = 1 << 20;
        assert!(parse_vram_compact_enabled(None));
        assert!(parse_vram_compact_enabled(Some("1")));
        assert!(!parse_vram_compact_enabled(Some("0")));
        assert!(!parse_vram_compact_enabled(Some("false")));
        assert!(!parse_vram_compact_enabled(Some("off")));

        let os_budget = 5226 * MB;
        let auto_ceiling = 5034 * MB;
        let cfg = BudgetConfig::local_only(auto_ceiling);
        let below_severe = MemorySample {
            local_usage: 5050 * MB,
            local_os_budget: os_budget,
            non_local_usage: 1000 * MB,
            non_local_os_budget: 7395 * MB,
        };
        // os_budget - 128 MB = 5098 MB.
        let at_severe = MemorySample {
            local_usage: os_budget - PROACTIVE_COMPACT_MARGIN_BYTES,
            ..below_severe
        };
        let over_severe = MemorySample {
            local_usage: at_severe.local_usage + 1,
            ..below_severe
        };
        assert!(!evaluate_severe_local_pressure(below_severe));
        assert!(!evaluate_severe_local_pressure(at_severe));
        assert!(evaluate_severe_local_pressure(over_severe));

        let _compact_on = set_test_vram_compact_enabled(true);
        let mut tracker = LocalBudgetTracker::new();
        let mut now = Instant::now();
        let reason = RefusalReason::Local { local_usage: below_severe.local_usage, local_budget: auto_ceiling };

        // Climb to streak=2 (4 s cooldown) while still below `os_budget - 128 MB`.
        assert!(matches!(
            tracker.check_residency(now, 4 * MB, cfg, || Some(below_severe)),
            CheckDecision::Refuse { request_reclaim: true, .. }
        ));
        let _ = tracker.finish_reclaim_sample(now, below_severe, 4 * MB, cfg, reason, Some(below_severe));
        now += Duration::from_secs(2);
        assert!(matches!(
            tracker.check_residency(now, 4 * MB, cfg, || Some(below_severe)),
            CheckDecision::Refuse { request_reclaim: true, .. }
        ));
        let _ = tracker.finish_reclaim_sample(now, below_severe, 4 * MB, cfg, reason, Some(below_severe));
        assert_eq!(tracker.zero_yield_streak(), 2);

        // Crossing `os_budget - 128 MB` (`5098 MB`) 1 s later resets streak immediately and wakes worker.
        now += RECLAIM_COOLDOWN;
        let woke = tracker.observe_sample_and_check(now, over_severe, cfg, HardPressureLevel::None, false);
        assert!(woke.is_some());
        assert_eq!(tracker.zero_yield_streak(), 0);

        // Inside severe band, another low-yield pass builds streak=1, then a +64 MiB usage spike
        // resets streak cleanly.
        let _ = tracker.finish_reclaim_sample(now, over_severe, 4 * MB, cfg, reason, Some(over_severe));
        assert_eq!(tracker.zero_yield_streak(), 1);
        let spike = MemorySample { local_usage: over_severe.local_usage + LOCAL_SPIKE_RESET_BYTES, ..over_severe };
        now += RECLAIM_COOLDOWN;
        assert!(tracker.observe_sample_and_check(now, spike, cfg, HardPressureLevel::None, false).is_some());
        assert_eq!(tracker.zero_yield_streak(), 0);

        // Verify crossing OS budget resets streak cleanly too.
        let _ = tracker.finish_reclaim_sample(now, over_severe, 4 * MB, cfg, reason, Some(over_severe));
        assert_eq!(tracker.zero_yield_streak(), 1);
        let over_os = MemorySample { local_usage: os_budget + MB, ..over_severe };
        now += RECLAIM_COOLDOWN;
        assert!(tracker
            .observe_sample_and_check(now, over_os, cfg, HardPressureLevel::LocalOverOsBudget, false)
            .is_some());
        assert_eq!(tracker.zero_yield_streak(), 0);

        // With `UCL_VRAM_COMPACT=0`, proactive `os_budget - 128 MiB` backoff reset stays disabled.
        let _compact_off = set_test_vram_compact_enabled(false);
        assert!(!compact_enabled());
        let _ = tracker.finish_reclaim_sample(now, below_severe, 4 * MB, cfg, reason, Some(below_severe));
        assert_eq!(tracker.zero_yield_streak(), 1);
        now += RECLAIM_COOLDOWN;
        let _ = tracker.observe_sample_and_check(now, over_severe, cfg, HardPressureLevel::None, false);
        assert_eq!(tracker.zero_yield_streak(), 1);
    }

    #[test]
    fn coarse_tail_emergency_reserve_respects_32mib_os_hard_and_total_caps() {
        const MB: u64 = 1 << 20;
        let soft_local = 4000 * MB;
        let os_local = 4064 * MB;
        let cfg = BudgetConfig {
            local_bytes: Some(soft_local),
            total_headroom_bytes: Some(256 * MB),
            ..BudgetConfig::disabled()
        };
        let base = MemorySample {
            local_usage: 4000 * MB,
            local_os_budget: os_local,
            non_local_usage: 1000 * MB,
            non_local_os_budget: 4000 * MB,
        };

        // Normal ceiling refuses even a 64 KiB allocation right at soft_local.
        assert!(matches!(
            check_ceilings(base, 64 << 10, cfg),
            Some(RefusalReason::Local { .. })
        ));
        // Coarse-tail emergency reserve allows up to +32 MiB over soft_local when below OS hard cap.
        assert!(check_ceilings_with_local_extra(base, 32 * MB, cfg, COARSE_TAIL_RESERVE_MAX_BYTES).is_none());
        // Exceeding soft_local + 32 MiB is refused even though OS hard cap is 64 MiB above soft_local.
        assert!(matches!(
            check_ceilings_with_local_extra(base, 32 * MB + (64 << 10), cfg, COARSE_TAIL_RESERVE_MAX_BYTES),
            Some(RefusalReason::Local { local_budget, .. }) if local_budget == soft_local + COARSE_TAIL_RESERVE_MAX_BYTES
        ));

        // When OS hard cap is only 16 MiB above soft_local, emergency reserve stops at OS hard cap.
        let tight_os = MemorySample { local_os_budget: 4016 * MB, ..base };
        assert!(check_ceilings_with_local_extra(tight_os, 16 * MB, cfg, COARSE_TAIL_RESERVE_MAX_BYTES).is_none());
        assert!(matches!(
            check_ceilings_with_local_extra(tight_os, 16 * MB + (64 << 10), cfg, COARSE_TAIL_RESERVE_MAX_BYTES),
            Some(RefusalReason::Local { local_budget, .. }) if local_budget == tight_os.local_os_budget
        ));

        // Total residency ceiling (local + non_local <= total_os - headroom) is never bypassed.
        let near_total = MemorySample {
            local_usage: 4000 * MB,
            local_os_budget: 4064 * MB,
            non_local_usage: 3808 * MB, // total = 7808 MB; ceiling = 8064 - 256 = 7808 MB
            non_local_os_budget: 4000 * MB,
        };
        assert!(matches!(
            check_ceilings_with_local_extra(near_total, 64 << 10, cfg, COARSE_TAIL_RESERVE_MAX_BYTES),
            Some(RefusalReason::TotalResidency { .. })
        ));
    }

    #[test]
    fn l0_spill_host_floor_1024mb_and_92pct_commit_gate_and_status_line_moved_delta() {
        const MB: u64 = 1 << 20;
        assert_eq!(DEFAULT_L0_SPILL_HOST_FLOOR_MB, 1024);
        assert_eq!(DEFAULT_L0_SPILL_COMMIT_PCT, 92);

        // Pure 1024 MiB / 92% commit gate:
        // - avail_phys = 900 MiB -> BLOCKS even when commit is healthy (80%)
        assert!(!l0_spill_host_headroom_ok_for(Some(900 * MB), Some(80), 1024, 92));
        // - commit = 92% or 93% -> BLOCKS even when avail_phys is healthy (1200 MiB)
        assert!(!l0_spill_host_headroom_ok_for(Some(1200 * MB), Some(92), 1024, 92));
        assert!(!l0_spill_host_headroom_ok_for(Some(1200 * MB), Some(93), 1024, 92));
        // - query failures fail closed
        assert!(!l0_spill_host_headroom_ok_for(None, Some(80), 1024, 92));
        assert!(!l0_spill_host_headroom_ok_for(Some(1200 * MB), None, 1024, 92));
        // - exact boundary & healthy (1200 MiB, 80%) -> ALLOWS
        assert!(l0_spill_host_headroom_ok_for(Some(1024 * MB), Some(91), 1024, 92));
        assert!(l0_spill_host_headroom_ok_for(Some(1200 * MB), Some(80), 1024, 92));

        // Live thread-local overrides match the pure gate and gate burst + status_line telemetry.
        let _vram = super::super::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _global = test_global_lock();
        reset_global_tracker_for_test();

        {
            let _ram = set_test_host_memory_avail(Some(HostMemoryAvail {
                avail_phys: 900 * MB,
                avail_commit: 9000 * MB,
            }));
            let _pct = crate::ram_telemetry::set_test_host_commit_pct(Some(80));
            assert!(!l0_spill_host_headroom_ok(), "avail_phys = 900 MiB must block L0 spill/migration/burst");
        }
        {
            let _ram = set_test_host_memory_avail(Some(HostMemoryAvail {
                avail_phys: 1200 * MB,
                avail_commit: 9000 * MB,
            }));
            let _pct = crate::ram_telemetry::set_test_host_commit_pct(Some(93));
            assert!(!l0_spill_host_headroom_ok(), "commit = 93% must block L0 spill/migration/burst");
        }
        {
            let _ram = set_test_host_memory_avail(None);
            let _pct = crate::ram_telemetry::set_test_host_commit_pct(Some(80));
            assert!(!l0_spill_host_headroom_ok(), "missing avail_phys must fail closed");
        }
        {
            let _ram = set_test_host_memory_avail(Some(HostMemoryAvail {
                avail_phys: 1200 * MB,
                avail_commit: 9000 * MB,
            }));
            let _pct = crate::ram_telemetry::set_test_host_commit_pct(None);
            assert!(!l0_spill_host_headroom_ok(), "missing commit_pct must fail closed");
        }
        {
            let _ram = set_test_host_memory_avail(Some(HostMemoryAvail {
                avail_phys: 1200 * MB,
                avail_commit: 9000 * MB,
            }));
            let _pct = crate::ram_telemetry::set_test_host_commit_pct(Some(80));
            assert!(l0_spill_host_headroom_ok(), "avail_phys = 1200 MiB & commit = 80% must allow");
        }

        // Pure soft-L0 burst split: burst=0 ALWAYS attributes 0 to Wave 2 spill; burst>0 credits
        // ONLY the portion strictly above `base_cap`.
        assert_eq!(soft_l0_burst_delta_bytes(512 * MB, 64 * MB, Some(512 * MB), 0), 0);
        assert_eq!(soft_l0_burst_delta_bytes(400 * MB, 64 * MB, Some(512 * MB), 256 * MB), 0);
        assert_eq!(soft_l0_burst_delta_bytes(480 * MB, 64 * MB, Some(512 * MB), 256 * MB), 32 * MB);
        assert_eq!(soft_l0_burst_delta_bytes(512 * MB, 64 * MB, Some(512 * MB), 256 * MB), 64 * MB);
        assert_eq!(soft_l0_burst_delta_bytes(600 * MB, 64 * MB, Some(512 * MB), 256 * MB), 64 * MB);

        // Per-interval L0 moved telemetry in status_line() tracks ONLY Wave 2 active spills /
        // migrations / burst, keeping pre-existing soft-L0 fallback placement strictly separate.
        let _budget = set_test_budget(Some(5000 * MB), None);
        let _burst_off = set_test_soft_l0_burst_bytes(0);
        let seg = Some(Segment { usage: 4900 * MB, budget: 5226 * MB });
        assert_eq!(l0_spill_bytes_total(), 0);
        assert_eq!(crate::ram_telemetry::l0_fallback_placed_bytes_total(), 0);

        // Pre-existing fallback placement with burst=0 updates `l0_fallback_placed` and `l0 1 / 64 MB`
        // while keeping Wave 2 `l0_spill_bytes_total() == 0` and `l0_moved=0 MB (+0 MB)`.
        note_fallback_l0(64 * MB);
        assert_eq!(crate::ram_telemetry::l0_fallback_placed_bytes_total(), 64 * MB);
        assert_eq!(l0_spill_bytes_total(), 0);
        let line0 = status_line(seg, None).expect("status line 0");
        assert!(line0.contains(", l0 1 / 64 MB"), "got: {line0}");
        assert!(line0.contains("l0_moved=0 MB (+0 MB)"), "got: {line0}");

        // Genuine Wave 2 spill (e.g. sparse L1->L0 migration or small-tex L0 spill) updates
        // `l0_spill_bytes_total()` and `l0_moved` delta without inflating fallback placement.
        crate::ram_telemetry::note_l0_spill_bytes(64 * MB);
        assert_eq!(l0_spill_bytes_total(), 64 * MB);
        assert_eq!(crate::ram_telemetry::l0_fallback_placed_bytes_total(), 64 * MB);
        let line1 = status_line(seg, None).expect("status line 1");
        assert!(line1.contains("l0_moved=64 MB (+64 MB)"), "got: {line1}");

        let line2 = status_line(seg, None).expect("status line 2");
        assert!(line2.contains("l0_moved=64 MB (+0 MB)"), "got: {line2}");

        // Soft-L0 burst above base cap (500 + 32 = 532 MiB over 512 MiB base cap -> 12 MiB
        // fallback + 20 MiB Wave 2 burst) splits cleanly with zero double-counting.
        let _burst_on = set_test_soft_l0_burst_bytes(256 * MB);
        note_live_l0(0xBEEF, 500 * MB);
        note_fallback_l0(32 * MB);
        assert_eq!(crate::ram_telemetry::l0_fallback_placed_bytes_total(), 76 * MB);
        assert_eq!(l0_spill_bytes_total(), 84 * MB);
        let line3 = status_line(seg, None).expect("status line 3");
        assert!(line3.contains("l0_moved=84 MB (+20 MB)"), "got: {line3}");

        reset_global_tracker_for_test();
    }

    #[test]
    fn small_tex_l0_quota_is_independent_and_always_proactive_respects_guards() {
        const MB: u64 = 1 << 20;
        let _g = test_global_lock();
        reset_global_tracker_for_test();
        let _budget = set_test_budget(Some(5000 * MB), None);

        assert_eq!(DEFAULT_SMALL_TEX_L0_CAP_MB, 384);
        assert_eq!(parse_small_tex_l0_cap_mb(None), Some(384 * MB));
        assert_eq!(parse_small_tex_l0_cap_mb(Some("")), Some(384 * MB));
        assert_eq!(parse_small_tex_l0_cap_mb(Some("0")), None);
        assert_eq!(parse_small_tex_l0_cap_mb(Some("256")), Some(256 * MB));
        assert_eq!(parse_small_tex_l0_cap_mb(Some("bad")), Some(384 * MB));

        {
            let _cap = set_test_small_tex_l0_cap_bytes(Some(256 * MB));
            assert_eq!(small_tex_l0_cap_bytes(), Some(256 * MB));
        }

        let healthy_host = Some(HostMemoryAvail {
            avail_phys: 2048 * MB,
            avail_commit: 8192 * MB,
        });
        let low_phys = Some(HostMemoryAvail {
            avail_phys: 128 * MB,
            avail_commit: 8192 * MB,
        });

        // Deferred soft-L0 cap being full (512 MiB) does NOT block dedicated small_tex L0 quota.
        note_live_l0(0xD001, 512 * MB);
        assert_eq!(live_l0_bytes(), 512 * MB);
        assert_eq!(small_tex_live_l0_bytes(), 0);
        assert!(should_allow_small_tex_l0_heap(
            true,
            false,
            D3D12_RESOURCE_FLAG_NONE,
            small_tex_live_l0_bytes(),
            2 * MB,
            Some(384 * MB),
            true,
            healthy_host,
            Some(256 * MB),
            Some(4096 * MB),
        ));

        // Dedicated 384 MiB cap rejects once full, and host/UMA/flag/residency guards all hold.
        track_small_tex_l0_resource(0xA001, 384 * MB);
        assert_eq!(small_tex_live_l0_bytes(), 384 * MB);
        assert_eq!(live_l0_bytes(), 512 * MB);
        assert!(!should_allow_small_tex_l0_heap(
            true,
            false,
            D3D12_RESOURCE_FLAG_NONE,
            small_tex_live_l0_bytes(),
            2 * MB,
            Some(384 * MB),
            true,
            healthy_host,
            Some(256 * MB),
            Some(4096 * MB),
        ));
        untrack_small_tex_l0_resource(0xA001);
        assert_eq!(small_tex_live_l0_bytes(), 0);
        assert!(!should_allow_small_tex_l0_heap(
            true, false, D3D12_RESOURCE_FLAG_NONE, 0, 2 * MB, None, true, healthy_host, Some(256 * MB), Some(4096 * MB),
        ));
        assert!(!should_allow_small_tex_l0_heap(
            true, true, D3D12_RESOURCE_FLAG_NONE, 0, 2 * MB, Some(384 * MB), true, healthy_host, Some(256 * MB), Some(4096 * MB),
        ));
        assert!(!should_allow_small_tex_l0_heap(
            true, false, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 0, 2 * MB, Some(384 * MB), true, healthy_host, Some(256 * MB), Some(4096 * MB),
        ));
        assert!(!should_allow_small_tex_l0_heap(
            true, false, D3D12_RESOURCE_FLAG_NONE, 0, 2 * MB, Some(384 * MB), false, healthy_host, Some(256 * MB), Some(4096 * MB),
        ));
        assert!(!should_allow_small_tex_l0_heap(
            true, false, D3D12_RESOURCE_FLAG_NONE, 0, 2 * MB, Some(384 * MB), true, low_phys, Some(256 * MB), Some(4096 * MB),
        ));

        // Always-proactive prefer_committed spills below soft_ceiling ONLY when all safety guards pass.
        let low_usage = MemorySample {
            local_usage: 2000 * MB,
            local_os_budget: 5226 * MB,
            non_local_usage: 512 * MB,
            non_local_os_budget: 8192 * MB,
        };
        let cfg = BudgetConfig {
            local_bytes: Some(4970 * MB),
            ..BudgetConfig::default()
        };
        assert!(should_soft_spill_to_l0_proactive_always(
            low_usage, 0, 16 * MB, cfg, true, false, false, D3D12_RESOURCE_FLAG_NONE,
            0, Some(512 * MB), 0, healthy_host, Some(256 * MB), Some(4096 * MB), true,
        ));
        assert!(!should_soft_spill_to_l0_proactive_always(
            low_usage, 0, 16 * MB, cfg, true, false, false, D3D12_RESOURCE_FLAG_NONE,
            0, Some(512 * MB), 0, healthy_host, Some(256 * MB), Some(4096 * MB), false,
        ), "strict host spill headroom gate must block always-proactive spill");
        assert!(!should_soft_spill_to_l0_proactive_always(
            low_usage, 0, 16 * MB, cfg, true, false, true, D3D12_RESOURCE_FLAG_NONE,
            0, Some(512 * MB), 0, healthy_host, Some(256 * MB), Some(4096 * MB), true,
        ), "buffers must never spill");
        assert!(!should_soft_spill_to_l0_proactive_always(
            low_usage, 0, 16 * MB, cfg, true, false, false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            0, Some(512 * MB), 0, healthy_host, Some(256 * MB), Some(4096 * MB), true,
        ), "UAV textures must never spill");
        assert!(!should_soft_spill_to_l0_proactive_always(
            low_usage, 0, 16 * MB, cfg, true, true, false, D3D12_RESOURCE_FLAG_NONE,
            0, Some(512 * MB), 0, healthy_host, Some(256 * MB), Some(4096 * MB), true,
        ), "UMA devices must never spill");
        assert!(!should_soft_spill_to_l0_proactive_always(
            low_usage, 0, 16 * MB, cfg, true, false, false, D3D12_RESOURCE_FLAG_NONE,
            500 * MB, Some(512 * MB), 0, healthy_host, Some(256 * MB), Some(4096 * MB), true,
        ), "soft-L0 cap must remain enforced");

        reset_global_tracker_for_test();
    }

    #[test]
    fn sparse_l0_mirror_quota_is_independent_and_cached_local_usage_tracks_samples() {
        const MB: u64 = 1 << 20;
        let _g = test_global_lock();
        reset_global_tracker_for_test();
        let _budget = set_test_budget(Some(5000 * MB), None);

        assert_eq!(DEFAULT_SPARSE_L0_MIRROR_CAP_MB, 512);
        assert_eq!(parse_sparse_l0_mirror_cap_mb(None), Some(512 * MB));
        assert_eq!(parse_sparse_l0_mirror_cap_mb(Some("")), Some(512 * MB));
        assert_eq!(parse_sparse_l0_mirror_cap_mb(Some("0")), None);
        assert_eq!(parse_sparse_l0_mirror_cap_mb(Some("256")), Some(256 * MB));
        assert_eq!(parse_sparse_l0_mirror_cap_mb(Some("bad")), Some(512 * MB));

        {
            let _cap = set_test_sparse_l0_mirror_cap_bytes(Some(256 * MB));
            assert_eq!(sparse_l0_mirror_cap_bytes(), Some(256 * MB));
        }

        let healthy_host = Some(HostMemoryAvail {
            avail_phys: 2048 * MB,
            avail_commit: 8192 * MB,
        });
        let low_phys = Some(HostMemoryAvail {
            avail_phys: 128 * MB,
            avail_commit: 8192 * MB,
        });

        // Full deferred (512 MiB) and small_tex (384 MiB) quotas must NOT block sparse L0 mirrors.
        note_live_l0(0xD001, 512 * MB);
        track_small_tex_l0_resource(0xA001, 384 * MB);
        assert_eq!(sparse_live_l0_bytes(), 0);
        assert_eq!(sparse_peak_l0_bytes(), 0);
        assert!(should_allow_sparse_l0_heap(
            true,
            false,
            sparse_live_l0_bytes(),
            4 * MB,
            Some(512 * MB),
            Some(true),
            healthy_host,
            Some(256 * MB),
            Some(4096 * MB),
        ));

        // Missing DXGI sample (`None`) must fail closed and defer proactive sparse L0 heap creation.
        assert!(!should_allow_sparse_l0_heap(
            true,
            false,
            sparse_live_l0_bytes(),
            4 * MB,
            Some(512 * MB),
            None,
            healthy_host,
            Some(256 * MB),
            Some(4096 * MB),
        ));

        // Full sparse quota blocks further sparse L0 heaps without touching deferred or small_tex.
        track_sparse_l0_resource(0xB001, 512 * MB);
        assert_eq!(sparse_live_l0_bytes(), 512 * MB);
        assert_eq!(sparse_peak_l0_bytes(), 512 * MB);
        assert_eq!(live_l0_bytes(), 512 * MB);
        assert_eq!(small_tex_live_l0_bytes(), 384 * MB);
        assert!(!should_allow_sparse_l0_heap(
            true,
            false,
            sparse_live_l0_bytes(),
            4 * MB,
            Some(512 * MB),
            Some(true),
            healthy_host,
            Some(256 * MB),
            Some(4096 * MB),
        ));
        untrack_sparse_l0_resource(0xB001);
        assert_eq!(sparse_live_l0_bytes(), 0);
        assert_eq!(sparse_peak_l0_bytes(), 512 * MB, "peak sparse L0 must persist after untrack");
        assert!(!should_allow_sparse_l0_heap(
            true, true, 0, 4 * MB, Some(512 * MB), Some(true), healthy_host, Some(256 * MB), Some(4096 * MB),
        ));
        assert!(!should_allow_sparse_l0_heap(
            true, false, 0, 4 * MB, None, Some(true), healthy_host, Some(256 * MB), Some(4096 * MB),
        ));
        assert!(!should_allow_sparse_l0_heap(
            true, false, 0, 4 * MB, Some(512 * MB), Some(false), healthy_host, Some(256 * MB), Some(4096 * MB),
        ));
        assert!(!should_allow_sparse_l0_heap(
            true, false, 0, 4 * MB, Some(512 * MB), Some(true), low_phys, Some(256 * MB), Some(4096 * MB),
        ));

        // Cached local VRAM usage updates from `update_hard_pressure` and resets cleanly.
        assert_eq!(cached_local_usage_bytes(), None);
        let sample = MemorySample {
            local_usage: 2500 * MB,
            local_os_budget: 5226 * MB,
            non_local_usage: 256 * MB,
            non_local_os_budget: 8192 * MB,
        };
        let cfg = BudgetConfig {
            local_bytes: Some(4970 * MB),
            ..BudgetConfig::default()
        };
        let _ = update_hard_pressure(sample, cfg);
        assert_eq!(cached_local_usage_bytes(), Some(2500 * MB));

        reset_global_tracker_for_test();
        assert_eq!(cached_local_usage_bytes(), None);
    }
}

//! Small sampled textures of the title that get no shared pages (`vram::place_pages` refuses them:
//! a 1D texture cannot be a reserved resource) on 4 KiB placements in heaps of UCL's own
//! (`UCL_SMALL_TEXTURES=1`), instead of a committed resource each: a committed resource takes at
//! least 64 KiB of video memory, and a title's thousands of tiny lookup textures (a few hundred
//! bytes each) took ~300 MiB that way.
//!
//! Only what the PC itself allows: no render target, depth or UAV flags, one sample, and
//! `GetResourceAllocationInfo` giving `D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT` (4 KiB) for the
//! description asking for it (its most detailed level fits in 64 KiB). Anything else, and a
//! texture the heaps here cannot take, is made committed as before.
//!
//! A texture's units are free again once its last reference goes (`gone`, where `late_release`
//! lets it go: the queues are past the work submitted before; with `UCL_LATE_RELEASE=0` nothing
//! is placed here). The heaps stay (4 MiB each).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use crate::util::HRESULT;

/// Zero-copy buffer size (64 KiB): all reused `small_tex` slots are `<= 64 KiB` tiled, and
/// subresources whose linear `GetCopyableFootprints` slice exceeds 64 KiB are copied in Y-strips.
const ZERO_BUF_BYTES: u64 = 64 << 10;
/// Reusable command-allocator/list ring depth for reused-slot zero-copies.
const ZERO_RING_SLOTS: usize = 8;

/// Monotonically incremented whenever `gone()` frees units in any `small_tex` heap, so
/// OOM-deferred placeholders know to retry once slots appear.
static SMALL_TEX_FREE_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Eager 1D/3D small textures that stayed on `small_tex::place` (Req (h)).
static EAGER_1D3D_TOTAL: AtomicU64 = AtomicU64::new(0);
static EAGER_1D3D_LIVE_COUNT: AtomicU64 = AtomicU64::new(0);
static EAGER_1D3D_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Count of eager `small_tex::place` reused-slot zero-copy failures (only incremented when
/// `defer_enabled()` is on).
static EAGER_ZERO_COPY_FAILED: AtomicU64 = AtomicU64::new(0);

/// Zero-on-reuse telemetry counters (Req (b)).
static ZERO_COPIES_COUNT: AtomicU64 = AtomicU64::new(0);
static ZERO_COPIES_BYTES: AtomicU64 = AtomicU64::new(0);
static ZERO_COPIES_SUBRESOURCES: AtomicU64 = AtomicU64::new(0);
static ZERO_COPIES_CPU_US: AtomicU64 = AtomicU64::new(0);
static ZERO_COPIES_RING_WAITS: AtomicU64 = AtomicU64::new(0);

/// Monotonic sequence generator for zero-copy fence values (never published to waiters until
/// after `native_queue_signal` and `ZERO_FENCES` have been updated).
static SMALL_TEX_ZERO_SEQ: AtomicU64 = AtomicU64::new(0);
/// Highest fence value published by any reused-slot zero-copy (lock-free fast path).
static SMALL_TEX_ZERO_VAL: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    // (of the test's own thread: tests that run meanwhile keep theirs)
    static TEST_DEFER_OVERRIDE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestDeferGuard {
    prev: u8,
}

#[cfg(test)]
impl Drop for TestDeferGuard {
    fn drop(&mut self) {
        TEST_DEFER_OVERRIDE.set(self.prev);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn enable_defer_for_test() -> TestDeferGuard {
    let prev = TEST_DEFER_OVERRIDE.replace(2);
    TestDeferGuard { prev }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn disable_defer_for_test() -> TestDeferGuard {
    let prev = TEST_DEFER_OVERRIDE.replace(1);
    TestDeferGuard { prev }
}

/// Pure parser for `UCL_DEFER_SMALL_TEX`: opt-in switch, default OFF.
pub(in crate::hle::d3d12x) fn parse_defer_small_tex(env: Option<&str>) -> bool {
    matches!(
        env.map(str::trim),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    )
}

/// Whether 2D `small_tex`-eligible textures start on the shared 4x4 zero placeholder
/// (`UCL_DEFER_SMALL_TEX=1|on|true`; default OFF, requires `UCL_SMALL_TEXTURES` & `UCL_LATE_RELEASE`).
pub(in crate::hle::d3d12x) fn defer_enabled() -> bool {
    #[cfg(test)]
    match TEST_DEFER_OVERRIDE.get() {
        1 => return false,
        2 => return true,
        _ => {}
    }
    if !enabled() || !super::late_release::enabled() {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_defer_small_tex(std::env::var("UCL_DEFER_SMALL_TEX").ok().as_deref());
        if on {
            crate::xlog_info!(
                "D3D12.X: UCL_DEFER_SMALL_TEX=1 - 2D small_tex textures stay on 4x4 zero placeholders until first use and reuse freed slots zeroed"
            );
        }
        on
    })
}

#[inline]
pub(super) fn free_epoch() -> u64 {
    SMALL_TEX_FREE_EPOCH.load(Ordering::Acquire)
}

/// `(total_placed, live_count, live_bytes)` of 1D and 3D small textures staying on eager `small_tex::place`.
pub(super) fn eager_1d3d_stats() -> (u64, u64, u64) {
    (
        EAGER_1D3D_TOTAL.load(Ordering::Relaxed),
        EAGER_1D3D_LIVE_COUNT.load(Ordering::Relaxed),
        EAGER_1D3D_LIVE_BYTES.load(Ordering::Relaxed),
    )
}

/// Count of eager `small_tex::place` reused-slot zero-copy failures.
pub(super) fn eager_zero_copy_failed() -> u64 {
    EAGER_ZERO_COPY_FAILED.load(Ordering::Relaxed)
}

/// `(count, bytes, subresources, cpu_us, ring_waits)` of reused-slot zero-copies.
pub(super) fn zero_copy_stats() -> (u64, u64, u64, u64, u64) {
    (
        ZERO_COPIES_COUNT.load(Ordering::Relaxed),
        ZERO_COPIES_BYTES.load(Ordering::Relaxed),
        ZERO_COPIES_SUBRESOURCES.load(Ordering::Relaxed),
        ZERO_COPIES_CPU_US.load(Ordering::Relaxed),
        ZERO_COPIES_RING_WAITS.load(Ordering::Relaxed),
    )
}

/// a placement unit: the small-resource alignment
const UNIT: u64 = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT as u64;
/// one heap of UCL's own (4 MiB on > 6 GiB GPUs, 2 MiB on <= 6 GiB GPUs)
const HEAP_BYTES: u64 = 4 << 20;
pub(in crate::hle::d3d12x) const TIGHT_VRAM_HEAP_BYTES: u64 = 2 << 20;
const UNITS: usize = (HEAP_BYTES / UNIT) as usize;

/// Choose `small_tex` heap granularity: 2 MiB (512 x 4 KiB units) on unified-memory Wine hosts
/// or `<= 6 GiB` GPUs to cut fragmentation and idle slack in half, and 4 MiB (1024 units)
/// otherwise.
pub(in crate::hle::d3d12x) const fn heap_bytes_for_host(
    adapter_vram_bytes: Option<u64>,
    under_wine: bool,
) -> u64 {
    if under_wine {
        return TIGHT_VRAM_HEAP_BYTES;
    }
    match adapter_vram_bytes {
        Some(b) if b > 0 && b <= SMALL_TEX_TIGHT_VRAM_BYTES => TIGHT_VRAM_HEAP_BYTES,
        _ => HEAP_BYTES,
    }
}

/// Choose `small_tex` heap granularity for native Windows by dedicated VRAM size.
pub(in crate::hle::d3d12x) const fn heap_bytes_for_vram(adapter_vram_bytes: Option<u64>) -> u64 {
    heap_bytes_for_host(adapter_vram_bytes, false)
}

/// DXGI local budget / VRAM threshold below which 4 KiB small-texture packing defaults on (9 GiB).
const LOW_VRAM_BUDGET_BYTES: u64 = 9 << 30;
/// Adapter VRAM threshold (`<= 6 GiB`) at or below which `UCL_SMALL_TEX_L0_SPILL=1` proactively
/// spills cold small textures into 4 MiB L0 heaps once local usage comes within
/// [`SMALL_TEX_PROACTIVE_L0_MARGIN_BYTES`] (`1024 MiB`) of local budget.
pub(in crate::hle::d3d12x) const SMALL_TEX_TIGHT_VRAM_BYTES: u64 = 6 << 30;
/// Proactive local-VRAM margin (`1024 MiB` below local budget) on `<= 6 GiB` GPUs when
/// `UCL_SMALL_TEX_L0_SPILL=1` is enabled.
pub(in crate::hle::d3d12x) const SMALL_TEX_PROACTIVE_L0_MARGIN_BYTES: u64 = 1024 << 20;
const LOCAL_SEG_CACHE_TTL: std::time::Duration = std::time::Duration::from_millis(100);

/// Opt-in L0 spill mode for `UCL_SMALL_TEX_L0_SPILL` (default OFF):
/// - `Off`: default OFF — never spills small textures to L0.
/// - `PressureOrProactive` (`"1"` / `"true"` / `"on"`): spills under local VRAM pressure, OR
///   proactively on `<= 6 GiB` GPUs once `local_usage >= local_budget.saturating_sub(1024 MiB)`.
/// - `AlwaysProactive` (`"2"` / `"proactive"` / `"always"`): spills cold small sampled textures
///   to L0 immediately from startup (while strictly enforcing all host RAM, commit, soft-L0 cap,
///   and non-local headroom guards).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum SmallTexL0SpillMode {
    Off,
    PressureOrProactive,
    AlwaysProactive,
}

impl SmallTexL0SpillMode {
    #[inline]
    pub(in crate::hle::d3d12x) const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

pub(in crate::hle::d3d12x) fn parse_l0_spill_mode(env: Option<&str>) -> SmallTexL0SpillMode {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => {
            SmallTexL0SpillMode::PressureOrProactive
        }
        Some(v)
            if v == "2"
                || v.eq_ignore_ascii_case("proactive")
                || v.eq_ignore_ascii_case("always") =>
        {
            SmallTexL0SpillMode::AlwaysProactive
        }
        _ => SmallTexL0SpillMode::Off,
    }
}

#[cfg(test)]
fn parse_l0_spill_enabled(env: Option<&str>) -> bool {
    parse_l0_spill_mode(env).is_enabled()
}

#[cfg(test)]
thread_local! {
    static TEST_L0_SPILL_OVERRIDE: std::cell::Cell<Option<SmallTexL0SpillMode>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct TestL0SpillGuard {
    prev: Option<SmallTexL0SpillMode>,
}

#[cfg(test)]
impl Drop for TestL0SpillGuard {
    fn drop(&mut self) {
        TEST_L0_SPILL_OVERRIDE.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
fn set_test_l0_spill_enabled(enabled: bool) -> TestL0SpillGuard {
    let mode = if enabled {
        SmallTexL0SpillMode::PressureOrProactive
    } else {
        SmallTexL0SpillMode::Off
    };
    let prev = TEST_L0_SPILL_OVERRIDE.with(|c| c.replace(Some(mode)));
    TestL0SpillGuard { prev }
}

/// Active `UCL_SMALL_TEX_L0_SPILL` mode (opt-in default OFF).
fn l0_spill_mode() -> SmallTexL0SpillMode {
    #[cfg(test)]
    if let Some(ov) = TEST_L0_SPILL_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static MODE: std::sync::OnceLock<SmallTexL0SpillMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let env = std::env::var("UCL_SMALL_TEX_L0_SPILL").ok();
        let mode = parse_l0_spill_mode(env.as_deref());
        match mode {
            SmallTexL0SpillMode::Off => {}
            SmallTexL0SpillMode::PressureOrProactive => crate::xlog_info!(
                "D3D12.X: UCL_SMALL_TEX_L0_SPILL=1 - cold small textures spill into L0 heaps under local pressure or proactively within 1024 MiB of local budget on <= 6 GiB GPUs"
            ),
            SmallTexL0SpillMode::AlwaysProactive => crate::xlog_info!(
                "D3D12.X: UCL_SMALL_TEX_L0_SPILL=2 - cold small textures spill proactively into L0 heaps from startup when host/L0 guards hold"
            ),
        }
        mode
    })
}

/// Whether cold read-only small sampled textures may spill into `CUSTOM(L0)` heaps.
#[cfg(test)]
fn l0_spill_enabled() -> bool {
    l0_spill_mode().is_enabled()
}

/// Whether `UCL_SMALL_TEX_L0_SPILL=2` (`AlwaysProactive`) is active for startup proactive L0
/// spilling (used by `vram::deferred` for `prefer_committed` cold sampled textures).
pub(super) fn is_always_proactive_l0_spill() -> bool {
    l0_spill_mode() == SmallTexL0SpillMode::AlwaysProactive
}

fn cached_adapter_vram_bytes(dev: &ID3D12Device) -> Option<u64> {
    static VRAM_BYTES: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *VRAM_BYTES.get_or_init(|| {
        super::memory_report::active_device_dedicated_vram_bytes()
            .or_else(|| super::memory_report::local_vram_budget_for(Some(dev)))
    })
}

fn cached_local_segment() -> Option<super::memory_report::Segment> {
    static CACHE: Mutex<Option<(std::time::Instant, Option<super::memory_report::Segment>)>> =
        Mutex::new(None);
    let now = std::time::Instant::now();
    if let Ok(g) = CACHE.lock() {
        if let Some((at, seg)) = *g {
            if now.saturating_duration_since(at) < LOCAL_SEG_CACHE_TTL {
                return seg;
            }
        }
    }
    let fresh = super::memory_report::local_segment();
    if let Ok(mut g) = CACHE.lock() {
        *g = Some((now, fresh));
    }
    fresh
}

/// Pure eligibility check: only single-sample, non-buffer, read-only sampled textures (no RT/DS/UAV)
/// qualify for 4 KiB placement and cold L0 heap spilling.
fn is_cold_sampled_small_tex_desc(desc: &D3D12_RESOURCE_DESC) -> bool {
    let shut = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        && desc.Dimension != D3D12_RESOURCE_DIMENSION_UNKNOWN
        && (desc.Flags & shut).0 == 0
        && desc.SampleDesc.Count == 1
}

/// Pure trigger predicate deciding whether local VRAM pressure or proactive headroom policy asks
/// `small_tex::place` to spill cold small sampled textures into 4 MiB `CUSTOM(L0)` heaps:
/// - `Off`: always `false`.
/// - `AlwaysProactive` (`UCL_SMALL_TEX_L0_SPILL=2` / `proactive`): `true` immediately from startup.
/// - `PressureOrProactive` (`UCL_SMALL_TEX_L0_SPILL=1`): `true` when `local_pressure` is active,
///   OR on `<= 6 GiB` GPUs once `local_usage >= local_budget.saturating_sub(1024 MiB)`.
pub(in crate::hle::d3d12x) fn small_tex_l0_trigger_active(
    mode: SmallTexL0SpillMode,
    local_pressure: bool,
    adapter_vram_bytes: Option<u64>,
    local_segment: Option<super::memory_report::Segment>,
) -> bool {
    match mode {
        SmallTexL0SpillMode::Off => false,
        SmallTexL0SpillMode::AlwaysProactive => true,
        SmallTexL0SpillMode::PressureOrProactive => {
            if local_pressure {
                return true;
            }
            let Some(seg) = local_segment else {
                return false;
            };
            if seg.budget == 0 {
                return false;
            }
            let tight_gpu = adapter_vram_bytes
                .filter(|&b| b > 0)
                .unwrap_or(seg.budget)
                <= SMALL_TEX_TIGHT_VRAM_BYTES;
            tight_gpu && seg.usage >= seg.budget.saturating_sub(SMALL_TEX_PROACTIVE_L0_MARGIN_BYTES)
        }
    }
}

/// Pure policy deciding whether `small_tex::place` should prefer a 4 MiB `CUSTOM(L0)` non-local
/// heap over an `L1` local VRAM heap (exact discrete-GPU, soft-L0 cap, host-RAM/commit floors,
/// and combined OS residency ceiling are enforced via `vram::fallback_heap_properties`, plus the
/// strict `1024 MiB / 92%` host headroom gate `l0_host_headroom_ok`).
fn should_prefer_l0_heap(
    desc: &D3D12_RESOURCE_DESC,
    spill_enabled: bool,
    local_pressure: bool,
    l0_host_headroom_ok: bool,
    host_phys_low: bool,
    hard_total_pressure: bool,
    non_local_low: bool,
) -> bool {
    spill_enabled
        && is_cold_sampled_small_tex_desc(desc)
        && local_pressure
        && l0_host_headroom_ok
        && !host_phys_low
        && !hard_total_pressure
        && !non_local_low
}

/// Pure combined policy incorporating `SmallTexL0SpillMode`, proactive `<= 6 GiB` headroom
/// triggering, and all host-RAM / commit / residency guards.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) fn should_prefer_l0_heap_proactive(
    desc: &D3D12_RESOURCE_DESC,
    mode: SmallTexL0SpillMode,
    local_pressure: bool,
    adapter_vram_bytes: Option<u64>,
    local_segment: Option<super::memory_report::Segment>,
    l0_host_headroom_ok: bool,
    host_phys_low: bool,
    hard_total_pressure: bool,
    non_local_low: bool,
) -> bool {
    let triggered = small_tex_l0_trigger_active(mode, local_pressure, adapter_vram_bytes, local_segment);
    should_prefer_l0_heap(
        desc,
        mode.is_enabled(),
        triggered,
        l0_host_headroom_ok,
        host_phys_low,
        hard_total_pressure,
        non_local_low,
    )
}

fn enabled_for_budget(env: Option<&str>, under_wine: bool, local_budget_bytes: Option<u64>) -> bool {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        Some(_) => true,
        None => under_wine || local_budget_bytes.is_some_and(|b| b > 0 && b < LOW_VRAM_BUDGET_BYTES),
    }
}

#[cfg(test)]
fn enabled_for(env: Option<&str>, under_wine: bool) -> bool {
    enabled_for_budget(env, under_wine, None)
}

/// Whether small sampled textures go on 4 KiB placements (`UCL_SMALL_TEXTURES=1`, or default on
/// under Wine and on native Windows adapters with < 9 GiB DXGI local budget where thousands of
/// tiny committed textures waste 64 KiB each; `UCL_SMALL_TEXTURES=0` disables).
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var("UCL_SMALL_TEXTURES").ok();
        let under_wine = crate::util::under_wine();
        let budget = if env.as_deref().map(str::trim).is_some_and(|s| !s.is_empty()) || under_wine {
            None
        } else {
            super::memory_report::local_vram_budget_for(None)
        };
        enabled_for_budget(env.as_deref(), under_wine, budget)
    })
}

/// Diagnostic counters for reused `small_tex` slots checking whether the previous owner still has
/// live SRV/T#/list references when its placement units are handed to a new texture (`rev#4214`,
/// split in `rev#4222`).
/// `[0]` old owners checked, `[1]` `shared_by_real > 0` (`console_heap::NAMES` on `real_raw`),
/// `[2]` `shared_by_placeholder > 0` (`console_heap::NAMES` on `title_key` when deferred),
/// `[3]` still in `TRACKED_SRVS` shared, `[4]` still in `TRACKED_SRVS` staging,
/// `[5]` referenced in open recorded `list_x` lists, `[6]` contended/skipped `try_lock` checks.
static REUSE_OWNER_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static REUSE_OWNER_LOGGED: AtomicU64 = AtomicU64::new(0);

/// Snapshot of reused-slot previous-owner diagnostics.
pub(super) fn reuse_owner_stats() -> [u64; 7] {
    std::array::from_fn(|i| REUSE_OWNER_STATS[i].load(Ordering::Relaxed))
}

fn split_reuse_owner_shared_names(
    title_key: usize,
    real_raw: usize,
    mut live_names: impl FnMut(usize) -> usize,
) -> (usize, usize) {
    let by_real = live_names(real_raw);
    let by_placeholder = if title_key != real_raw {
        live_names(title_key)
    } else {
        0
    };
    (by_real, by_placeholder)
}

#[derive(Clone, Copy)]
struct LastSmallTexOwner {
    title_key: usize,
    real_raw: usize,
    fmt: u32,
    width: u64,
    height: u32,
    mips: u16,
    bytes: u64,
    freed_at: Instant,
}

fn check_reused_old_owners(old_owners: &[LastSmallTexOwner]) {
    if old_owners.is_empty() || !defer_enabled() {
        return;
    }
    for old in old_owners {
        REUSE_OWNER_STATS[0].fetch_add(1, Ordering::Relaxed);
        let (shared_by_real, shared_by_placeholder) = split_reuse_owner_shared_names(
            old.title_key,
            old.real_raw,
            super::console_heap::live_name_count,
        );
        let (tracked, staging) = match super::vram::try_tracked_srv_counts(old.title_key) {
            Some(c) => c,
            None => {
                REUSE_OWNER_STATS[6].fetch_add(1, Ordering::Relaxed);
                (0, 0)
            }
        };
        let (open_lists, skipped) =
            super::list_x::try_count_recorded_lists_referencing(old.title_key, old.real_raw);
        if skipped > 0 {
            REUSE_OWNER_STATS[6].fetch_add(skipped as u64, Ordering::Relaxed);
        }
        if shared_by_real > 0 {
            REUSE_OWNER_STATS[1].fetch_add(1, Ordering::Relaxed);
        }
        if shared_by_placeholder > 0 {
            REUSE_OWNER_STATS[2].fetch_add(1, Ordering::Relaxed);
        }
        if tracked > 0 {
            REUSE_OWNER_STATS[3].fetch_add(1, Ordering::Relaxed);
        }
        if staging > 0 {
            REUSE_OWNER_STATS[4].fetch_add(1, Ordering::Relaxed);
        }
        if open_lists > 0 {
            REUSE_OWNER_STATS[5].fetch_add(1, Ordering::Relaxed);
        }
        // Only burn the 20 warning slots on actual bugs (`shared_by_real > 0 || open_lists > 0`).
        if shared_by_real > 0 || open_lists > 0 {
            let idx = REUSE_OWNER_LOGGED.fetch_add(1, Ordering::Relaxed);
            if idx < 20 {
                let age_ms = old.freed_at.elapsed().as_millis();
                crate::xlog_info!(
                    "D3D12.X: small_tex reuse old-owner #{}: {}x{} mips={} fmt={} bytes={} age={}ms | shared_real={} shared_ph={} tracked_srv={} staging_srv={} open_lists={}",
                    idx + 1,
                    old.width,
                    old.height,
                    old.mips,
                    old.fmt,
                    old.bytes,
                    age_ms,
                    shared_by_real,
                    shared_by_placeholder,
                    tracked,
                    staging,
                    open_lists,
                );
            }
        }
    }
}

/// The units of one heap: first fit of a run of `n`.
struct Units {
    used: Vec<bool>,
    /// True for units that have been freed at least once since heap creation (must be zeroed on reuse).
    dirty: Vec<bool>,
    /// Most recent freed owner of each unit, used only for read-only reuse diagnostics (`rev#4214`).
    last_owner: Vec<Option<LastSmallTexOwner>>,
    used_units: usize,
    /// no run of this many free units is left (`usize::MAX`: not known): a full heap is not walked
    /// again at every texture placed, and a title fills a hundred of them
    no_run: usize,
}

impl Units {
    fn new_with_bytes(heap_bytes: u64) -> Self {
        let count = (heap_bytes / UNIT).max(1) as usize;
        Units {
            used: vec![false; count],
            dirty: vec![false; count],
            last_owner: vec![None; count],
            used_units: 0,
            no_run: usize::MAX,
        }
    }

    #[cfg(test)]
    fn new() -> Self {
        Self::new_with_bytes(HEAP_BYTES)
    }

    fn is_empty(&self) -> bool {
        self.used_units == 0
    }

    /// Take first-fit run of `n` units. Returns `(first_unit, reused, old_owners)` where `reused`
    /// is true if any unit in the run was previously freed by `give_dirty`.
    fn take_with_owners(&mut self, n: usize) -> Option<(usize, bool, Vec<LastSmallTexOwner>)> {
        if n >= self.no_run || self.used_units + n > self.used.len() {
            return None;
        }
        let mut run = 0;
        for i in 0..self.used.len() {
            run = if self.used[i] { 0 } else { run + 1 };
            if run == n {
                let first = i + 1 - n;
                let reused = self.dirty[first..=i].iter().any(|&d| d);
                let mut owners = Vec::new();
                if reused {
                    for slot in &mut self.last_owner[first..=i] {
                        if let Some(o) = slot.take() {
                            if !owners.iter().any(|e: &LastSmallTexOwner| {
                                e.title_key == o.title_key && e.real_raw == o.real_raw
                            }) {
                                owners.push(o);
                            }
                        }
                    }
                }
                self.used[first..=i].iter_mut().for_each(|u| *u = true);
                self.used_units += n;
                return Some((first, reused, owners));
            }
        }
        self.no_run = n;
        None
    }

    /// Take first-fit run of `n` units. Returns `(first_unit, reused)` where `reused` is true if
    /// any unit in the run was previously freed by `give_dirty`.
    #[cfg(test)]
    fn take(&mut self, n: usize) -> Option<(usize, bool)> {
        self.take_with_owners(n).map(|(first, reused, _)| (first, reused))
    }

    /// Free units after a live texture is retired: marks them `dirty` so the next occupant zeros them.
    #[cfg(test)]
    fn give_dirty(&mut self, first: usize, n: usize) {
        self.used[first..first + n].iter_mut().for_each(|u| *u = false);
        self.dirty[first..first + n].iter_mut().for_each(|d| *d = true);
        self.used_units = self.used_units.saturating_sub(n);
        self.no_run = usize::MAX;
    }

    /// Free units after a live texture is retired, recording its metadata for reuse diagnostics.
    fn give_dirty_with_owner(&mut self, first: usize, n: usize, owner: LastSmallTexOwner) {
        self.used[first..first + n].iter_mut().for_each(|u| *u = false);
        self.dirty[first..first + n].iter_mut().for_each(|d| *d = true);
        self.last_owner[first..first + n].iter_mut().for_each(|o| *o = Some(owner));
        self.used_units = self.used_units.saturating_sub(n);
        self.no_run = usize::MAX;
    }

    /// Roll back a failed reservation before publication: leaves `dirty` unchanged.
    fn give_rollback(&mut self, first: usize, n: usize) {
        self.used[first..first + n].iter_mut().for_each(|u| *u = false);
        self.used_units = self.used_units.saturating_sub(n);
        self.no_run = usize::MAX;
    }
}

struct LivePlacement {
    heap_idx: usize,
    first: usize,
    units: usize,
    /// Key in `title_textures::Table` (`placeholder_raw` for deferred `place_unadopted`,
    /// `real_raw` for eager `place`).
    title_key: usize,
    /// True when an eager 1D/3D texture stayed on `small_tex::place` (Req (h)).
    eager_1d3d: bool,
    fmt: u32,
    width: u64,
    height: u32,
    mips: u16,
}

struct PoolHeap {
    heap: ID3D12Heap,
    units: Units,
    bytes: u64,
    is_l0: bool,
}

struct Pool {
    /// the device the heaps are of
    dev: usize,
    /// backing 2/4 MiB heaps by stable slot index (`None` when an empty heap has been detached for GPU retirement)
    heaps: Vec<Option<PoolHeap>>,
    free_slots: Vec<usize>,
    /// live texture real raw pointer → placement metadata
    live: HashMap<usize, LivePlacement>,
    units_live: usize,
}

impl Pool {
    fn push_heap(&mut self, heap: ID3D12Heap, units: Units, bytes: u64, is_l0: bool) -> usize {
        let entry = PoolHeap { heap, units, bytes, is_l0 };
        if let Some(slot) = self.free_slots.pop() {
            debug_assert!(self.heaps[slot].is_none());
            self.heaps[slot] = Some(entry);
            slot
        } else {
            self.heaps.push(Some(entry));
            self.heaps.len() - 1
        }
    }

    fn take_in_tier(&mut self, n: usize, want_l0: bool) -> Option<(usize, usize, usize, bool, Vec<LastSmallTexOwner>)> {
        if super::vram::compact_enabled() {
            // Pack fullest non-empty fitting heaps first so sparse/nearly-empty heaps drain cleanly
            // toward `used_units == 0` instead of being re-dirtied; use empty heaps only last.
            let mut partial: Vec<(usize, usize)> = Vec::new();
            let mut empty_slots: Vec<usize> = Vec::new();
            for (k, slot) in self.heaps.iter().enumerate() {
                let Some(ph) = slot else { continue };
                if ph.is_l0 != want_l0 || n >= ph.units.no_run || ph.units.used_units + n > ph.units.used.len() {
                    continue;
                }
                if ph.units.used_units > 0 {
                    partial.push((ph.units.used_units, k));
                } else {
                    empty_slots.push(k);
                }
            }
            partial.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_, k) in partial.into_iter().chain(empty_slots.into_iter().map(|k| (0, k))) {
                let ph = self.heaps[k].as_mut().unwrap();
                if let Some((first, reused, owners)) = ph.units.take_with_owners(n) {
                    return Some((ph.heap.as_raw() as usize, k, first, reused, owners));
                }
            }
            None
        } else {
            self.heaps.iter_mut().enumerate().find_map(|(k, slot)| {
                let ph = slot.as_mut().filter(|ph| ph.is_l0 == want_l0)?;
                ph.units.take_with_owners(n).map(|(first, reused, owners)| (ph.heap.as_raw() as usize, k, first, reused, owners))
            })
        }
    }

    #[cfg(test)]
    fn take(&mut self, n: usize) -> Option<(usize, usize, usize, bool)> {
        self.take_in_tier(n, false).map(|(raw, k, first, reused, _)| (raw, k, first, reused))
    }
}

pub(super) struct ReclaimedSmallTexHeap {
    pub(super) heap: ID3D12Heap,
    pub(super) bytes: u64,
    pub(super) alloc_bytes: u64,
    pub(super) is_l0: bool,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// Reserve `n` 4 KiB placement units on `dev`, preferring L0 heaps when `prefer_l0` is true.
/// Returns `(heap_raw, heap_index, first_unit, reused, newly_installed_l0_heap_raw)`.
/// Never holds `POOL` across `make_heap`, `reclaim`, or dropping an unused candidate heap.
fn take_units_with_tier_and_bytes(
    dev: usize,
    n: usize,
    heap_bytes: u64,
    prefer_l0: bool,
    mut make_heap: impl FnMut(bool) -> Option<(ID3D12Heap, bool)>,
    reclaim: impl FnOnce(),
) -> Option<(usize, usize, usize, bool, Option<usize>, Vec<LastSmallTexOwner>)> {
    let take_existing = |want_l0: bool| -> Option<Option<(usize, usize, usize, bool, Vec<LastSmallTexOwner>)>> {
        let mut g = POOL.lock().unwrap();
        let pool = g.get_or_insert_with(|| Pool {
            dev,
            heaps: Vec::new(),
            free_slots: Vec::new(),
            live: HashMap::new(),
            units_live: 0,
        });
        (pool.dev == dev).then(|| pool.take_in_tier(n, want_l0))
    };
    if let Some((raw, idx, first, reused, owners)) = take_existing(prefer_l0)? {
        return Some((raw, idx, first, reused, None, owners));
    }
    let mut candidate = make_heap(prefer_l0);
    if candidate.is_none() && prefer_l0 {
        // L0 heap creation was withheld (e.g. L0 cap, host RAM floor, or UMA): reuse any existing
        // L1 heap with room at zero new VRAM cost before triggering reclaim or a new L1 heap.
        if let Some((raw, idx, first, reused, owners)) = take_existing(false)? {
            return Some((raw, idx, first, reused, None, owners));
        }
        candidate = make_heap(false);
    }
    if candidate.is_none() {
        reclaim();
        if let Some((raw, idx, first, reused, owners)) = take_existing(prefer_l0)? {
            return Some((raw, idx, first, reused, None, owners));
        }
        if prefer_l0 {
            if let Some((raw, idx, first, reused, owners)) = take_existing(false)? {
                return Some((raw, idx, first, reused, None, owners));
            }
        }
        candidate = make_heap(false);
    }

    // Another placement or release may have made room. The candidate is owned outside this
    // guard's scope so returning an existing placement or rejecting the device releases it unlocked.
    let (heap, is_l0) = candidate?;
    let mut g = POOL.lock().unwrap();
    let Some(pool) = g.as_mut().filter(|pool| pool.dev == dev) else {
        drop(g);
        drop(heap);
        return None;
    };
    if let Some((raw, idx, first, reused, owners)) = pool.take_in_tier(n, is_l0) {
        drop(g);
        drop(heap);
        return Some((raw, idx, first, reused, None, owners));
    }
    let raw = heap.as_raw() as usize;
    let mut units = Units::new_with_bytes(heap_bytes);
    let (first, reused, owners) = units.take_with_owners(n)?;
    let heap_index = pool.push_heap(heap, units, heap_bytes, is_l0);
    let live_tier_heaps = pool
        .heaps
        .iter()
        .filter(|h| h.as_ref().is_some_and(|ph| ph.is_l0 == is_l0))
        .count();
    let heap_mb = heap_bytes >> 20;
    if live_tier_heaps <= 4 || live_tier_heaps.is_power_of_two() {
        if is_l0 {
            crate::xlog_info!(
                "D3D12.X: small textures: L0 heap {live_tier_heaps} of {heap_mb} MiB made (cold non-local spill under dedicated L0 quota)"
            );
        } else {
            let prio = if super::residency_priority::enabled() {
                "normal (UCL_RESIDENCY_PRIORITY)"
            } else {
                "default, no override (as for a committed texture)"
            };
            crate::xlog_info!(
                "D3D12.X: small textures: heap {live_tier_heaps} of {heap_mb} MiB made, residency priority: {prio}"
            );
        }
    }
    Some((raw, heap_index, first, reused, is_l0.then_some(raw), owners))
}

#[cfg(test)]
fn take_units_with_tier(
    dev: usize,
    n: usize,
    prefer_l0: bool,
    make_heap: impl FnMut(bool) -> Option<(ID3D12Heap, bool)>,
    reclaim: impl FnOnce(),
) -> Option<(usize, usize, usize, Option<usize>)> {
    take_units_with_tier_and_bytes(dev, n, HEAP_BYTES, prefer_l0, make_heap, reclaim)
        .map(|(raw, idx, first, _, l0, _)| (raw, idx, first, l0))
}

#[cfg(test)]
fn take_units(
    dev: usize,
    n: usize,
    mut make_heap: impl FnMut() -> Option<ID3D12Heap>,
    reclaim: impl FnOnce(),
) -> Option<(usize, usize, usize)> {
    take_units_with_tier(dev, n, false, |_| make_heap().map(|h| (h, false)), reclaim)
        .map(|(raw, idx, first, _)| (raw, idx, first))
}

/// The units `desc` takes on a 4 KiB placement, or None when the PC does not place it so.
pub(super) unsafe fn units_for(dev: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<usize> {
    if !is_cold_sampled_small_tex_desc(desc) {
        return None;
    }
    let mut small = *desc;
    small.Alignment = UNIT;
    let info = dev.GetResourceAllocationInfo(0, &[small]);
    (info.Alignment == UNIT && info.SizeInBytes != u64::MAX && info.SizeInBytes > 0 && info.SizeInBytes <= D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64)
        .then(|| info.SizeInBytes.div_ceil(UNIT) as usize)
}

/// Whether `place` would put `desc` on 4 KiB units for device `this`: its gates, without taking
/// units (it can still fail to make a heap).
pub(super) unsafe fn would_place(this: *mut c_void, desc: &D3D12_RESOURCE_DESC) -> bool {
    if !enabled() || !super::late_release::enabled() {
        return false;
    }
    if POOL.lock().unwrap().as_ref().is_some_and(|pool| pool.dev != this as usize) {
        return false;
    }
    ID3D12Device::from_raw_borrowed(&this).is_some_and(|dev| units_for(dev, desc).is_some())
}

enum ZeroSubmitError {
    BeforeExecute(String),
    AfterExecute(String),
}

impl std::fmt::Display for ZeroSubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BeforeExecute(msg) | Self::AfterExecute(msg) => f.write_str(msg),
        }
    }
}

#[cfg(test)]
type ZeroSignalHook = Box<dyn FnOnce(u64) + Send>;
#[cfg(test)]
static TEST_BEFORE_ZERO_SIGNAL: Mutex<Option<ZeroSignalHook>> = Mutex::new(None);
#[cfg(test)]
static TEST_FAIL_ZERO_SIGNAL_ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct ZeroState {
    upload_q: ID3D12CommandQueue,
    fence: ID3D12Fence,
    zero_buf: ID3D12Resource,
    ring: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>,
    /// Ring slots retired after `ExecuteCommandLists` succeeded but `Signal` failed, so their
    /// command allocator/list are never reset while the GPU may still execute them.
    retired_ring: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
}

unsafe impl Send for ZeroState {}

/// Per-device recording state for reused-slot zero-copies. Never held across `POOL`!
static ZERO_STATES: Mutex<Option<HashMap<usize, ZeroState>>> = Mutex::new(None);
/// Per-device `(upload_q_raw, fence, last_val)` snapshot read by `wait_zero_copies` without
/// contending with `ZERO_STATES` recording. Never held across `queue_submit`.
static ZERO_FENCES: Mutex<Option<HashMap<usize, (usize, ID3D12Fence, u64)>>> = Mutex::new(None);
/// Per-queue highest `SMALL_TEX_ZERO_VAL` already waited on. Leaf lock.
static ZERO_WAITED: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// A successful queue Wait orders future work. A removed device does not.
#[inline]
fn order_zero_copy(
    completed: u64,
    wanted: u64,
    wait: impl FnOnce() -> bool,
    remember: impl FnOnce(),
) -> bool {
    if completed == u64::MAX || (completed < wanted && !wait()) {
        return false;
    }
    remember();
    true
}

#[cfg(test)]
mod zero65_tests {
    use super::order_zero_copy;
    use std::cell::Cell;

    #[test]
    fn zero65_removed_never_waits_or_remembers() {
        for wanted in [1, 21, u64::MAX - 1] {
            assert!(!order_zero_copy(u64::MAX, wanted, || panic!("wait after removal"), || panic!("false completion")));
        }
    }

    #[test]
    fn zero65_complete_remembers_without_a_wait() {
        for done in [21, 22, u64::MAX - 1] {
            let mut cached = 0;
            assert!(order_zero_copy(done, 21, || panic!("unnecessary wait"), || cached += 1));
            assert_eq!(cached, 1);
        }
    }

    #[test]
    fn zero65_wait_failure_can_retry_before_remembering() {
        let cached = Cell::new(4);
        let mut calls = 0;
        for outcome in [false, true] {
            let ok = order_zero_copy(4, 5, || {
                assert_eq!(cached.get(), 4);
                calls += 1;
                outcome
            }, || cached.set(5));
            assert_eq!(ok, outcome);
            assert_eq!(cached.get(), if outcome { 5 } else { 4 });
        }
        assert_eq!(calls, 2);
    }
}

/// Wait on `queue` for any reused-slot zero-copies submitted on its device's upload queue.
/// Fast path: 1 atomic load when no zero-copy has run, or 1 leaf lookup when already waited.
pub(in crate::hle::d3d12x) unsafe fn wait_zero_copies(queue: &ID3D12CommandQueue) -> bool {
    let want = SMALL_TEX_ZERO_VAL.load(Ordering::Acquire);
    if want == 0 {
        return true;
    }
    let queue_raw = queue.as_raw() as usize;
    if ZERO_WAITED.lock().unwrap().as_ref().and_then(|m| m.get(&queue_raw)).is_some_and(|&w| w >= want) {
        return true;
    }
    let mut dev: Option<ID3D12Device> = None;
    if queue.GetDevice(&mut dev).is_err() {
        return false;
    }
    let Some(dev) = dev else { return false };
    let dev_key = dev.as_raw() as usize;
    let info = ZERO_FENCES.lock().unwrap().as_ref().and_then(|m| m.get(&dev_key).cloned());
    let Some((upload_q_raw, fence, dev_val)) = info else {
        return true;
    };
    if queue_raw == upload_q_raw || dev_val == 0 {
        return true;
    }
    order_zero_copy(
        super::real::fence_completed(&fence),
        dev_val,
        || {
            if super::real::native_queue_wait(queue, &fence, dev_val).is_err() {
                return false;
            }
            super::list_x::note_internal_wait(queue_raw, "small_tex zero-reuse", &fence, dev_val);
            true
        },
        || {
            let mut g = ZERO_WAITED.lock().unwrap();
            let e = g.get_or_insert_with(HashMap::new).entry(queue_raw).or_insert(0);
            *e = (*e).max(dev_val);
        },
    )
}

pub(in crate::hle::d3d12x) unsafe fn wait_zero_copies_raw(queue_raw: *mut c_void) -> bool {
    if SMALL_TEX_ZERO_VAL.load(Ordering::Acquire) == 0 {
        return true;
    }
    match ID3D12CommandQueue::from_raw_borrowed(&queue_raw) {
        Some(q) => wait_zero_copies(&q),
        None => true,
    }
}

pub(in crate::hle::d3d12x) fn forget_queue(id: super::present::QueueId) {
    if let Some(m) = ZERO_WAITED.lock().unwrap().as_mut() {
        m.remove(&id.raw());
    }
}

unsafe fn format_plane_count(dev: &ID3D12Device, fmt: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> usize {
    let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: fmt, PlaneCount: 0 };
    if dev
        .CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_INFO,
            &mut info as *mut _ as *mut c_void,
            std::mem::size_of_val(&info) as u32,
        )
        .is_ok()
        && info.PlaneCount > 0
    {
        info.PlaneCount as usize
    } else {
        1
    }
}

unsafe fn init_zero_state(dev: &ID3D12Device, dev_key: usize) -> Result<ZeroState, String> {
    let upload_q = super::title_textures::upload_queue(dev, dev_key)?;
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("zero fence: {e}"))?;
    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: ZERO_BUF_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let zero_buf = super::real::native_create_committed_resource_in(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        &buf_desc,
        D3D12_RESOURCE_STATE_COMMON.0 as u32,
    )
    .map_err(|hr| format!("zero default buf: {hr:#x}"))?;
    let src_upload = super::real::native_create_committed_resource_in(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
        &buf_desc,
        D3D12_RESOURCE_STATE_GENERIC_READ.0 as u32,
    )
    .map_err(|hr| format!("zero upload buf: {hr:#x}"))?;
    let mut mapped: *mut c_void = std::ptr::null_mut();
    src_upload.Map(0, None, Some(&mut mapped)).map_err(|e| format!("zero map: {e}"))?;
    std::ptr::write_bytes(mapped as *mut u8, 0, ZERO_BUF_BYTES as usize);
    src_upload.Unmap(0, None);

    let mut ring = Vec::with_capacity(ZERO_RING_SLOTS);
    for _ in 0..ZERO_RING_SLOTS {
        let alloc: ID3D12CommandAllocator = super::title_textures::own_work(|| {
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        })
        .map_err(|e| format!("zero alloc: {e}"))?;
        let list: ID3D12GraphicsCommandList = super::title_textures::own_work(|| {
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
        })
        .map_err(|e| format!("zero list: {e}"))?;
        list.Close().map_err(|e| format!("zero list close: {e}"))?;
        ring.push((alloc, list, 0u64));
    }

    // Explicitly zero the shared 64 KiB DEFAULT buffer once on `upload_q`.
    let init_val = SMALL_TEX_ZERO_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    let (alloc, list, slot_val) = &mut ring[0];
    alloc.Reset().map_err(|e| format!("zero init alloc reset: {e}"))?;
    list.Reset(&*alloc, None).map_err(|e| format!("zero init list reset: {e}"))?;
    list.CopyBufferRegion(&zero_buf, 0, &src_upload, 0, ZERO_BUF_BYTES);
    list.Close().map_err(|e| format!("zero init list close: {e}"))?;
    let cmd_list: ID3D12CommandList = list.cast().map_err(|e| format!("zero cast: {e}"))?;
    let upload_q_raw = upload_q.as_raw() as usize;
    super::title_textures::own_work(|| {
        super::queue_submit::with(upload_q_raw, || {
            super::real::native_queue_execute(&upload_q, &cmd_list);
            super::real::native_queue_signal(&upload_q, &fence, init_val)
        })
    })
    .map_err(|e| format!("zero init signal: {e}"))?;
    *slot_val = init_val;
    // Wait for initial buffer zeroing to complete so `src_upload` can be dropped safely.
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    while super::real::fence_completed(&fence) < init_val && Instant::now() < deadline {
        std::thread::yield_now();
    }
    if super::real::fence_completed(&fence) < init_val {
        super::late_release::hold_owned_resource(src_upload);
    }
    ZERO_FENCES
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(dev_key, (upload_q_raw, fence.clone(), init_val));
    SMALL_TEX_ZERO_VAL.fetch_max(init_val, Ordering::Release);
    ZERO_STATE_DEV.store(dev_key, Ordering::Release);
    ZERO_STATE_BYTES.store(ZERO_BUF_BYTES, Ordering::Release);
    Ok(ZeroState { upload_q, fence, zero_buf, ring, retired_ring: Vec::new() })
}

/// Submit a GPU zero-copy covering every subresource of `res` on `title_textures::upload_queue`.
/// Strictly called OUTSIDE `POOL`. Handles linear slices > 64 KiB (256 B pitch trap) by Y-stripping
/// with `D3D12_BOX` against the shared 64 KiB zeroed `DEFAULT` buffer.
unsafe fn submit_zero_copy(
    dev: &ID3D12Device,
    dev_key: usize,
    res: &ID3D12Resource,
    desc: &D3D12_RESOURCE_DESC,
    initial_state: u32,
) -> Result<u64, ZeroSubmitError> {
    let t0 = Instant::now();
    let rd = res.GetDesc();
    let planes = format_plane_count(dev, rd.Format);
    let mips = rd.MipLevels.max(1) as usize;
    let slices = if rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { rd.DepthOrArraySize.max(1) as usize };
    let subs = mips * slices * planes;
    if subs == 0 {
        return Ok(0);
    }
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subs];
    let mut rows = vec![0u32; subs];
    let mut row_bytes = vec![0u64; subs];
    dev.GetCopyableFootprints(&rd, 0, subs as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), None);

    let mut state_guard = ZERO_STATES.lock().unwrap();
    let map = state_guard.get_or_insert_with(HashMap::new);
    if !map.contains_key(&dev_key) {
        let init = init_zero_state(dev, dev_key).map_err(ZeroSubmitError::BeforeExecute)?;
        map.insert(dev_key, init);
    }
    let zs = map.get_mut(&dev_key).unwrap();
    if zs.ring.is_empty() {
        return Err(ZeroSubmitError::BeforeExecute("zero-copy ring exhausted".into()));
    }
    let completed = super::real::fence_completed(&zs.fence);
    let slot_idx = match zs.ring.iter().position(|s| s.2 <= completed) {
        Some(i) => i,
        None => {
            ZERO_COPIES_RING_WAITS.fetch_add(1, Ordering::Relaxed);
            let oldest = zs.ring.iter().enumerate().min_by_key(|(_, s)| s.2).map(|(i, s)| (i, s.2)).unwrap();
            let ev = windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
            if !ev.is_null() {
                let _ = zs.fence.SetEventOnCompletion(oldest.1, windows::Win32::Foundation::HANDLE(ev));
                windows_sys::Win32::System::Threading::WaitForSingleObject(ev, 2000);
                windows_sys::Win32::Foundation::CloseHandle(ev);
            } else {
                let dl = Instant::now() + std::time::Duration::from_secs(2);
                while super::real::fence_completed(&zs.fence) < oldest.1 && Instant::now() < dl {
                    std::thread::yield_now();
                }
            }
            if super::real::fence_completed(&zs.fence) < oldest.1 {
                return Err(ZeroSubmitError::BeforeExecute("zero-copy ring slot timed out".into()));
            }
            oldest.0
        }
    };
    let next_val = SMALL_TEX_ZERO_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    #[cfg(test)]
    if let Some(hook) = TEST_BEFORE_ZERO_SIGNAL.lock().unwrap().take() {
        hook(next_val);
    }
    let (alloc, list, slot_val) = &mut zs.ring[slot_idx];
    alloc.Reset().map_err(|e| ZeroSubmitError::BeforeExecute(format!("zero alloc reset: {e}")))?;
    list.Reset(&*alloc, None).map_err(|e| ZeroSubmitError::BeforeExecute(format!("zero list reset: {e}")))?;

    // Emit an aliasing barrier before zeroing a reused placement slot (`rev#4223`).
    let mut aliasing = [D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                pResourceAfter: std::mem::ManuallyDrop::new(Some(res.clone())),
            }),
        },
    }];
    list.ResourceBarrier(&aliasing);
    std::mem::ManuallyDrop::drop(&mut (*aliasing[0].Anonymous.Aliasing).pResourceAfter);

    let state_enum = D3D12_RESOURCE_STATES(initial_state as i32);
    let need_barrier = initial_state != D3D12_RESOURCE_STATE_COMMON.0 as u32
        && initial_state != D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
    if need_barrier {
        let mut barriers = [D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: state_enum,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_DEST,
                }),
            },
        }];
        list.ResourceBarrier(&barriers);
        std::mem::ManuallyDrop::drop(&mut (*barriers[0].Anonymous.Transition).pResource);
    }

    let mut copied_bytes = 0u64;
    for i in 0..subs {
        let row_cnt = rows[i];
        let pitch = fps[i].Footprint.RowPitch;
        if row_cnt == 0 || pitch == 0 {
            continue;
        }
        let depth = fps[i].Footprint.Depth.max(1);
        let slice_bytes = (row_cnt as u64).saturating_mul(pitch as u64);
        copied_bytes = copied_bytes.saturating_add(slice_bytes.saturating_mul(depth as u64));
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        if slice_bytes <= ZERO_BUF_BYTES && depth == 1 {
            let mut src_fp = fps[i];
            src_fp.Offset = 0;
            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(zs.zero_buf.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: src_fp },
            };
            super::vram::check_pc_resource_not_placeholder("small_tex::zero", list.GetType().0, "dst", res.as_raw() as usize);
            list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            std::mem::ManuallyDrop::into_inner(src_loc.pResource);
        } else {
            let block_h = if fps[i].Footprint.Height > row_cnt {
                fps[i].Footprint.Height.div_ceil(row_cnt)
            } else {
                1
            };
            let max_rows = (ZERO_BUF_BYTES as u32 / pitch).max(1);
            let mut z = 0u32;
            while z < depth {
                let mut r0 = 0u32;
                while r0 < row_cnt {
                    let strip_rows = (row_cnt - r0).min(max_rows);
                    let strip_h = strip_rows * block_h;
                    let mut src_fp = fps[i];
                    src_fp.Offset = 0;
                    src_fp.Footprint.Height = strip_h;
                    src_fp.Footprint.Depth = 1;
                    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::ManuallyDrop::new(Some(zs.zero_buf.clone())),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: src_fp },
                    };
                    let box_ = D3D12_BOX {
                        left: 0,
                        top: 0,
                        front: 0,
                        right: src_fp.Footprint.Width,
                        bottom: strip_h,
                        back: 1,
                    };
                    super::vram::check_pc_resource_not_placeholder("small_tex::zero_strip", list.GetType().0, "dst", res.as_raw() as usize);
                    list.CopyTextureRegion(&dst_loc, 0, r0 * block_h, z, &src_loc, Some(&box_));
                    std::mem::ManuallyDrop::into_inner(src_loc.pResource);
                    r0 += strip_rows;
                }
                z += 1;
            }
        }
        std::mem::ManuallyDrop::into_inner(dst_loc.pResource);
    }

    if need_barrier {
        let mut barriers = [D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                    StateAfter: state_enum,
                }),
            },
        }];
        list.ResourceBarrier(&barriers);
        std::mem::ManuallyDrop::drop(&mut (*barriers[0].Anonymous.Transition).pResource);
    }
    let _ = desc;
    list.Close().map_err(|e| ZeroSubmitError::BeforeExecute(format!("zero list close: {e}")))?;
    let cmd_list: ID3D12CommandList = list.cast().map_err(|e| ZeroSubmitError::BeforeExecute(format!("zero cast: {e}")))?;
    let upload_q_raw = zs.upload_q.as_raw() as usize;
    let sig_res = super::title_textures::own_work(|| {
        super::queue_submit::with(upload_q_raw, || {
            super::real::native_queue_execute(&zs.upload_q, &cmd_list);
            #[cfg(test)]
            if TEST_FAIL_ZERO_SIGNAL_ONCE.swap(false, Ordering::SeqCst) {
                return Err("injected zero-copy signal failure".to_string());
            }
            super::real::native_queue_signal(&zs.upload_q, &zs.fence, next_val)
                .map_err(|e| e.to_string())
        })
    });
    if let Err(e) = sig_res {
        let (alloc, list, _) = zs.ring.swap_remove(slot_idx);
        zs.retired_ring.push((alloc, list));
        return Err(ZeroSubmitError::AfterExecute(format!("zero signal after execute: {e}")));
    }
    *slot_val = next_val;
    if let Some(entry) = ZERO_FENCES.lock().unwrap().get_or_insert_with(HashMap::new).get_mut(&dev_key) {
        entry.2 = entry.2.max(next_val);
    } else {
        ZERO_FENCES.lock().unwrap().as_mut().unwrap().insert(dev_key, (upload_q_raw, zs.fence.clone(), next_val));
    }
    SMALL_TEX_ZERO_VAL.fetch_max(next_val, Ordering::Release);
    ZERO_COPIES_COUNT.fetch_add(1, Ordering::Relaxed);
    ZERO_COPIES_BYTES.fetch_add(copied_bytes, Ordering::Relaxed);
    ZERO_COPIES_SUBRESOURCES.fetch_add(subs as u64, Ordering::Relaxed);
    ZERO_COPIES_CPU_US.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    Ok(next_val)
}

/// Shared unit-reservation helper for both eager `place` and deferred `place_unadopted`.
/// Never falls back to 64 KiB committed resources and never holds `POOL` across heap creation.
unsafe fn reserve_small_tex_units(
    dev: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    n: usize,
    mark_tls_budget_refused: bool,
) -> Option<(usize, usize, usize, bool, u64, bool, Vec<LastSmallTexOwner>)> {
    let this = dev.as_raw();
    let adapter_vram = cached_adapter_vram_bytes(dev);
    let heap_bytes = heap_bytes_for_host(adapter_vram, crate::util::under_wine());
    let l1_hd = D3D12_HEAP_DESC {
        SizeInBytes: heap_bytes,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let spill_mode = l0_spill_mode();
    let spill_on = spill_mode.is_enabled();
    let local_pressure = super::vram::local_over_budget_active()
        || super::vram::local_pressure_active()
        || super::vram::hard_reclaim_active();
    let local_seg =
        if spill_mode == SmallTexL0SpillMode::PressureOrProactive && !local_pressure {
            cached_local_segment()
        } else {
            None
        };
    let l0_host_ok = spill_on
        && crate::ram_telemetry::l0_spill_host_headroom_ok_with_avail(
            super::vram::cached_host_avail_phys(),
        );
    let prefer_l0 = should_prefer_l0_heap_proactive(
        desc,
        spill_mode,
        local_pressure,
        adapter_vram,
        local_seg,
        l0_host_ok,
        super::vram::host_phys_low(),
        super::vram::hard_total_pressure_active(),
        super::vram::non_local_headroom_low(),
    );
    let try_make_l0_heap = || -> Option<ID3D12Heap> {
        let props = super::vram::small_tex_l0_heap_properties(dev, desc.Flags, heap_bytes)?;
        let l0_hd = D3D12_HEAP_DESC {
            SizeInBytes: heap_bytes,
            Properties: props,
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        super::title_textures::own_work(|| dev.CreateHeap(&l0_hd, &mut heap)).ok()?;
        let heap = heap?;
        super::residency_priority::set_heap(dev, &heap, super::residency_priority::ResidencyTier::Low);
        Some(heap)
    };
    let budget_refused = std::cell::Cell::new(false);
    let l0_attempted = std::cell::Cell::new(false);
    let Some((heap_raw, heap_index, first, reused, new_l0_heap_raw, old_owners)) = take_units_with_tier_and_bytes(
        this as usize,
        n,
        heap_bytes,
        prefer_l0,
        |want_l0| {
            budget_refused.set(false);
            if want_l0 {
                l0_attempted.set(true);
                return try_make_l0_heap().map(|h| (h, true));
            }
            let budget_reservation = if super::vram::local_budget_all_default_enabled() {
                match super::vram::reserve_local_budget(dev, heap_bytes) {
                    Ok(res) => Some(res),
                    Err(_) => {
                        if spill_on
                            && !l0_attempted.replace(true)
                            && crate::ram_telemetry::l0_spill_host_headroom_ok_with_avail(
                                super::vram::cached_host_avail_phys(),
                            )
                            && !super::vram::host_phys_low()
                            && !super::vram::hard_total_pressure_active()
                            && !super::vram::non_local_headroom_low()
                        {
                            if let Some(l0_heap) = try_make_l0_heap() {
                                return Some((l0_heap, true));
                            }
                        }
                        budget_refused.set(true);
                        return None;
                    }
                }
            } else {
                None
            };
            let mut heap: Option<ID3D12Heap> = None;
            super::title_textures::own_work(|| dev.CreateHeap(&l1_hd, &mut heap)).ok()?;
            let heap = heap?;
            if let Some(res) = budget_reservation {
                res.commit(heap_bytes);
            }
            super::residency_priority::set_heap(dev, &heap, super::residency_priority::ResidencyTier::Normal);
            Some((heap, false))
        },
        || {
            l0_attempted.set(false);
            if budget_refused.get() {
                let _ = super::vram::reclaim_for_soft_budget_refusal_for(this, heap_bytes);
            } else {
                super::vram::reclaim_unless_resting_for(this);
            }
        },
    ) else {
        if mark_tls_budget_refused && budget_refused.get() {
            super::vram::mark_local_budget_refused_place();
        }
        return None;
    };
    if let Some(l0_raw) = new_l0_heap_raw {
        crate::ram_telemetry::note_l0_spill_bytes(heap_bytes);
        super::vram::track_small_tex_l0_resource(l0_raw, heap_bytes);
    }
    let is_l0 = POOL
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|p| p.heaps.get(heap_index)?.as_ref().map(|ph| ph.is_l0))
        .unwrap_or(false);
    Some((heap_raw, heap_index, first, reused, heap_bytes, is_l0, old_owners))
}

/// Unadopted 4 KiB placed resource for deferred `small_tex` materialization (`UCL_DEFER_SMALL_TEX=1`).
/// Returns `(res, placed_bytes, is_l0, zero_submitted)`. Never falls back to 64 KiB committed.
pub(super) unsafe fn place_unadopted(
    dev: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
    title_key: usize,
) -> Option<(ID3D12Resource, u64, bool, bool)> {
    if !enabled() || !super::late_release::enabled() {
        return None;
    }
    let n = units_for(dev, desc)?;
    let mut small = *desc;
    small.Alignment = UNIT;
    let (heap_raw, heap_index, first, reused, heap_bytes, is_l0, old_owners) =
        reserve_small_tex_units(dev, desc, n, false)?;
    check_reused_old_owners(&old_owners);
    let res = match super::real::native_create_placed_resource(dev, heap_raw, first as u64 * UNIT, &small, state) {
        Ok(r) => r,
        Err(hr) => {
            if let Some(pool) = POOL.lock().unwrap().as_mut() {
                if let Some(ph) = pool.heaps.get_mut(heap_index).and_then(Option::as_mut) {
                    ph.units.give_rollback(first, n);
                }
            }
            static FAILED: AtomicU64 = AtomicU64::new(0);
            if FAILED.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: deferred small texture 4 KiB placement failed ({hr:#x}); stays placeholder");
            }
            return None;
        }
    };
    let zero_submitted = if reused {
        match submit_zero_copy(dev, dev.as_raw() as usize, &res, &small, state) {
            Ok(_) => true,
            Err(ZeroSubmitError::BeforeExecute(e)) => {
                if let Some(pool) = POOL.lock().unwrap().as_mut() {
                    if let Some(ph) = pool.heaps.get_mut(heap_index).and_then(Option::as_mut) {
                        ph.units.give_rollback(first, n);
                    }
                }
                drop(res);
                static ZERO_FAIL: AtomicU64 = AtomicU64::new(0);
                if ZERO_FAIL.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::xlog_warn!("D3D12.X: reused small_tex slot zero-copy failed before execute ({e}); stays placeholder");
                }
                return None;
            }
            Err(ZeroSubmitError::AfterExecute(e)) => {
                let real_raw = res.as_raw() as usize;
                {
                    let mut g = POOL.lock().unwrap();
                    let pool = g.as_mut().unwrap();
                    pool.live.insert(
                        real_raw,
                        LivePlacement { heap_idx: heap_index, first, units: n, title_key, eager_1d3d: false, fmt: desc.Format.0 as u32, width: desc.Width, height: desc.Height, mips: desc.MipLevels },
                    );
                    pool.units_live += n;
                }
                super::late_release::hold_owned_resource(res);
                static ZERO_FAIL_AFTER: AtomicU64 = AtomicU64::new(0);
                if ZERO_FAIL_AFTER.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::xlog_warn!("D3D12.X: reused small_tex slot zero-copy signal failed after execute ({e}); resource and units held via late_release and ring slot retired");
                }
                return None;
            }
        }
    } else {
        false
    };
    let real_raw = res.as_raw() as usize;
    let placed_bytes = (n as u64).saturating_mul(UNIT);
    {
        let mut g = POOL.lock().unwrap();
        let pool = g.as_mut().unwrap();
        pool.live.insert(
            real_raw,
            LivePlacement { heap_idx: heap_index, first, units: n, title_key, eager_1d3d: false, fmt: desc.Format.0 as u32, width: desc.Width, height: desc.Height, mips: desc.MipLevels },
        );
        pool.units_live += n;
        let _ = heap_bytes;
    }
    Some((res, placed_bytes, is_l0, zero_submitted))
}

/// A sampled texture `desc` on a 4 KiB placement in a heap of UCL's own (device `this`), made as
/// `CreatePlacedResource` (adopted as any resource); None when it is not placed so (the caller makes
/// it committed).
pub(super) unsafe fn place(this: *mut c_void, desc: &D3D12_RESOURCE_DESC, state: u32, clear: *const c_void, riid: *const windows_sys::core::GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    // (with `UCL_LATE_RELEASE=0` a texture's units would be free at the title's release, while an
    // upload of UCL's into it can still be in flight: committed then)
    if !enabled() {
        return None;
    }
    if !super::late_release::enabled() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::xlog_warn!("D3D12.X: UCL_SMALL_TEXTURES=1 does nothing with UCL_LATE_RELEASE=0: small textures stay committed"));
        return None;
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    let _driver = super::texture_cost::part(super::texture_cost::Part::Driver);
    let n = units_for(dev, desc)?;
    let mut small = *desc;
    small.Alignment = UNIT;
    let (heap_raw, heap_index, first, reused, heap_bytes, _is_l0, old_owners) =
        reserve_small_tex_units(dev, desc, n, true)?;
    check_reused_old_owners(&old_owners);
    let hr = super::real::dev_create_placed_resource(this, heap_raw, first * UNIT as usize, &small as *const _ as usize, state as usize, clear as usize, riid, ppv);
    if hr < 0 || (*ppv).is_null() {
        let mut g = POOL.lock().unwrap();
        if let Some(pool) = g.as_mut() {
            if let Some(ph) = pool.heaps[heap_index].as_mut() {
                ph.units.give_rollback(first, n);
            }
        }
        static FAILED: AtomicU64 = AtomicU64::new(0);
        if FAILED.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: a small texture's 4 KiB placement failed ({hr:#x}); it is made committed");
        }
        return None;
    }
    let real_raw = *ppv as usize;
    if reused && defer_enabled() {
        if let Some(res_ref) = ID3D12Resource::from_raw_borrowed(&(*ppv)) {
            if let Err(e) = submit_zero_copy(dev, this as usize, res_ref, &small, state) {
                EAGER_ZERO_COPY_FAILED.fetch_add(1, Ordering::Relaxed);
                static ZERO_FAIL: AtomicU64 = AtomicU64::new(0);
                if ZERO_FAIL.fetch_add(1, Ordering::Relaxed) < 4 {
                    crate::xlog_warn!("D3D12.X: eager small_tex reused slot zero-copy failed ({e})");
                }
            }
        }
    }
    let eager_1d3d = matches!(
        desc.Dimension,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D | D3D12_RESOURCE_DIMENSION_TEXTURE3D
    );
    if eager_1d3d {
        let bytes = (n as u64).saturating_mul(UNIT);
        EAGER_1D3D_TOTAL.fetch_add(1, Ordering::Relaxed);
        EAGER_1D3D_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);
        EAGER_1D3D_LIVE_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }
    let mut g = POOL.lock().unwrap();
    let pool = g.as_mut().unwrap();
    pool.live.insert(
        real_raw,
        LivePlacement {
            heap_idx: heap_index,
            first,
            units: n,
            title_key: real_raw,
            eager_1d3d,
            fmt: desc.Format.0 as u32,
            width: desc.Width,
            height: desc.Height,
            mips: desc.MipLevels,
        },
    );
    pool.units_live += n;
    static PLACED: AtomicU64 = AtomicU64::new(0);
    let k = PLACED.fetch_add(1, Ordering::Relaxed) + 1;
    if k.is_power_of_two() && k >= 64 {
        let live_l1 = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(|ph| !ph.is_l0)).count();
        let live_l0 = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(|ph| ph.is_l0)).count();
        crate::xlog_info!(
            "D3D12.X: {k} small textures on 4 KiB placements so far; {} live in {} KiB of {live_l1} L1 + {live_l0} L0 heaps ({} MiB each; committed: at least {} KiB)",
            pool.live.len(),
            pool.units_live * UNIT as usize >> 10,
            heap_bytes >> 20,
            pool.live.len() * 64
        );
    }
    Some(hr)
}

/// Total bytes across all `small_tex` heaps currently allocated (L1 + L0).
pub(super) fn heap_bytes_total() -> u64 {
    if !enabled() {
        return 0;
    }
    POOL.lock().unwrap().as_ref().map_or(0, |pool| {
        pool.heaps
            .iter()
            .filter_map(|h| h.as_ref().map(|ph| ph.bytes))
            .fold(0u64, u64::saturating_add)
    })
}

/// Total local video-memory (L1) bytes and heap count of small-texture heaps for `device`.
pub(super) fn l1_heap_stats_for(device: usize) -> (u64, u64) {
    if !enabled() || device == 0 {
        return (0, 0);
    }
    POOL.lock().unwrap().as_ref().map_or((0, 0), |pool| {
        if pool.dev == device {
            pool.heaps
                .iter()
                .filter_map(|h| h.as_ref().filter(|ph| !ph.is_l0).map(|ph| ph.bytes))
                .fold((0u64, 0u64), |(b, n), bytes| (b.saturating_add(bytes), n.saturating_add(1)))
        } else {
            (0, 0)
        }
    })
}

/// Total L0 bytes and heap count of small-texture heaps for `device`.
pub(super) fn l0_heap_stats_for(device: usize) -> (u64, u64) {
    if !enabled() || device == 0 {
        return (0, 0);
    }
    POOL.lock().unwrap().as_ref().map_or((0, 0), |pool| {
        if pool.dev == device {
            pool.heaps
                .iter()
                .filter_map(|h| h.as_ref().filter(|ph| ph.is_l0).map(|ph| ph.bytes))
                .fold((0u64, 0u64), |(b, n), bytes| (b.saturating_add(bytes), n.saturating_add(1)))
        } else {
            (0, 0)
        }
    })
}

static ZERO_STATE_DEV: AtomicUsize = AtomicUsize::new(0);
static ZERO_STATE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Live `zero_buf` (DEFAULT) bytes and count owned by `small_tex`'s `ZeroState` for `device`.
/// (`src_upload` is dropped after initialization completes.)
pub(super) fn zero_state_stats_for(device: usize) -> (u64, u64) {
    if device == 0 || ZERO_STATE_DEV.load(Ordering::Acquire) != device {
        return (0, 0);
    }
    let bytes = ZERO_STATE_BYTES.load(Ordering::Acquire);
    if bytes > 0 { (bytes, 1) } else { (0, 0) }
}

/// Total local video-memory (L1) bytes of small-texture heaps currently allocated for `device`.
pub(super) fn heap_bytes_for(device: usize) -> u64 {
    l1_heap_stats_for(device).0
}

/// Snapshot of L1 `small_tex` heaps and live placements on `device`:
/// `(heap_bytes, l1_heap_count, Vec<(res, placed_bytes, heap_idx)>)`.
pub(super) fn live_l1_snapshot(device: usize) -> (u64, usize, Vec<(usize, u64, usize)>) {
    if !enabled() || device == 0 {
        return (0, 0, Vec::new());
    }
    POOL.lock().unwrap().as_ref().map_or((0, 0, Vec::new()), |pool| {
        if pool.dev != device {
            return (0, 0, Vec::new());
        }
        let mut heap_bytes = 0u64;
        let mut l1_heaps = 0usize;
        for ph in pool.heaps.iter().flatten() {
            if !ph.is_l0 {
                heap_bytes = heap_bytes.saturating_add(ph.bytes);
                l1_heaps += 1;
            }
        }
        let entries = pool
            .live
            .values()
            .filter_map(|lp| {
                let ph = pool.heaps.get(lp.heap_idx)?.as_ref()?;
                (!ph.is_l0).then_some((lp.title_key, (lp.units as u64).saturating_mul(UNIT), lp.heap_idx))
            })
            .collect();
        (heap_bytes, l1_heaps, entries)
    })
}

/// Total non-local (`CUSTOM(L0)`) bytes of small-texture spill heaps currently allocated for `device`.
#[cfg(test)]
fn l0_heap_bytes_for(device: usize) -> u64 {
    if !enabled() || device == 0 {
        return 0;
    }
    POOL.lock().unwrap().as_ref().map_or(0, |pool| {
        if pool.dev == device {
            pool.heaps
                .iter()
                .filter_map(|h| h.as_ref().filter(|ph| ph.is_l0).map(|ph| ph.bytes))
                .fold(0u64, u64::saturating_add)
        } else {
            0
        }
    })
}

/// Detach completely empty (`used_units == 0`) small-texture heaps above `keep_spare` for
/// multi-queue GPU retirement via `vram::retirement`. Empty L0 spill heaps are always detached
/// first (never consuming `keep_spare` local spare slots) and untracked from the dedicated
/// `small_tex` L0 quota strictly outside `POOL`. Safe against concurrent `small_tex::place` because
/// `take_units_with_tier_and_bytes` reserves `used_units += n` under `POOL` before releasing it.
pub(super) fn reclaim_empty_heaps(dev_key: usize, keep_spare: usize) -> Vec<ReclaimedSmallTexHeap> {
    if !enabled() || !super::vram::compact_enabled() || dev_key == 0 {
        return Vec::new();
    }
    let (reclaimed, untracked_l0) = {
        let mut g = POOL.lock().unwrap();
        let Some(pool) = g.as_mut().filter(|p| p.dev == dev_key) else {
            return Vec::new();
        };
        let mut kept_l1 = 0usize;
        let mut reclaimed = Vec::new();
        let mut untracked_l0 = Vec::new();
        for k in 0..pool.heaps.len() {
            let Some((is_empty, is_l0)) = pool.heaps[k].as_ref().map(|ph| (ph.units.is_empty(), ph.is_l0)) else {
                continue;
            };
            if !is_empty {
                continue;
            }
            if !is_l0 {
                if kept_l1 < keep_spare {
                    kept_l1 += 1;
                    continue;
                }
            }
            if let Some(ph) = pool.heaps[k].take() {
                pool.free_slots.push(k);
                if ph.is_l0 {
                    untracked_l0.push(ph.heap.as_raw() as usize);
                }
                reclaimed.push(ReclaimedSmallTexHeap {
                    heap: ph.heap,
                    bytes: if ph.is_l0 { 0 } else { ph.bytes },
                    alloc_bytes: ph.bytes,
                    is_l0: ph.is_l0,
                });
            }
        }
        (reclaimed, untracked_l0)
    };
    for raw in untracked_l0 {
        super::vram::untrack_small_tex_l0_resource(raw);
    }
    reclaimed
}

/// Restore detached empty small-texture heaps back into `POOL` if GPU retirement signaling failed.
pub(super) fn restore_heaps(dev_key: usize, heaps: Vec<ReclaimedSmallTexHeap>) {
    if heaps.is_empty() || dev_key == 0 {
        return;
    }
    let mut leftover = Vec::new();
    let mut restored_l0 = Vec::new();
    {
        let mut g = POOL.lock().unwrap();
        let pool = g.get_or_insert_with(|| Pool {
            dev: dev_key,
            heaps: Vec::new(),
            free_slots: Vec::new(),
            live: HashMap::new(),
            units_live: 0,
        });
        if pool.dev == dev_key {
            for item in heaps {
                let raw = item.heap.as_raw() as usize;
                let is_l0 = item.is_l0;
                let alloc_bytes = item.alloc_bytes;
                let _ = pool.push_heap(item.heap, Units::new_with_bytes(alloc_bytes), alloc_bytes, is_l0);
                if is_l0 {
                    restored_l0.push((raw, alloc_bytes));
                }
            }
        } else {
            leftover = heaps;
        }
    }
    for (raw, alloc_bytes) in restored_l0 {
        super::vram::track_small_tex_l0_resource(raw, alloc_bytes);
    }
    drop(leftover);
}

/// Whether `res` is currently placed in a `small_tex` 4 KiB heap (not a standalone committed resource).
pub(super) fn is_placed(res: usize) -> bool {
    if !enabled() {
        return false;
    }
    POOL.lock().unwrap().as_ref().is_some_and(|pool| pool.live.contains_key(&res))
}

/// Video-memory bytes reserved for `res` in a `small_tex` 4 KiB heap (`None` if not placed here).
pub(super) fn placed_bytes_of(res: usize) -> Option<u64> {
    if !enabled() || res == 0 {
        return None;
    }
    POOL.lock()
        .unwrap()
        .as_ref()
        .and_then(|pool| pool.live.get(&res).map(|lp| (lp.units as u64).saturating_mul(UNIT)))
}

/// The texture `res` is destroyed next: its units are free and marked dirty for zeroing on reuse.
pub(super) fn gone(res: usize) {
    if !enabled() {
        return;
    }
    let eager_1d3d_freed = {
        let mut g = POOL.lock().unwrap();
        let Some(pool) = g.as_mut() else { return };
        let Some(lp) = pool.live.remove(&res) else { return };
        if let Some(ph) = pool.heaps[lp.heap_idx].as_mut() {
            let owner = LastSmallTexOwner {
                title_key: lp.title_key,
                real_raw: res,
                fmt: lp.fmt,
                width: lp.width,
                height: lp.height,
                mips: lp.mips,
                bytes: (lp.units as u64).saturating_mul(UNIT),
                freed_at: Instant::now(),
            };
            ph.units.give_dirty_with_owner(lp.first, lp.units, owner);
        }
        pool.units_live = pool.units_live.saturating_sub(lp.units);
        SMALL_TEX_FREE_EPOCH.fetch_add(1, Ordering::Release);
        lp.eager_1d3d.then_some((lp.units as u64).saturating_mul(UNIT))
    };
    if let Some(bytes) = eager_1d3d_freed {
        EAGER_1D3D_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
        EAGER_1D3D_LIVE_BYTES.fetch_sub(bytes, Ordering::Relaxed);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn slot_of(res: usize) -> Option<(usize, usize, usize)> {
    POOL.lock().unwrap().as_ref()?.live.get(&res).map(|lp| (lp.heap_idx, lp.first, lp.units))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_test_placement(dev: usize, heap: ID3D12Heap, res: usize, first: usize, n: usize) {
    let mut g = POOL.lock().unwrap();
    let pool = g.get_or_insert_with(|| Pool {
        dev,
        heaps: Vec::new(),
        free_slots: Vec::new(),
        live: HashMap::new(),
        units_live: 0,
    });
    if pool.heaps.is_empty() {
        let mut units = Units::new_with_bytes(HEAP_BYTES);
        units.used[first..first + n].iter_mut().for_each(|u| *u = true);
        units.used_units = n;
        let idx = pool.push_heap(heap, units, HEAP_BYTES, false);
        pool.live.insert(res, LivePlacement { heap_idx: idx, first, units: n, title_key: res, eager_1d3d: false, fmt: 0, width: 0, height: 0, mips: 0 });
    } else {
        let idx = pool.heaps.iter().position(Option::is_some).unwrap();
        let ph = pool.heaps[idx].as_mut().unwrap();
        ph.units.used[first..first + n].iter_mut().for_each(|u| *u = true);
        ph.units.used_units += n;
        pool.live.insert(res, LivePlacement { heap_idx: idx, first, units: n, title_key: res, eager_1d3d: false, fmt: 0, width: 0, height: 0, mips: 0 });
        drop(heap);
    }
    pool.units_live += n;
}

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "t-d3d12x-real"))]
mod real_gpu_tests {
    use super::*;
    use std::time::Duration;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    fn tex2d_rgba8(w: u64, h: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        }
    }

    unsafe fn wait_fence_idle(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, val: u64) {
        queue.Signal(fence, val).unwrap();
        let dl = Instant::now() + Duration::from_secs(5);
        while fence.GetCompletedValue() < val && Instant::now() < dl {
            std::thread::yield_now();
        }
        assert!(fence.GetCompletedValue() >= val, "GPU fence timed out at {val}");
    }

    unsafe fn upload_fill(dev: &ID3D12Device, q: &ID3D12CommandQueue, fence: &ID3D12Fence, fval: &mut u64, tex: &ID3D12Resource, fill: u8, state_before: D3D12_RESOURCE_STATES) {
        let rd = tex.GetDesc();
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut rows = 0u32;
        let mut row_bytes = 0u64;
        let mut total = 0u64;
        dev.GetCopyableFootprints(&rd, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut up: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buf_desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up).unwrap();
        let up = up.unwrap();
        let mut ptr: *mut c_void = std::ptr::null_mut();
        up.Map(0, None, Some(&mut ptr)).unwrap();
        std::ptr::write_bytes(ptr as *mut u8, fill, total as usize);
        up.Unmap(0, None);

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        if state_before != D3D12_RESOURCE_STATE_COMMON && state_before != D3D12_RESOURCE_STATE_COPY_DEST {
            let mut b1 = [D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: state_before,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_DEST,
                    }),
                },
            }];
            list.ResourceBarrier(&b1);
            std::mem::ManuallyDrop::drop(&mut (*b1[0].Anonymous.Transition).pResource);
        }
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        std::mem::ManuallyDrop::into_inner(dst.pResource);
        std::mem::ManuallyDrop::into_inner(src.pResource);
        if state_before != D3D12_RESOURCE_STATE_COMMON && state_before != D3D12_RESOURCE_STATE_COPY_DEST {
            let mut b2 = [D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: state_before,
                    }),
                },
            }];
            list.ResourceBarrier(&b2);
            std::mem::ManuallyDrop::drop(&mut (*b2[0].Anonymous.Transition).pResource);
        }
        list.Close().unwrap();
        let cl: ID3D12CommandList = list.cast().unwrap();
        // (as every submission does: a reused slot is zeroed on another queue, which may be later)
        assert!(wait_zero_copies(q), "wait_zero_copies failed on upload queue");
        q.ExecuteCommandLists(&[Some(cl)]);
        *fval += 1;
        wait_fence_idle(q, fence, *fval);
    }

    unsafe fn readback_on_queue(dev: &ID3D12Device, q: &ID3D12CommandQueue, q_type: D3D12_COMMAND_LIST_TYPE, tex: &ID3D12Resource, state_before: D3D12_RESOURCE_STATES) -> Vec<u8> {
        let rd = tex.GetDesc();
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut rows = 0u32;
        let mut row_bytes = 0u64;
        let mut total = 0u64;
        dev.GetCopyableFootprints(&rd, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut rb: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buf_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
        let rb = rb.unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(q_type).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, q_type, &alloc, None).unwrap();
        if q_type != D3D12_COMMAND_LIST_TYPE_COPY && state_before != D3D12_RESOURCE_STATE_COMMON && state_before != D3D12_RESOURCE_STATE_COPY_SOURCE {
            let mut b1 = [D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: state_before,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            }];
            list.ResourceBarrier(&b1);
            std::mem::ManuallyDrop::drop(&mut (*b1[0].Anonymous.Transition).pResource);
        }
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(rb.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        std::mem::ManuallyDrop::into_inner(dst.pResource);
        std::mem::ManuallyDrop::into_inner(src.pResource);
        list.Close().unwrap();
        let cl: ID3D12CommandList = list.cast().unwrap();
        assert!(wait_zero_copies(q), "wait_zero_copies failed on readback queue");
        q.ExecuteCommandLists(&[Some(cl)]);
        wait_fence_idle(q, &fence, 1);

        let mut ptr: *mut c_void = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut ptr)).unwrap();
        let mut out = Vec::with_capacity((rows as usize) * (row_bytes as usize));
        for r in 0..rows as usize {
            let src_row = std::slice::from_raw_parts((ptr as *const u8).add(r * fp.Footprint.RowPitch as usize), row_bytes as usize);
            out.extend_from_slice(src_row);
        }
        rb.Unmap(0, None);
        out
    }

    #[test]
    fn real_gpu_reused_slot_zeroed_on_copy_queue_and_tall_narrow_strip() {
        const CHILD: &str = "UCL_TEST_SMALL_TEX_ZERO_REUSE_GPU";
        if std::env::var_os(CHILD).is_none() {
            crate::gpu::recomp::runner::run_child_test(
                "hle::d3d12x::small_tex::real_gpu_tests::real_gpu_reused_slot_zeroed_on_copy_queue_and_tall_narrow_strip",
                CHILD,
                "small_tex reused slot zeroing on separate COPY queue",
            );
            return;
        }
        std::env::set_var("UCL_SMALL_TEXTURES", "1");
        std::env::set_var("UCL_DEFER_SMALL_TEX", "1");
        std::env::set_var("UCL_LATE_RELEASE", "1");
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let direct_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let direct_q2: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let copy_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }).unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut fval = 0u64;

            for (w, h, state, rb_q, rb_type, label) in [
                (64u64, 64u32, D3D12_RESOURCE_STATE_COMMON, &copy_q, D3D12_COMMAND_LIST_TYPE_COPY, "64x64-common-copyq"),
                (4u64, 512u32, D3D12_RESOURCE_STATE_COMMON, &copy_q, D3D12_COMMAND_LIST_TYPE_COPY, "4x512-common-copyq"),
                (64u64, 64u32, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &direct_q2, D3D12_COMMAND_LIST_TYPE_DIRECT, "64x64-psr-directq2"),
                (4u64, 512u32, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &direct_q2, D3D12_COMMAND_LIST_TYPE_DIRECT, "4x512-psr-directq2"),
            ] {
                let desc = tex2d_rgba8(w, h);
                let sr = state.0 as u32;
                let Some((a, _bytes_a, _, _)) = place_unadopted(&dev, &desc, sr, 0xA001) else {
                    return crate::gpu::recomp::runner::skip_test(&format!("{label}: driver refused 4 KiB placement"));
                };
                let slot_a = slot_of(a.as_raw() as usize).unwrap();
                upload_fill(&dev, &direct_q, &fence, &mut fval, &a, 0xAB, state);
                let got_a = readback_on_queue(&dev, &direct_q, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, state);
                assert!(got_a.iter().all(|&b| b == 0xAB), "{label}: initial upload mismatch");

                // Free slot A (`gone` strictly before drop).
                gone(a.as_raw() as usize);
                drop(a);

                // Place B: must reuse the exact same slot and read all zeros on a SEPARATE queue!
                let (b, _bytes_b, _, zeroed) = place_unadopted(&dev, &desc, sr, 0xB001).expect("reuse slot");
                let slot_b = slot_of(b.as_raw() as usize).unwrap();
                assert_eq!(slot_b, slot_a, "{label}: expected exact slot reuse");
                assert!(zeroed, "{label}: reused dirty slot must submit zero-copy");

                let got_b = readback_on_queue(&dev, rb_q, rb_type, &b, state);
                assert!(got_b.iter().all(|&x| x == 0), "{label}: reused slot leaked old texels on separate queue!");

                gone(b.as_raw() as usize);
                drop(b);
            }
            assert!(zero_copy_stats().0 >= 4);
        }
    }

    #[test]
    fn real_gpu_comeback_texels_exact() {
        const CHILD: &str = "UCL_TEST_SMALL_TEX_COMEBACK_GPU";
        if std::env::var_os(CHILD).is_none() {
            crate::gpu::recomp::runner::run_child_test(
                "hle::d3d12x::small_tex::real_gpu_tests::real_gpu_comeback_texels_exact",
                CHILD,
                "small_tex comeback texels exact on real GPU",
            );
            return;
        }
        std::env::set_var("UCL_SMALL_TEXTURES", "1");
        std::env::set_var("UCL_DEFER_SMALL_TEX", "1");
        std::env::set_var("UCL_LATE_RELEASE", "1");
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut fval = 0u64;
            let desc = tex2d_rgba8(64, 64);
            let sr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32;

            let Some((r1, _, _, _)) = place_unadopted(&dev, &desc, sr, 0xC001) else {
                return crate::gpu::recomp::runner::skip_test("driver refused 4 KiB placement");
            };
            let sr_state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            upload_fill(&dev, &q, &fence, &mut fval, &r1, 0x33, sr_state);
            assert!(readback_on_queue(&dev, &q, D3D12_COMMAND_LIST_TYPE_DIRECT, &r1, sr_state).iter().all(|&b| b == 0x33));
            gone(r1.as_raw() as usize);
            drop(r1);

            let (r2, _, _, zeroed) = place_unadopted(&dev, &desc, sr, 0xC001).expect("comeback placement");
            assert!(zeroed);
            upload_fill(&dev, &q, &fence, &mut fval, &r2, 0x77, sr_state);
            let got = readback_on_queue(&dev, &q, D3D12_COMMAND_LIST_TYPE_DIRECT, &r2, sr_state);
            assert!(got.iter().all(|&b| b == 0x77), "comeback texels mismatch");
            gone(r2.as_raw() as usize);
            drop(r2);
        }
    }

    #[test]
    fn real_gpu_slot_not_reused_before_fences() {
        const CHILD: &str = "UCL_TEST_SMALL_TEX_FENCE_HOLD_GPU";
        if std::env::var_os(CHILD).is_none() {
            crate::gpu::recomp::runner::run_child_test(
                "hle::d3d12x::small_tex::real_gpu_tests::real_gpu_slot_not_reused_before_fences",
                CHILD,
                "small_tex slot not reused before fences complete",
            );
            return;
        }
        std::env::set_var("UCL_SMALL_TEXTURES", "1");
        std::env::set_var("UCL_DEFER_SMALL_TEX", "1");
        std::env::set_var("UCL_LATE_RELEASE", "1");
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q.Wait(&gate, 1).unwrap();

            let desc = tex2d_rgba8(64, 64);
            let sr = D3D12_RESOURCE_STATE_COMMON.0 as u32;
            let Some((a, _, _, _)) = place_unadopted(&dev, &desc, sr, 0xF001) else {
                return crate::gpu::recomp::runner::skip_test("driver refused 4 KiB placement");
            };
            let raw_a = a.as_raw() as usize;
            let slot_a = slot_of(raw_a).unwrap();

            let mut held = super::super::late_release::TestHeld::new();
            held.push_owned(a.into_raw() as usize);
            let qs = [q.clone()];
            assert!(held.drain_owned(&qs).is_empty(), "unsignaled queue must hold OwnedResource");
            assert!(is_placed(raw_a), "slot A must remain live while fence is unsignaled");

            let (b, _, _, _) = place_unadopted(&dev, &desc, sr, 0xF002).expect("place B");
            let slot_b = slot_of(b.as_raw() as usize).unwrap();
            assert_ne!(slot_b, slot_a, "slot A must NOT be reused before fences complete");

            gate.Signal(1).unwrap();
            let start = Instant::now();
            let mut released = Vec::new();
            while released.is_empty() && start.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(5));
                released = held.drain_owned(&qs);
            }
            assert_eq!(released.len(), 1);
            for r in released {
                gone(r);
                drop(ID3D12Resource::from_raw(r as *mut c_void));
            }
            assert!(!is_placed(raw_a));

            let (c, _, _, zeroed) = place_unadopted(&dev, &desc, sr, 0xF003).expect("place C");
            assert_eq!(slot_of(c.as_raw() as usize).unwrap(), slot_a, "slot A reusable after fence completes");
            assert!(zeroed);
            gone(b.as_raw() as usize);
            gone(c.as_raw() as usize);
            drop(b);
            drop(c);
        }
    }

    #[test]
    fn real_gpu_placeholder_mapping_in_dead_class_report() {
        const CHILD: &str = "UCL_TEST_SMALL_TEX_REPORT_MAP_GPU";
        if std::env::var_os(CHILD).is_none() {
            crate::gpu::recomp::runner::run_child_test(
                "hle::d3d12x::small_tex::real_gpu_tests::real_gpu_placeholder_mapping_in_dead_class_report",
                CHILD,
                "small_tex real -> placeholder mapping in live_l1_snapshot",
            );
            return;
        }
        std::env::set_var("UCL_SMALL_TEXTURES", "1");
        std::env::set_var("UCL_DEFER_SMALL_TEX", "1");
        std::env::set_var("UCL_LATE_RELEASE", "1");
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let placeholder_key = 0x5555_0001usize;
            let desc = tex2d_rgba8(64, 64);
            let Some((r, placed_bytes, _, _)) = place_unadopted(&dev, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, placeholder_key) else {
                return crate::gpu::recomp::runner::skip_test("driver refused 4 KiB placement");
            };
            let real_raw = r.as_raw() as usize;
            assert_ne!(real_raw, placeholder_key);
            let (_, _, entries) = live_l1_snapshot(dev.as_raw() as usize);
            assert!(
                entries.iter().any(|&(k, b, _)| k == placeholder_key && b == placed_bytes),
                "live_l1_snapshot must map real_raw {real_raw:#x} -> placeholder {placeholder_key:#x} (got {entries:?})"
            );
            assert!(
                entries.iter().all(|&(k, _, _)| k != real_raw),
                "live_l1_snapshot must not expose raw backing key when placeholder key differs"
            );
            gone(real_raw);
            drop(r);
        }
    }

    #[test]
    fn real_gpu_small_tex_burst_cost_bench() {
        const CHILD: &str = "UCL_TEST_SMALL_TEX_BURST_BENCH_GPU";
        if std::env::var_os(CHILD).is_none() {
            crate::gpu::recomp::runner::run_child_test(
                "hle::d3d12x::small_tex::real_gpu_tests::real_gpu_small_tex_burst_cost_bench",
                CHILD,
                "small_tex real-GPU burst cost bench",
            );
            return;
        }
        std::env::set_var("UCL_SMALL_TEXTURES", "1");
        std::env::set_var("UCL_DEFER_SMALL_TEX", "1");
        std::env::set_var("UCL_LATE_RELEASE", "1");
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            const N: usize = 512;
            let ph_hd = D3D12_HEAP_DESC {
                SizeInBytes: 64 << 10,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            };
            let mut ph_heap: Option<ID3D12Heap> = None;
            dev.CreateHeap(&ph_hd, &mut ph_heap).unwrap();
            let ph_heap = ph_heap.unwrap();
            let srv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: N as u32,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .unwrap();
            let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let base_cpu = srv_heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let dummy = tex2d_rgba8(4, 4);
            let desc = tex2d_rgba8(64, 64);
            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            };
            let sr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32;
            let mut placeholders = Vec::with_capacity(N);

            // 1. Placeholder CreatePlacedResource + clamped SRV creation.
            let t_ph = Instant::now();
            for i in 0..N {
                let mut p: Option<ID3D12Resource> = None;
                dev.CreatePlacedResource(&ph_heap, 0, &dummy, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, None, &mut p).unwrap();
                let p = p.unwrap();
                dev.CreateShaderResourceView(&p, Some(&srv_desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_cpu + i * inc });
                placeholders.push(p);
            }
            let ph_us = t_ph.elapsed().as_secs_f64() * 1e6 / N as f64;

            // 2. Fresh small_tex materialization + SRV rewrite.
            let mut reals = Vec::with_capacity(N);
            let t_fresh = Instant::now();
            for i in 0..N {
                let Some((r, _, _, _)) = place_unadopted(&dev, &desc, sr, placeholders[i].as_raw() as usize) else {
                    return crate::gpu::recomp::runner::skip_test("driver refused 4 KiB placement");
                };
                dev.CreateShaderResourceView(&r, Some(&srv_desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_cpu + i * inc });
                reals.push(r);
            }
            let fresh_us = t_fresh.elapsed().as_secs_f64() * 1e6 / N as f64;

            // Free all N slots (now dirty).
            for r in reals.drain(..) {
                let raw = r.as_raw() as usize;
                gone(raw);
                drop(r);
            }

            // 3. Reused dirty slot materialization (with GPU zero-copy) + SRV rewrite.
            let t_reuse = Instant::now();
            for i in 0..N {
                let (r, _, _, zeroed) = place_unadopted(&dev, &desc, sr, placeholders[i].as_raw() as usize).expect("reuse slot");
                assert!(zeroed);
                dev.CreateShaderResourceView(&r, Some(&srv_desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_cpu + i * inc });
                reals.push(r);
            }
            let reuse_us = t_reuse.elapsed().as_secs_f64() * 1e6 / N as f64;

            // Drain upload_queue fence so all zero-copies finish cleanly before dropping resources.
            let direct_q = super::super::title_textures::upload_queue(&dev, dev.as_raw() as usize).unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            wait_fence_idle(&direct_q, &fence, 1);

            for r in reals {
                let raw = r.as_raw() as usize;
                gone(raw);
                drop(r);
            }
            let fresh_round_33ms = fresh_us * 11.0 / 1000.0;
            let reuse_round_33ms = reuse_us * 11.0 / 1000.0;
            println!(
                "[bench-real-gpu-burst] N={N}: placeholder+srv={ph_us:.2} us/tex, materialize_fresh+srv_rewrite={fresh_us:.2} us/tex, reuse_zero+srv_rewrite={reuse_us:.2} us/tex; projected 16k/50s (~320 tex/s, ~11 tex/33ms frame or ~80 tex/250ms): fresh_round_33ms={fresh_round_33ms:.2} ms, reuse_round_33ms={reuse_round_33ms:.2} ms"
            );
        }
    }

    /// Claude #4168-1: queue B inspects `wait_zero_copies` strictly between taking
    /// `SMALL_TEX_ZERO_SEQ` and `native_queue_signal`; queue B must NOT cache the unpublished
    /// sequence number and must wait for the real zero-copy once published.
    #[test]
    fn real_gpu_zero_wait_hook_interleaving_never_skips_wait() {
        const CHILD: &str = "UCL_TEST_SMALL_TEX_HOOK_WAIT_GPU";
        if std::env::var_os(CHILD).is_none() {
            crate::gpu::recomp::runner::run_child_test(
                "hle::d3d12x::small_tex::real_gpu_tests::real_gpu_zero_wait_hook_interleaving_never_skips_wait",
                CHILD,
                "small_tex zero-wait hook interleaving never skips wait",
            );
            return;
        }
        std::env::set_var("UCL_SMALL_TEXTURES", "1");
        std::env::set_var("UCL_DEFER_SMALL_TEX", "1");
        std::env::set_var("UCL_LATE_RELEASE", "1");
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let direct_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let readback_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut fval = 0u64;
            let desc = tex2d_rgba8(64, 64);
            let sr = D3D12_RESOURCE_STATE_COMMON.0 as u32;

            let Some((a, _, _, _)) = place_unadopted(&dev, &desc, sr, 0xD001) else {
                return crate::gpu::recomp::runner::skip_test("driver refused 4 KiB placement");
            };
            let slot_a = slot_of(a.as_raw() as usize).unwrap();
            upload_fill(&dev, &direct_q, &fence, &mut fval, &a, 0xAB, D3D12_RESOURCE_STATE_COMMON);
            gone(a.as_raw() as usize);
            drop(a);

            // Prime ZERO_STATES/ZERO_FENCES with one normal zero-copy so the hook fires on the
            // steady-state path (with dev_val already published).
            let (prime, _, _, primed_zero) = place_unadopted(&dev, &desc, sr, 0xD002).expect("prime reuse");
            assert!(primed_zero);
            assert!(wait_zero_copies(&readback_q));
            let up_q = super::super::title_textures::upload_queue(&dev, dev.as_raw() as usize).unwrap();
            fval += 1;
            wait_fence_idle(&up_q, &fence, fval);
            upload_fill(&dev, &direct_q, &fence, &mut fval, &prime, 0xCD, D3D12_RESOURCE_STATE_COMMON);
            gone(prime.as_raw() as usize);
            drop(prime);

            let hooked_q = readback_q.clone();
            let hooked_q_raw = readback_q.as_raw() as usize;
            let hook_ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let hook_ran_c = std::sync::Arc::clone(&hook_ran);
            let seen_waited_in_hook = std::sync::Arc::new(AtomicU64::new(0));
            let seen_waited_c = std::sync::Arc::clone(&seen_waited_in_hook);
            let seen_seq_in_hook = std::sync::Arc::new(AtomicU64::new(0));
            let seen_seq_c = std::sync::Arc::clone(&seen_seq_in_hook);
            *TEST_BEFORE_ZERO_SIGNAL.lock().unwrap() = Some(Box::new(move |unpublished_val| {
                assert!(wait_zero_copies(&hooked_q));
                let waited = ZERO_WAITED
                    .lock()
                    .unwrap()
                    .as_ref()
                    .and_then(|m| m.get(&hooked_q_raw))
                    .copied()
                    .unwrap_or(0);
                seen_seq_c.store(unpublished_val, Ordering::SeqCst);
                seen_waited_c.store(waited, Ordering::SeqCst);
                hook_ran_c.store(true, Ordering::SeqCst);
            }));

            let (b, _, _, zeroed) = place_unadopted(&dev, &desc, sr, 0xD003).expect("hooked reuse");
            assert_eq!(slot_of(b.as_raw() as usize).unwrap(), slot_a);
            assert!(zeroed);
            assert!(hook_ran.load(Ordering::SeqCst), "hook must have run between seq bump and Signal");
            let unpub = seen_seq_in_hook.load(Ordering::SeqCst);
            let waited_during = seen_waited_in_hook.load(Ordering::SeqCst);
            assert!(
                waited_during < unpub,
                "wait_zero_copies must not cache unpublished seq {unpub} (waited={waited_during})"
            );

            // Subsequent readback on `readback_q` calls `wait_zero_copies` again and must see all zeros.
            let got = readback_on_queue(&dev, &readback_q, D3D12_COMMAND_LIST_TYPE_DIRECT, &b, D3D12_RESOURCE_STATE_COMMON);
            assert!(got.iter().all(|&x| x == 0), "readback_q leaked old texels after hook interleaving");
            let waited_after = ZERO_WAITED
                .lock()
                .unwrap()
                .as_ref()
                .and_then(|m| m.get(&hooked_q_raw))
                .copied()
                .unwrap_or(0);
            assert!(
                waited_after >= unpub,
                "readback_q must wait for published seq {unpub} after hook (waited_after={waited_after})"
            );

            gone(b.as_raw() as usize);
            drop(b);
        }
    }

    /// Claude #4168-4 / #4170 C: if `ExecuteCommandLists` succeeds and `Signal` fails,
    /// `place_unadopted` must keep the units reserved, hold the resource via `late_release`,
    /// and retire the ring slot so neither the slot nor the command allocator is reused prematurely.
    #[test]
    fn real_gpu_signal_failure_after_execute_holds_units_and_retires_ring_slot() {
        const CHILD: &str = "UCL_TEST_SMALL_TEX_SIGNAL_FAIL_GPU";
        if std::env::var_os(CHILD).is_none() {
            crate::gpu::recomp::runner::run_child_test(
                "hle::d3d12x::small_tex::real_gpu_tests::real_gpu_signal_failure_after_execute_holds_units_and_retires_ring_slot",
                CHILD,
                "small_tex signal failure after execute holds units and retires ring slot",
            );
            return;
        }
        std::env::set_var("UCL_SMALL_TEXTURES", "1");
        std::env::set_var("UCL_DEFER_SMALL_TEX", "1");
        std::env::set_var("UCL_LATE_RELEASE", "1");
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let dev_key = dev.as_raw() as usize;
            let desc = tex2d_rgba8(64, 64);
            let sr = D3D12_RESOURCE_STATE_COMMON.0 as u32;

            let Some((a, _, _, _)) = place_unadopted(&dev, &desc, sr, 0xE001) else {
                return crate::gpu::recomp::runner::skip_test("driver refused 4 KiB placement");
            };
            let slot_a = slot_of(a.as_raw() as usize).unwrap();
            gone(a.as_raw() as usize);
            drop(a);

            // Warm up ZERO_STATES with one clean reuse so ring has `ZERO_RING_SLOTS`.
            let (warm, _, _, warmed) = place_unadopted(&dev, &desc, sr, 0xE002).expect("warm reuse");
            assert!(warmed);
            let up_q = super::super::title_textures::upload_queue(&dev, dev_key).unwrap();
            let warm_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            wait_fence_idle(&up_q, &warm_fence, 1);
            gone(warm.as_raw() as usize);
            drop(warm);

            let (ring_before, retired_before) = {
                let g = ZERO_STATES.lock().unwrap();
                let zs = g.as_ref().unwrap().get(&dev_key).unwrap();
                (zs.ring.len(), zs.retired_ring.len())
            };
            let live_before = POOL.lock().unwrap().as_ref().unwrap().live.len();
            let units_before = POOL.lock().unwrap().as_ref().unwrap().units_live;

            TEST_FAIL_ZERO_SIGNAL_ONCE.store(true, Ordering::SeqCst);
            let failed = place_unadopted(&dev, &desc, sr, 0xE003);
            assert!(failed.is_none(), "injected signal failure must return None");

            let (ring_after, retired_after) = {
                let g = ZERO_STATES.lock().unwrap();
                let zs = g.as_ref().unwrap().get(&dev_key).unwrap();
                (zs.ring.len(), zs.retired_ring.len())
            };
            let live_after = POOL.lock().unwrap().as_ref().unwrap().live.len();
            let units_after = POOL.lock().unwrap().as_ref().unwrap().units_live;

            assert_eq!(ring_after, ring_before - 1, "ring slot must be retired after Signal failure");
            assert_eq!(retired_after, retired_before + 1, "retired slot must be retained");
            assert_eq!(live_after, live_before + 1, "failed resource must stay live in POOL until late_release drains it");
            assert_eq!(units_after, units_before + slot_a.2, "units must stay reserved while GPU may execute the list");

            // Placing C must NOT reuse slot A while B is held.
            let (c, _, _, _) = place_unadopted(&dev, &desc, sr, 0xE004).expect("place C");
            let slot_c = slot_of(c.as_raw() as usize).unwrap();
            assert_ne!(slot_c, slot_a, "slot A must not be reused while held in late_release");

            gone(c.as_raw() as usize);
            drop(c);
            let direct_q = super::super::title_textures::upload_queue(&dev, dev_key).unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            wait_fence_idle(&direct_q, &fence, 1);
            super::super::late_release::drain_known(true);
        }
    }
}

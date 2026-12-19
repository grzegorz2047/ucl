//! Deferred lazy sampled textures (`UCL_VRAM_DEFERRED_LAZY=1`): placeholder creation, materialization, and SRV rewrites.

use super::*;

// ---------------------------------------------------------------------------------------
// Deferred lazy sampled textures (`UCL_VRAM_DEFERRED_LAZY=1`)
// ---------------------------------------------------------------------------------------

/// State for a sampled 2D texture whose `CreateReservedResource` is deferred behind a tiny
/// 4x4 placed placeholder on a shared pre-zeroed `DEFAULT` heap until first non-zero data
/// or non-SRV GPU operation.
///
/// Lock discipline: `DEFERRED` and `PENDING_DEFERRED_REWRITES` are strictly leaf locks (never
/// acquire `PAGES`, `TRACKED_SRV_WRITES`, `TRACKED_SRVS`, `SHARED_VIEW_EPOCHS`, `HEAPS`,
/// `GLOBAL`, or `SLOT_WRITES` while holding them).
pub(super) struct DeferredEntry {
    pub(super) dev_key: usize,
    pub(super) va: usize,
    pub(super) desc: D3D12_RESOURCE_DESC,
    pub(super) initial_state: u32,
    pub(super) console_bytes: Option<u64>,
    pub(super) placeholder_array: u16,
    /// True for small below-threshold textures (`UCL_VRAM_DEFERRED_SMALL_MIN_KB`) that skip
    /// `CreateReservedResource` and materialize directly as `CreateCommittedResource`.
    pub(super) prefer_committed: bool,
    /// True when this entry is a zero-VRAM single-resource castable alias whose `materialized`
    /// points directly at an adopted GPU-owned primary (`castable_alias`). Never touches
    /// `DEFERRED_STATS`, `placements`, or `forget_pages` on teardown.
    pub(super) is_castable_alias: bool,
    /// Estimated console bytes held off VRAM while unmaterialized (used for small→committed telemetry).
    pub(super) deferred_bytes: u64,
    /// PC committed bytes allocated on materialization (for `prefer_committed` telemetry).
    pub(super) committed_bytes: u64,
    /// Unadopted real reserved (or committed) `ID3D12Resource`, once materialized.
    pub(super) materialized: Option<ID3D12Resource>,
    /// True when `materialized` is registered in `PAGES::targets` (reserved resource) rather
    /// than a committed resource.
    pub(super) materialized_reserved: bool,
    /// True when `materialized` was placed in `CUSTOM(L0)` non-local RAM (counted in
    /// `local_budget::live_l0_bytes()` rather than `Kind::Video` committed sampled textures).
    pub(super) materialized_l0: bool,
    /// Texel metadata while still deferred; transferred to `PAGES::targets` on reserved
    /// materialization (or retained here for a committed resource).
    pub(super) texels: Option<TexelMeta>,
    /// `TOUCH_*` bitmask observed while still deferred.
    pub(super) touch_mask: u8,
    /// Smallest mip index readable by any SRV created while still deferred (transferred into
    /// `Target::levels::min_srv_mip` upon reserved materialization).
    pub(super) min_srv_mip: Option<u32>,
    /// Materialized by something other than an upload (a view, a barrier, a copy): its pages may
    /// hold another texture's bytes, so its next upload must be of all of it even when only a few
    /// of its pages were written (`deferred_upload_whole`).
    pub(super) whole_upload_due: bool,
}

unsafe impl Send for DeferredEntry {}

pub(super) static DEFERRED: Mutex<Option<std::collections::HashMap<usize, DeferredEntry>>> = Mutex::new(None);
/// Live entry count in `DEFERRED` (both unmaterialized and materialized) for O(1) fast paths.
pub(super) static DEFERRED_LIVE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Large (reserved-target) deferred stats:
/// `[0]` live unmaterialized, `[1]` live materialized, `[2]` created total,
/// `[3]` materialized total, `[4]` SRV slots rewritten total (all deferred), `[5]` destroyed while deferred.
pub(super) static DEFERRED_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// Small (committed-target, `UCL_VRAM_DEFERRED_SMALL_MIN_KB`) deferred stats:
/// `[0]` live unmaterialized, `[1]` live committed, `[2]` created total,
/// `[3]` materialized (committed) total, `[4]` destroyed while deferred,
/// `[5]` live unmaterialized console bytes saved, `[6]` live committed PC bytes.
pub(super) static DEFERRED_SMALL_STATS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// What made a deferred placeholder get its real resource (`materialize_deferred`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::hle::d3d12x) enum MaterializeWhy {
    /// non-zero texels found in title memory (`title_textures::upload_all`)
    Upload,
    /// a transition that writes, names one subresource, or is split; an aliasing barrier
    Barrier,
    /// a whole-resource, unsplit transition between read-only states (`barrier_why`): one the
    /// placeholder could take if the real resource's state were kept in step with it
    BarrierReadOnly,
    /// CopyTextureRegion / CopyResource / ResolveSubresource(Region)
    Copy,
    /// an SRV the placeholder cannot represent, an SRV in a slot without a shared-heap place,
    /// a view in a PC-only heap, an RTV / DSV / UAV
    View,
    /// a copy of a placeholder SRV into a console slot without a shared-heap place
    DescriptorCopy,
    /// WriteToSubresource
    CpuWrite,
    /// all levels mapped for a recorded GPU write (`map_levels(.., None)`)
    GpuWrite,
}

impl MaterializeWhy {
    pub(super) const NAMES: [&'static str; 8] = ["upload", "barrier", "barrier-read-only", "copy", "view", "descriptor-copy", "cpu-write", "gpu-write"];
}

/// Materializations by `MaterializeWhy` (only the call that created the real resource counts):
/// `[0]` large (reserved-target) deferred textures, `[1]` small ones (`prefer_committed`).
static MATERIALIZE_WHY: [[std::sync::atomic::AtomicU64; 8]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 8] }; 2];
/// `flush_deferred_srv_rewrites` stats: `[0]` flushes that ran, `[1]` total check/wait in µs,
/// `[2]` longest check/wait in µs, `[3]` not quiet (re-queued for the next submission), `[4]` the
/// longest a texture waited for its rewrite, in ms.
pub(super) static REWRITE_WAITS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
/// `PresentX` deferred SRV rewrite drain telemetry counters (lock-free relaxed atomics):
/// `[0]` nonzero drain attempts, `[1]` nonzero drain successes, `[2]` nonzero drain timeouts,
/// `[3]` zero-wait probes, `[4]` 2 ms stale probes, `[5]` sync skips (`blocked_by_sync`).
static PRESENT_REWRITE_STATS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PresentRewriteStatsSnapshot {
    nonzero_attempts: u64,
    nonzero_succeeded: u64,
    nonzero_timed_out: u64,
    zero_probes: u64,
    stale_probes: u64,
    sync_skips: u64,
}

fn record_present_rewrite_outcome(
    stats: &[std::sync::atomic::AtomicU64; 6],
    blocked_by_sync: bool,
    limit: std::time::Duration,
    probe: std::time::Duration,
    result: &Result<u64, QuiesceError>,
) {
    use std::sync::atomic::Ordering::Relaxed;
    if blocked_by_sync {
        stats[5].fetch_add(1, Relaxed);
    } else if !limit.is_zero() {
        stats[0].fetch_add(1, Relaxed);
        match result {
            Ok(_) => {
                stats[1].fetch_add(1, Relaxed);
            }
            Err(QuiesceError::TimedOut) => {
                stats[2].fetch_add(1, Relaxed);
            }
            Err(QuiesceError::Disabled | QuiesceError::Poisoned) => {}
        }
    } else if !probe.is_zero() {
        stats[4].fetch_add(1, Relaxed);
    } else {
        stats[3].fetch_add(1, Relaxed);
    }
}

fn present_rewrite_stats_snapshot(
    stats: &[std::sync::atomic::AtomicU64; 6],
) -> PresentRewriteStatsSnapshot {
    use std::sync::atomic::Ordering::Relaxed;
    PresentRewriteStatsSnapshot {
        nonzero_attempts: stats[0].load(Relaxed),
        nonzero_succeeded: stats[1].load(Relaxed),
        nonzero_timed_out: stats[2].load(Relaxed),
        zero_probes: stats[3].load(Relaxed),
        stale_probes: stats[4].load(Relaxed),
        sync_skips: stats[5].load(Relaxed),
    }
}

fn format_present_drain_stats(p: PresentRewriteStatsSnapshot) -> String {
    format!(
        "present_drain(nonzero={} ok={} timeout={} zero_probes={} stale_probes={} sync_skips={})",
        p.nonzero_attempts,
        p.nonzero_succeeded,
        p.nonzero_timed_out,
        p.zero_probes,
        p.stale_probes,
        p.sync_skips,
    )
}

/// Full quiescence wait used only when `UCL_SRV_REWRITE_FULL_WAIT=1` is set for comparison.
pub(super) const FULL_REWRITE_WAIT: std::time::Duration = std::time::Duration::from_millis(200);
/// Default waiting-texture age before a starving SRV rewrite escalates from a zero-wait probe
/// to a bounded quiescent wait (`UCL_SRV_REWRITE_ESCALATE_MS`, 0 = off).
pub(super) const DEFAULT_REWRITE_ESCALATE_MS: u64 = 500;
/// Bounded quiescent wait used when an aged pending SRV rewrite escalates to break starvation.
pub(super) const ESCALATED_REWRITE_WAIT: std::time::Duration = std::time::Duration::from_millis(100);
/// Base minimum interval between escalated waits; doubles on consecutive escalated timeouts up to
/// `1 << MAX_ESCALATE_BACKOFF_SHIFT` (500 ms -> 1 s -> 2 s -> 4 s) and resets on any quiet flush.
pub(super) const ESCALATE_COOLDOWN: std::time::Duration = std::time::Duration::from_millis(500);
pub(super) const MAX_ESCALATE_BACKOFF_SHIFT: u32 = 3;
/// Legacy threshold retained for unit tests in `vram/tests/deferred.rs` that assert 500 ms stays
/// below `DEFAULT_PRESENT_REWRITE_ESCALATE_MS`; live `PresentX` drains use
/// [`PRESENT_FAST_REWRITE_ESCALATE_MS`] (200 ms) so newly streamed textures never sit on the 4x4
/// zero placeholder across rapid camera cuts.
#[cfg(test)]
pub(super) const DEFAULT_PRESENT_REWRITE_ESCALATE_MS: u64 = 1500;
/// Active age threshold (200 ms) before `flush_deferred_srv_rewrites_at_present` escalates from
/// a zero-wait probe to a bounded `PRESENT_REWRITE_WAIT` (`25 ms`) drain (overridden by explicit
/// `UCL_SRV_REWRITE_ESCALATE_MS`; `0` disables escalation).
const PRESENT_FAST_REWRITE_ESCALATE_MS: u64 = 200;
/// Bounded event-driven quiescent drain window at `PresentX` (`25 ms` default; overridden by
/// `UCL_SRV_REWRITE_WAIT_MS`, clamped to `1..=2000` ms) so rapid camera cuts rewrite newly
/// streamed textures promptly without introducing multi-hundred-millisecond stalls.
pub(super) const PRESENT_REWRITE_WAIT: std::time::Duration = std::time::Duration::from_millis(25);
const MIN_PRESENT_REWRITE_WAIT_MS: u64 = 1;
const MAX_PRESENT_REWRITE_WAIT_MS: u64 = 2000;
/// Base minimum interval between fast `PresentX` quiescent drains (`200 ms -> 400 ms -> 800 ms`
/// default on consecutive timeouts, overridden by `UCL_SRV_REWRITE_COOLDOWN_MS`, clamped to
/// `50..=10000` ms, scaling `1x -> 2x -> 4x`, and resetting on any quiet flush).
const PRESENT_FAST_DRAIN_COOLDOWN: std::time::Duration = std::time::Duration::from_millis(200);
const MIN_PRESENT_DRAIN_COOLDOWN_MS: u64 = 50;
const MAX_PRESENT_DRAIN_COOLDOWN_MS: u64 = 10_000;
/// Legacy cooldown retained for `vram/tests/deferred.rs` backoff assertions.
#[cfg(test)]
pub(super) const PRESENT_DRAIN_COOLDOWN: std::time::Duration = std::time::Duration::from_millis(2000);
pub(super) const MAX_PRESENT_BACKOFF_SHIFT: u32 = 2;
/// Window during which a recent `PresentX` keeps mid-frame submits strictly zero-wait so aged
/// rewrites drain once per frame boundary instead of stalling mid-frame submits.
const PRESENT_ACTIVE_WINDOW_MS: u64 = 5000;
/// Grace age before pruning a pending rewrite target whose tracked SRVs have all been overwritten
/// or freed, guarding against a concurrent `CreateShaderResourceView` / `CopyDescriptors`.
const PRUNE_UNTRACKED_GRACE: std::time::Duration = std::time::Duration::from_millis(50);

/// `UCL_SRV_REWRITE_NO_DRAIN_GATE=1`: disable the writer-fair drain gate during bounded quiescent
/// SRV rewrite waits (opt-out switch for comparison/debugging).
fn srv_rewrite_drain_gate_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("UCL_SRV_REWRITE_NO_DRAIN_GATE").is_ok_and(|v| v.trim() == "1"))
}

/// `UCL_SRV_REWRITE_MIDFRAME_WAIT=1`: allow mid-frame submits to run bounded escalated quiescence
/// waits even when `PresentX` frame-boundary drains are active.
fn midframe_rewrite_wait_forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_SRV_REWRITE_MIDFRAME_WAIT").is_ok_and(|v| v.trim() == "1"))
}

fn srv_rewrite_clock_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// Timestamp (`srv_rewrite_clock_ms()`) of the most recent `PresentX` flush (`0` = none yet).
static LAST_PRESENT_FLUSH_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn present_drain_active(now_ms: u64) -> bool {
    let last = LAST_PRESENT_FLUSH_MS.load(std::sync::atomic::Ordering::Acquire);
    last != 0 && now_ms.saturating_sub(last) < PRESENT_ACTIVE_WINDOW_MS
}

/// `UCL_SRV_REWRITE_FULL_WAIT=1`: wait up to `FULL_REWRITE_WAIT` for shared-view quiescence at
/// every flush (for comparison against the default zero-wait + age-escalated quiescence check).
fn full_rewrite_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_SRV_REWRITE_FULL_WAIT").is_ok_and(|v| v.trim() == "1"))
}

pub(super) fn parse_escalate_ms(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_REWRITE_ESCALATE_MS)
}

/// `UCL_SRV_REWRITE_ESCALATE_MS`: age threshold in ms before a pending SRV rewrite escalates from
/// a zero-wait probe to `ESCALATED_REWRITE_WAIT` (default 500; 0 disables escalation).
fn rewrite_escalate_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| parse_escalate_ms(std::env::var("UCL_SRV_REWRITE_ESCALATE_MS").ok().as_deref()))
}

fn parse_present_escalate_ms(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(PRESENT_FAST_REWRITE_ESCALATE_MS)
}

/// `UCL_SRV_REWRITE_ESCALATE_MS` for `PresentX` drains (default 200 ms; explicit env value
/// overrides, `0` disables escalation).
fn present_rewrite_escalate_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        parse_present_escalate_ms(std::env::var("UCL_SRV_REWRITE_ESCALATE_MS").ok().as_deref())
    })
}

fn parse_present_rewrite_wait_ms(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok())
        .map(|ms| ms.clamp(MIN_PRESENT_REWRITE_WAIT_MS, MAX_PRESENT_REWRITE_WAIT_MS))
        .unwrap_or(PRESENT_REWRITE_WAIT.as_millis() as u64)
}

/// `UCL_SRV_REWRITE_WAIT_MS`: bounded quiescent drain window at `PresentX` in ms
/// (default 25 ms, clamped to `1..=2000` ms).
fn present_rewrite_wait() -> std::time::Duration {
    static WAIT: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *WAIT.get_or_init(|| {
        let raw = std::env::var("UCL_SRV_REWRITE_WAIT_MS").ok();
        let ms = parse_present_rewrite_wait_ms(raw.as_deref());
        if raw.as_deref().is_some_and(|s| !s.trim().is_empty()) {
            crate::xlog_info!("D3D12.X: UCL_SRV_REWRITE_WAIT_MS={ms} ms for PresentX SRV rewrite drain");
        }
        std::time::Duration::from_millis(ms)
    })
}

fn parse_present_drain_cooldown_ms(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok())
        .map(|ms| ms.clamp(MIN_PRESENT_DRAIN_COOLDOWN_MS, MAX_PRESENT_DRAIN_COOLDOWN_MS))
        .unwrap_or(PRESENT_FAST_DRAIN_COOLDOWN.as_millis() as u64)
}

/// `UCL_SRV_REWRITE_COOLDOWN_MS`: base minimum interval in ms between escalated `PresentX`
/// quiescent drains (default 200 ms, clamped to `50..=10000` ms; scales `1x -> 2x -> 4x` on
/// consecutive timeouts and resets on any quiet flush).
fn present_drain_cooldown_base_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let raw = std::env::var("UCL_SRV_REWRITE_COOLDOWN_MS").ok();
        let ms = parse_present_drain_cooldown_ms(raw.as_deref());
        if raw.as_deref().is_some_and(|s| !s.trim().is_empty()) {
            crate::xlog_info!(
                "D3D12.X: UCL_SRV_REWRITE_COOLDOWN_MS={ms} ms (backoff {} -> {} -> {} ms) for PresentX SRV rewrite drain",
                ms,
                ms.saturating_mul(2),
                ms.saturating_mul(4),
            );
        }
        ms
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EscalateBackoff {
    pub(super) last_escalated: Option<std::time::Instant>,
    pub(super) consecutive_timeouts: u32,
}

/// Adaptive cooldown for mid-frame escalated SRV rewrite waits: `500ms -> 1s -> 2s -> 4s`.
pub(super) fn effective_escalate_cooldown(consecutive_timeouts: u32) -> std::time::Duration {
    let shift = consecutive_timeouts.min(MAX_ESCALATE_BACKOFF_SHIFT);
    std::time::Duration::from_millis((ESCALATE_COOLDOWN.as_millis() as u64).saturating_mul(1u64 << shift))
}

/// Last timestamp and consecutive-timeout backoff state for escalated quiescence waits (strictly leaf lock).
static ESCALATE_STATE: Mutex<EscalateBackoff> = Mutex::new(EscalateBackoff {
    last_escalated: None,
    consecutive_timeouts: 0,
});

/// Adaptive cooldown for `PresentX` drains (`base -> 2*base -> 4*base`).
fn effective_present_fast_drain_cooldown_with_base(
    base_ms: u64,
    consecutive_timeouts: u32,
) -> std::time::Duration {
    let shift = consecutive_timeouts.min(MAX_PRESENT_BACKOFF_SHIFT);
    std::time::Duration::from_millis(base_ms.saturating_mul(1u64 << shift))
}

/// Adaptive cooldown for escalated `PresentX` drains (`2 s -> 4 s -> 8 s`).
#[cfg(test)]
pub(super) fn effective_present_drain_cooldown(consecutive_timeouts: u32) -> std::time::Duration {
    let shift = consecutive_timeouts.min(MAX_PRESENT_BACKOFF_SHIFT);
    std::time::Duration::from_millis((PRESENT_DRAIN_COOLDOWN.as_millis() as u64).saturating_mul(1u64 << shift))
}

/// Last timestamp and consecutive-timeout backoff state for escalated `PresentX` drains (leaf lock).
static PRESENT_ESCALATE_STATE: Mutex<EscalateBackoff> = Mutex::new(EscalateBackoff {
    last_escalated: None,
    consecutive_timeouts: 0,
});

// Between long drains a perpetually busy queue can starve a writer for many
// seconds. Briefly gate new readers at Present only. Never reset or postpone
// the normal retry deadline on a failed short probe.
static LAST_STALE_PROBE: Mutex<Option<std::time::Instant>> = Mutex::new(None);

fn stale_probe_limit(
    now: std::time::Instant, age: std::time::Duration, escalate_ms: u64,
    last: &mut Option<std::time::Instant>,
) -> std::time::Duration {
    use std::time::Duration;
    if escalate_ms == 0 || age < Duration::from_millis(escalate_ms.max(5000))
        || last.is_some_and(|t| now.saturating_duration_since(t) < Duration::from_millis(500))
    {
        return Duration::ZERO;
    }
    *last = Some(now);
    Duration::from_millis(2)
}

#[test]
fn stale_srv_probes_are_throttled_and_do_not_postpone_the_long_drain() {
    use std::time::{Duration, Instant};
    let now = Instant::now();
    let ms = Duration::from_millis;
    let mut last = None;
    assert_eq!(stale_probe_limit(now, ms(4999), 500, &mut last), ms(0));
    assert_eq!(stale_probe_limit(now, ms(8000), 0, &mut last), ms(0));
    assert_eq!(stale_probe_limit(now, ms(8000), 9000, &mut last), ms(0));
    assert_eq!(stale_probe_limit(now, ms(8000), 500, &mut last), ms(2));
    assert_eq!(stale_probe_limit(now + ms(499), ms(9000), 500, &mut last), ms(0));
    assert_eq!(stale_probe_limit(now + ms(500), ms(9000), 500, &mut last), ms(2));
    let mut state = EscalateBackoff { last_escalated: Some(now), consecutive_timeouts: 2 };
    assert_eq!(select_present_rewrite_wait_limit_with_backoff(
        now + ms(8000), Some(ms(16000)), false, 500, &mut state,
    ), PRESENT_REWRITE_WAIT);
}

#[test]
fn present_fast_drain_escalates_at_200ms_with_bounded_wait_and_env_override() {
    use std::time::{Duration, Instant};
    assert_eq!(parse_present_escalate_ms(None), 200);
    assert_eq!(parse_present_escalate_ms(Some("")), 200);
    assert_eq!(parse_present_escalate_ms(Some("0")), 0);
    assert_eq!(parse_present_escalate_ms(Some("750")), 750);
    assert!(PRESENT_REWRITE_WAIT <= Duration::from_millis(25));

    let t0 = Instant::now();
    let ms = Duration::from_millis;
    let mut state = EscalateBackoff::default();
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0, Some(ms(199)), false, 200, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0, Some(ms(200)), false, 200, &mut state),
        PRESENT_REWRITE_WAIT
    );
    state.consecutive_timeouts = 1;
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0 + ms(200), Some(ms(400)), false, 200, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0 + ms(400), Some(ms(600)), false, 200, &mut state),
        PRESENT_REWRITE_WAIT
    );
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0 + ms(5000), Some(ms(5000)), false, 0, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_flush_wait_limit_with_backoff(t0 + ms(5000), None, true, 200, &mut state),
        FULL_REWRITE_WAIT
    );
}

#[test]
fn present_rewrite_wait_and_cooldown_env_overrides_clamp_and_scale_backoff() {
    use std::time::{Duration, Instant};

    assert_eq!(parse_present_rewrite_wait_ms(None), 25);
    assert_eq!(parse_present_rewrite_wait_ms(Some("")), 25);
    assert_eq!(parse_present_rewrite_wait_ms(Some("bogus")), 25);
    assert_eq!(parse_present_rewrite_wait_ms(Some("0")), 1);
    assert_eq!(parse_present_rewrite_wait_ms(Some("1")), 1);
    assert_eq!(parse_present_rewrite_wait_ms(Some(" 250 ")), 250);
    assert_eq!(parse_present_rewrite_wait_ms(Some("2000")), 2000);
    assert_eq!(parse_present_rewrite_wait_ms(Some("9999")), 2000);

    assert_eq!(parse_present_drain_cooldown_ms(None), 200);
    assert_eq!(parse_present_drain_cooldown_ms(Some("")), 200);
    assert_eq!(parse_present_drain_cooldown_ms(Some("bogus")), 200);
    assert_eq!(parse_present_drain_cooldown_ms(Some("0")), 50);
    assert_eq!(parse_present_drain_cooldown_ms(Some("49")), 50);
    assert_eq!(parse_present_drain_cooldown_ms(Some("50")), 50);
    assert_eq!(parse_present_drain_cooldown_ms(Some(" 2000 ")), 2000);
    assert_eq!(parse_present_drain_cooldown_ms(Some("10000")), 10_000);
    assert_eq!(parse_present_drain_cooldown_ms(Some("50000")), 10_000);

    let ms = Duration::from_millis;
    assert_eq!(effective_present_fast_drain_cooldown_with_base(200, 0), ms(200));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(200, 1), ms(400));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(200, 2), ms(800));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(200, 5), ms(800));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(2000, 0), ms(2000));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(2000, 1), ms(4000));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(2000, 2), ms(8000));
    assert_eq!(effective_present_fast_drain_cooldown_with_base(2000, 5), ms(8000));

    let t0 = Instant::now();
    let mut state = EscalateBackoff::default();
    assert_eq!(
        select_present_flush_wait_limit_with_config(t0, Some(ms(200)), false, 200, ms(250), 2000, &mut state),
        ms(250)
    );
    state.consecutive_timeouts = 1;
    assert_eq!(
        select_present_flush_wait_limit_with_config(t0 + ms(3999), Some(ms(4200)), false, 200, ms(250), 2000, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_flush_wait_limit_with_config(t0 + ms(4000), Some(ms(4200)), false, 200, ms(250), 2000, &mut state),
        ms(250)
    );
    state.consecutive_timeouts = 2;
    assert_eq!(
        select_present_flush_wait_limit_with_config(t0 + ms(11_999), Some(ms(12_200)), false, 200, ms(250), 2000, &mut state),
        Duration::ZERO
    );
    assert_eq!(
        select_present_flush_wait_limit_with_config(t0 + ms(12_000), Some(ms(12_200)), false, 200, ms(250), 2000, &mut state),
        ms(250)
    );
}

#[test]
fn present_rewrite_split_counters_classify_and_format_all_outcomes() {
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;

    let stats = [const { AtomicU64::new(0) }; 6];
    let ms = Duration::from_millis;

    record_present_rewrite_outcome(&stats, true, Duration::ZERO, Duration::ZERO, &Err(QuiesceError::TimedOut));
    record_present_rewrite_outcome(&stats, true, Duration::ZERO, Duration::ZERO, &Ok(0));
    record_present_rewrite_outcome(&stats, false, ms(25), Duration::ZERO, &Ok(4));
    record_present_rewrite_outcome(&stats, false, ms(250), Duration::ZERO, &Err(QuiesceError::TimedOut));
    record_present_rewrite_outcome(&stats, false, ms(25), Duration::ZERO, &Err(QuiesceError::Disabled));
    record_present_rewrite_outcome(&stats, false, Duration::ZERO, ms(2), &Err(QuiesceError::TimedOut));
    record_present_rewrite_outcome(&stats, false, Duration::ZERO, Duration::ZERO, &Err(QuiesceError::TimedOut));
    record_present_rewrite_outcome(&stats, false, Duration::ZERO, Duration::ZERO, &Ok(1));

    let snap = present_rewrite_stats_snapshot(&stats);
    assert_eq!(
        snap,
        PresentRewriteStatsSnapshot {
            nonzero_attempts: 3,
            nonzero_succeeded: 1,
            nonzero_timed_out: 1,
            zero_probes: 2,
            stale_probes: 1,
            sync_skips: 2,
        }
    );
    assert_eq!(
        format_present_drain_stats(snap),
        "present_drain(nonzero=3 ok=1 timeout=1 zero_probes=2 stale_probes=1 sync_skips=2)"
    );
}

/// Choose the quiescence wait limit for `flush_deferred_srv_rewrites_at_present` with configurable
/// escalation threshold (`UCL_SRV_REWRITE_ESCALATE_MS`, default 200 ms), bounded drain window
/// (`UCL_SRV_REWRITE_WAIT_MS`, default 25 ms), and adaptive exponential backoff
/// (`UCL_SRV_REWRITE_COOLDOWN_MS`, default 200 ms scaling `1x -> 2x -> 4x`).
fn select_present_flush_wait_limit_with_config(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    present_escalate_ms: u64,
    present_wait: std::time::Duration,
    base_cooldown_ms: u64,
    state: &mut EscalateBackoff,
) -> std::time::Duration {
    if full_wait {
        return FULL_REWRITE_WAIT;
    }
    if present_escalate_ms == 0 {
        return std::time::Duration::ZERO;
    }
    let threshold = std::time::Duration::from_millis(present_escalate_ms);
    if !oldest_age.is_some_and(|age| age >= threshold) {
        return std::time::Duration::ZERO;
    }
    let cooldown = effective_present_fast_drain_cooldown_with_base(base_cooldown_ms, state.consecutive_timeouts);
    if state.last_escalated.is_some_and(|prev| now.saturating_duration_since(prev) < cooldown) {
        return std::time::Duration::ZERO;
    }
    state.last_escalated = Some(now);
    present_wait
}

#[cfg(test)]
fn select_present_flush_wait_limit_with_backoff(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    present_escalate_ms: u64,
    state: &mut EscalateBackoff,
) -> std::time::Duration {
    select_present_flush_wait_limit_with_config(
        now,
        oldest_age,
        full_wait,
        present_escalate_ms,
        PRESENT_REWRITE_WAIT,
        PRESENT_FAST_DRAIN_COOLDOWN.as_millis() as u64,
        state,
    )
}

/// Choose the quiescence wait limit for a `PresentX` deferred SRV rewrite drain with adaptive
/// exponential backoff after consecutive timeouts.
#[cfg(test)]
pub(super) fn select_present_rewrite_wait_limit_with_backoff(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    escalate_ms: u64,
    state: &mut EscalateBackoff,
) -> std::time::Duration {
    if full_wait {
        return FULL_REWRITE_WAIT;
    }
    if escalate_ms == 0 {
        return std::time::Duration::ZERO;
    }
    let threshold = std::time::Duration::from_millis(DEFAULT_PRESENT_REWRITE_ESCALATE_MS.max(escalate_ms));
    if !oldest_age.is_some_and(|age| age >= threshold) {
        return std::time::Duration::ZERO;
    }
    let cooldown = effective_present_drain_cooldown(state.consecutive_timeouts);
    if state.last_escalated.is_some_and(|prev| now.saturating_duration_since(prev) < cooldown) {
        return std::time::Duration::ZERO;
    }
    state.last_escalated = Some(now);
    PRESENT_REWRITE_WAIT
}

/// Choose the quiescence wait limit for a mid-frame deferred SRV rewrite flush with adaptive
/// exponential backoff after consecutive escalated timeouts.
pub(super) fn select_rewrite_wait_limit_with_backoff(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    escalate_ms: u64,
    state: &mut EscalateBackoff,
) -> std::time::Duration {
    if full_wait {
        return FULL_REWRITE_WAIT;
    }
    if escalate_ms == 0 {
        return std::time::Duration::ZERO;
    }
    let Some(age) = oldest_age else {
        return std::time::Duration::ZERO;
    };
    if age < std::time::Duration::from_millis(escalate_ms) {
        return std::time::Duration::ZERO;
    }
    let cooldown = effective_escalate_cooldown(state.consecutive_timeouts);
    if state.last_escalated.is_some_and(|prev| now.saturating_duration_since(prev) < cooldown) {
        return std::time::Duration::ZERO;
    }
    state.last_escalated = Some(now);
    ESCALATED_REWRITE_WAIT
}

/// Choose the quiescence wait limit for a deferred SRV rewrite flush (zero-backoff helper).
#[cfg(test)]
pub(super) fn select_rewrite_wait_limit(
    now: std::time::Instant,
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    escalate_ms: u64,
    last_escalated: &mut Option<std::time::Instant>,
) -> std::time::Duration {
    let mut state = EscalateBackoff { last_escalated: *last_escalated, consecutive_timeouts: 0 };
    let limit = select_rewrite_wait_limit_with_backoff(now, oldest_age, full_wait, escalate_ms, &mut state);
    *last_escalated = state.last_escalated;
    limit
}

/// Choose the quiescence wait limit for the once-per-frame `PresentX` deferred SRV rewrite drain.
#[cfg(test)]
pub(super) fn select_present_rewrite_wait_limit(
    oldest_age: Option<std::time::Duration>,
    full_wait: bool,
    escalate_ms: u64,
) -> std::time::Duration {
    if full_wait {
        return FULL_REWRITE_WAIT;
    }
    if escalate_ms == 0 {
        return std::time::Duration::ZERO;
    }
    let threshold = std::time::Duration::from_millis(DEFAULT_PRESENT_REWRITE_ESCALATE_MS.max(escalate_ms));
    if oldest_age.is_some_and(|age| age >= threshold) {
        PRESENT_REWRITE_WAIT
    } else {
        std::time::Duration::ZERO
    }
}

/// Snapshot `(waiting_textures, oldest_age_ms)` currently queued in `PENDING_DEFERRED_REWRITES`.
pub(super) fn pending_rewrite_snapshot() -> (usize, u64) {
    if !PENDING_DEFERRED_REWRITES_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return (0, 0);
    }
    PENDING_DEFERRED_REWRITES
        .lock()
        .unwrap()
        .as_ref()
        .map_or((0, 0), |m| {
            let oldest = m.values().min().map_or(0, |t| t.elapsed().as_millis() as u64);
            (m.len(), oldest)
        })
}

/// Placeholder raw keys that materialized and may still have un-rewritten tracked SRVs, and since
/// when.
pub(super) static PENDING_DEFERRED_REWRITES: Mutex<Option<HashMap<usize, std::time::Instant>>> = Mutex::new(None);
pub(super) static PENDING_DEFERRED_REWRITES_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// O(1) check whether any deferred lazy texture currently exists (fast-path guard for hot hooks).
#[inline]
pub(in crate::hle::d3d12x) fn any_deferred() -> bool {
    DEFERRED_LIVE_COUNT.load(std::sync::atomic::Ordering::Relaxed) != 0
}

#[inline]
pub(in crate::hle::d3d12x) fn is_deferred(resource: usize) -> bool {
    if resource == 0 || !any_deferred() {
        return false;
    }
    lock_deferred().as_ref().is_some_and(|m| m.contains_key(&resource))
}

/// Non-blocking deferred lookup for `texture_is_known_unaliased`:
/// - `None`: lock contention, unmaterialized placeholder, castable-alias placeholder, or
///   non-reserved (committed / L0) materialized entry -> caller MUST fail closed (`false`).
/// - `Some(None)`: `resource` is not in `DEFERRED` (use `resource` directly for `ARENA_OF`/`PAGES`).
/// - `Some(Some(real_raw))`: `resource` is a materialized reserved deferred entry whose backing
///   `ID3D12Resource*` in `PAGES::targets` is `real_raw`.
pub(super) fn try_resolve_deferred_for_unaliased(resource: usize) -> Option<Option<usize>> {
    if resource == 0 || !any_deferred() {
        return Some(None);
    }
    let g = DEFERRED.try_lock().ok()?;
    let Some(m) = g.as_ref() else {
        return Some(None);
    };
    let Some(e) = m.get(&resource) else {
        return Some(None);
    };
    if e.is_castable_alias || !e.materialized_reserved {
        return None;
    }
    let real_raw = e.materialized.as_ref()?.as_raw() as usize;
    if real_raw == 0 {
        return None;
    }
    Some(Some(real_raw))
}

pub(super) fn is_unmaterialized_deferred(resource: usize) -> bool {
    if resource == 0 || !any_deferred() {
        return false;
    }
    DEFERRED.lock().unwrap().as_ref().is_some_and(|m| m.get(&resource).is_some_and(|e| e.materialized.is_none()))
}

/// Whether `resource` is a small deferred texture (`UCL_VRAM_DEFERRED_SMALL_MIN_KB`), deferred or
/// already committed. Its memory is never the title's shared pages: it is not in
/// `PLACED_TEXTURES`, and `title_textures` keeps it like a committed texture of no size of its
/// own while deferred (its committed bytes are `deferred_small_committed_bytes_for`'s).
pub(in crate::hle::d3d12x) fn is_small_deferred(resource: usize) -> bool {
    if resource == 0 || !any_deferred() {
        return false;
    }
    lock_deferred().as_ref().is_some_and(|m| m.get(&resource).is_some_and(|e| e.prefer_committed))
}

pub(super) fn target_mapped_bytes(t: &Target) -> u64 {
    if !t.mapped {
        return 0;
    }
    let tiles = (t.used.len() + t.used_extra.len()) as u64
        + t.levels.as_ref().map_or(0, |l| l.mapped_tiles());
    tiles.saturating_mul(PAGE as u64)
}

fn target_mapped_bytes_in_pages(resource: usize) -> Option<u64> {
    let g = PAGES.lock().unwrap();
    for pages in g.values().flatten() {
        if let Some(t) = pages.targets.get(&resource) {
            return Some(target_mapped_bytes(t));
        }
    }
    None
}

/// Pure core for `pages_exclusive_and_unique_bytes`: given target tile lists and page user counts,
/// returns `(exclusive_bytes, unique_mapped_bytes)` where:
/// - `unique_mapped_bytes` counts each distinct page mapped by at least one target in the set once
///   (never double-counting a shared page across `SAME_VA` entries),
/// - `exclusive_bytes` counts only distinct pages whose total `Page.users` are completely accounted
///   for by the queried target set (so releasing the set drops `users` to 0 and parks them idle).
pub(super) fn count_pages_exclusive_and_unique<'a, I>(
    targets: I,
    page_users: impl Fn(usize) -> Option<u32>,
    extra_users: impl Fn((usize, usize)) -> Option<u32>,
) -> (u64, u64)
where
    I: IntoIterator<Item = (&'a [usize], &'a [(usize, usize)])>,
{
    let mut page_refs: HashMap<usize, u32> = HashMap::new();
    let mut extra_refs: HashMap<(usize, usize), u32> = HashMap::new();
    for (used, used_extra) in targets {
        for &a in used {
            *page_refs.entry(a).or_insert(0) += 1;
        }
        for &k in used_extra {
            *extra_refs.entry(k).or_insert(0) += 1;
        }
    }
    let mut unique_tiles = 0u64;
    let mut exclusive_tiles = 0u64;
    for (a, refs) in page_refs {
        unique_tiles += 1;
        if page_users(a).is_some_and(|users| users <= refs) {
            exclusive_tiles += 1;
        }
    }
    for (k, refs) in extra_refs {
        unique_tiles += 1;
        if extra_users(k).is_some_and(|users| users <= refs) {
            exclusive_tiles += 1;
        }
    }
    (
        exclusive_tiles.saturating_mul(PAGE as u64),
        unique_tiles.saturating_mul(PAGE as u64),
    )
}

/// Exact `(exclusive_bytes, unique_mapped_bytes)` across the deduplicated set of `target_keys`
/// currently live in `PAGES`. Called strictly outside `MADE`.
pub(in crate::hle::d3d12x) fn pages_exclusive_and_unique_bytes(target_keys: &[usize]) -> (u64, u64) {
    if target_keys.is_empty() {
        return (0, 0);
    }
    let unique_keys: HashSet<usize> = target_keys.iter().copied().filter(|&k| k != 0).collect();
    if unique_keys.is_empty() {
        return (0, 0);
    }
    let g = PAGES.lock().unwrap();
    let mut total_excl = 0u64;
    let mut total_unique = 0u64;
    for pages in g.values().flatten() {
        let mut slices: Vec<(&[usize], &[(usize, usize)])> = Vec::new();
        for &key in &unique_keys {
            let Some(t) = pages.targets.get(&key).filter(|t| t.mapped) else { continue };
            if !t.used.is_empty() || !t.used_extra.is_empty() {
                slices.push((&t.used, &t.used_extra));
            }
            if let Some(lv) = &t.levels {
                for (k, grp) in lv.groups.iter().enumerate() {
                    if grp.3 {
                        let (ref u, ref ue) = lv.group_tiles[k];
                        if !u.is_empty() || !ue.is_empty() {
                            slices.push((u, ue));
                        }
                    }
                }
            }
        }
        if !slices.is_empty() {
            let (excl, uniq) = count_pages_exclusive_and_unique(
                slices,
                |a| pages.pages.get(&a).map(|p| p.users),
                |k| pages.extra_pages.get(&k).map(|p| p.users),
            );
            total_excl = total_excl.saturating_add(excl);
            total_unique = total_unique.saturating_add(uniq);
        }
    }
    (total_excl, total_unique)
}

/// Backing kind (`true` = committed, `false` = paged reserved) and currently mapped/resident bytes
/// of a materialized deferred texture (`None` while unmaterialized or not deferred).
pub(in crate::hle::d3d12x) fn deferred_materialized_backing_of(resource: usize) -> Option<(bool, u64)> {
    if resource == 0 || !any_deferred() {
        return None;
    }
    let resolved = {
        let d = DEFERRED.lock().unwrap();
        let entry = d.as_ref()?.get(&resource)?;
        if entry.is_castable_alias {
            return None;
        }
        let mat = entry.materialized.as_ref()?;
        let committed = entry.prefer_committed || !entry.materialized_reserved;
        if committed {
            let bytes = if entry.committed_bytes != 0 { entry.committed_bytes } else { entry.deferred_bytes };
            return Some((true, bytes));
        }
        mat.as_raw() as usize
    };
    Some((false, target_mapped_bytes_in_pages(resolved).unwrap_or(0)))
}

/// Currently mapped page-pool bytes of a non-deferred placed `vram` texture (counts actually
/// mapped pages / level groups rather than full virtual resource size).
pub(in crate::hle::d3d12x) fn target_pages_bytes_of(resource: usize) -> Option<u64> {
    if resource == 0 || !is_placed_texture(resource) {
        return None;
    }
    target_mapped_bytes_in_pages(resource)
}

/// Committed bytes of the live small deferred textures of `device` that got their real resource
/// (for `memory_report`'s "tracked committed sampled textures").
pub(in crate::hle::d3d12x) fn deferred_small_committed_bytes_for(device: usize) -> u64 {
    if !any_deferred() {
        return 0;
    }
    DEFERRED.lock().unwrap().as_ref().map_or(0, |m| {
        m.values()
            .filter(|e| e.dev_key == device && e.prefer_committed && e.materialized.is_some() && !e.materialized_l0)
            .map(|e| e.committed_bytes)
            .sum()
    })
}

/// Transition states that write the texture: all its levels get pages when it materializes.
pub(in crate::hle::d3d12x) const DEFERRED_WRITE_STATES: u32 = (D3D12_RESOURCE_STATE_RENDER_TARGET.0
    | D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0
    | D3D12_RESOURCE_STATE_DEPTH_WRITE.0
    | D3D12_RESOURCE_STATE_STREAM_OUT.0
    | D3D12_RESOURCE_STATE_COPY_DEST.0
    | D3D12_RESOURCE_STATE_RESOLVE_DEST.0) as u32;

/// How a transition barrier (`flags`, `subresource`, `before` → `after`) that materializes a
/// deferred texture is counted. Every transition materializes it: the real resource then sees
/// all of the title's transitions, so its state stays the one `title_textures` uploads from.
pub(in crate::hle::d3d12x) fn barrier_why(flags: u32, subresource: u32, before: u32, after: u32) -> MaterializeWhy {
    if flags == 0 && subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES && (before | after) & DEFERRED_WRITE_STATES == 0 {
        MaterializeWhy::BarrierReadOnly
    } else {
        MaterializeWhy::Barrier
    }
}

/// True `D3D12_RESOURCE_DESC` of a deferred placeholder (both before and after materialization)
/// for hooked `ID3D12Resource::GetDesc` / `GetDesc1`.
pub(in crate::hle::d3d12x) fn deferred_desc(resource: usize) -> Option<D3D12_RESOURCE_DESC> {
    if resource == 0 || !any_deferred() {
        return None;
    }
    DEFERRED.lock().unwrap().as_ref()?.get(&resource).map(|e| e.desc)
}

/// Real materialized `ID3D12Resource` behind `resource`, or `None` if not deferred or still on its
/// 4x4 placeholder.
/// Whether the next upload of deferred texture `resource` must be of all of it whatever pages were
/// written: it has no real resource yet (getting one sends all of it), or it got one other than by
/// an upload (`DeferredEntry::whole_upload_due`).
pub(in crate::hle::d3d12x) fn deferred_upload_whole(resource: usize) -> bool {
    if resource == 0 || !any_deferred() {
        return false;
    }
    lock_deferred().as_ref().and_then(|m| m.get(&resource)).is_some_and(|e| e.materialized.is_none() || e.whole_upload_due)
}

/// All of deferred texture `resource` is going up (`deferred_upload_whole` is answered).
pub(in crate::hle::d3d12x) fn deferred_uploaded_whole(resource: usize) {
    if resource == 0 || !any_deferred() {
        return;
    }
    if let Some(e) = lock_deferred().as_mut().and_then(|m| m.get_mut(&resource)) {
        e.whole_upload_due = false;
    }
}

pub(in crate::hle::d3d12x) fn materialized_resource(resource: usize) -> Option<ID3D12Resource> {
    if resource == 0 || !any_deferred() {
        return None;
    }
    lock_deferred().as_ref()?.get(&resource)?.materialized.clone()
}

/// Whether a deferred entry has materialized as a reserved resource (`Some(true)`), as a committed
/// resource (`Some(false)`), or is not yet materialized / not deferred (`None`): for tests.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn materialized_is_reserved(resource: usize) -> Option<bool> {
    if resource == 0 || !any_deferred() {
        return None;
    }
    DEFERRED
        .lock()
        .unwrap()
        .as_ref()?
        .get(&resource)
        .filter(|e| e.materialized.is_some())
        .map(|e| e.materialized_reserved)
}

/// Current live lazy-level reserved texture count (`LEVEL_STATS[0]`): for tests.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn lazy_level_live_count() -> u64 {
    LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a below-threshold sampled texture is eligible for the opt-in small deferred→committed
/// path (`UCL_VRAM_DEFERRED_SMALL_MIN_KB`): only read-only single-sampled 2D textures without
/// target flags, clear value, or page aliasing whose console size is at least `small_min`, and
/// not one `small_tex` would put on 4 KiB units (`fits_small_tex`, asked last: it asks the
/// driver): committed on its own it would take 64 KiB or more.
#[allow(clippy::too_many_arguments)]
pub(super) fn deferred_small_eligible(
    reason: super::super::title_textures::CommittedReason,
    small_min: Option<u64>,
    desc: &D3D12_RESOURCE_DESC,
    console_bytes: Option<u64>,
    effective_lazy: bool,
    has_clear: bool,
    aliases: bool,
    fits_small_tex: impl FnOnce() -> bool,
) -> bool {
    if reason != super::super::title_textures::CommittedReason::BelowThreshold {
        return false;
    }
    let Some(min_bytes) = small_min.filter(|&m| m > 0) else {
        return false;
    };
    effective_lazy
        && !has_clear
        && !aliases
        && console_bytes.is_some_and(|b| b >= min_bytes)
        && deferred_placeholder_desc(desc).is_some()
        && !fits_small_tex()
}

/// Build the 4x4 1-mip placeholder `D3D12_RESOURCE_DESC` for a read-only single-sampled 2D texture
/// (`array = 6` when the real texture has >= 6 slices so cube/cube-array SRVs stay valid, else `1`).
pub(super) fn deferred_placeholder_desc(real_desc: &D3D12_RESOURCE_DESC) -> Option<D3D12_RESOURCE_DESC> {
    if real_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || real_desc.SampleDesc.Count != 1
        || real_desc.Flags != D3D12_RESOURCE_FLAG_NONE
        || real_desc.DepthOrArraySize == 0
    {
        return None;
    }
    let array_size = if real_desc.DepthOrArraySize >= 6 { 6 } else { 1 };
    Some(D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 4,
        Height: 4,
        DepthOrArraySize: array_size,
        MipLevels: 1,
        Format: real_desc.Format,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    })
}

/// Clamp an SRV description to the geometry of a 4x4 1-mip placeholder texture (`placeholder_array`
/// slices: 1 or 6), preserving format, component mapping, and plane slice. Returns `None` if the
/// view dimension cannot be safely represented on the placeholder (caller materializes on demand).
pub(super) fn clamp_deferred_srv_desc(
    real_desc: &D3D12_RESOURCE_DESC,
    placeholder_array: u16,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    match desc {
        None => {
            if real_desc.DepthOrArraySize > 1 {
                Some(D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: real_desc.Format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                            MostDetailedMip: 0,
                            MipLevels: 1,
                            FirstArraySlice: 0,
                            ArraySize: 1,
                            PlaneSlice: 0,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                })
            } else {
                Some(D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: real_desc.Format,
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
                })
            }
        }
        Some(v) => {
            let mut out = *v;
            if out.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN {
                out.Format = real_desc.Format;
            }
            match out.ViewDimension {
                D3D12_SRV_DIMENSION_TEXTURE2D => {
                    let plane = unsafe { v.Anonymous.Texture2D.PlaneSlice };
                    out.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        PlaneSlice: plane,
                        ResourceMinLODClamp: 0.0,
                    };
                    Some(out)
                }
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                    let plane = unsafe { v.Anonymous.Texture2DArray.PlaneSlice };
                    out.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        FirstArraySlice: 0,
                        ArraySize: 1,
                        PlaneSlice: plane,
                        ResourceMinLODClamp: 0.0,
                    };
                    Some(out)
                }
                D3D12_SRV_DIMENSION_TEXTURECUBE => {
                    if placeholder_array < 6 {
                        return None;
                    }
                    out.Anonymous.TextureCube = D3D12_TEXCUBE_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        ResourceMinLODClamp: 0.0,
                    };
                    Some(out)
                }
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                    if placeholder_array < 6 {
                        return None;
                    }
                    out.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        First2DArrayFace: 0,
                        NumCubes: 1,
                        ResourceMinLODClamp: 0.0,
                    };
                    Some(out)
                }
                _ => None,
            }
        }
    }
}

/// How `dev_create_srv_inner` should handle `res` while holding `TRACKED_SRV_WRITES`.
pub(in crate::hle::d3d12x) enum DeferredSrvAction {
    NotDeferred,
    Materialized(ID3D12Resource),
    Deferred(D3D12_SHADER_RESOURCE_VIEW_DESC),
    NeedMaterialize,
}

/// Inspect `resource` under `TRACKED_SRV_WRITES` so `CreateShaderResourceView` is serialized with
/// concurrent materialization (`materialize_deferred` sets `materialized` under the same lock).
pub(in crate::hle::d3d12x) fn resolve_deferred_for_srv(
    resource: usize,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
) -> DeferredSrvAction {
    if resource == 0 || !any_deferred() {
        return DeferredSrvAction::NotDeferred;
    }
    let g = DEFERRED.lock().unwrap();
    let Some(entry) = g.as_ref().and_then(|m| m.get(&resource)) else {
        return DeferredSrvAction::NotDeferred;
    };
    if let Some(real_res) = &entry.materialized {
        return DeferredSrvAction::Materialized(real_res.clone());
    }
    match clamp_deferred_srv_desc(&entry.desc, entry.placeholder_array, desc) {
        Some(clamped) => DeferredSrvAction::Deferred(clamped),
        None => DeferredSrvAction::NeedMaterialize,
    }
}

/// Collect unmaterialized deferred placeholder keys on `dev_key` whose title-memory pages overlap
/// `target_keys` (physical page homes and/or canonical page-aligned VAs). Preserves `DEFERRED` as
/// a strict leaf lock by copying only small metadata inside the lock and resolving physical homes
/// after releasing it.
pub(super) fn overlapping_deferred_placeholders(dev_key: usize, target_keys: &HashSet<usize>) -> Vec<usize> {
    if !any_deferred() || target_keys.is_empty() {
        return Vec::new();
    }
    let candidates: Vec<(usize, usize, Option<u64>)> = {
        let g = lock_deferred();
        match g.as_ref() {
            Some(m) => m
                .iter()
                .filter(|(_, e)| e.dev_key == dev_key && e.materialized.is_none())
                .map(|(&k, e)| (k, e.va, e.console_bytes))
                .collect(),
            None => Vec::new(),
        }
    };
    let mut hits = Vec::new();
    let mut home_scratch = crate::hle::kernelx::PageHomeScratch::default();
    for (key, va, console_bytes) in candidates {
        let raw_va = deferred_raw_va(key).unwrap_or(va);
        let first = va & !(PAGE - 1);
        let raw_first = if raw_va == va { first } else { raw_va & !(PAGE - 1) };
        let bytes = console_bytes
            .and_then(|b| usize::try_from(b).ok())
            .filter(|&b| b > 0)
            .unwrap_or(PAGE);
        let end = va.saturating_add(bytes);
        let count = end.saturating_sub(first).div_ceil(PAGE);
        if count == 0 {
            continue;
        }
        let overlaps = home_scratch.with_homes(raw_first, first, count, |keys| {
            keys.iter().enumerate().any(|(i, &k)| {
                let a = first.saturating_add(i.saturating_mul(PAGE));
                target_keys.contains(&k) || (k != a && target_keys.contains(&a))
            })
        });
        if overlaps {
            hits.push(key);
        }
    }
    hits
}

/// Estimate 2 MiB sparse VA blocks saved by keeping one texture on the shared placeholder heap.
fn estimated_2m_blocks(desc: &D3D12_RESOURCE_DESC, console_bytes: Option<u64>) -> u64 {
    let bytes = console_bytes
        .or_else(|| least_texture_bytes(desc))
        .unwrap_or(PAGE as u64)
        .max(PAGE as u64);
    bytes.div_ceil(2 << 20)
}

/// Materialize the real reserved (or fallback committed) `ID3D12Resource` behind deferred
/// placeholder `placeholder_raw`. Safe to call concurrently from multiple threads; never holds
/// locks across D3D12 resource creation or OOM reclamation. When `map_all` is true (e.g. GPU
/// writes / non-SRV operations), all mip levels are immediately backed with pages. `why` is
/// counted only by the call that creates the real resource.
pub(in crate::hle::d3d12x) unsafe fn materialize_deferred(placeholder_raw: usize, map_all: bool, why: MaterializeWhy) -> Option<ID3D12Resource> {
    if placeholder_raw == 0 || !any_deferred() {
        return None;
    }
    let (dev_key, va, desc, initial_state, console_bytes, prefer_committed, deferred_bytes, initial_min_srv_mip) = {
        let g = lock_deferred();
        let entry = g.as_ref()?.get(&placeholder_raw)?;
        if let Some(real_res) = &entry.materialized {
            let cloned = real_res.clone();
            let was_reserved = entry.materialized_reserved;
            drop(g);
            if map_all && was_reserved {
                map_levels(&cloned, None);
            }
            return Some(cloned);
        }
        (
            entry.dev_key,
            entry.va,
            entry.desc,
            entry.initial_state,
            entry.console_bytes,
            entry.prefer_committed,
            entry.deferred_bytes,
            entry.min_srv_mip,
        )
    };
    let _deferred = part(Part::Deferred);
    let d_ptr = dev_key as *mut c_void;
    let dev = ID3D12Device::from_raw_borrowed(&d_ptr)?;

    // 1. For large deferred textures (`!prefer_committed`), or any deferred texture that now
    //    aliases live shared `Pages` (e.g. a GPU-owned target placed on overlapping pages after
    //    this sampled texture was deferred), try unadopted `CreateReservedResource` + `Pages`
    //    registration. Small non-aliasing below-threshold textures skip reserved creation and
    //    materialize directly as `CreateCommittedResource` so they stay buddy-packed and never
    //    consume a 2 MiB VA block or increment `LEVEL_STATS[0]`.
    let raw_va = deferred_raw_va(placeholder_raw).unwrap_or(va);
    let aliases_existing = {
        let g = lock_pages();
        g.get(&dev_key)
            .and_then(Option::as_ref)
            .is_some_and(|pages| aliases_gpu_pages_for(raw_va, va, console_bytes, &pages.pages, &pages.gpu_pages))
    };
    let mut created_reserved: Option<ID3D12Resource> = None;
    let mut reserved_lazy_levels = false;
    let mut materialized_ranges: Option<Vec<(usize, usize)>> = None;
    let mut budget_refused_bind = false;
    let est = deferred_bytes.max(64 << 10);
    let force_proactive_small_l0 =
        prefer_committed && super::super::small_tex::is_always_proactive_l0_spill();
    let soft_l0_spill = !aliases_existing
        && local_budget::all_default_enabled()
        && local_budget::any_active()
        && local_budget::prefer_soft_l0_for_cold_texture_with_proactive(
            dev,
            desc.Flags,
            est,
            force_proactive_small_l0,
        );
    if soft_l0_spill && local_budget::local_pressure_active() {
        local_budget::request_async_reclaim(dev, est, false);
    }
    if !soft_l0_spill && (!prefer_committed || aliases_existing) {
        let tiled = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..desc };
        let mut res_attempt = within(Part::Driver, || super::super::real::native_create_reserved_resource(dev, &tiled, initial_state));
        if res_attempt == Err(windows::Win32::Foundation::E_OUTOFMEMORY.0) {
            reclaim_under_pressure(dev, dev_key);
            res_attempt = within(Part::Driver, || super::super::real::native_create_reserved_resource(dev, &tiled, initial_state));
        }
        if let Ok(real_res) = res_attempt {
            let mips = if desc.MipLevels > 0 { desc.MipLevels as u32 } else { real_res.GetDesc().MipLevels.max(1) as u32 };
            let mut total = 0u32;
            let mut levels = if map_all || aliases_existing {
                within(Part::Driver, || dev.GetResourceTiling(&real_res, Some(&mut total), None, None, None, 0, std::ptr::null_mut()));
                None
            } else if desc.DepthOrArraySize > 1 {
                within(Part::Driver, || dev.GetResourceTiling(&real_res, Some(&mut total), None, None, None, 0, std::ptr::null_mut()));
                Levels::whole(total, mips).filter(|_| owned_pages(va, console_bytes, total as usize).is_some())
            } else {
                let (lv, n) = level_tiling(dev, &real_res, &desc, mips);
                total = n;
                lv.filter(|_| total > 0 && owned_pages(va, console_bytes, total as usize).is_some())
            };
            if let Some(lv) = levels.as_mut() {
                lv.min_srv_mip = initial_min_srv_mip;
            }
            let real_raw = real_res.as_raw() as usize;
            let evictable = super::super::residency_priority::enabled();
            let try_bind = |levels: Option<Levels>| -> (BindOutcome, Option<Vec<(usize, usize)>>) {
                let (outcome, ranges, pending_prio) = {
                    let _levels = part(Part::Levels);
                    let mut g = lock_pages();
                    let Some(Some(pages)) = g.get_mut(&dev_key) else {
                        return (BindOutcome::Failed, None);
                    };
                    if levels.is_some() {
                        if pages.zero_heap.is_some() {
                            pages.map_zero_range(&real_res, 0, total);
                        }
                        LEVEL_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        LEVEL_STATS[1].fetch_add(total as u64, std::sync::atomic::Ordering::Relaxed);
                        pages.insert_target(
                            real_raw,
                            TargetAliasMeta { raw_va, placement_key: placeholder_raw, adopted: false, phys_dirty: false, rebind_gen: 0 },
                            Target {
                                va,
                                console_bytes,
                                total,
                                mapped: true,
                                used: Vec::new(),
                                used_extra: Vec::new(),
                                levels,
                                texels: None,
                                recycle: None,
                                touch_mask: 0,
                            },
                        );
                        let ranges = if alias_invalidate_enabled() {
                            resolve_target_physical_ranges(raw_va, va, console_bytes, total)
                        } else {
                            None
                        };
                        (BindOutcome::Bound(Vec::new(), Vec::new()), ranges, Vec::new())
                    } else {
                        let (outcome, ranges) = match pages.bind_range_with_raw(dev, &real_res, raw_va, va, console_bytes, total, 0, 0..total as usize, evictable) {
                            BindOutcome::Bound(used, used_extra) => {
                                let ranges = remapped_ranges_for_keys(alias_invalidate_enabled(), placeholder_raw, &used)
                                    .map(|(_, ranges)| ranges);
                                pages.insert_target(
                                    real_raw,
                                    TargetAliasMeta { raw_va, placement_key: placeholder_raw, adopted: false, phys_dirty: false, rebind_gen: 0 },
                                    Target {
                                        va,
                                        console_bytes,
                                        total,
                                        mapped: true,
                                        used,
                                        used_extra,
                                        levels: None,
                                        texels: None,
                                        recycle: None,
                                        touch_mask: 0,
                                    },
                                );
                                (BindOutcome::Bound(Vec::new(), Vec::new()), ranges)
                            }
                            other => (other, None),
                        };
                        (outcome, ranges, pages.take_pending_priorities())
                    }
                };
                if !pending_prio.is_empty() {
                    super::super::residency_priority::apply_heaps(dev, &pending_prio);
                }
                (outcome, ranges)
            };
            let has_levels = levels.is_some();
            let (mut outcome, mut ranges) = try_bind(levels);
            let mut bound_lazy = has_levels && matches!(outcome, BindOutcome::Bound(_, _));
            if matches!(outcome, BindOutcome::Failed) {
                reclaim_under_pressure(dev, dev_key);
                (outcome, ranges) = try_bind(None);
                bound_lazy = false;
            }
            if matches!(outcome, BindOutcome::RefusedBudget) {
                budget_refused_bind = true;
                super::super::late_release::drain_known(false);
            }
            if matches!(outcome, BindOutcome::Bound(_, _)) {
                created_reserved = Some(real_res);
                reserved_lazy_levels = bound_lazy;
                materialized_ranges = ranges;
            }
        }
    }

    // 2. Direct committed materialization (`prefer_committed`), proactive soft `CUSTOM(L0)` spill
    //    for cold sampled textures near the local ceiling, or fallback when reserved creation or
    //    binding failed.
    let (candidate_res, is_reserved, fallback_committed_bytes, live_l0_bytes) = match created_reserved {
        Some(r) => (r, true, None, 0),
        None => {
            let mut local_res = None;
            let (heap_props, mut used_l0) = if soft_l0_spill {
                (local_budget::l0_heap_properties(), true)
            } else {
                if !budget_refused_bind && local_budget::all_default_enabled() && local_budget::any_active() {
                    match local_budget::reserve(dev, est) {
                        Ok(res) => local_res = Some(res),
                        Err(_) => budget_refused_bind = true,
                    }
                }
                let (mut heap_props, mut used_l0, total_over) =
                    local_budget::fallback_heap_properties(dev, budget_refused_bind, false, desc.Flags, est);
                if budget_refused_bind && (total_over || !used_l0) {
                    // Soft budget refusal (not driver E_OUTOFMEMORY): run at most one rate-limited,
                    // segment-scoped reclaim pass per burst/cooldown window so a batch of deferred
                    // textures under tight VRAM cannot storm synchronous reclaims when zero bytes
                    // are reclaimable. Real E_OUTOFMEMORY below still always runs full recovery.
                    if matches!(
                        reclaim_for_soft_budget_refusal(dev, dev_key, est),
                        SoftReclaimOutcome::Ran { .. }
                    ) {
                        if local_budget::all_default_enabled() {
                            if let Ok(res) = local_budget::reserve(dev, est) {
                                local_res = Some(res);
                                budget_refused_bind = false;
                            }
                        }
                        let (p, l0, _) =
                            local_budget::fallback_heap_properties(dev, budget_refused_bind, false, desc.Flags, est);
                        heap_props = p;
                        used_l0 = l0;
                    }
                }
                (heap_props, used_l0)
            };
            let default_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut hr = within(Part::Driver, || {
                super::super::real::native_create_committed_resource_in(dev, &heap_props, &desc, initial_state)
            });
            if used_l0 && hr.is_err() {
                used_l0 = false;
                hr = within(Part::Driver, || {
                    super::super::real::native_create_committed_resource_in(dev, &default_heap, &desc, initial_state)
                });
            }
            if hr == Err(windows::Win32::Foundation::E_OUTOFMEMORY.0) {
                reclaim_under_pressure(dev, dev_key);
                used_l0 = false;
                hr = within(Part::Driver, || {
                    super::super::real::native_create_committed_resource_in(dev, &default_heap, &desc, initial_state)
                });
            }
            match hr {
                Ok(r) => {
                    let tier = if used_l0 {
                        super::super::residency_priority::ResidencyTier::Low
                    } else {
                        super::super::residency_priority::ResidencyTier::Normal
                    };
                    super::super::residency_priority::set_resource(dev, &r, tier);
                    let (fb_bytes, l0_bytes) = if used_l0 || budget_refused_bind || local_res.is_some() {
                        let mut actual_desc = r.GetDesc();
                        actual_desc.Alignment = desc.Alignment;
                        let info = within(Part::Driver, || dev.GetResourceAllocationInfo(0, &[actual_desc])).SizeInBytes;
                        let bytes = if info != 0 && info != u64::MAX {
                            info
                        } else if deferred_bytes > 0 {
                            deferred_bytes
                        } else {
                            est
                        };
                        if used_l0 {
                            (Some(bytes), bytes)
                        } else if budget_refused_bind {
                            local_budget::note_fallback_committed(bytes);
                            (Some(bytes), 0)
                        } else {
                            if let Some(res) = local_res {
                                res.commit(bytes);
                            }
                            (None, 0)
                        }
                    } else {
                        (None, 0)
                    };
                    (r, false, fb_bytes, l0_bytes)
                }
                Err(code) => {
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                        crate::xlog_warn!(
                            "D3D12.X: deferred lazy texture materialization failed ({code:#x}) for {}x{}x{} fmt {} at {va:#x}",
                            desc.Width, desc.Height, desc.DepthOrArraySize, desc.Format.0
                        );
                    }
                    return None;
                }
            }
        }
    };

    let candidate_raw = candidate_res.as_raw() as usize;
    let pc_committed_bytes = if prefer_committed && !is_reserved {
        let info = within(Part::Driver, || dev.GetResourceAllocationInfo(0, &[desc])).SizeInBytes;
        if info != 0 && info != u64::MAX { info } else { deferred_bytes }
    } else {
        0
    };

    let needs_whole_upload =
        should_requeue_materialized(why, is_reserved, reserved_lazy_levels, map_all, aliases_existing);

    // 3. Publish `materialized` under `TRACKED_SRV_WRITES` so concurrent `CreateShaderResourceView`
    //    calls either observe `Materialized` directly or are recorded in `TRACKED_SRVS` before we
    //    check whether any SRVs need rewriting.
    let (winner, won, transferred_meta, has_tracked_srvs) = {
        let _write = within(Part::OtherWait, lock_tracked_srv_write);
        let mut d = lock_deferred();
        let Some(entry) = d.as_mut().and_then(|m| m.get_mut(&placeholder_raw)) else {
            // Released concurrently while we were constructing `candidate_res`.
            drop(d);
            drop(_write);
            if is_reserved {
                let _ = forget_pages(candidate_raw, false);
            }
            drop(candidate_res);
            return None;
        };
        if let Some(existing) = &entry.materialized {
            (existing.clone(), false, None, false)
        } else {
            entry.materialized = Some(candidate_res.clone());
            entry.materialized_reserved = is_reserved;
            entry.materialized_l0 = live_l0_bytes > 0;
            entry.whole_upload_due = needs_whole_upload;
            let meta = if is_reserved {
                Some((entry.texels.take(), entry.touch_mask, entry.min_srv_mip))
            } else {
                // Committed resource: mark resident texels immediately if telemetry is active.
                if let Some(tm) = entry.texels.as_mut() {
                    let delta = tm.total_texels.saturating_sub(tm.resident_texels);
                    if delta > 0 {
                        tm.resident_texels = tm.total_texels;
                        TEXEL_STATS[3].fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                None
            };
            if entry.prefer_committed {
                entry.committed_bytes = pc_committed_bytes;
                DEFERRED_SMALL_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_STATS[5].fetch_sub(entry.deferred_bytes, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_STATS[6].fetch_add(pc_committed_bytes, std::sync::atomic::Ordering::Relaxed);
            } else {
                DEFERRED_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            MATERIALIZE_WHY[entry.prefer_committed as usize][why as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let has_srvs = TRACKED_SRVS
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|t| t.has_resource(placeholder_raw));
            (candidate_res.clone(), true, meta, has_srvs)
        }
    };

    if !won {
        // Another thread materialized this placeholder first; discard our private duplicate.
        if is_reserved {
            let _ = forget_pages(candidate_raw, false);
        }
        drop(candidate_res);
        if map_all {
            map_levels(&winner, None);
        }
        return Some(winner);
    }

    if live_l0_bytes > 0 {
        local_budget::note_fallback_l0(live_l0_bytes);
        local_budget::note_live_l0(placeholder_raw, live_l0_bytes);
    }

    if super::super::real::view_at_release_active() && !is_reserved {
        let materialized_bytes = if prefer_committed {
            pc_committed_bytes
        } else if let Some(fb) = fallback_committed_bytes {
            fb
        } else {
            let info = within(Part::Driver, || dev.GetResourceAllocationInfo(0, &[desc])).SizeInBytes;
            if info != 0 && info != u64::MAX { info } else { deferred_bytes }
        };
        super::super::real::note_view_at_materialized(
            placeholder_raw,
            winner.as_raw() as usize,
            true,
            materialized_bytes,
        );
    }

    if let Some((texels, touch_mask, min_srv_mip)) = transferred_meta {
        let mut g = lock_pages();
        if let Some(Some(pages)) = g.get_mut(&dev_key) {
            if let Some(target) = pages.targets.get_mut(&candidate_raw) {
                if target.levels.is_none() {
                    if let Some(mut tm) = texels {
                        let delta = tm.total_texels.saturating_sub(tm.resident_texels);
                        if delta > 0 {
                            tm.resident_texels = tm.total_texels;
                            TEXEL_STATS[3].fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
                        }
                        target.texels = Some(tm);
                    }
                } else {
                    target.texels = texels;
                    if let (Some(lv), Some(m)) = (target.levels.as_mut(), min_srv_mip) {
                        lv.min_srv_mip = Some(lv.min_srv_mip.map_or(m, |cur| cur.min(m)));
                    }
                }
                target.touch_mask |= touch_mask;
                if super::super::real::view_at_release_active() {
                    // Register `by_backing_res` + live mapped bytes under `PAGES -> MADE` so any
                    // concurrent `map_levels` / `unmap_levels` strictly serializes against this.
                    super::super::real::note_view_at_materialized(
                        placeholder_raw,
                        candidate_raw,
                        false,
                        target_mapped_bytes(target),
                    );
                }
            }
        }
    }

    // (`placements` knows the texture by its placeholder, registered when it was placed: a
    // registration now would make it newer than textures placed over its pages since; refresh
    // its physical-home ranges in place in case a physical remap occurred before materialization.)
    publish_materialized_physical_ranges(is_reserved, placeholder_raw, materialized_ranges);

    if has_tracked_srvs {
        PENDING_DEFERRED_REWRITES
            .lock()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .entry(placeholder_raw)
            .or_insert_with(std::time::Instant::now);
        PENDING_DEFERRED_REWRITES_ANY.store(true, std::sync::atomic::Ordering::Release);
    }

    if map_all && is_reserved {
        map_levels(&winner, None);
    }
    if needs_whole_upload {
        super::super::title_textures::requeue_materialized(placeholder_raw);
    }
    Some(winner)
}

/// Whether a newly materialized deferred texture starts with uninitialized/recycled backing pages
/// that need a whole upload from console CPU memory (`entry.whole_upload_due` + `requeue_materialized`).
///
/// Strictly restricted to read/view/copy/barrier/descriptor-copy materializations on non-aliased
/// backing with immediately populated pages (`!is_reserved || !reserved_lazy_levels || map_all`):
/// NEVER triggers for `Upload` (already uploading), `CpuWrite` (`WriteToSubresource`, where a
/// subsequent title-memory upload would overwrite the written texels), `GpuWrite`, `aliases_existing`
/// (shared tiles may already belong to a live GPU-written alias), or lazy zero-mapped reserved
/// resources (whose unmapped tiles read as zero and whose levels upload in full when mapped via `fresh`).
pub(in crate::hle::d3d12x) fn should_requeue_materialized(
    why: MaterializeWhy,
    is_reserved: bool,
    reserved_lazy_levels: bool,
    map_all: bool,
    aliases_existing: bool,
) -> bool {
    matches!(
        why,
        MaterializeWhy::View
            | MaterializeWhy::Copy
            | MaterializeWhy::Barrier
            | MaterializeWhy::BarrierReadOnly
            | MaterializeWhy::DescriptorCopy
    ) && !aliases_existing
        && (!is_reserved || !reserved_lazy_levels || map_all)
}

/// Resolve `resource` for a PC GPU command or non-SRV view: returns `resource` unchanged when it
/// is not deferred, or materializes and returns the backing `ID3D12Resource` raw pointer.
pub(in crate::hle::d3d12x) unsafe fn materialize_deferred_raw_or_self(resource: usize, map_all: bool, why: MaterializeWhy) -> usize {
    if resource == 0 || !any_deferred() {
        return resource;
    }
    match materialize_deferred(resource, map_all, why) {
        Some(real_res) => real_res.as_raw() as usize,
        None => resource,
    }
}

/// Count how long the oldest of these textures has waited for its rewrite (`REWRITE_WAITS[4]`).
fn note_rewrite_age<'a>(since: impl Iterator<Item = &'a std::time::Instant>) {
    if let Some(oldest) = since.min() {
        REWRITE_WAITS[4].fetch_max(oldest.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Prune entries in `PENDING_DEFERRED_REWRITES` that are either no longer live in `DEFERRED` or
/// past `PRUNE_UNTRACKED_GRACE` with zero remaining tracked SRVs in `TRACKED_SRVS.by_resource`,
/// returning the oldest remaining pending texture age (or `None` when empty). Never nests locks.
pub(super) fn prune_pending_deferred_rewrites_and_oldest(now: std::time::Instant) -> Option<std::time::Duration> {
    let snapshot: Vec<(usize, std::time::Instant)> = {
        let pending = PENDING_DEFERRED_REWRITES.lock().unwrap();
        let Some(map) = pending.as_ref() else {
            PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
            return None;
        };
        if map.is_empty() {
            PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
            return None;
        }
        map.iter().map(|(&r, &t)| (r, t)).collect()
    };
    let mut dead: Vec<(usize, std::time::Instant)> = Vec::new();
    let mut not_deferred: Vec<(usize, std::time::Instant)> = Vec::new();
    {
        let d = DEFERRED.lock().unwrap();
        for &(res, since) in &snapshot {
            if !d.as_ref().is_some_and(|m| m.contains_key(&res)) {
                not_deferred.push((res, since));
            }
        }
    }
    for (res, since) in not_deferred {
        if !is_placed_texture(res) {
            dead.push((res, since));
        }
    }
    {
        let tracked = TRACKED_SRVS.lock().unwrap();
        if let Some(tracked) = tracked.as_ref() {
            for &(res, since) in &snapshot {
                if now.saturating_duration_since(since) >= PRUNE_UNTRACKED_GRACE
                    && !tracked.has_resource(res)
                    && !dead.iter().any(|&(r, _)| r == res)
                {
                    dead.push((res, since));
                }
            }
        }
    }
    if dead.is_empty() {
        return snapshot.iter().map(|&(_, since)| now.saturating_duration_since(since)).max();
    }
    let mut pending = PENDING_DEFERRED_REWRITES.lock().unwrap();
    let Some(map) = pending.as_mut() else {
        PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
        return None;
    };
    for (res, snap_since) in dead {
        if map.get(&res).is_some_and(|&cur| cur <= snap_since) {
            map.remove(&res);
        }
    }
    if map.is_empty() {
        PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
        None
    } else {
        map.values().min().map(|&since| now.saturating_duration_since(since))
    }
}

/// Rewrite all tracked SRV slots belonging to recently materialized deferred textures once all
/// in-flight GPU submissions touching the shared view heap have retired. While `PresentX`
/// frame-boundary drains are active (or while a queue is held in `deferred_queue` / an armed
/// cross-queue GPU wait is pending), mid-frame submits perform only a non-blocking zero-wait
/// probe; before the first `PresentX` (or with `UCL_SRV_REWRITE_MIDFRAME_WAIT=1`), aged pending
/// textures escalate with exponential backoff (`UCL_SRV_REWRITE_FULL_WAIT=1` waits up to 200 ms).
/// Called once per title submission (`prepare_title_submission`, after its texture uploads).
pub(in crate::hle::d3d12x) unsafe fn flush_deferred_srv_rewrites() {
    if !PENDING_DEFERRED_REWRITES_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let now = std::time::Instant::now();
    let Some(oldest_age) = prune_pending_deferred_rewrites_and_oldest(now) else {
        return;
    };
    let blocked_by_sync =
        super::super::deferred_queue::has_held_queues() || super::super::list_x::has_armed_gpu_waits();
    let limit = if blocked_by_sync {
        std::time::Duration::ZERO
    } else if full_rewrite_waits() {
        FULL_REWRITE_WAIT
    } else if present_drain_active(srv_rewrite_clock_ms()) && !midframe_rewrite_wait_forced() {
        std::time::Duration::ZERO
    } else {
        let escalate_ms = rewrite_escalate_ms();
        if escalate_ms == 0 {
            std::time::Duration::ZERO
        } else {
            let mut state = ESCALATE_STATE.lock().unwrap();
            select_rewrite_wait_limit_with_backoff(now, Some(oldest_age), false, escalate_ms, &mut state)
        }
    };
    let gate = !limit.is_zero() && !blocked_by_sync && srv_rewrite_drain_gate_enabled();
    let res = flush_deferred_srv_rewrites_with_limit(limit, gate);
    match res {
        Ok(_) => {
            ESCALATE_STATE.lock().unwrap().consecutive_timeouts = 0;
            PRESENT_ESCALATE_STATE.lock().unwrap().consecutive_timeouts = 0;
        }
        Err(QuiesceError::TimedOut) if !limit.is_zero() => {
            let mut state = ESCALATE_STATE.lock().unwrap();
            state.consecutive_timeouts = state.consecutive_timeouts.saturating_add(1).min(MAX_ESCALATE_BACKOFF_SHIFT);
        }
        _ => {}
    }
}

/// Frame-end deferred SRV rewrite drain called once per `PresentX`: probes with zero wait while
/// pending textures are fresh, and uses an event-driven writer-fair bounded `PRESENT_REWRITE_WAIT`
/// (`<= 25 ms`) drain (with backoff on timeout) once the oldest pending texture exceeds
/// `PRESENT_FAST_REWRITE_ESCALATE_MS` (`200 ms`, overridden by `UCL_SRV_REWRITE_ESCALATE_MS`) so
/// rapid camera cuts never leave newly streamed textures on the 4x4 zero placeholder for seconds.
pub(in crate::hle::d3d12x) unsafe fn flush_deferred_srv_rewrites_at_present() {
    LAST_PRESENT_FLUSH_MS.store(srv_rewrite_clock_ms(), std::sync::atomic::Ordering::Release);
    super::levels::run_present_drain_live_mip_evict();
    if !PENDING_DEFERRED_REWRITES_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let now = std::time::Instant::now();
    let Some(oldest_age) = prune_pending_deferred_rewrites_and_oldest(now) else {
        return;
    };
    let held_queues = super::super::deferred_queue::has_held_queues();
    let armed_gpu_waits = super::super::list_x::has_armed_gpu_waits();
    let blocked_by_sync = held_queues || armed_gpu_waits;
    let present_escalate_ms = present_rewrite_escalate_ms();
    let limit = if blocked_by_sync {
        if present_escalate_ms > 0
            && oldest_age >= std::time::Duration::from_millis(present_escalate_ms)
        {
            static SYNC_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SYNC_SKIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n == 1 || n.is_power_of_two() {
                crate::xlog_info!(
                    "D3D12.X: PresentX SRV rewrite drain skipped by sync #{n} age_ms={} held_queues={} armed_gpu_waits={}",
                    oldest_age.as_millis(),
                    held_queues,
                    armed_gpu_waits,
                );
            }
        }
        std::time::Duration::ZERO
    } else {
        let full_wait = full_rewrite_waits();
        let present_wait = present_rewrite_wait();
        let present_cooldown_ms = present_drain_cooldown_base_ms();
        let mut state = PRESENT_ESCALATE_STATE.lock().unwrap();
        select_present_flush_wait_limit_with_config(
            now,
            Some(oldest_age),
            full_wait,
            present_escalate_ms,
            present_wait,
            present_cooldown_ms,
            &mut state,
        )
    };
    let gate_allowed = !blocked_by_sync && srv_rewrite_drain_gate_enabled();
    let probe = if limit.is_zero() && gate_allowed && oldest_age >= std::time::Duration::from_secs(5) {
        stale_probe_limit(now, oldest_age, present_escalate_ms, &mut LAST_STALE_PROBE.lock().unwrap())
    } else {
        std::time::Duration::ZERO
    };
    let wait = limit.max(probe);
    let result = flush_deferred_srv_rewrites_with_limit(wait, gate_allowed && !wait.is_zero());
    record_present_rewrite_outcome(&PRESENT_REWRITE_STATS, blocked_by_sync, limit, probe, &result);
    if !probe.is_zero() {
        static PROBES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() || matches!(result, Ok(count) if count > 0) {
            crate::xlog_info!("D3D12.X: stale SRV probe #{n} age_ms={} rewritten={:?}",
                oldest_age.as_millis(), result.as_ref().ok());
        }
    }
    match result {
        Ok(_) => {
            ESCALATE_STATE.lock().unwrap().consecutive_timeouts = 0;
            PRESENT_ESCALATE_STATE.lock().unwrap().consecutive_timeouts = 0;
        }
        Err(QuiesceError::TimedOut) if !limit.is_zero() => {
            let mut state = PRESENT_ESCALATE_STATE.lock().unwrap();
            state.consecutive_timeouts = state.consecutive_timeouts.saturating_add(1).min(MAX_PRESENT_BACKOFF_SHIFT);
        }
        _ => {}
    }
}

pub(in crate::hle::d3d12x) fn enqueue_pending_deferred_rewrite(resource: usize) {
    if resource == 0 {
        return;
    }
    PENDING_DEFERRED_REWRITES
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .entry(resource)
        .or_insert_with(std::time::Instant::now);
    PENDING_DEFERRED_REWRITES_ANY.store(true, std::sync::atomic::Ordering::Release);
}

fn requeue_deferred_rewrites(live: Vec<(usize, std::time::Instant)>) {
    if live.is_empty() { return; }
    let mut pending = PENDING_DEFERRED_REWRITES.lock().unwrap();
    let pending = pending.get_or_insert_with(HashMap::new);
    for (resource, since) in live {
        let at = pending.entry(resource).or_insert(since);
        *at = since.min(*at);
    }
    PENDING_DEFERRED_REWRITES_ANY.store(true, std::sync::atomic::Ordering::Release);
}

unsafe fn flush_deferred_srv_rewrites_with_limit(
    limit: std::time::Duration,
    gate_new_reserves: bool,
) -> Result<u64, QuiesceError> {
    flush_deferred_srv_rewrites_with_gate(limit, gate_new_reserves, |targets, remove_after| {
        // Re-scan under quiescence in case `CopyDescriptors` copied a pending slot before
        // this flush ran; iterate once more if any slot raced before `TRACKED_SRV_WRITES`.
        let mut total_rewritten = 0u64;
        let mut done_pairs: HashSet<(SrvSlot, u64)> = HashSet::new();
        for pass in 0..2 {
            let candidates: Vec<(SrvSlot, u64)> = TRACKED_SRVS
                .lock()
                .unwrap()
                .as_ref()
                .map(|tracked| tracked.collect_candidates_for_resources(targets, &done_pairs))
                .unwrap_or_default();
            if candidates.is_empty() {
                break;
            }
            let rewritten = run_exact_tracked_srv_mutations_locked_keeping(
                candidates,
                lease_tracked_srv_resource,
                |slots| super::super::console_heap::view_slot_words(slots),
                remove_after,
                |mutations, keep_slots| {
                    let mut count = 0u64;
                    let mut real_cache: HashMap<usize, Option<ID3D12Resource>> = HashMap::new();
                    for m in mutations {
                        let cached = real_cache
                            .entry(m.entry.resource)
                            .or_insert_with(|| materialized_resource(m.entry.resource));
                        let real_res: &ID3D12Resource = match cached.as_ref() {
                            Some(r) => r,
                            None if !is_deferred(m.entry.resource) => m.resource,
                            None => continue,
                        };
                        let mut rewritten_desc = m.entry.desc;
                        let (clamped, refused_clamped) = clamp_srv_for_trimmed_target_status(
                            real_res.as_raw() as usize,
                            rewritten_desc.as_ref(),
                            || Some(real_res.GetDesc()),
                        );
                        if let Some(clamped) = clamped {
                            rewritten_desc = Some(clamped);
                        }
                        let keep_lazy = refused_mip_clamp_enabled()
                            && local_budget::any_active()
                            && has_lazy_levels_raw(real_res.as_raw() as usize);
                        if refused_clamped || keep_lazy {
                            // Keep this slot in `TRACKED_SRVS` while a temporary `refused_min_mip`
                            // clamp is active OR while lazy-level reserved textures may later hit
                            // budget-refused fine mips under `UCL_LOCAL_BUDGET`, so clamp/unclamp
                            // rewrites can always update `ResourceMinLODClamp`.
                            keep_slots.insert((m.slot, m.entry.generation));
                        }
                        super::super::real::native_create_srv(
                            m.heap.device(),
                            real_res.as_raw(),
                            rewritten_desc.as_ref(),
                            m.heap.pc_srv,
                        );
                        super::super::console_heap::republish_leased_srv(m.heap, m.entry.resource);
                        // Only the generation actually published under write exclusion is done.
                        done_pairs.insert((m.slot, m.entry.generation));
                        count += 1;
                    }
                    count
                },
            )
            .unwrap_or(0);
            total_rewritten += rewritten;
            if pass == 1 || rewritten == 0 {
                // Keep the original age of replacements for the next quiescent epoch.
                let retry = TRACKED_SRVS.lock().unwrap().as_ref().map(|tracked| {
                    tracked.pending_generation_targets(targets, &done_pairs)
                }).unwrap_or_default();
                requeue_deferred_rewrites(retry);
                break;
            }
        }
        total_rewritten
    })
}

#[cfg(test)]
pub(super) unsafe fn flush_deferred_srv_rewrites_with(
    limit: std::time::Duration,
    rewrite: impl FnOnce(&HashMap<usize, std::time::Instant>, bool) -> u64,
) -> Result<u64, QuiesceError> {
    flush_deferred_srv_rewrites_with_gate(limit, false, rewrite)
}

pub(super) unsafe fn flush_deferred_srv_rewrites_with_gate(
    limit: std::time::Duration,
    gate_new_reserves: bool,
    rewrite: impl FnOnce(&HashMap<usize, std::time::Instant>, bool) -> u64,
) -> Result<u64, QuiesceError> {
    if !PENDING_DEFERRED_REWRITES_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return Ok(0);
    }
    let targets: HashMap<usize, std::time::Instant> = {
        let mut pending = PENDING_DEFERRED_REWRITES.lock().unwrap();
        let taken = pending.as_mut().map(std::mem::take).unwrap_or_default();
        PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
        taken
    };
    if targets.is_empty() {
        return Ok(0);
    }
    let remove_after = !budget_evict_enabled();
    let started = std::time::Instant::now();
    let res = with_quiescent_epochs_wait_with(
        srv_tracking_enabled(),
        &SHARED_VIEW_EPOCHS,
        Some(&SHARED_VIEW_EPOCHS_CV),
        super::super::alloc_pool::SubmissionReceipt::is_complete,
        super::super::alloc_pool::wait_all_receipts_until,
        gate_new_reserves,
        || {
            gate_new_reserves
                && (super::super::deferred_queue::has_held_queues()
                    || super::super::list_x::has_armed_gpu_waits())
        },
        limit,
        || rewrite(&targets, remove_after),
    );
    if matches!(res, Ok(_) | Err(QuiesceError::TimedOut)) {
        let us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        REWRITE_WAITS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        REWRITE_WAITS[1].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
        REWRITE_WAITS[2].fetch_max(us, std::sync::atomic::Ordering::Relaxed);
        if res.is_err() {
            REWRITE_WAITS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    match res {
        Ok(n) => {
            note_rewrite_age(targets.values());
            if n > 0 {
                DEFERRED_STATS[4].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Err(QuiesceError::TimedOut) => {
            // Re-queue still-live targets (both deferred placeholders and placed non-deferred
            // textures, matching `prune_pending_deferred_rewrites_and_oldest`) without nesting locks.
            let live: Vec<(usize, std::time::Instant)> = {
                let mut not_deferred = Vec::new();
                let mut live = Vec::with_capacity(targets.len());
                {
                    let d = DEFERRED.lock().unwrap();
                    for (r, since) in targets {
                        if d.as_ref().is_some_and(|m| m.contains_key(&r)) {
                            live.push((r, since));
                        } else {
                            not_deferred.push((r, since));
                        }
                    }
                }
                for (r, since) in not_deferred {
                    if is_placed_texture(r) {
                        live.push((r, since));
                    }
                }
                live
            };
            note_rewrite_age(live.iter().map(|(_, since)| since));
            let waiting = live.len();
            requeue_deferred_rewrites(live);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if k <= 4 || k.is_power_of_two() {
                if limit.is_zero() {
                    crate::xlog_info!("D3D12.X: deferred lazy SRV rewrite skipped — shared view heap not quiet ({k} times; {waiting} texture(s) waiting, will retry on next submit)");
                } else {
                    crate::xlog_warn!("D3D12.X: deferred lazy SRV rewrite timed out waiting for shared-view quiescence ({k} times; {waiting} texture(s) waiting, will retry on next submit)");
                }
            }
        }
        Err(QuiesceError::Poisoned) => {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                crate::xlog_warn!("D3D12.X: shared-view epoch poisoned; deferred lazy SRV rewrites suspended");
            }
        }
        Err(QuiesceError::Disabled) => {}
    }
    res
}

/// Remove a deferred placeholder entry on final title `Release`. Cleans up its backing `PAGES` /
/// `placements` / `PLACED_TEXTURES` entries and returns any materialized `ID3D12Resource` so the
/// caller can release it AFTER `placeholder`'s shared-heap descriptors are nulled.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn forget_deferred(resource: usize) -> Option<ID3D12Resource> {
    forget_deferred_with_bytes(resource).map(|(res, _, _)| res)
}

/// Remove a deferred placeholder entry on final title `Release` and return any materialized
/// `ID3D12Resource` together with `(dev_key, committed_bytes)` so `late_release` accounts for its
/// committed VRAM until release completes.
pub(in crate::hle::d3d12x) fn forget_deferred_with_bytes(resource: usize) -> Option<(ID3D12Resource, usize, u64)> {
    if resource == 0 || !any_deferred() {
        return None;
    }
    let entry = DEFERRED.lock().unwrap().as_mut().and_then(|m| m.remove(&resource))?;
    forget_deferred_raw_va(resource);
    DEFERRED_LIVE_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    if PENDING_DEFERRED_REWRITES_ANY.load(std::sync::atomic::Ordering::Relaxed) {
        if let Some(pending) = PENDING_DEFERRED_REWRITES.lock().unwrap().as_mut() {
            pending.remove(&resource);
            if pending.is_empty() {
                PENDING_DEFERRED_REWRITES_ANY.store(false, std::sync::atomic::Ordering::Release);
            }
        }
    }
    if entry.is_castable_alias {
        forget_castable_alias(resource);
        return entry.materialized.map(|primary| (primary, entry.dev_key, 0));
    }
    PLACED_TEXTURES.remove(resource);
    // (as `forget_for_recycle`, which skips it now that it left `PLACED_TEXTURES`; the caller
    // or `late_release` says when it is `gone`)
    if !entry.prefer_committed {
        super::super::placements::released(resource);
    }
    match entry.materialized {
        Some(real_res) => {
            let committed_bytes = if entry.prefer_committed {
                DEFERRED_SMALL_STATS[1].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_STATS[6].fetch_sub(entry.committed_bytes, std::sync::atomic::Ordering::Relaxed);
                entry.committed_bytes
            } else {
                DEFERRED_STATS[1].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                0
            };
            let real_raw = real_res.as_raw() as usize;
            if entry.materialized_reserved {
                let _ = forget_pages(real_raw, false);
            } else {
                local_budget::release_live_l0(resource);
                record_texel_remove(&entry.texels);
            }
            Some((real_res, entry.dev_key, committed_bytes))
        }
        None => {
            if entry.prefer_committed {
                DEFERRED_SMALL_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_SMALL_STATS[5].fetch_sub(entry.deferred_bytes, std::sync::atomic::Ordering::Relaxed);
            } else {
                DEFERRED_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                DEFERRED_STATS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            record_texel_remove(&entry.texels);
            None
        }
    }
}

/// Periodic `UCL_ACTIVITY=1` telemetry line: the virtual memory the live materialized deferred
/// textures hold. A reserved one holds VA for all its levels however few have pages, and on the
/// PS5 each 2 MiB of it costs a hardware CPU page table – thousands of them materializing at once
/// ran the console out of page tables. By VA size (2 MiB blocks), with their resident pages, to
/// choose which ones a budget should make committed instead; and the committed ones.
pub fn deferred_materialized_va_line() -> Option<String> {
    if !any_deferred() {
        return None;
    }
    let (reserved, small_committed, fallback_committed): (Vec<usize>, (u64, u64), u64) = {
        let g = DEFERRED.lock().unwrap();
        let m = g.as_ref()?;
        let mut reserved = Vec::new();
        let (mut small, mut fallback) = ((0u64, 0u64), 0u64);
        for e in m.values() {
            if e.is_castable_alias {
                continue;
            }
            let Some(real) = &e.materialized else { continue };
            if e.materialized_reserved {
                reserved.push(real.as_raw() as usize);
            } else if e.prefer_committed {
                small.0 += 1;
                small.1 += e.committed_bytes;
            } else {
                fallback += 1;
            }
        }
        (reserved, small, fallback)
    };
    if reserved.is_empty() && small_committed.0 == 0 && fallback_committed == 0 {
        return None;
    }
    // (tiles, tiles with pages) of each reserved one, from its `Pages` target
    let tiles: Vec<(u64, u64)> = {
        let g = PAGES.lock().unwrap();
        reserved
            .iter()
            .filter_map(|key| {
                g.values().flatten().find_map(|p| p.targets.get(key)).map(|t| {
                    let total = t.total as u64;
                    (total, t.levels.as_ref().map_or(total, Levels::mapped_tiles))
                })
            })
            .collect()
    };
    Some(materialized_va_report(&tiles, small_committed, fallback_committed))
}

/// `deferred_materialized_va_line` of `tiles` ((tiles, tiles with pages) of each materialized
/// reserved texture), the small committed ones (count, bytes) and the fallback committed count.
pub(super) fn materialized_va_report(tiles: &[(u64, u64)], small_committed: (u64, u64), fallback_committed: u64) -> String {
    const BLOCK: u64 = 2 << 20;
    // by 2 MiB blocks of VA: 1, 2, 3-4, 5-8, 9+
    const NAMES: [&str; 5] = ["1 block", "2", "3-4", "5-8", "9+"];
    let bucket = |blocks: u64| match blocks {
        0..=1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        _ => 4,
    };
    // (textures, blocks, VA bytes, resident bytes)
    let mut by = [(0u64, 0u64, 0u64, 0u64); 5];
    for &(total, mapped) in tiles {
        let va = total * PAGE as u64;
        let blocks = va.div_ceil(BLOCK).max(1);
        let b = &mut by[bucket(blocks)];
        b.0 += 1;
        b.1 += blocks;
        b.2 += va;
        b.3 += mapped.min(total) * PAGE as u64;
    }
    let sum = by.iter().fold((0u64, 0u64, 0u64, 0u64), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3));
    let parts = NAMES
        .iter()
        .zip(by.iter())
        .map(|(name, b)| format!("{name}: {} ({} MB VA, {} MB resident)", b.0, b.2 >> 20, b.3 >> 20))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "deferred materialized VA: {} reserved textures hold {} MB of VA in {} x2M blocks, {} MB resident ({}%); by blocks of VA: {parts}; committed: {} small ({} MB), {} fallback",
        sum.0,
        sum.2 >> 20,
        sum.1,
        sum.3 >> 20,
        if sum.2 == 0 { 0 } else { sum.3 * 100 / sum.2 },
        small_committed.0,
        small_committed.1 >> 20,
        fallback_committed,
    )
}

/// Periodic `UCL_ACTIVITY=1` telemetry line for deferred lazy sampled textures (large reserved-target
/// and optional small committed-target reported separately).
pub fn deferred_lazy_summary() -> Option<String> {
    let s = |i: usize| DEFERRED_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
    let sm = |i: usize| DEFERRED_SMALL_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
    let created = s(2);
    let small_created = sm(2);
    if created == 0 && small_created == 0 {
        return None;
    }
    let saved_2m: u64 = DEFERRED
        .lock()
        .unwrap()
        .as_ref()
        .map(|m| {
            m.values()
                .filter(|e| !e.prefer_committed && e.materialized.is_none())
                .map(|e| estimated_2m_blocks(&e.desc, e.console_bytes))
                .sum()
        })
        .unwrap_or(0);
    let why_of = |kind: usize| {
        MaterializeWhy::NAMES
            .iter()
            .zip(&MATERIALIZE_WHY[kind])
            .map(|(name, n)| format!("{name} {}", n.load(std::sync::atomic::Ordering::Relaxed)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let why = why_of(0);
    let w = |i: usize| REWRITE_WAITS[i].load(std::sync::atomic::Ordering::Relaxed);
    let present_drain = format_present_drain_stats(present_rewrite_stats_snapshot(&PRESENT_REWRITE_STATS));
    let (waiting_textures, oldest_waiting_ms) = pending_rewrite_snapshot();
    let epochs_poisoned = {
        let g = SHARED_VIEW_EPOCHS.lock().unwrap();
        g.poisoned || g.pending.iter().any(|(_, state)| matches!(state, EpochRetirement::Poisoned))
    };
    let rewrite_tail = if epochs_poisoned {
        "rewrites suspended (epoch poisoned)".to_string()
    } else {
        format!(
            "{} textures waiting, oldest {} ms, max waited {} ms",
            waiting_textures,
            oldest_waiting_ms,
            w(4),
        )
    };
    let small_part = if small_created > 0 {
        format!(
            "; small->committed: live {} deferred ({} MB saved) + {} committed ({} MB) (total: {} created, {} committed, {} destroyed-deferred; committed by: {})",
            sm(0),
            sm(5) >> 20,
            sm(1),
            sm(6) >> 20,
            small_created,
            sm(3),
            sm(4),
            why_of(1),
        )
    } else {
        String::new()
    };
    Some(format!(
        "deferred lazy textures: live {} deferred (~{}x2M VA saved) + {} materialized; total: {} created, {} materialized, {} srv-rewritten, {} destroyed-deferred{small_part}; materialized by: {why}; srv-rewrite flushes {} ({} ms waited, max {} ms, {} not quiet; {present_drain}; {rewrite_tail})",
        s(0),
        saved_2m,
        s(1),
        created,
        s(3),
        s(4),
        s(5),
        w(0),
        w(1) / 1000,
        w(2) / 1000,
        w(3),
    ))
}

#[cfg(test)]
mod deferred_soft_reclaim_tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use super::*;
    use std::cell::Cell;
    use std::time::{Duration, Instant};

    /// Pure model of `deferred.rs`'s fallback control flow (soft `budget_refused_bind` vs real
    /// `E_OUTOFMEMORY` at resource creation): soft refusals go through `SoftBudgetReclaimGate` and
    /// skip redundant post-reclaim reserve/fallback retries when suppressed, whereas real
    /// `E_OUTOFMEMORY` ALWAYS executes full synchronous reclaim unconditionally.
    #[allow(clippy::too_many_arguments)]
    fn run_deferred_fallback_step(
        gate: &mut SoftBudgetReclaimGate,
        now: Instant,
        epochs: SoftReclaimEpochs,
        budget_refused_bind: bool,
        fallback_pressure: bool,
        need_bytes: u64,
        trims_non_local: bool,
        create_hr: Result<(), HRESULT>,
        mut run_soft_reclaim: impl FnMut() -> u64,
        mut retry_reserve: impl FnMut(),
        mut run_oom_reclaim: impl FnMut(),
    ) -> SoftReclaimOutcome {
        let mut soft_outcome = SoftReclaimOutcome::Suppressed;
        if budget_refused_bind && fallback_pressure {
            if gate.try_begin(now, epochs, trims_non_local).is_ok() {
                let freed = run_soft_reclaim();
                gate.finish(now, freed, need_bytes, epochs);
                soft_outcome = SoftReclaimOutcome::Ran { freed_bytes: freed };
                retry_reserve();
            }
        }
        if create_hr == Err(windows::Win32::Foundation::E_OUTOFMEMORY.0) {
            run_oom_reclaim();
        }
        soft_outcome
    }

    #[test]
    fn repeated_soft_budget_refusals_do_not_storm_reclaim_while_real_oom_always_runs_full_reclaim() {
        let mut gate = SoftBudgetReclaimGate::new();
        let t0 = Instant::now();
        let mut epochs = SoftReclaimEpochs { reclaim_open: 1, backoff_reset: 1, retired_heaps: 1 };
        let soft_runs = Cell::new(0u32);
        let reserve_retries = Cell::new(0u32);
        let oom_runs = Cell::new(0u32);

        // Simulate a 23-texture refresh burst where every texture hits soft `budget_refused_bind`
        // and the first reclaim yields 0 bytes: only 1 synchronous soft reclaim runs; the other 22
        // are suppressed immediately with zero duplicate reserve retries.
        for i in 0..23u64 {
            let outcome = run_deferred_fallback_step(
                &mut gate,
                t0 + Duration::from_millis(i * 2),
                epochs,
                true,
                true,
                1 << 20,
                false,
                Ok(()),
                || {
                    soft_runs.set(soft_runs.get() + 1);
                    0
                },
                || reserve_retries.set(reserve_retries.get() + 1),
                || oom_runs.set(oom_runs.get() + 1),
            );
            if i == 0 {
                assert_eq!(outcome, SoftReclaimOutcome::Ran { freed_bytes: 0 });
            } else {
                assert_eq!(outcome, SoftReclaimOutcome::Suppressed);
            }
        }
        assert_eq!(soft_runs.get(), 1, "zero-yield soft refusal burst must run at most 1 reclaim");
        assert_eq!(reserve_retries.get(), 1, "suppressed refusals must skip redundant double-reserve");
        assert_eq!(oom_runs.get(), 0);
        assert_eq!(gate.counts(), (1, 22));

        // While soft-budget reclaim is STILL suppressed in backoff, a real `E_OUTOFMEMORY` on
        // committed resource creation MUST STILL invoke full synchronous OOM reclaim unconditionally!
        let oom_step = run_deferred_fallback_step(
            &mut gate,
            t0 + Duration::from_millis(100),
            epochs,
            true,
            true,
            1 << 20,
            false,
            Err(windows::Win32::Foundation::E_OUTOFMEMORY.0),
            || {
                soft_runs.set(soft_runs.get() + 1);
                0
            },
            || reserve_retries.set(reserve_retries.get() + 1),
            || oom_runs.set(oom_runs.get() + 1),
        );
        assert_eq!(oom_step, SoftReclaimOutcome::Suppressed, "soft gate stays suppressed in cooldown");
        assert_eq!(oom_runs.get(), 1, "real E_OUTOFMEMORY must ALWAYS run full synchronous reclaim");

        // Once a progress epoch advances (e.g. GPU retirement completed or budget reopened), soft
        // budget reclaim immediately re-opens without waiting out the cooldown.
        epochs.retired_heaps += 1;
        let reopened = run_deferred_fallback_step(
            &mut gate,
            t0 + Duration::from_millis(110),
            epochs,
            true,
            true,
            1 << 20,
            false,
            Ok(()),
            || {
                soft_runs.set(soft_runs.get() + 1);
                16 << 20
            },
            || reserve_retries.set(reserve_retries.get() + 1),
            || oom_runs.set(oom_runs.get() + 1),
        );
        assert_eq!(reopened, SoftReclaimOutcome::Ran { freed_bytes: 16 << 20 });
        assert_eq!(soft_runs.get(), 2);
        assert_eq!(reserve_retries.get(), 2);
        assert_eq!(gate.zero_yield_streak(), 0);
    }
}

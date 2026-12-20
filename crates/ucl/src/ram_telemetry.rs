//! Step 0 RAM-only no-paging telemetry (`UCL_RAM_TELEMETRY=1`).
//!
//! Default OFF with zero runtime overhead and no background thread spawned when disabled.
//! Per-item switches (`UCL_RAM_TELEMETRY_{PAGING,RESIDENT,VA_WALK,WS_WATCH,IDLE_DUP,WORKERS,DXCACHE}`)
//! allow fine-grained opt-in or per-item overrides under the master switch.
//!
//! Safety & architecture invariants:
//! - Never initializes UMA lazily (always uses `crate::gpu::uma::existing()`).
//! - Never calls `GetWriteWatch(RESET)` or `ResetWriteWatch`.
//! - Never acquires any telemetry mutex inside `AWAY` or VEH fault handlers.
//! - Never writes raw file paths, user directories, executable names, or title names to JSON or logs.
//! - Keeps `UCL_RAM_MB` (`ram_budget.rs`) completely untouched and separate.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

mod base_ws;
pub(crate) mod idle_dup;
pub(crate) mod ledger;
pub(crate) mod report;
pub(crate) mod win32;
pub(crate) mod workers;

#[cfg(test)]
mod tests;

use ledger::{
    D3d12TrackedHeaps, KnownOwnerRanges, KnownResidentTracker, OwnerId, RamLedger, Subcounts,
    VaKind, VaRegionInput,
};
use report::{
    AttributionReport, DriverOrHeapSplitReport, DxcacheReport, HostRamReport, OtherBaseEntry,
    OwnerRow, PagingReport, RamReport, RamVerdict, RunIdentity, SubcountsReport, TopOwnerBrief,
    WorkerEntry, WorkersReport, WsWatchReport, DRIVER_OR_HEAP_SPLIT_NOTE,
};
use win32::{
    MonotonicU32, ProcessMemorySample, WsWatchScratch, WsWatchState, PRIVATE_MINUS_WS_PROXY_NOTE,
    WS_SAMPLE_STRIDE, WS_WATCH_ACTIVE_POLL_MS,
};

const BASE_TICK_MS: u64 = 250;
const PAGING_TICKS: u64 = 4; // 1 s
const RESIDENT_TICKS: u64 = 20; // 5 s
const VA_WALK_TICKS: u64 = 40; // 10 s
const PERIODIC_WRITE_TICKS: u64 = 40; // 10 s
const STEADY_PLAY_START_SECS: f64 = 60.0;

/// Per-item telemetry switch configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Switches {
    pub paging: bool,
    pub resident: bool,
    pub va_walk: bool,
    pub ws_watch: bool,
    pub idle_dup: bool,
    pub workers: bool,
    pub dxcache: bool,
}

impl Switches {
    pub const fn all_off() -> Self {
        Self {
            paging: false,
            resident: false,
            va_walk: false,
            ws_watch: false,
            idle_dup: false,
            workers: false,
            dxcache: false,
        }
    }

    pub const fn all_on() -> Self {
        Self {
            paging: true,
            resident: true,
            va_walk: true,
            ws_watch: true,
            idle_dup: true,
            workers: true,
            dxcache: true,
        }
    }

    pub const fn any_enabled(&self) -> bool {
        self.paging
            || self.resident
            || self.va_walk
            || self.ws_watch
            || self.idle_dup
            || self.workers
            || self.dxcache
    }
}

fn parse_bool_env(raw: Option<&str>) -> Option<bool> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("yes") {
        Some(true)
    } else if s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("no") {
        Some(false)
    } else {
        None
    }
}

/// Resolve master + per-item switches with deterministic precedence:
/// - `master == Some(false)` (`0`/`off`/`false`): forces EVERY item OFF.
/// - `master == Some(true)` (`1`/`on`/`true`): defaults EVERY item ON, individually overridable to OFF.
/// - `master == None` (unset): defaults EVERY item OFF, individually opt-in to ON.
pub(crate) fn parse_switches(master: Option<&str>, items: [Option<&str>; 7]) -> Switches {
    let master_val = parse_bool_env(master);
    if master_val == Some(false) {
        return Switches::all_off();
    }
    let default_on = master_val == Some(true);
    let resolve = |item: Option<&str>| parse_bool_env(item).unwrap_or(default_on);
    Switches {
        paging: resolve(items[0]),
        resident: resolve(items[1]),
        va_walk: resolve(items[2]),
        ws_watch: resolve(items[3]),
        idle_dup: resolve(items[4]),
        workers: resolve(items[5]),
        dxcache: resolve(items[6]),
    }
}

fn switches_from_env() -> Switches {
    let get = |k: &str| std::env::var(k).ok();
    let master = get("UCL_RAM_TELEMETRY");
    let items = [
        get("UCL_RAM_TELEMETRY_PAGING"),
        get("UCL_RAM_TELEMETRY_RESIDENT"),
        get("UCL_RAM_TELEMETRY_VA_WALK"),
        get("UCL_RAM_TELEMETRY_WS_WATCH"),
        get("UCL_RAM_TELEMETRY_IDLE_DUP"),
        get("UCL_RAM_TELEMETRY_WORKERS"),
        get("UCL_RAM_TELEMETRY_DXCACHE"),
    ];
    parse_switches(
        master.as_deref(),
        [
            items[0].as_deref(),
            items[1].as_deref(),
            items[2].as_deref(),
            items[3].as_deref(),
            items[4].as_deref(),
            items[5].as_deref(),
            items[6].as_deref(),
        ],
    )
}

// -------------------------------------------------------------------------------------------------
// Monotonic process timestamp & XMem provider hook (keeps `kernelx.rs` boundary untouched)
// -------------------------------------------------------------------------------------------------

static EPOCH: OnceLock<Instant> = OnceLock::new();
static ENABLED: OnceLock<bool> = OnceLock::new();
static RUN_ID_SEQ: AtomicU64 = AtomicU64::new(0);
static L0_SPILL_BYTES_TOTAL: AtomicU64 = AtomicU64::new(0);
static L0_FALLBACK_PLACED_BYTES_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Default strict host physical RAM floor (MiB) required before proactive L0 spills, L1->L0
/// migrations, or dynamic soft-L0 cap bursting (`UCL_L0_SPILL_HOST_FLOOR_MB`, default `1024`).
pub(crate) const DEFAULT_L0_SPILL_HOST_FLOOR_MB: u64 = 1024;
/// Default strict system commit ceiling (%) required before proactive L0 spills, L1->L0
/// migrations, or dynamic soft-L0 cap bursting (`UCL_L0_SPILL_COMMIT_PCT`, default `92`).
pub(crate) const DEFAULT_L0_SPILL_COMMIT_PCT: u64 = 92;
const L0_SPILL_HOST_CACHE_TTL: Duration = Duration::from_millis(250);

static CACHED_HOST_COMMIT_PCT: Mutex<Option<(Instant, Option<u64>)>> = Mutex::new(None);
static CACHED_AVAIL_PHYS_MB: Mutex<Option<(Instant, Option<u64>)>> = Mutex::new(None);

#[cfg(test)]
thread_local! {
    static TEST_HOST_COMMIT_PCT_OVERRIDE: std::cell::Cell<Option<Option<u64>>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) struct TestHostCommitPctGuard {
    prev: Option<Option<u64>>,
}

#[cfg(test)]
impl Drop for TestHostCommitPctGuard {
    fn drop(&mut self) {
        TEST_HOST_COMMIT_PCT_OVERRIDE.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_test_host_commit_pct(pct: Option<u64>) -> TestHostCommitPctGuard {
    let prev = TEST_HOST_COMMIT_PCT_OVERRIDE.with(|c| c.replace(Some(pct)));
    TestHostCommitPctGuard { prev }
}

pub(crate) fn parse_l0_spill_host_floor_mb(raw: Option<&str>) -> u64 {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_L0_SPILL_HOST_FLOOR_MB;
    };
    s.parse::<u64>().unwrap_or(DEFAULT_L0_SPILL_HOST_FLOOR_MB)
}

pub(crate) fn parse_l0_spill_commit_pct(raw: Option<&str>) -> u64 {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_L0_SPILL_COMMIT_PCT;
    };
    match s.parse::<u64>() {
        Ok(pct) if (1..=100).contains(&pct) => pct,
        _ => DEFAULT_L0_SPILL_COMMIT_PCT,
    }
}

pub(crate) fn l0_spill_host_floor_mb() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        let raw = std::env::var("UCL_L0_SPILL_HOST_FLOOR_MB").ok();
        parse_l0_spill_host_floor_mb(raw.as_deref())
    })
}

pub(crate) fn l0_spill_commit_pct() -> u64 {
    static PCT: OnceLock<u64> = OnceLock::new();
    *PCT.get_or_init(|| {
        let raw = std::env::var("UCL_L0_SPILL_COMMIT_PCT").ok();
        parse_l0_spill_commit_pct(raw.as_deref())
    })
}

/// Pure strict host-pressure gate for proactive L0 spills, L1->L0 migrations, and soft-L0 burst:
/// requires `avail_phys >= floor_mb MiB` AND `total_commit_used_pct < commit_pct`.
/// Fails closed (`false`) if either memory reading is unavailable (`None`).
pub(crate) const fn l0_spill_host_headroom_ok_for(
    avail_phys: Option<u64>,
    total_commit_used_pct: Option<u64>,
    floor_mb: u64,
    commit_pct: u64,
) -> bool {
    let Some(avail) = avail_phys else {
        return false;
    };
    let Some(used_pct) = total_commit_used_pct else {
        return false;
    };
    let Some(floor_bytes) = floor_mb.checked_mul(1u64 << 20) else {
        return false;
    };
    avail >= floor_bytes && used_pct < commit_pct
}

/// Cached (250 ms TTL) host system commit utilization percentage (`0..=100`).
pub(crate) fn cached_host_commit_used_pct() -> Option<u64> {
    #[cfg(test)]
    if let Some(ov) = TEST_HOST_COMMIT_PCT_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    let now = Instant::now();
    {
        let g = CACHED_HOST_COMMIT_PCT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, pct)) = *g {
            if now.saturating_duration_since(at) < L0_SPILL_HOST_CACHE_TTL {
                return pct;
            }
        }
    }
    let fresh = win32::query_host_commit_used_pct();
    let mut g = CACHED_HOST_COMMIT_PCT.lock().unwrap_or_else(|e| e.into_inner());
    *g = Some((now, fresh));
    fresh
}

fn update_cached_avail_phys_mb(avail_phys_bytes: Option<u64>, now: Instant) -> Option<u64> {
    let mb = avail_phys_bytes.map(|b| b >> 20);
    let mut g = CACHED_AVAIL_PHYS_MB.lock().unwrap_or_else(|e| e.into_inner());
    *g = Some((now, mb));
    mb
}

/// Cached (250 ms TTL) host available physical RAM in MiB (`GlobalMemoryStatusEx`).
/// Returns `None` if the OS query fails or is unavailable on the platform.
pub(crate) fn cached_avail_phys_mb() -> Option<u64> {
    let now = Instant::now();
    {
        let g = CACHED_AVAIL_PHYS_MB.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, mb)) = *g {
            if now.saturating_duration_since(at) < L0_SPILL_HOST_CACHE_TTL {
                return mb;
            }
        }
    }
    let fresh = win32::query_host_memory_status().avail_phys_bytes;
    update_cached_avail_phys_mb(fresh, now)
}

/// Unified strict host-pressure check (`avail_phys >= 1024 MiB` AND `commit_pct < 92%`) using a
/// caller-supplied cached `avail_phys` reading (fail-closed if either query fails).
#[inline]
pub(crate) fn l0_spill_host_headroom_ok_with_avail(avail_phys: Option<u64>) -> bool {
    l0_spill_host_headroom_ok_for(
        avail_phys,
        cached_host_commit_used_pct(),
        l0_spill_host_floor_mb(),
        l0_spill_commit_pct(),
    )
}

/// Record bytes actively spilled or migrated into `CUSTOM(L0)` non-local RAM by Wave 2 paths
/// (sparse `L1 -> L0` migration, small-texture L0 spill, or soft-L0 burst above base cap).
#[inline]
pub(crate) fn note_l0_spill_bytes(bytes: u64) {
    if bytes > 0 {
        L0_SPILL_BYTES_TOTAL.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Cumulative bytes actively spilled or migrated into `CUSTOM(L0)` non-local RAM by Wave 2 paths.
#[inline]
pub(crate) fn l0_spill_bytes_total() -> u64 {
    L0_SPILL_BYTES_TOTAL.load(Ordering::Relaxed)
}

/// Record pre-existing soft-L0 / budget-refused fallback placement bytes on `CUSTOM(L0)`
/// non-local RAM (tracked separately from Wave 2 active migrations/spills).
#[inline]
pub(crate) fn note_l0_fallback_placed_bytes(bytes: u64) {
    if bytes > 0 {
        L0_FALLBACK_PLACED_BYTES_TOTAL.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Cumulative pre-existing soft-L0 / budget-refused fallback placement bytes on `CUSTOM(L0)`.
#[inline]
pub(crate) fn l0_fallback_placed_bytes_total() -> u64 {
    L0_FALLBACK_PLACED_BYTES_TOTAL.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn reset_l0_spill_bytes_for_test() {
    L0_SPILL_BYTES_TOTAL.store(0, Ordering::Release);
    L0_FALLBACK_PLACED_BYTES_TOTAL.store(0, Ordering::Release);
}

/// Fast-path process-lifetime check for whether Step 0 RAM telemetry is active.
/// Default OFF; immutable for the lifetime of the process once resolved so producer/consumer
/// and create/release hook counters remain strictly balanced.
#[inline]
pub(crate) fn enabled() -> bool {
    *ENABLED.get_or_init(|| switches_from_env().any_enabled())
}

fn current_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Resolve a clean-room per-run identifier from `UCL_RAM_RUN_ID` (if set and clean-room safe)
/// or generate one from `pid`, `started_at_unix_s`, and a monotonic process timestamp/counter.
pub(crate) fn resolve_run_id(
    env_val: Option<&str>,
    pid: u32,
    started_at_unix_s: u64,
    mono_ns: u64,
) -> String {
    if let Some(raw) = env_val {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let clean = report::sanitize_clean_room_token(trimmed);
            if clean != "redacted" && clean != "unknown" {
                return clean;
            }
        }
    }
    let seq = RUN_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("run-{pid}-{started_at_unix_s}-{mono_ns:x}-{seq}")
}

/// Build a `RunIdentity` from optional `UCL_RAM_RUN_ID`. Whenever `UCL_RAM_RUN_ID` is explicitly
/// set (non-empty), `require_run_id` is armed so ETW sidecar merging rejects missing/blank `run_id`
/// instead of falling back to PID/timestamp alone.
pub(crate) fn resolve_run_identity(
    env_val: Option<&str>,
    pid: u32,
    started_at_unix_s: u64,
    mono_ns: u64,
) -> RunIdentity {
    let require_run_id = env_val.is_some_and(|raw| !raw.trim().is_empty());
    let run_id = resolve_run_id(env_val, pid, started_at_unix_s, mono_ns);
    RunIdentity {
        run_id,
        pid,
        started_at_unix_s,
        require_run_id,
    }
}

fn new_run_identity() -> RunIdentity {
    let pid = win32::current_pid();
    let started_at_unix_s = current_unix_s();
    let mono_ns = u64::try_from(EPOCH.get_or_init(Instant::now).elapsed().as_nanos())
        .unwrap_or(u64::MAX);
    let env_run_id = std::env::var("UCL_RAM_RUN_ID").ok();
    resolve_run_identity(env_run_id.as_deref(), pid, started_at_unix_s, mono_ns)
}

#[inline]
pub(crate) fn now_ms() -> u64 {
    let epoch = EPOCH.get_or_init(Instant::now);
    u64::try_from(epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
}

type XmemRangesFn = fn() -> Vec<(usize, usize)>;
type XmemLiveBytesFn = fn() -> u64;

static XMEM_TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);
static XMEM_PROVIDER: OnceLock<(XmemRangesFn, XmemLiveBytesFn)> = OnceLock::new();

/// Fast-path check used by `kernelx::xmem` so default-OFF runs pay a single relaxed load and
/// zero mutex traffic.
#[inline]
pub(crate) fn xmem_tracking_active() -> bool {
    XMEM_TRACKING_ACTIVE.load(Ordering::Relaxed)
}

/// One-time registration called from `kernelx::xmem` so `ram_telemetry` can read XMem hook ranges
/// and heap live bytes without modifying `kernelx.rs`.
pub(crate) fn register_xmem_provider(ranges: XmemRangesFn, live_bytes: XmemLiveBytesFn) {
    let _ = XMEM_PROVIDER.set((ranges, live_bytes));
}

pub(crate) fn snapshot_xmem_ranges() -> Vec<(usize, usize)> {
    XMEM_PROVIDER.get().map_or_else(Vec::new, |(f, _)| f())
}

pub(crate) fn snapshot_xmem_heap_live_bytes() -> u64 {
    XMEM_PROVIDER.get().map_or(0, |(_, f)| f())
}

// -------------------------------------------------------------------------------------------------
// OS snapshot helpers (run strictly outside `STATE` lock; NEVER lazily initialize UMA)
// -------------------------------------------------------------------------------------------------

#[cfg(windows)]
fn snapshot_va_regions_input() -> Vec<VaRegionInput> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE};
    crate::hle::d3d12x::memory_report::va_sweep::snapshot_va_regions()
        .into_iter()
        .map(|r| VaRegionInput {
            base: r.base,
            alloc_base: r.alloc_base,
            size: r.size,
            is_commit: r.state == MEM_COMMIT,
            kind: match r.mem_type {
                MEM_PRIVATE => VaKind::Private,
                MEM_MAPPED => VaKind::Mapped,
                MEM_IMAGE => VaKind::Image,
                _ => VaKind::Other,
            },
            protect: r.protect,
        })
        .collect()
}

#[cfg(not(windows))]
fn snapshot_va_regions_input() -> Vec<VaRegionInput> {
    Vec::new()
}

/// Collect known address ranges from all UCL registries without EVER initializing UMA.
fn snapshot_known_owner_ranges() -> KnownOwnerRanges {
    let mut known = KnownOwnerRanges::default();
    if let Some(u) = crate::gpu::uma::existing() {
        known.uma_committed = u.committed_ranges();
        known.sparse_cpu_copy = u.sparse_window_ranges();
        known.uma_aperture = vec![u.span()];
    }
    let kx = crate::hle::kernelx::title_memory_buckets();
    known.kernelx_gpu_fallback = kx.gpu_fallback;
    known.kernelx_cpu_plain = kx.cpu_plain;
    known.kernelx_phys_pool = kx.phys_pool;
    known.title_xmem_hook = snapshot_xmem_ranges();
    known
}

/// Collect non-additive subcounts (DXGI segments, driver blobs, live PSOs, stand-ins, gfx_records,
/// xmem heap) without initializing UMA or D3D12 devices.
fn snapshot_subcounts() -> Subcounts {
    let mut sc = Subcounts::default();
    let device = crate::hle::d3d12x::real::device_raw() as usize;
    if device != 0 {
        let snap = crate::hle::d3d12x::memory_report::snapshot();
        if let Some(l) = snap.local {
            sc.d3d12_heaps_dxgi_local_bytes = Some(l.usage);
            sc.d3d12_heaps_dxgi_local_budget_bytes = Some(l.budget);
        }
        if let Some(n) = snap.non_local {
            sc.d3d12_heaps_dxgi_non_local_bytes = Some(n.usage);
            sc.d3d12_heaps_dxgi_non_local_budget_bytes = Some(n.budget);
        }
        if let (Some(l), Some(n)) = (snap.local, snap.non_local) {
            let (uma_nl, uma_l) = crate::hle::d3d12x::real::uma_dxgi_bytes_for(device);
            let uma_shared = uma_nl.saturating_add(uma_l);
            sc.d3d12_heaps_net_commit_bytes =
                Some(l.usage.saturating_add(n.usage).saturating_sub(uma_shared));
        }
        sc.d3d12_tracked_heaps = Some(D3d12TrackedHeaps::from_memory_report_parts(&snap.parts));
    }
    let (compute_b, graphics_b, entries, blob_touch) =
        crate::hle::d3d12x::real::driver_blobs_ram_telemetry_stats();
    sc.driver_blobs_compute_bytes = compute_b;
    sc.driver_blobs_graphics_bytes = graphics_b;
    sc.driver_blobs_entries = entries;
    sc.driver_blobs_last_touch_ms = blob_touch;

    let live_pso = crate::hle::d3d12x::real::live_native_pso_stats();
    sc.live_pso_count = live_pso.total_count();
    sc.live_pso_dxil_bytes = live_pso.total_dxil_bytes();

    let (shells, standin_bytes, standin_touch) =
        crate::hle::d3d12x::real::standin_ram_telemetry_stats();
    sc.standin_live_shells = shells;
    sc.standin_bytes = standin_bytes;
    sc.standin_last_touch_ms = standin_touch;

    let (gfx_seen, gfx_bytes, gfx_touch) =
        crate::hle::d3d12x::gfx_records::ram_telemetry_stats();
    sc.gfx_records_seen = gfx_seen;
    sc.gfx_records_bytes = gfx_bytes;
    sc.gfx_records_last_touch_ms = gfx_touch;

    sc.xmem_heap_live_bytes = snapshot_xmem_heap_live_bytes();
    // Translation cache lives privately inside `gpu/recomp/pso.rs`: report honest `None`.
    sc.translation_cache_bytes = None;
    sc
}

// -------------------------------------------------------------------------------------------------
// Sampler state
// -------------------------------------------------------------------------------------------------

#[derive(Default)]
struct HostRamState {
    total_phys_bytes: Option<u64>,
    avail_phys_start_bytes: Option<u64>,
    avail_phys_last_bytes: Option<u64>,
    avail_phys_min_bytes: Option<u64>,
    avail_phys_min_uptime_s: Option<f64>,
    system_commit_bytes: Option<u64>,
    system_commit_limit_bytes: Option<u64>,
}

impl HostRamState {
    fn update(&mut self, s: win32::HostMemoryStatus, uptime_s: f64) {
        if s.total_phys_bytes.is_some() {
            self.total_phys_bytes = s.total_phys_bytes;
        }
        if let Some(avail) = s.avail_phys_bytes {
            if self.avail_phys_start_bytes.is_none() {
                self.avail_phys_start_bytes = Some(avail);
            }
            self.avail_phys_last_bytes = Some(avail);
            if self.avail_phys_min_bytes.is_none_or(|m| avail < m) {
                self.avail_phys_min_bytes = Some(avail);
                self.avail_phys_min_uptime_s = Some(uptime_s);
            }
        }
        if s.system_commit_bytes.is_some() {
            self.system_commit_bytes = s.system_commit_bytes;
        }
        if s.system_commit_limit_bytes.is_some() {
            self.system_commit_limit_bytes = s.system_commit_limit_bytes;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PagingSample {
    seq: u64,
    uptime_s: f64,
    sys_proc: Option<win32::SystemProcessSample>,
    pmc: Option<ProcessMemorySample>,
}

#[derive(Default)]
struct PagingState {
    hard_faults: MonotonicU32,
    last_sample_seq: u64,
    last_hf_sample_uptime_s: Option<f64>,
    hard_faults_per_s_last: Option<f64>,
    hard_faults_per_s_peak: Option<f64>,
    steady_anchor: Option<(f64, u64)>,
    hard_faults_per_s_steady: Option<f64>,
    last_pmc: Option<ProcessMemorySample>,
    ws_peak_bytes: Option<u64>,
    pws_peak_bytes: Option<u64>,
    commit_peak_bytes: Option<u64>,
}

impl PagingState {
    /// Commit an ordered paging sample, rejecting stale out-of-order commits
    /// (`seq <= last_sample_seq` or backward `uptime_s`) without mutating counters or rates.
    fn commit_sample(&mut self, sample: PagingSample) -> bool {
        if sample.seq != 0 && sample.seq <= self.last_sample_seq {
            return false;
        }
        if self
            .last_hf_sample_uptime_s
            .is_some_and(|prev_t| sample.uptime_s < prev_t)
        {
            return false;
        }
        if sample.seq != 0 {
            self.last_sample_seq = sample.seq;
        }
        self.update(sample.sys_proc, sample.pmc, sample.uptime_s);
        true
    }

    fn update(
        &mut self,
        sys_proc: Option<win32::SystemProcessSample>,
        pmc: Option<ProcessMemorySample>,
        uptime_s: f64,
    ) {
        if let Some(sp) = sys_proc {
            let delta = self.hard_faults.update(sp.hard_fault_count);
            if let Some(prev_t) = self.last_hf_sample_uptime_s {
                let dt = uptime_s - prev_t;
                if dt > 0.05 {
                    let rate = delta as f64 / dt;
                    self.hard_faults_per_s_last = Some(rate);
                    self.hard_faults_per_s_peak =
                        Some(self.hard_faults_per_s_peak.unwrap_or(0.0).max(rate));
                }
            } else {
                self.hard_faults_per_s_last = Some(0.0);
            }
            self.last_hf_sample_uptime_s = Some(uptime_s);

            if uptime_s >= STEADY_PLAY_START_SECS {
                if let Some(total) = self.hard_faults.total_since_start() {
                    match self.steady_anchor {
                        None => {
                            self.steady_anchor = Some((uptime_s, total));
                            self.hard_faults_per_s_steady = Some(0.0);
                        }
                        Some((t0, hf0)) => {
                            let dt = uptime_s - t0;
                            if dt > 0.5 {
                                self.hard_faults_per_s_steady =
                                    Some(total.saturating_sub(hf0) as f64 / dt);
                            }
                        }
                    }
                }
            }
        }

        if let Some(m) = pmc {
            let ws_peak = m.working_set_bytes.max(m.peak_working_set_bytes);
            self.ws_peak_bytes = Some(self.ws_peak_bytes.unwrap_or(0).max(ws_peak));
            if let Some(pws) = m.private_working_set_bytes {
                self.pws_peak_bytes = Some(self.pws_peak_bytes.unwrap_or(0).max(pws));
            }
            self.commit_peak_bytes =
                Some(self.commit_peak_bytes.unwrap_or(0).max(m.private_commit_bytes));
            self.last_pmc = Some(m);
        }
    }
}

#[derive(Default)]
struct DxcacheState {
    mapped_bytes: Option<u64>,
    mapped_peak_bytes: Option<u64>,
    resident_bytes: Option<u64>,
    resident_peak_bytes: Option<u64>,
    region_count: Option<usize>,
    alloc_base_count: Option<usize>,
}

struct SamplerState {
    switches: Switches,
    logs_dir: PathBuf,
    run_identity: RunIdentity,
    started_at: Instant,
    host_ram: HostRamState,
    paging: PagingState,
    ws_watch: WsWatchState,
    known_resident: KnownResidentTracker,
    mem_change_cursor: u64,
    resident_phase: usize,
    has_owner_intervals: bool,
    has_va_partition: bool,
    dxcache: DxcacheState,
    ledger: RamLedger,
    finalized_report: Option<RamReport>,
}

impl SamplerState {
    fn new(switches: Switches, logs_dir: PathBuf) -> Self {
        let mut ws_watch = WsWatchState::new();
        if switches.ws_watch {
            ws_watch.initialized = true;
            ws_watch.available = win32::init_ws_watch();
        }
        Self {
            switches,
            logs_dir,
            run_identity: new_run_identity(),
            started_at: Instant::now(),
            host_ram: HostRamState::default(),
            paging: PagingState::default(),
            ws_watch,
            known_resident: KnownResidentTracker::new(),
            mem_change_cursor: crate::hle::kernelx::memory_changes::now(),
            resident_phase: 0,
            has_owner_intervals: false,
            has_va_partition: false,
            dxcache: DxcacheState::default(),
            ledger: RamLedger::default(),
            finalized_report: None,
        }
    }

    fn uptime_s(&self) -> f64 {
        self.started_at.elapsed().as_secs_f64()
    }

    fn sync_memory_changes(&mut self) {
        let latest = crate::hle::kernelx::memory_changes::now();
        if latest != self.mem_change_cursor {
            let changed = crate::hle::kernelx::memory_changes::after(
                self.mem_change_cursor,
                0,
                usize::MAX,
            );
            self.known_resident.invalidate_ranges(changed.as_deref());
            self.mem_change_cursor = latest;
        }
    }

    fn build_report(&self, reason: &str, merge_etw: bool) -> RamReport {
        let uptime_s = self.uptime_s();
        let now = now_ms();
        let sw = self.switches;

        let host_ram = HostRamReport {
            total_phys_bytes: self.host_ram.total_phys_bytes,
            avail_phys_start_bytes: self.host_ram.avail_phys_start_bytes,
            avail_phys_last_bytes: self.host_ram.avail_phys_last_bytes,
            avail_phys_min_bytes: self.host_ram.avail_phys_min_bytes,
            avail_phys_min_uptime_s: self.host_ram.avail_phys_min_uptime_s,
            system_commit_bytes: self.host_ram.system_commit_bytes,
            system_commit_limit_bytes: self.host_ram.system_commit_limit_bytes,
        };

        let pmc = self.paging.last_pmc;
        let paging = PagingReport {
            hard_faults_total: sw.paging.then(|| self.paging.hard_faults.process_total()).flatten(),
            hard_faults_since_start: sw
                .paging
                .then(|| self.paging.hard_faults.total_since_start())
                .flatten(),
            hard_faults_per_s_last: sw.paging.then_some(self.paging.hard_faults_per_s_last).flatten(),
            hard_faults_per_s_peak: sw.paging.then_some(self.paging.hard_faults_per_s_peak).flatten(),
            hard_faults_per_s_steady_after_60s: sw
                .paging
                .then_some(self.paging.hard_faults_per_s_steady)
                .flatten(),
            working_set_bytes: pmc.map(|m| m.working_set_bytes),
            working_set_peak_bytes: self.paging.ws_peak_bytes,
            private_working_set_bytes: pmc.and_then(|m| m.private_working_set_bytes),
            private_working_set_peak_bytes: self.paging.pws_peak_bytes,
            private_working_set_source: pmc
                .map(|m| m.private_working_set_source)
                .unwrap_or("unavailable")
                .to_string(),
            private_commit_bytes: pmc.map(|m| m.private_commit_bytes),
            private_commit_peak_bytes: self.paging.commit_peak_bytes,
            shared_commit_bytes: pmc.and_then(|m| m.shared_commit_bytes),
            private_minus_ws_proxy_bytes: pmc.map(|m| m.private_minus_ws_proxy_bytes),
            private_minus_ws_proxy_note: PRIVATE_MINUS_WS_PROXY_NOTE.to_string(),
        };

        let ws_active = sw.ws_watch && self.ws_watch.available;
        let total_refault_pages = self.ledger.total_refault_known_resident_pages();
        let total_refault_bpm = ws_active.then(|| {
            if uptime_s > 0.0 {
                ((total_refault_pages as f64) * (win32::PAGE_BYTES as f64)) / (uptime_s / 60.0)
            } else {
                0.0
            }
        });
        let ws_watch_cpu_ms = if ws_active && WS_WATCH_CPU_SAMPLED.load(Ordering::Acquire) {
            Some(WS_WATCH_CPU_US.load(Ordering::Relaxed) as f64 / 1000.0)
        } else {
            None
        };
        let ws_watch = WsWatchReport {
            enabled: sw.ws_watch,
            available: self.ws_watch.available,
            observed_events: ws_active.then_some(self.ws_watch.observed_events),
            lost_events: ws_active.then_some(self.ws_watch.lost_events),
            overflow_polls: ws_active.then_some(self.ws_watch.overflow_polls),
            coverage_ratio: if sw.ws_watch {
                self.ws_watch.coverage_ratio()
            } else {
                None
            },
            total_initial_ws_addition_pages: ws_active
                .then(|| self.ledger.total_initial_ws_addition_pages()),
            total_evicted_refault_known_resident_pages: ws_active.then_some(total_refault_pages),
            evicted_refault_bytes_per_min: total_refault_bpm,
            ws_watch_cpu_ms,
        };

        let to_mb = |b: u64| b as f64 / (1024.0 * 1024.0);
        let sc = &self.ledger.last_subcounts;
        let tracked_heaps = sc.d3d12_tracked_heaps;

        let part = &self.ledger.last_partition;
        let driver_nocache_bytes = part.committed_by_owner[OwnerId::DriverNocacheHeaps as usize];
        let unclassified_other_bytes = part.committed_by_owner[OwnerId::DriverOrHeapOther as usize];
        let total_unclaimed_private_va =
            driver_nocache_bytes.saturating_add(unclassified_other_bytes);
        let driver_or_heap_split = DriverOrHeapSplitReport {
            total_unclaimed_private_va_mb: self
                .has_va_partition
                .then(|| to_mb(total_unclaimed_private_va)),
            driver_nocache_heaps_mb: self.has_va_partition.then(|| to_mb(driver_nocache_bytes)),
            unclassified_other_mb: self.has_va_partition.then(|| to_mb(unclassified_other_bytes)),
            d3d12_tracked_heaps_mb: tracked_heaps.map(|h| to_mb(h.total_bytes())),
            d3d12_heaps_dxgi_net_commit_mb: sc.d3d12_heaps_net_commit_bytes.map(to_mb),
            d3d12_vram_pools_and_arenas_mb: tracked_heaps
                .map(|h| to_mb(h.pools_and_arenas_bytes())),
            d3d12_placed_and_committed_mb: tracked_heaps
                .map(|h| to_mb(h.placed_and_committed_bytes)),
            d3d12_non_local_fallback_mb: tracked_heaps.map(|h| to_mb(h.non_local_fallback_bytes)),
            accounting_note: DRIVER_OR_HEAP_SPLIT_NOTE.to_string(),
        };
        let attribution = if self.has_va_partition {
            AttributionReport {
                va_commit_private_bytes: Some(part.va_commit_private_bytes),
                va_mapped_bytes: Some(part.va_mapped_bytes),
                va_commit_image_bytes: Some(part.va_commit_image_bytes),
                va_commit_other_bytes: Some(part.va_commit_other_bytes),
                va_accounting_note: ledger::VA_ACCOUNTING_NOTE.to_string(),
                other_commit_bytes: Some(unclassified_other_bytes),
                other_commit_pct: part.other_commit_pct(),
                driver_or_heap_split,
                top_other_bases: part
                    .top_other_bases
                    .iter()
                    .map(|b| OtherBaseEntry {
                        alloc_base_hex: format!("{:#x}", b.alloc_base),
                        committed_bytes: b.committed_bytes,
                        regions: b.regions,
                        dominant_protect_hex: format!("{:#x}", b.dominant_protect),
                        ws_sample: b.ws_sample,
                    })
                    .collect(),
            }
        } else {
            AttributionReport {
                va_accounting_note: ledger::VA_ACCOUNTING_NOTE.to_string(),
                driver_or_heap_split,
                ..AttributionReport::default()
            }
        };

        let owners: Vec<OwnerRow> = OwnerId::ALL
            .iter()
            .map(|&owner| {
                let e = &self.ledger.owners[owner as usize];
                OwnerRow {
                    owner: owner.as_str().to_string(),
                    committed_bytes: e.committed_bytes,
                    committed_peak_bytes: e.committed_peak_bytes,
                    resident_bytes: e.resident_bytes,
                    resident_peak_bytes: e.resident_peak_bytes,
                    resident_avg_bytes: e.resident_avg_bytes(),
                    resident_shared_bytes: e.resident_shared_bytes,
                    idle_10s_bytes: e.idle_10s_bytes,
                    idle_60s_bytes: e.idle_60s_bytes,
                    gpu_duplicated_bytes: e.gpu_duplicated_bytes,
                    reclaimable_idle_10s_gpu_dup_bytes: e.reclaimable_idle_10s_gpu_dup_bytes,
                    reclaimable_idle_60s_gpu_dup_bytes: e.reclaimable_idle_60s_gpu_dup_bytes,
                    initial_ws_addition_pages: ws_active.then_some(e.initial_ws_addition_pages),
                    refault_known_resident_pages: ws_active
                        .then_some(e.refault_known_resident_pages),
                    refault_bytes_per_min: if ws_active {
                        e.refault_bytes_per_min(uptime_s)
                    } else {
                        None
                    },
                    reclaimer: e.reclaimer.map(str::to_string),
                    freed_by_ladder_bytes: e.freed_by_ladder_bytes,
                    restore_stalls: e.restore_stalls,
                }
            })
            .collect();

        let idle_s = |last_touch: Option<u64>| {
            last_touch.map(|t| now.saturating_sub(t) as f64 / 1000.0)
        };
        let subcounts = SubcountsReport {
            d3d12_heaps_dxgi_local_bytes: sc.d3d12_heaps_dxgi_local_bytes,
            d3d12_heaps_dxgi_local_budget_bytes: sc.d3d12_heaps_dxgi_local_budget_bytes,
            d3d12_heaps_dxgi_non_local_bytes: sc.d3d12_heaps_dxgi_non_local_bytes,
            d3d12_heaps_dxgi_non_local_budget_bytes: sc.d3d12_heaps_dxgi_non_local_budget_bytes,
            d3d12_heaps_net_commit_bytes: sc.d3d12_heaps_net_commit_bytes,
            d3d12_tracked_heaps_bytes: tracked_heaps.map(D3d12TrackedHeaps::total_bytes),
            d3d12_vram_target_pools_bytes: tracked_heaps.map(|h| h.vram_target_pools_bytes),
            d3d12_vram_arenas_bytes: tracked_heaps.map(|h| h.vram_arenas_bytes),
            d3d12_sparse_pools_bytes: tracked_heaps.map(|h| h.sparse_pools_bytes),
            d3d12_placed_and_committed_bytes: tracked_heaps.map(|h| h.placed_and_committed_bytes),
            d3d12_non_local_fallback_bytes: tracked_heaps.map(|h| h.non_local_fallback_bytes),
            driver_blobs_compute_bytes: sc.driver_blobs_compute_bytes,
            driver_blobs_graphics_bytes: sc.driver_blobs_graphics_bytes,
            driver_blobs_entries: sc.driver_blobs_entries,
            driver_blobs_idle_s: idle_s(sc.driver_blobs_last_touch_ms),
            live_pso_count: sc.live_pso_count,
            live_pso_dxil_bytes: sc.live_pso_dxil_bytes,
            standin_live_shells: sc.standin_live_shells,
            standin_bytes: sc.standin_bytes,
            standin_idle_s: idle_s(sc.standin_last_touch_ms),
            gfx_records_seen: sc.gfx_records_seen,
            gfx_records_bytes: sc.gfx_records_bytes,
            gfx_records_idle_s: idle_s(sc.gfx_records_last_touch_ms),
            xmem_heap_live_bytes: sc.xmem_heap_live_bytes,
            translation_cache_bytes: sc.translation_cache_bytes,
        };

        let dxcache = DxcacheReport {
            enabled: sw.dxcache,
            mapped_bytes: sw.dxcache.then_some(self.dxcache.mapped_bytes).flatten(),
            mapped_peak_bytes: sw.dxcache.then_some(self.dxcache.mapped_peak_bytes).flatten(),
            resident_bytes: sw.dxcache.then_some(self.dxcache.resident_bytes).flatten(),
            resident_peak_bytes: sw
                .dxcache
                .then_some(self.dxcache.resident_peak_bytes)
                .flatten(),
            region_count: sw.dxcache.then_some(self.dxcache.region_count).flatten(),
            alloc_base_count: sw
                .dxcache
                .then_some(self.dxcache.alloc_base_count)
                .flatten(),
        };

        let wsnap = if sw.workers {
            workers::snapshot()
        } else {
            workers::WorkersSnapshot::default()
        };
        let workers_report = WorkersReport {
            enabled: sw.workers,
            total_spawned: wsnap.total_spawned,
            active_count: wsnap.active_count,
            concurrent_peak_count: wsnap.concurrent_peak_count,
            max_single_worker_peak_ws_bytes: sw
                .workers
                .then_some(wsnap.max_single_worker_peak_ws_bytes)
                .flatten(),
            concurrent_peak_ws_bytes: sw
                .workers
                .then_some(wsnap.concurrent_peak_working_set_bytes)
                .flatten(),
            concurrent_peak_private_ws_bytes: sw
                .workers
                .then_some(wsnap.concurrent_peak_private_ws_bytes)
                .flatten(),
            concurrent_peak_commit_bytes: sw
                .workers
                .then_some(wsnap.concurrent_peak_commit_bytes)
                .flatten(),
            sum_of_worker_peaks_ws_bytes: sw
                .workers
                .then_some(wsnap.sum_of_worker_peaks_ws_bytes)
                .flatten(),
            workers: wsnap
                .workers
                .into_iter()
                .map(|w| WorkerEntry {
                    pid: w.pid,
                    kind: w.kind.to_string(),
                    active: w.active,
                    samples: w.samples,
                    peak_working_set_bytes: w.peak_working_set_bytes,
                    peak_private_ws_bytes: w.peak_private_ws_bytes,
                    peak_commit_bytes: w.peak_commit_bytes,
                })
                .collect(),
        };

        let etw_hardfaults = if merge_etw {
            report::load_etw_sidecar(&self.logs_dir, &self.run_identity)
        } else {
            None
        };

        let mut top_owners: Vec<TopOwnerBrief> = owners
            .iter()
            .filter(|o| o.committed_bytes > 0 || o.resident_peak_bytes.unwrap_or(0) > 0)
            .map(|o| TopOwnerBrief {
                owner: o.owner.clone(),
                resident_peak_mb: o.resident_peak_bytes.map(to_mb),
                committed_mb: to_mb(o.committed_bytes),
                refault_known_resident_pages: o.refault_known_resident_pages,
            })
            .collect();
        top_owners.sort_by(|a, b| {
            let ka = a.resident_peak_mb.unwrap_or(a.committed_mb);
            let kb = b.resident_peak_mb.unwrap_or(b.committed_mb);
            kb.total_cmp(&ka)
        });
        top_owners.truncate(5);

        let status = if paging
            .hard_faults_per_s_steady_after_60s
            .is_some_and(|r| r >= 50.0)
            || etw_hardfaults
                .as_ref()
                .and_then(|e| e.steady_after_60s_pagefile_hard_faults)
                .is_some_and(|n| n > 0)
        {
            "paging_detected"
        } else if paging.hard_faults_per_s_steady_after_60s.is_some() {
            "measured"
        } else {
            "partial"
        };

        let verdict = RamVerdict {
            status: status.to_string(),
            hard_faults_steady_per_s: paging.hard_faults_per_s_steady_after_60s,
            hard_faults_peak_per_s: paging.hard_faults_per_s_peak,
            etw_pagefile_hard_faults: etw_hardfaults.as_ref().and_then(|e| e.pagefile_hard_faults),
            etw_file_backed_hard_faults: etw_hardfaults
                .as_ref()
                .and_then(|e| e.file_backed_hard_faults),
            etw_nv_dxcache_hard_faults: etw_hardfaults
                .as_ref()
                .and_then(|e| e.nv_dxcache_hard_faults),
            etw_unresolved_hard_faults: etw_hardfaults
                .as_ref()
                .and_then(|e| e.unresolved_hard_faults),
            evicted_refault_mb_per_min: ws_watch
                .evicted_refault_bytes_per_min
                .map(|b| b / (1024.0 * 1024.0)),
            ws_watch_coverage_ratio: ws_watch.coverage_ratio,
            ws_watch_lost_events: ws_watch.lost_events,
            min_avail_ram_mb: host_ram.avail_phys_min_bytes.map(to_mb),
            peak_ws_mb: paging.working_set_peak_bytes.map(to_mb),
            peak_private_ws_mb: paging.private_working_set_peak_bytes.map(to_mb),
            private_ws_source: paging.private_working_set_source.clone(),
            peak_commit_mb: paging.private_commit_peak_bytes.map(to_mb),
            private_minus_ws_proxy_mb: paging.private_minus_ws_proxy_bytes.map(to_mb),
            private_minus_ws_proxy_note: paging.private_minus_ws_proxy_note.clone(),
            other_commit_pct: attribution.other_commit_pct,
            driver_nocache_heaps_mb: attribution.driver_or_heap_split.driver_nocache_heaps_mb,
            d3d12_tracked_heaps_mb: attribution.driver_or_heap_split.d3d12_tracked_heaps_mb,
            unclassified_other_mb: attribution.driver_or_heap_split.unclassified_other_mb,
            workers_concurrent_peak_ws_mb: workers_report.concurrent_peak_ws_bytes.map(to_mb),
            dxcache_resident_peak_mb: dxcache.resident_peak_bytes.map(to_mb),
            l0_spill_bytes_total_mb: Some(to_mb(l0_spill_bytes_total())),
            l0_fallback_placed_mb: Some(to_mb(l0_fallback_placed_bytes_total())),
            bvh_walk_cache_peak_mb: Some(to_mb(crate::gpu::bvh::walk_cache_peak_bytes())),
            top_owners,
        };

        RamReport {
            version: report::REPORT_VERSION,
            run_id: self.run_identity.run_id.clone(),
            pid: self.run_identity.pid,
            started_at_unix_s: self.run_identity.started_at_unix_s,
            reason: report::sanitize_clean_room_token(reason),
            uptime_s,
            switches: sw,
            host_ram,
            paging,
            ws_watch,
            attribution,
            owners,
            subcounts,
            dxcache,
            workers: workers_report,
            etw_hardfaults,
            verdict,
        }
    }
}

static STATE: OnceLock<Mutex<SamplerState>> = OnceLock::new();
static PAGING_SAMPLE_LOCK: Mutex<()> = Mutex::new(());
static PAGING_SAMPLE_SEQ: AtomicU64 = AtomicU64::new(1);
static SHUTDOWN: AtomicBool = AtomicBool::new(false);
static VERDICT_LOGGED: AtomicBool = AtomicBool::new(false);
static WS_WATCH_DEDICATED: AtomicBool = AtomicBool::new(false);
static WS_WATCH_CPU_US: AtomicU64 = AtomicU64::new(0);
static WS_WATCH_CPU_SAMPLED: AtomicBool = AtomicBool::new(false);

fn try_lock_within<T>(m: &Mutex<T>, timeout: Duration) -> Option<std::sync::MutexGuard<'_, T>> {
    let deadline = Instant::now() + timeout;
    loop {
        match m.try_lock() {
            Ok(g) => return Some(g),
            Err(std::sync::TryLockError::Poisoned(p)) => return Some(p.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(_) => return None,
        }
    }
}

/// Serialize `SystemProcessInformation` / `HardFaultCount` + process memory queries together with
/// a monotonic acquisition sequence and sample-time `uptime_s` so concurrent `run_tick` and
/// `flush_snapshot` / `flush_final` callers cannot commit stale older samples after newer ones.
/// Uses a bounded `try_lock` so shutdown can never block indefinitely if another thread is suspended.
fn capture_paging_sample(started_at: Instant, timeout: Duration) -> Option<PagingSample> {
    let _query_guard = try_lock_within(&PAGING_SAMPLE_LOCK, timeout)?;
    let seq = PAGING_SAMPLE_SEQ.fetch_add(1, Ordering::AcqRel);
    let pid = win32::current_pid();
    let sp = win32::query_system_process_info(pid);
    let pmc = win32::query_current_process_memory(sp.and_then(|s| s.working_set_private_bytes));
    let uptime_s = started_at.elapsed().as_secs_f64();
    Some(PagingSample {
        seq,
        uptime_s,
        sys_proc: sp,
        pmc,
    })
}

fn drain_ws_watch_once(
    state_lock: &Mutex<SamplerState>,
    scratch: &mut WsWatchScratch,
    buf_entries: &mut usize,
) -> (usize, bool) {
    let Some(batch) = win32::poll_ws_changes_reusing(scratch, buf_entries) else {
        return (0, false);
    };
    let observed = batch.events.len();
    let overflow = batch.overflow || batch.lost_events > 0;
    if observed == 0 && !overflow {
        return (0, false);
    }
    let mut g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
    g.ws_watch.buffer_entries = *buf_entries;
    g.sync_memory_changes();
    g.ws_watch.record_batch(&batch);
    for &(page_va, _pc, _tid) in &batch.events {
        let kind = g.known_resident.classify_ws_addition(page_va);
        g.ledger.record_ws_fault(page_va, kind);
    }
    (observed, overflow)
}

/// Execute one sampling cycle with OS queries strictly outside `STATE` lock.
fn run_tick(state_lock: &Mutex<SamplerState>, tick: u64) {
    let (switches, ws_available, mut ws_buf_entries, run_va_initial, started_at) = {
        let g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
        if g.finalized_report.is_some() {
            return;
        }
        (
            g.switches,
            g.ws_watch.available,
            g.ws_watch.buffer_entries,
            !g.has_owner_intervals
                && (g.switches.va_walk
                    || g.switches.resident
                    || g.switches.dxcache
                    || g.switches.ws_watch),
            g.started_at,
        )
    };

    let do_va = run_va_initial
        || ((switches.va_walk || switches.dxcache || switches.resident || switches.ws_watch)
            && tick % VA_WALK_TICKS == 0);
    let do_resident = switches.resident && (tick == 0 || tick % RESIDENT_TICKS == 0);
    let do_paging = switches.paging && (tick == 0 || tick % PAGING_TICKS == 0);
    let do_workers = switches.workers && tick % PAGING_TICKS == 0;

    // 1. Optional VA walk + DXCache classification (outside lock).
    // When `va_walk` and `dxcache` are both OFF, build owner intervals solely from registered
    // ranges without calling `VirtualQuery`.
    // Keep the address map local to this VA + WS pair. Never apply the
    // intervening five-second rotation to stale allocation identities.
    let mut bases = (do_va && do_resident && switches.va_walk)
        .then(base_ws::Collector::default);
    let va_update = if do_va {
        let known = snapshot_known_owner_ranges();
        if switches.va_walk || switches.dxcache {
            let regions = snapshot_va_regions_input();
            let dxcache_match = if switches.dxcache {
                let mapped: Vec<(usize, usize, usize)> = regions
                    .iter()
                    .filter(|r| r.is_commit && r.kind == VaKind::Mapped && r.size > 0)
                    .map(|r| (r.base, r.alloc_base, r.size))
                    .collect();
                win32::classify_mapped_dxcache(&mapped)
            } else {
                win32::DxcacheMappedMatch::default()
            };
            let partition =
                ledger::partition_va_regions(&regions, &known, &dxcache_match.alloc_bases, bases.as_mut());
            Some((partition, dxcache_match, true))
        } else {
            let mut raw_known = Vec::new();
            raw_known.extend_from_slice(&known.uma_committed);
            raw_known.extend_from_slice(&known.sparse_cpu_copy);
            raw_known.extend_from_slice(&known.kernelx_gpu_fallback);
            raw_known.extend_from_slice(&known.kernelx_cpu_plain);
            raw_known.extend_from_slice(&known.kernelx_phys_pool);
            raw_known.extend_from_slice(&known.title_xmem_hook);
            let merged =
                crate::hle::d3d12x::memory_report::va_sweep::merge_intervals(&raw_known);
            let synthetic: Vec<VaRegionInput> = merged
                .into_iter()
                .filter_map(|(s, e)| {
                    (e > s).then_some(VaRegionInput {
                        base: s,
                        alloc_base: s,
                        size: e - s,
                        is_commit: true,
                        kind: VaKind::Private,
                        protect: 0,
                    })
                })
                .collect();
            let partition =
                ledger::partition_va_regions(&synthetic, &known, &std::collections::HashSet::new(), None);
            Some((partition, win32::DxcacheMappedMatch::default(), false))
        }
    } else {
        None
    };

    if let Some((partition, dxcache_match, from_va_walk)) = va_update {
        let mut g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
        if g.finalized_report.is_some() {
            return;
        }
        g.ledger.apply_partition(partition);
        g.has_owner_intervals = true;
        if from_va_walk {
            g.has_va_partition = true;
        }
        if switches.dxcache {
            g.dxcache.mapped_bytes = Some(dxcache_match.committed_bytes);
            g.dxcache.mapped_peak_bytes = Some(
                g.dxcache
                    .mapped_peak_bytes
                    .unwrap_or(0)
                    .max(dxcache_match.committed_bytes),
            );
            g.dxcache.region_count = Some(dxcache_match.region_count);
            g.dxcache.alloc_base_count = Some(dxcache_match.alloc_bases.len());
        }
    }

    // 2. Fallback inline WS-watch poll (skipped when dedicated 20–50 ms `ucl-ram-ws-watch`
    // thread is running; still active for isolated tests or if the dedicated thread failed to spawn).
    if switches.ws_watch && ws_available && !WS_WATCH_DEDICATED.load(Ordering::Acquire) {
        let batch_opt = win32::poll_ws_changes(&mut ws_buf_entries);
        if let Some(batch) = batch_opt {
            let mut g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
            g.ws_watch.buffer_entries = ws_buf_entries;
            g.sync_memory_changes();
            g.ws_watch.record_batch(&batch);
            for &(page_va, _pc, _tid) in &batch.events {
                let kind = g.known_resident.classify_ws_addition(page_va);
                g.ledger.record_ws_fault(page_va, kind);
            }
        }
    }

    // 3. Every 5 s: rotating 1-in-16 QueryWorkingSetEx + optional idle/GPU-dup intersection.
    if do_resident {
        let (owner_ranges, phase, has_part): (Vec<(OwnerId, Vec<(usize, usize)>)>, usize, bool) = {
            let mut g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
            let phase = g.resident_phase;
            g.resident_phase = (g.resident_phase + 1) % WS_SAMPLE_STRIDE;
            let ranges = OwnerId::ALL
                .iter()
                .map(|&o| (o, g.ledger.last_partition.intervals.ranges_for(o)))
                .collect();
            (ranges, phase, g.has_owner_intervals)
        };
        if has_part {
            let mut results: Vec<(OwnerId, win32::WorkingSetSampleResult)> =
                Vec::with_capacity(OwnerId::COUNT);
            for (owner, ranges) in owner_ranges {
                let detail = if owner == OwnerId::DriverOrHeapOther { bases.as_mut() } else { None };
                let sample = win32::query_working_set_ex_ranges(&ranges, phase, WS_SAMPLE_STRIDE, detail);
                results.push((owner, sample));
            }
            let by_base = bases.map(|c| c.finish(tick));
            let idle_inputs = if switches.idle_dup {
                let writes = idle_dup::snapshot_last_writes();
                let gpu_dup = idle_dup::collect_gpu_duplicated_intervals();
                Some((writes, gpu_dup, now_ms()))
            } else {
                None
            };

            let mut g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
            if g.finalized_report.is_some() {
                return;
            }
            g.sync_memory_changes();
            let uptime_ms = u64::try_from(g.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
            if let Some(by_base) = by_base {
                for b in &mut g.ledger.last_partition.top_other_bases {
                    b.ws_sample = by_base.get(&b.alloc_base).copied().map(|mut row| {
                        row.uptime_ms = uptime_ms;
                        row
                    });
                }
            }
            for (owner, sample) in results {
                if !sample.valid_page_vas.is_empty() {
                    g.known_resident.note_resident_pages(&sample.valid_page_vas);
                }
                g.ledger.owners[owner as usize].record_resident(
                    sample.estimated_resident_bytes,
                    sample.estimated_shared_bytes,
                );
                if owner == OwnerId::MappedNvDxcache && switches.dxcache {
                    g.dxcache.resident_bytes = Some(sample.estimated_resident_bytes);
                    g.dxcache.resident_peak_bytes = Some(
                        g.dxcache
                            .resident_peak_bytes
                            .unwrap_or(0)
                            .max(sample.estimated_resident_bytes),
                    );
                }
                if let Some((ref writes, ref gpu_dup, now)) = idle_inputs {
                    let res = idle_dup::compute_owner_idle_dup(
                        owner,
                        true,
                        &sample.block_resident_bytes,
                        writes,
                        gpu_dup,
                        now,
                        uptime_ms,
                    );
                    let entry = &mut g.ledger.owners[owner as usize];
                    entry.idle_10s_bytes = res.idle_10s_bytes;
                    entry.idle_60s_bytes = res.idle_60s_bytes;
                    entry.gpu_duplicated_bytes = res.gpu_duplicated_bytes;
                    entry.reclaimable_idle_10s_gpu_dup_bytes =
                        res.reclaimable_idle_10s_gpu_dup_bytes;
                    entry.reclaimable_idle_60s_gpu_dup_bytes =
                        res.reclaimable_idle_60s_gpu_dup_bytes;
                }
            }
        }
    }

    // 4. Every 1 s: host RAM, process paging/hard faults, workers poll, subcounts, 1 Hz log line.
    if do_workers {
        workers::poll_active();
    }

    if do_paging || tick % PAGING_TICKS == 0 {
        let host_status = win32::query_host_memory_status();
        let _ = update_cached_avail_phys_mb(host_status.avail_phys_bytes, Instant::now());
        let paging_sample = if do_paging {
            capture_paging_sample(started_at, Duration::from_millis(200))
        } else {
            None
        };
        let subcounts = snapshot_subcounts();

        let (report_opt, report_path) = {
            let mut g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
            if g.finalized_report.is_some() {
                (None, None)
            } else {
                let uptime_s = g.uptime_s();
                g.host_ram.update(host_status, uptime_s);
                if let Some(sample) = paging_sample {
                    let _ = g.paging.commit_sample(sample);
                }
                g.ledger.last_subcounts = subcounts;
                let write_now = tick > 0 && tick % PERIODIC_WRITE_TICKS == 0;
                let r = g.build_report("periodic", false);
                let path = write_now.then(|| g.logs_dir.join(report::REPORT_FILE_NAME));
                (Some(r), path)
            }
        };

        if let Some(rep) = report_opt {
            if !SHUTDOWN.load(Ordering::Acquire) {
                crate::xlog_info!("{}", report::format_1hz_line(&rep));
                if let Some(path) = report_path {
                    let _ = report::write_atomic(&path, &rep);
                }
            }
        }
    }
}

/// Start Step 0 RAM telemetry when enabled via `UCL_RAM_TELEMETRY=1` (or any per-item switch).
/// Default OFF: returns immediately with zero threads and zero overhead.
pub fn start(logs_dir: &Path) {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let switches = switches_from_env();
    let any_enabled = switches.any_enabled();
    let _ = ENABLED.set(any_enabled);
    if !any_enabled {
        return;
    }

    let _ = EPOCH.get_or_init(Instant::now);
    if switches.va_walk || switches.resident || switches.ws_watch {
        XMEM_TRACKING_ACTIVE.store(true, Ordering::Release);
    }
    idle_dup::set_active(switches.idle_dup);
    workers::set_active(switches.workers);

    let state = SamplerState::new(switches, logs_dir.to_path_buf());
    let ws_ok = state.ws_watch.available;
    let run_id = state.run_identity.run_id.clone();
    let _ = STATE.set(Mutex::new(state));

    crate::xlog_info!(
        "ram-telemetry: started (run_id={} paging={} resident={} va_walk={} ws_watch={}({}) idle_dup={} workers={} dxcache={})",
        run_id,
        switches.paging as u8,
        switches.resident as u8,
        switches.va_walk as u8,
        switches.ws_watch as u8,
        if !switches.ws_watch {
            "off"
        } else if ws_ok {
            "ok"
        } else {
            "unavailable"
        },
        switches.idle_dup as u8,
        switches.workers as u8,
        switches.dxcache as u8,
    );

    if switches.ws_watch && ws_ok {
        if std::thread::Builder::new()
            .name("ucl-ram-ws-watch".into())
            .spawn(|| {
                let Some(state_lock) = STATE.get() else {
                    return;
                };
                let mut scratch = WsWatchScratch::new();
                let mut buf_entries = win32::DEFAULT_WS_WATCH_ENTRIES;
                let mut sleep_ms = WS_WATCH_ACTIVE_POLL_MS;
                while !SHUTDOWN.load(Ordering::Acquire) {
                    let (observed, overflow) =
                        drain_ws_watch_once(state_lock, &mut scratch, &mut buf_entries);
                    if let Some(cpu_ms) = win32::current_thread_cpu_ms() {
                        let us = if cpu_ms.is_finite() && cpu_ms > 0.0 {
                            (cpu_ms * 1000.0).round() as u64
                        } else {
                            0
                        };
                        WS_WATCH_CPU_US.store(us, Ordering::Relaxed);
                        WS_WATCH_CPU_SAMPLED.store(true, Ordering::Release);
                    }
                    sleep_ms = win32::next_ws_watch_sleep_ms(observed, overflow, sleep_ms);
                    if SHUTDOWN.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(sleep_ms));
                }
            })
            .is_ok()
        {
            WS_WATCH_DEDICATED.store(true, Ordering::Release);
        }
    }

    let _ = std::thread::Builder::new()
        .name("ucl-ram-telemetry".into())
        .spawn(|| {
            let Some(state_lock) = STATE.get() else {
                return;
            };
            let mut tick = 0u64;
            while !SHUTDOWN.load(Ordering::Acquire) {
                run_tick(state_lock, tick);
                tick = tick.saturating_add(1);
                if SHUTDOWN.load(Ordering::Acquire) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(BASE_TICK_MS));
            }
        });
}

/// Flush an explicit `SamplerState` (shared by production `flush_impl` and unit tests).
///
/// Once `final_shutdown == true` freezes `g.finalized_report`, subsequent `flush_final` or
/// `flush_snapshot` calls return the frozen report without re-sampling OS counters, mutating
/// state, or overwriting `ram-report.json` with divergent numbers.
fn flush_state(
    state_lock: &Mutex<SamplerState>,
    reason: &str,
    final_shutdown: bool,
    log_verdict: bool,
) -> Option<RamReport> {
    let (started_at, paging_enabled) = {
        let g = try_lock_within(state_lock, Duration::from_millis(500))?;
        if let Some(ref frozen) = g.finalized_report {
            return Some(frozen.clone());
        }
        (g.started_at, g.switches.paging)
    };

    // Quick host + serialized paging + subcount sample outside `state_lock` so shutdown never
    // blocks on slow walks while keeping `SystemProcessInformation` queries strictly ordered.
    let host_status = win32::query_host_memory_status();
    let _ = update_cached_avail_phys_mb(host_status.avail_phys_bytes, Instant::now());
    let paging_sample = if paging_enabled {
        capture_paging_sample(started_at, Duration::from_millis(100))
    } else {
        None
    };
    let subcounts = snapshot_subcounts();

    let mut g = try_lock_within(state_lock, Duration::from_millis(500))?;
    if let Some(ref frozen) = g.finalized_report {
        return Some(frozen.clone());
    }
    let uptime_s = g.uptime_s();
    g.host_ram.update(host_status, uptime_s);
    if g.switches.paging {
        if let Some(sample) = paging_sample {
            let _ = g.paging.commit_sample(sample);
        }
    }
    g.ledger.last_subcounts = subcounts;
    let out_path = g.logs_dir.join(report::REPORT_FILE_NAME);
    let rep = g.build_report(reason, final_shutdown);
    if final_shutdown {
        g.finalized_report = Some(rep.clone());
    }
    drop(g);

    let _ = report::write_atomic(&out_path, &rep);
    if final_shutdown && log_verdict && !VERDICT_LOGGED.swap(true, Ordering::AcqRel) {
        crate::xlog_info!("{}", report::format_verdict_line(&rep));
    }
    Some(rep)
}

fn flush_impl(reason: &str, final_shutdown: bool) {
    let Some(state_lock) = STATE.get() else {
        return;
    };
    if final_shutdown {
        SHUTDOWN.store(true, Ordering::Release);
    }
    let _ = flush_state(state_lock, reason, final_shutdown, true);
}

/// Write an up-to-date `ram-report.json` snapshot without stopping the background sampler thread
/// (used by intermediate `report::write_final(None)` calls before guest execution starts).
/// Zero cost when telemetry is OFF.
pub fn flush_snapshot(reason: &str) {
    flush_impl(reason, false);
}

/// Flush final `ram-report.json` (merging optional `etw-hardfaults.json` sidecar) and log the
/// `ram-verdict` line. Safe to call multiple times and bounded-lock safe during shutdown/crash.
/// Zero cost when telemetry is OFF.
pub fn flush_final(reason: &str) {
    flush_impl(reason, true);
}

/// Execute one self-contained live sampling tick into an isolated `SamplerState` (used by unit
/// tests to prove a full telemetry tick never initializes UMA).
#[cfg(test)]
pub(crate) fn run_isolated_tick_for_test(logs_dir: &Path) -> RamReport {
    let state = Mutex::new(SamplerState::new(Switches::all_on(), logs_dir.to_path_buf()));
    run_tick(&state, 0);
    let g = state.lock().unwrap();
    g.build_report("test", true)
}

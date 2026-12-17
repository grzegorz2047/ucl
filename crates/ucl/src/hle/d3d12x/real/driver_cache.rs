use crate::gpu::recomp::pso::StaticSampler;
use std::io::Read;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Bumpable cache generation tag mixed into driver-blob file names, graphics file hashes,
/// and in-memory driver-blob keys so warm cache runs can never mismatch static-sampler
/// indices or ABI layout across runs or code changes.
pub const GENERATION: u32 = 1;

/// builds shorter than this are not worth a file (lowered from 50 ms -> 15 ms so repeat
/// 30-48 ms graphics PSOs persist across runs instead of cold-compiling under load)
const KEEP: std::time::Duration = std::time::Duration::from_millis(15);
/// … of a compute pipeline: lowered from 20 ms -> 5 ms (conservative floor avoiding disk churn
/// on trivial 1–4 ms compiles while persisting 5–19 ms compute PSOs that otherwise cold-miss on
/// warm launches and stall under load; overridable via `UCL_PSO_DISK_CACHE_COMPUTE_MIN_MS` or
/// `UCL_PSO_DISK_CACHE_MIN_MS`).
const COMPUTE_KEEP: std::time::Duration = std::time::Duration::from_millis(5);
static HITS: AtomicU64 = AtomicU64::new(0);
static STALE: AtomicU64 = AtomicU64::new(0);
static STORED: AtomicU64 = AtomicU64::new(0);
static KEEP_FIXTURES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Threshold above which a cached-blob PSO creation is classified as slow and logged with
/// memory headroom and supplied-vs-result `GetCachedBlob` hash verification.
const SLOW_BLOB_LOG_THRESHOLD: std::time::Duration = std::time::Duration::from_millis(500);
const MAX_SLOW_BLOB_LOGS: u64 = 32;

static BLOB_BUILD_TOTAL: AtomicU64 = AtomicU64::new(0);
static BLOB_BUILD_UNDER_50MS: AtomicU64 = AtomicU64::new(0);
static BLOB_BUILD_50_TO_500MS: AtomicU64 = AtomicU64::new(0);
static BLOB_BUILD_OVER_500MS: AtomicU64 = AtomicU64::new(0);
static BLOB_SLOW_HASH_SAME: AtomicU64 = AtomicU64::new(0);
static BLOB_SLOW_HASH_DIFF: AtomicU64 = AtomicU64::new(0);
static BLOB_SLOW_HASH_UNREADABLE: AtomicU64 = AtomicU64::new(0);
static BLOB_SLOW_LOGS: AtomicU64 = AtomicU64::new(0);

/// Documented D3D12 HRESULT returned when a cached pipeline blob was produced on a different adapter.
pub const D3D12_ERROR_ADAPTER_NOT_FOUND: crate::util::HRESULT = 0x887E_0001u32 as i32;
/// Documented D3D12 HRESULT returned when a cached pipeline blob was produced by a different driver version.
pub const D3D12_ERROR_DRIVER_VERSION_MISMATCH: crate::util::HRESULT = 0x887E_0002u32 as i32;

/// Host, backend, runtime, adapter, and driver identity that scopes persisted driver binary blobs
/// on disk.
///
/// Portable translated DXIL and PSO recipes remain host-independent; only compiled driver binary
/// blobs on disk carry `DriverCacheScope` so blobs from one adapter, driver version, D3D12
/// runtime/Agility SDK, or Wine/vkd3d stack can never collide with or poison another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DriverCacheScope {
    /// Native Windows D3D12 runtime: `adapter_driver` identifies adapter PCI/subsystem/revision
    /// and UMD driver version; `agility_sdk` distinguishes Agility SDK version vs inbox D3D12.
    WindowsD3d12 {
        adapter_driver: u64,
        agility_sdk: Option<u32>,
    },
    /// Wine / vkd3d-proton runtime: `adapter_driver` identifies DXGI adapter + driver version;
    /// `runtime_id` hashes Wine/vkd3d/Vulkan runtime identity and driver-affecting config.
    WineVkd3d {
        adapter_driver: u64,
        runtime_id: u64,
    },
    /// Host/adapter/driver identity could not be reliably determined; disk blob lookup and
    /// persistence are safely bypassed so unscoped blobs are never imported or written.
    Unknown,
}

const SCOPE_SCHEMA: u32 = 1;

impl DriverCacheScope {
    pub const fn is_known(self) -> bool {
        !matches!(self, Self::Unknown)
    }

    /// Fixed, process-independent FNV-64 digest for this cache scope, or `None` for `Unknown`.
    pub fn digest(self) -> Option<u64> {
        let mut b = [0u8; 24];
        match self {
            Self::WindowsD3d12 { adapter_driver, agility_sdk } => {
                b[0..4].copy_from_slice(&SCOPE_SCHEMA.to_le_bytes());
                b[4..8].copy_from_slice(&1u32.to_le_bytes());
                b[8..16].copy_from_slice(&adapter_driver.to_le_bytes());
                let (has_agility, ver) = match agility_sdk {
                    Some(v) => (1u32, v),
                    None => (0u32, 0u32),
                };
                b[16..20].copy_from_slice(&has_agility.to_le_bytes());
                b[20..24].copy_from_slice(&ver.to_le_bytes());
            }
            Self::WineVkd3d { adapter_driver, runtime_id } => {
                b[0..4].copy_from_slice(&SCOPE_SCHEMA.to_le_bytes());
                b[4..8].copy_from_slice(&2u32.to_le_bytes());
                b[8..16].copy_from_slice(&adapter_driver.to_le_bytes());
                b[16..24].copy_from_slice(&runtime_id.to_le_bytes());
            }
            Self::Unknown => return None,
        }
        Some(crate::gpu::shader::fnv64(&b))
    }

    /// Concise human- and log-readable identifier including backend/runtime kind and digest.
    pub fn describe(self) -> String {
        match self {
            Self::WindowsD3d12 { agility_sdk: Some(v), .. } => {
                format!("win-d3d12(agility={v},digest={:016x})", self.digest().unwrap_or(0))
            }
            Self::WindowsD3d12 { agility_sdk: None, .. } => {
                format!("win-d3d12(inbox,digest={:016x})", self.digest().unwrap_or(0))
            }
            Self::WineVkd3d { .. } => {
                format!("wine-vkd3d(digest={:016x})", self.digest().unwrap_or(0))
            }
            Self::Unknown => "unknown".to_string(),
        }
    }
}

/// Refusal HRESULT buckets for cached driver-blob loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlobRefusalBucket {
    InvalidArg,
    AdapterNotFound,
    DriverVersionMismatch,
    Other,
}

impl BlobRefusalBucket {
    pub const fn from_hr(hr: crate::util::HRESULT) -> Self {
        if hr == crate::util::E_INVALIDARG {
            Self::InvalidArg
        } else if hr == D3D12_ERROR_ADAPTER_NOT_FOUND {
            Self::AdapterNotFound
        } else if hr == D3D12_ERROR_DRIVER_VERSION_MISMATCH {
            Self::DriverVersionMismatch
        } else {
            Self::Other
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidArg => "E_INVALIDARG",
            Self::AdapterNotFound => "D3D12_ERROR_ADAPTER_NOT_FOUND",
            Self::DriverVersionMismatch => "D3D12_ERROR_DRIVER_VERSION_MISMATCH",
            Self::Other => "other",
        }
    }
}

/// Whether a driver-blob outcome occurred on an active demand path or a background
/// prefetch/preload/preparation path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlobOrigin {
    Demand,
    Prefetch,
}

impl BlobOrigin {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Demand => "demand",
            Self::Prefetch => "prefetch",
        }
    }
}

pub(super) fn current_blob_origin() -> BlobOrigin {
    if super::PREPARING.load(Ordering::Relaxed) || super::super::pso_async::build_is_ahead() {
        BlobOrigin::Prefetch
    } else {
        BlobOrigin::Demand
    }
}

struct BlobOutcomeCounters {
    accepted: AtomicU64,
    refused_invalid_arg: AtomicU64,
    refused_adapter_not_found: AtomicU64,
    refused_driver_version_mismatch: AtomicU64,
    refused_other: AtomicU64,
    miss_cold: AtomicU64,
}

impl BlobOutcomeCounters {
    const fn new() -> Self {
        Self {
            accepted: AtomicU64::new(0),
            refused_invalid_arg: AtomicU64::new(0),
            refused_adapter_not_found: AtomicU64::new(0),
            refused_driver_version_mismatch: AtomicU64::new(0),
            refused_other: AtomicU64::new(0),
            miss_cold: AtomicU64::new(0),
        }
    }

    fn record_accepted(&self) {
        self.accepted.fetch_add(1, Ordering::Relaxed);
    }

    fn record_refused(&self, hr: crate::util::HRESULT) {
        match BlobRefusalBucket::from_hr(hr) {
            BlobRefusalBucket::InvalidArg => &self.refused_invalid_arg,
            BlobRefusalBucket::AdapterNotFound => &self.refused_adapter_not_found,
            BlobRefusalBucket::DriverVersionMismatch => &self.refused_driver_version_mismatch,
            BlobRefusalBucket::Other => &self.refused_other,
        }
        .fetch_add(1, Ordering::Relaxed);
    }

    fn record_cold_miss(&self) {
        self.miss_cold.fetch_add(1, Ordering::Relaxed);
    }

    fn snapshot(&self) -> BlobOutcomeSnapshot {
        BlobOutcomeSnapshot {
            accepted: self.accepted.load(Ordering::Relaxed),
            refused_invalid_arg: self.refused_invalid_arg.load(Ordering::Relaxed),
            refused_adapter_not_found: self.refused_adapter_not_found.load(Ordering::Relaxed),
            refused_driver_version_mismatch: self.refused_driver_version_mismatch.load(Ordering::Relaxed),
            refused_other: self.refused_other.load(Ordering::Relaxed),
            miss_cold: self.miss_cold.load(Ordering::Relaxed),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlobOutcomeSnapshot {
    pub accepted: u64,
    pub refused_invalid_arg: u64,
    pub refused_adapter_not_found: u64,
    pub refused_driver_version_mismatch: u64,
    pub refused_other: u64,
    pub miss_cold: u64,
}

impl BlobOutcomeSnapshot {
    pub const fn refused_total(self) -> u64 {
        self.refused_invalid_arg
            + self.refused_adapter_not_found
            + self.refused_driver_version_mismatch
            + self.refused_other
    }

    pub const fn total(self) -> u64 {
        self.accepted + self.refused_total() + self.miss_cold
    }

    pub const fn add(self, other: Self) -> Self {
        Self {
            accepted: self.accepted + other.accepted,
            refused_invalid_arg: self.refused_invalid_arg + other.refused_invalid_arg,
            refused_adapter_not_found: self.refused_adapter_not_found + other.refused_adapter_not_found,
            refused_driver_version_mismatch: self.refused_driver_version_mismatch + other.refused_driver_version_mismatch,
            refused_other: self.refused_other + other.refused_other,
            miss_cold: self.miss_cold + other.miss_cold,
        }
    }
}

pub(crate) struct BlobTelemetry {
    demand: BlobOutcomeCounters,
    prefetch: BlobOutcomeCounters,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlobTelemetrySnapshot {
    pub demand: BlobOutcomeSnapshot,
    pub prefetch: BlobOutcomeSnapshot,
}

impl BlobTelemetry {
    pub(crate) const fn new() -> Self {
        Self {
            demand: BlobOutcomeCounters::new(),
            prefetch: BlobOutcomeCounters::new(),
        }
    }

    fn bucket(&self, origin: BlobOrigin) -> &BlobOutcomeCounters {
        match origin {
            BlobOrigin::Demand => &self.demand,
            BlobOrigin::Prefetch => &self.prefetch,
        }
    }

    pub(crate) fn record_accepted(&self, origin: BlobOrigin) {
        self.bucket(origin).record_accepted();
    }

    pub(crate) fn record_refused(&self, origin: BlobOrigin, hr: crate::util::HRESULT) {
        self.bucket(origin).record_refused(hr);
    }

    pub(crate) fn record_cold_miss(&self, origin: BlobOrigin) {
        self.bucket(origin).record_cold_miss();
    }

    pub(crate) fn snapshot(&self) -> BlobTelemetrySnapshot {
        BlobTelemetrySnapshot {
            demand: self.demand.snapshot(),
            prefetch: self.prefetch.snapshot(),
        }
    }
}

impl BlobTelemetrySnapshot {
    pub const fn combined(self) -> BlobOutcomeSnapshot {
        self.demand.add(self.prefetch)
    }

    pub const fn total_events(self) -> u64 {
        self.combined().total()
    }

    /// Compact summary line (returns `None` when no outcomes have been recorded yet).
    pub fn format_summary(self) -> Option<String> {
        let all = self.combined();
        if all.total() == 0 {
            return None;
        }
        Some(format!(
            "driver-blob outcomes: accepted={} (demand={}, prefetch={}), refused={} [E_INVALIDARG={}, ADAPTER_NOT_FOUND={}, DRIVER_VERSION_MISMATCH={}, other={}] (demand={}, prefetch={}), cold_miss={} (demand={}, prefetch={})",
            all.accepted,
            self.demand.accepted,
            self.prefetch.accepted,
            all.refused_total(),
            all.refused_invalid_arg,
            all.refused_adapter_not_found,
            all.refused_driver_version_mismatch,
            all.refused_other,
            self.demand.refused_total(),
            self.prefetch.refused_total(),
            all.miss_cold,
            self.demand.miss_cold,
            self.prefetch.miss_cold,
        ))
    }
}

static BLOB_TELEMETRY: BlobTelemetry = BlobTelemetry::new();
/// Emit refusal details for the first 16 refusals and every power-of-two count thereafter.
const REFUSAL_LOG_FIRST_BURST: u64 = 16;
static BLOB_REFUSAL_LOGS: AtomicU64 = AtomicU64::new(0);

pub(super) const fn should_log_refusal(n: u64) -> bool {
    n > 0 && (n <= REFUSAL_LOG_FIRST_BURST || n.is_power_of_two())
}

pub(super) fn format_blob_refusal_line(
    n: u64,
    kind: &str,
    key_hash: u64,
    hr: crate::util::HRESULT,
    scope: DriverCacheScope,
    origin: BlobOrigin,
) -> String {
    let bucket = BlobRefusalBucket::from_hr(hr).as_str();
    let scope_desc = scope.describe();
    let origin_str = origin.as_str();
    format!(
        "D3D12.X: driver-blob refused #{n} ({kind}, key={key_hash:016x}, hr={:#010x} [{bucket}], scope={scope_desc}, origin={origin_str})",
        hr as u32,
    )
}

fn log_blob_refusal(
    kind: &str,
    key_hash: u64,
    hr: crate::util::HRESULT,
    scope: DriverCacheScope,
    origin: BlobOrigin,
) {
    let n = BLOB_REFUSAL_LOGS.fetch_add(1, Ordering::Relaxed) + 1;
    if should_log_refusal(n) {
        crate::xlog_warn!("{}", format_blob_refusal_line(n, kind, key_hash, hr, scope, origin));
    }
}

pub(crate) fn record_outcome_accepted(origin: BlobOrigin) {
    BLOB_TELEMETRY.record_accepted(origin);
}

pub(crate) fn record_outcome_refused(
    origin: BlobOrigin,
    hr: crate::util::HRESULT,
    kind: &str,
    key_hash: u64,
    scope: DriverCacheScope,
) {
    BLOB_TELEMETRY.record_refused(origin, hr);
    log_blob_refusal(kind, key_hash, hr, scope, origin);
}

pub(crate) fn record_outcome_cold_miss(origin: BlobOrigin) {
    BLOB_TELEMETRY.record_cold_miss(origin);
}

pub(super) fn blob_outcome_summary_with_total() -> (u64, Option<String>) {
    let snap = BLOB_TELEMETRY.snapshot();
    (snap.total_events(), snap.format_summary())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BlobHashCheck {
    Same { len: usize, hash: u64 },
    Diff { supplied_len: usize, supplied_hash: u64, result_len: usize, result_hash: u64 },
    Unreadable { supplied_len: usize, supplied_hash: u64 },
}

pub(super) fn classify_blob_hash(supplied: &[u8], result: Option<&[u8]>) -> BlobHashCheck {
    let supplied_hash = crate::gpu::shader::fnv64(supplied);
    match result {
        Some(res) => {
            let result_hash = crate::gpu::shader::fnv64(res);
            if res.len() == supplied.len() && result_hash == supplied_hash {
                BlobHashCheck::Same { len: supplied.len(), hash: supplied_hash }
            } else {
                BlobHashCheck::Diff {
                    supplied_len: supplied.len(),
                    supplied_hash,
                    result_len: res.len(),
                    result_hash,
                }
            }
        }
        None => BlobHashCheck::Unreadable { supplied_len: supplied.len(), supplied_hash },
    }
}

/// Record latency bucket for a driver PSO creation that supplied a cached blob, and for the first
/// `MAX_SLOW_BLOB_LOGS` slow loads (`>= 500 ms`), log HRESULT, start-time RAM/commit headroom, and
/// whether `GetCachedBlob` on the created PSO matches the supplied blob's size and FNV-64 hash.
#[allow(clippy::too_many_arguments)]
pub(super) fn note_blob_build(
    kind: &str,
    record: Option<u64>,
    dxil_len: usize,
    hr: crate::util::HRESULT,
    took: std::time::Duration,
    supplied: &[u8],
    mem_start_mb: Option<(u64, u64)>,
    read_result: impl FnOnce() -> Option<Vec<u8>>,
) {
    let total = BLOB_BUILD_TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    if took < std::time::Duration::from_millis(50) {
        BLOB_BUILD_UNDER_50MS.fetch_add(1, Ordering::Relaxed);
    } else if took < SLOW_BLOB_LOG_THRESHOLD {
        BLOB_BUILD_50_TO_500MS.fetch_add(1, Ordering::Relaxed);
    } else {
        BLOB_BUILD_OVER_500MS.fetch_add(1, Ordering::Relaxed);
        let log_n = BLOB_SLOW_LOGS.fetch_add(1, Ordering::Relaxed) + 1;
        if log_n <= MAX_SLOW_BLOB_LOGS {
            let result = (hr >= 0).then(read_result).flatten();
            let check = classify_blob_hash(supplied, result.as_deref());
            let cmp = match check {
                BlobHashCheck::Same { len, hash } => {
                    BLOB_SLOW_HASH_SAME.fetch_add(1, Ordering::Relaxed);
                    format!("supplied={len}B/{hash:016x} result=SAME")
                }
                BlobHashCheck::Diff { supplied_len, supplied_hash, result_len, result_hash } => {
                    BLOB_SLOW_HASH_DIFF.fetch_add(1, Ordering::Relaxed);
                    format!(
                        "supplied={supplied_len}B/{supplied_hash:016x} result={result_len}B/{result_hash:016x} DIFF"
                    )
                }
                BlobHashCheck::Unreadable { supplied_len, supplied_hash } => {
                    BLOB_SLOW_HASH_UNREADABLE.fetch_add(1, Ordering::Relaxed);
                    format!("supplied={supplied_len}B/{supplied_hash:016x} result=unreadable")
                }
            };
            let rec = record.map_or_else(|| "-".to_string(), |r| format!("{r:016x}"));
            let mem = mem_start_mb.map_or_else(
                || "mem_start=unknown".to_string(),
                |(phys, commit)| format!("mem_start(phys={phys}MB, commit={commit}MB)"),
            );
            crate::xlog_info!(
                "D3D12.X: slow cached-blob load #{log_n}: {kind} PSO, {dxil_len} B DXIL, record {rec}, hr={hr:#x}, {} ms, {mem}, {cmp}",
                took.as_millis()
            );
        }
    }
    if total >= 64 && total.is_power_of_two() {
        crate::xlog_info!("D3D12.X: {}", blob_build_summary());
    }
}

pub(super) fn blob_build_summary_with_total() -> (u64, String) {
    let total = BLOB_BUILD_TOTAL.load(Ordering::Relaxed);
    let u50 = BLOB_BUILD_UNDER_50MS.load(Ordering::Relaxed);
    let mid = BLOB_BUILD_50_TO_500MS.load(Ordering::Relaxed);
    let slow = BLOB_BUILD_OVER_500MS.load(Ordering::Relaxed);
    let same = BLOB_SLOW_HASH_SAME.load(Ordering::Relaxed);
    let diff = BLOB_SLOW_HASH_DIFF.load(Ordering::Relaxed);
    let unread = BLOB_SLOW_HASH_UNREADABLE.load(Ordering::Relaxed);
    (
        total,
        format!(
            "cached-blob loads: {total} total (<50ms={u50}, 50-500ms={mid}, >=500ms={slow}; slow hash same={same}, diff={diff}, unread={unread})"
        ),
    )
}

pub(super) fn blob_build_summary() -> String {
    blob_build_summary_with_total().1
}

pub(super) fn keep_fixtures() -> bool {
    KEEP_FIXTURES.load(Ordering::Relaxed)
}

pub(super) fn force_fixture_retention() {
    KEEP_FIXTURES.store(true, Ordering::Relaxed);
}

pub(super) fn counts() -> (u64, u64, u64) {
    (HITS.load(Ordering::Relaxed), STALE.load(Ordering::Relaxed), STORED.load(Ordering::Relaxed))
}

static REFERENCE_BLOBS: AtomicBool = AtomicBool::new(false);
static ACTIVE_KEEPS: Mutex<Option<std::collections::HashSet<PathBuf>>> = Mutex::new(None);
static ACTIVE_KEEP_WRITES: AtomicUsize = AtomicUsize::new(0);
static EXPECTED_WRITES: AtomicUsize = AtomicUsize::new(0);
static FAILED_WRITES: AtomicUsize = AtomicUsize::new(0);
static WRITTEN_BLOBS: Mutex<Option<std::collections::HashMap<PathBuf, u64>>> = Mutex::new(None);

/// Verification summary for all driver-blob disk store attempts in this process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BlobVerifyReport {
    pub expected: usize,
    pub written: usize,
    pub failed_stores: usize,
    pub blobs_ok: usize,
    pub bad: usize,
    pub tmp: usize,
}

impl BlobVerifyReport {
    pub(crate) const fn is_clean(self) -> bool {
        self.failed_stores == 0
            && self.bad == 0
            && self.tmp == 0
            && self.blobs_ok == self.expected
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ForcedWriteFailure {
    SyncData,
    Rename,
}

#[cfg(test)]
thread_local! {
    static TEST_FORCE_WRITE_FAILURE: std::cell::Cell<Option<ForcedWriteFailure>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) struct ForceWriteFailureGuard(Option<ForcedWriteFailure>);

#[cfg(test)]
impl ForceWriteFailureGuard {
    pub(crate) fn set(mode: ForcedWriteFailure) -> Self {
        Self(TEST_FORCE_WRITE_FAILURE.with(|c| c.replace(Some(mode))))
    }
}

#[cfg(test)]
impl Drop for ForceWriteFailureGuard {
    fn drop(&mut self) {
        TEST_FORCE_WRITE_FAILURE.with(|c| c.set(self.0));
    }
}

struct ActiveKeepWriteGuard;

impl ActiveKeepWriteGuard {
    fn enter() -> Self {
        ACTIVE_KEEP_WRITES.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for ActiveKeepWriteGuard {
    fn drop(&mut self) {
        ACTIVE_KEEP_WRITES.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Number of active driver-blob keep/write operations currently in flight (`KeepTurn` or `write`).
pub(crate) fn active_keep_writes() -> usize {
    ACTIVE_KEEP_WRITES.load(Ordering::Acquire)
}

fn parse_sync_writes(drain_secs: Option<&str>, sync_env: Option<&str>) -> bool {
    let drain_on = drain_secs
        .and_then(|v| v.trim().parse::<u64>().ok())
        .is_some_and(|n| n > 0);
    let sync_on = sync_env.is_some_and(|v| {
        let t = v.trim();
        t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
    });
    drain_on || sync_on
}

fn sync_writes_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_sync_writes(
            std::env::var("UCL_WARM_DRAIN_MAX_SECS").ok().as_deref(),
            std::env::var("UCL_PSO_DISK_CACHE_SYNC").ok().as_deref(),
        )
    })
}

fn verify_written_blobs_in(
    driver_dir: &Path,
    entries: &[(PathBuf, u64)],
    expected: usize,
    failed_stores: usize,
    pid: u32,
) -> BlobVerifyReport {
    let written = entries.len();
    let mut blobs_ok = 0usize;
    let mut bad = 0usize;
    for (path, expected_len) in entries {
        match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.is_file() && meta.len() == *expected_len => blobs_ok += 1,
            _ => bad += 1,
        }
    }
    let marker = format!(".tmp{pid}-");
    let mut tmp = 0usize;
    if let Ok(read_dir) = std::fs::read_dir(driver_dir) {
        for entry in read_dir.flatten() {
            let name = entry.file_name();
            if name.to_string_lossy().contains(&marker) {
                tmp += 1;
            }
        }
    }
    BlobVerifyReport {
        expected,
        written,
        failed_stores,
        blobs_ok,
        bad,
        tmp,
    }
}

pub(crate) fn verify_written_blobs_for_dir(driver_dir: &Path) -> BlobVerifyReport {
    let (entries, expected, failed_stores) = {
        let mut guard = WRITTEN_BLOBS.lock().unwrap_or_else(|e| e.into_inner());
        let entries: Vec<(PathBuf, u64)> = guard
            .take()
            .map(|map| map.into_iter().collect())
            .unwrap_or_default();
        let expected = EXPECTED_WRITES.swap(0, Ordering::AcqRel);
        let failed_stores = FAILED_WRITES.swap(0, Ordering::AcqRel);
        (entries, expected, failed_stores)
    };
    verify_written_blobs_in(driver_dir, &entries, expected, failed_stores, std::process::id())
}

/// Verify every driver blob persisted by `KeepTurn::store` in this process (`symlink_metadata` file
/// check + exact byte length), account for failed store attempts (`EXPECTED_WRITES` /
/// `FAILED_WRITES`), and count any leftover `*.tmp{pid}-*` staging files in the driver cache
/// directory.
pub(crate) fn verify_written_blobs() -> BlobVerifyReport {
    let driver_dir = crate::gpu::recomp::dxc::cache_dir().join("driver");
    let report = verify_written_blobs_for_dir(&driver_dir);
    crate::xlog_info!(
        "D3D12.X: warm drain blob verify: expected={} written={} failed_stores={} blobs_ok={}/{} bad={} leftover_tmp={}",
        report.expected,
        report.written,
        report.failed_stores,
        report.blobs_ok,
        report.expected,
        report.bad,
        report.tmp,
    );
    report
}

/// Split pipelines with different root ABIs cannot share a persisted driver blob.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainRoot {
    DirectConstants,
    IndirectCbv,
}

/// AMD's cached-PSO blobs name entries in the driver's own cache instead of containing
/// self-sufficient code. They are not safe to carry across runs unless explicitly enabled.
pub fn note_vendor(vendor: u32) {
    let references = reference_blob_vendor(vendor);
    let was = REFERENCE_BLOBS.fetch_or(references, Ordering::Relaxed);
    if references && !was && !enabled() {
        crate::xlog_info!("D3D12.X: driver-blob disk cache off on AMD (UCL_PSO_DISK_CACHE=1: force on)");
    }
}

fn reference_blob_vendor(vendor: u32) -> bool {
    vendor == 0x1002
}

/// The file of the pipeline made from `dxil` with `flags`.
#[cfg(test)]
pub fn name(dxil: &[u8], flags: i32) -> String {
    name_for(dxil, flags, false)
}

/// The legacy empty-sampler name, using `.chain.pso` for the dispatch-chain root signature.
#[cfg(test)]
pub fn name_for(dxil: &[u8], flags: i32, chained: bool) -> String {
    name_for_root(dxil, flags, chained, &[])
}

/// The cache file for a pipeline whose fixed ABI root-signature layout has these ordered
/// static samplers. Empty samplers retain the existing name and cache compatibility.
pub fn name_for_root(dxil: &[u8], flags: i32, chained: bool, samplers: &[StaticSampler]) -> String {
    name_for_root_node(dxil, flags, chained, samplers, 0)
}

/// Include the linked-adapter node in persisted driver state. Node zero keeps legacy names.
pub fn name_for_root_node(dxil: &[u8], flags: i32, chained: bool, samplers: &[StaticSampler], node_mask: u32) -> String {
    let ext = if chained { "chain.pso" } else { "pso" };
    name_for_root_node_with_ext(dxil, flags, samplers, node_mask, ext)
}

/// The direct split ABI retains `.chain.pso`; the indirect-only CBV ABI has a separate
/// namespace so a driver blob can never be offered with the wrong root signature.
#[allow(dead_code)]
pub fn name_for_chain_root_node(
    dxil: &[u8], flags: i32, root: ChainRoot, samplers: &[StaticSampler], node_mask: u32,
) -> String {
    let ext = match root {
        ChainRoot::DirectConstants => "chain.pso",
        ChainRoot::IndirectCbv => "indirect-chain.pso",
    };
    name_for_root_node_with_ext(dxil, flags, samplers, node_mask, ext)
}

/// Scoped disk cache filename for a compute pipeline with `samplers` at node 0.
/// Returns `None` when `scope` is `DriverCacheScope::Unknown`.
pub fn scoped_name_for_root(
    dxil: &[u8], flags: i32, chained: bool, samplers: &[StaticSampler], scope: DriverCacheScope,
) -> Option<String> {
    scoped_name_for_root_node(dxil, flags, chained, samplers, 0, scope)
}

/// Scoped disk cache filename for a compute pipeline with `samplers` and `node_mask`.
/// Returns `None` when `scope` is `DriverCacheScope::Unknown`.
pub fn scoped_name_for_root_node(
    dxil: &[u8], flags: i32, chained: bool, samplers: &[StaticSampler], node_mask: u32, scope: DriverCacheScope,
) -> Option<String> {
    let digest = scope.digest()?;
    let ext = if chained { "chain.pso" } else { "pso" };
    Some(name_for_root_node_with_ext_and_scope(dxil, flags, samplers, node_mask, ext, Some(digest)))
}

/// Scoped disk cache filename for a split-chain compute pipeline (`DirectConstants` or
/// `IndirectCbv`). Returns `None` when `scope` is `DriverCacheScope::Unknown`.
pub fn scoped_name_for_chain_root_node(
    dxil: &[u8], flags: i32, root: ChainRoot, samplers: &[StaticSampler], node_mask: u32, scope: DriverCacheScope,
) -> Option<String> {
    let digest = scope.digest()?;
    let ext = match root {
        ChainRoot::DirectConstants => "chain.pso",
        ChainRoot::IndirectCbv => "indirect-chain.pso",
    };
    Some(name_for_root_node_with_ext_and_scope(dxil, flags, samplers, node_mask, ext, Some(digest)))
}

fn name_for_root_node_with_ext(
    dxil: &[u8], flags: i32, samplers: &[StaticSampler], node_mask: u32, ext: &str,
) -> String {
    name_for_root_node_with_ext_gen(dxil, flags, samplers, node_mask, ext, GENERATION)
}

pub(crate) fn name_for_root_node_with_ext_gen(
    dxil: &[u8], flags: i32, samplers: &[StaticSampler], node_mask: u32, ext: &str, generation: u32,
) -> String {
    name_for_root_node_with_ext_and_scope_gen(dxil, flags, samplers, node_mask, ext, None, generation)
}

fn name_for_root_node_with_ext_and_scope(
    dxil: &[u8], flags: i32, samplers: &[StaticSampler], node_mask: u32, ext: &str, scope_digest: Option<u64>,
) -> String {
    name_for_root_node_with_ext_and_scope_gen(dxil, flags, samplers, node_mask, ext, scope_digest, GENERATION)
}

fn name_for_root_node_with_ext_and_scope_gen(
    dxil: &[u8], flags: i32, samplers: &[StaticSampler], node_mask: u32, ext: &str,
    scope_digest: Option<u64>, generation: u32,
) -> String {
    let mut base = format!("g{:x}-{:016x}-{:x}-{:x}", generation, crate::gpu::shader::fnv64(dxil), dxil.len(), flags);
    let node_mask = super::canonical_node_mask(node_mask);
    if node_mask != 0 {
        base += &format!("-n{node_mask:x}");
    }
    if !samplers.is_empty() {
        let bytes: Vec<u8> = samplers
            .iter()
            .flat_map(|(words, compare)| words.iter().copied().chain([u32::from(*compare)]))
            .flat_map(u32::to_le_bytes)
            .collect();
        base += &format!("-{:016x}-{:x}", crate::gpu::shader::fnv64(&bytes), samplers.len());
    }
    if let Some(digest) = scope_digest {
        base += &format!("-s{digest:016x}");
    }
    format!("{base}.{ext}")
}

/// The file of a translated graphics pipeline keyed by its full state + shader digest
/// and current driver-blob `GENERATION`.
pub fn graphics_name(hash: u64, bytes: usize) -> String {
    graphics_name_for_gen(hash, bytes, GENERATION)
}

pub(crate) fn graphics_name_for_gen(hash: u64, bytes: usize, generation: u32) -> String {
    format!("gfx-g{generation:x}-{hash:016x}-{bytes:x}.pso")
}

fn env_setting() -> Option<bool> {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| configured(std::env::var("UCL_PSO_DISK_CACHE").ok().as_deref()))
}

fn configured(value: Option<&str>) -> Option<bool> {
    value.map(|v| v.trim() != "0")
}

fn enabled_with(setting: Option<bool>, reference_blobs: bool) -> bool {
    setting.unwrap_or(!reference_blobs)
}

pub(crate) fn enabled() -> bool {
    enabled_with(env_setting(), REFERENCE_BLOBS.load(Ordering::Relaxed))
}

#[cfg(test)]
pub fn path(dxil: &[u8], flags: i32, scope: DriverCacheScope) -> Option<PathBuf> {
    path_for(dxil, flags, false, scope)
}

#[cfg(test)]
pub fn path_for(dxil: &[u8], flags: i32, chained: bool, scope: DriverCacheScope) -> Option<PathBuf> {
    path_for_root(dxil, flags, chained, &[], scope)
}

fn manifest_key_of_name(name: &str) -> u64 {
    crate::gpu::shader::fnv64(name.as_bytes())
}

fn manifest_key_of_path(p: &Path) -> u64 {
    p.file_name().map_or(0, |n| crate::gpu::shader::fnv64(n.to_string_lossy().as_bytes()))
}

fn manifest_refusal_reason(hr: crate::util::HRESULT) -> super::super::pso_manifest::BuildMissReason {
    use super::super::pso_manifest::BuildMissReason;
    match BlobRefusalBucket::from_hr(hr) {
        BlobRefusalBucket::InvalidArg => BuildMissReason::RefusedInvalidArg,
        BlobRefusalBucket::AdapterNotFound => BuildMissReason::RefusedAdapter,
        BlobRefusalBucket::DriverVersionMismatch => BuildMissReason::RefusedVersion,
        BlobRefusalBucket::Other => BuildMissReason::RefusedOther,
    }
}

fn note_manifest_disk_path(name: Option<&str>, scope: DriverCacheScope) {
    use super::super::pso_manifest::{self, BuildMissReason};
    if !pso_manifest::enabled() {
        return;
    }
    let key = name.map(manifest_key_of_name);
    let unavailable = if !enabled() {
        Some(BuildMissReason::DiskDisabled)
    } else if !scope.is_known() {
        Some(BuildMissReason::ScopeUnknown)
    } else {
        None
    };
    pso_manifest::note_disk_key(key, unavailable);
}

pub fn path_for_root(
    dxil: &[u8], flags: i32, chained: bool, samplers: &[StaticSampler], scope: DriverCacheScope,
) -> Option<PathBuf> {
    if !enabled() {
        note_manifest_disk_path(
            scoped_name_for_root(dxil, flags, chained, samplers, scope).as_deref(),
            scope,
        );
        return None;
    }
    let Some(name) = scoped_name_for_root(dxil, flags, chained, samplers, scope) else {
        note_manifest_disk_path(None, scope);
        return None;
    };
    note_manifest_disk_path(Some(&name), scope);
    Some(crate::gpu::recomp::dxc::cache_dir().join("driver").join(name))
}

pub fn path_for_root_node(
    dxil: &[u8], flags: i32, chained: bool, samplers: &[StaticSampler], node_mask: u32, scope: DriverCacheScope,
) -> Option<PathBuf> {
    if !enabled() {
        note_manifest_disk_path(
            scoped_name_for_root_node(dxil, flags, chained, samplers, node_mask, scope).as_deref(),
            scope,
        );
        return None;
    }
    let Some(name) = scoped_name_for_root_node(dxil, flags, chained, samplers, node_mask, scope) else {
        note_manifest_disk_path(None, scope);
        return None;
    };
    note_manifest_disk_path(Some(&name), scope);
    Some(crate::gpu::recomp::dxc::cache_dir().join("driver").join(name))
}

pub fn path_for_chain_root_node(
    dxil: &[u8], flags: i32, root: ChainRoot, samplers: &[StaticSampler], node_mask: u32, scope: DriverCacheScope,
) -> Option<PathBuf> {
    if !enabled() {
        note_manifest_disk_path(
            scoped_name_for_chain_root_node(dxil, flags, root, samplers, node_mask, scope).as_deref(),
            scope,
        );
        return None;
    }
    let Some(name) = scoped_name_for_chain_root_node(dxil, flags, root, samplers, node_mask, scope) else {
        note_manifest_disk_path(None, scope);
        return None;
    };
    note_manifest_disk_path(Some(&name), scope);
    Some(crate::gpu::recomp::dxc::cache_dir().join("driver").join(name))
}

/// Scoped graphics disk path for `(key, scope, windows)`. Returns `None` when the disk cache is
/// disabled or `scope` is `DriverCacheScope::Unknown`.
pub fn graphics_path_for_scope(key: (u64, usize), scope: DriverCacheScope, windows: u32) -> Option<PathBuf> {
    if !enabled() {
        let name = graphics_file_hash_for_scope(key, scope, windows).map(|h| graphics_name(h, key.1));
        note_manifest_disk_path(name.as_deref(), scope);
        return None;
    }
    let Some(hash) = graphics_file_hash_for_scope(key, scope, windows) else {
        note_manifest_disk_path(None, scope);
        return None;
    };
    let name = graphics_name(hash, key.1);
    note_manifest_disk_path(Some(&name), scope);
    Some(crate::gpu::recomp::dxc::cache_dir().join("driver").join(name))
}

/// Scoped graphics disk path when `scoped_hash` already incorporates `scope.digest()` (two-pass
/// mesh streams). Returns `None` when the disk cache is disabled or `scope` is `Unknown`.
pub fn graphics_path_with_scope_digest(scoped_hash: u64, bytes: usize, scope: DriverCacheScope) -> Option<PathBuf> {
    let name = scope.is_known().then(|| graphics_name(scoped_hash, bytes));
    if !enabled() || !scope.is_known() {
        note_manifest_disk_path(name.as_deref(), scope);
        return None;
    }
    let name = name.unwrap();
    note_manifest_disk_path(Some(&name), scope);
    Some(crate::gpu::recomp::dxc::cache_dir().join("driver").join(name))
}

/// The layout of `graphics_file_hash`'s input: a change names every graphics file anew.
const GRAPHICS_FILE_SCHEMA: u32 = 2;

/// The hash a translated graphics pipeline's file is named after: its key in memory
/// (`graphics_blob_key`: the description's state, the DXIL of each stage, the static samplers)
/// with the adapter and driver it is made on (`driver_identity`) and the memory windows of its
/// root signature (`pso::mem_windows`), which the description does not hold. A file named
/// after the description alone was the blob of whichever adapter wrote it last.
pub fn graphics_file_hash(key: (u64, usize), driver: u64, windows: u32) -> u64 {
    graphics_file_hash_for_gen(key, driver, windows, GENERATION)
}

pub(crate) fn graphics_file_hash_for_gen(key: (u64, usize), driver: u64, windows: u32, generation: u32) -> u64 {
    let mut b = Vec::with_capacity(36);
    b.extend_from_slice(&GRAPHICS_FILE_SCHEMA.to_le_bytes());
    b.extend_from_slice(&generation.to_le_bytes());
    b.extend_from_slice(&key.0.to_le_bytes());
    b.extend_from_slice(&(key.1 as u64).to_le_bytes());
    b.extend_from_slice(&driver.to_le_bytes());
    b.extend_from_slice(&windows.to_le_bytes());
    crate::gpu::shader::fnv64(&b)
}

/// Scoped graphics file hash incorporating full `DriverCacheScope` (host backend, runtime/Agility
/// SDK or Wine/vkd3d stack, adapter, and UMD driver version). Returns `None` for `Unknown`.
pub fn graphics_file_hash_for_scope(key: (u64, usize), scope: DriverCacheScope, windows: u32) -> Option<u64> {
    let scope_digest = scope.digest()?;
    Some(graphics_file_hash(key, scope_digest, windows))
}

/// Builds shorter than this keep no file (`KEEP`; `UCL_PSO_DISK_CACHE_MIN_MS` to choose).
pub(super) fn keep_threshold() -> std::time::Duration {
    static MIN: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| keep_threshold_of(std::env::var("UCL_PSO_DISK_CACHE_MIN_MS").ok().as_deref(), KEEP))
}

/// Compute builds shorter than this keep no file (`COMPUTE_KEEP` = 5 ms).
/// `UCL_PSO_DISK_CACHE_COMPUTE_MIN_MS` overrides compute alone; otherwise falls back to
/// `UCL_PSO_DISK_CACHE_MIN_MS`, then `COMPUTE_KEEP`.
pub(super) fn compute_keep_threshold() -> std::time::Duration {
    static MIN: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        compute_keep_threshold_of(
            std::env::var("UCL_PSO_DISK_CACHE_COMPUTE_MIN_MS").ok().as_deref(),
            std::env::var("UCL_PSO_DISK_CACHE_MIN_MS").ok().as_deref(),
            COMPUTE_KEEP,
        )
    })
}

fn compute_keep_threshold_of(
    compute_override: Option<&str>,
    shared_override: Option<&str>,
    default: std::time::Duration,
) -> std::time::Duration {
    compute_override
        .and_then(|v| v.trim().parse().ok())
        .or_else(|| shared_override.and_then(|v| v.trim().parse().ok()))
        .map_or(default, std::time::Duration::from_millis)
}

/// A threshold in milliseconds from the environment (unset or not a number: `default`).
fn keep_threshold_of(v: Option<&str>, default: std::time::Duration) -> std::time::Duration {
    v.and_then(|v| v.trim().parse().ok()).map_or(default, std::time::Duration::from_millis)
}

/// Bytes read from one exact cache-file generation. Keeping its handle open lets a later
/// refusal dispose that file object without touching a replacement at the same pathname.
pub struct LoadedBlob {
    bytes: Arc<Vec<u8>>,
    /// `None` when the blob was readable but the cache entry could not be opened for deletion.
    file: Option<std::fs::File>,
}

impl LoadedBlob {
    #[cfg(test)]
    fn bytes(&self) -> &[u8] { &self.bytes }
    pub fn shared(&self) -> Arc<Vec<u8>> { self.bytes.clone() }

    /// Remove the exact file object that supplied these bytes. If that operation is not
    /// available, leave the stale entry rather than remove a pathname that may name another
    /// process's newer replacement.
    pub fn invalidate(self) -> bool {
        use windows_sys::Win32::Storage::FileSystem::{
            FileStandardInfo, GetFileInformationByHandleEx, SetFileInformationByHandle,
            FILE_STANDARD_INFO,
        };
        let Some(file) = self.file else { return false };
        let handle = file.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        if set_disposition_with(|class, info, size| unsafe {
            SetFileInformationByHandle(handle, class, info, size) != 0
        }) {
            return true;
        }
        let mut info = FILE_STANDARD_INFO::default();
        unsafe {
            GetFileInformationByHandleEx(
                handle, FileStandardInfo, (&mut info as *mut FILE_STANDARD_INFO).cast(),
                std::mem::size_of_val(&info) as u32,
            ) != 0 && info.DeletePending
        }
    }
}

/// Prefer immediate POSIX unlinking, but filesystems which do not implement the extended
/// disposition class can still mark this exact open file object for deletion on close.
fn set_disposition_with(mut set: impl FnMut(i32, *const std::ffi::c_void, u32) -> bool) -> bool {
    use windows_sys::Win32::Storage::FileSystem::{
        FileDispositionInfo, FileDispositionInfoEx,
        FILE_DISPOSITION_FLAG_DELETE, FILE_DISPOSITION_FLAG_POSIX_SEMANTICS,
        FILE_DISPOSITION_INFO, FILE_DISPOSITION_INFO_EX,
    };
    let ex = FILE_DISPOSITION_INFO_EX { Flags: FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS };
    if set(FileDispositionInfoEx, (&ex as *const FILE_DISPOSITION_INFO_EX).cast(), std::mem::size_of_val(&ex) as u32) {
        return true;
    }
    let basic = FILE_DISPOSITION_INFO { DeleteFile: true };
    set(FileDispositionInfo, (&basic as *const FILE_DISPOSITION_INFO).cast(), std::mem::size_of_val(&basic) as u32)
}

/// Cheap read-only check for a non-empty persisted driver blob (metadata only, no file read).
pub fn has_blob(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn load_with_reason(p: &Path) -> Result<LoadedBlob, super::super::pso_manifest::BuildMissReason> {
    use super::super::pso_manifest::BuildMissReason;
    use windows_sys::Win32::Foundation::GENERIC_READ;
    use windows_sys::Win32::Storage::FileSystem::{
        DELETE, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };
    let open = |access| {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        std::fs::OpenOptions::new()
            .read(true)
            .access_mode(access)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(p)
    };
    let (mut file, invalidatable) = match open(GENERIC_READ | DELETE) {
        Ok(f) => (f, true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Err(BuildMissReason::Absent),
        Err(_) => match open(GENERIC_READ) {
            Ok(f) => (f, false),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Err(BuildMissReason::Absent),
            Err(_) => return Err(BuildMissReason::IoErr),
        },
    };
    let mut bytes = Vec::new();
    {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        if file.read_to_end(&mut bytes).is_err() {
            return Err(BuildMissReason::IoErr);
        }
    }
    if bytes.is_empty() {
        Err(BuildMissReason::Empty)
    } else {
        Ok(LoadedBlob { bytes: Arc::new(bytes), file: invalidatable.then_some(file) })
    }
}

#[cfg(test)]
pub fn load(p: &Path) -> Option<LoadedBlob> {
    load_with_reason(p).ok()
}

/// Read a persisted driver blob only when `scope` is known; `DriverCacheScope::Unknown`
/// always bypasses disk blob import cleanly.
pub fn load_scoped(p: &Path, scope: DriverCacheScope) -> Option<LoadedBlob> {
    use super::super::pso_manifest::{self, BuildMissReason};
    let trace = pso_manifest::enabled();
    if !scope.is_known() {
        if trace {
            pso_manifest::note_disk_lookup(manifest_key_of_path(p), Err(BuildMissReason::ScopeUnknown));
        }
        return None;
    }
    match load_with_reason(p) {
        Ok(blob) => {
            if trace {
                pso_manifest::note_disk_lookup(manifest_key_of_path(p), Ok(()));
            }
            Some(blob)
        }
        Err(reason) => {
            if trace {
                pso_manifest::note_disk_lookup(manifest_key_of_path(p), Err(reason));
            }
            None
        }
    }
}

fn note_hit() {
    let n = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: {n} pipelines made from the driver's blob of an earlier run (kept on disk)");
    }
}

fn note_stale(loaded: Option<LoadedBlob>) {
    if let Some(loaded) = loaded {
        let _ = loaded.invalidate();
    }
    if STALE.fetch_add(1, Ordering::Relaxed) == 0 {
        crate::xlog_info!("D3D12.X: a driver blob kept on disk was refused (another driver or adapter?) – such pipelines are compiled again");
    }
}

/// A pipeline was made from a kept disk blob (`hr >= 0`), or the driver refused that exact
/// blob (`hr < 0`): drop the stale entry and attribute the outcome + refusal HRESULT bucket.
pub(super) fn note_result(
    hr: crate::util::HRESULT,
    loaded: Option<LoadedBlob>,
    origin: BlobOrigin,
    kind: &str,
    key_hash: u64,
    scope: DriverCacheScope,
) {
    if hr >= 0 {
        BLOB_TELEMETRY.record_accepted(origin);
        note_hit();
    } else {
        super::super::pso_manifest::note_blob_refused(manifest_refusal_reason(hr), true);
        BLOB_TELEMETRY.record_refused(origin, hr);
        log_blob_refusal(kind, key_hash, hr, scope, origin);
        note_stale(loaded);
    }
}

/// Record a driver refusal HRESULT when the blob itself was not classified as stale/evicted
/// (for example `E_OUTOFMEMORY` or `E_FAIL` on a cached pipeline stream).
pub(super) fn note_refusal_only(
    hr: crate::util::HRESULT,
    origin: BlobOrigin,
    kind: &str,
    key_hash: u64,
    scope: DriverCacheScope,
) {
    super::super::pso_manifest::note_blob_refused(manifest_refusal_reason(hr), true);
    BLOB_TELEMETRY.record_refused(origin, hr);
    log_blob_refusal(kind, key_hash, hr, scope, origin);
}

/// Record a disk-cache miss that fell through to a cold driver compile.
pub(super) fn note_cold_miss(origin: BlobOrigin) {
    BLOB_TELEMETRY.record_cold_miss(origin);
}

/// A pipeline was made from a kept blob (`ok`), or the driver refused that exact blob: dropped.
#[cfg(test)]
pub fn note(ok: bool, loaded: Option<LoadedBlob>) {
    if ok {
        note_hit();
    } else {
        note_stale(loaded);
    }
}

fn create_staging_file(p: &Path) -> std::io::Result<(PathBuf, std::fs::File)> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    create_staging_file_with(p, &NEXT)
}

fn create_staging_file_with(p: &Path, next: &AtomicU64) -> std::io::Result<(PathBuf, std::fs::File)> {
    loop {
        let tmp = p.with_extension(format!("tmp{}-{}", std::process::id(), next.fetch_add(1, Ordering::Relaxed)));
        let opened = {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)
        };
        match opened {
            Ok(file) => return Ok((tmp, file)),
            // A prior process with this PID may have left a file behind. It is not ours.
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
fn sync_staging_file(file: &std::fs::File) -> bool {
    if TEST_FORCE_WRITE_FAILURE.with(std::cell::Cell::get) == Some(ForcedWriteFailure::SyncData) {
        return false;
    }
    !sync_writes_enabled() || file.sync_data().is_ok()
}

#[cfg(not(test))]
fn sync_staging_file(file: &std::fs::File) -> bool {
    !sync_writes_enabled() || file.sync_data().is_ok()
}

#[cfg(test)]
fn rename_staging_file(tmp: &Path, target: &Path) -> bool {
    if TEST_FORCE_WRITE_FAILURE.with(std::cell::Cell::get) == Some(ForcedWriteFailure::Rename) {
        return false;
    }
    std::fs::rename(tmp, target).is_ok()
}

#[cfg(not(test))]
fn rename_staging_file(tmp: &Path, target: &Path) -> bool {
    std::fs::rename(tmp, target).is_ok()
}

/// `bytes` to `p`, under another name first: a run that is cut short leaves no half file.
pub fn write(p: &Path, bytes: &[u8]) -> bool {
    use std::io::Write;
    if bytes.is_empty() {
        return false;
    }
    let _active = ActiveKeepWriteGuard::enter();
    if let Some(dir) = p.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let Ok((tmp, mut file)) = create_staging_file(p) else { return false };
    let written = {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        file.write_all(bytes).is_ok()
            && file.flush().is_ok()
            && sync_staging_file(&file)
    };
    drop(file);
    let ok = written && {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        rename_staging_file(&tmp, p)
    };
    if !ok {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        let _ = std::fs::remove_file(&tmp);
    }
    ok
}

/// A build that took `took` keeps its blob when `min` or longer (`keep_threshold`,
/// `compute_keep_threshold`; tests can ask for every one).
pub(super) fn worth_keeping(took: std::time::Duration, min: std::time::Duration) -> bool {
    took >= min || keep_fixtures()
}

/// Exclusive publication turn for one pathname within this process. Different in-memory
/// identities can share a disk key (notably compute root-signature pointers), so reserve the
/// pathname before capturing bytes as well as reserving the in-memory key. A build shorter
/// than `min` gets no turn (`keep_threshold`, `compute_keep_threshold`; zero for a
/// preparation worker).
pub(super) struct KeepTurn {
    path: PathBuf,
    took: std::time::Duration,
    accounted: bool,
    _active: ActiveKeepWriteGuard,
}

impl KeepTurn {
    pub(super) fn new(p: &Path, took: std::time::Duration, min: std::time::Duration) -> Option<Self> {
        if !worth_keeping(took, min) {
            return None;
        }
        let mut active = ACTIVE_KEEPS.lock().unwrap();
        active.get_or_insert_with(std::collections::HashSet::new).insert(p.to_owned()).then(|| {
            super::super::pso_async::note_storing_blob();
            Self {
                path: p.to_owned(),
                took,
                accounted: false,
                _active: ActiveKeepWriteGuard::enter(),
            }
        })
    }

    pub(super) fn record_capture_failed(&mut self) {
        if self.accounted {
            return;
        }
        self.accounted = true;
        EXPECTED_WRITES.fetch_add(1, Ordering::AcqRel);
        let fails = FAILED_WRITES.fetch_add(1, Ordering::AcqRel) + 1;
        if fails <= 8 || fails.is_power_of_two() {
            crate::xlog_warn!(
                "D3D12.X: driver blob capture failed (None/empty, {fails} store failures total): {}",
                self.path.display()
            );
        }
    }

    pub(super) fn store(&mut self, blob: &[u8]) -> bool {
        super::super::pso_async::note_storing_blob();
        self.accounted = true;
        EXPECTED_WRITES.fetch_add(1, Ordering::AcqRel);
        if write(&self.path, blob) {
            {
                let mut guard = WRITTEN_BLOBS.lock().unwrap_or_else(|e| e.into_inner());
                let replaced_existing = guard
                    .get_or_insert_with(std::collections::HashMap::new)
                    .insert(self.path.clone(), blob.len() as u64)
                    .is_some();
                if replaced_existing {
                    EXPECTED_WRITES.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let n = STORED.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                crate::xlog_info!("D3D12.X: {n} driver blobs kept on disk for the next run (this one: {} ms, {} KB)", self.took.as_millis(), blob.len() >> 10);
            }
            true
        } else {
            let fails = FAILED_WRITES.fetch_add(1, Ordering::AcqRel) + 1;
            if fails <= 8 || fails.is_power_of_two() {
                crate::xlog_warn!(
                    "D3D12.X: driver blob store failed ({fails} total): {}",
                    self.path.display()
                );
            }
            false
        }
    }
}

impl Drop for KeepTurn {
    fn drop(&mut self) {
        if !self.accounted {
            self.record_capture_failed();
        }
        if let Some(active) = ACTIVE_KEEPS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            active.remove(&self.path);
        }
    }
}

/// Keep `blob`, of a compute build that took `took`, for the next run.
#[cfg(test)]
pub fn keep(p: &Path, blob: &[u8], took: std::time::Duration) -> bool {
    if let Some(mut turn) = KeepTurn::new(p, took, compute_keep_threshold()) {
        turn.store(blob)
    } else {
        false
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod warm_drain_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    #[test]
    fn sync_writes_parser_and_written_blob_verifier() {
        assert!(!parse_sync_writes(None, None));
        assert!(!parse_sync_writes(Some("0"), Some("0")));
        assert!(parse_sync_writes(Some("30"), None));
        assert!(parse_sync_writes(None, Some("1")));
        assert!(parse_sync_writes(Some("0"), Some("true")));

        let before = active_keep_writes();
        {
            let _g = ActiveKeepWriteGuard::enter();
            assert_eq!(active_keep_writes(), before + 1);
        }
        assert_eq!(active_keep_writes(), before);

        let dir = std::env::temp_dir().join(format!(
            "ucl-warm-blob-verify-{}-{}",
            std::process::id(),
            super::super::super::pso_async::timeline_now_us()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let ok_path = dir.join("ok.pso");
        let bad_len_path = dir.join("bad_len.pso");
        let missing_path = dir.join("missing.pso");
        let tmp_own = dir.join(format!("aborted.tmp{}-0", 7777u32));
        let tmp_other = dir.join("aborted.tmp8888-0");
        assert!(write(&ok_path, b"abcdef"));
        assert!(write(&bad_len_path, b"abc"));
        let _ = std::fs::write(&tmp_own, b"half");
        let _ = std::fs::write(&tmp_other, b"other");

        let entries = vec![
            (ok_path.clone(), 6),
            (bad_len_path.clone(), 10),
            (missing_path.clone(), 4),
        ];
        let report = verify_written_blobs_in(&dir, &entries, 3, 0, 7777);
        assert_eq!(
            report,
            BlobVerifyReport {
                expected: 3,
                written: 3,
                failed_stores: 0,
                blobs_ok: 1,
                bad: 2,
                tmp: 1,
            }
        );
        assert!(!report.is_clean());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn forced_blob_write_failure_is_counted_and_marks_warm_drain_failed() {
        const CHILD: &str = "UCL_TEST_FORCED_BLOB_WRITE_FAIL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::d3d12x::real::driver_cache::warm_drain_tests::forced_blob_write_failure_is_counted_and_marks_warm_drain_failed",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("UCL_PSO_DISK_CACHE_SYNC", "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child test failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }

        let dir = std::env::temp_dir().join(format!(
            "ucl-warm-drain-fail-{}-{}",
            std::process::id(),
            super::super::super::pso_async::timeline_now_us(),
        ));
        let _ = std::fs::create_dir_all(&dir);

        // 1) Inject forced `sync_data` failure through real `KeepTurn::store` -> `write`.
        let p_sync = dir.join("fail_sync.pso");
        {
            let _fail = ForceWriteFailureGuard::set(ForcedWriteFailure::SyncData);
            let mut turn = KeepTurn::new(&p_sync, std::time::Duration::from_secs(1), std::time::Duration::ZERO)
                .expect("KeepTurn must be acquired");
            assert!(!turn.store(b"compiled-driver-blob"), "forced sync_data failure must return false");
        }
        assert!(!p_sync.exists(), "failed store must not leave a target blob");

        let report = verify_written_blobs_for_dir(&dir);
        assert_eq!(report.expected, 1);
        assert_eq!(report.failed_stores, 1);
        assert_eq!(report.written, 0);
        assert_eq!(report.blobs_ok, 0);
        assert_eq!(report.bad, 0);
        assert_eq!(report.tmp, 0);
        assert!(!report.is_clean());

        let status = super::super::super::pso_async::classify_warm_drain_status(false, 0, 0, report);
        assert_eq!(
            status,
            super::super::super::pso_async::WarmDrainStatus::Failed,
            "forced write failure must evaluate warm-drain status to FAILED, not COMPLETE"
        );
        let marker = super::super::super::pso_async::format_warm_drain_marker(status, 12, report, 0, 0);
        assert!(
            marker.starts_with("D3D12.X: warm drain FAILED (")
                && marker.contains("expected=1, written=0, failed_stores=1, blobs_ok=0/1, bad=0, tmp=0, unfinished=0, tickets=0"),
            "unexpected FAILED marker: {marker}"
        );

        // 2) Also verify forced `rename` failure yields identical accounting and FAILED status.
        let p_rename = dir.join("fail_rename.pso");
        {
            let _fail = ForceWriteFailureGuard::set(ForcedWriteFailure::Rename);
            let mut turn = KeepTurn::new(&p_rename, std::time::Duration::from_secs(1), std::time::Duration::ZERO)
                .expect("KeepTurn must be acquired");
            assert!(!turn.store(b"compiled-driver-blob-2"), "forced rename failure must return false");
        }
        assert!(!p_rename.exists(), "failed rename must not leave a target blob");

        let report_rename = verify_written_blobs_for_dir(&dir);
        assert_eq!(report_rename.expected, 1);
        assert_eq!(report_rename.failed_stores, 1);
        assert_eq!(report_rename.written, 0);
        assert_eq!(report_rename.blobs_ok, 0);
        assert_eq!(report_rename.tmp, 0, "failed rename must clean up staging tmp file");
        let status_rename = super::super::super::pso_async::classify_warm_drain_status(false, 0, 0, report_rename);
        assert_eq!(status_rename, super::super::super::pso_async::WarmDrainStatus::Failed);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_blob_capture_none_and_empty_with_disk_turn_marks_warm_drain_failed() {
        const CHILD: &str = "UCL_TEST_CAPTURE_FAIL_DISK_TURN_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::d3d12x::real::driver_cache::warm_drain_tests::failed_blob_capture_none_and_empty_with_disk_turn_marks_warm_drain_failed",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child test failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }

        let dir = std::env::temp_dir().join(format!(
            "ucl-warm-drain-capture-fail-{}-{}",
            std::process::id(),
            super::super::super::pso_async::timeline_now_us(),
        ));
        let _ = std::fs::create_dir_all(&dir);
        let cache = super::super::driver_blobs::DriverBlobs::new();

        // 1) `GetCachedBlob` returns `None` while holding a disk `KeepTurn`.
        let p_none = dir.join("capture_none.pso");
        let kept_none = super::super::driver_blobs::keep_driver_blob_at(
            &cache,
            1 << 20,
            1u64,
            64 << 10,
            Some(&p_none),
            std::time::Duration::from_secs(1),
            std::time::Duration::ZERO,
            || None,
        );
        assert!(kept_none.is_none());
        assert!(!p_none.exists());
        let report_none = verify_written_blobs_for_dir(&dir);
        assert_eq!(report_none.expected, 1);
        assert_eq!(report_none.failed_stores, 1);
        assert_eq!(report_none.written, 0);
        assert_eq!(report_none.blobs_ok, 0);
        assert!(!report_none.is_clean());
        assert_eq!(
            super::super::super::pso_async::classify_warm_drain_status(false, 0, 0, report_none),
            super::super::super::pso_async::WarmDrainStatus::Failed,
            "None capture with a disk turn must evaluate to FAILED, not COMPLETE"
        );

        // 2) `GetCachedBlob` returns an empty slice (`Vec::new()`) while holding a disk `KeepTurn`.
        let p_empty = dir.join("capture_empty.pso");
        let kept_empty = super::super::driver_blobs::keep_driver_blob_at(
            &cache,
            1 << 20,
            2u64,
            64 << 10,
            Some(&p_empty),
            std::time::Duration::from_secs(1),
            std::time::Duration::ZERO,
            || Some(Vec::new()),
        );
        assert!(kept_empty.is_none());
        assert!(!p_empty.exists());
        let report_empty = verify_written_blobs_for_dir(&dir);
        assert_eq!(report_empty.expected, 1);
        assert_eq!(report_empty.failed_stores, 1);
        assert_eq!(report_empty.written, 0);
        assert_eq!(report_empty.blobs_ok, 0);
        assert!(!report_empty.is_clean());
        assert_eq!(
            super::super::super::pso_async::classify_warm_drain_status(false, 0, 0, report_empty),
            super::super::super::pso_async::WarmDrainStatus::Failed,
            "empty capture with a disk turn must evaluate to FAILED, not COMPLETE"
        );

        // 3) RAM-only captures without a disk turn (`disk = None`) must NOT count as disk store failures.
        assert!(super::super::driver_blobs::keep_driver_blob_at(
            &cache,
            1 << 20,
            3u64,
            64 << 10,
            None,
            std::time::Duration::from_secs(1),
            std::time::Duration::ZERO,
            || None,
        ).is_none());
        assert!(super::super::driver_blobs::keep_driver_blob_at(
            &cache,
            1 << 20,
            4u64,
            64 << 10,
            None,
            std::time::Duration::from_secs(1),
            std::time::Duration::ZERO,
            || Some(Vec::new()),
        ).is_none());
        let report_ram_only = verify_written_blobs_for_dir(&dir);
        assert_eq!(report_ram_only.expected, 0);
        assert_eq!(report_ram_only.failed_stores, 0);
        assert_eq!(report_ram_only.written, 0);
        assert!(report_ram_only.is_clean());
        assert_eq!(
            super::super::super::pso_async::classify_warm_drain_status(false, 0, 0, report_ram_only),
            super::super::super::pso_async::WarmDrainStatus::Complete
        );

        // 4) Dropping an unaccounted `KeepTurn` (e.g. unwind during capture) still accounts once
        //    and releases `ACTIVE_KEEPS` so a retry can acquire and store cleanly.
        let p_drop = dir.join("capture_drop.pso");
        {
            let turn = KeepTurn::new(&p_drop, std::time::Duration::from_secs(1), std::time::Duration::ZERO)
                .expect("KeepTurn must be acquired");
            drop(turn);
        }
        let report_drop = verify_written_blobs_for_dir(&dir);
        assert_eq!(report_drop.expected, 1);
        assert_eq!(report_drop.failed_stores, 1);
        assert_eq!(report_drop.written, 0);
        assert_eq!(
            super::super::super::pso_async::classify_warm_drain_status(false, 0, 0, report_drop),
            super::super::super::pso_async::WarmDrainStatus::Failed
        );
        {
            let mut retry = KeepTurn::new(&p_drop, std::time::Duration::from_secs(1), std::time::Duration::ZERO)
                .expect("dropped KeepTurn must release ACTIVE_KEEPS");
            assert!(retry.store(b"recovered-blob"));
        }
        let report_retry = verify_written_blobs_for_dir(&dir);
        assert_eq!(report_retry.expected, 1);
        assert_eq!(report_retry.failed_stores, 0);
        assert_eq!(report_retry.written, 1);
        assert_eq!(report_retry.blobs_ok, 1);
        assert!(report_retry.is_clean());

        let _ = std::fs::remove_dir_all(&dir);
    }
}

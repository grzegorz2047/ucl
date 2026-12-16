//! Serializable `ram-report.json` schema, atomic writer, optional `etw-hardfaults.json` sidecar
//! merger, privacy sanitizer, 1 Hz log formatter, and end-of-run `ram-verdict` line formatter.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use super::Switches;

pub(crate) const REPORT_VERSION: u32 = 1;
pub(crate) const REPORT_FILE_NAME: &str = "ram-report.json";
pub(crate) const ETW_SIDECAR_FILE_NAME: &str = "etw-hardfaults.json";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct HostRamReport {
    pub total_phys_bytes: Option<u64>,
    pub avail_phys_start_bytes: Option<u64>,
    pub avail_phys_last_bytes: Option<u64>,
    pub avail_phys_min_bytes: Option<u64>,
    pub avail_phys_min_uptime_s: Option<f64>,
    pub system_commit_bytes: Option<u64>,
    pub system_commit_limit_bytes: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct PagingReport {
    pub hard_faults_total: Option<u64>,
    pub hard_faults_since_start: Option<u64>,
    pub hard_faults_per_s_last: Option<f64>,
    pub hard_faults_per_s_peak: Option<f64>,
    pub hard_faults_per_s_steady_after_60s: Option<f64>,
    pub working_set_bytes: Option<u64>,
    pub working_set_peak_bytes: Option<u64>,
    pub private_working_set_bytes: Option<u64>,
    pub private_working_set_peak_bytes: Option<u64>,
    pub private_working_set_source: String,
    pub private_commit_bytes: Option<u64>,
    pub private_commit_peak_bytes: Option<u64>,
    pub shared_commit_bytes: Option<u64>,
    pub private_minus_ws_proxy_bytes: Option<u64>,
    pub private_minus_ws_proxy_note: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct WsWatchReport {
    pub enabled: bool,
    pub available: bool,
    pub observed_events: Option<u64>,
    pub lost_events: Option<u64>,
    pub overflow_polls: Option<u64>,
    pub coverage_ratio: Option<f64>,
    pub total_initial_ws_addition_pages: Option<u64>,
    pub total_evicted_refault_known_resident_pages: Option<u64>,
    pub evicted_refault_bytes_per_min: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct OtherBaseEntry {
    pub alloc_base_hex: String,
    pub committed_bytes: u64,
    pub regions: u32,
    pub dominant_protect_hex: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct AttributionReport {
    pub va_commit_private_bytes: Option<u64>,
    pub va_commit_mapped_bytes: Option<u64>,
    pub va_commit_image_bytes: Option<u64>,
    pub va_commit_other_bytes: Option<u64>,
    pub other_commit_bytes: Option<u64>,
    pub other_commit_pct: Option<f64>,
    pub top_other_bases: Vec<OtherBaseEntry>,
}

/// One row of the `ram-report.json` owner table matching the Step 0 plan schema:
/// `owner | resident peak | resident avg | idle >=10 s | GPU-duplicated | re-faults | reclaimer? | freed by ladder | restore stalls`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct OwnerRow {
    pub owner: String,
    pub committed_bytes: u64,
    pub committed_peak_bytes: u64,
    pub resident_bytes: Option<u64>,
    pub resident_peak_bytes: Option<u64>,
    pub resident_avg_bytes: Option<u64>,
    pub resident_shared_bytes: Option<u64>,
    pub idle_10s_bytes: Option<u64>,
    pub idle_60s_bytes: Option<u64>,
    pub gpu_duplicated_bytes: Option<u64>,
    pub reclaimable_idle_10s_gpu_dup_bytes: Option<u64>,
    pub reclaimable_idle_60s_gpu_dup_bytes: Option<u64>,
    pub initial_ws_addition_pages: Option<u64>,
    pub refault_known_resident_pages: Option<u64>,
    pub refault_bytes_per_min: Option<f64>,
    pub reclaimer: Option<String>,
    pub freed_by_ladder_bytes: u64,
    pub restore_stalls: u64,
}

/// Non-additive subcounts tracked separately from disjoint physical-backing owners.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct SubcountsReport {
    pub d3d12_heaps_dxgi_local_bytes: Option<u64>,
    pub d3d12_heaps_dxgi_local_budget_bytes: Option<u64>,
    pub d3d12_heaps_dxgi_non_local_bytes: Option<u64>,
    pub d3d12_heaps_dxgi_non_local_budget_bytes: Option<u64>,
    pub d3d12_heaps_net_commit_bytes: Option<u64>,
    pub driver_blobs_compute_bytes: u64,
    pub driver_blobs_graphics_bytes: u64,
    pub driver_blobs_entries: usize,
    pub driver_blobs_idle_s: Option<f64>,
    pub live_pso_count: usize,
    pub live_pso_dxil_bytes: u64,
    pub standin_live_shells: usize,
    pub standin_bytes: u64,
    pub standin_idle_s: Option<f64>,
    pub gfx_records_seen: usize,
    pub gfx_records_bytes: u64,
    pub gfx_records_idle_s: Option<f64>,
    pub xmem_heap_live_bytes: u64,
    pub translation_cache_bytes: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DxcacheReport {
    pub enabled: bool,
    pub mapped_bytes: Option<u64>,
    pub mapped_peak_bytes: Option<u64>,
    pub resident_bytes: Option<u64>,
    pub resident_peak_bytes: Option<u64>,
    pub region_count: Option<usize>,
    pub alloc_base_count: Option<usize>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WorkerEntry {
    pub pid: u32,
    pub kind: String,
    pub active: bool,
    pub samples: u64,
    pub peak_working_set_bytes: u64,
    pub peak_private_ws_bytes: Option<u64>,
    pub peak_commit_bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WorkersReport {
    pub enabled: bool,
    pub total_spawned: usize,
    pub active_count: usize,
    pub concurrent_peak_count: usize,
    pub max_single_worker_peak_ws_bytes: Option<u64>,
    pub concurrent_peak_ws_bytes: Option<u64>,
    pub concurrent_peak_private_ws_bytes: Option<u64>,
    pub concurrent_peak_commit_bytes: Option<u64>,
    pub sum_of_worker_peaks_ws_bytes: Option<u64>,
    pub workers: Vec<WorkerEntry>,
}

/// Optional out-of-process ETW hard-fault validation sidecar (`etw-hardfaults.json`).
/// Unknown/unrun fields serialize as `null`; raw paths are never accepted or persisted.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct EtwHardFaultsSidecar {
    pub status: String,
    #[serde(default)]
    pub root_pid: Option<u32>,
    #[serde(default)]
    pub tracked_pids_count: Option<usize>,
    #[serde(default)]
    pub duration_s: Option<f64>,
    #[serde(default)]
    pub total_hard_faults: Option<u64>,
    #[serde(default)]
    pub pagefile_hard_faults: Option<u64>,
    #[serde(default)]
    pub file_backed_hard_faults: Option<u64>,
    #[serde(default)]
    pub nv_dxcache_hard_faults: Option<u64>,
    #[serde(default)]
    pub unresolved_hard_faults: Option<u64>,
    #[serde(default)]
    pub steady_after_60s_pagefile_hard_faults: Option<u64>,
    #[serde(default)]
    pub steady_after_60s_file_backed_hard_faults: Option<u64>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct TopOwnerBrief {
    pub owner: String,
    pub resident_peak_mb: Option<f64>,
    pub committed_mb: f64,
    pub refault_known_resident_pages: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct RamVerdict {
    pub status: String,
    pub hard_faults_steady_per_s: Option<f64>,
    pub hard_faults_peak_per_s: Option<f64>,
    pub etw_pagefile_hard_faults: Option<u64>,
    pub etw_file_backed_hard_faults: Option<u64>,
    pub etw_nv_dxcache_hard_faults: Option<u64>,
    pub etw_unresolved_hard_faults: Option<u64>,
    pub evicted_refault_mb_per_min: Option<f64>,
    pub ws_watch_coverage_ratio: Option<f64>,
    pub ws_watch_lost_events: Option<u64>,
    pub min_avail_ram_mb: Option<f64>,
    pub peak_ws_mb: Option<f64>,
    pub peak_private_ws_mb: Option<f64>,
    pub private_ws_source: String,
    pub peak_commit_mb: Option<f64>,
    pub private_minus_ws_proxy_mb: Option<f64>,
    pub private_minus_ws_proxy_note: String,
    pub other_commit_pct: Option<f64>,
    pub workers_concurrent_peak_ws_mb: Option<f64>,
    pub dxcache_resident_peak_mb: Option<f64>,
    pub top_owners: Vec<TopOwnerBrief>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct RamReport {
    pub version: u32,
    pub reason: String,
    pub uptime_s: f64,
    pub switches: Switches,
    pub host_ram: HostRamReport,
    pub paging: PagingReport,
    pub ws_watch: WsWatchReport,
    pub attribution: AttributionReport,
    pub owners: Vec<OwnerRow>,
    pub subcounts: SubcountsReport,
    pub dxcache: DxcacheReport,
    pub workers: WorkersReport,
    pub etw_hardfaults: Option<EtwHardFaultsSidecar>,
    pub verdict: RamVerdict,
}

/// Sanitize an untrusted status/note string so no file paths, drive letters, user paths, or
/// executable names can ever leak into `ram-report.json` or logs.
pub(crate) fn sanitize_clean_room_token(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "unknown".to_string();
    }
    let lower = trimmed.to_ascii_lowercase();
    if trimmed.contains('\\')
        || trimmed.contains('/')
        || trimmed.contains(':')
        || lower.contains(".exe")
        || lower.contains(".dll")
        || lower.contains("users")
        || lower.contains("appdata")
        || lower.contains("dxcache\\")
    {
        return "redacted".to_string();
    }
    let filtered: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ' '))
        .take(64)
        .collect();
    if filtered.is_empty() {
        "unknown".to_string()
    } else {
        filtered
    }
}

/// Load and privacy-sanitize optional `<logs_dir>/etw-hardfaults.json` if present.
pub(crate) fn load_etw_sidecar(logs_dir: &Path) -> Option<EtwHardFaultsSidecar> {
    let path = logs_dir.join(ETW_SIDECAR_FILE_NAME);
    let text = std::fs::read_to_string(path).ok()?;
    let mut parsed: EtwHardFaultsSidecar = serde_json::from_str(&text).ok()?;
    parsed.status = sanitize_clean_room_token(&parsed.status);
    parsed.note = parsed.note.as_deref().map(sanitize_clean_room_token);
    Some(parsed)
}

/// Atomically serialize `report` to `path` (`<path>.tmp.<pid>.<seq>` -> rename with Windows
/// replace fallback).
pub(crate) fn write_atomic(path: &Path, report: &RamReport) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(REPORT_FILE_NAME);
    let tmp_name = format!("{file_name}.tmp.{pid}.{seq}");
    let tmp = path.with_file_name(tmp_name);
    let mut text = serde_json::to_string_pretty(report)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    text.push('\n');
    std::fs::write(&tmp, text)?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(path);
        if let Err(err2) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err2.kind().eq(&std::io::ErrorKind::NotFound).then_some(err).unwrap_or(err2));
        }
    }
    Ok(())
}

fn fmt_opt_mb(bytes: Option<u64>) -> String {
    match bytes {
        Some(b) => format!("{:.1}MB", b as f64 / (1024.0 * 1024.0)),
        None => "null".to_string(),
    }
}

fn fmt_opt_f64(val: Option<f64>, digits: usize) -> String {
    match val {
        Some(v) if v.is_finite() => format!("{v:.digits$}"),
        _ => "null".to_string(),
    }
}

fn fmt_opt_u64(val: Option<u64>) -> String {
    match val {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

/// Compact 1 Hz log line summarizing live RAM telemetry.
pub(crate) fn format_1hz_line(report: &RamReport) -> String {
    let p = &report.paging;
    let h = &report.host_ram;
    let w = &report.ws_watch;
    let refault_mb_min = w
        .evicted_refault_bytes_per_min
        .map(|b| b / (1024.0 * 1024.0));
    let cov_pct = w.coverage_ratio.map(|c| c * 100.0);
    format!(
        "ram-telemetry: t={:.1}s ws={} pws={}({}) commit={} proxy={}({}) hf={}/s(steady={}/s) avail={}(min={}) other={}% refault={}MB/m(cov={}%,lost={}) dxcache={} workers={}",
        report.uptime_s,
        fmt_opt_mb(p.working_set_bytes),
        fmt_opt_mb(p.private_working_set_bytes),
        p.private_working_set_source,
        fmt_opt_mb(p.private_commit_bytes),
        fmt_opt_mb(p.private_minus_ws_proxy_bytes),
        p.private_minus_ws_proxy_note,
        fmt_opt_f64(p.hard_faults_per_s_last, 1),
        fmt_opt_f64(p.hard_faults_per_s_steady_after_60s, 1),
        fmt_opt_mb(h.avail_phys_last_bytes),
        fmt_opt_mb(h.avail_phys_min_bytes),
        fmt_opt_f64(report.attribution.other_commit_pct, 1),
        fmt_opt_f64(refault_mb_min, 1),
        fmt_opt_f64(cov_pct, 1),
        fmt_opt_u64(w.lost_events),
        fmt_opt_mb(report.dxcache.resident_bytes.or(report.dxcache.mapped_bytes)),
        fmt_opt_mb(report.workers.concurrent_peak_ws_bytes),
    )
}

/// Single-line end-of-run `ram-verdict` summary for `ucl.log` and benchmark end-line ingestion.
pub(crate) fn format_verdict_line(report: &RamReport) -> String {
    let v = &report.verdict;
    let cov_pct = v.ws_watch_coverage_ratio.map(|c| c * 100.0);
    let top: Vec<String> = v
        .top_owners
        .iter()
        .take(3)
        .map(|o| {
            format!(
                "{}:res={}MB/com={:.0}MB",
                o.owner,
                fmt_opt_f64(o.resident_peak_mb, 0),
                o.committed_mb
            )
        })
        .collect();
    format!(
        "ram-verdict: status={} uptime={:.1}s hf_steady={}/s hf_peak={}/s etw_pf={} etw_file={} etw_dxcache={} refault={}MB/m(cov={}%,lost={}) peak_ws={}MB peak_pws={}MB({}) peak_commit={}MB proxy={}MB({}) min_avail={}MB other={}% workers_peak={}MB dxcache_peak={}MB top=[{}]",
        v.status,
        report.uptime_s,
        fmt_opt_f64(v.hard_faults_steady_per_s, 2),
        fmt_opt_f64(v.hard_faults_peak_per_s, 1),
        fmt_opt_u64(v.etw_pagefile_hard_faults),
        fmt_opt_u64(v.etw_file_backed_hard_faults),
        fmt_opt_u64(v.etw_nv_dxcache_hard_faults),
        fmt_opt_f64(v.evicted_refault_mb_per_min, 1),
        fmt_opt_f64(cov_pct, 1),
        fmt_opt_u64(v.ws_watch_lost_events),
        fmt_opt_f64(v.peak_ws_mb, 0),
        fmt_opt_f64(v.peak_private_ws_mb, 0),
        v.private_ws_source,
        fmt_opt_f64(v.peak_commit_mb, 0),
        fmt_opt_f64(v.private_minus_ws_proxy_mb, 0),
        v.private_minus_ws_proxy_note,
        fmt_opt_f64(v.min_avail_ram_mb, 0),
        fmt_opt_f64(v.other_commit_pct, 1),
        fmt_opt_f64(v.workers_concurrent_peak_ws_mb, 0),
        fmt_opt_f64(v.dxcache_resident_peak_mb, 0),
        top.join(","),
    )
}

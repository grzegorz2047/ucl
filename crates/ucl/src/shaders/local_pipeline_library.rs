//! Local native `ID3D12PipelineLibrary` consolidation and runtime activation.
//!
//! Packaged corpora use [`super::warm_library`]. For ordinary local PC runs (`UCL_PREPARE=1`
//! with `used-pipelines*.txt` + `used-graphics-pipelines*.bin` + `%LOCALAPPDATA%\ucl\dxil\driver\`),
//! opting in via `UCL_LOCAL_PIPELINE_LIBRARY=1` packs already-cached warm PSOs into native
//! `local-compute.plib` and `local-graphics.plib` files via `ID3D12PipelineLibrary::StorePipeline`
//! (never raw byte concatenation), validated by `local-pipeline-library-v1.json` and bounded by
//! `UCL_LOCAL_PIPELINE_LIBRARY_MB` (default 1024 MiB).

use super::pipeline_library::{self, FinishStats, NativeLibrary};
use super::{
    buildable, gfx_records, on_worker_stack, pipeline_key, recomp, shader, shaders_by_key,
    warm_blobs, warm_replay, xbox, ComputeConsolidateCounts, GraphicsHistoryRecord, Input,
    LaunchPreparation, Pipelines,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

pub(super) const RECEIPT_VERSION: u32 = 1;
pub(super) const RECEIPT_FILE: &str = "local-pipeline-library-v1.json";
pub(super) const COMPUTE_FILE: &str = "local-compute.plib";
pub(super) const GRAPHICS_FILE: &str = "local-graphics.plib";

pub(super) const DEFAULT_MAX_MB: u64 = 1024;
const MAX_CAP_MB: u64 = 4096;

pub(super) fn parse_enabled(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
    )
}

/// Opt-in switch (`UCL_LOCAL_PIPELINE_LIBRARY`, default `0`).
pub(super) fn enabled() -> bool {
    parse_enabled(std::env::var("UCL_LOCAL_PIPELINE_LIBRARY").ok().as_deref())
}

pub(super) fn parse_max_bytes(val: Option<&str>) -> u64 {
    let mb = val
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(DEFAULT_MAX_MB)
        .min(MAX_CAP_MB);
    mb << 20
}

/// Maximum total serialized `.plib` bytes loaded into RAM (`UCL_LOCAL_PIPELINE_LIBRARY_MB`,
/// default 1024 MiB). `0` disables loading/publishing cleanly.
pub(super) fn max_library_bytes() -> u64 {
    parse_max_bytes(std::env::var("UCL_LOCAL_PIPELINE_LIBRARY_MB").ok().as_deref())
}

pub(super) fn configured_windows() -> u32 {
    recomp::pso::windows_for(crate::gpu::uma::configured_runtime_windows() as u32)
}

pub(super) fn library_dir() -> PathBuf {
    let folder = if crate::hle::d3d12x::pso_async::profile_is_series_s() {
        "pipeline-library-lockhart"
    } else {
        "pipeline-library"
    };
    if let Some(boot) = crate::state::boot() {
        boot.cache_dir().join(folder)
    } else {
        recomp::dxc::cache_dir().join(folder)
    }
}

pub(super) fn compute_budget_bytes(max_bytes: u64, has_graphics: bool) -> u64 {
    if has_graphics && max_bytes >= (32 << 20) {
        (max_bytes / 3).saturating_mul(2)
    } else {
        max_bytes
    }
}

pub(super) fn soft_budget_limit(budget_bytes: u64) -> u64 {
    let headroom = (budget_bytes / 16).min(8 << 20);
    budget_bytes.saturating_sub(headroom)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct LocalCompatibility {
    pub(super) layout: u64,
    pub(super) translation: u64,
    pub(super) settings: u64,
    pub(super) windows: u32,
    pub(super) driver: u64,
}

impl LocalCompatibility {
    pub(super) fn current(driver: u64, windows: u32) -> Self {
        Self {
            layout: u64::from_str_radix(env!("UCL_PIPELINE_LAYOUT_ID"), 16)
                .expect("pipeline layout id"),
            translation: recomp::pso::translation_cache_identity(),
            settings: super::warm_settings_key(),
            windows,
            driver,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct LocalComponent {
    pub(super) bytes: u64,
    pub(super) count: usize,
    pub(super) hash: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct LocalReceipt {
    pub(super) version: u32,
    pub(super) compatibility: LocalCompatibility,
    pub(super) compute: Option<LocalComponent>,
    pub(super) graphics: Option<LocalComponent>,
    #[serde(default)]
    pub(super) source_fingerprint: Option<u64>,
    // Older receipts can still take the whole-library fast path.
    #[serde(default)]
    compute_source: Option<u64>,
    #[serde(default)]
    graphics_source: Option<u64>,
}

pub(super) fn compatibility_changes(
    saved: &LocalCompatibility,
    expected: &LocalCompatibility,
) -> Vec<String> {
    let mut changed = Vec::new();
    if saved.driver != expected.driver {
        changed.push(format!("driver {:016x}->{:016x}", saved.driver, expected.driver));
    }
    if saved.layout != expected.layout {
        changed.push(format!("layout {:016x}->{:016x}", saved.layout, expected.layout));
    }
    if saved.translation != expected.translation {
        changed.push(format!(
            "translation {:016x}->{:016x}",
            saved.translation, expected.translation
        ));
    }
    if saved.settings != expected.settings {
        changed.push(format!("settings {:016x}->{:016x}", saved.settings, expected.settings));
    }
    if saved.windows != expected.windows {
        changed.push(format!("windows {}->{}", saved.windows, expected.windows));
    }
    changed
}

pub(super) fn write_receipt_atomic(dir: &Path, receipt: &LocalReceipt) -> Result<(), String> {
    let path = dir.join(RECEIPT_FILE);
    let encoded = warm_replay::receipt_bytes(receipt)
        .ok_or_else(|| "encoding local pipeline library receipt".to_string())?;
    pipeline_library::write_atomic(&path, &encoded)
        .map_err(|e| format!("writing {}: {e}", path.display()))
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum LoadFailure {
    Absent(String),
    Fallback(String),
}

#[cfg(test)]
impl LoadFailure {
    fn reason(&self) -> &str {
        match self {
            Self::Absent(s) | Self::Fallback(s) => s,
        }
    }
}

#[derive(Debug)]
pub(super) struct ValidatedLocalBytes {
    pub(super) compute: Option<Arc<[u8]>>,
    pub(super) graphics: Option<Arc<[u8]>>,
    pub(super) compute_count: usize,
    pub(super) graphics_count: usize,
    pub(super) compute_bytes: u64,
    pub(super) graphics_bytes: u64,
}

fn read_validated_component(
    path: &Path,
    label: &str,
    comp: &LocalComponent,
) -> Result<Arc<[u8]>, LoadFailure> {
    if comp.bytes == 0 || comp.count == 0 {
        return Err(LoadFailure::Fallback(format!(
            "{label} library receipt entry is empty (bytes={}, count={})",
            comp.bytes, comp.count,
        )));
    }
    let meta = std::fs::metadata(path).map_err(|_| {
        LoadFailure::Fallback(format!("{label} library missing ({})", path.display()))
    })?;
    if meta.len() != comp.bytes {
        return Err(LoadFailure::Fallback(format!(
            "{label} library size mismatch ({} bytes on disk, receipt expected {})",
            meta.len(),
            comp.bytes,
        )));
    }
    let bytes = std::fs::read(path).map_err(|e| {
        LoadFailure::Fallback(format!("reading {label} library ({}): {e}", path.display()))
    })?;
    if bytes.len() as u64 != comp.bytes {
        return Err(LoadFailure::Fallback(format!(
            "{label} library changed during read ({} bytes read, expected {})",
            bytes.len(),
            comp.bytes,
        )));
    }
    let actual_hash = shader::fnv64(&bytes);
    if actual_hash != comp.hash {
        return Err(LoadFailure::Fallback(format!(
            "{label} library content digest mismatch ({actual_hash:016x} on disk, receipt expected {:016x})",
            comp.hash,
        )));
    }
    Ok(bytes.into())
}

pub(super) fn validate_and_load_bytes(
    dir: &Path,
    expected: &LocalCompatibility,
    max_bytes: u64,
) -> Result<ValidatedLocalBytes, LoadFailure> {
    if expected.translation == 0 {
        return Err(LoadFailure::Fallback(
            "translation cache is disabled (UCL_TRANSLATED_CACHE=0)".into(),
        ));
    }
    let receipt_path = dir.join(RECEIPT_FILE);
    if !receipt_path.exists() {
        return Err(LoadFailure::Absent(
            "no local pipeline library receipt found yet".into(),
        ));
    }
    let receipt = warm_replay::read_receipt::<LocalReceipt>(&receipt_path)
        .ok_or_else(|| LoadFailure::Fallback("local pipeline library receipt is corrupt".into()))?;
    if receipt.version != RECEIPT_VERSION {
        return Err(LoadFailure::Fallback(format!(
            "unsupported local pipeline library receipt version {}",
            receipt.version
        )));
    }
    if receipt.compatibility != *expected {
        let changes = compatibility_changes(&receipt.compatibility, expected);
        return Err(LoadFailure::Absent(format!(
            "compatibility changed ({})",
            changes.join(", ")
        )));
    }
    if receipt.compute.is_none() && receipt.graphics.is_none() {
        return Err(LoadFailure::Fallback(
            "local pipeline library receipt names no components".into(),
        ));
    }
    let compute_bytes = receipt.compute.as_ref().map_or(0u64, |c| c.bytes);
    let graphics_bytes = receipt.graphics.as_ref().map_or(0u64, |c| c.bytes);
    let total_bytes = compute_bytes
        .checked_add(graphics_bytes)
        .ok_or_else(|| LoadFailure::Fallback("serialized library size overflow".into()))?;
    if total_bytes > max_bytes {
        return Err(LoadFailure::Fallback(format!(
            "serialized library size ({:.1} MiB) exceeds UCL_LOCAL_PIPELINE_LIBRARY_MB cap ({:.1} MiB)",
            total_bytes as f64 / (1024.0 * 1024.0),
            max_bytes as f64 / (1024.0 * 1024.0),
        )));
    }
    let compute = match &receipt.compute {
        Some(comp) => Some(read_validated_component(&dir.join(COMPUTE_FILE), "compute", comp)?),
        None => None,
    };
    let graphics = match &receipt.graphics {
        Some(comp) => Some(read_validated_component(&dir.join(GRAPHICS_FILE), "graphics", comp)?),
        None => None,
    };
    Ok(ValidatedLocalBytes {
        compute,
        graphics,
        compute_count: receipt.compute.as_ref().map_or(0, |c| c.count),
        graphics_count: receipt.graphics.as_ref().map_or(0, |c| c.count),
        compute_bytes,
        graphics_bytes,
    })
}

pub(super) struct OpenedLocalLibrary {
    pub(super) compute: Option<NativeLibrary>,
    pub(super) graphics: Option<NativeLibrary>,
    pub(super) compute_count: usize,
    pub(super) graphics_count: usize,
    pub(super) compute_bytes: u64,
    pub(super) graphics_bytes: u64,
}

pub(super) fn open_validated(
    dir: &Path,
    device: &ID3D12Device,
    windows: u32,
    max_bytes: u64,
) -> Result<OpenedLocalLibrary, LoadFailure> {
    if !NativeLibrary::supported(device) {
        return Err(LoadFailure::Fallback(
            "runtime device does not support ID3D12PipelineLibrary".into(),
        ));
    }
    let driver = crate::hle::d3d12x::real::preparation_driver_cache_scope(device)
        .digest()
        .ok_or_else(|| LoadFailure::Fallback("runtime driver cache scope is unavailable".into()))?;
    let expected = LocalCompatibility::current(driver, windows);
    let validated = validate_and_load_bytes(dir, &expected, max_bytes)?;
    let compute = validated
        .compute
        .map(|bytes| NativeLibrary::open_shared(device, bytes))
        .transpose()
        .map_err(|e| {
            LoadFailure::Fallback(format!("runtime compute pipeline library open failed ({e})"))
        })?;
    let graphics = validated
        .graphics
        .map(|bytes| NativeLibrary::open_shared(device, bytes))
        .transpose()
        .map_err(|e| {
            LoadFailure::Fallback(format!("runtime graphics pipeline library open failed ({e})"))
        })?;
    Ok(OpenedLocalLibrary {
        compute,
        graphics,
        compute_count: validated.compute_count,
        graphics_count: validated.graphics_count,
        compute_bytes: validated.compute_bytes,
        graphics_bytes: validated.graphics_bytes,
    })
}

/// Best-effort runtime activation when no packaged corpus `warm_library` took `READY`.
/// Never fails title boot: any mismatch, over-cap size, missing file, or driver refusal logs a
/// clear diagnostic and falls back cleanly to loose driver blobs.
pub(super) fn activate_best_effort(device: &ID3D12Device) {
    if !enabled() {
        return;
    }
    let dir = library_dir();
    let max_bytes = max_library_bytes();
    let windows = recomp::pso::mem_windows();
    let started = std::time::Instant::now();
    match open_validated(&dir, device, windows, max_bytes) {
        Ok(opened) => {
            let total_bytes = opened.compute_bytes.saturating_add(opened.graphics_bytes);
            if pipeline_library::install_active(opened.graphics, opened.compute) {
                crate::xlog_info!(
                    "Local pipeline library: activated (compute={} [{:.1} MiB], graphics={} [{:.1} MiB], total={:.1} MiB / cap {:.1} MiB, {} ms)",
                    opened.compute_count,
                    opened.compute_bytes as f64 / (1024.0 * 1024.0),
                    opened.graphics_count,
                    opened.graphics_bytes as f64 / (1024.0 * 1024.0),
                    total_bytes as f64 / (1024.0 * 1024.0),
                    max_bytes as f64 / (1024.0 * 1024.0),
                    started.elapsed().as_millis(),
                );
            }
        }
        Err(LoadFailure::Absent(reason)) => {
            crate::xlog_info!(
                "Local pipeline library: falling back to loose driver blobs ({reason})"
            );
        }
        Err(LoadFailure::Fallback(reason)) => {
            crate::xlog_warn!(
                "Local pipeline library: falling back to loose driver blobs ({reason})"
            );
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ComputeCandidateKind {
    Compute,
    MeshCompute,
}

struct ComputeCandidate {
    input_idx: usize,
    rec_idx: usize,
    rank: usize,
    key: u64,
    kind: ComputeCandidateKind,
}

fn classify_compute_candidate(blob: &[u8]) -> Option<ComputeCandidateKind> {
    if recomp::pso::fspx(blob).is_some() {
        return Some(ComputeCandidateKind::Compute);
    }
    let sh = xbox::parse(blob)?;
    if sh
        .fssm
        .iter()
        .any(|f| matches!(recomp::interface(blob, &sh, f), Some(recomp::Mode::Compute(_))))
    {
        return Some(ComputeCandidateKind::Compute);
    }
    if sh.fssm.iter().any(|f| {
        f.stages.first().is_some_and(|s| s.hw == 7)
            && matches!(recomp::interface(blob, &sh, f), Some(recomp::Mode::Mesh(_)))
    }) {
        return Some(ComputeCandidateKind::MeshCompute);
    }
    None
}

fn parse_ranked_keys(text: &str) -> HashMap<u64, usize> {
    let mut ranked = HashMap::new();
    for key in text
        .lines()
        .filter_map(|line| u64::from_str_radix(line.trim(), 16).ok())
        .filter(|&key| key != 0)
    {
        let rank = ranked.len();
        ranked.entry(key).or_insert(rank);
    }
    ranked
}

fn collect_compute_candidates(
    inputs: &[Input],
    progress: &LaunchPreparation,
) -> Vec<ComputeCandidate> {
    let used_path = recomp::dxc::cache_dir()
        .join(crate::hle::d3d12x::pso_async::used_pipelines_name());
    let ranked = parse_ranked_keys(&std::fs::read_to_string(&used_path).unwrap_or_default());
    let used_only = progress.only.is_some() && !ranked.is_empty();
    let found: Mutex<Vec<ComputeCandidate>> = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());

    for (input_idx, input) in inputs.iter().enumerate() {
        let next = AtomicUsize::new(0);
        let len = input.len();
        std::thread::scope(|scope| {
            for _ in 0..threads.min(len.max(1)) {
                scope.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        if progress.cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        let rec_idx = next.fetch_add(1, Ordering::Relaxed);
                        if rec_idx >= len {
                            break;
                        }
                        let (_, Some(blob)) = input.get(rec_idx) else {
                            continue;
                        };
                        let rec_hash = shader::fnv64(&blob);
                        let pkey = pipeline_key(&blob);
                        let (rank, mesh_only) = if used_only {
                            if let Some(&r) = ranked.get(&pkey).or_else(|| ranked.get(&rec_hash)) {
                                (r, false)
                            } else if progress
                                .only
                                .as_ref()
                                .is_some_and(|only| only.contains(&crate::hle::d3d12x::real::shader_key(&blob)))
                            {
                                (usize::MAX, true)
                            } else {
                                continue;
                            }
                        } else if let Some(only) = progress.only.as_ref() {
                            if !only.contains(&crate::hle::d3d12x::real::shader_key(&blob)) {
                                continue;
                            }
                            (
                                ranked
                                    .get(&pkey)
                                    .or_else(|| ranked.get(&rec_hash))
                                    .copied()
                                    .unwrap_or(usize::MAX),
                                false,
                            )
                        } else {
                            (
                                ranked
                                    .get(&pkey)
                                    .or_else(|| ranked.get(&rec_hash))
                                    .copied()
                                    .unwrap_or(usize::MAX),
                                false,
                            )
                        };
                        let Some(kind) = classify_compute_candidate(&blob) else {
                            continue;
                        };
                        if mesh_only && kind != ComputeCandidateKind::MeshCompute {
                            continue;
                        }
                        local.push(ComputeCandidate {
                            input_idx,
                            rec_idx,
                            rank,
                            key: rec_hash,
                            kind,
                        });
                    }
                    if !local.is_empty() {
                        found.lock().unwrap().extend(local);
                    }
                });
            }
        });
    }

    let mut out = found.into_inner().unwrap();
    out.sort_by_key(|c| (c.rank, c.input_idx, c.rec_idx));
    out
}

#[derive(Default)]
struct LoadedGraphicsHistory {
    records: Vec<(Vec<u8>, GraphicsHistoryRecord)>,
    shaders: HashMap<u64, Vec<u8>>,
    buildable: Vec<usize>,
    recipe_keys: Vec<u64>,
}

fn retain_local_graphics_records(records: &mut Vec<(Vec<u8>, GraphicsHistoryRecord)>) {
    // Two-pass mesh pipelines intentionally stay out of `local-graphics.plib` so each
    // console mesh PSO receives a distinct COM handle (`TWO_PASS[mesh_pso]`). Filter them
    // before budgeting and loading shaders so a mesh-only history does not cut compute
    // budget or fail graphics consolidation with `PassResult::Empty`.
    records.retain(|(_, record)| !matches!(record, GraphicsHistoryRecord::Mesh(_)));
}

fn load_local_graphics_history(
    inputs: &[Input],
    progress: &LaunchPreparation,
) -> Result<LoadedGraphicsHistory, String> {
    let path = gfx_records::path();
    let local = if path.try_exists().map_err(|e| e.to_string())? {
        gfx_records::read_history_payloads(&path)?
    } else {
        Vec::new()
    };
    let mut records = Vec::new();
    let mut embedded = HashMap::new();
    for payload in local {
        match gfx_records::decode(&payload).ok_or("Unrecognized graphics history entry")? {
            gfx_records::Entry::Shader(key, code) => {
                if crate::hle::d3d12x::real::shader_key(&code) != key {
                    return Err(format!(
                        "Graphics history shader {key:016x} failed its identity check"
                    ));
                }
                embedded.insert(key, code);
            }
            entry => {
                if let Some(record) = GraphicsHistoryRecord::from_entry(entry) {
                    records.push((payload, record));
                }
            }
        }
    }
    let legacy = gfx_records::shared_history_path();
    if !inputs.is_empty() && legacy != path {
        let scoped: HashSet<Vec<u8>> = records.iter().map(|(bytes, _)| bytes.clone()).collect();
        let candidates: Vec<_> = gfx_records::read(&legacy)
            .into_iter()
            .filter(|bytes| !scoped.contains(bytes))
            .filter_map(|payload| {
                Some((
                    GraphicsHistoryRecord::from_entry(gfx_records::decode(&payload)?)?,
                    payload,
                ))
            })
            .collect();
        records.extend(
            candidates
                .into_iter()
                .map(|(record, payload)| (payload, record)),
        );
    }
    retain_local_graphics_records(&mut records);
    if records.is_empty() {
        return Ok(LoadedGraphicsHistory::default());
    }
    let wanted: HashSet<_> = records
        .iter()
        .flat_map(|(_, record)| record.identity().1.iter().copied())
        .filter(|&key| key != 0 && !embedded.contains_key(&key))
        .collect();
    let mut shaders = if wanted.is_empty() {
        HashMap::new()
    } else {
        shaders_by_key(inputs, wanted, progress)
    };
    shaders.extend(embedded);
    if progress.cancel.load(Ordering::Relaxed) {
        return Err("Shader preparation cancelled".into());
    }
    let (ready, _) = buildable(records.iter().map(|(_, r)| r), &shaders);
    let recipe_keys = ready
        .iter()
        .map(|&idx| gfx_records::payload_key(&records[idx].0))
        .collect();
    Ok(LoadedGraphicsHistory {
        records,
        shaders,
        buildable: ready,
        recipe_keys,
    })
}

fn source_fingerprint(
    compute: &[ComputeCandidate],
    graphics_recipe_keys: &[u64],
    prepare_graphics: bool,
    max_bytes: u64,
) -> u64 {
    let mut compute_keys: Vec<(u64, u8)> = compute
        .iter()
        .map(|c| {
            (
                c.key,
                match c.kind {
                    ComputeCandidateKind::Compute => 1u8,
                    ComputeCandidateKind::MeshCompute => 2u8,
                },
            )
        })
        .collect();
    compute_keys.sort_unstable();
    let mut gfx_keys = graphics_recipe_keys.to_vec();
    gfx_keys.sort_unstable();
    warm_blobs::digest(&(
        "local-plib-source-v1",
        prepare_graphics,
        max_bytes,
        compute_keys,
        gfx_keys,
    ))
}

fn file_matches_component(path: &Path, comp: &LocalComponent, max_bytes: u64) -> bool {
    comp.bytes > 0
        && comp.count > 0
        && comp.bytes <= max_bytes
        && std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == comp.bytes)
}

fn file_matches_component_verified(path: &Path, comp: &LocalComponent, max_bytes: u64) -> bool {
    if !file_matches_component(path, comp, max_bytes) {
        return false;
    }
    std::fs::read(path)
        .is_ok_and(|bytes| bytes.len() as u64 == comp.bytes && shader::fnv64(&bytes) == comp.hash)
}

fn verified_existing_component(
    existing: Option<&LocalReceipt>,
    compat: &LocalCompatibility,
    compute: bool,
    path: &Path,
    max_bytes: u64,
) -> Option<LocalComponent> {
    let receipt = existing.filter(|r| r.version == RECEIPT_VERSION && &r.compatibility == compat)?;
    let comp = if compute {
        receipt.compute.as_ref()?
    } else {
        receipt.graphics.as_ref()?
    };
    file_matches_component_verified(path, comp, max_bytes).then(|| comp.clone())
}

fn reusable_component(
    existing: Option<&LocalReceipt>,
    compat: &LocalCompatibility,
    compute: bool,
    source: u64,
    fresh: bool,
    dir: &Path,
    budget: u64,
) -> Option<LocalComponent> {
    let receipt = existing?;
    let (saved, name) = if compute {
        (receipt.compute_source, COMPUTE_FILE)
    } else {
        (receipt.graphics_source, GRAPHICS_FILE)
    };
    if fresh || saved != Some(source) || receipt.source_fingerprint.is_none() {
        return None;
    }
    verified_existing_component(existing, compat, compute, &dir.join(name), budget)
}

fn existing_receipt_is_valid(dir: &Path, receipt: &LocalReceipt, max_bytes: u64) -> bool {
    if receipt.version != RECEIPT_VERSION {
        return false;
    }
    if receipt.compute.is_none() && receipt.graphics.is_none() {
        return false;
    }
    let c_bytes = receipt.compute.as_ref().map_or(0u64, |c| c.bytes);
    let g_bytes = receipt.graphics.as_ref().map_or(0u64, |c| c.bytes);
    let Some(total) = c_bytes.checked_add(g_bytes) else {
        return false;
    };
    if total > max_bytes {
        return false;
    }
    let c_ok = receipt
        .compute
        .as_ref()
        .is_none_or(|c| file_matches_component(&dir.join(COMPUTE_FILE), c, max_bytes));
    let g_ok = receipt
        .graphics
        .as_ref()
        .is_none_or(|g| file_matches_component(&dir.join(GRAPHICS_FILE), g, max_bytes));
    c_ok && g_ok
}

const UNSUPPORTED_ERR: &str = "adapter does not support ID3D12PipelineLibrary";
const DRIVER_CACHE_DISABLED_ERR: &str = "driver blob disk cache is disabled for this adapter";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PassResult {
    NotRequested,
    Reused,
    Built(FinishStats),
    Empty,
    FailedOrOvershot,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ComponentAction {
    PublishPending(LocalComponent),
    KeepExisting(LocalComponent),
    Remove,
    LeaveUntouched,
}

impl ComponentAction {
    fn component(&self) -> Option<&LocalComponent> {
        match self {
            Self::PublishPending(c) | Self::KeepExisting(c) => Some(c),
            Self::Remove | Self::LeaveUntouched => None,
        }
    }

    fn is_pending(&self) -> bool {
        matches!(self, Self::PublishPending(_))
    }
}

pub(super) struct PublishInputs {
    pub(super) compat: LocalCompatibility,
    pub(super) max_bytes: u64,
    pub(super) fingerprint: u64,
    pub(super) preserve_graphics_if_not_requested: bool,
    pub(super) history_load_failed: bool,
    pub(super) compute_pass: PassResult,
    pub(super) graphics_pass: PassResult,
    pub(super) existing_compute: Option<LocalComponent>,
    pub(super) existing_graphics: Option<LocalComponent>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PublishPlan {
    pub(super) compute: ComponentAction,
    pub(super) graphics: ComponentAction,
    pub(super) receipt: Option<LocalReceipt>,
}

fn action_for_pass(
    pass: PassResult,
    existing: Option<LocalComponent>,
    preserve_if_not_requested: bool,
) -> ComponentAction {
    match pass {
        PassResult::Built(s) => ComponentAction::PublishPending(LocalComponent {
            bytes: s.bytes,
            count: s.count,
            hash: s.hash,
        }),
        PassResult::Reused | PassResult::FailedOrOvershot | PassResult::Empty => {
            existing.map_or(ComponentAction::LeaveUntouched, ComponentAction::KeepExisting)
        }
        PassResult::NotRequested => {
            if preserve_if_not_requested {
                existing.map_or(ComponentAction::LeaveUntouched, ComponentAction::KeepExisting)
            } else {
                ComponentAction::Remove
            }
        }
    }
}

pub(super) fn plan_publish(inputs: PublishInputs) -> PublishPlan {
    let mut compute = action_for_pass(inputs.compute_pass, inputs.existing_compute, false);
    let mut graphics = action_for_pass(
        inputs.graphics_pass,
        inputs.existing_graphics,
        inputs.preserve_graphics_if_not_requested,
    );

    // Never touch disk or overwrite an existing receipt if neither pass produced a new `.plib`.
    if !compute.is_pending() && !graphics.is_pending() {
        return PublishPlan {
            compute: ComponentAction::LeaveUntouched,
            graphics: ComponentAction::LeaveUntouched,
            receipt: None,
        };
    }

    // Enforce combined cap: if a newly built component plus a preserved existing component
    // exceeds `max_bytes`, drop the preserved component from the receipt (leaving its file
    // untouched on disk) rather than publishing an over-cap receipt or deleting it.
    let mut cap_downgraded = false;
    let c_bytes = compute.component().map_or(0u64, |c| c.bytes);
    let g_bytes = graphics.component().map_or(0u64, |g| g.bytes);
    let total_overflow = c_bytes
        .checked_add(g_bytes)
        .is_none_or(|total| total > inputs.max_bytes);
    if total_overflow {
        let c_pending_fits = matches!(
            &compute,
            ComponentAction::PublishPending(c) if c.bytes <= inputs.max_bytes
        );
        let g_pending_fits = matches!(
            &graphics,
            ComponentAction::PublishPending(g) if g.bytes <= inputs.max_bytes
        );
        let c_keep = matches!(compute, ComponentAction::KeepExisting(_));
        let g_keep = matches!(graphics, ComponentAction::KeepExisting(_));
        if c_pending_fits && g_keep {
            graphics = ComponentAction::LeaveUntouched;
            cap_downgraded = true;
        } else if c_keep && g_pending_fits {
            compute = ComponentAction::LeaveUntouched;
            cap_downgraded = true;
        } else {
            return PublishPlan {
                compute: ComponentAction::LeaveUntouched,
                graphics: ComponentAction::LeaveUntouched,
                receipt: None,
            };
        }
    }

    let compute_comp = compute.component().cloned();
    let graphics_comp = graphics.component().cloned();
    if compute_comp.is_none() && graphics_comp.is_none() {
        return PublishPlan {
            compute: ComponentAction::LeaveUntouched,
            graphics: ComponentAction::LeaveUntouched,
            receipt: None,
        };
    }

    let all_passes_complete = !inputs.history_load_failed
        && !cap_downgraded
        && (inputs.compute_pass != PassResult::Reused || compute_comp.is_some())
        && (inputs.graphics_pass != PassResult::Reused || graphics_comp.is_some())
        && matches!(inputs.compute_pass, PassResult::Built(_) | PassResult::Reused | PassResult::NotRequested)
        && matches!(inputs.graphics_pass, PassResult::Built(_) | PassResult::Reused | PassResult::NotRequested);

    let receipt = LocalReceipt {
        version: RECEIPT_VERSION,
        compatibility: inputs.compat,
        compute: compute_comp,
        graphics: graphics_comp,
        source_fingerprint: all_passes_complete.then_some(inputs.fingerprint),
        compute_source: None,
        graphics_source: None,
    };

    PublishPlan {
        compute,
        graphics,
        receipt: Some(receipt),
    }
}

fn apply_component_action(
    pending: &Path,
    final_path: &Path,
    action: &ComponentAction,
) -> Result<(), String> {
    match action {
        ComponentAction::PublishPending(_) => pipeline_library::move_atomic(pending, final_path)
            .map_err(|e| format!("failed to publish {}: {e}", final_path.display())),
        ComponentAction::Remove => {
            let _ = std::fs::remove_file(final_path);
            Ok(())
        }
        ComponentAction::KeepExisting(_) | ComponentAction::LeaveUntouched => Ok(()),
    }
}

pub(super) fn apply_publish(
    dir: &Path,
    compute_pending: &Path,
    graphics_pending: &Path,
    plan: &PublishPlan,
) -> Result<(), String> {
    let Some(receipt) = plan.receipt.as_ref() else {
        return Ok(());
    };
    apply_component_action(compute_pending, &dir.join(COMPUTE_FILE), &plan.compute)?;
    apply_component_action(graphics_pending, &dir.join(GRAPHICS_FILE), &plan.graphics)?;
    write_receipt_atomic(dir, receipt)
}

struct PipelineLibraryGuard(bool);
impl Drop for PipelineLibraryGuard {
    fn drop(&mut self) {
        if self.0 {
            pipeline_library::abort();
        }
    }
}

/// Owns the active graphics pipeline-library guard and temporary `PreparedDevice`.
///
/// Rust drops struct fields in declaration order, so `lib_guard` always runs
/// `pipeline_library::abort()` (releasing all `NativeLibrary` COM references) BEFORE
/// `PreparedDevice::drop` tears down the temporary D3D12 device.
struct GraphicsSession {
    lib_guard: PipelineLibraryGuard,
    device: crate::hle::d3d12x::real::PreparedDevice,
}

impl GraphicsSession {
    fn raw(&self) -> usize {
        self.device.raw()
    }

    fn disarm_library(&mut self) {
        self.lib_guard.0 = false;
    }
}

struct TitleWindowsGuard(u32);
impl Drop for TitleWindowsGuard {
    fn drop(&mut self) {
        recomp::pso::set_title_windows(self.0);
    }
}

struct PendingCleanup(Vec<PathBuf>);
impl Drop for PendingCleanup {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

struct ComputePassOutcome {
    driver: u64,
    pass: PassResult,
    counts: ComputeConsolidateCounts,
}

#[allow(clippy::too_many_arguments)]
fn consolidate_compute_pass(
    inputs: &[Input],
    candidates: &[ComputeCandidate],
    windows: u32,
    adapter: &str,
    dir: &Path,
    pending_path: &Path,
    compute_budget: u64,
    max_bytes: u64,
    existing: Option<&LocalReceipt>,
    progress: &LaunchPreparation,
) -> Result<ComputePassOutcome, String> {
    let pipelines = Pipelines::for_adapter(adapter)?;
    // Re-check after `Pipelines::for_adapter` calls `driver_cache::note_vendor(vendor)`:
    // when Phases 2/3 ran in worker subprocesses, the parent process has not yet recorded
    // the adapter vendor (e.g. vendors where disk blob caching defaults to off).
    if !crate::hle::d3d12x::real::driver_cache::enabled() {
        return Err(DRIVER_CACHE_DISABLED_ERR.into());
    }
    if !NativeLibrary::supported(&pipelines.dev) {
        return Err(UNSUPPORTED_ERR.into());
    }
    let driver = pipelines
        .scope
        .digest()
        .ok_or("driver cache scope is unavailable")?;
    let compat = LocalCompatibility::current(driver, windows);
    let prev_compute = existing
        .filter(|r| r.version == RECEIPT_VERSION && r.compatibility == compat)
        .and_then(|r| r.compute.as_ref())
        .filter(|c| file_matches_component(&dir.join(COMPUTE_FILE), c, max_bytes))
        .map(|_| dir.join(COMPUTE_FILE));

    let began = pipeline_library::begin(&pipelines.dev, prev_compute.as_deref())?;
    let mut lib_guard = PipelineLibraryGuard(began);
    if !began {
        return Err(UNSUPPORTED_ERR.into());
    }
    let split = recomp::pso::wave32_only_for_device(&pipelines.dev);
    let soft_limit = soft_budget_limit(compute_budget);
    let mut counts = ComputeConsolidateCounts::default();

    for cand in candidates {
        if progress.cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        if pipeline_library::current_serialized_size() as u64 >= soft_limit {
            counts.capped = true;
            break;
        }
        let (_, Some(blob)) = inputs[cand.input_idx].get(cand.rec_idx) else {
            counts.skipped_missing += 1;
            continue;
        };
        let (compiled, missed) = recomp::dxc::cached_only(|| match cand.kind {
            ComputeCandidateKind::Compute => {
                recomp::pso::console_to_dxil_in(&blob, recomp::pso::Stage::Compute, 0, split, windows)
            }
            ComputeCandidateKind::MeshCompute => {
                recomp::pso::console_mesh_cs_in(&blob, split, windows)
            }
        });
        let Ok(compiled) = compiled else {
            counts.skipped_missing += 1;
            continue;
        };
        if missed {
            counts.skipped_missing += 1;
            continue;
        }
        if let Err(e) = pipelines.consolidate_compiled_compute(
            &compiled,
            soft_limit,
            &mut counts,
        ) {
            crate::xlog_warn!("Local pipeline library: compute consolidation stopped early ({e})");
            return Ok(ComputePassOutcome {
                driver,
                pass: PassResult::FailedOrOvershot,
                counts,
            });
        }
        if counts.capped {
            break;
        }
    }

    lib_guard.0 = false;
    let pass = match pipeline_library::finish_bounded(pending_path, compute_budget) {
        Ok(Some(stats)) => PassResult::Built(stats),
        Ok(None) => PassResult::Empty,
        Err(e) => {
            crate::xlog_warn!("Local pipeline library: compute library skipped ({e})");
            PassResult::FailedOrOvershot
        }
    };
    drop(lib_guard);
    drop(pipelines);
    Ok(ComputePassOutcome {
        driver,
        pass,
        counts,
    })
}

struct GraphicsPassOutcome {
    driver: u64,
    pass: PassResult,
    replayed_ok: usize,
    replayed_failed: usize,
    capped: bool,
}

#[allow(clippy::too_many_arguments)]
fn consolidate_graphics_pass(
    history: &LoadedGraphicsHistory,
    windows: u32,
    adapter: &str,
    dir: &Path,
    pending_path: &Path,
    graphics_budget: u64,
    max_bytes: u64,
    expected_driver: Option<u64>,
    existing: Option<&LocalReceipt>,
    progress: &LaunchPreparation,
) -> Result<GraphicsPassOutcome, String> {
    use crate::hle::d3d12x::real;

    let _title_windows_guard = TitleWindowsGuard(recomp::pso::title_windows());
    recomp::pso::set_title_windows(windows);

    let pipelines = Pipelines::for_adapter(adapter)?;
    // Re-check after `Pipelines::for_adapter` calls `driver_cache::note_vendor(vendor)` so we
    // never fall into single-threaded cold graphics compiles when disk caching is off for the
    // selected vendor.
    if !real::driver_cache::enabled() {
        return Err(DRIVER_CACHE_DISABLED_ERR.into());
    }
    if !NativeLibrary::supported(&pipelines.dev) {
        return Err(UNSUPPORTED_ERR.into());
    }
    let driver = pipelines
        .scope
        .digest()
        .ok_or("driver cache scope is unavailable")?;
    if let Some(prev_driver) = expected_driver {
        if driver != prev_driver {
            return Err("graphics consolidation adapter/driver differed from compute".into());
        }
    }
    let compat = LocalCompatibility::current(driver, windows);
    let prev_graphics = existing
        .filter(|r| r.version == RECEIPT_VERSION && r.compatibility == compat)
        .and_then(|r| r.graphics.as_ref())
        .filter(|g| file_matches_component(&dir.join(GRAPHICS_FILE), g, max_bytes))
        .map(|_| dir.join(GRAPHICS_FILE));

    // `pipeline_library::begin` must run before `PreparedDevice::new` because `PreparedDevice::new`
    // adopts the device (hooking `CreatePipelineLibrary` with an HLE wrapper vtable). `lib_guard`
    // is bound immediately on the next line (zero panic leak window), then paired with `device`
    // inside `GraphicsSession` so `abort()` always runs before `PreparedDevice::drop`.
    let began = pipeline_library::begin(&pipelines.dev, prev_graphics.as_deref())?;
    let lib_guard = PipelineLibraryGuard(began);
    if !began {
        return Err(UNSUPPORTED_ERR.into());
    }
    let device = real::PreparedDevice::new(pipelines.dev);
    let mut session = GraphicsSession { lib_guard, device };
    let device_raw = session.raw();
    let soft_limit = soft_budget_limit(graphics_budget);
    let mut replayed_ok = 0usize;
    let mut replayed_failed = 0usize;
    let mut capped = false;

    for &index in &history.buildable {
        if progress.cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        if pipeline_library::current_serialized_size() as u64 >= soft_limit {
            capped = true;
            break;
        }
        let r = &history.records[index].1;
        let code = |key| history.shaders.get(&key).map(Vec::as_slice);
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match r {
            GraphicsHistoryRecord::Legacy(record) => {
                let desc = record.desc(record.shaders.map(code));
                unsafe { real::prepare_graphics(device_raw, &desc, record.depth_bounds) }
            }
            // Two-pass mesh pipelines are never stored in `local-graphics.plib` (to avoid COM
            // pointer deduplication aliasing `TWO_PASS[mesh_pso]` across distinct `tp.cs` shaders);
            // their compute passes are consolidated into `local-compute.plib` via `MeshCompute`,
            // and their pass-through mesh passes load from loose `driver/*.pso` blobs.
            GraphicsHistoryRecord::Mesh(_) => true,
            GraphicsHistoryRecord::GraphicsStream(record) => unsafe {
                real::replay_graphics_stream_record(device_raw, record, record.shaders.map(code))
                    .is_ok()
            },
        }))
        .unwrap_or(false);
        if ok {
            replayed_ok += 1;
        } else {
            replayed_failed += 1;
        }
    }

    session.disarm_library();
    let pass = match pipeline_library::finish_bounded(pending_path, graphics_budget) {
        Ok(Some(stats)) => PassResult::Built(stats),
        Ok(None) => PassResult::Empty,
        Err(e) => {
            crate::xlog_warn!("Local pipeline library: graphics library skipped ({e})");
            PassResult::FailedOrOvershot
        }
    };
    drop(session);
    Ok(GraphicsPassOutcome {
        driver,
        pass,
        replayed_ok,
        replayed_failed,
        capped,
    })
}

/// Consolidate warm compute and graphics driver blobs into local `ID3D12PipelineLibrary` files
/// after offline preparation (`UCL_PREPARE=1`). Best-effort: never fails title boot.
pub(super) fn consolidate_best_effort(
    inputs: &[Input],
    progress: &LaunchPreparation,
    fresh_compute: bool,
    fresh_graphics: bool,
) {
    let started = std::time::Instant::now();
    let max_bytes = max_library_bytes();
    if max_bytes == 0 {
        crate::xlog_info!(
            "Local pipeline library: skipping consolidation (UCL_LOCAL_PIPELINE_LIBRARY_MB=0)"
        );
        return;
    }
    if !crate::hle::d3d12x::real::driver_cache::enabled() {
        crate::xlog_info!(
            "Local pipeline library: skipping consolidation (driver blob disk cache disabled)"
        );
        return;
    }
    if recomp::pso::translation_cache_identity() == 0 {
        crate::xlog_info!(
            "Local pipeline library: skipping consolidation (translation cache disabled)"
        );
        return;
    }
    let dir = library_dir();
    let windows = configured_windows();
    let prepare_graphics = !std::env::var("UCL_PREPARE_GRAPHICS").is_ok_and(|v| v.trim() == "0");

    let compute_candidates = collect_compute_candidates(inputs, progress);
    if progress.cancel.load(Ordering::Relaxed) {
        return;
    }
    let mut history_load_failed = false;
    let graphics_history = if prepare_graphics {
        match load_local_graphics_history(inputs, progress) {
            Ok(h) => h,
            Err(e) => {
                crate::xlog_warn!(
                    "Local pipeline library: could not load graphics history for consolidation ({e})"
                );
                history_load_failed = true;
                LoadedGraphicsHistory::default()
            }
        }
    } else {
        LoadedGraphicsHistory::default()
    };
    if progress.cancel.load(Ordering::Relaxed) {
        return;
    }
    if compute_candidates.is_empty() && graphics_history.buildable.is_empty() && !history_load_failed {
        crate::xlog_info!(
            "Local pipeline library: no local compute or graphics pipelines to consolidate"
        );
        return;
    }

    let fingerprint = source_fingerprint(
        &compute_candidates,
        &graphics_history.recipe_keys,
        prepare_graphics,
        max_bytes,
    );
    let existing = warm_replay::read_receipt::<LocalReceipt>(&dir.join(RECEIPT_FILE));
    let adapter = crate::hle::d3d12x::real::preparation_driver_cache_scope_for_adapter(&progress.adapter)
        .digest();
    if !fresh_compute && !fresh_graphics && !history_load_failed {
        if let (Some(existing_receipt), Some(adapter_driver)) = (existing.as_ref(), adapter) {
            let expected = LocalCompatibility::current(adapter_driver, windows);
            if existing_receipt.compatibility == expected
                && existing_receipt.source_fingerprint == Some(fingerprint)
                && existing_receipt_is_valid(&dir, existing_receipt, max_bytes)
            {
                let c_count = existing_receipt.compute.as_ref().map_or(0, |c| c.count);
                let c_bytes = existing_receipt.compute.as_ref().map_or(0, |c| c.bytes);
                let g_count = existing_receipt.graphics.as_ref().map_or(0, |g| g.count);
                let g_bytes = existing_receipt.graphics.as_ref().map_or(0, |g| g.bytes);
                crate::xlog_info!(
                    "Local pipeline library: already up to date (compute={c_count} [{:.1} MiB], graphics={g_count} [{:.1} MiB], total={:.1} MiB / cap {:.1} MiB, {} ms)",
                    c_bytes as f64 / (1024.0 * 1024.0),
                    g_bytes as f64 / (1024.0 * 1024.0),
                    (c_bytes + g_bytes) as f64 / (1024.0 * 1024.0),
                    max_bytes as f64 / (1024.0 * 1024.0),
                    started.elapsed().as_millis(),
                );
                return;
            }
        }
    }

    let compute_pending = dir.join("local-compute.plib.pending");
    let graphics_pending = dir.join("local-graphics.plib.pending");
    let _cleanup = PendingCleanup(vec![compute_pending.clone(), graphics_pending.clone()]);

    let has_graphics = prepare_graphics && !graphics_history.buildable.is_empty();
    let compute_budget = compute_budget_bytes(max_bytes, has_graphics);
    let cs_source = source_fingerprint(&compute_candidates, &[], has_graphics, max_bytes);
    let gfx_source = source_fingerprint(&[], &graphics_history.recipe_keys, prepare_graphics, max_bytes);
    let cs_start = std::time::Instant::now();
    let mut driver: Option<u64> = None;
    let mut compute_pass = PassResult::NotRequested;
    let mut compute_counts = ComputeConsolidateCounts::default();

    let reuse_cs = adapter.and_then(|d| reusable_component(
        existing.as_ref(), &LocalCompatibility::current(d, windows), true, cs_source,
        fresh_compute || history_load_failed || compute_candidates.is_empty(), &dir, compute_budget,
    ));
    if reuse_cs.is_some() {
        driver = adapter;
        compute_pass = PassResult::Reused;
    } else if !compute_candidates.is_empty() {
        let existing_ref = existing.as_ref();
        let res = on_worker_stack("ucl-local-plib-cs", || {
            consolidate_compute_pass(
                inputs,
                &compute_candidates,
                windows,
                &progress.adapter,
                &dir,
                &compute_pending,
                compute_budget,
                max_bytes,
                existing_ref,
                progress,
            )
        });
        match res {
            Ok(outcome) => {
                driver = Some(outcome.driver);
                compute_pass = outcome.pass;
                compute_counts = outcome.counts;
            }
            Err(e) => {
                if progress.cancel.load(Ordering::Relaxed) {
                    return;
                }
                if e == DRIVER_CACHE_DISABLED_ERR || e == UNSUPPORTED_ERR {
                    crate::xlog_info!("Local pipeline library: skipping consolidation ({e})");
                    return;
                }
                crate::xlog_warn!("Local pipeline library: compute consolidation failed ({e})");
                compute_pass = PassResult::FailedOrOvershot;
            }
        }
    }

    if progress.cancel.load(Ordering::Relaxed) {
        return;
    }

    let known_driver = driver.or(adapter);
    let mut existing_compute =
        if matches!(compute_pass, PassResult::FailedOrOvershot | PassResult::Empty) {
            known_driver.and_then(|d| {
                verified_existing_component(
                    existing.as_ref(),
                    &LocalCompatibility::current(d, windows),
                    true,
                    &dir.join(COMPUTE_FILE),
                    max_bytes,
                )
            })
        } else {
            None
        };
    if compute_pass == PassResult::Reused {
        existing_compute = reuse_cs;
    }
    let reserved_compute_bytes = match compute_pass {
        PassResult::Built(s) => s.bytes,
        PassResult::Reused | PassResult::FailedOrOvershot | PassResult::Empty => {
            existing_compute.as_ref().map_or(0u64, |c| c.bytes)
        }
        PassResult::NotRequested => 0u64,
    };
    let graphics_budget = max_bytes.saturating_sub(reserved_compute_bytes);
    let cs_ms = cs_start.elapsed().as_millis();
    let gfx_start = std::time::Instant::now();
    let mut graphics_pass = PassResult::NotRequested;
    let mut gfx_replayed_ok = 0usize;
    let mut gfx_replayed_failed = 0usize;
    let mut gfx_capped = false;

    let reuse_gfx = known_driver.and_then(|d| reusable_component(
        existing.as_ref(), &LocalCompatibility::current(d, windows), false, gfx_source,
        fresh_graphics || history_load_failed || !has_graphics, &dir, graphics_budget,
    ));
    if reuse_gfx.is_some() {
        graphics_pass = PassResult::Reused;
        driver = known_driver;
    } else if has_graphics {
        if graphics_budget == 0 {
            crate::xlog_warn!(
                "Local pipeline library: no remaining byte budget for graphics library after compute ({:.1} MiB / cap {:.1} MiB)",
                reserved_compute_bytes as f64 / (1024.0 * 1024.0),
                max_bytes as f64 / (1024.0 * 1024.0),
            );
            graphics_pass = PassResult::FailedOrOvershot;
        } else {
            let existing_ref = existing.as_ref();
            let res = on_worker_stack("ucl-local-plib-gfx", || {
                consolidate_graphics_pass(
                    &graphics_history,
                    windows,
                    &progress.adapter,
                    &dir,
                    &graphics_pending,
                    graphics_budget,
                    max_bytes,
                    driver,
                    existing_ref,
                    progress,
                )
            });
            match res {
                Ok(outcome) => {
                    driver.get_or_insert(outcome.driver);
                    graphics_pass = outcome.pass;
                    gfx_replayed_ok = outcome.replayed_ok;
                    gfx_replayed_failed = outcome.replayed_failed;
                    gfx_capped = outcome.capped;
                }
                Err(e) => {
                    if progress.cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    if e == DRIVER_CACHE_DISABLED_ERR || e == UNSUPPORTED_ERR {
                        crate::xlog_info!("Local pipeline library: skipping consolidation ({e})");
                        return;
                    }
                    crate::xlog_warn!("Local pipeline library: graphics consolidation failed ({e})");
                    graphics_pass = PassResult::FailedOrOvershot;
                }
            }
        }
    }

    if progress.cancel.load(Ordering::Relaxed) {
        return;
    }

    let Some(driver) = driver else {
        crate::xlog_info!(
            "Local pipeline library: consolidation skipped (no pipeline library entries built, {} ms)",
            started.elapsed().as_millis()
        );
        return;
    };
    let compat = LocalCompatibility::current(driver, windows);
    if existing_compute.is_none()
        && matches!(compute_pass, PassResult::FailedOrOvershot | PassResult::Empty)
    {
        existing_compute = verified_existing_component(
            existing.as_ref(),
            &compat,
            true,
            &dir.join(COMPUTE_FILE),
            max_bytes,
        );
    }
    let preserve_graphics = !prepare_graphics || history_load_failed;
    let existing_graphics = if graphics_pass == PassResult::Reused {
        reuse_gfx
    } else if matches!(graphics_pass, PassResult::FailedOrOvershot | PassResult::Empty)
        || (matches!(graphics_pass, PassResult::NotRequested) && preserve_graphics)
    {
        verified_existing_component(
            existing.as_ref(),
            &compat,
            false,
            &dir.join(GRAPHICS_FILE),
            max_bytes,
        )
    } else {
        None
    };

    crate::xlog_info!(
        "Local pipeline library: compute_ms={cs_ms} compute_reused={} graphics_ms={} graphics_reused={}",
        compute_pass == PassResult::Reused, gfx_start.elapsed().as_millis(), graphics_pass == PassResult::Reused,
    );
    let mut plan = plan_publish(PublishInputs {
        compat,
        max_bytes,
        fingerprint,
        preserve_graphics_if_not_requested: preserve_graphics,
        history_load_failed,
        compute_pass,
        graphics_pass,
        existing_compute,
        existing_graphics,
    });

    if let Some(r) = plan.receipt.as_mut().filter(|r| r.source_fingerprint.is_some()) {
        if compute_pass == PassResult::Reused || (matches!(compute_pass, PassResult::Built(_))
            && !compute_counts.capped && compute_counts.skipped_missing == 0 && compute_counts.skipped_refused == 0)
        {
            r.compute_source = Some(cs_source);
        }
        if graphics_pass == PassResult::Reused || (matches!(graphics_pass, PassResult::Built(_))
            && !gfx_capped && gfx_replayed_failed == 0 && gfx_replayed_ok == graphics_history.buildable.len())
        {
            r.graphics_source = Some(gfx_source);
        }
    }
    let Some(receipt) = plan.receipt.as_ref() else {
        crate::xlog_info!(
            "Local pipeline library: no new library published (compute skipped_missing={} skipped_refused={}, graphics ok={} failed={}, {} ms)",
            compute_counts.skipped_missing,
            compute_counts.skipped_refused,
            gfx_replayed_ok,
            gfx_replayed_failed,
            started.elapsed().as_millis(),
        );
        return;
    };

    if let Err(e) = apply_publish(&dir, &compute_pending, &graphics_pending, &plan) {
        crate::xlog_warn!("Local pipeline library: publish failed ({e})");
        return;
    }

    let total_bytes = receipt
        .compute
        .as_ref()
        .map_or(0u64, |c| c.bytes)
        .saturating_add(receipt.graphics.as_ref().map_or(0u64, |g| g.bytes));
    let (c_stored, c_imported, c_bytes) = match (compute_pass, &receipt.compute) {
        (PassResult::Built(s), _) => (s.count, s.imported, s.bytes),
        (_, Some(c)) => (c.count, c.count, c.bytes),
        (_, None) => (0, 0, 0),
    };
    let (g_stored, g_imported, g_bytes) = match (graphics_pass, &receipt.graphics) {
        (PassResult::Built(s), _) => (s.count, s.imported, s.bytes),
        (_, Some(g)) => (g.count, g.count, g.bytes),
        (_, None) => (0, 0, 0),
    };
    let completeness = if receipt.source_fingerprint.is_some() {
        ""
    } else {
        ", incomplete (will retry next prepare)"
    };
    crate::xlog_info!(
        "Local pipeline library: consolidated in {} ms — compute: {c_stored} stored ({c_imported} imported, {} from blob, {} missing, {} refused, {:.1} MiB{}), graphics: {g_stored} stored ({g_imported} imported, {gfx_replayed_ok} ok, {gfx_replayed_failed} failed, {:.1} MiB{}), total {:.1} MiB / cap {:.1} MiB{completeness} ({})",
        started.elapsed().as_millis(),
        compute_counts.from_blob,
        compute_counts.skipped_missing,
        compute_counts.skipped_refused,
        c_bytes as f64 / (1024.0 * 1024.0),
        if compute_counts.capped { ", cap reached" } else { "" },
        g_bytes as f64 / (1024.0 * 1024.0),
        if gfx_capped { ", cap reached" } else { "" },
        total_bytes as f64 / (1024.0 * 1024.0),
        max_bytes as f64 / (1024.0 * 1024.0),
        dir.display(),
    );
}

#[cfg(test)]
mod tests;

//! A completed corpus's semantic receipt and validated native pipeline-library bytes.

use super::{pipeline_library::NativeLibrary, pso_corpus::Corpus};
#[cfg(test)]
use super::Pipelines;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

const VERSION: u32 = 2;
const RECEIPT: &str = "pipeline-libraries-v2.json";
const LEGACY_RECEIPT: &str = "pipeline-libraries-v1.json";
const GRAPHICS: &str = "graphics.plib";
const COMPUTE: &str = "compute.plib";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Compatibility {
    layout: u64,
    translation: u64,
    settings: u64,
    windows: u32,
    driver: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Receipt {
    version: u32,
    corpus: [u8; 32],
    graphics: Option<Component>,
    compute: Option<Component>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Component {
    compatibility: Compatibility,
    bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct LegacySemantic {
    version: u32,
    corpus: [u8; 32],
    layout: u64,
    translation: u64,
    settings: u64,
    windows: u32,
    driver: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct LegacyReceipt {
    semantic: LegacySemantic,
    graphics_bytes: Option<u64>,
    compute_bytes: Option<u64>,
}

#[allow(dead_code)] // Consumed by the stacked lazy runtime integration.
pub(crate) struct Ready {
    pub(crate) graphics: Option<Arc<[u8]>>,
    pub(crate) compute: Option<Arc<[u8]>>,
    pub(crate) driver: u64,
    pub(crate) migration: Option<(PathBuf, Vec<u8>)>,
}

static READY: Mutex<Option<Ready>> = Mutex::new(None);

#[allow(dead_code)] // Consumed by the stacked lazy runtime integration.
pub(crate) fn take_ready() -> Option<Ready> { READY.lock().unwrap().take() }

fn compatibility(windows: u32, driver: u64) -> Compatibility {
    Compatibility {
        layout: u64::from_str_radix(env!("UCL_PIPELINE_LAYOUT_ID"), 16).expect("pipeline layout id"),
        translation: crate::gpu::recomp::pso::translation_cache_identity(),
        settings: super::warm_settings_key(),
        windows,
        driver,
    }
}

fn expected(corpus: &Corpus, device: &ID3D12Device) -> Option<([u8; 32], Compatibility)> {
    Some((
        corpus.identity()?,
        compatibility(corpus.windows(), crate::hle::d3d12x::real::preparation_driver_cache_scope(device).digest()?),
    ))
}

fn expected_for_adapter(corpus: &Corpus, adapter: &str) -> Option<([u8; 32], Compatibility)> {
    Some((
        corpus.identity()?,
        compatibility(corpus.windows(), crate::hle::d3d12x::real::preparation_driver_cache_scope_for_adapter(adapter).digest()?),
    ))
}

fn paths(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    (dir.join(GRAPHICS), dir.join(COMPUTE), dir.join(RECEIPT))
}

fn read(dir: &Path) -> Option<(Receipt, bool)> {
    let (_, _, path) = paths(dir);
    if path.exists() {
        return super::warm_replay::read_receipt::<Receipt>(&path)
            .filter(|r| r.version == VERSION).map(|receipt| (receipt, false));
    }
    let old = super::warm_replay::read_receipt::<LegacyReceipt>(&dir.join(LEGACY_RECEIPT))?;
    if old.semantic.version != 1 { return None }
    let compatibility = Compatibility {
        layout: old.semantic.layout,
        translation: old.semantic.translation,
        settings: old.semantic.settings,
        windows: old.semantic.windows,
        driver: old.semantic.driver,
    };
    Some((Receipt {
        version: VERSION,
        corpus: old.semantic.corpus,
        graphics: old.graphics_bytes.map(|bytes| Component { compatibility: compatibility.clone(), bytes }),
        compute: old.compute_bytes.map(|bytes| Component { compatibility, bytes }),
    }, true))
}

fn semantic_changes(saved: &Compatibility, current: &Compatibility) -> Vec<String> {
    let mut changed = Vec::new();
    if saved.layout != current.layout { changed.push(format!("layout {:016x}->{:016x}", saved.layout, current.layout)); }
    if saved.translation != current.translation { changed.push(format!("translation {:016x}->{:016x}", saved.translation, current.translation)); }
    if saved.settings != current.settings { changed.push(format!("settings {:016x}->{:016x}", saved.settings, current.settings)); }
    if saved.windows != current.windows { changed.push(format!("windows {}->{}", saved.windows, current.windows)); }
    if saved.driver != current.driver { changed.push(format!("driver {:016x}->{:016x}", saved.driver, current.driver)); }
    changed
}

fn compatible_identity_migration(saved: &Compatibility, expected: &Compatibility) -> bool {
    let mut migrated = saved.clone();
    if saved.settings == super::legacy_warm_settings_key() { migrated.settings = expected.settings; }
    if saved.translation == crate::gpu::recomp::pso::legacy_translation_cache_identity() {
        migrated.translation = expected.translation;
    }
    if saved.layout == u64::from_str_radix(env!("UCL_LEGACY_PIPELINE_LAYOUT_ID"), 16).expect("legacy pipeline layout id") {
        migrated.layout = expected.layout;
    }
    migrated == *expected
}

fn identity_migration(name: &str, saved: &Compatibility, expected: &Compatibility, strict: bool) -> Result<bool, String> {
    if saved == expected { return Ok(false) }
    let reason = || format!("{name} identity changed ({})", semantic_changes(saved, expected).join(", "));
    if strict { return Err(reason()) }
    if compatible_identity_migration(saved, expected) { return Ok(true) }
    Err(reason())
}

pub(crate) fn status(corpus: &Corpus, adapter: &str) -> Result<Vec<String>, String> {
    let (current_corpus, current) = expected_for_adapter(corpus, adapter).ok_or("corpus or driver has no semantic identity")?;
    let (graphics, compute, _) = paths(corpus.directory());
    let (receipt, legacy) = read(corpus.directory()).ok_or("receipt missing or corrupt")?;
    let component = |name: &str, saved: &Option<Component>| match saved {
        None => format!("{name}: absent"),
        Some(saved) => {
            let changes = semantic_changes(&saved.compatibility, &current);
            let state = if changes.is_empty() { "compatible".to_owned() }
                else if compatible_identity_migration(&saved.compatibility, &current) { format!("compatible after validated migration ({})", changes.join(", ")) }
                else { changes.join(", ") };
            format!("{name}: {state}")
        }
    };
    let file = |path: &Path, expected: Option<u64>| match (std::fs::metadata(path), expected) {
        (Ok(meta), Some(n)) if meta.len() == n => format!("{} bytes, present", meta.len()),
        (Ok(meta), Some(n)) => format!("{} bytes, expected {n}", meta.len()),
        (Ok(meta), None) => format!("{} bytes, not named by receipt", meta.len()),
        (Err(_), Some(n)) => format!("missing, expected {n} bytes"),
        (Err(_), None) => "not required".to_owned(),
    };
    let corpus_match = receipt.corpus == current_corpus;
    let counts = corpus.counts();
    let components_match = (counts.0 != 0) == receipt.graphics.is_some() && (counts.1 != 0) == receipt.compute.is_some();
    let exact = corpus_match && components_match
        && receipt.graphics.as_ref().is_none_or(|c| c.compatibility == current)
        && receipt.compute.as_ref().is_none_or(|c| c.compatibility == current);
    let migratable = corpus_match && components_match
        && receipt.graphics.as_ref().is_none_or(|c| compatible_identity_migration(&c.compatibility, &current))
        && receipt.compute.as_ref().is_none_or(|c| compatible_identity_migration(&c.compatibility, &current));
    Ok(vec![
        format!("pipeline cache: {}{}", if exact { "compatible" } else if migratable { "compatible after runtime validation (cache-only rejects identity changes)" } else { "incompatible" }, if legacy { " (v1 receipt)" } else { "" }),
        format!("corpus: {}", if corpus_match { "compatible" } else { "changed" }),
        component("graphics identity", &receipt.graphics),
        component("compute identity", &receipt.compute),
        format!("graphics library: {}", file(&graphics, receipt.graphics.as_ref().map(|c| c.bytes))),
        format!("compute library: {}", file(&compute, receipt.compute.as_ref().map(|c| c.bytes))),
    ])
}

fn pending(path: &Path) -> PathBuf { path.with_extension("plib.pending") }

fn validate(path: &Path, expected: u64) -> Option<Arc<[u8]>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() as u64 != expected { return None }
    Some(bytes.into())
}

fn validate_set(dir: &Path, receipt: &Receipt, driver: u64) -> Option<Ready> {
    let (graphics, compute, _) = paths(dir);
    Some(Ready {
        graphics: match &receipt.graphics { Some(c) => Some(validate(&graphics, c.bytes)?), None => None },
        compute: match &receipt.compute { Some(c) => Some(validate(&compute, c.bytes)?), None => None },
        driver,
        migration: None,
    })
}

pub(crate) fn reuse(corpus: &Corpus, adapter: &str, strict_identity: bool) -> bool {
    match reuse_inner(corpus, adapter, strict_identity) {
        Ok(ready) => {
            *READY.lock().unwrap() = Some(ready);
            true
        }
        Err(reason) => {
            crate::xlog_info!("Pipeline preparation: native library fast path unavailable ({reason})");
            false
        }
    }
}

fn reuse_inner(corpus: &Corpus, adapter: &str, strict_identity: bool) -> Result<Ready, String> {
    let (expected_corpus, expected) = expected_for_adapter(corpus, adapter).ok_or("corpus or driver has no semantic identity")?;
    let (_, _, path) = paths(corpus.directory());
    let (mut receipt, legacy) = read(corpus.directory()).ok_or("receipt missing or corrupt")?;
    if receipt.corpus != expected_corpus { return Err("receipt semantic identity changed (corpus)".into()) }
    let counts = corpus.counts();
    if (counts.0 != 0) != receipt.graphics.is_some() || (counts.1 != 0) != receipt.compute.is_some() {
        return Err("receipt component set differs from the corpus".into());
    }
    let migrate_graphics = receipt.graphics.as_ref().map(|c| identity_migration("graphics", &c.compatibility, &expected, strict_identity)).transpose()?.unwrap_or(false);
    let migrate_compute = receipt.compute.as_ref().map(|c| identity_migration("compute", &c.compatibility, &expected, strict_identity)).transpose()?.unwrap_or(false);
    if migrate_graphics { receipt.graphics.as_mut().unwrap().compatibility = expected.clone(); }
    if migrate_compute { receipt.compute.as_mut().unwrap().compatibility = expected.clone(); }
    let mut ready = validate_set(corpus.directory(), &receipt, expected.driver)
        .ok_or("serialized library missing or wrong size")?;
    if legacy || migrate_graphics || migrate_compute {
        let encoded = super::warm_replay::receipt_bytes(&receipt).ok_or("encoding migrated pipeline library receipt")?;
        ready.migration = Some((path, encoded));
    }
    Ok(ready)
}

pub(crate) fn publish(corpus: &Corpus, device: &ID3D12Device) -> Result<(), String> {
    let Some((corpus_identity, compatibility)) = expected(corpus, device) else { return Ok(()) };
    let driver = compatibility.driver;
    if !NativeLibrary::supported(device) { return Ok(()) }
    let (graphics, compute, receipt_path) = paths(corpus.directory());
    let counts = corpus.counts();
    let graphics_pending = pending(&graphics);
    let compute_pending = pending(&compute);
    let graphics_ready: Option<Arc<[u8]>> = (counts.0 != 0).then(|| std::fs::read(&graphics_pending)).transpose()
        .map_err(|e| format!("Reading prepared graphics library: {e}"))?.map(Into::into);
    let compute_ready: Option<Arc<[u8]>> = (counts.1 != 0).then(|| std::fs::read(&compute_pending)).transpose()
        .map_err(|e| format!("Reading prepared compute library: {e}"))?.map(Into::into);
    let open = |bytes: &Arc<[u8]>| NativeLibrary::open_shared(device, bytes.clone());
    graphics_ready.as_ref().map(open).transpose()
        .map_err(|e| format!("Validating prepared graphics library: {e}"))?;
    compute_ready.as_ref().map(open).transpose()
        .map_err(|e| format!("Validating prepared compute library: {e}"))?;
    if let Some(bytes) = &graphics_ready {
        super::pipeline_library::write_atomic(&graphics, bytes).map_err(|e| e.to_string())?;
    }
    if let Some(bytes) = &compute_ready {
        super::pipeline_library::write_atomic(&compute, bytes).map_err(|e| e.to_string())?;
    }
    let receipt = Receipt {
        version: VERSION,
        corpus: corpus_identity,
        graphics: graphics_ready.as_ref().map(|b| Component { compatibility: compatibility.clone(), bytes: b.len() as u64 }),
        compute: compute_ready.as_ref().map(|b| Component { compatibility, bytes: b.len() as u64 }),
    };
    let encoded = super::warm_replay::receipt_bytes(&receipt).ok_or("Encoding pipeline library receipt")?;
    super::pipeline_library::write_atomic(&receipt_path, &encoded).map_err(|e| e.to_string())?;
    if graphics_ready.is_some() { let _ = std::fs::remove_file(graphics_pending); }
    if compute_ready.is_some() { let _ = std::fs::remove_file(compute_pending); }
    *READY.lock().unwrap() = Some(Ready {
        graphics: graphics_ready,
        compute: compute_ready,
        driver,
        migration: None,
    });
    Ok(())
}

#[cfg(test)]
mod tests;

//! A recipe can be left on disk only after a successful replay identified every
//! native blob it used. The render device still creates the live PSO on first use.
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Interrupted writes or a damaged index fall back to ordinary preparation.
pub(crate) fn read_receipt<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    read_receipt_checked(path).ok().flatten()
}

fn is_transient_io_error(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::PermissionDenied
        || matches!(err.raw_os_error(), Some(5 | 32 | 33))
}

/// Read and verify a checksummed JSON receipt, distinguishing missing or corrupt files
/// (`Ok(None)`) from I/O errors (`Err(e)`) so callers do not overwrite valid on-disk state
/// after a transient sharing/permission error.
fn read_receipt_checked<T: serde::de::DeserializeOwned>(path: &Path) -> std::io::Result<Option<T>> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let Some((checksum, payload)) = bytes.split_at_checked(8) else {
        return Ok(None);
    };
    if checksum != crate::gpu::shader::fnv64(payload).to_le_bytes() {
        return Ok(None);
    }
    Ok(serde_json::from_slice(payload).ok())
}

fn read_receipt_with_retry<T: serde::de::DeserializeOwned>(path: &Path) -> std::io::Result<Option<T>> {
    const BACKOFF_MS: [u64; 4] = [10, 20, 35, 50];
    for attempt in 0..=BACKOFF_MS.len() {
        match read_receipt_checked(path) {
            Ok(v) => return Ok(v),
            Err(e) if attempt < BACKOFF_MS.len() && is_transient_io_error(&e) => {
                std::thread::sleep(std::time::Duration::from_millis(BACKOFF_MS[attempt]));
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

fn open_lock_file(path: &Path) -> std::io::Result<std::fs::File> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path.with_extension("lock"))
}

fn write_receipt_atomic<T: Serialize>(path: &Path, receipt: &T) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

    let bytes = receipt_bytes(receipt)
        .ok_or_else(|| std::io::Error::other("could not serialize verified recipe index"))?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let pid = std::process::id();
    let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!(
        "{}.{pid}.{seq}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("receipt"),
    ));
    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        if let Err(e) = file.write_all(&bytes) {
            drop(file);
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    }
    const BACKOFF_MS: [u64; 4] = [10, 20, 35, 50];
    let mut last_err = None;
    for attempt in 0..=BACKOFF_MS.len() {
        match std::fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(e) if attempt < BACKOFF_MS.len() && is_transient_io_error(&e) => {
                last_err = Some(e);
                std::thread::sleep(std::time::Duration::from_millis(BACKOFF_MS[attempt]));
            }
            Err(e) => {
                last_err = Some(e);
                break;
            }
        }
    }
    let _ = std::fs::remove_file(&tmp);
    Err(last_err.unwrap_or_else(|| std::io::Error::other("could not replace verified recipe index")))
}

pub(crate) fn write_receipt<T: Serialize>(path: &Path, receipt: &T) -> bool {
    let Some(bytes) = receipt_bytes(receipt) else { return false };
    crate::hle::d3d12x::real::driver_cache::write(path, &bytes)
}

pub(crate) fn receipt_bytes<T: Serialize>(receipt: &T) -> Option<Vec<u8>> {
    let mut bytes = vec![0; 8];
    if serde_json::to_writer(&mut bytes, receipt).is_err() { return None; }
    let checksum = crate::gpu::shader::fnv64(&bytes[8..]).to_le_bytes();
    bytes[..8].copy_from_slice(&checksum);
    Some(bytes)
}

pub(crate) type Stamp = [u64; 3];
pub(crate) type Inventory = HashMap<String, Stamp>;

fn stamp(m: &std::fs::Metadata) -> Option<Stamp> {
    (m.is_file() && m.len() != 0 && m.file_attributes() & 0x400 == 0).then(|| [m.len(), m.creation_time(), m.last_write_time()])
}

pub(crate) fn driver_files(dir: &Path) -> Option<Inventory> {
    let mut files = Inventory::new();
    for e in std::fs::read_dir(dir).ok()? {
        let e = e.ok()?;
        let m = e.metadata().ok()?;
        if m.file_attributes() & 0x400 != 0 { continue; }
        let Some(stamp) = stamp(&m) else { continue };
        if let Ok(name) = e.file_name().into_string() {
            if name.ends_with(".pso") { files.insert(name, stamp); }
        }
    }
    Some(files)
}
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct File { name: String, stamp: Stamp }
type Recipes = HashMap<u64, Vec<File>>;

#[derive(Clone, Default)]
pub(super) struct Capture {
    files: Vec<File>,
    direct_mesh: bool,
}

thread_local! { static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) }; }

pub(super) fn capture(f: impl FnOnce() -> bool) -> (bool, Capture) {
    CAPTURE.with(|slot| { *slot.borrow_mut() = Some(Capture::default()); });
    let success = f();
    let captured = CAPTURE.with(|slot| slot.take().unwrap_or_default());
    (success, captured)
}

/// Evidence for this replay only. Never infer the route from the blob count or settings.
pub(crate) fn direct_mesh_replayed() {
    CAPTURE.with(|slot| {
        if let Some(captured) = slot.borrow_mut().as_mut() {
            captured.direct_mesh = true;
        }
    });
}

/// Record only bytes accepted by the native driver that still occupy this cache file.
pub(crate) fn accepted(path: Option<&Path>, bytes: &[u8]) {
    CAPTURE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(captured) = slot.as_mut() else { return };
        let verified = || {
            let path = path?;
            let before = stamp(&path.metadata().ok()?)?;
            if before[0] != bytes.len() as u64 || std::fs::read(path).ok()?.as_slice() != bytes { return None; }
            if stamp(&path.metadata().ok()?)? != before { return None; }
            Some(File { name: path.file_name()?.to_str()?.to_owned(), stamp: before })
        };
        if let Some(file) = verified() { captured.files.push(file); }
    });
}

const CHECKPOINT_BATCH: usize = 32;

struct IndexState {
    entries: Recipes,
    pending: Recipes,
    failed_at: usize,
}

pub(super) struct Index {
    path: PathBuf,
    state: Mutex<IndexState>,
}

impl Index {
    pub(super) fn open(dir: &Path, known: &Inventory, key: u64, windows: u32) -> Option<Self> {
        let path = dir.join(format!("warm-recipes-v3-{key:016x}-{windows:02x}.bin"));
        let _shared_lock = open_lock_file(&path).ok().and_then(|f| f.lock_shared().ok().map(|()| f));
        let mut entries: Recipes = read_receipt_with_retry(&path).ok().flatten().unwrap_or_default();
        drop(_shared_lock);
        entries.retain(|_, files| !files.is_empty() && files.iter().all(|f| known.get(&f.name) == Some(&f.stamp)));
        Some(Self {
            path,
            state: Mutex::new(IndexState {
                entries,
                pending: Recipes::new(),
                failed_at: 0,
            }),
        })
    }

    pub(super) fn can_defer(&self, hash: u64) -> bool {
        self.state.lock().unwrap().entries.contains_key(&hash)
    }

    pub(super) fn add(&self, hash: u64, captured: Capture, mesh: bool) {
        let Capture { files, direct_mesh } = captured;
        if direct_mesh && !mesh { return; }
        let complete = if mesh && !direct_mesh {
            let is_gfx = |name: &str| name.starts_with("gfx-") || name.starts_with("tp-ms-");
            files.len() == 2
                && files.iter().any(|f| is_gfx(&f.name))
                && files.iter().any(|f| !is_gfx(&f.name) && f.name.ends_with(".pso"))
        } else {
            files.len() == 1 && files[0].name.starts_with("gfx-")
        };
        if !complete {
            return;
        }
        let mut state = self.state.lock().unwrap();
        state.entries.insert(hash, files.clone());
        state.pending.insert(hash, files);
        if state.pending.len() >= state.failed_at + CHECKPOINT_BATCH {
            self.flush(&mut state);
        }
    }

    pub(super) fn save(&self) {
        let mut state = self.state.lock().unwrap();
        if !state.pending.is_empty() {
            self.flush(&mut state);
        }
    }

    fn flush(&self, state: &mut IndexState) {
        if let Err(e) = self.merge_and_save(state) {
            state.failed_at = state.pending.len();
            crate::xlog_warn!("PSO preparation: could not save the verified recipe index: {e}");
        }
    }

    fn merge_and_save(&self, state: &mut IndexState) -> std::io::Result<()> {
        // Lock a separate file: atomic replacement changes the receipt's file identity.
        let lock = open_lock_file(&self.path)?;
        lock.lock()?;
        let mut merged: Recipes = read_receipt_with_retry(&self.path)?.unwrap_or_default();
        // Union disk_entries ∪ state.entries ∪ state.pending: preserve already-known validated
        // entries even if disk was missing/corrupt, prefer freshly observed disk entries over
        // older local entries, and let this worker's newly verified pending entries win.
        for (&k, v) in &state.entries {
            merged.entry(k).or_insert_with(|| v.clone());
        }
        for (&k, v) in &state.pending {
            merged.insert(k, v.clone());
        }
        write_receipt_atomic(&self.path, &merged)?;
        state.pending.clear();
        state.failed_at = 0;
        Ok(())
    }
}

pub(super) fn native_key(dev: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> Option<u64> {
    let gpu = crate::hle::d3d12x::real::preparation_driver_cache_scope(dev).digest()?;
    let translation = crate::gpu::recomp::pso::translation_cache_identity();
    if translation == 0 || !crate::hle::d3d12x::real::driver_cache::enabled() { return None; }
    let cache = std::path::absolute(crate::gpu::recomp::dxc::cache_dir()).ok()?;
    Some(super::warm_blobs::digest(&(env!("UCL_NATIVE_PREPARATION_ID"), gpu, translation, cache, super::warm_settings_key())))
}

// The same guest recipe may need either a compact one-pass link or two passes.
// Neither direct-mesh mode can trust a receipt written before this distinction.
fn graphics_scope(native: u64, direct: bool, compact: bool) -> u64 {
    if !direct { return native; }
    super::warm_blobs::digest(&("mesh-link-v1", native, compact))
}

pub(super) fn graphics_native_key(dev: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> Option<u64> {
    let native = native_key(dev)?;
    Some(graphics_scope(
        native,
        crate::gpu::recomp::direct_mesh_wanted(),
        crate::gpu::dxil::lower_direct_mesh::direct_mesh_compact_link_wanted(),
    ))
}

#[cfg(test)]
mod tests;

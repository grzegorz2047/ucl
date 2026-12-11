//! Successful temporary-device validations. Live PSO creation on the render device
//! still supplies the driver blob and retries normally if the driver refuses it.
use std::collections::{hash_map::DefaultHasher, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

pub(super) fn digest(value: &impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

pub(super) fn stamp(path: &Path, layout: u64, blob: &[u8]) -> [u64; 3] {
    [digest(&path.file_name()), layout, digest(&blob)]
}

pub(super) struct Verified {
    path: PathBuf,
    keys: Mutex<Entries>,
}

#[derive(Default)]
struct Entries {
    known: HashSet<[u64; 3]>,
    unsaved: usize,
    failed_at: usize,
}

fn read_keys(path: &Path) -> Option<HashSet<[u64; 3]>> {
    let bytes = std::fs::read(path).ok()?;
    let (checksum, body) = bytes.split_at_checked(8)?;
    if body.len() % 24 != 0 || checksum != digest(&body).to_le_bytes() { return None; }
    Some(body.chunks_exact(24).map(|row| {
        std::array::from_fn(|i| u64::from_le_bytes(row[i*8..i*8+8].try_into().unwrap()))
    }).collect())
}

fn legacy_path(dir: &Path, native: u64, slice: &str) -> PathBuf {
    let key = digest(&(native, slice));
    dir.join(format!("verified-compute-v1-{key:016x}.bin"))
}

impl Verified {
    pub(super) fn for_device(dev: &ID3D12Device) -> Option<Self> {
        let native = super::warm_replay::native_key(dev)?;
        Some(Self::open(&crate::gpu::recomp::dxc::cache_dir(), native))
    }

    fn open(dir: &Path, native: u64) -> Self {
        let path = dir.join(format!("verified-compute-v2-{native:016x}.bin"));
        let mut entries = Entries::default();
        if let Some(keys) = read_keys(&path) {
            entries.known = keys;
        } else {
            // v1 hashed the worker slice into the filename. Only import this native identity.
            for count in 1..=32 {
                for i in 0..count {
                    let old = legacy_path(dir, native, &format!("{i}/{count}"));
                    if let Some(keys) = read_keys(&old) { entries.known.extend(keys); }
                }
            }
            if let Some(keys) = read_keys(&legacy_path(dir, native, "")) { entries.known.extend(keys); }
            entries.unsaved = entries.known.len();
        }
        Self { path, keys: Mutex::new(entries) }
    }

    pub(super) fn contains(&self, stamp: &[u64; 3]) -> bool {
        self.keys.lock().unwrap().known.contains(stamp)
    }

    pub(super) fn record(&self, stamp: [u64; 3]) {
        let mut entries = self.keys.lock().unwrap();
        if entries.known.insert(stamp) {
            entries.unsaved += 1;
            if entries.unsaved >= entries.failed_at + 64 { self.flush(&mut entries); }
        }
    }

    pub(super) fn save(&self) {
        let mut entries = self.keys.lock().unwrap();
        if entries.unsaved > 0 { self.flush(&mut entries); }
    }

    fn flush(&self, entries: &mut Entries) {
        if let Err(e) = self.merge_and_save(entries) {
            entries.failed_at = entries.unsaved;
            crate::xlog_warn!("Shader preparation: could not save verified compute blob list: {e}");
        }
    }

    fn merge_and_save(&self, entries: &mut Entries) -> std::io::Result<()> {
        // Lock a separate file: atomic replacement changes the receipt's file identity.
        std::fs::create_dir_all(self.path.parent().unwrap())?;
        let lock = std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true)
            .open(self.path.with_extension("lock"))?;
        lock.lock()?;
        if let Some(saved) = read_keys(&self.path) { entries.known.extend(saved); }
        let mut data = vec![0; 8];
        data.reserve(24 * entries.known.len());
        for row in &entries.known {
            for v in row { data.extend_from_slice(&v.to_le_bytes()); }
        }
        let sum = digest(&&data[8..]).to_le_bytes();
        data[..8].copy_from_slice(&sum);
        if !crate::hle::d3d12x::real::driver_cache::write(&self.path, &data) {
            return Err(std::io::Error::other("could not replace receipt"));
        }
        entries.unsaved = 0;
        entries.failed_at = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests;

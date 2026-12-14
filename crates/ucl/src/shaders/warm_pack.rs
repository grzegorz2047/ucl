//! Skip re-emitting graphics stages when their successful pack pass still has all its DXIL.
use super::{warm_blobs::digest, warm_replay::{read_receipt, write_receipt}};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

type Stamp = [u64; 3];

#[derive(Default, Serialize, Deserialize)]
struct Receipt {
    stages: BTreeMap<usize, Vec<u64>>,
    outputs: BTreeMap<u64, Stamp>,
}

fn inventory(cache: &Path) -> Option<BTreeMap<u64, Stamp>> {
    let mut outputs = BTreeMap::new();
    for entry in std::fs::read_dir(cache).ok()? {
        let entry = entry.ok()?;
        let path = entry.path();
        if path.extension().is_none_or(|ext| ext != "dxil") { continue; }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { continue };
        if stem.len() != 16 { continue; }
        let Ok(key) = u64::from_str_radix(stem, 16) else { continue };
        let m = entry.metadata().ok()?;
        if m.is_file() && m.file_attributes() & 0x400 == 0 {
            outputs.insert(key, [m.len(), m.creation_time(), m.last_write_time()]);
        }
    }
    Some(outputs)
}

impl Receipt {
    // Keep the pack/ABI/driver key as the outer boundary. Inside that boundary each
    // graphics record must still have *all* its dependencies, including shared stages.
    fn verified(mut self, count: usize, files: &BTreeMap<u64, Stamp>) -> Option<Self> {
        if self.stages.last_key_value().is_some_and(|(&i, _)| i >= count) {
            return None;
        }
        self.outputs.retain(|key, stamp| stamp[0] > 0 && files.get(key) == Some(stamp));
        self.stages.retain(|_, deps| !deps.is_empty() && deps.iter().all(|key| self.outputs.contains_key(key)));
        (!self.stages.is_empty()).then_some(self)
    }

    fn add(&mut self, index: usize, stages: &[(u64, u64)], files: &BTreeMap<u64, Stamp>) {
        if stages.is_empty() || stages.iter().any(|&(key, len)| len == 0 || !files.get(&key).is_some_and(|s| s[0] == len)) {
            return;
        }
        let mut deps = Vec::with_capacity(stages.len());
        for &(key, _) in stages {
            self.outputs.insert(key, files[&key]);
            deps.push(key);
        }
        self.stages.insert(index, deps);
    }
}

pub(super) struct Stages {
    cache: PathBuf,
    path: PathBuf,
    prior: Option<Receipt>,
    fresh: Mutex<Vec<(usize, Vec<(u64, u64)>)>>,
}

impl Stages {
    pub(super) fn open(native: u64, data: &[u8], count: usize, windows: u32, split: bool, graphics_split: bool) -> Option<Self> {
        let cache = crate::gpu::recomp::dxc::cache_dir();
        let key = digest(&(native, digest(&data), count, windows, split, graphics_split));
        // v1 did not record dependencies. Rebuild the receipt once, retaining the DXIL files.
        let path = cache.join(format!("pack-stages-v2-{key:016x}.bin"));
        let prior = read_receipt::<Receipt>(&path).and_then(|r| r.verified(count, &inventory(&cache)?));
        if let Some(r) = &prior {
            crate::xlog_info!("Shader preparation: reusing verified DXIL for {} graphics records in the pack", r.stages.len());
        }
        Some(Self { cache, path, prior, fresh: Mutex::default() })
    }

    pub(super) fn covered(&self, i: usize) -> bool {
        self.prior.as_ref().is_some_and(|r| r.stages.contains_key(&i))
    }

    pub(super) fn record(&self, index: usize, outputs: Vec<(u64, u64)>) {
        if !outputs.is_empty() { self.fresh.lock().unwrap().push((index, outputs)); }
    }

    pub(super) fn save(self) {
        let newly = self.fresh.into_inner().unwrap();
        if newly.is_empty() { return; }
        let Some(files) = inventory(&self.cache) else { return };
        // Re-check old stamps before adding rebuilt stages with the same keys.
        let mut receipt = self.prior.and_then(|r| r.verified(usize::MAX, &files)).unwrap_or_default();
        for (index, stages) in newly {
            receipt.add(index, &stages, &files);
        }
        if !receipt.stages.is_empty() { write_receipt(&self.path, &receipt); }
    }
}

#[cfg(test)]
mod tests;

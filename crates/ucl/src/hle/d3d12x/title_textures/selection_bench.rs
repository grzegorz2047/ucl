//! The benchmark of choosing the textures to upload.
use super::*;

#[cfg(feature = "texture-selection-bench")]
#[derive(Clone, Copy)]
pub enum TextureSelectionScenario {
    Empty,
    SparsePending,
    AllPending,
    AllGpuWritten,
    OneDirty,
    SparseDirty,
    DenseDirty,
    MixedAliases,
}

#[cfg(feature = "texture-selection-bench")]
pub(super) struct TextureSelectionBenchEntry {
    pub(super) src: usize,
    pub(super) size: usize,
    pub(super) cpu_backed: bool,
    pub(super) pending: bool,
    pub(super) gpu_written: bool,
}

/// CPU-only model of the exact selection predicate and table lock. It deliberately excludes COM
/// retention and uploads: the benchmark separates scan/convoy cost from those Windows operations.
#[cfg(feature = "texture-selection-bench")]
pub struct TextureSelectionBench {
    pub(super) entries: Mutex<BTreeMap<usize, TextureSelectionBenchEntry>>,
    pub(super) dirty: Vec<usize>,
    pub(super) pending: std::sync::atomic::AtomicUsize,
}

#[cfg(feature = "texture-selection-bench")]
impl TextureSelectionBench {
    pub(super) const PAGE: usize = 0x1000;

    pub fn new(count: usize, scenario: TextureSelectionScenario) -> Self {
        let base = 0x1000_0000usize;
        let mut entries = BTreeMap::new();
        let mut pending = 0;
        for i in 0..count {
            let aliased = matches!(scenario, TextureSelectionScenario::MixedAliases) && i % 16 == 1;
            let alias_group = i - aliased as usize;
            let src = base + alias_group * 2 * Self::PAGE;
            let cpu_backed = !matches!(scenario, TextureSelectionScenario::MixedAliases) || i % 8 != 4;
            let is_pending = matches!(scenario, TextureSelectionScenario::AllPending)
                || matches!(scenario, TextureSelectionScenario::SparsePending) && i % 64 == 0
                || matches!(scenario, TextureSelectionScenario::MixedAliases) && i % 127 == 0;
            let gpu_written = matches!(scenario, TextureSelectionScenario::AllGpuWritten)
                || matches!(scenario, TextureSelectionScenario::MixedAliases) && i % 11 == 0;
            pending += is_pending as usize;
            entries.insert(i + 1, TextureSelectionBenchEntry {
                src,
                size: Self::PAGE + (alias_group % 3) * Self::PAGE,
                cpu_backed,
                pending: is_pending,
                gpu_written,
            });
        }
        let pages = match scenario {
            TextureSelectionScenario::Empty | TextureSelectionScenario::SparsePending | TextureSelectionScenario::AllPending => 0,
            TextureSelectionScenario::OneDirty => 1,
            TextureSelectionScenario::AllGpuWritten | TextureSelectionScenario::SparseDirty | TextureSelectionScenario::MixedAliases => 64,
            TextureSelectionScenario::DenseDirty => 4096,
        };
        let stride = if matches!(scenario, TextureSelectionScenario::DenseDirty) { 1 } else { 31 };
        let mut dirty: Vec<_> = (0..pages).map(|i| base + i * stride * Self::PAGE).collect();
        dirty.sort_unstable();
        Self { entries: Mutex::new(entries), dirty, pending: std::sync::atomic::AtomicUsize::new(pending) }
    }

    #[inline(never)]
    pub fn scan(&self) -> (usize, usize) {
        if self.dirty.is_empty() && self.pending.load(Ordering::Relaxed) == 0 {
            return (0, 0);
        }
        let entries = self.entries.lock().unwrap();
        let mut matches = 0usize;
        let mut checksum = 0usize;
        for (&resource, entry) in entries.iter() {
            if texture_needs_upload(
                entry.cpu_backed,
                entry.pending,
                entry.gpu_written,
                || {
                    let i = self.dirty.partition_point(|&p| p + Self::PAGE <= entry.src);
                    self.dirty.get(i).is_some_and(|&p| p < entry.src + entry.size)
                },
            ) {
                matches += 1;
                checksum ^= resource;
            }
        }
        (matches, checksum)
    }
}

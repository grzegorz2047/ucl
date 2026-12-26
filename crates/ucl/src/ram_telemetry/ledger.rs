//! Platform-neutral RAM telemetry ledger: disjoint virtual-address owner attribution,
//! 64 KiB block-generation `KnownResidentTracker`, non-additive subcounts, and running owner
//! statistics (reusable across PC RAM and PS5 direct-memory backends).

use std::collections::{BTreeMap, HashSet};

use crate::hle::d3d12x::memory_report::va_sweep::{merge_intervals, split_against_mask};

use super::win32::{is_driver_nocache_or_wc_protect, BLOCK_BYTES, PAGE_BYTES};

const TOP_OTHER_BASES_LIMIT: usize = 16;

/// Explicit disclaimer clarifying that VA-walk attribution partitions committed/mapped virtual
/// address ranges/pages, NOT deduplicated underlying physical pages (e.g. separate `MEM_MAPPED`
/// views of the same section are accounted at each mapped VA).
pub(crate) const VA_ACCOUNTING_NOTE: &str = "va_ranges_not_deduplicated_physical_pages";

/// Platform-neutral classification of a virtual-memory region's backing type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VaKind {
    Private,
    Mapped,
    Image,
    Other,
}

/// Platform-neutral metadata for one committed or reserved VA region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VaRegionInput {
    pub base: usize,
    pub alloc_base: usize,
    pub size: usize,
    pub is_commit: bool,
    pub kind: VaKind,
    pub protect: u32,
}

/// Disjoint virtual-address owner buckets.
///
/// Order defines precedence when known-owner registry spans overlap on the same virtual address:
/// each committed VA range is attributed to **at most one** owner. Note that this is VA-range
/// accounting, not physical PFN deduplication — separate mapped VAs backed by the same shared
/// section remain distinct VA ranges; heap/DXGI/cache breakdowns live in `Subcounts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum OwnerId {
    UmaCommitted = 0,
    SparseCpuCopy = 1,
    UmaOtherAperture = 2,
    KernelxGpuFallback = 3,
    KernelxCpuPlain = 4,
    KernelxPhysPool = 5,
    TitleXmemHook = 6,
    MappedNvDxcache = 7,
    MappedOther = 8,
    ImageModules = 9,
    DriverNocacheHeaps = 10,
    DriverOrHeapOther = 11,
}

impl OwnerId {
    pub(crate) const COUNT: usize = 12;

    pub(crate) const ALL: [OwnerId; Self::COUNT] = [
        Self::UmaCommitted,
        Self::SparseCpuCopy,
        Self::UmaOtherAperture,
        Self::KernelxGpuFallback,
        Self::KernelxCpuPlain,
        Self::KernelxPhysPool,
        Self::TitleXmemHook,
        Self::MappedNvDxcache,
        Self::MappedOther,
        Self::ImageModules,
        Self::DriverNocacheHeaps,
        Self::DriverOrHeapOther,
    ];

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::UmaCommitted => "uma_committed",
            Self::SparseCpuCopy => "sparse_cpu_copy",
            Self::UmaOtherAperture => "uma_other_aperture",
            Self::KernelxGpuFallback => "kernelx_gpu_fallback",
            Self::KernelxCpuPlain => "kernelx_cpu_plain",
            Self::KernelxPhysPool => "kernelx_phys_pool",
            Self::TitleXmemHook => "title_xmem_hook",
            Self::MappedNvDxcache => "mapped_nv_dxcache",
            Self::MappedOther => "mapped_other",
            Self::ImageModules => "image_modules",
            Self::DriverNocacheHeaps => "driver_nocache_heaps",
            Self::DriverOrHeapOther => "driver_or_heap_other",
        }
    }

    /// Whether this owner's pages are write-watched by UCL so CPU-idle duration can be measured
    /// directly without fabricating idle bytes.
    pub(crate) const fn tracks_cpu_writes(self) -> bool {
        matches!(
            self,
            Self::UmaCommitted | Self::SparseCpuCopy | Self::KernelxGpuFallback
        )
    }
}

/// Known address ranges collected from UCL registries (`(base, len)` pairs).
#[derive(Clone, Debug, Default)]
pub(crate) struct KnownOwnerRanges {
    pub uma_committed: Vec<(usize, usize)>,
    pub sparse_cpu_copy: Vec<(usize, usize)>,
    pub uma_aperture: Vec<(usize, usize)>,
    pub kernelx_gpu_fallback: Vec<(usize, usize)>,
    pub kernelx_cpu_plain: Vec<(usize, usize)>,
    pub kernelx_phys_pool: Vec<(usize, usize)>,
    pub title_xmem_hook: Vec<(usize, usize)>,
}

/// Summary of an unattributed private `DriverOrHeapOther` allocation base (address-only, zero paths).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OtherAllocBase {
    pub alloc_base: usize,
    pub committed_bytes: u64,
    pub regions: u32,
    pub dominant_protect: u32,
    pub ws_sample: Option<super::base_ws::BaseSample>,
}

/// Sorted, disjoint half-open `[start, end) -> OwnerId` lookup table for O(log N) VA attribution.
#[derive(Clone, Debug, Default)]
pub(crate) struct OwnerIntervalMap {
    /// Sorted, non-overlapping `(start, end, owner)` entries.
    entries: Vec<(usize, usize, OwnerId)>,
}

impl OwnerIntervalMap {
    pub(crate) fn from_unsorted(mut entries: Vec<(usize, usize, OwnerId)>) -> Self {
        entries.retain(|&(s, e, _)| s < e);
        entries.sort_unstable_by_key(|&(s, e, _)| (s, e));
        // Coalesce adjacent spans with the same owner.
        let mut merged: Vec<(usize, usize, OwnerId)> = Vec::with_capacity(entries.len());
        for (s, e, owner) in entries {
            if let Some(last) = merged.last_mut() {
                if last.2 == owner && s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e, owner));
        }
        Self { entries: merged }
    }

    /// Look up the unique owner of virtual address `va` in O(log N).
    pub(crate) fn owner_of(&self, va: usize) -> OwnerId {
        let idx = self.entries.partition_point(|&(_, end, _)| end <= va);
        if let Some(&(start, end, owner)) = self.entries.get(idx) {
            if va >= start && va < end {
                return owner;
            }
        }
        OwnerId::DriverOrHeapOther
    }

    /// Return `(base, len)` committed ranges belonging to `owner`.
    pub(crate) fn ranges_for(&self, owner: OwnerId) -> Vec<(usize, usize)> {
        self.entries
            .iter()
            .filter_map(|&(s, e, o)| (o == owner && e > s).then_some((s, e - s)))
            .collect()
    }
}

/// Output of one disjoint VA-partition pass.
///
/// All byte totals represent committed/mapped virtual address ranges (`VA_ACCOUNTING_NOTE`),
/// not deduplicated underlying physical pages.
#[derive(Clone, Debug, Default)]
pub(crate) struct VaPartition {
    pub va_commit_private_bytes: u64,
    /// Total committed `MEM_MAPPED` virtual address range bytes (separate mapped VAs of the same
    /// file/section are counted per VA view, not physically deduplicated).
    pub va_mapped_bytes: u64,
    pub va_commit_image_bytes: u64,
    pub va_commit_other_bytes: u64,
    pub committed_by_owner: [u64; OwnerId::COUNT],
    pub intervals: OwnerIntervalMap,
    pub top_other_bases: Vec<OtherAllocBase>,
}

impl VaPartition {
    /// Percentage of total private VA commit left in `DriverOrHeapOther`.
    pub(crate) fn other_commit_pct(&self) -> Option<f64> {
        if self.va_commit_private_bytes == 0 {
            return None;
        }
        let other = self.committed_by_owner[OwnerId::DriverOrHeapOther as usize];
        Some((other as f64 / self.va_commit_private_bytes as f64) * 100.0)
    }
}

/// Partition committed VA regions into strictly disjoint per-owner VA intervals so overlapping
/// known-owner spans on the same VA are attributed once and the sum across private owners equals
/// `va_commit_private_bytes`. Separate mapped VAs sharing physical backing remain distinct VA ranges.
pub(crate) fn partition_va_regions(
    regions: &[VaRegionInput],
    known: &KnownOwnerRanges,
    nv_dxcache_alloc_bases: &HashSet<usize>,
    mut bases: Option<&mut super::base_ws::Collector>,
) -> VaPartition {
    let uma_committed_iv = merge_intervals(&known.uma_committed);
    let sparse_cpu_iv = merge_intervals(&known.sparse_cpu_copy);
    let uma_aperture_iv = merge_intervals(&known.uma_aperture);
    let gpu_fb_iv = merge_intervals(&known.kernelx_gpu_fallback);
    let cpu_plain_iv = merge_intervals(&known.kernelx_cpu_plain);
    let phys_pool_iv = merge_intervals(&known.kernelx_phys_pool);
    let xmem_hook_iv = merge_intervals(&known.title_xmem_hook);

    let mut out = VaPartition::default();
    let mut owned_spans: Vec<(usize, usize, OwnerId)> = Vec::with_capacity(regions.len() * 2);

    #[derive(Default)]
    struct BaseAcc {
        committed: u64,
        regions: u32,
        largest_slice: u64,
        dominant_protect: u32,
    }
    let mut other_by_base: BTreeMap<usize, BaseAcc> = BTreeMap::new();

    // Helper: extract overlap of `rem` against `mask` via `va_sweep::split_against_mask`,
    // attributing every overlapping slice strictly once to `owner`.
    let claim = |rem: &[(usize, usize)],
                 mask: &[(usize, usize)],
                 owner: OwnerId,
                 committed_by_owner: &mut [u64; OwnerId::COUNT],
                 owned_spans: &mut Vec<(usize, usize, OwnerId)>|
     -> Vec<(usize, usize)> {
        if rem.is_empty() || mask.is_empty() {
            return rem.to_vec();
        }
        let (ov, remainder) = split_against_mask(rem, mask);
        if ov > 0 {
            let (_, claimed) = split_against_mask(rem, &remainder);
            for (s, e) in claimed {
                owned_spans.push((s, e, owner));
            }
            committed_by_owner[owner as usize] =
                committed_by_owner[owner as usize].saturating_add(ov);
        }
        remainder
    };

    for &reg in regions {
        if !reg.is_commit || reg.size == 0 {
            continue;
        }
        let end = reg.base.saturating_add(reg.size);
        if end <= reg.base {
            continue;
        }
        let bytes = (end - reg.base) as u64;
        match reg.kind {
            VaKind::Private => {
                out.va_commit_private_bytes = out.va_commit_private_bytes.saturating_add(bytes);
                let rem = vec![(reg.base, end)];
                let rem = claim(
                    &rem,
                    &uma_committed_iv,
                    OwnerId::UmaCommitted,
                    &mut out.committed_by_owner,
                    &mut owned_spans,
                );
                let rem = claim(
                    &rem,
                    &sparse_cpu_iv,
                    OwnerId::SparseCpuCopy,
                    &mut out.committed_by_owner,
                    &mut owned_spans,
                );
                let rem = claim(
                    &rem,
                    &uma_aperture_iv,
                    OwnerId::UmaOtherAperture,
                    &mut out.committed_by_owner,
                    &mut owned_spans,
                );
                let rem = claim(
                    &rem,
                    &gpu_fb_iv,
                    OwnerId::KernelxGpuFallback,
                    &mut out.committed_by_owner,
                    &mut owned_spans,
                );
                let rem = claim(
                    &rem,
                    &cpu_plain_iv,
                    OwnerId::KernelxCpuPlain,
                    &mut out.committed_by_owner,
                    &mut owned_spans,
                );
                let rem = claim(
                    &rem,
                    &phys_pool_iv,
                    OwnerId::KernelxPhysPool,
                    &mut out.committed_by_owner,
                    &mut owned_spans,
                );
                let rem = claim(
                    &rem,
                    &xmem_hook_iv,
                    OwnerId::TitleXmemHook,
                    &mut out.committed_by_owner,
                    &mut owned_spans,
                );
                let is_driver_nocache = is_driver_nocache_or_wc_protect(reg.protect);
                let fallback_owner = if is_driver_nocache {
                    OwnerId::DriverNocacheHeaps
                } else {
                    OwnerId::DriverOrHeapOther
                };
                let mut unknown_bytes = 0u64;
                for (s, e) in rem {
                    if !is_driver_nocache {
                        if let Some(c) = bases.as_deref_mut() {
                            c.span(reg.alloc_base, s, e);
                        }
                    }
                    owned_spans.push((s, e, fallback_owner));
                    unknown_bytes = unknown_bytes.saturating_add((e - s) as u64);
                }
                if unknown_bytes > 0 {
                    out.committed_by_owner[fallback_owner as usize] = out
                        .committed_by_owner[fallback_owner as usize]
                        .saturating_add(unknown_bytes);
                    if !is_driver_nocache {
                        let acc = other_by_base.entry(reg.alloc_base).or_default();
                        acc.committed = acc.committed.saturating_add(unknown_bytes);
                        acc.regions = acc.regions.saturating_add(1);
                        if unknown_bytes >= acc.largest_slice {
                            acc.largest_slice = unknown_bytes;
                            acc.dominant_protect = reg.protect;
                        }
                    }
                }
            }
            VaKind::Mapped => {
                // VA-walk accounting: sums committed `MEM_MAPPED` virtual address spans (separate
                // mapped VAs of the same section/cache are counted per VA view, not physically
                // deduplicated by PFN).
                out.va_mapped_bytes = out.va_mapped_bytes.saturating_add(bytes);
                let owner = if nv_dxcache_alloc_bases.contains(&reg.alloc_base) {
                    OwnerId::MappedNvDxcache
                } else {
                    OwnerId::MappedOther
                };
                out.committed_by_owner[owner as usize] =
                    out.committed_by_owner[owner as usize].saturating_add(bytes);
                owned_spans.push((reg.base, end, owner));
            }
            VaKind::Image => {
                out.va_commit_image_bytes = out.va_commit_image_bytes.saturating_add(bytes);
                out.committed_by_owner[OwnerId::ImageModules as usize] =
                    out.committed_by_owner[OwnerId::ImageModules as usize].saturating_add(bytes);
                owned_spans.push((reg.base, end, OwnerId::ImageModules));
            }
            VaKind::Other => {
                out.va_commit_other_bytes = out.va_commit_other_bytes.saturating_add(bytes);
                out.committed_by_owner[OwnerId::DriverOrHeapOther as usize] = out
                    .committed_by_owner[OwnerId::DriverOrHeapOther as usize]
                    .saturating_add(bytes);
                owned_spans.push((reg.base, end, OwnerId::DriverOrHeapOther));
            }
        }
    }

    let mut top_other: Vec<OtherAllocBase> = other_by_base
        .into_iter()
        .map(|(alloc_base, acc)| OtherAllocBase {
            alloc_base,
            committed_bytes: acc.committed,
            regions: acc.regions,
            dominant_protect: acc.dominant_protect,
            ws_sample: None,
        })
        .collect();
    top_other.sort_unstable_by(|a, b| {
        b.committed_bytes
            .cmp(&a.committed_bytes)
            .then_with(|| a.alloc_base.cmp(&b.alloc_base))
    });
    top_other.truncate(TOP_OTHER_BASES_LIMIT);
    if let Some(c) = bases {
        c.select(&top_other);
    }
    out.top_other_bases = top_other;
    out.intervals = OwnerIntervalMap::from_unsorted(owned_spans);
    out
}

/// Classification of a single working-set addition reported by `WsWatch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WsFaultKind {
    /// First time this 4 KiB page entered the working set in its current 64 KiB allocation
    /// generation (demand-zero or initial commit fault).
    InitialWsAddition,
    /// This 4 KiB page was already observed resident in the current 64 KiB allocation generation,
    /// then evicted and faulted back in — the real eviction cost.
    EvictedRefaultKnownResident,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BlockResidency {
    #[cfg_attr(not(test), allow(dead_code))]
    generation: u64,
    /// Bit `i` set => 4 KiB page `i` (`0..16`) inside this 64 KiB block is known to have been
    /// resident during `generation`.
    known_pages: u16,
}

/// 64 KiB block-generation tracker synced with `kernelx::memory_changes`.
///
/// Separates initial working-set additions from genuine evicted re-faults of pages already known
/// to have been resident in the same allocation generation.
#[derive(Clone, Debug, Default)]
pub(crate) struct KnownResidentTracker {
    global_gen: u64,
    blocks: BTreeMap<usize, BlockResidency>,
}

impl KnownResidentTracker {
    pub(crate) fn new() -> Self {
        Self {
            global_gen: 1,
            blocks: BTreeMap::new(),
        }
    }

    /// Current global generation counter (bumped whenever change history overflows/drops).
    #[cfg(test)]
    pub(crate) fn global_generation(&self) -> u64 {
        self.global_gen
    }

    /// Generation recorded for the 64 KiB block containing `va`, if any.
    #[cfg(test)]
    pub(crate) fn block_generation(&self, va: usize) -> Option<u64> {
        let block = va & !(BLOCK_BYTES - 1);
        self.blocks.get(&block).map(|b| b.generation)
    }

    /// Mark exact 4 KiB pages observed valid by `QueryWorkingSetEx` as known resident in their
    /// current 64 KiB block generation.
    pub(crate) fn note_resident_pages(&mut self, page_vas: &[usize]) {
        for &va in page_vas {
            let block = va & !(BLOCK_BYTES - 1);
            let page_bit = 1u16 << ((va / PAGE_BYTES) & 0xF);
            let entry = self.blocks.entry(block).or_insert(BlockResidency {
                generation: self.global_gen,
                known_pages: 0,
            });
            entry.known_pages |= page_bit;
        }
    }

    /// Apply invalidations from `kernelx::memory_changes::after(...)`.
    ///
    /// - `Some(ranges)`: every 64 KiB block overlapping any `[from, to)` gets a new generation and
    ///   clears its `known_pages` mask so newly committed/remapped memory starts fresh.
    /// - `None`: change history dropped entries; conservatively bump `global_gen` and clear all
    ///   blocks so brand-new allocations can never be misclassified as evicted re-faults.
    pub(crate) fn invalidate_ranges(&mut self, changed: Option<&[(usize, usize)]>) {
        let Some(ranges) = changed else {
            self.global_gen = self.global_gen.saturating_add(1);
            self.blocks.clear();
            return;
        };
        for &(from, to) in ranges {
            if from >= to {
                continue;
            }
            let first = from & !(BLOCK_BYTES - 1);
            let last = to.saturating_sub(1) & !(BLOCK_BYTES - 1);
            let mut blk = first;
            loop {
                if let Some(entry) = self.blocks.get_mut(&blk) {
                    entry.generation = entry.generation.saturating_add(1);
                    entry.known_pages = 0;
                }
                if blk >= last {
                    break;
                }
                match blk.checked_add(BLOCK_BYTES) {
                    Some(next) => blk = next,
                    None => break,
                }
            }
        }
    }

    /// Classify one working-set addition at `va` and mark that page known-resident in its current
    /// generation so any subsequent eviction + re-fault is classified as
    /// `EvictedRefaultKnownResident`.
    pub(crate) fn classify_ws_addition(&mut self, va: usize) -> WsFaultKind {
        let block = va & !(BLOCK_BYTES - 1);
        let page_bit = 1u16 << ((va / PAGE_BYTES) & 0xF);
        let entry = self.blocks.entry(block).or_insert(BlockResidency {
            generation: self.global_gen,
            known_pages: 0,
        });
        if (entry.known_pages & page_bit) != 0 {
            WsFaultKind::EvictedRefaultKnownResident
        } else {
            entry.known_pages |= page_bit;
            WsFaultKind::InitialWsAddition
        }
    }
}

/// Read-only D3D12 tracked-heap breakdown extracted from `memory_report::Snapshot::parts`
/// (strictly excluding UMA windows and sparse CPU copy so nothing is ever double-counted).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct D3d12TrackedHeaps {
    pub vram_target_pools_bytes: u64,
    pub vram_arenas_bytes: u64,
    pub sparse_pools_bytes: u64,
    pub placed_and_committed_bytes: u64,
    pub non_local_fallback_bytes: u64,
}

impl D3d12TrackedHeaps {
    pub(crate) fn from_memory_report_parts(
        parts: &[crate::hle::d3d12x::memory_report::Part],
    ) -> Self {
        use crate::hle::d3d12x::memory_report::Kind;
        let mut out = Self::default();
        for p in parts {
            match (p.kind, p.owner) {
                (
                    Kind::Video,
                    "target pages"
                    | "target pools empty"
                    | "target slack incl cooling"
                    | "target pools retired",
                ) => {
                    out.vram_target_pools_bytes =
                        out.vram_target_pools_bytes.saturating_add(p.bytes);
                }
                (Kind::Video, "arenas" | "arena slack") => {
                    out.vram_arenas_bytes = out.vram_arenas_bytes.saturating_add(p.bytes);
                }
                (
                    Kind::Video,
                    "sparse tiles"
                    | "sparse pools empty"
                    | "sparse pool fragments"
                    | "sparse pools retired",
                ) => {
                    out.sparse_pools_bytes = out.sparse_pools_bytes.saturating_add(p.bytes);
                }
                (
                    Kind::Video,
                    "tracked committed sampled textures"
                    | "deferred fallback committed"
                    | "two-pass buffers"
                    | "split scratch"
                    | "small-texture heaps"
                    | "depth twins"
                    | "late_release"
                    | "title heaps"
                    | "internal helper heaps"
                    | "internal committed DEFAULT"
                    | "other committed DEFAULT",
                ) => {
                    out.placed_and_committed_bytes =
                        out.placed_and_committed_bytes.saturating_add(p.bytes);
                }
                (
                    Kind::NonLocal | Kind::Video,
                    "L0 spilled textures"
                    | "small-texture L0 heaps"
                    | "texture upload staging"
                    | "sparse staging/readback"
                    | "title non-DEFAULT heaps"
                    | "non-DEFAULT committed"
                    | "aligned CBV ring",
                ) => {
                    out.non_local_fallback_bytes =
                        out.non_local_fallback_bytes.saturating_add(p.bytes);
                }
                _ => {}
            }
        }
        out
    }

    pub(crate) const fn total_bytes(self) -> u64 {
        self.vram_target_pools_bytes
            .saturating_add(self.vram_arenas_bytes)
            .saturating_add(self.sparse_pools_bytes)
            .saturating_add(self.placed_and_committed_bytes)
            .saturating_add(self.non_local_fallback_bytes)
    }

    pub(crate) const fn pools_and_arenas_bytes(self) -> u64 {
        self.vram_target_pools_bytes
            .saturating_add(self.vram_arenas_bytes)
            .saturating_add(self.sparse_pools_bytes)
    }
}

/// Non-additive subcounts (tracked separately from disjoint VA-range owner totals so
/// overlapping DXGI/heap/cache views are never double-counted).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Subcounts {
    pub d3d12_heaps_dxgi_local_bytes: Option<u64>,
    pub d3d12_heaps_dxgi_local_budget_bytes: Option<u64>,
    pub d3d12_heaps_dxgi_non_local_bytes: Option<u64>,
    pub d3d12_heaps_dxgi_non_local_budget_bytes: Option<u64>,
    pub d3d12_heaps_net_commit_bytes: Option<u64>,
    pub d3d12_tracked_heaps: Option<D3d12TrackedHeaps>,
    pub driver_blobs_compute_bytes: u64,
    pub driver_blobs_graphics_bytes: u64,
    pub driver_blobs_entries: usize,
    pub driver_blobs_last_touch_ms: Option<u64>,
    pub live_pso_count: usize,
    pub live_pso_dxil_bytes: u64,
    pub standin_live_shells: usize,
    pub standin_bytes: u64,
    pub standin_last_touch_ms: Option<u64>,
    pub gfx_records_seen: usize,
    pub gfx_records_bytes: u64,
    pub gfx_records_last_touch_ms: Option<u64>,
    pub xmem_heap_live_bytes: u64,
    /// Honest `None` when shader translation cache bytes are not exposed outside `gpu/`.
    pub translation_cache_bytes: Option<u64>,
}

/// Running per-owner ledger entry combining commit, sampled resident, idle/GPU-dup, and re-faults.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OwnerLedgerEntry {
    pub committed_bytes: u64,
    pub committed_peak_bytes: u64,
    pub resident_bytes: Option<u64>,
    pub resident_peak_bytes: Option<u64>,
    pub resident_sum_bytes: u128,
    pub resident_samples: u64,
    pub resident_shared_bytes: Option<u64>,
    pub idle_10s_bytes: Option<u64>,
    pub idle_60s_bytes: Option<u64>,
    pub gpu_duplicated_bytes: Option<u64>,
    pub reclaimable_idle_10s_gpu_dup_bytes: Option<u64>,
    pub reclaimable_idle_60s_gpu_dup_bytes: Option<u64>,
    pub initial_ws_addition_pages: u64,
    pub refault_known_resident_pages: u64,
    pub reclaimer: Option<&'static str>,
    pub freed_by_ladder_bytes: u64,
    pub restore_stalls: u64,
}

impl OwnerLedgerEntry {
    pub(crate) fn record_commit(&mut self, bytes: u64) {
        self.committed_bytes = bytes;
        self.committed_peak_bytes = self.committed_peak_bytes.max(bytes);
    }

    pub(crate) fn record_resident(&mut self, resident: u64, shared: u64) {
        self.resident_bytes = Some(resident);
        self.resident_peak_bytes = Some(self.resident_peak_bytes.unwrap_or(0).max(resident));
        self.resident_sum_bytes = self.resident_sum_bytes.saturating_add(u128::from(resident));
        self.resident_samples = self.resident_samples.saturating_add(1);
        self.resident_shared_bytes = Some(shared);
    }

    pub(crate) fn resident_avg_bytes(&self) -> Option<u64> {
        if self.resident_samples == 0 {
            return None;
        }
        Some((self.resident_sum_bytes / u128::from(self.resident_samples)) as u64)
    }

    pub(crate) fn refault_bytes_per_min(&self, uptime_s: f64) -> Option<f64> {
        if uptime_s <= 0.0 {
            return Some(0.0);
        }
        let bytes = (self.refault_known_resident_pages as f64) * (PAGE_BYTES as f64);
        Some(bytes / (uptime_s / 60.0))
    }
}

/// Complete platform-neutral ledger state across all owners.
#[derive(Clone, Debug)]
pub(crate) struct RamLedger {
    pub owners: [OwnerLedgerEntry; OwnerId::COUNT],
    pub last_partition: VaPartition,
    pub last_subcounts: Subcounts,
}

impl Default for RamLedger {
    fn default() -> Self {
        Self {
            owners: [OwnerLedgerEntry::default(); OwnerId::COUNT],
            last_partition: VaPartition::default(),
            last_subcounts: Subcounts::default(),
        }
    }
}

impl RamLedger {
    pub(crate) fn apply_partition(&mut self, part: VaPartition) {
        for owner in OwnerId::ALL {
            let bytes = part.committed_by_owner[owner as usize];
            self.owners[owner as usize].record_commit(bytes);
        }
        self.last_partition = part;
    }

    pub(crate) fn record_ws_fault(&mut self, va: usize, kind: WsFaultKind) {
        let owner = self.last_partition.intervals.owner_of(va);
        let entry = &mut self.owners[owner as usize];
        match kind {
            WsFaultKind::InitialWsAddition => {
                entry.initial_ws_addition_pages =
                    entry.initial_ws_addition_pages.saturating_add(1);
            }
            WsFaultKind::EvictedRefaultKnownResident => {
                entry.refault_known_resident_pages =
                    entry.refault_known_resident_pages.saturating_add(1);
            }
        }
    }

    pub(crate) fn total_initial_ws_addition_pages(&self) -> u64 {
        self.owners
            .iter()
            .fold(0u64, |acc, o| acc.saturating_add(o.initial_ws_addition_pages))
    }

    pub(crate) fn total_refault_known_resident_pages(&self) -> u64 {
        self.owners.iter().fold(0u64, |acc, o| {
            acc.saturating_add(o.refault_known_resident_pages)
        })
    }
}

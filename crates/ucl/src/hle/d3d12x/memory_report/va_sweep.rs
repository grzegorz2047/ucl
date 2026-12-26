//! Non-intrusive process memory attribution for the `other` commit bucket:
//! - queries ONLY the process-lifetime default Win32 heap (`GetProcessHeap()`) via `HeapSummary()`
//!   (brief internal heap lock, no `HeapWalk`; private handles from `GetProcessHeaps()` are never
//!   passed to `HeapSummary()` because another thread can concurrently `HeapDestroy()` them, and
//!   are used strictly as raw integer addresses to count heaps and tag `[heap-root]` VA bases);
//! - performs one metadata-only `VirtualQuery` sweep over user-mode VA (zero page reads), summing
//!   committed and reserved memory by `Type` (`MEM_PRIVATE`, `MEM_MAPPED`, `MEM_IMAGE`),
//!   attributing known UCL/title buckets (`UMA`, `sparse`, `kernelx` GPU-fallback / CPU-plain /
//!   physical pool), and reporting the top unknown private (and large mapped) allocation bases.

use std::collections::{BTreeMap, HashSet};
use std::ffi::c_void;

use windows_sys::Win32::System::Memory::{
    GetProcessHeap, GetProcessHeaps, HEAP_SUMMARY, HeapSummary, MEMORY_BASIC_INFORMATION,
    MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE, PAGE_EXECUTE,
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
    PAGE_NOACCESS, PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOMBINE,
    PAGE_WRITECOPY, VirtualQuery,
};
use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

const TOP_UNKNOWN_LIMIT: usize = 20;
/// Unknown blocks smaller than this are not read by `content_line`.
const MIN_CONTENT_BYTES: u64 = 12 << 20;
/// How finely `content_line` looks: what one page of the title's memory is.
const CONTENT_PIECE: usize = 64 << 10;
/// Where `content_line` stops: bytes, and time.
const MAX_CONTENT_BYTES: usize = 512 << 20;
const MAX_CONTENT_TIME: std::time::Duration = std::time::Duration::from_millis(500);
const TOP_MAPPED_LIMIT: usize = 5;
const MIN_REPORTED_MAPPED_BYTES: u64 = 16 << 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapSummaryEntry {
    pub handle: usize,
    pub allocated: u64,
    pub committed: u64,
    pub reserved: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeapSummaryReport {
    pub heap_count: usize,
    pub default_heap: Option<HeapSummaryEntry>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocationBaseSummary {
    pub alloc_base: usize,
    pub committed: u64,
    pub reserved: u64,
    pub regions: u32,
    pub dominant_protect: u32,
    pub is_heap_root: bool,
    /// The unknown bytes' range, when they are one whole region that starts at the base (no
    /// reserve before it, no part of it known to be something else).
    pub whole: Option<(usize, usize)>,
}

/// Number of exhaustive size buckets for unknown private allocation bases.
pub const UNKNOWN_SIZE_BUCKETS: usize = 9;

const UNKNOWN_SIZE_LABELS: [&str; UNKNOWN_SIZE_BUCKETS] = [
    ">=64M", "32-64M", "16-32M", "8-16M", "4-8M", "1-4M", "256K-1M", "64-256K", "<64K",
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SizeBucket {
    pub count: usize,
    pub bytes: u64,
}

fn unknown_size_bucket(bytes: u64) -> usize {
    const M: u64 = 1 << 20;
    const K: u64 = 1 << 10;
    if bytes >= 64 * M {
        0
    } else if bytes >= 32 * M {
        1
    } else if bytes >= 16 * M {
        2
    } else if bytes >= 8 * M {
        3
    } else if bytes >= 4 * M {
        4
    } else if bytes >= M {
        5
    } else if bytes >= 256 * K {
        6
    } else if bytes >= 64 * K {
        7
    } else {
        8
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OtherMemorySweep {
    pub elapsed_ms: u64,
    pub heap_summary_ms: u64,
    pub known_ranges_ms: u64,
    pub va_regions_ms: u64,
    pub classify_ms: u64,
    pub va_commit_private: u64,
    pub va_commit_mapped: u64,
    pub va_commit_image: u64,
    pub va_commit_other: u64,
    pub va_reserve_private: u64,
    pub va_reserve_mapped: u64,
    pub va_reserve_image: u64,
    pub title_window: u64,
    pub uma_committed: u64,
    pub uma_sparse: u64,
    pub uma_other_aperture: u64,
    pub kernelx_gpu_fallback: u64,
    pub kernelx_cpu_plain: u64,
    pub kernelx_phys_pool: u64,
    pub program_image: u64,
    pub audio: u64,
    pub ballast: u64,
    pub unknown_private: u64,
    pub unknown_priv_rw: u64,
    pub unknown_priv_rw_wc: u64,
    pub unknown_priv_rx: u64,
    pub unknown_priv_ro: u64,
    pub unknown_priv_other: u64,
    pub unknown_priv_by_size: [SizeBucket; UNKNOWN_SIZE_BUCKETS],
    pub unknown_private_base_count: usize,
    pub top_unknown_bases: Vec<AllocationBaseSummary>,
    pub top_mapped_bases: Vec<AllocationBaseSummary>,
    pub heaps: HeapSummaryReport,
    pub thread_count: Option<u32>,
    pub xmem_live_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawVaRegion {
    pub base: usize,
    pub alloc_base: usize,
    pub size: usize,
    pub state: u32,
    pub mem_type: u32,
    pub protect: u32,
}

#[derive(Clone, Debug, Default)]
pub(super) struct KnownRanges {
    pub title_window: Vec<(usize, usize)>,
    pub uma_committed: Vec<(usize, usize)>,
    pub uma_sparse: Vec<(usize, usize)>,
    pub uma_aperture: Vec<(usize, usize)>,
    pub kernelx_gpu_fallback: Vec<(usize, usize)>,
    pub kernelx_cpu_plain: Vec<(usize, usize)>,
    pub kernelx_phys_pool: Vec<(usize, usize)>,
    pub program_image: Vec<(usize, usize)>,
    pub audio: Vec<(usize, usize)>,
    pub ballast: Vec<(usize, usize)>,
}

/// Normalize `(base, len)` ranges into sorted, non-overlapping `[start, end)` half-open intervals.
pub(crate) fn merge_intervals(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|&&(_, len)| len > 0)
        .map(|&(base, len)| (base, base.saturating_add(len)))
        .filter(|&(s, e)| s < e)
        .collect();
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (s, e) in spans {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

/// Split `intervals` against sorted disjoint `mask`, returning `(overlap_bytes, remainder_intervals)`.
pub(crate) fn split_against_mask(intervals: &[(usize, usize)], mask: &[(usize, usize)]) -> (u64, Vec<(usize, usize)>) {
    if intervals.is_empty() || mask.is_empty() {
        return (0, intervals.to_vec());
    }
    let mut overlap = 0u64;
    let mut remainder = Vec::with_capacity(intervals.len());
    for &(start, end) in intervals {
        let mut cur = start;
        let idx = mask.partition_point(|&(_, m_end)| m_end <= start);
        for &(m_start, m_end) in &mask[idx..] {
            if m_start >= end {
                break;
            }
            if m_start > cur {
                remainder.push((cur, m_start));
            }
            let ov_start = cur.max(m_start);
            let ov_end = end.min(m_end);
            if ov_end > ov_start {
                overlap = overlap.saturating_add((ov_end - ov_start) as u64);
            }
            cur = cur.max(ov_end);
            if cur >= end {
                break;
            }
        }
        if cur < end {
            remainder.push((cur, end));
        }
    }
    (overlap, remainder)
}

#[derive(Default)]
struct BaseAccumulator {
    committed: u64,
    regions: u32,
    largest_slice: u64,
    dominant_protect: u32,
    whole: Option<(usize, usize)>,
}

impl BaseAccumulator {
    fn add_committed(&mut self, bytes: u64, protect: u32) {
        self.committed = self.committed.saturating_add(bytes);
        self.regions = self.regions.saturating_add(1);
        if bytes >= self.largest_slice {
            self.largest_slice = bytes;
            self.dominant_protect = protect;
        }
    }
}

fn add_unknown_priv_by_prot(sweep: &mut OtherMemorySweep, protect: u32, bytes: u64) {
    let base = protect & 0xFF;
    let mods = protect & (PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE);
    match (base, mods) {
        (PAGE_READWRITE, 0) => {
            sweep.unknown_priv_rw = sweep.unknown_priv_rw.saturating_add(bytes);
        }
        (PAGE_READWRITE, PAGE_WRITECOMBINE) => {
            sweep.unknown_priv_rw_wc = sweep.unknown_priv_rw_wc.saturating_add(bytes);
        }
        (
            PAGE_EXECUTE
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY,
            0,
        ) => {
            sweep.unknown_priv_rx = sweep.unknown_priv_rx.saturating_add(bytes);
        }
        (PAGE_READONLY, 0) => {
            sweep.unknown_priv_ro = sweep.unknown_priv_ro.saturating_add(bytes);
        }
        _ => {
            sweep.unknown_priv_other = sweep.unknown_priv_other.saturating_add(bytes);
        }
    }
}

pub(super) fn classify_va_regions(
    regions: &[RawVaRegion],
    known: &KnownRanges,
    heap_roots: &HashSet<usize>,
) -> OtherMemorySweep {
    let title_window_iv = merge_intervals(&known.title_window);
    let uma_committed_iv = merge_intervals(&known.uma_committed);
    let uma_sparse_iv = merge_intervals(&known.uma_sparse);
    let uma_aperture_iv = merge_intervals(&known.uma_aperture);
    let gpu_fb_iv = merge_intervals(&known.kernelx_gpu_fallback);
    let cpu_plain_iv = merge_intervals(&known.kernelx_cpu_plain);
    let phys_pool_iv = merge_intervals(&known.kernelx_phys_pool);
    let program_image_iv = merge_intervals(&known.program_image);
    let audio_iv = merge_intervals(&known.audio);
    let ballast_iv = merge_intervals(&known.ballast);

    let mut sweep = OtherMemorySweep::default();
    let mut unknown_by_base: BTreeMap<usize, BaseAccumulator> = BTreeMap::new();
    let mut priv_reserve_by_base: BTreeMap<usize, u64> = BTreeMap::new();
    let mut mapped_by_base: BTreeMap<usize, BaseAccumulator> = BTreeMap::new();
    let mut mapped_reserve_by_base: BTreeMap<usize, u64> = BTreeMap::new();

    for &reg in regions {
        if reg.size == 0 {
            continue;
        }
        let bytes = reg.size as u64;
        if reg.state == MEM_RESERVE {
            match reg.mem_type {
                MEM_PRIVATE => {
                    sweep.va_reserve_private = sweep.va_reserve_private.saturating_add(bytes);
                    *priv_reserve_by_base.entry(reg.alloc_base).or_default() += bytes;
                }
                MEM_MAPPED => {
                    sweep.va_reserve_mapped = sweep.va_reserve_mapped.saturating_add(bytes);
                    *mapped_reserve_by_base.entry(reg.alloc_base).or_default() += bytes;
                }
                MEM_IMAGE => {
                    sweep.va_reserve_image = sweep.va_reserve_image.saturating_add(bytes);
                }
                _ => {}
            }
            continue;
        }
        if reg.state != MEM_COMMIT {
            continue;
        }
        match reg.mem_type {
            MEM_PRIVATE => {
                sweep.va_commit_private = sweep.va_commit_private.saturating_add(bytes);
                let end = reg.base.saturating_add(reg.size);
                let rem = vec![(reg.base, end)];
                // Split title_window BEFORE uma_committed so the coherent window is partitioned
                // cleanly with zero double-counting.
                let (ov, rem) = split_against_mask(&rem, &title_window_iv);
                sweep.title_window = sweep.title_window.saturating_add(ov);
                let (ov, rem) = split_against_mask(&rem, &uma_committed_iv);
                sweep.uma_committed = sweep.uma_committed.saturating_add(ov);
                let (ov, rem) = split_against_mask(&rem, &uma_sparse_iv);
                sweep.uma_sparse = sweep.uma_sparse.saturating_add(ov);
                let (ov, rem) = split_against_mask(&rem, &uma_aperture_iv);
                sweep.uma_other_aperture = sweep.uma_other_aperture.saturating_add(ov);
                let (ov, rem) = split_against_mask(&rem, &gpu_fb_iv);
                sweep.kernelx_gpu_fallback = sweep.kernelx_gpu_fallback.saturating_add(ov);
                let (ov, rem) = split_against_mask(&rem, &cpu_plain_iv);
                sweep.kernelx_cpu_plain = sweep.kernelx_cpu_plain.saturating_add(ov);
                let (ov, rem) = split_against_mask(&rem, &phys_pool_iv);
                sweep.kernelx_phys_pool = sweep.kernelx_phys_pool.saturating_add(ov);
                let (ov, rem) = split_against_mask(&rem, &program_image_iv);
                sweep.program_image = sweep.program_image.saturating_add(ov);
                let (ov, rem) = split_against_mask(&rem, &audio_iv);
                sweep.audio = sweep.audio.saturating_add(ov);
                let (ov, rem) = split_against_mask(&rem, &ballast_iv);
                sweep.ballast = sweep.ballast.saturating_add(ov);

                let unknown_bytes: u64 = rem.iter().map(|&(s, e)| (e - s) as u64).sum();
                if unknown_bytes > 0 {
                    sweep.unknown_private = sweep.unknown_private.saturating_add(unknown_bytes);
                    add_unknown_priv_by_prot(&mut sweep, reg.protect, unknown_bytes);
                    let acc = unknown_by_base.entry(reg.alloc_base).or_default();
                    acc.add_committed(unknown_bytes, reg.protect);
                    acc.whole = (acc.regions == 1 && reg.base == reg.alloc_base && rem == [(reg.base, end)]).then_some((reg.base, end));
                }
            }
            MEM_MAPPED => {
                sweep.va_commit_mapped = sweep.va_commit_mapped.saturating_add(bytes);
                mapped_by_base
                    .entry(reg.alloc_base)
                    .or_default()
                    .add_committed(bytes, reg.protect);
            }
            MEM_IMAGE => {
                sweep.va_commit_image = sweep.va_commit_image.saturating_add(bytes);
            }
            _ => {
                sweep.va_commit_other = sweep.va_commit_other.saturating_add(bytes);
            }
        }
    }

    sweep.unknown_private_base_count = unknown_by_base.len();
    for acc in unknown_by_base.values() {
        let bucket = &mut sweep.unknown_priv_by_size[unknown_size_bucket(acc.committed)];
        bucket.count = bucket.count.saturating_add(1);
        bucket.bytes = bucket.bytes.saturating_add(acc.committed);
    }
    let mut top_unknown: Vec<AllocationBaseSummary> = unknown_by_base
        .into_iter()
        .map(|(alloc_base, acc)| AllocationBaseSummary {
            alloc_base,
            committed: acc.committed,
            reserved: priv_reserve_by_base.get(&alloc_base).copied().unwrap_or(0),
            regions: acc.regions,
            dominant_protect: acc.dominant_protect,
            is_heap_root: heap_roots.contains(&alloc_base),
            whole: acc.whole,
        })
        .collect();
    top_unknown.sort_unstable_by(|a, b| {
        b.committed
            .cmp(&a.committed)
            .then_with(|| b.reserved.cmp(&a.reserved))
            .then_with(|| a.alloc_base.cmp(&b.alloc_base))
    });
    top_unknown.truncate(TOP_UNKNOWN_LIMIT);
    sweep.top_unknown_bases = top_unknown;

    let mut top_mapped: Vec<AllocationBaseSummary> = mapped_by_base
        .into_iter()
        .filter(|(_, acc)| acc.committed >= MIN_REPORTED_MAPPED_BYTES)
        .map(|(alloc_base, acc)| AllocationBaseSummary {
            alloc_base,
            committed: acc.committed,
            reserved: mapped_reserve_by_base.get(&alloc_base).copied().unwrap_or(0),
            regions: acc.regions,
            dominant_protect: acc.dominant_protect,
            is_heap_root: false,
            whole: None,
        })
        .collect();
    top_mapped.sort_unstable_by(|a, b| {
        b.committed
            .cmp(&a.committed)
            .then_with(|| a.alloc_base.cmp(&b.alloc_base))
    });
    top_mapped.truncate(TOP_MAPPED_LIMIT);
    sweep.top_mapped_bases = top_mapped;

    sweep
}

/// Query `GetProcessHeap()` / `GetProcessHeaps()` to count heaps and record raw handle
/// addresses for non-dereferencing `[heap-root]` VA annotation. `HeapSummary(GetProcessHeap())`
/// is strictly gated behind explicit opt-in `UCL_OTHER_MEM_SWEEP_HEAP=1` (default OFF) because
/// acquiring the global default-heap lock across fragmented process heaps can freeze threads for
/// multiple seconds during gameplay/cutscenes.
fn capture_heap_summaries() -> (HeapSummaryReport, HashSet<usize>) {
    let mut report = HeapSummaryReport::default();
    let mut handles_set = HashSet::new();
    let query_heap_summary = other_mem_sweep_heap_enabled();
    unsafe {
        let default_h = GetProcessHeap();
        if !default_h.is_null() {
            let h_addr = default_h as usize;
            handles_set.insert(h_addr);
            if query_heap_summary {
                let mut summary = HEAP_SUMMARY {
                    cb: std::mem::size_of::<HEAP_SUMMARY>() as u32,
                    ..Default::default()
                };
                if HeapSummary(default_h, 0, &mut summary) != 0 {
                    report.default_heap = Some(HeapSummaryEntry {
                        handle: h_addr,
                        allocated: summary.cbAllocated as u64,
                        committed: summary.cbCommitted as u64,
                        reserved: summary.cbReserved as u64,
                    });
                }
            }
        }
        let needed = GetProcessHeaps(0, std::ptr::null_mut());
        if needed > 0 {
            let mut handles: Vec<*mut c_void> = vec![std::ptr::null_mut(); needed as usize + 16];
            let count = GetProcessHeaps(handles.len() as u32, handles.as_mut_ptr()) as usize;
            let actual = count.min(handles.len());
            report.heap_count = actual;
            for &h in &handles[..actual] {
                if !h.is_null() {
                    handles_set.insert(h as usize);
                }
            }
        } else if !default_h.is_null() {
            report.heap_count = 1;
        }
    }
    (report, handles_set)
}

/// Walk the entire user-mode VA space with `VirtualQuery` (metadata only, zero memory reads).
pub(crate) fn snapshot_va_regions() -> Vec<RawVaRegion> {
    let mut out = Vec::with_capacity(2048);
    unsafe {
        let mut si: SYSTEM_INFO = std::mem::zeroed();
        GetSystemInfo(&mut si);
        let mut addr = si.lpMinimumApplicationAddress as usize;
        let max_addr = match si.lpMaximumApplicationAddress as usize {
            0 => 0x0000_7FFF_FFFF_FFFFusize,
            v => v,
        };
        while addr < max_addr {
            let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            if VirtualQuery(addr as *const c_void, &mut mbi, std::mem::size_of_val(&mbi)) == 0
                || mbi.RegionSize == 0
            {
                break;
            }
            let base = mbi.BaseAddress as usize;
            let Some(next) = base.checked_add(mbi.RegionSize) else {
                break;
            };
            if mbi.State == MEM_COMMIT || mbi.State == MEM_RESERVE {
                out.push(RawVaRegion {
                    base,
                    alloc_base: mbi.AllocationBase as usize,
                    size: mbi.RegionSize,
                    state: mbi.State,
                    mem_type: mbi.Type,
                    protect: mbi.Protect,
                });
            }
            if next <= addr {
                break;
            }
            addr = next;
        }
    }
    out
}

fn snapshot_known_ranges() -> KnownRanges {
    let mut known = KnownRanges::default();
    known.title_window = crate::hle::kernelx::title_coherent_all_ranges();
    if let Some(u) = crate::gpu::uma::existing() {
        known.uma_committed = u.committed_ranges();
        known.uma_sparse = u.sparse_window_ranges();
        known.uma_aperture = vec![u.span()];
    }
    let kx: crate::hle::kernelx::TitleMemoryBuckets = crate::hle::kernelx::title_memory_buckets();
    known.kernelx_gpu_fallback = kx.gpu_fallback;
    known.kernelx_cpu_plain = kx.cpu_plain;
    known.kernelx_phys_pool = kx.phys_pool;
    known.program_image = crate::modules::mapped_modules()
        .into_iter()
        .filter(|m| m.base != 0 && m.size > 0)
        .map(|m| (m.base, m.size))
        .collect();
    known.audio = crate::hle::acphal::owned_ranges();
    known.ballast = crate::alloc_guard::ballast_range().into_iter().collect();
    known
}

fn capture_process_thread_count() -> Option<u32> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    unsafe {
        let pid = GetCurrentProcessId();
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap.is_null() || snap == INVALID_HANDLE_VALUE {
            return None;
        }
        let mut te: THREADENTRY32 = std::mem::zeroed();
        te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut count = 0u32;
        if Thread32First(snap, &mut te) != 0 {
            loop {
                if te.th32OwnerProcessID == pid {
                    count = count.saturating_add(1);
                }
                if Thread32Next(snap, &mut te) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
        Some(count)
    }
}

/// Parse `UCL_OTHER_MEM_SWEEP`: default ON when unset/empty for backwards compatibility;
/// `"0"`, `"false"`, or `"off"` (trimmed, ASCII case-insensitive) disables both scheduled
/// (`host.rs`) and growth-triggered (`maybe_run_growth_sweep`) `other-mem` sweeps.
pub fn parse_other_mem_sweep_enabled(val: Option<&str>) -> bool {
    !matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off")
    )
}

/// Parse `UCL_OTHER_MEM_SWEEP_HEAP`: default OFF so `other-mem` sweeps never acquire the global
/// default Win32 heap lock (`HeapSummary`) unless explicitly opted in via `"1"`, `"true"`, or
/// `"on"` (trimmed, ASCII case-insensitive).
pub fn parse_other_mem_sweep_heap_enabled(val: Option<&str>) -> bool {
    matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "on")
    )
}

#[cfg(test)]
std::thread_local! {
    static TEST_OTHER_MEM_SWEEP_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_OTHER_MEM_SWEEP_HEAP_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub struct OtherMemSweepGuard(Option<bool>);

#[cfg(test)]
impl Drop for OtherMemSweepGuard {
    fn drop(&mut self) {
        TEST_OTHER_MEM_SWEEP_ENABLED.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub fn set_other_mem_sweep_enabled_for_test(val: bool) -> OtherMemSweepGuard {
    let prev = TEST_OTHER_MEM_SWEEP_ENABLED.with(|c| c.replace(Some(val)));
    OtherMemSweepGuard(prev)
}

#[cfg(test)]
pub struct OtherMemSweepHeapGuard(Option<bool>);

#[cfg(test)]
impl Drop for OtherMemSweepHeapGuard {
    fn drop(&mut self) {
        TEST_OTHER_MEM_SWEEP_HEAP_ENABLED.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub fn set_other_mem_sweep_heap_enabled_for_test(val: bool) -> OtherMemSweepHeapGuard {
    let prev = TEST_OTHER_MEM_SWEEP_HEAP_ENABLED.with(|c| c.replace(Some(val)));
    OtherMemSweepHeapGuard(prev)
}

/// Whether `other-mem` sweeps query `HeapSummary(GetProcessHeap())` (`UCL_OTHER_MEM_SWEEP_HEAP`,
/// default OFF; `"1"`, `"true"`, or `"on"` opts in).
pub fn other_mem_sweep_heap_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OTHER_MEM_SWEEP_HEAP_ENABLED.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_other_mem_sweep_heap_enabled(std::env::var("UCL_OTHER_MEM_SWEEP_HEAP").ok().as_deref())
    })
}

/// Whether scheduled and growth-triggered `other-mem` sweeps are enabled (`UCL_OTHER_MEM_SWEEP`,
/// default ON; `"0"`, `"false"`, or `"off"` disables).
pub fn other_mem_sweep_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OTHER_MEM_SWEEP_ENABLED.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_other_mem_sweep_enabled(std::env::var("UCL_OTHER_MEM_SWEEP").ok().as_deref());
        if !on {
            crate::xlog_info!("D3D12.X: UCL_OTHER_MEM_SWEEP=0 – disabling scheduled and growth other-mem sweeps");
        }
        on
    })
}

/// Capture one non-intrusive default-heap `HeapSummary` + `VirtualQuery` attribution snapshot.
/// Never initializes UMA, never calls `HeapWalk`, never dereferences private `GetProcessHeaps()`
/// handles, and never reads process pages.
pub fn capture() -> OtherMemorySweep {
    let t0 = std::time::Instant::now();
    let (heaps, heap_roots) = capture_heap_summaries();
    let t1 = std::time::Instant::now();
    let known = snapshot_known_ranges();
    let t2 = std::time::Instant::now();
    let regions = snapshot_va_regions();
    let t3 = std::time::Instant::now();
    let mut sweep = classify_va_regions(&regions, &known, &heap_roots);
    sweep.heaps = heaps;
    sweep.thread_count = capture_process_thread_count();
    sweep.xmem_live_bytes = crate::ram_telemetry::snapshot_xmem_heap_live_bytes();
    let t4 = std::time::Instant::now();
    sweep.heap_summary_ms = t1.duration_since(t0).as_millis() as u64;
    sweep.known_ranges_ms = t2.duration_since(t1).as_millis() as u64;
    sweep.va_regions_ms = t3.duration_since(t2).as_millis() as u64;
    sweep.classify_ms = t4.duration_since(t3).as_millis() as u64;
    sweep.elapsed_ms = t4.duration_since(t0).as_millis() as u64;
    sweep
}

fn format_protect(protect: u32) -> String {
    let base = match protect & 0xFF {
        PAGE_NOACCESS => "NA",
        PAGE_READONLY => "RO",
        PAGE_READWRITE => "RW",
        PAGE_WRITECOPY => "WC_COPY",
        PAGE_EXECUTE => "X",
        PAGE_EXECUTE_READ => "RX",
        PAGE_EXECUTE_READWRITE => "RWX",
        PAGE_EXECUTE_WRITECOPY => "XWC",
        _ => "?",
    };
    let mut out = String::from(base);
    if protect & PAGE_GUARD != 0 {
        out.push_str("+G");
    }
    if protect & PAGE_NOCACHE != 0 {
        out.push_str("+NC");
    }
    if protect & PAGE_WRITECOMBINE != 0 {
        out.push_str("+WC");
    }
    out
}

impl OtherMemorySweep {
    pub fn total_va_committed(&self) -> u64 {
        self.va_commit_private
            .saturating_add(self.va_commit_mapped)
            .saturating_add(self.va_commit_image)
            .saturating_add(self.va_commit_other)
    }

    pub fn format_lines(&self, tag: &str) -> Vec<String> {
        let mb = |b: u64| b >> 20;
        let mut lines = Vec::with_capacity(3 + self.top_unknown_bases.len() + self.top_mapped_bases.len());
        let default_str = match self.heaps.default_heap {
            Some(d) => format!(
                "{:#x} alloc {} MB, commit {} MB, reserve {} MB",
                d.handle,
                mb(d.allocated),
                mb(d.committed),
                mb(d.reserved),
            ),
            None => "unavailable".to_string(),
        };
        let threads_str = match self.thread_count {
            Some(n) => n.to_string(),
            None => "unknown".to_string(),
        };
        lines.push(format!(
            "other-mem sweep ({tag}, {} ms): va_commit {} MB (private {} MB, mapped {} MB, image {} MB; priv_reserve {} MB); private_owners(title_window {} MB, uma {} MB, sparse {} MB, uma_other {} MB, gpu_fallback {} MB, cpu_plain {} MB, phys_pool {} MB, program_image {} MB, audio {} MB, ballast {} MB, unknown_private {} MB across {} bases); default_heap({default_str}; total_heaps {}); threads {threads_str}; xmem_live {} MB; phases_ms(heap={}, known={}, va={}, classify={})",
            self.elapsed_ms,
            mb(self.total_va_committed()),
            mb(self.va_commit_private),
            mb(self.va_commit_mapped),
            mb(self.va_commit_image),
            mb(self.va_reserve_private),
            mb(self.title_window),
            mb(self.uma_committed),
            mb(self.uma_sparse),
            mb(self.uma_other_aperture),
            mb(self.kernelx_gpu_fallback),
            mb(self.kernelx_cpu_plain),
            mb(self.kernelx_phys_pool),
            mb(self.program_image),
            mb(self.audio),
            mb(self.ballast),
            mb(self.unknown_private),
            self.unknown_private_base_count,
            self.heaps.heap_count,
            mb(self.xmem_live_bytes),
            self.heap_summary_ms,
            self.known_ranges_ms,
            self.va_regions_ms,
            self.classify_ms,
        ));
        lines.push(format!(
            "other-mem sweep ({tag}) unknown_priv_by_prot: RW {} MB, RW+WC {} MB, RX {} MB, RO {} MB, other {} MB",
            mb(self.unknown_priv_rw),
            mb(self.unknown_priv_rw_wc),
            mb(self.unknown_priv_rx),
            mb(self.unknown_priv_ro),
            mb(self.unknown_priv_other),
        ));
        let size_parts: Vec<String> = UNKNOWN_SIZE_LABELS
            .iter()
            .zip(self.unknown_priv_by_size.iter())
            .map(|(label, b)| format!("{label} {} ({} MB)", b.count, mb(b.bytes)))
            .collect();
        let total_bucket_count: usize = self.unknown_priv_by_size.iter().map(|b| b.count).sum();
        let total_bucket_bytes: u64 = self.unknown_priv_by_size.iter().map(|b| b.bytes).sum();
        lines.push(format!(
            "other-mem sweep ({tag}) unknown_priv_by_size: {} [total {total_bucket_count} bases, {} MB]",
            size_parts.join(", "),
            mb(total_bucket_bytes),
        ));
        for (i, b) in self.top_unknown_bases.iter().enumerate() {
            let heap_tag = if b.is_heap_root { " [heap-root]" } else { "" };
            lines.push(format!(
                "other-mem sweep ({tag}) unknown priv #{}: base={:#x} commit={} MB res={} MB regions={} prot={} ({:#x}){heap_tag}",
                i + 1,
                b.alloc_base,
                mb(b.committed),
                mb(b.reserved),
                b.regions,
                format_protect(b.dominant_protect),
                b.dominant_protect,
            ));
        }
        for (i, b) in self.top_mapped_bases.iter().enumerate() {
            lines.push(format!(
                "other-mem sweep ({tag}) large mapped #{}: base={:#x} commit={} MB res={} MB regions={} prot={} ({:#x})",
                i + 1,
                b.alloc_base,
                mb(b.committed),
                mb(b.reserved),
                b.regions,
                format_protect(b.dominant_protect),
                b.dominant_protect,
            ));
        }
        lines
    }
}

/// What a block of memory holds, in pieces of `CONTENT_PIECE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BlockContent {
    /// all zero bytes
    pub(crate) zero: u32,
    /// one 8-byte value other than zero, repeated
    pub(crate) filled: u32,
    /// anything else
    pub(crate) mixed: u32,
    /// could not be read (gone, or not readable)
    pub(crate) unread: u32,
    /// Bytes tried (unreadable ones too), and bytes left when the budget ran out.
    pub(crate) scanned: usize,
    pub(crate) skipped: usize,
    /// Offsets of the first and the last piece that is not zero. None: no such piece was read.
    pub(crate) nonzero: Option<(usize, usize)>,
}

/// Read `[start, end)` through `mem`, at most `max_bytes` of it and for about `max_time`.
pub(crate) fn block_content(
    mem: &impl crate::gpu::nv_shader_heap::Mem,
    (start, end): (usize, usize),
    max_bytes: usize,
    max_time: std::time::Duration,
) -> BlockContent {
    let began = std::time::Instant::now();
    let len = end.saturating_sub(start);
    let limit = len.min(max_bytes);
    let mut c = BlockContent::default();
    let mut buf = vec![0u8; CONTENT_PIECE];
    while c.scanned < limit && began.elapsed() < max_time {
        let off = c.scanned;
        let buf = &mut buf[..CONTENT_PIECE.min(limit - off)];
        c.scanned += buf.len();
        if !mem.read(start + off, buf) {
            c.unread += 1;
            continue;
        }
        if buf.iter().all(|&b| b == 0) {
            c.zero += 1;
            continue;
        }
        if buf.len() > 8 && buf[8..] == buf[..buf.len() - 8] {
            c.filled += 1;
        } else {
            c.mixed += 1;
        }
        c.nonzero = Some((c.nonzero.map_or(off, |(first, _)| first), off));
    }
    c.skipped = len - c.scanned;
    c
}

/// `UCL_OTHER_MEM_SWEEP_CONTENT=1`: the first scheduled sweep also reads the largest unknown
/// block. Off by default: on Windows, reading a page nobody touched yet brings it into the
/// working set.
pub(crate) fn content_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_OTHER_MEM_SWEEP_CONTENT").is_ok_and(|v| v.trim() == "1"))
}

impl OtherMemorySweep {
    /// The largest unknown block `content_line` may read: writable, one whole region
    /// (`AllocationBaseSummary::whole`), and not small.
    pub(crate) fn content_block(&self) -> Option<(usize, &AllocationBaseSummary, (usize, usize))> {
        self.top_unknown_bases
            .iter()
            .enumerate()
            .filter(|(_, b)| b.committed >= MIN_CONTENT_BYTES && b.dominant_protect == PAGE_READWRITE)
            .find_map(|(i, b)| b.whole.map(|w| (i, b, w)))
    }

    /// What that block holds, as counts only. Zeros do not say that nobody needs the block. Takes
    /// up to `MAX_CONTENT_TIME`: log the sweep's own lines first, and not from the governor.
    pub fn content_line(&self, tag: &str) -> Option<String> {
        let (i, b, range) = self.content_block()?;
        let began = std::time::Instant::now();
        let c = block_content(&crate::gpu::nv_shader_heap::Rpm, range, MAX_CONTENT_BYTES, MAX_CONTENT_TIME);
        let nonzero = c.nonzero.map_or_else(|| "none".to_string(), |(first, last)| format!("+{first:#x}..+{last:#x}"));
        Some(format!(
            "other-mem sweep ({tag}) content #{}: base={:#x} 64K pieces zero={} filled={} mixed={} unread={} nonzero_pieces={nonzero} scanned={} KiB skipped={} KiB elapsed_ms={}",
            i + 1, b.alloc_base, c.zero, c.filled, c.mixed, c.unread, c.scanned >> 10, c.skipped >> 10, began.elapsed().as_millis(),
        ))
    }
}

/// Elapsed seconds before recording the baseline `other` commit (aligned with the scheduled 300 s sweep).
pub(crate) const GROWTH_BASELINE_SECS: u64 = 300;
/// `other` commit growth above the 300 s baseline that triggers an automatic late-run attribution sweep.
pub(crate) const GROWTH_TRIGGER_BYTES: u64 = 1536 << 20;
/// Minimum interval between automatic growth-triggered sweeps (and after the 300 s baseline).
pub(crate) const GROWTH_SWEEP_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(300);
/// Maximum automatic growth-triggered extra sweeps per process lifetime.
pub(crate) const MAX_GROWTH_SWEEPS: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GrowthSweepDecision {
    /// 1-based extra sweep number (`1..=MAX_GROWTH_SWEEPS`).
    pub(crate) sweep_index: u32,
    /// `other` commit growth in bytes above the 300 s baseline.
    pub(crate) delta_bytes: u64,
    /// Elapsed seconds since growth monitoring began.
    pub(crate) elapsed_secs: u64,
}

impl GrowthSweepDecision {
    pub(crate) fn tag(self) -> String {
        format!(
            "growth#{} +{}MB @{}s",
            self.sweep_index,
            self.delta_bytes >> 20,
            self.elapsed_secs,
        )
    }
}

/// Clock-injectable late-run `other` commit growth trigger:
/// - Records the `300 s` baseline `other` commit once elapsed time reaches `GROWTH_BASELINE_SECS`.
/// - Triggers an extra attribution sweep whenever `other` commit grows by `>= GROWTH_TRIGGER_BYTES`
///   (`1536 MiB`) above that `300 s` baseline, throttled to at most once every `300 s` and capped
///   at `MAX_GROWTH_SWEEPS` (`3`) extra sweeps total.
#[derive(Debug, Default)]
pub(crate) struct GrowthSweepTrigger {
    started_at: Option<std::time::Instant>,
    baseline_other_commit: Option<i64>,
    last_sweep_at: Option<std::time::Instant>,
    extra_sweeps: u32,
}

impl GrowthSweepTrigger {
    pub(crate) const fn new() -> Self {
        Self {
            started_at: None,
            baseline_other_commit: None,
            last_sweep_at: None,
            extra_sweeps: 0,
        }
    }

    #[inline]
    pub(crate) const fn exhausted(&self) -> bool {
        self.extra_sweeps >= MAX_GROWTH_SWEEPS
    }

    /// Cheap pre-check run under the leaf monitor lock: returns `true` only when the caller needs
    /// to sample current `other` commit (either to capture the 300 s baseline or after cooldown).
    pub(crate) fn needs_sample(&mut self, now: std::time::Instant) -> bool {
        if self.exhausted() {
            return false;
        }
        let started = *self.started_at.get_or_insert(now);
        if self.baseline_other_commit.is_none() {
            return now.saturating_duration_since(started)
                >= std::time::Duration::from_secs(GROWTH_BASELINE_SECS);
        }
        self.last_sweep_at
            .is_none_or(|t| now.saturating_duration_since(t) >= GROWTH_SWEEP_COOLDOWN)
    }

    /// Record a freshly sampled `other` commit value (computed strictly outside any monitor lock)
    /// and return `Some(decision)` when an automatic late-run sweep should run now.
    pub(crate) fn record_sample(
        &mut self,
        now: std::time::Instant,
        other_commit: i64,
    ) -> Option<GrowthSweepDecision> {
        if self.exhausted() {
            return None;
        }
        let started = *self.started_at.get_or_insert(now);
        let elapsed = now.saturating_duration_since(started);
        if self.baseline_other_commit.is_none() {
            if elapsed < std::time::Duration::from_secs(GROWTH_BASELINE_SECS) {
                return None;
            }
            self.baseline_other_commit = Some(other_commit);
            self.last_sweep_at = Some(now);
            return None;
        }
        if self
            .last_sweep_at
            .is_some_and(|t| now.saturating_duration_since(t) < GROWTH_SWEEP_COOLDOWN)
        {
            return None;
        }
        let baseline = self.baseline_other_commit?;
        let delta = other_commit.saturating_sub(baseline);
        if delta >= GROWTH_TRIGGER_BYTES as i64 {
            self.extra_sweeps = self.extra_sweeps.saturating_add(1);
            self.last_sweep_at = Some(now);
            return Some(GrowthSweepDecision {
                sweep_index: self.extra_sweeps,
                delta_bytes: delta as u64,
                elapsed_secs: elapsed.as_secs(),
            });
        }
        None
    }

    #[cfg(test)]
    pub(crate) fn observe(
        &mut self,
        now: std::time::Instant,
        probe: impl FnOnce() -> Option<i64>,
    ) -> Option<GrowthSweepDecision> {
        if !self.needs_sample(now) {
            return None;
        }
        let other_commit = probe()?;
        self.record_sample(now, other_commit)
    }
}

static GROWTH_SWEEP_EXHAUSTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static GROWTH_MONITOR: std::sync::Mutex<GrowthSweepTrigger> =
    std::sync::Mutex::new(GrowthSweepTrigger::new());

fn current_other_commit_bytes(
    local: Option<super::Segment>,
    non_local: Option<super::Segment>,
) -> Option<i64> {
    let commit = super::process_commit()?;
    let device = super::super::real::device_raw() as usize;
    let uma = crate::gpu::uma::existing()
        .map_or(0, |u| u64::try_from(u.size()).unwrap_or(u64::MAX));
    let (_, _, _, sparse_commit, _, _) = super::super::sparse::memory_bytes_for(device);
    let (uma_non_local, uma_local) = super::super::real::uma_dxgi_bytes_for(device);
    let heaps = super::heap_charge(local, non_local, uma_non_local, uma_local);
    let counted = uma
        .saturating_add(u64::try_from(sparse_commit).unwrap_or(u64::MAX))
        .saturating_add(heaps);
    let diff = i128::from(commit) - i128::from(counted);
    Some(diff.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64)
}

/// Called from the 2-second background sampler when `UCL_ACTIVITY` is active (zero hot-path
/// overhead): records the `300 s` `other` commit baseline and runs up to 3 automatic late-run
/// `va_sweep::capture()` attribution reports (throttled to once every `300 s`) whenever
/// `other` commit grows `>= 1536 MiB` above the `300 s` baseline.
pub(in crate::hle::d3d12x) fn maybe_run_growth_sweep(
    local: Option<super::Segment>,
    non_local: Option<super::Segment>,
) -> bool {
    if !other_mem_sweep_enabled()
        || !super::enabled()
        || GROWTH_SWEEP_EXHAUSTED.load(std::sync::atomic::Ordering::Acquire)
    {
        return false;
    }
    let now = std::time::Instant::now();
    let need = match GROWTH_MONITOR.try_lock() {
        Ok(mut m) => m.needs_sample(now),
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner().needs_sample(now),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    if !need {
        return false;
    }
    let Some(other_commit) = current_other_commit_bytes(local, non_local) else {
        return false;
    };
    let (decision, exhausted) = match GROWTH_MONITOR.try_lock() {
        Ok(mut m) => (m.record_sample(now, other_commit), m.exhausted()),
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let mut m = e.into_inner();
            (m.record_sample(now, other_commit), m.exhausted())
        }
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    if exhausted {
        GROWTH_SWEEP_EXHAUSTED.store(true, std::sync::atomic::Ordering::Release);
    }
    let Some(decision) = decision else {
        return false;
    };
    let sweep = capture();
    let tag = decision.tag();
    crate::hle::kernelx::log_physical_frees();
    for line in sweep.format_lines(&tag) {
        crate::xlog_info!("{line}");
    }
    true
}

/// Minimum interval between repeated attribution sweeps at the same (or lower) pressure level.
pub(crate) const PRESSURE_SWEEP_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(30);
/// Minimum interval before an upward pressure escalation (`Soft -> Hard -> Critical`) triggers early.
pub(crate) const PRESSURE_ESCALATION_MIN_GAP: std::time::Duration = std::time::Duration::from_secs(5);
/// Maximum automatic pressure-triggered attribution sweeps per process lifetime.
pub(crate) const MAX_PRESSURE_SWEEPS: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PressureSweepDecision {
    pub(crate) sweep_index: u32,
    pub(crate) level: super::super::governor::Level,
    pub(crate) free_mb: u32,
}

impl PressureSweepDecision {
    pub(crate) fn tag(self) -> String {
        format!("dmem-{}#{} {}MB-free", self.level.name(), self.sweep_index, self.free_mb)
    }
}

/// Clock-injectable pressure attribution trigger:
/// - No-op while at `Level::Green` or once `MAX_PRESSURE_SWEEPS` have fired.
/// - Fires immediately on the first non-`Green` sample.
/// - Fires on upward escalation past `highest_swept_level` once `PRESSURE_ESCALATION_MIN_GAP` passed.
/// - Suppresses flap oscillations (`Hard -> Green -> Hard`) and steady pressure until
///   `PRESSURE_SWEEP_COOLDOWN` has elapsed.
#[derive(Debug)]
pub(crate) struct PressureSweepTrigger {
    last_sweep_at: Option<std::time::Instant>,
    highest_swept_level: super::super::governor::Level,
    sweeps: u32,
}

impl Default for PressureSweepTrigger {
    fn default() -> Self {
        Self::new()
    }
}

impl PressureSweepTrigger {
    pub(crate) const fn new() -> Self {
        Self {
            last_sweep_at: None,
            highest_swept_level: super::super::governor::Level::Green,
            sweeps: 0,
        }
    }

    #[inline]
    pub(crate) const fn exhausted(&self) -> bool {
        self.sweeps >= MAX_PRESSURE_SWEEPS
    }

    pub(crate) fn observe(
        &mut self,
        now: std::time::Instant,
        level: super::super::governor::Level,
        free_mb: u32,
    ) -> Option<PressureSweepDecision> {
        if level == super::super::governor::Level::Green || self.exhausted() {
            return None;
        }
        let escalated = level > self.highest_swept_level;
        if let Some(prev) = self.last_sweep_at {
            let elapsed = now.saturating_duration_since(prev);
            let min_gap = if escalated {
                PRESSURE_ESCALATION_MIN_GAP
            } else {
                PRESSURE_SWEEP_COOLDOWN
            };
            if elapsed < min_gap {
                return None;
            }
        }
        self.sweeps = self.sweeps.saturating_add(1);
        self.last_sweep_at = Some(now);
        if level > self.highest_swept_level {
            self.highest_swept_level = level;
        }
        Some(PressureSweepDecision {
            sweep_index: self.sweeps,
            level,
            free_mb,
        })
    }
}

static PRESSURE_SWEEP_EXHAUSTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static PRESSURE_SWEEP_IN_FLIGHT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static PRESSURE_MONITOR: std::sync::Mutex<PressureSweepTrigger> =
    std::sync::Mutex::new(PressureSweepTrigger::new());

/// Called strictly from the `ucl-dmem-governor` background thread. Zero work when `Green`,
/// when `UCL_ACTIVITY` or `UCL_OTHER_MEM_SWEEP` is disabled, while another sweep is in flight,
/// or once `MAX_PRESSURE_SWEEPS` have fired. Captures strictly outside `PRESSURE_MONITOR`.
pub(in crate::hle::d3d12x) fn maybe_run_pressure_sweep(
    level: super::super::governor::Level,
    free_mb: u32,
) -> bool {
    if level == super::super::governor::Level::Green
        || !other_mem_sweep_enabled()
        || !super::enabled()
        || PRESSURE_SWEEP_EXHAUSTED.load(std::sync::atomic::Ordering::Acquire)
    {
        return false;
    }
    if PRESSURE_SWEEP_IN_FLIGHT
        .compare_exchange(
            false,
            true,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        )
        .is_err()
    {
        return false;
    }
    struct InFlightGuard;
    impl Drop for InFlightGuard {
        fn drop(&mut self) {
            PRESSURE_SWEEP_IN_FLIGHT.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    let _in_flight = InFlightGuard;
    let now = std::time::Instant::now();
    let (decision, exhausted) = match PRESSURE_MONITOR.try_lock() {
        Ok(mut m) => (m.observe(now, level, free_mb), m.exhausted()),
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let mut m = e.into_inner();
            (m.observe(now, level, free_mb), m.exhausted())
        }
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    if exhausted {
        PRESSURE_SWEEP_EXHAUSTED.store(true, std::sync::atomic::Ordering::Release);
    }
    let Some(decision) = decision else {
        return false;
    };
    let sweep = capture();
    let tag = decision.tag();
    crate::hle::kernelx::log_physical_frees();
    for line in sweep.format_lines(&tag).into_iter().chain(crate::alloc_guard::sites::lines(40)) {
        crate::xlog_info!("{line}");
    }
    true
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use super::*;
    use std::time::{Duration, Instant};

    const MIB: i64 = 1 << 20;

    #[test]
    fn growth_sweep_trigger_respects_baseline_threshold_cooldown_and_max_cap() {
        let mut trig = GrowthSweepTrigger::new();
        let t0 = Instant::now();
        let mut probe_calls = 0usize;

        // 1. Before 300 s baseline: never probes or triggers.
        for secs in [0u64, 60, 180, 299] {
            let decision = trig.observe(t0 + Duration::from_secs(secs), || {
                probe_calls += 1;
                Some(4000 * MIB)
            });
            assert_eq!(decision, None);
        }
        assert_eq!(probe_calls, 0, "must not sample other commit before 300 s baseline");

        // 2. At 300 s: captures baseline (1000 MiB) without firing an extra sweep.
        let base_res = trig.observe(t0 + Duration::from_secs(300), || {
            probe_calls += 1;
            Some(1000 * MIB)
        });
        assert_eq!(base_res, None);
        assert_eq!(probe_calls, 1);

        // 3. During 300 s post-baseline cooldown (e.g. t = 450 s, 599 s): throttled even on +3000 MiB spike.
        for secs in [302u64, 450, 599] {
            let decision = trig.observe(t0 + Duration::from_secs(secs), || {
                probe_calls += 1;
                Some(4000 * MIB)
            });
            assert_eq!(decision, None);
        }
        assert_eq!(probe_calls, 1, "must not probe during 300 s cooldown window");

        // 4. At 600 s with growth 1 byte below 1536 MiB -> no trigger.
        let just_below = trig.observe(t0 + Duration::from_secs(600), || {
            probe_calls += 1;
            Some(1000 * MIB + (GROWTH_TRIGGER_BYTES as i64) - 1)
        });
        assert_eq!(just_below, None);
        assert_eq!(probe_calls, 2);

        // 5. At 1140 s with +1536 MiB exact threshold -> triggers extra sweep #1 immediately.
        let d1 = trig
            .observe(t0 + Duration::from_secs(1140), || {
                probe_calls += 1;
                Some(1000 * MIB + GROWTH_TRIGGER_BYTES as i64)
            })
            .expect("expected growth sweep #1 at >= 1536 MiB above 300 s baseline");
        assert_eq!(
            d1,
            GrowthSweepDecision {
                sweep_index: 1,
                delta_bytes: GROWTH_TRIGGER_BYTES,
                elapsed_secs: 1140,
            }
        );
        assert_eq!(d1.tag(), "growth#1 +1536MB @1140s");

        // 6. Within 300 s after sweep #1 (1142 s, 1439 s): throttled despite +3750 MiB spike.
        for secs in [1142u64, 1439] {
            assert_eq!(
                trig.observe(t0 + Duration::from_secs(secs), || {
                    probe_calls += 1;
                    Some(4750 * MIB)
                }),
                None
            );
        }
        assert_eq!(probe_calls, 3, "must not probe while throttled after sweep #1");

        // 7. At 1440 s (+300 s cooldown elapsed, +3750 MiB spike) -> sweep #2.
        let d2 = trig
            .observe(t0 + Duration::from_secs(1440), || {
                probe_calls += 1;
                Some(4750 * MIB)
            })
            .expect("expected growth sweep #2 after 300 s cooldown");
        assert_eq!(d2.sweep_index, 2);
        assert_eq!(d2.delta_bytes >> 20, 3750);
        assert_eq!(d2.tag(), "growth#2 +3750MB @1440s");

        // 8. At 1740 s (+300 s cooldown elapsed, +3840 MiB spike) -> sweep #3 (max).
        let d3 = trig
            .observe(t0 + Duration::from_secs(1740), || {
                probe_calls += 1;
                Some(4840 * MIB)
            })
            .expect("expected growth sweep #3");
        assert_eq!(d3.sweep_index, 3);
        assert!(trig.exhausted());

        // 9. After MAX_GROWTH_SWEEPS (3): permanently suppressed, zero further probes even +1000 s later.
        let probes_at_cap = probe_calls;
        assert_eq!(
            trig.observe(t0 + Duration::from_secs(3000), || {
                probe_calls += 1;
                Some(9000 * MIB)
            }),
            None
        );
        assert_eq!(probe_calls, probes_at_cap);
    }

    #[test]
    fn growth_sweep_trigger_handles_negative_baseline_without_underflow() {
        let mut trig = GrowthSweepTrigger::new();
        let t0 = Instant::now();
        assert_eq!(trig.observe(t0, || Some(0)), None);
        // Baseline at 300 s is -100 MiB (possible when Snapshot::other aliases).
        assert_eq!(trig.observe(t0 + Duration::from_secs(300), || Some(-100 * MIB)), None);
        // At 600 s, +1436 MiB is exactly 1536 MiB above -100 MiB -> triggers.
        let d = trig
            .observe(t0 + Duration::from_secs(600), || Some(1436 * MIB))
            .expect("signed delta from negative baseline must trigger cleanly");
        assert_eq!(d.sweep_index, 1);
        assert_eq!(d.delta_bytes, GROWTH_TRIGGER_BYTES);
    }

    #[test]
    fn other_mem_sweep_env_parser_defaults_on_and_disables_zero_false_off() {
        assert!(parse_other_mem_sweep_enabled(None));
        assert!(parse_other_mem_sweep_enabled(Some("")));
        assert!(parse_other_mem_sweep_enabled(Some("1")));
        assert!(parse_other_mem_sweep_enabled(Some("true")));
        assert!(parse_other_mem_sweep_enabled(Some("on")));
        assert!(!parse_other_mem_sweep_enabled(Some("0")));
        assert!(!parse_other_mem_sweep_enabled(Some(" 0 ")));
        assert!(!parse_other_mem_sweep_enabled(Some("false")));
        assert!(!parse_other_mem_sweep_enabled(Some("FALSE")));
        assert!(!parse_other_mem_sweep_enabled(Some("off")));
        assert!(!parse_other_mem_sweep_enabled(Some(" OFF ")));

        let _off = set_other_mem_sweep_enabled_for_test(false);
        assert!(!other_mem_sweep_enabled());
        assert!(
            !maybe_run_growth_sweep(None, None),
            "growth sweep must be skipped when UCL_OTHER_MEM_SWEEP is disabled"
        );
        {
            let _on = set_other_mem_sweep_enabled_for_test(true);
            assert!(other_mem_sweep_enabled());
        }
        assert!(!other_mem_sweep_enabled());
    }

    #[test]
    fn other_mem_sweep_heap_env_parser_defaults_off_and_opts_in_explicitly() {
        assert!(!parse_other_mem_sweep_heap_enabled(None));
        assert!(!parse_other_mem_sweep_heap_enabled(Some("")));
        assert!(!parse_other_mem_sweep_heap_enabled(Some("0")));
        assert!(!parse_other_mem_sweep_heap_enabled(Some("false")));
        assert!(!parse_other_mem_sweep_heap_enabled(Some("off")));
        assert!(parse_other_mem_sweep_heap_enabled(Some("1")));
        assert!(parse_other_mem_sweep_heap_enabled(Some(" 1 ")));
        assert!(parse_other_mem_sweep_heap_enabled(Some("true")));
        assert!(parse_other_mem_sweep_heap_enabled(Some("TRUE")));
        assert!(parse_other_mem_sweep_heap_enabled(Some("on")));
        assert!(parse_other_mem_sweep_heap_enabled(Some(" ON ")));
    }

    #[test]
    fn other_mem_sweep_format_lines_reports_phase_timings() {
        let sweep = OtherMemorySweep {
            elapsed_ms: 42,
            heap_summary_ms: 3,
            known_ranges_ms: 11,
            va_regions_ms: 21,
            classify_ms: 7,
            ..Default::default()
        };
        let lines = sweep.format_lines("60s");
        assert!(
            lines[0].contains("phases_ms(heap=3, known=11, va=21, classify=7)"),
            "{}",
            lines[0]
        );
    }

    #[test]
    fn pressure_sweep_noop_when_green_or_disabled() {
        use super::super::super::governor::Level;
        let mut trig = PressureSweepTrigger::new();
        let t0 = Instant::now();
        assert_eq!(trig.observe(t0, Level::Green, 4096), None);
        assert_eq!(trig.observe(t0 + Duration::from_secs(60), Level::Green, 1200), None);
        assert!(!trig.exhausted());

        assert!(!maybe_run_pressure_sweep(Level::Green, 4096));
        let _off = set_other_mem_sweep_enabled_for_test(false);
        assert!(!maybe_run_pressure_sweep(Level::Hard, 500));
        drop(_off);
        if !super::super::enabled() {
            assert!(!maybe_run_pressure_sweep(Level::Critical, 200));
        }
    }

    #[test]
    fn pressure_sweep_hysteresis_cooldown_escalation_and_cap() {
        use super::super::super::governor::Level;
        let mut trig = PressureSweepTrigger::new();
        let t0 = Instant::now();

        // First non-Green fires immediately.
        let d1 = trig.observe(t0, Level::Soft, 888).expect("initial Soft sweep");
        assert_eq!(d1.sweep_index, 1);
        assert_eq!(d1.level, Level::Soft);
        assert_eq!(d1.free_mb, 888);

        // Rapid escalation within 5 s is suppressed.
        assert_eq!(trig.observe(t0 + Duration::from_secs(4), Level::Hard, 590), None);
        // Same level within 30 s is suppressed.
        assert_eq!(trig.observe(t0 + Duration::from_secs(10), Level::Soft, 850), None);

        // Escalation after >= 5 s fires sweep #2.
        let d2 = trig.observe(t0 + Duration::from_secs(5), Level::Hard, 590).expect("escalated Hard sweep");
        assert_eq!(d2.sweep_index, 2);
        assert_eq!(d2.level, Level::Hard);

        // Hard -> Green -> Hard flap within 30 s is suppressed.
        assert_eq!(trig.observe(t0 + Duration::from_secs(15), Level::Green, 1000), None);
        assert_eq!(trig.observe(t0 + Duration::from_secs(34), Level::Hard, 580), None);

        // Escalation to Critical after >= 5 s from Hard sweep fires sweep #3.
        let d3 = trig.observe(t0 + Duration::from_secs(10), Level::Critical, 289).expect("escalated Critical sweep");
        assert_eq!(d3.sweep_index, 3);
        assert_eq!(d3.level, Level::Critical);

        // Steady Critical before 30 s cooldown is suppressed, after 30 s fires sweep #4 (cap).
        assert_eq!(trig.observe(t0 + Duration::from_secs(39), Level::Critical, 200), None);
        let d4 = trig.observe(t0 + Duration::from_secs(40), Level::Critical, 174).expect("final capped sweep");
        assert_eq!(d4.sweep_index, 4);
        assert!(trig.exhausted());

        // Permanently suppressed after MAX_PRESSURE_SWEEPS (4).
        assert_eq!(trig.observe(t0 + Duration::from_secs(600), Level::Critical, 50), None);
    }

    #[test]
    fn pressure_sweep_tag_format() {
        use super::super::super::governor::Level;
        let d1 = PressureSweepDecision { sweep_index: 1, level: Level::Soft, free_mb: 888 };
        let d2 = PressureSweepDecision { sweep_index: 2, level: Level::Hard, free_mb: 590 };
        let d3 = PressureSweepDecision { sweep_index: 3, level: Level::Critical, free_mb: 289 };
        assert_eq!(d1.tag(), "dmem-soft#1 888MB-free");
        assert_eq!(d2.tag(), "dmem-hard#2 590MB-free");
        assert_eq!(d3.tag(), "dmem-critical#3 289MB-free");
    }
}

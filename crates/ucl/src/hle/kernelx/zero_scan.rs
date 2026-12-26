//! Background zero-page diagnostic scanner, VA census, and coherent zero attribution.

use super::*;

/// Bytes found committed in a category during a background zero-page scan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScanTotals {
    /// Committed readable bytes successfully scanned via `ReadProcessMemory`.
    pub committed: u64,
    /// Committed unreadable bytes (e.g. `PAGE_NOACCESS` / `PAGE_GUARD`) skipped without reading.
    pub unreadable: u64,
    /// Subset of `committed` whose scanned 64 KiB pages were all zero.
    pub zero: u64,
    /// Bytes where `ReadProcessMemory` returned failure (concurrent unmap/decommit or unsupported).
    pub read_failed: u64,
}

impl ScanTotals {
    pub fn total_committed(&self) -> u64 {
        self.committed.saturating_add(self.unreadable)
    }
}

/// Startup self-test for the background zero-page scanner: verify `ReadProcessMemory(GetCurrentProcess(), ...)`
/// succeeds and returns the exact bytes of a known non-zero buffer. Returns `Err(GetLastError())` on failure.
pub fn verify_zero_scan_read_process_memory() -> Result<(), u32> {
    let mut expected = [0u8; 64];
    for (i, b) in expected.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(0xA5);
    }
    let mut got = [0u8; 64];
    let ok = unsafe { safe_read_bytes(thr::GetCurrentProcess(), expected.as_ptr() as usize, &mut got) };
    if ok && got == expected {
        Ok(())
    } else {
        Err(unsafe { fnd::GetLastError() })
    }
}

/// Full user-space `VirtualQuery` census (metadata only, zero memory reads) classifying committed
/// memory by `MEM_PRIVATE` / `MEM_MAPPED` / `MEM_IMAGE` and read accessibility.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VaCensus {
    pub private_readable: u64,
    pub private_unreadable: u64,
    pub mapped_readable: u64,
    pub mapped_unreadable: u64,
    pub image_readable: u64,
    pub image_unreadable: u64,
    pub other_readable: u64,
    pub other_unreadable: u64,
}

impl VaCensus {
    pub fn total_readable(&self) -> u64 {
        self.private_readable
            .saturating_add(self.mapped_readable)
            .saturating_add(self.image_readable)
            .saturating_add(self.other_readable)
    }

    pub fn total_unreadable(&self) -> u64 {
        self.private_unreadable
            .saturating_add(self.mapped_unreadable)
            .saturating_add(self.image_unreadable)
            .saturating_add(self.other_unreadable)
    }

    pub fn total_committed(&self) -> u64 {
        self.total_readable().saturating_add(self.total_unreadable())
    }

    pub fn private_total(&self) -> u64 {
        self.private_readable.saturating_add(self.private_unreadable)
    }

    pub fn mapped_total(&self) -> u64 {
        self.mapped_readable.saturating_add(self.mapped_unreadable)
    }

    pub fn image_total(&self) -> u64 {
        self.image_readable.saturating_add(self.image_unreadable)
    }
}

/// Zero-page breakdown for a single `coherent_title` allocation (`TITLE_COHERENT_ALLOCS`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoherentAllocZero {
    pub base: usize,
    pub size: u64,
    pub from_xmem: bool,
    pub flags_or_attrs: u64,
    pub zero_total: u64,
    pub zero_rt_ds_uav: u64,
    pub zero_sampled: u64,
    pub zero_tail: u64,
}

/// Zero-page breakdown of committed `sparse_cpu` pages grouped by `0049` tile state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseCpuZeroBreakdown {
    pub gpu_telem_enabled: bool,
    pub cpu_written: ScanTotals,
    pub unsent_gpu_written: ScanTotals,
    pub unsent_pinned_only: ScanTotals,
    pub unsent_aliased_only: ScanTotals,
    pub unsent_untouched: ScanTotals,
    pub lazy: ScanTotals,
    pub mirrored: ScanTotals,
    pub unmapped: ScanTotals,
    /// Non-exclusive unsent overlaps (matching `0049` `sparse tile activity`).
    pub unsent_gpu_any: ScanTotals,
    pub unsent_pinned_any: ScanTotals,
    pub unsent_aliased_any: ScanTotals,
}

impl SparseCpuZeroBreakdown {
    pub(super) fn record(&mut self, flags: Option<u8>, bytes: u64, is_zero: bool) {
        use crate::hle::d3d12x::sparse::{
            TILE_FLAG_ALIASED, TILE_FLAG_CPU_WRITTEN, TILE_FLAG_GPU_WRITTEN, TILE_FLAG_LAZY,
            TILE_FLAG_MIRRORED, TILE_FLAG_PINNED,
        };
        let add = |t: &mut ScanTotals| {
            t.committed = t.committed.saturating_add(bytes);
            if is_zero {
                t.zero = t.zero.saturating_add(bytes);
            }
        };
        let Some(f) = flags else {
            add(&mut self.unmapped);
            return;
        };
        if f & TILE_FLAG_MIRRORED != 0 {
            add(&mut self.mirrored);
        } else if f & TILE_FLAG_LAZY != 0 {
            add(&mut self.lazy);
        } else if f & TILE_FLAG_CPU_WRITTEN != 0 {
            add(&mut self.cpu_written);
        } else {
            let gpu = f & TILE_FLAG_GPU_WRITTEN != 0;
            let pinned = f & TILE_FLAG_PINNED != 0;
            let aliased = f & TILE_FLAG_ALIASED != 0;
            if gpu {
                add(&mut self.unsent_gpu_any);
            }
            if pinned {
                add(&mut self.unsent_pinned_any);
            }
            if aliased {
                add(&mut self.unsent_aliased_any);
            }
            if gpu {
                add(&mut self.unsent_gpu_written);
            } else if pinned {
                add(&mut self.unsent_pinned_only);
            } else if aliased {
                add(&mut self.unsent_aliased_only);
            } else {
                add(&mut self.unsent_untouched);
            }
        }
    }
}

/// Snapshot produced by the low-frequency background zero-page scanner (`UCL_ACTIVITY=1`).
/// Separates GPU-visible memory (hard to demand-commit without GPU page faults) from CPU-only
/// title memory (candidate for first-write demand commit in the host runner), and cross-checks
/// tracked totals against a full `VirtualQuery` address-space census and untracked private zero scan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ZeroScanReport {
    pub elapsed_ms: u64,
    pub coherent_title: ScanTotals,
    pub coherent_title_noaccess: u64,
    pub coherent_ucl_free: ScanTotals,
    pub sparse_cpu: ScanTotals,
    pub gpu_fallback: ScanTotals,
    pub gpu_fallback_reserved: u64,
    pub cpu_plain: ScanTotals,
    pub cpu_plain_reserved: u64,
    pub phys_plain_home: ScanTotals,
    pub phys_alloc: u64,
    pub phys_mapped_away: u64,
    pub phys_lazy_uncommitted: u64,
    pub va_census: VaCensus,
    pub untracked_private: ScanTotals,
    pub sparse_by_tile: SparseCpuZeroBreakdown,
    pub coherent_alloc_count: usize,
    pub coherent_zero_rt_ds_uav: u64,
    pub coherent_zero_sampled: u64,
    pub coherent_zero_tail: u64,
    pub coherent_top_allocs: Vec<CoherentAllocZero>,
    /// those zeros by what was named there, all and of each of `coherent_top_allocs`
    pub coherent_use: window_use::ZeroUse,
    pub coherent_top_use: Vec<window_use::ZeroUse>,
    /// `window_use::measure`
    pub coherent_unwritten: Vec<String>,
}

impl ZeroScanReport {
    pub fn tracked_readable(&self) -> u64 {
        self.coherent_title
            .committed
            .saturating_add(self.coherent_ucl_free.committed)
            .saturating_add(self.sparse_cpu.committed)
            .saturating_add(self.gpu_fallback.committed)
            .saturating_add(self.cpu_plain.committed)
            .saturating_add(self.phys_plain_home.committed)
    }

    pub fn tracked_unreadable(&self) -> u64 {
        self.coherent_title
            .unreadable
            .saturating_add(self.coherent_ucl_free.unreadable)
            .saturating_add(self.sparse_cpu.unreadable)
            .saturating_add(self.gpu_fallback.unreadable)
            .saturating_add(self.cpu_plain.unreadable)
            .saturating_add(self.phys_plain_home.unreadable)
    }

    pub fn tracked_committed(&self) -> u64 {
        self.tracked_readable().saturating_add(self.tracked_unreadable())
    }

    pub fn untracked_committed(&self) -> u64 {
        self.va_census.total_committed().saturating_sub(self.tracked_committed())
    }

    pub fn untracked_readable(&self) -> u64 {
        self.va_census.total_readable().saturating_sub(self.tracked_readable())
    }

    pub fn total_read_failed(&self) -> u64 {
        self.coherent_title
            .read_failed
            .saturating_add(self.coherent_ucl_free.read_failed)
            .saturating_add(self.sparse_cpu.read_failed)
            .saturating_add(self.gpu_fallback.read_failed)
            .saturating_add(self.cpu_plain.read_failed)
            .saturating_add(self.phys_plain_home.read_failed)
            .saturating_add(self.untracked_private.read_failed)
    }

    pub fn format_line(&self, scan_num: u32) -> String {
        let mb = |b: u64| b >> 20;
        format!(
            "memory zero-scan (#{scan_num}, {} ms): gpu-visible: coherent_title {}/{} MB zero (noaccess {} MB), coherent_ucl_free {}/{} MB zero, sparse_cpu {}/{} MB zero, gpu_fallback {}/{} MB zero (res {} MB); cpu-only: title_plain {}/{} MB zero (res {} MB), phys_plain_home {}/{} MB zero (phys_alloc {} MB, mapped_away {} MB, lazy_uncommitted {} MB); read_failed {} MB; va-census: committed {} MB (readable {} MB, unreadable {} MB; priv {} MB, mapped {} MB, image {} MB), tracked {} MB (readable {} MB), untracked {} MB (readable {} MB, priv_zero {}/{} MB)",
            self.elapsed_ms,
            mb(self.coherent_title.zero),
            mb(self.coherent_title.committed),
            mb(self.coherent_title_noaccess),
            mb(self.coherent_ucl_free.zero),
            mb(self.coherent_ucl_free.committed),
            mb(self.sparse_cpu.zero),
            mb(self.sparse_cpu.committed),
            mb(self.gpu_fallback.zero),
            mb(self.gpu_fallback.committed),
            mb(self.gpu_fallback_reserved),
            mb(self.cpu_plain.zero),
            mb(self.cpu_plain.committed),
            mb(self.cpu_plain_reserved),
            mb(self.phys_plain_home.zero),
            mb(self.phys_plain_home.committed),
            mb(self.phys_alloc),
            mb(self.phys_mapped_away),
            mb(self.phys_lazy_uncommitted),
            mb(self.total_read_failed()),
            mb(self.va_census.total_committed()),
            mb(self.va_census.total_readable()),
            mb(self.va_census.total_unreadable()),
            mb(self.va_census.private_total()),
            mb(self.va_census.mapped_total()),
            mb(self.va_census.image_total()),
            mb(self.tracked_committed()),
            mb(self.tracked_readable()),
            mb(self.untracked_committed()),
            mb(self.untracked_readable()),
            mb(self.untracked_private.zero),
            mb(self.untracked_private.committed),
        )
    }

    pub fn format_sparse_tile_line(&self, scan_num: u32) -> String {
        let mb = |b: u64| b >> 20;
        let s = &self.sparse_by_tile;
        format!(
            "memory zero-scan (#{scan_num}) sparse_cpu by tile (gpu_telem={}): cpu-written {}/{} MB, gpu-written {}/{} MB, pinned-only {}/{} MB, aliased-only {}/{} MB, untouched {}/{} MB, lazy {}/{} MB, mirrored {}/{} MB, unmapped {}/{} MB; unsent-overlaps: gpu_any {}/{} MB, pinned_any {}/{} MB, aliased_any {}/{} MB",
            if s.gpu_telem_enabled { "on" } else { "off" },
            mb(s.cpu_written.zero),
            mb(s.cpu_written.committed),
            mb(s.unsent_gpu_written.zero),
            mb(s.unsent_gpu_written.committed),
            mb(s.unsent_pinned_only.zero),
            mb(s.unsent_pinned_only.committed),
            mb(s.unsent_aliased_only.zero),
            mb(s.unsent_aliased_only.committed),
            mb(s.unsent_untouched.zero),
            mb(s.unsent_untouched.committed),
            mb(s.lazy.zero),
            mb(s.lazy.committed),
            mb(s.mirrored.zero),
            mb(s.mirrored.committed),
            mb(s.unmapped.zero),
            mb(s.unmapped.committed),
            mb(s.unsent_gpu_any.zero),
            mb(s.unsent_gpu_any.committed),
            mb(s.unsent_pinned_any.zero),
            mb(s.unsent_pinned_any.committed),
            mb(s.unsent_aliased_any.zero),
            mb(s.unsent_aliased_any.committed),
        )
    }

    pub fn format_coherent_alloc_lines(&self, scan_num: u32) -> Vec<String> {
        let mb = |b: u64| b >> 20;
        let mut lines = Vec::with_capacity(1 + self.coherent_top_allocs.len());
        lines.push(format!(
            "memory zero-scan (#{scan_num}) coherent_title breakdown ({} allocs): zero {}/{} MB [not-kept-rt/ds/uav {} MB, sampled-tex {} MB, tail/other {} MB]",
            self.coherent_alloc_count,
            mb(self.coherent_title.zero),
            mb(self.coherent_title.committed),
            mb(self.coherent_zero_rt_ds_uav),
            mb(self.coherent_zero_sampled),
            mb(self.coherent_zero_tail),
        ));
        for (idx, a) in self.coherent_top_allocs.iter().enumerate() {
            let origin = if a.from_xmem {
                format!("XMem attrs={:#x}", a.flags_or_attrs)
            } else {
                format!("VA prot={:#x}", a.flags_or_attrs)
            };
            lines.push(format!(
                "memory zero-scan (#{scan_num}) coherent top #{}: va={:#x} size={} MB zero={} MB [rt/ds/uav={} MB, sampled={} MB, tail={} MB] {}",
                idx + 1,
                a.base,
                mb(a.size),
                mb(a.zero_total),
                mb(a.zero_rt_ds_uav),
                mb(a.zero_sampled),
                mb(a.zero_tail),
                origin,
            ));
        }
        lines.push(format!(
            "memory zero-scan (#{scan_num}) coherent use: {}; {} root views that write where no buffer was placed",
            self.coherent_use,
            window_use::loose_root_views()
        ));
        for (a, u) in self.coherent_top_allocs.iter().zip(&self.coherent_top_use).filter(|(a, _)| a.zero_total >= 16 << 20) {
            lines.push(format!("memory zero-scan (#{scan_num}) coherent use at {:#x}: {u}", a.base));
        }
        lines.extend(self.coherent_unwritten.iter().map(|l| format!("memory zero-scan (#{scan_num}) {l}")));
        lines
    }
}

fn slice_is_all_zero(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        if u64::from_ne_bytes(chunk.try_into().unwrap()) != 0 {
            return false;
        }
    }
    chunks.remainder().iter().all(|&b| b == 0)
}

unsafe fn safe_read_bytes(proc_: HANDLE, addr: usize, dst: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    if addr == 0 || dst.is_empty() {
        return false;
    }
    let mut read = 0usize;
    ReadProcessMemory(proc_, addr as *const c_void, dst.as_mut_ptr() as *mut c_void, dst.len(), &mut read) != 0 && read == dst.len()
}

/// Fault-safe zero check for `[addr, addr + len)` via `ReadProcessMemory(GetCurrentProcess(), ...)`.
/// Samples the first 64 bytes and 3 spaced `u64` words first so pages with data exit early without
/// copying the whole 64 KiB page; copies the full page into `buf` only for zero candidates.
/// Returns `None` if a concurrent unmap/decommit/protection change makes the read fail.
pub(super) unsafe fn safe_page_zero_status(proc_: HANDLE, addr: usize, len: usize, buf: &mut [u8]) -> Option<bool> {
    if addr == 0 || len == 0 || len > buf.len() {
        return None;
    }
    if len <= 64 {
        if !safe_read_bytes(proc_, addr, &mut buf[..len]) {
            return None;
        }
        return Some(slice_is_all_zero(&buf[..len]));
    }
    if !safe_read_bytes(proc_, addr, &mut buf[..64]) {
        return None;
    }
    if !slice_is_all_zero(&buf[..64]) {
        return Some(false);
    }
    let last = len - 8;
    let sample_offsets = [(len / 4) & !7, (len / 2) & !7, last & !7];
    let mut word = [0u8; 8];
    for off in sample_offsets {
        if off < 64 {
            continue;
        }
        if !safe_read_bytes(proc_, addr.saturating_add(off), &mut word) {
            return None;
        }
        if u64::from_ne_bytes(word) != 0 {
            return Some(false);
        }
    }
    if !safe_read_bytes(proc_, addr, &mut buf[..len]) {
        return None;
    }
    Some(slice_is_all_zero(&buf[..len]))
}

/// Sort and coalesce overlapping or adjacent `(base, len)` half-open intervals.
pub(super) fn merge_ranges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|&&(_, len)| len > 0)
        .map(|&(s, len)| (s, s.saturating_add(len)))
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
    merged.into_iter().map(|(s, e)| (s, e - s)).collect()
}

fn ranges_total_bytes(ranges: &[(usize, usize)]) -> u64 {
    ranges.iter().fold(0u64, |acc, &(_, len)| acc.saturating_add(len as u64))
}

/// Subtract sorted or unsorted half-open ranges `sub` (`(base, len)`) from `base_ranges`,
/// returning sorted, coalesced, non-overlapping ranges.
pub(super) fn subtract_ranges(base_ranges: &[(usize, usize)], sub: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let base_merged = merge_ranges(base_ranges);
    let cuts: Vec<(usize, usize)> = merge_ranges(sub)
        .into_iter()
        .map(|(s, len)| (s, s.saturating_add(len)))
        .collect();
    let mut out = Vec::new();
    for (b, len) in base_merged {
        let mut cur = b;
        let end = b.saturating_add(len);
        for &(cs, ce) in &cuts {
            if ce <= cur {
                continue;
            }
            if cs >= end {
                break;
            }
            if cs > cur {
                out.push((cur, cs - cur));
            }
            cur = ce.min(end);
            if cur >= end {
                break;
            }
        }
        if cur < end {
            out.push((cur, end - cur));
        }
    }
    out
}

/// Intersect two half-open `(base, len)` range sets, returning sorted, non-overlapping ranges.
pub(super) fn intersect_ranges(a: &[(usize, usize)], b: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let ma = merge_ranges(a);
    let mb = merge_ranges(b);
    let (mut i, mut j) = (0usize, 0usize);
    let mut out = Vec::new();
    while i < ma.len() && j < mb.len() {
        let (a0, al) = ma[i];
        let (b0, bl) = mb[j];
        let a1 = a0.saturating_add(al);
        let b1 = b0.saturating_add(bl);
        let s = a0.max(b0);
        let e = a1.min(b1);
        if s < e {
            out.push((s, e - s));
        }
        if a1 <= b1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// Total overlapping bytes between a sorted, non-overlapping slice `merged` and `[base, base + len)`.
fn ranges_overlap_bytes(merged: &[(usize, usize)], base: usize, len: usize) -> u64 {
    if merged.is_empty() || len == 0 {
        return 0;
    }
    let end = base.saturating_add(len);
    let mut idx = merged.partition_point(|&(s, l)| s.saturating_add(l) <= base);
    let mut total = 0u64;
    while idx < merged.len() {
        let (s, l) = merged[idx];
        if s >= end {
            break;
        }
        let e = s.saturating_add(l);
        let os = s.max(base);
        let oe = e.min(end);
        if os < oe {
            total = total.saturating_add((oe - os) as u64);
        }
        idx += 1;
    }
    total
}

pub(super) fn push_coalesced_range(out: &mut Vec<(usize, usize)>, start: usize, len: usize) {
    if len == 0 {
        return;
    }
    if let Some(last) = out.last_mut() {
        if last.0.saturating_add(last.1) == start {
            last.1 = last.1.saturating_add(len);
            return;
        }
    }
    out.push((start, len));
}

/// Scan committed, readable 64 KiB pages across `ranges` using fault-safe
/// `ReadProcessMemory(GetCurrentProcess(), ...)` after `VirtualQuery` filtering (skipping
/// `MEM_RESERVE`, `PAGE_NOACCESS`, `PAGE_GUARD`, and `kernelx::lazy` pages without touching them).
/// Invokes `on_page(page_va, bytes, is_zero)` for every successfully read page.
unsafe fn scan_ranges_with(
    ranges: &[(usize, usize)],
    mut on_page: impl FnMut(usize, usize, bool),
) -> ScanTotals {
    const STEP: usize = 64 << 10;
    const YIELD_BYTES: usize = 1 << 20;
    let merged = merge_ranges(ranges);
    let proc_ = thr::GetCurrentProcess();
    let mut buf = vec![0u8; STEP];
    let mut totals = ScanTotals::default();
    let mut since_yield = 0usize;
    for (base, len) in merged {
        if base == 0 || len == 0 {
            continue;
        }
        let range_end = base.saturating_add(len);
        let mut pos = base;
        while pos < range_end {
            let mut mbi: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            let n = mem::VirtualQuery(pos as *const c_void, &mut mbi, std::mem::size_of_val(&mbi));
            if n == 0 || mbi.RegionSize == 0 {
                break;
            }
            let reg_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize).min(range_end);
            if reg_end <= pos {
                break;
            }
            if mbi.State == mem::MEM_COMMIT {
                if is_readable_protect(mbi.Protect) {
                    let mut p = pos;
                    while p < reg_end {
                        let step = STEP.min(reg_end - p);
                        if !lazy::is_marked(p & !(PHYS_PAGE - 1)) {
                            match safe_page_zero_status(proc_, p, step, &mut buf) {
                                Some(true) => {
                                    totals.committed = totals.committed.saturating_add(step as u64);
                                    totals.zero = totals.zero.saturating_add(step as u64);
                                    on_page(p, step, true);
                                }
                                Some(false) => {
                                    totals.committed = totals.committed.saturating_add(step as u64);
                                    on_page(p, step, false);
                                }
                                None => {
                                    totals.read_failed = totals.read_failed.saturating_add(step as u64);
                                }
                            }
                        }
                        p += step;
                        since_yield += step;
                        if since_yield >= YIELD_BYTES {
                            since_yield = 0;
                            std::thread::yield_now();
                        }
                    }
                } else {
                    totals.unreadable = totals.unreadable.saturating_add((reg_end - pos) as u64);
                }
            }
            pos = reg_end;
        }
    }
    totals
}

pub(super) unsafe fn scan_ranges(ranges: &[(usize, usize)]) -> ScanTotals {
    scan_ranges_with(ranges, |_, _, _| {})
}

unsafe fn scan_ranges_collecting_zeros(ranges: &[(usize, usize)]) -> (ScanTotals, Vec<(usize, usize)>) {
    let mut zeros = Vec::new();
    let totals = scan_ranges_with(ranges, |va, len, is_zero| {
        if is_zero {
            push_coalesced_range(&mut zeros, va, len);
        }
    });
    (totals, zeros)
}

unsafe fn scan_sparse_ranges_by_tile(
    ranges: &[(usize, usize)],
    states: &crate::hle::d3d12x::sparse::SparseTileStatesSnapshot,
) -> (ScanTotals, SparseCpuZeroBreakdown) {
    let mut breakdown = SparseCpuZeroBreakdown {
        gpu_telem_enabled: states.gpu_telem_enabled,
        ..Default::default()
    };
    let totals = scan_ranges_with(ranges, |va, len, is_zero| {
        let tile = va & !(PHYS_PAGE - 1);
        breakdown.record(states.get(tile), len as u64, is_zero);
    });
    (totals, breakdown)
}

/// Walk `[start, end)` with `VirtualQuery` (metadata only, zero memory reads) to account for
/// committed bytes by `MEM_PRIVATE` / `MEM_MAPPED` / `MEM_IMAGE` and read accessibility, optionally
/// collecting committed readable `MEM_PRIVATE` spans.
pub(super) unsafe fn virtual_query_va_census_range_with_private(
    start: usize,
    end: usize,
    collect_private_readable: bool,
) -> (VaCensus, Vec<(usize, usize)>) {
    let mut census = VaCensus::default();
    let mut priv_readable = Vec::new();
    let mut addr = start;
    while addr < end {
        let mut mbi: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        let n = mem::VirtualQuery(addr as *const c_void, &mut mbi, std::mem::size_of_val(&mbi));
        if n == 0 || mbi.RegionSize == 0 {
            break;
        }
        let reg_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if reg_end <= addr {
            break;
        }
        if mbi.State == mem::MEM_COMMIT {
            let span_len = reg_end.min(end) - addr;
            let bytes = span_len as u64;
            let readable = is_readable_protect(mbi.Protect);
            match (mbi.Type, readable) {
                (mem::MEM_PRIVATE, true) => {
                    census.private_readable = census.private_readable.saturating_add(bytes);
                    if collect_private_readable && span_len > 0 {
                        push_coalesced_range(&mut priv_readable, addr, span_len);
                    }
                }
                (mem::MEM_PRIVATE, false) => census.private_unreadable = census.private_unreadable.saturating_add(bytes),
                (mem::MEM_MAPPED, true) => census.mapped_readable = census.mapped_readable.saturating_add(bytes),
                (mem::MEM_MAPPED, false) => census.mapped_unreadable = census.mapped_unreadable.saturating_add(bytes),
                (mem::MEM_IMAGE, true) => census.image_readable = census.image_readable.saturating_add(bytes),
                (mem::MEM_IMAGE, false) => census.image_unreadable = census.image_unreadable.saturating_add(bytes),
                (_, true) => census.other_readable = census.other_readable.saturating_add(bytes),
                (_, false) => census.other_unreadable = census.other_unreadable.saturating_add(bytes),
            }
        }
        addr = reg_end;
    }
    (census, priv_readable)
}

#[cfg(test)]
pub(super) unsafe fn virtual_query_va_census_range(start: usize, end: usize) -> VaCensus {
    virtual_query_va_census_range_with_private(start, end, false).0
}

/// Walk the entire user-mode address space with `VirtualQuery` (metadata only, zero memory reads)
/// to account for all committed bytes by `MEM_PRIVATE` / `MEM_MAPPED` / `MEM_IMAGE` and readability,
/// returning committed readable `MEM_PRIVATE` ranges for untracked zero-page scanning.
unsafe fn virtual_query_va_census_with_private() -> (VaCensus, Vec<(usize, usize)>) {
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    let mut si: SYSTEM_INFO = std::mem::zeroed();
    GetSystemInfo(&mut si);
    let min_addr = si.lpMinimumApplicationAddress as usize;
    let max_addr = match si.lpMaximumApplicationAddress as usize {
        0 => 0x0000_7FFF_FFFF_FFFFusize,
        v => v,
    };
    virtual_query_va_census_range_with_private(min_addr, max_addr, true)
}

/// Attribute `coherent_zero_runs` against live placed GPU-owned/not-kept RT/DS/UAV textures and
/// sampled textures, returning global `(rt_ds_uav, sampled, tail)` zero bytes and top 20
/// `coherent_title` allocations sorted by zero bytes descending.
pub(super) fn attribute_coherent_zeros(
    allocs: &[(usize, CoherentAllocMeta)],
    coherent_zero_runs: &[(usize, usize)],
    placed_gpu_owned_raw: &[(usize, usize)],
    placed_sampled_raw: &[(usize, usize)],
) -> (u64, u64, u64, Vec<CoherentAllocZero>) {
    let zeros_merged = merge_ranges(coherent_zero_runs);
    let gpu_owned_merged = merge_ranges(placed_gpu_owned_raw);
    let sampled_merged = merge_ranges(placed_sampled_raw);

    let zero_in_gpu_owned = intersect_ranges(&zeros_merged, &gpu_owned_merged);
    let zero_not_gpu_owned = subtract_ranges(&zeros_merged, &gpu_owned_merged);
    let zero_in_sampled = intersect_ranges(&zero_not_gpu_owned, &sampled_merged);

    let total_zero = ranges_total_bytes(&zeros_merged);
    let global_rt_ds_uav = ranges_total_bytes(&zero_in_gpu_owned);
    let global_sampled = ranges_total_bytes(&zero_in_sampled);
    let global_tail = total_zero.saturating_sub(global_rt_ds_uav.saturating_add(global_sampled));

    let mut per_alloc: Vec<CoherentAllocZero> = allocs
        .iter()
        .filter_map(|&(base, meta)| {
            let zero_total = ranges_overlap_bytes(&zeros_merged, base, meta.size);
            if zero_total == 0 {
                return None;
            }
            let zero_rt_ds_uav = ranges_overlap_bytes(&zero_in_gpu_owned, base, meta.size);
            let zero_sampled = ranges_overlap_bytes(&zero_in_sampled, base, meta.size);
            let zero_tail = zero_total.saturating_sub(zero_rt_ds_uav.saturating_add(zero_sampled));
            Some(CoherentAllocZero {
                base,
                size: meta.size as u64,
                from_xmem: meta.from_xmem,
                flags_or_attrs: meta.flags_or_attrs,
                zero_total,
                zero_rt_ds_uav,
                zero_sampled,
                zero_tail,
            })
        })
        .collect();
    per_alloc.sort_unstable_by(|a, b| b.zero_total.cmp(&a.zero_total).then_with(|| b.size.cmp(&a.size)));
    per_alloc.truncate(20);
    (global_rt_ds_uav, global_sampled, global_tail, per_alloc)
}

/// Run one background zero-page diagnostic scan over UCL-owned and title-allocated memory regions,
/// merging and making all tracked categories pairwise disjoint before scanning, followed by a
/// full-VA `VirtualQuery` census and an untracked `MEM_PRIVATE` zero scan.
///
/// `window_only`: only the title's memory in the coherent windows is read. A full scan reads all
/// the process has committed, also what nobody used yet (which takes memory then) and what Windows
/// paged out: 90-130 s on a PC with 16 GB under a large title, and 1-2 s on the PS5.
pub fn scan_zero_memory_snapshot(window_only: bool) -> ZeroScanReport {
    let t0 = std::time::Instant::now();
    let uma = crate::gpu::uma::get();
    let committed_win_ranges = merge_ranges(&uma.map_or_else(Vec::new, |u| u.committed_ranges()));
    let raw_sparse_ranges = uma.map_or_else(Vec::new, |u| u.sparse_window_ranges());

    let (coherent_allocs, mut raw_coherent_title, raw_coherent_noaccess) = {
        let g = TITLE_COHERENT_ALLOCS.lock().unwrap();
        let mut allocs = Vec::with_capacity(g.len());
        let mut ranges = Vec::with_capacity(g.len());
        let mut noaccess = Vec::new();
        for (&base, &meta) in g.iter() {
            allocs.push((base, meta));
            ranges.push((base, meta.size));
            if meta.noaccess_only {
                noaccess.push((base, meta.size));
            }
        }
        (allocs, ranges, noaccess)
    };

    let (raw_gpu_fb, raw_cpu_plain) = {
        let g = TITLE_REGIONS.lock().unwrap();
        let mut gpu = Vec::new();
        let mut cpu = Vec::new();
        for (&base, &r) in g.iter() {
            match r.kind {
                TitleRegionKind::GpuFallback => gpu.push((base, r.size)),
                TitleRegionKind::CpuPlain => cpu.push((base, r.size)),
            }
        }
        (gpu, cpu)
    };

    let (mut raw_phys_plain, phys_alloc) = {
        let g = PHYS_BLOCKS.lock().unwrap();
        let mut plain = Vec::new();
        let mut alloc = 0u64;
        for &PhysBlock { count, live, home, .. } in g.values() {
            let bytes = count.saturating_mul(PHYS_PAGE);
            alloc = alloc.saturating_add((live.saturating_mul(PHYS_PAGE)) as u64);
            if home == 0 || bytes == 0 {
                continue;
            }
            if uma.is_some_and(|u| u.contains(home)) {
                raw_coherent_title.push((home, bytes));
            } else if !uma.is_some_and(|u| u.is_sparse(home)) {
                plain.push((home, bytes));
            }
        }
        (plain, alloc)
    };
    let (away_ranges, phys_mapped_away) = {
        let g = AWAY.lock().unwrap();
        if let Some(a) = g.as_ref() {
            let ranges: Vec<(usize, usize)> = a.at.keys().map(|&va| (va, PHYS_PAGE)).collect();
            let bytes = (a.at.len() as u64).saturating_mul(PHYS_PAGE as u64);
            (ranges, bytes)
        } else {
            (Vec::new(), 0)
        }
    };
    let phys_lazy_uncommitted = (lazy::count() as u64).saturating_mul(PHYS_PAGE as u64);

    // Coalesce and make all 6 tracked categories strictly pairwise disjoint before scanning so no
    // byte can ever be double-counted across UMA allocations, physical homes, GPU-fallback, or
    // mapped-away physical pages.
    let coherent_title_ranges = merge_ranges(&raw_coherent_title);
    let coherent_title_noaccess = ranges_total_bytes(&merge_ranges(&raw_coherent_noaccess));
    let coherent_ucl_free_ranges = subtract_ranges(&committed_win_ranges, &coherent_title_ranges);
    let sparse_win_ranges = subtract_ranges(&raw_sparse_ranges, &committed_win_ranges);

    let mut covered = Vec::with_capacity(committed_win_ranges.len() + sparse_win_ranges.len());
    covered.extend_from_slice(&committed_win_ranges);
    covered.extend_from_slice(&sparse_win_ranges);
    let covered = merge_ranges(&covered);

    let gpu_fb_ranges = subtract_ranges(&raw_gpu_fb, &covered);
    let gpu_fb_res = ranges_total_bytes(&gpu_fb_ranges);

    let mut covered_gpu = Vec::with_capacity(covered.len() + gpu_fb_ranges.len());
    covered_gpu.extend_from_slice(&covered);
    covered_gpu.extend_from_slice(&gpu_fb_ranges);
    let covered_gpu = merge_ranges(&covered_gpu);

    let cpu_plain_ranges = subtract_ranges(&raw_cpu_plain, &covered_gpu);
    let cpu_plain_res = ranges_total_bytes(&cpu_plain_ranges);

    let mut covered_all = Vec::with_capacity(covered_gpu.len() + cpu_plain_ranges.len());
    covered_all.extend_from_slice(&covered_gpu);
    covered_all.extend_from_slice(&cpu_plain_ranges);
    let covered_all = merge_ranges(&covered_all);

    raw_phys_plain.extend_from_slice(&away_ranges);
    let phys_plain_ranges = subtract_ranges(&raw_phys_plain, &covered_all);

    let mut covered_tracked = Vec::with_capacity(covered_all.len() + phys_plain_ranges.len());
    covered_tracked.extend_from_slice(&covered_all);
    covered_tracked.extend_from_slice(&phys_plain_ranges);
    let covered_tracked = merge_ranges(&covered_tracked);

    // Snapshot sparse tile states and placed texture ranges before scanning (zero locks held during reads).
    let sparse_tile_states = crate::hle::d3d12x::sparse::tile_states_snapshot();
    let (placed_gpu_owned, placed_sampled) = crate::hle::d3d12x::title_textures::placed_texture_ranges_snapshot();
    let live_buffers = crate::hle::d3d12x::real::console_buffer_ranges();
    let all = |ranges| if window_only { Vec::new() } else { ranges };
    let (coherent_ucl_free_ranges, sparse_win_ranges) = (all(coherent_ucl_free_ranges), all(sparse_win_ranges));
    let (gpu_fb_ranges, cpu_plain_ranges, phys_plain_ranges) = (all(gpu_fb_ranges), all(cpu_plain_ranges), all(phys_plain_ranges));

    let (
        (coherent_title, coherent_zero_runs),
        coherent_ucl_free,
        (sparse_cpu, sparse_by_tile),
        gpu_fallback,
        cpu_plain,
        phys_plain_home,
        (va_census, private_readable_ranges),
    ) = unsafe {
        (
            scan_ranges_collecting_zeros(&coherent_title_ranges),
            scan_ranges(&coherent_ucl_free_ranges),
            scan_sparse_ranges_by_tile(&sparse_win_ranges, &sparse_tile_states),
            scan_ranges(&gpu_fb_ranges),
            scan_ranges(&cpu_plain_ranges),
            scan_ranges(&phys_plain_ranges),
            if window_only { Default::default() } else { virtual_query_va_census_with_private() },
        )
    };

    let untracked_priv_ranges = subtract_ranges(&private_readable_ranges, &covered_tracked);
    let untracked_private = unsafe { scan_ranges(&untracked_priv_ranges) };

    let (coherent_zero_rt_ds_uav, coherent_zero_sampled, coherent_zero_tail, coherent_top_allocs) =
        attribute_coherent_zeros(&coherent_allocs, &coherent_zero_runs, &placed_gpu_owned, &placed_sampled);
    let coherent_unwritten = window_use::measure(
        &coherent_title_ranges,
        &coherent_zero_runs,
        &merge_ranges(&placed_gpu_owned.iter().chain(&placed_sampled).copied().collect::<Vec<_>>()),
    );
    let coherent_use = window_use::split(&coherent_zero_runs, &live_buffers);
    let use_at = |a: &CoherentAllocZero| window_use::split(&intersect_ranges(&coherent_zero_runs, &[(a.base, a.size as usize)]), &live_buffers);
    let coherent_top_use = coherent_top_allocs.iter().map(use_at).collect();

    ZeroScanReport {
        elapsed_ms: t0.elapsed().as_millis() as u64,
        coherent_title,
        coherent_title_noaccess,
        coherent_ucl_free,
        sparse_cpu,
        gpu_fallback,
        gpu_fallback_reserved: gpu_fb_res,
        cpu_plain,
        cpu_plain_reserved: cpu_plain_res,
        phys_plain_home,
        phys_alloc,
        phys_mapped_away,
        phys_lazy_uncommitted,
        va_census,
        untracked_private,
        sparse_by_tile,
        coherent_alloc_count: coherent_allocs.len(),
        coherent_zero_rt_ds_uav,
        coherent_zero_sampled,
        coherent_zero_tail,
        coherent_top_allocs,
        coherent_use,
        coherent_top_use,
        coherent_unwritten,
    }
}

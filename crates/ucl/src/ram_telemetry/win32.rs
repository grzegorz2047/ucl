//! Windows Win32/NT memory, hard-fault, working-set, WS-watch, and DXCache FFI helpers.
//!
//! All pure parsers and ABI layout definitions compile on every target so unit tests and
//! platform-neutral callers stay portable. OS calls are gated `#[cfg(windows)]` with clean
//! `#[cfg(not(windows))]` stubs.

use std::collections::HashSet;

/// Default rotating stride for `K32QueryWorkingSetEx` (1 of every 16 pages = 64 KiB stride).
pub(crate) const WS_SAMPLE_STRIDE: usize = 16;
/// Stack-allocated batch size for `K32QueryWorkingSetEx` calls (512 entries = 8 KiB on stack).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) const WS_EX_BATCH: usize = 512;
/// Spans strictly smaller than 64 KiB are sampled 1:1 so small allocations are never skipped.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) const SMALL_SPAN_FULL_THRESHOLD: usize = 64 << 10;
/// OS page size (4 KiB).
pub(crate) const PAGE_BYTES: usize = 0x1000;
/// 64 KiB tracking block size.
pub(crate) const BLOCK_BYTES: usize = 0x1_0000;
/// Explicit disclaimer attached to `private_commit - working_set` everywhere it is reported.
pub(crate) const PRIVATE_MINUS_WS_PROXY_NOTE: &str = "proxy_only_not_measured_pagefile";
/// Windows `PAGE_NOCACHE` (`0x200`) and `PAGE_WRITECOMBINE` (`0x400`) protection modifiers
/// characteristic of WDDM / GPU driver heap mappings (e.g. `0x404`, `0x204`).
pub(crate) const PAGE_NOCACHE_OR_WRITECOMBINE_MASK: u32 = 0x200 | 0x400;
/// Initial `GetWsChangesEx` buffer size (65,536 entries ≈ 2 MiB reusable scratch) to keep
/// working-set watch coverage high across allocation bursts.
pub(crate) const DEFAULT_WS_WATCH_ENTRIES: usize = 65_536;
/// Adaptive `ws_watch` drain cadence (ms): aggressive during overflows, responsive when active,
/// relaxed when idle.
pub(crate) const WS_WATCH_MIN_POLL_MS: u64 = 20;
pub(crate) const WS_WATCH_ACTIVE_POLL_MS: u64 = 50;
pub(crate) const WS_WATCH_IDLE_POLL_MS: u64 = 100;

/// Whether a Win32 region protection value carries `PAGE_NOCACHE` (`0x200`) or
/// `PAGE_WRITECOMBINE` (`0x400`), identifying uncached/write-combined driver heap VA spans.
#[inline]
pub(crate) const fn is_driver_nocache_or_wc_protect(protect: u32) -> bool {
    (protect & PAGE_NOCACHE_OR_WRITECOMBINE_MASK) != 0
}

/// Choose the next sleep duration (ms) for the dedicated `ws_watch` drainer thread.
#[inline]
pub(crate) const fn next_ws_watch_sleep_ms(
    observed_events: usize,
    overflow: bool,
    prev_sleep_ms: u64,
) -> u64 {
    if overflow {
        WS_WATCH_MIN_POLL_MS
    } else if observed_events > 0 {
        WS_WATCH_ACTIVE_POLL_MS
    } else if prev_sleep_ms < WS_WATCH_ACTIVE_POLL_MS {
        WS_WATCH_ACTIVE_POLL_MS
    } else {
        WS_WATCH_IDLE_POLL_MS
    }
}

/// x64 Windows `SYSTEM_PROCESS_INFORMATION` fixed header (`size_of == 0x100` bytes).
///
/// Matches the documented x64 NT ABI for `NtQuerySystemInformation(SystemProcessInformation = 5)`.
/// Pointer-sized fields use `usize` so the struct is `Copy + Send + Sync` with identical alignment
/// and byte offsets on 64-bit targets.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[allow(dead_code)]
pub(crate) struct SystemProcessInformationHeader {
    pub next_entry_offset: u32,                // 0x00
    pub number_of_threads: u32,                // 0x04
    pub working_set_private_size: i64,         // 0x08 (bytes, Vista+)
    pub hard_fault_count: u32,                 // 0x10
    pub number_of_threads_high_watermark: u32, // 0x14
    pub cycle_time: u64,                       // 0x18
    pub create_time: i64,                      // 0x20
    pub user_time: i64,                        // 0x28
    pub kernel_time: i64,                      // 0x30
    pub image_name_length: u16,                // 0x38 (UNICODE_STRING.Length)
    pub image_name_max_length: u16,            // 0x3A (UNICODE_STRING.MaximumLength)
    pub _pad_image_name: u32,                  // 0x3C
    pub image_name_buffer: usize,              // 0x40 (UNICODE_STRING.Buffer)
    pub base_priority: i32,                    // 0x48
    pub _pad_priority: u32,                    // 0x4C
    pub unique_process_id: usize,              // 0x50
    pub inherited_from_unique_process_id: usize, // 0x58
    pub handle_count: u32,                     // 0x60
    pub session_id: u32,                       // 0x64
    pub unique_process_key: usize,             // 0x68
    pub peak_virtual_size: usize,              // 0x70
    pub virtual_size: usize,                   // 0x78
    pub page_fault_count: u32,                 // 0x80
    pub _pad_page_fault: u32,                  // 0x84
    pub peak_working_set_size: usize,          // 0x88
    pub working_set_size: usize,               // 0x90
    pub quota_peak_paged_pool_usage: usize,    // 0x98
    pub quota_paged_pool_usage: usize,         // 0xA0
    pub quota_peak_non_paged_pool_usage: usize, // 0xA8
    pub quota_non_paged_pool_usage: usize,     // 0xB0
    pub pagefile_usage: usize,                 // 0xB8
    pub peak_pagefile_usage: usize,            // 0xC0
    pub private_page_count: usize,             // 0xC8
    pub read_operation_count: i64,             // 0xD0
    pub write_operation_count: i64,            // 0xD8
    pub other_operation_count: i64,            // 0xE0
    pub read_transfer_count: i64,              // 0xE8
    pub write_transfer_count: i64,             // 0xF0
    pub other_transfer_count: i64,             // 0xF8
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<SystemProcessInformationHeader>() == 0x100);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, next_entry_offset) == 0x00);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, working_set_private_size) == 0x08);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, hard_fault_count) == 0x10);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, image_name_length) == 0x38);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, image_name_buffer) == 0x40);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, unique_process_id) == 0x50);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, page_fault_count) == 0x80);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, working_set_size) == 0x90);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, pagefile_usage) == 0xB8);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, private_page_count) == 0xC8);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, read_operation_count) == 0xD0);
    assert!(std::mem::offset_of!(SystemProcessInformationHeader, other_transfer_count) == 0xF8);
};

/// Parsed fields for a target process from `NtQuerySystemInformation(SystemProcessInformation)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct SystemProcessSample {
    pub pid: u32,
    pub hard_fault_count: u32,
    pub working_set_private_bytes: Option<u64>,
    pub working_set_bytes: u64,
    pub private_commit_bytes: u64,
    pub page_fault_count: u32,
}

/// Scheduler state of one thread from `NtQuerySystemInformation(SystemProcessInformation)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SystemThreadState {
    pub tid: u32,
    pub priority: i32,
    pub base_priority: i32,
    pub context_switches: u32,
    /// `KTHREAD_STATE`: 1 = ready, 2 = running, 3 = standby, 5 = waiting.
    pub state: u32,
}

/// Extract the `SYSTEM_THREAD_INFORMATION` records (0x50 bytes each, x64) that follow the
/// `target_pid` header in a raw `SystemProcessInformation` buffer.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn parse_system_thread_states(buf: &[u8], target_pid: u32) -> Vec<SystemThreadState> {
    let Some((offset, hdr)) = find_system_process(buf, target_pid) else { return Vec::new() };
    let first = offset + std::mem::size_of::<SystemProcessInformationHeader>();
    let threads = buf.get(first..).unwrap_or_default().chunks_exact(0x50);
    threads.take(hdr.number_of_threads as usize).map(|t| {
        let at = |o: usize| u32::from_le_bytes(t[o..o + 4].try_into().unwrap());
        SystemThreadState {
            tid: at(0x30),
            priority: at(0x38) as i32,
            base_priority: at(0x3C) as i32,
            context_switches: at(0x40),
            state: at(0x44),
        }
    }).collect()
}

/// Walk a raw `SystemProcessInformation` buffer and extract the record for `target_pid`.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn parse_system_process_info(buf: &[u8], target_pid: u32) -> Option<SystemProcessSample> {
    let (_, hdr) = find_system_process(buf, target_pid)?;
    let pws = (hdr.working_set_private_size > 0)
        .then_some(hdr.working_set_private_size as u64);
    Some(SystemProcessSample {
        pid: target_pid,
        hard_fault_count: hdr.hard_fault_count,
        working_set_private_bytes: pws,
        working_set_bytes: u64::try_from(hdr.working_set_size).unwrap_or(u64::MAX),
        private_commit_bytes: u64::try_from(hdr.private_page_count).unwrap_or(u64::MAX),
        page_fault_count: hdr.page_fault_count,
    })
}

/// Offset and header of the `target_pid` record.
///
/// Alignment-safe (`read_unaligned`), bounds-checked, and cycle-guarded against malformed offsets.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn find_system_process(buf: &[u8], target_pid: u32) -> Option<(usize, SystemProcessInformationHeader)> {
    let hdr_size = std::mem::size_of::<SystemProcessInformationHeader>();
    if buf.len() < hdr_size {
        return None;
    }
    let target = target_pid as usize;
    let mut offset = 0usize;
    let mut steps = 0usize;
    while offset <= buf.len().saturating_sub(hdr_size) {
        steps += 1;
        if steps > 65_536 {
            break;
        }
        // SAFETY: `offset + hdr_size <= buf.len()`, and `read_unaligned` handles arbitrary alignment.
        let hdr = unsafe {
            std::ptr::read_unaligned(
                buf.as_ptr().add(offset) as *const SystemProcessInformationHeader,
            )
        };
        if hdr.unique_process_id == target {
            return Some((offset, hdr));
        }
        if hdr.next_entry_offset == 0 {
            break;
        }
        let Some(next) = offset.checked_add(hdr.next_entry_offset as usize) else {
            break;
        };
        if next <= offset {
            break;
        }
        offset = next;
    }
    None
}

/// Wrap-safe monotonic `u32 -> u64` counter accumulator (e.g. `HardFaultCount`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MonotonicU32 {
    initial_raw: Option<u32>,
    last_raw: Option<u32>,
    since_start: u64,
}

impl MonotonicU32 {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const fn new() -> Self {
        Self {
            initial_raw: None,
            last_raw: None,
            since_start: 0,
        }
    }

    /// Record a new raw `u32` counter observation and return the wrap-safe delta since the previous
    /// sample (`0` on the very first observation, which establishes the baseline).
    ///
    /// Distinguishes genuine `u32` wraparound (`raw.wrapping_sub(prev) < 0x8000_0000`) from small
    /// transient backward jitter or stale out-of-order samples (`prev - raw <= 0x8000_0000`). On
    /// backward jitter, returns `0` and retains `self.last_raw = Some(prev)` so subsequent recovery
    /// neither adds `~2^32` nor double-counts.
    pub(crate) fn update(&mut self, raw: u32) -> u64 {
        match self.last_raw {
            None => {
                self.initial_raw = Some(raw);
                self.last_raw = Some(raw);
                0
            }
            Some(prev) => {
                let delta = if raw >= prev {
                    u64::from(raw - prev)
                } else {
                    let wrapped = raw.wrapping_sub(prev);
                    if wrapped < 0x8000_0000 {
                        u64::from(wrapped)
                    } else {
                        return 0;
                    }
                };
                self.last_raw = Some(raw);
                self.since_start = self.since_start.saturating_add(delta);
                delta
            }
        }
    }

    /// Total wrapped-safe increments observed since the first sample.
    pub(crate) fn total_since_start(&self) -> Option<u64> {
        self.initial_raw.map(|_| self.since_start)
    }

    /// Cumulative process total including the initial baseline observed at telemetry start.
    pub(crate) fn process_total(&self) -> Option<u64> {
        self.initial_raw
            .map(|init| u64::from(init).saturating_add(self.since_start))
    }
}

/// Process memory counters with explicit source attribution for private working set and an
/// explicitly labelled proxy for `private_commit - working_set`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProcessMemorySample {
    pub working_set_bytes: u64,
    pub peak_working_set_bytes: u64,
    pub private_commit_bytes: u64,
    pub private_working_set_bytes: Option<u64>,
    /// `"pmc_ex2"`, `"sys_proc_info"`, or `"unavailable"`.
    pub private_working_set_source: &'static str,
    pub shared_commit_bytes: Option<u64>,
    #[allow(dead_code)]
    pub page_fault_count: u32,
    pub private_minus_ws_proxy_bytes: u64,
    pub private_minus_ws_proxy_note: &'static str,
}

impl ProcessMemorySample {
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn from_parts(
        working_set_bytes: u64,
        peak_working_set_bytes: u64,
        private_commit_bytes: u64,
        private_working_set_bytes: Option<u64>,
        private_working_set_source: &'static str,
        shared_commit_bytes: Option<u64>,
        page_fault_count: u32,
    ) -> Self {
        Self {
            working_set_bytes,
            peak_working_set_bytes,
            private_commit_bytes,
            private_working_set_bytes,
            private_working_set_source,
            shared_commit_bytes,
            page_fault_count,
            private_minus_ws_proxy_bytes: private_commit_bytes.saturating_sub(working_set_bytes),
            private_minus_ws_proxy_note: PRIVATE_MINUS_WS_PROXY_NOTE,
        }
    }
}

/// Host physical RAM and system commit snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostMemoryStatus {
    pub total_phys_bytes: Option<u64>,
    pub avail_phys_bytes: Option<u64>,
    pub system_commit_bytes: Option<u64>,
    pub system_commit_limit_bytes: Option<u64>,
}

/// Decoded `PSAPI_WORKING_SET_EX_BLOCK.Flags` bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WsExPageState {
    pub valid: bool,
    pub shared: bool,
    #[allow(dead_code)]
    pub win32_protection: u32,
}

/// Decode `PSAPI_WORKING_SET_EX_BLOCK.Flags` (bit 0 = Valid, bits 4..=14 = Win32Protection,
/// bit 15 = Shared).
#[inline]
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn parse_ws_ex_flags(flags: usize) -> WsExPageState {
    WsExPageState {
        valid: (flags & 1) != 0,
        win32_protection: ((flags >> 4) & 0x7FF) as u32,
        shared: ((flags >> 15) & 1) != 0,
    }
}

/// Compute page-aligned sample addresses for `[start, start + len)` with rotating `phase` and
/// `stride` (in pages). Spans strictly smaller than 64 KiB are sampled 1:1 (`effective_stride = 1`).
///
/// Returns `(addresses, effective_stride)`.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn sample_page_addresses(
    start: usize,
    len: usize,
    phase: usize,
    stride: usize,
) -> (Vec<usize>, usize) {
    if len == 0 {
        return (Vec::new(), 1);
    }
    let end = start.saturating_add(len);
    let first_page = start & !(PAGE_BYTES - 1);
    let last_page_end = end
        .saturating_add(PAGE_BYTES - 1)
        & !(PAGE_BYTES - 1);
    let span = last_page_end.saturating_sub(first_page);
    if span == 0 {
        return (Vec::new(), 1);
    }
    let total_pages = span / PAGE_BYTES;
    let effective_stride = if span < SMALL_SPAN_FULL_THRESHOLD || stride <= 1 {
        1
    } else {
        stride
    };
    let offset_pages = if effective_stride == 1 {
        0
    } else {
        phase % effective_stride
    };
    if offset_pages >= total_pages {
        return (Vec::new(), effective_stride);
    }
    let count = (total_pages - offset_pages).div_ceil(effective_stride);
    let mut addrs = Vec::with_capacity(count);
    let mut page_idx = offset_pages;
    while page_idx < total_pages {
        if let Some(addr) = first_page.checked_add(page_idx * PAGE_BYTES) {
            addrs.push(addr);
        }
        page_idx = match page_idx.checked_add(effective_stride) {
            Some(n) => n,
            None => break,
        };
    }
    (addrs, effective_stride)
}

/// Result of one rotating `QueryWorkingSetEx` pass over a single owner's intervals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorkingSetSampleResult {
    #[allow(dead_code)]
    pub sampled_pages: u64,
    #[allow(dead_code)]
    pub valid_pages: u64,
    #[allow(dead_code)]
    pub shared_pages: u64,
    pub estimated_resident_bytes: u64,
    pub estimated_shared_bytes: u64,
    /// Exact 4 KiB page VAs confirmed valid in the working set (used by `KnownResidentTracker`).
    pub valid_page_vas: Vec<usize>,
    /// Per-64 KiB block estimated resident bytes `(block_base_64k, bytes)`.
    pub block_resident_bytes: Vec<(usize, u64)>,
}

/// Platform-neutral representation of one `PSAPI_WS_WATCH_INFORMATION_EX` record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct WsChangeRaw {
    pub faulting_pc: usize,
    pub faulting_va: usize,
    pub thread_id: usize,
    #[allow(dead_code)]
    pub flags: usize,
}

/// Parsed batch returned by `parse_ws_changes_ex`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WsChangesBatch {
    /// Observed `(page_va, faulting_pc, thread_id)` working-set additions.
    pub events: Vec<(usize, usize, usize)>,
    /// Number of dropped/lost WS-watch events encoded by a `FaultingPc == 0, FaultingVa != 0`
    /// overflow sentinel.
    pub lost_events: u64,
    /// True if an overflow sentinel was encountered in this batch.
    pub overflow: bool,
}

/// Parse raw `PSAPI_WS_WATCH_INFORMATION_EX` records up to the `FaultingPc == null` terminator.
///
/// Per Windows PSAPI semantics:
/// - `FaultingPc != 0`: valid working-set addition (`FaultingVa` rounded down to 4 KiB page).
/// - `FaultingPc == 0 && FaultingVa != 0`: overflow sentinel; `FaultingVa` carries `lost_events`.
/// - `FaultingPc == 0 && FaultingVa == 0`: normal end-of-list terminator.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn parse_ws_changes_ex(entries: &[WsChangeRaw]) -> WsChangesBatch {
    let mut batch = WsChangesBatch::default();
    for entry in entries {
        if entry.faulting_pc == 0 {
            if entry.faulting_va != 0 {
                batch.lost_events = batch.lost_events.saturating_add(entry.faulting_va as u64);
                batch.overflow = true;
            }
            break;
        }
        let page_va = entry.faulting_va & !(PAGE_BYTES - 1);
        batch.events.push((page_va, entry.faulting_pc, entry.thread_id));
    }
    batch
}

/// Cumulative working-set watch status & coverage accounting.
#[derive(Clone, Debug, Default)]
pub(crate) struct WsWatchState {
    #[allow(dead_code)]
    pub initialized: bool,
    pub available: bool,
    pub observed_events: u64,
    pub lost_events: u64,
    pub overflow_polls: u64,
    #[allow(dead_code)]
    pub poll_count: u64,
    pub buffer_entries: usize,
}

impl WsWatchState {
    pub(crate) fn new() -> Self {
        Self {
            initialized: false,
            available: false,
            observed_events: 0,
            lost_events: 0,
            overflow_polls: 0,
            poll_count: 0,
            buffer_entries: DEFAULT_WS_WATCH_ENTRIES,
        }
    }

    pub(crate) fn record_batch(&mut self, batch: &WsChangesBatch) {
        self.poll_count = self.poll_count.saturating_add(1);
        self.observed_events = self
            .observed_events
            .saturating_add(batch.events.len() as u64);
        if batch.overflow || batch.lost_events > 0 {
            self.lost_events = self.lost_events.saturating_add(batch.lost_events);
            self.overflow_polls = self.overflow_polls.saturating_add(1);
        }
    }

    /// `observed / (observed + lost)`, or `None` when WS-watch is unavailable.
    /// When available with zero events and zero losses, returns `Some(1.0)`.
    pub(crate) fn coverage_ratio(&self) -> Option<f64> {
        if !self.available {
            return None;
        }
        let total = self.observed_events.saturating_add(self.lost_events);
        if total == 0 {
            Some(1.0)
        } else {
            Some(self.observed_events as f64 / total as f64)
        }
    }
}

/// Classification result for `MEM_COMMIT | MEM_MAPPED` regions belonging to NVIDIA DXCache.
/// Raw mapped file paths are matched in memory and immediately discarded.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DxcacheMappedMatch {
    pub alloc_bases: HashSet<usize>,
    pub region_count: usize,
    pub committed_bytes: u64,
}

// =================================================================================================
// Windows implementation
// =================================================================================================

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::c_void;
    use std::sync::OnceLock;

    use windows_sys::core::BOOL;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, FILETIME, HANDLE};
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress, LoadLibraryA};
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetMappedFileNameW, K32GetPerformanceInfo, K32GetProcessMemoryInfo,
        K32QueryWorkingSetEx, PERFORMANCE_INFORMATION, PROCESS_MEMORY_COUNTERS,
        PROCESS_MEMORY_COUNTERS_EX, PROCESS_MEMORY_COUNTERS_EX2, PSAPI_WORKING_SET_EX_INFORMATION,
        PSAPI_WS_WATCH_INFORMATION_EX,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentProcessId, GetCurrentThread, GetThreadTimes, OpenProcess,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };

    const SYSTEM_PROCESS_INFORMATION_CLASS: u32 = 5;
    const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC000_0004u32 as i32;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    const ERROR_NO_MORE_ITEMS: u32 = 259;
    const MAX_NT_SPI_BUF_BYTES: usize = 32 << 20;
    const MAX_WS_WATCH_ENTRIES: usize = 131_072;

    type NtQuerySystemInformationFn = unsafe extern "system" fn(
        system_information_class: u32,
        system_information: *mut c_void,
        system_information_length: u32,
        return_length: *mut u32,
    ) -> i32;

    type InitWsWatchFn = unsafe extern "system" fn(hprocess: HANDLE) -> BOOL;
    type GetWsChangesExFn = unsafe extern "system" fn(
        hprocess: HANDLE,
        lpwatchinfoex: *mut PSAPI_WS_WATCH_INFORMATION_EX,
        cb: *mut u32,
    ) -> BOOL;

    fn resolve_nt_query_system_info() -> Option<NtQuerySystemInformationFn> {
        static FN: OnceLock<Option<NtQuerySystemInformationFn>> = OnceLock::new();
        *FN.get_or_init(|| unsafe {
            let mut hmod = GetModuleHandleA(b"ntdll.dll\0".as_ptr());
            if hmod.is_null() {
                hmod = LoadLibraryA(b"ntdll.dll\0".as_ptr());
            }
            if hmod.is_null() {
                return None;
            }
            let proc = GetProcAddress(hmod, b"NtQuerySystemInformation\0".as_ptr())?;
            Some(std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                NtQuerySystemInformationFn,
            >(proc))
        })
    }

    fn resolve_ws_watch_fns() -> Option<(InitWsWatchFn, GetWsChangesExFn)> {
        static FNS: OnceLock<Option<(InitWsWatchFn, GetWsChangesExFn)>> = OnceLock::new();
        *FNS.get_or_init(|| unsafe {
            // Try kernel32 K32* exports first (Win7+ native fast path).
            let k32 = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
            if !k32.is_null() {
                if let (Some(init), Some(get)) = (
                    GetProcAddress(k32, b"K32InitializeProcessForWsWatch\0".as_ptr()),
                    GetProcAddress(k32, b"K32GetWsChangesEx\0".as_ptr()),
                ) {
                    return Some((
                        std::mem::transmute::<unsafe extern "system" fn() -> isize, InitWsWatchFn>(
                            init,
                        ),
                        std::mem::transmute::<
                            unsafe extern "system" fn() -> isize,
                            GetWsChangesExFn,
                        >(get),
                    ));
                }
            }
            // Fallback to psapi.dll.
            let mut psapi = GetModuleHandleA(b"psapi.dll\0".as_ptr());
            if psapi.is_null() {
                psapi = LoadLibraryA(b"psapi.dll\0".as_ptr());
            }
            if psapi.is_null() {
                return None;
            }
            let init = GetProcAddress(psapi, b"InitializeProcessForWsWatch\0".as_ptr())?;
            let get = GetProcAddress(psapi, b"GetWsChangesEx\0".as_ptr())?;
            Some((
                std::mem::transmute::<unsafe extern "system" fn() -> isize, InitWsWatchFn>(init),
                std::mem::transmute::<unsafe extern "system" fn() -> isize, GetWsChangesExFn>(get),
            ))
        })
    }

    pub(crate) fn current_pid() -> u32 {
        unsafe { GetCurrentProcessId() }
    }

    /// Total kernel + user CPU time consumed by the calling thread in milliseconds via
    /// `GetCurrentThread()` + `GetThreadTimes()`. Returns `None` if the Win32 call fails.
    pub(crate) fn current_thread_cpu_ms() -> Option<f64> {
        let mut creation: FILETIME = unsafe { std::mem::zeroed() };
        let mut exit: FILETIME = unsafe { std::mem::zeroed() };
        let mut kernel: FILETIME = unsafe { std::mem::zeroed() };
        let mut user: FILETIME = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            GetThreadTimes(
                GetCurrentThread(),
                &mut creation,
                &mut exit,
                &mut kernel,
                &mut user,
            )
        };
        if ok == 0 {
            return None;
        }
        let ft_u64 = |ft: FILETIME| (u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime);
        let total_100ns = ft_u64(kernel).saturating_add(ft_u64(user));
        Some(total_100ns as f64 / 10_000.0)
    }

    /// Query current host system commit utilization percentage (`0..=100`) via
    /// `GlobalMemoryStatusEx`. Returns `None` if the OS query fails or reports zero commit limit.
    pub(crate) fn query_host_commit_used_pct() -> Option<u64> {
        unsafe {
            let mut m: MEMORYSTATUSEX = std::mem::zeroed();
            m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            if GlobalMemoryStatusEx(&mut m) == 0 || m.ullTotalPageFile == 0 {
                return None;
            }
            let used = m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile);
            Some(((u128::from(used) * 100) / u128::from(m.ullTotalPageFile)) as u64)
        }
    }

    /// Query `NtQuerySystemInformation(SystemProcessInformation)` for `target_pid`.
    pub(crate) fn query_system_process_info(target_pid: u32) -> Option<SystemProcessSample> {
        query_system_processes(|buf| parse_system_process_info(buf, target_pid))
    }

    /// Scheduler states of all threads of `target_pid`. Stops no thread.
    pub(crate) fn query_system_thread_states(target_pid: u32) -> Vec<SystemThreadState> {
        query_system_processes(|buf| Some(parse_system_thread_states(buf, target_pid))).unwrap_or_default()
    }

    fn query_system_processes<T>(parse: impl FnOnce(&[u8]) -> Option<T>) -> Option<T> {
        let query_fn = resolve_nt_query_system_info()?;
        let mut size = 512usize << 10;
        let mut buf: Vec<u8> = Vec::new();
        for _ in 0..8 {
            if size > MAX_NT_SPI_BUF_BYTES {
                return None;
            }
            buf.resize(size, 0);
            let mut ret_len: u32 = 0;
            let status = unsafe {
                query_fn(
                    SYSTEM_PROCESS_INFORMATION_CLASS,
                    buf.as_mut_ptr().cast(),
                    buf.len() as u32,
                    &mut ret_len,
                )
            };
            if status >= 0 {
                let valid_len = if ret_len > 0 {
                    (ret_len as usize).min(buf.len())
                } else {
                    buf.len()
                };
                return parse(&buf[..valid_len]);
            }
            if status == STATUS_INFO_LENGTH_MISMATCH {
                let needed = (ret_len as usize).saturating_add(64 << 10);
                size = size.saturating_mul(2).max(needed);
                continue;
            }
            return None;
        }
        None
    }

    /// Query memory counters for an arbitrary Windows process handle (`PMC_EX2` -> `PMC_EX` fallback).
    pub(crate) unsafe fn query_handle_memory(
        handle: HANDLE,
        sys_proc_pws_fallback: Option<u64>,
    ) -> Option<ProcessMemorySample> {
        // Attempt PROCESS_MEMORY_COUNTERS_EX2 first (Win11 22H2+ / supported hosts).
        let mut ex2: PROCESS_MEMORY_COUNTERS_EX2 = std::mem::zeroed();
        let ex2_cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX2>() as u32;
        ex2.cb = ex2_cb;
        if K32GetProcessMemoryInfo(
            handle,
            (&mut ex2 as *mut PROCESS_MEMORY_COUNTERS_EX2).cast::<PROCESS_MEMORY_COUNTERS>(),
            ex2_cb,
        ) != 0
        {
            let ws = u64::try_from(ex2.WorkingSetSize).unwrap_or(u64::MAX);
            let peak_ws = u64::try_from(ex2.PeakWorkingSetSize).unwrap_or(u64::MAX);
            let commit_raw = if ex2.PrivateUsage != 0 {
                ex2.PrivateUsage
            } else {
                ex2.PagefileUsage
            };
            let commit = u64::try_from(commit_raw).unwrap_or(u64::MAX);
            let pws_raw = u64::try_from(ex2.PrivateWorkingSetSize).unwrap_or(u64::MAX);
            // Some compatibility layers may return success without populating PrivateWorkingSetSize.
            if pws_raw > 0 || ws == 0 {
                return Some(ProcessMemorySample::from_parts(
                    ws,
                    peak_ws,
                    commit,
                    Some(pws_raw),
                    "pmc_ex2",
                    Some(ex2.SharedCommitUsage),
                    ex2.PageFaultCount,
                ));
            }
            let (pws, source) = match sys_proc_pws_fallback {
                Some(v) => (Some(v), "sys_proc_info"),
                None => (None, "unavailable"),
            };
            return Some(ProcessMemorySample::from_parts(
                ws,
                peak_ws,
                commit,
                pws,
                source,
                Some(ex2.SharedCommitUsage),
                ex2.PageFaultCount,
            ));
        }

        // Fallback to PROCESS_MEMORY_COUNTERS_EX.
        let mut ex: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        let ex_cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        ex.cb = ex_cb;
        if K32GetProcessMemoryInfo(
            handle,
            (&mut ex as *mut PROCESS_MEMORY_COUNTERS_EX).cast::<PROCESS_MEMORY_COUNTERS>(),
            ex_cb,
        ) != 0
        {
            let ws = u64::try_from(ex.WorkingSetSize).unwrap_or(u64::MAX);
            let peak_ws = u64::try_from(ex.PeakWorkingSetSize).unwrap_or(u64::MAX);
            let commit_raw = if ex.PrivateUsage != 0 {
                ex.PrivateUsage
            } else {
                ex.PagefileUsage
            };
            let commit = u64::try_from(commit_raw).unwrap_or(u64::MAX);
            let (pws, source) = match sys_proc_pws_fallback {
                Some(v) => (Some(v), "sys_proc_info"),
                None => (None, "unavailable"),
            };
            return Some(ProcessMemorySample::from_parts(
                ws,
                peak_ws,
                commit,
                pws,
                source,
                None,
                ex.PageFaultCount,
            ));
        }
        None
    }

    /// Query memory counters for the current host process.
    pub(crate) fn query_current_process_memory(
        sys_proc_pws_fallback: Option<u64>,
    ) -> Option<ProcessMemorySample> {
        unsafe { query_handle_memory(GetCurrentProcess(), sys_proc_pws_fallback) }
    }

    /// Query memory counters for a child worker process by PID.
    pub(crate) fn query_pid_memory(pid: u32) -> Option<ProcessMemorySample> {
        if pid == 0 {
            return None;
        }
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return None;
            }
            let res = query_handle_memory(h, None);
            CloseHandle(h);
            res
        }
    }

    /// Query host physical RAM (`GlobalMemoryStatusEx`) and system commit (`K32GetPerformanceInfo`).
    pub(crate) fn query_host_memory_status() -> HostMemoryStatus {
        let mut status = HostMemoryStatus::default();
        unsafe {
            let mut m: MEMORYSTATUSEX = std::mem::zeroed();
            m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            if GlobalMemoryStatusEx(&mut m) != 0 {
                if m.ullTotalPhys > 0 {
                    status.total_phys_bytes = Some(m.ullTotalPhys);
                }
                status.avail_phys_bytes = Some(m.ullAvailPhys);
            }
            let mut pi: PERFORMANCE_INFORMATION = std::mem::zeroed();
            pi.cb = std::mem::size_of::<PERFORMANCE_INFORMATION>() as u32;
            if K32GetPerformanceInfo(&mut pi, pi.cb) != 0 && pi.PageSize > 0 {
                let ps = pi.PageSize as u64;
                status.system_commit_bytes = Some((pi.CommitTotal as u64).saturating_mul(ps));
                status.system_commit_limit_bytes = Some((pi.CommitLimit as u64).saturating_mul(ps));
            }
        }
        status
    }

    /// Run a rotating 1-in-`stride` `K32QueryWorkingSetEx` pass over `(base, len)` committed ranges
    /// using stack-allocated 512-entry batches.
    pub(crate) fn query_working_set_ex_ranges(
        ranges: &[(usize, usize)],
        phase: usize,
        stride: usize,
        mut bases: Option<&mut super::super::base_ws::Collector>,
    ) -> WorkingSetSampleResult {
        use std::collections::BTreeMap;

        let mut out = WorkingSetSampleResult::default();
        if ranges.is_empty() {
            return out;
        }
        let proc = unsafe { GetCurrentProcess() };
        let mut batch: [PSAPI_WORKING_SET_EX_INFORMATION; WS_EX_BATCH] =
            unsafe { std::mem::zeroed() };
        let mut block_acc: BTreeMap<usize, (u64, u64)> = BTreeMap::new(); // block -> (est_res, cap_commit)

        for &(start, len) in ranges {
            if len == 0 {
                continue;
            }
            let range_end = start.saturating_add(len);
            // Record committed byte ceiling per 64 KiB block covered by this range so 1-in-16
            // scaling never overestimates past the committed span.
            let mut b = start & !(BLOCK_BYTES - 1);
            while b < range_end {
                let b_end = b.saturating_add(BLOCK_BYTES);
                let ov_s = start.max(b);
                let ov_e = range_end.min(b_end);
                if ov_e > ov_s {
                    let entry = block_acc.entry(b).or_insert((0, 0));
                    entry.1 = entry.1.saturating_add((ov_e - ov_s) as u64).min(BLOCK_BYTES as u64);
                }
                match b.checked_add(BLOCK_BYTES) {
                    Some(next) if next > b => b = next,
                    _ => break,
                }
            }

            let (addrs, eff_stride) = sample_page_addresses(start, len, phase, stride);
            let weight_bytes = (eff_stride as u64).saturating_mul(PAGE_BYTES as u64);
            let mut range_est_res = 0u64;
            let mut range_est_shared = 0u64;

            for chunk in addrs.chunks(WS_EX_BATCH) {
                for (dst, &va) in batch.iter_mut().zip(chunk.iter()) {
                    dst.VirtualAddress = va as *mut c_void;
                    dst.VirtualAttributes.Flags = 0;
                }
                let cb = (chunk.len() * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>())
                    as u32;
                let ok = unsafe {
                    K32QueryWorkingSetEx(proc, batch.as_mut_ptr().cast(), cb) != 0
                };
                if !ok {
                    if let Some(c) = bases.as_deref_mut() {
                        for &va in chunk {
                            c.observe(start, range_end, va, weight_bytes, None);
                        }
                    }
                    continue;
                }
                out.sampled_pages = out.sampled_pages.saturating_add(chunk.len() as u64);
                for (item, &va) in batch.iter().take(chunk.len()).zip(chunk.iter()) {
                    // SAFETY: `Flags` is the raw usize view of the `PSAPI_WORKING_SET_EX_BLOCK` union.
                    let flags = unsafe { item.VirtualAttributes.Flags };
                    let state = parse_ws_ex_flags(flags);
                    if let Some(c) = bases.as_deref_mut() {
                        c.observe(start, range_end, va, weight_bytes, Some(state.valid));
                    }
                    if state.valid {
                        out.valid_pages = out.valid_pages.saturating_add(1);
                        out.valid_page_vas.push(va);
                        range_est_res = range_est_res.saturating_add(weight_bytes);
                        if state.shared {
                            out.shared_pages = out.shared_pages.saturating_add(1);
                            range_est_shared = range_est_shared.saturating_add(weight_bytes);
                        }
                        let blk = va & !(BLOCK_BYTES - 1);
                        if let Some(acc) = block_acc.get_mut(&blk) {
                            acc.0 = acc.0.saturating_add(weight_bytes);
                        }
                    }
                }
            }
            let cap = len as u64;
            out.estimated_resident_bytes = out
                .estimated_resident_bytes
                .saturating_add(range_est_res.min(cap));
            out.estimated_shared_bytes = out
                .estimated_shared_bytes
                .saturating_add(range_est_shared.min(cap));
        }

        out.block_resident_bytes = block_acc
            .into_iter()
            .filter_map(|(blk, (est, cap))| {
                let clamped = est.min(cap);
                (clamped > 0).then_some((blk, clamped))
            })
            .collect();
        out
    }

    /// Initialize working-set watch for the current process (`K32InitializeProcessForWsWatch` /
    /// `psapi.dll` fallback). Returns `true` if supported and enabled.
    pub(crate) fn init_ws_watch() -> bool {
        let Some((init_fn, _)) = resolve_ws_watch_fns() else {
            return false;
        };
        unsafe { init_fn(GetCurrentProcess()) != 0 }
    }

    /// Reusable scratch buffer for `K32GetWsChangesEx` polls so frequent 20–50 ms drains pay
    /// zero per-poll multi-MiB heap allocation churn.
    pub(crate) struct WsWatchScratch {
        buf: Vec<PSAPI_WS_WATCH_INFORMATION_EX>,
    }

    impl WsWatchScratch {
        pub(crate) fn new() -> Self {
            Self { buf: Vec::new() }
        }
    }

    /// Poll working-set additions since the previous call via `K32GetWsChangesEx`, reusing
    /// `scratch` across polls and growing `buffer_entries` automatically up to
    /// `MAX_WS_WATCH_ENTRIES`.
    pub(crate) fn poll_ws_changes_reusing(
        scratch: &mut WsWatchScratch,
        buffer_entries: &mut usize,
    ) -> Option<WsChangesBatch> {
        let (_, get_fn) = resolve_ws_watch_fns()?;
        let proc = unsafe { GetCurrentProcess() };
        let mut entries_cap = (*buffer_entries).clamp(1024, MAX_WS_WATCH_ENTRIES);

        for _ in 0..4 {
            if scratch.buf.len() < entries_cap {
                scratch.buf.resize(entries_cap, unsafe { std::mem::zeroed() });
            }
            let slice = &mut scratch.buf[..entries_cap];
            // Clear the leading slot so an empty-success return cannot inspect stale entries.
            slice[0] = unsafe { std::mem::zeroed() };
            let mut cb = (entries_cap * std::mem::size_of::<PSAPI_WS_WATCH_INFORMATION_EX>())
                as u32;
            let ok = unsafe { get_fn(proc, slice.as_mut_ptr(), &mut cb) != 0 };
            if ok {
                *buffer_entries = entries_cap;
                let count = (cb as usize / std::mem::size_of::<PSAPI_WS_WATCH_INFORMATION_EX>())
                    .min(slice.len());
                let mut batch = WsChangesBatch::default();
                for e in &slice[..count] {
                    let pc = e.BasicInfo.FaultingPc as usize;
                    let va = e.BasicInfo.FaultingVa as usize;
                    if pc == 0 {
                        if va != 0 {
                            batch.lost_events = batch.lost_events.saturating_add(va as u64);
                            batch.overflow = true;
                        }
                        break;
                    }
                    let page_va = va & !(PAGE_BYTES - 1);
                    batch.events.push((page_va, pc, e.FaultingThreadId));
                }
                if batch.overflow && entries_cap < MAX_WS_WATCH_ENTRIES {
                    *buffer_entries = (entries_cap * 2).min(MAX_WS_WATCH_ENTRIES);
                }
                return Some(batch);
            }
            let err = unsafe { GetLastError() };
            if err == ERROR_NO_MORE_ITEMS {
                return Some(WsChangesBatch::default());
            }
            if err == ERROR_INSUFFICIENT_BUFFER {
                if entries_cap >= MAX_WS_WATCH_ENTRIES {
                    // Kernel queue exceeded our max buffer; record an overflow poll cleanly.
                    return Some(WsChangesBatch {
                        events: Vec::new(),
                        lost_events: 0,
                        overflow: true,
                    });
                }
                entries_cap = (entries_cap * 2).min(MAX_WS_WATCH_ENTRIES);
                *buffer_entries = entries_cap;
                continue;
            }
            return None;
        }
        None
    }

    /// One-shot convenience wrapper for inline/test polls.
    pub(crate) fn poll_ws_changes(buffer_entries: &mut usize) -> Option<WsChangesBatch> {
        let mut scratch = WsWatchScratch::new();
        poll_ws_changes_reusing(&mut scratch, buffer_entries)
    }

    /// Match committed `MEM_MAPPED` regions against NVIDIA DXCache paths via
    /// `K32GetMappedFileNameW` + `dxcache_trim::is_nv_dxcache_path` in memory and immediately
    /// discard every path string (zero raw paths retained or emitted).
    pub(crate) fn classify_mapped_dxcache(
        mapped_regions: &[(usize, usize, usize)], // (base, alloc_base, size)
    ) -> DxcacheMappedMatch {
        let mut out = DxcacheMappedMatch::default();
        if mapped_regions.is_empty() {
            return out;
        }
        let proc = unsafe { GetCurrentProcess() };
        let mut name_buf = [0u16; 512];
        let mut checked: std::collections::HashMap<usize, bool> =
            std::collections::HashMap::new();

        for &(base, alloc_base, size) in mapped_regions {
            if size == 0 {
                continue;
            }
            let matched = *checked.entry(alloc_base).or_insert_with(|| {
                let len = unsafe {
                    K32GetMappedFileNameW(
                        proc,
                        base as *const c_void,
                        name_buf.as_mut_ptr(),
                        name_buf.len() as u32,
                    )
                } as usize;
                if len == 0 || len > name_buf.len() {
                    return false;
                }
                let matched = {
                    let temp_path = String::from_utf16_lossy(&name_buf[..len]);
                    crate::dxcache_trim::is_nv_dxcache_path(&temp_path)
                };
                // Scrub scratch buffer immediately after classification.
                name_buf[..len].fill(0);
                matched
            });
            if matched {
                out.alloc_bases.insert(alloc_base);
                out.region_count = out.region_count.saturating_add(1);
                out.committed_bytes = out.committed_bytes.saturating_add(size as u64);
            }
        }
        out
    }
}

// =================================================================================================
// Non-Windows stubs
// =================================================================================================

#[cfg(not(windows))]
mod imp {
    use super::*;

    pub(crate) fn current_pid() -> u32 {
        std::process::id()
    }

    pub(crate) fn current_thread_cpu_ms() -> Option<f64> {
        None
    }

    pub(crate) fn query_host_commit_used_pct() -> Option<u64> {
        None
    }

    pub(crate) fn query_system_process_info(_target_pid: u32) -> Option<SystemProcessSample> {
        None
    }

    pub(crate) fn query_system_thread_states(_target_pid: u32) -> Vec<SystemThreadState> {
        Vec::new()
    }

    pub(crate) fn query_current_process_memory(
        _sys_proc_pws_fallback: Option<u64>,
    ) -> Option<ProcessMemorySample> {
        None
    }

    pub(crate) fn query_pid_memory(_pid: u32) -> Option<ProcessMemorySample> {
        None
    }

    pub(crate) fn query_host_memory_status() -> HostMemoryStatus {
        HostMemoryStatus::default()
    }

    pub(crate) fn query_working_set_ex_ranges(
        _ranges: &[(usize, usize)],
        _phase: usize,
        _stride: usize,
        _bases: Option<&mut super::super::base_ws::Collector>,
    ) -> WorkingSetSampleResult {
        WorkingSetSampleResult::default()
    }

    pub(crate) fn init_ws_watch() -> bool {
        false
    }

    pub(crate) struct WsWatchScratch;

    impl WsWatchScratch {
        pub(crate) fn new() -> Self {
            Self
        }
    }

    pub(crate) fn poll_ws_changes_reusing(
        _scratch: &mut WsWatchScratch,
        _buffer_entries: &mut usize,
    ) -> Option<WsChangesBatch> {
        None
    }

    pub(crate) fn poll_ws_changes(_buffer_entries: &mut usize) -> Option<WsChangesBatch> {
        None
    }

    pub(crate) fn classify_mapped_dxcache(
        _mapped_regions: &[(usize, usize, usize)],
    ) -> DxcacheMappedMatch {
        DxcacheMappedMatch::default()
    }
}

pub(crate) use imp::{
    classify_mapped_dxcache, current_pid, current_thread_cpu_ms, init_ws_watch, poll_ws_changes,
    poll_ws_changes_reusing, query_current_process_memory, query_host_commit_used_pct,
    query_host_memory_status, query_pid_memory, query_system_process_info, query_system_thread_states,
    query_working_set_ex_ranges, WsWatchScratch,
};

//! Targeted working-set trimmer for NVIDIA `DXCache` file mappings (`UCL_NV_DXCACHE_TRIM`).
//!
//! NVIDIA's D3D12 user-mode driver memory-maps its disk shader cache (`\NVIDIA\DXCache\` and
//! `\NVIDIA\PerDriverVersion\DXCache\`) as `MEM_MAPPED` views inside the host process. During
//! heavy pipeline compilation on 16 GiB hosts those clean file-backed mappings can accumulate
//! hundreds of MiB to multiple GiB of process working set long after shader reads finish.
//!
//! Clean file-backed `MEM_MAPPED` views are NOT charged to process or system commit — only
//! resident working set. Off the title thread, this module periodically enumerates active
//! (`MEM_COMMIT`) `MEM_MAPPED` regions via `VirtualQuery` + `K32GetMappedFileNameW`, matches
//! only NVIDIA DXCache paths (case-insensitive), and calls `VirtualUnlock` in bounded 64 MiB
//! chunks. On Windows, calling `VirtualUnlock` on unlocked `MEM_COMMIT | MEM_MAPPED` pages
//! trims resident working set of mapped DXCache views to the standby list (zero disk writes,
//! zero effect on commit charge, zero interference with title memory, UMA windows, or private
//! heaps; subsequent cache hits resolve via soft faults).
//!
//! Default OFF (`UCL_NV_DXCACHE_TRIM` unset or `0` / `off` / `false`). Opt in explicitly with
//! `UCL_NV_DXCACHE_TRIM=1` (or `on` / `true`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Maximum bytes passed to a single `VirtualUnlock` call so the OS working-set lock is never
/// held across multi-GiB mappings in one shot.
const CHUNK_BYTES: usize = 64 << 20;
/// Normal periodic trim interval when available host RAM is healthy (60 s).
const PERIODIC_INTERVAL: Duration = Duration::from_secs(60);
/// Minimum cooldown between pressure-triggered trims when available host RAM is low (10 s).
const PRESSURE_COOLDOWN: Duration = Duration::from_secs(10);
/// Available physical RAM threshold below which pressure-triggered trims run faster (3 GiB).
const LOW_AVAIL_RAM_BYTES: u64 = 3 << 30;
/// Worker wake cadence (5 s) so low-RAM pressure triggers promptly with negligible overhead.
const POLL_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Auto,
    On,
    Off,
}

fn parse_mode(env: Option<&str>) -> Mode {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => Mode::Off,
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => Mode::On,
        _ => Mode::Auto,
    }
}

fn should_enable(mode: Mode) -> bool {
    match mode {
        Mode::Off => false,
        Mode::On => true,
        Mode::Auto => false,
    }
}

/// Whether an NT/Win32 mapped file path belongs to NVIDIA's `DXCache` directories
/// (`\nvidia\dxcache\` or `\nvidia\perdriverversion\dxcache\`, case-insensitive).
pub(crate) fn is_nv_dxcache_path(path: &str) -> bool {
    let normalized: String = path
        .chars()
        .map(|c| if c == '/' { '\\' } else { c.to_ascii_lowercase() })
        .collect();
    normalized.contains("\\nvidia\\dxcache\\")
        || normalized.contains("\\nvidia\\perdriverversion\\dxcache\\")
}

/// Split `[base, base + len)` into contiguous `(addr, len)` chunks of at most `max_chunk` bytes,
/// clamped at `usize::MAX` so no returned chunk wraps address space.
fn chunk_ranges(base: usize, len: usize, max_chunk: usize) -> Vec<(usize, usize)> {
    if len == 0 || max_chunk == 0 {
        return Vec::new();
    }
    let end = base.saturating_add(len);
    let clamped_len = end - base;
    let mut out = Vec::with_capacity(clamped_len.div_ceil(max_chunk));
    let mut cur = base;
    while cur < end {
        let step = (end - cur).min(max_chunk);
        out.push((cur, step));
        cur += step;
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrimTrigger {
    Periodic,
    LowRam,
}

impl TrimTrigger {
    const fn label(self) -> &'static str {
        match self {
            Self::Periodic => "periodic",
            Self::LowRam => "low available RAM",
        }
    }
}

fn should_trim_now(elapsed_since_last: Duration, avail_ram_bytes: Option<u64>) -> Option<TrimTrigger> {
    if elapsed_since_last >= PERIODIC_INTERVAL {
        return Some(TrimTrigger::Periodic);
    }
    if elapsed_since_last >= PRESSURE_COOLDOWN
        && avail_ram_bytes.is_some_and(|avail| avail < LOW_AVAIL_RAM_BYTES)
    {
        return Some(TrimTrigger::LowRam);
    }
    None
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TrimSummary {
    regions: usize,
    bytes: u64,
    chunks: usize,
    elapsed_ms: u64,
}

impl TrimSummary {
    fn format_log(&self, trigger: TrimTrigger, avail_ram_bytes: u64) -> String {
        format!(
            "DXCache trim ({}): {} matching regions, {} MiB unlocked ({} chunks) in {} ms (avail RAM {} MiB)",
            trigger.label(),
            self.regions,
            self.bytes >> 20,
            self.chunks,
            self.elapsed_ms,
            avail_ram_bytes >> 20,
        )
    }
}

/// Enumerate active (`MEM_COMMIT`) `MEM_MAPPED` regions backed by NVIDIA DXCache files and trim
/// their resident working set in bounded `CHUNK_BYTES` `VirtualUnlock` calls.
#[cfg(windows)]
fn trim_pass() -> TrimSummary {
    use std::ffi::c_void;
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, VirtualUnlock, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_MAPPED, PAGE_GUARD,
        PAGE_NOACCESS,
    };
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let started = Instant::now();
    let proc = unsafe { GetCurrentProcess() };
    let mut addr: usize = 0;
    let mut name_buf = vec![0u16; 512];
    let mut summary = TrimSummary::default();
    let mut last_alloc_base: Option<(usize, bool)> = None;

    loop {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQuery(
                addr as *const c_void,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || mbi.RegionSize == 0 {
            break;
        }
        let base = mbi.BaseAddress as usize;
        let size = mbi.RegionSize;
        let Some(next) = base.checked_add(size) else { break };
        if next <= addr {
            break;
        }
        addr = next;

        if mbi.State != MEM_COMMIT || mbi.Type != MEM_MAPPED {
            continue;
        }
        if mbi.Protect == 0 || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0 {
            continue;
        }

        let alloc_base = mbi.AllocationBase as usize;
        let matched = match last_alloc_base {
            Some((prev_base, prev_match)) if prev_base == alloc_base => prev_match,
            _ => {
                let len = unsafe {
                    K32GetMappedFileNameW(
                        proc,
                        base as *const c_void,
                        name_buf.as_mut_ptr(),
                        name_buf.len() as u32,
                    )
                } as usize;
                let m = len > 0
                    && len <= name_buf.len()
                    && is_nv_dxcache_path(&String::from_utf16_lossy(&name_buf[..len]));
                last_alloc_base = Some((alloc_base, m));
                m
            }
        };
        if !matched {
            continue;
        }

        summary.regions += 1;
        summary.bytes = summary.bytes.saturating_add(size as u64);
        for (chunk_addr, chunk_len) in chunk_ranges(base, size, CHUNK_BYTES) {
            // On Windows, `VirtualUnlock` on unlocked `MEM_COMMIT | MEM_MAPPED` pages trims the
            // range out of the process working set to the standby list (returning 0 /
            // ERROR_NOT_LOCKED); clean file-backed mappings are not charged to commit.
            unsafe {
                let _ = VirtualUnlock(chunk_addr as *const c_void, chunk_len);
            }
            summary.chunks += 1;
        }
    }
    summary.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    summary
}

#[cfg(not(windows))]
fn trim_pass() -> TrimSummary {
    TrimSummary::default()
}

fn worker_loop() {
    let mut last_trim = Instant::now();
    loop {
        std::thread::sleep(POLL_INTERVAL);
        let avail = crate::ram_budget::available();
        let avail_opt = (avail > 0).then_some(avail);
        let Some(trigger) = should_trim_now(last_trim.elapsed(), avail_opt) else {
            continue;
        };
        let summary = trim_pass();
        last_trim = Instant::now();
        crate::xlog_info!("{}", summary.format_log(trigger, avail));
    }
}

/// Start the opt-in background NVIDIA DXCache working-set trimmer on Windows when explicitly
/// enabled via `UCL_NV_DXCACHE_TRIM=1` (default OFF); safe to call more than once.
pub fn start() {
    if !cfg!(windows) {
        return;
    }
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let mode = parse_mode(std::env::var("UCL_NV_DXCACHE_TRIM").ok().as_deref());
    if !should_enable(mode) {
        return;
    }
    crate::xlog_info!(
        "DXCache trim (UCL_NV_DXCACHE_TRIM=1): trimming resident working set of NVIDIA DXCache MEM_MAPPED views off-thread (every {} s or <{} GiB avail RAM, {} MiB chunks)",
        PERIODIC_INTERVAL.as_secs(),
        LOW_AVAIL_RAM_BYTES >> 30,
        CHUNK_BYTES >> 20,
    );
    let _ = std::thread::Builder::new()
        .name("ucl-nv-dxcache-trim".into())
        .spawn(worker_loop);
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;

    #[test]
    fn env_switch_defaults_off_and_honors_explicit_on_and_off() {
        assert_eq!(parse_mode(None), Mode::Auto);
        assert_eq!(parse_mode(Some("")), Mode::Auto);
        assert_eq!(parse_mode(Some("   ")), Mode::Auto);
        assert_eq!(parse_mode(Some("auto")), Mode::Auto);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some(" false ")), Mode::Off);
        assert_eq!(parse_mode(Some("OFF")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::On);
        assert_eq!(parse_mode(Some("true")), Mode::On);
        assert_eq!(parse_mode(Some(" On ")), Mode::On);

        assert!(!should_enable(Mode::Auto), "unset/Auto must default OFF");
        assert!(!should_enable(Mode::Off), "explicit 0/off/false must disable");
        assert!(should_enable(Mode::On), "explicit 1/on/true must enable");
        assert!(!should_enable(parse_mode(None)));
        assert!(!should_enable(parse_mode(Some("0"))));
        assert!(should_enable(parse_mode(Some("1"))));
    }

    #[test]
    fn pass_summary_formats_regions_mib_chunks_and_elapsed_ms() {
        let non_empty = TrimSummary {
            regions: 7,
            bytes: 320 << 20,
            chunks: 9,
            elapsed_ms: 14,
        };
        let line = non_empty.format_log(TrimTrigger::LowRam, 2048 << 20);
        assert_eq!(
            line,
            "DXCache trim (low available RAM): 7 matching regions, 320 MiB unlocked (9 chunks) in 14 ms (avail RAM 2048 MiB)"
        );

        let empty = TrimSummary {
            regions: 0,
            bytes: 0,
            chunks: 0,
            elapsed_ms: 3,
        };
        let empty_line = empty.format_log(TrimTrigger::Periodic, 6144 << 20);
        assert_eq!(
            empty_line,
            "DXCache trim (periodic): 0 matching regions, 0 MiB unlocked (0 chunks) in 3 ms (avail RAM 6144 MiB)"
        );
    }

    #[test]
    fn dxcache_path_matching_handles_case_separators_and_rejects_unrelated_paths() {
        assert!(is_nv_dxcache_path(
            r"\Device\HarddiskVolume3\Users\player\AppData\Local\NVIDIA\DXCache\1a2b3c4d.toc"
        ));
        assert!(is_nv_dxcache_path(
            r"\Device\HarddiskVolume3\Users\player\AppData\LocalLow\NVIDIA\PerDriverVersion\DXCache\abcd1234.bin"
        ));
        assert!(is_nv_dxcache_path(
            "C:/Users/player/AppData/Local/nvidia/dxcache/sub/entry.bin"
        ));
        assert!(is_nv_dxcache_path(
            r"\Device\HarddiskVolume1\Users\p\AppData\Local\nViDiA\PeRdRiVeRvErSiOn\dXcAcHe\x.bin"
        ));

        assert!(!is_nv_dxcache_path(""));
        assert!(!is_nv_dxcache_path(
            r"\Device\HarddiskVolume3\Users\player\AppData\Local\NVIDIA\GLCache\1a2b.toc"
        ));
        assert!(!is_nv_dxcache_path(
            r"\Device\HarddiskVolume3\Users\player\AppData\Local\NVIDIA\DXCache"
        ));
        assert!(!is_nv_dxcache_path(
            r"\Device\HarddiskVolume3\Users\player\AppData\Local\MyNVIDIA\DXCache\file.bin"
        ));
        assert!(!is_nv_dxcache_path(
            r"\Device\HarddiskVolume3\Windows\System32\nvwgf2umx.dll"
        ));
        assert!(!is_nv_dxcache_path(
            r"\Device\HarddiskVolume3\ProgramData\NVIDIA Corporation\NV_Cache\shader.bin"
        ));
    }

    #[test]
    fn chunk_ranges_splits_large_mappings_and_guards_boundaries() {
        assert!(chunk_ranges(0x1000_0000, 0, CHUNK_BYTES).is_empty());
        assert!(chunk_ranges(0x1000_0000, 1 << 20, 0).is_empty());
        assert_eq!(
            chunk_ranges(0x2000_0000, 16 << 20, CHUNK_BYTES),
            vec![(0x2000_0000, 16 << 20)]
        );
        assert_eq!(
            chunk_ranges(0x2000_0000, CHUNK_BYTES, CHUNK_BYTES),
            vec![(0x2000_0000, CHUNK_BYTES)]
        );
        let base = 0x3000_0000usize;
        assert_eq!(
            chunk_ranges(base, 150 << 20, CHUNK_BYTES),
            vec![
                (base, 64 << 20),
                (base + (64 << 20), 64 << 20),
                (base + (128 << 20), 22 << 20),
            ]
        );
        assert_eq!(
            chunk_ranges(usize::MAX - 8, 32, 16),
            vec![(usize::MAX - 8, 8)]
        );
    }

    #[test]
    fn trigger_policy_respects_periodic_interval_and_low_ram_pressure_cooldown() {
        const GIB: u64 = 1 << 30;
        // Below pressure cooldown: never triggers even with critically low RAM.
        assert_eq!(should_trim_now(Duration::from_secs(0), Some(512 << 20)), None);
        assert_eq!(should_trim_now(Duration::from_secs(9), Some(512 << 20)), None);
        // At pressure cooldown with low available RAM (< 3 GiB): triggers LowRam.
        assert_eq!(
            should_trim_now(PRESSURE_COOLDOWN, Some(LOW_AVAIL_RAM_BYTES - 1)),
            Some(TrimTrigger::LowRam)
        );
        // At pressure cooldown with healthy or unknown available RAM: waits for periodic interval.
        assert_eq!(should_trim_now(PRESSURE_COOLDOWN, Some(LOW_AVAIL_RAM_BYTES)), None);
        assert_eq!(should_trim_now(Duration::from_secs(59), Some(8 * GIB)), None);
        assert_eq!(should_trim_now(Duration::from_secs(59), None), None);
        // At periodic interval (60 s): always triggers Periodic.
        assert_eq!(should_trim_now(PERIODIC_INTERVAL, Some(8 * GIB)), Some(TrimTrigger::Periodic));
        assert_eq!(should_trim_now(PERIODIC_INTERVAL, None), Some(TrimTrigger::Periodic));
        assert_eq!(should_trim_now(PERIODIC_INTERVAL, Some(1 * GIB)), Some(TrimTrigger::Periodic));
    }
}

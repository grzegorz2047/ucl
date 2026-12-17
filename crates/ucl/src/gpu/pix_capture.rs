//! `UCL_PIX_CAPTURE`: programmatic Microsoft PIX on Windows GPU capture trigger
//! (internal diagnostic only — `WinPixGpuCapturer.dll` is loaded from the local PIX
//! installation and is never copied into the repository, build, or release).
//!
//! Off by default (`UCL_PIX_CAPTURE` unset, `0`, `off`, or `false`): zero DLL loading,
//! zero allocations, single cached check on every entry point.
//!
//! Activation modes:
//! - `UCL_PIX_CAPTURE=1` / `on` / `true` / `file` / `req`: triggers one capture on the next
//!   `PresentX` whenever `<UCL_DATA_ROOT>/pix_capture.req` or `<logs_dir>/pix_capture.req`
//!   appears (consuming the trigger file).
//! - `UCL_PIX_CAPTURE=<seconds>`: triggers once elapsed uptime since first `PresentX` reaches
//!   `<seconds>` (and also honors `pix_capture.req`).
//!
//! Optional tuning:
//! - `UCL_PIX_DLL=<path>`: explicit path to `WinPixGpuCapturer.dll` (otherwise auto-discovers
//!   the newest installed `C:\Program Files\Microsoft PIX\<ver>\WinPixGpuCapturer.dll`, then
//!   falls back to standard DLL search). Missing DLL logs one warning and continues cleanly.
//! - `UCL_PIX_DIR=<dir>`: output directory for `.wpix` captures (default: log directory).
//! - `UCL_PIX_MIN_HEADROOM_MB=<mb>`: minimum total GPU memory headroom (`local + non_local`
//!   budget minus usage) required before triggering a capture (default `1024` MiB; `0` disables).
//!   If headroom is below threshold, skips the PIX capture with a warning so we do not push a
//!   tight VRAM card over the OS ceiling on the bad frame.
//! - `UCL_PIX_MAX_CAPTURES=<n>`: maximum captures per run (default `1`).

use std::ffi::{c_void, OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter3, IDXGIFactory4, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
};

pub const DLL: &str = "WinPixGpuCapturer.dll";
pub const DEFAULT_MIN_HEADROOM_MB: u64 = 1024;
pub const DEFAULT_MAX_CAPTURES: u32 = 1;

type CaptureNextFrameFn = unsafe extern "system" fn(file_name: *const u16, num_frames: u32) -> i32;
type SetGlobalTargetWindowFn = unsafe extern "system" fn(hwnd: *mut c_void);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Config {
    Off,
    FileOnly,
    AfterSeconds(u64),
}

pub(crate) fn parse_config(raw: Option<&str>) -> Config {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Config::Off;
    };
    if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") {
        return Config::Off;
    }
    if s == "1"
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("true")
        || s.eq_ignore_ascii_case("file")
        || s.eq_ignore_ascii_case("req")
    {
        return Config::FileOnly;
    }
    if let Ok(secs) = s.parse::<u64>() {
        return Config::AfterSeconds(secs);
    }
    Config::FileOnly
}

fn config() -> Config {
    static CFG: OnceLock<Config> = OnceLock::new();
    *CFG.get_or_init(|| parse_config(std::env::var("UCL_PIX_CAPTURE").ok().as_deref()))
}

pub fn enabled() -> bool {
    config() != Config::Off
}

fn parse_min_headroom_bytes(raw: Option<&str>) -> u64 {
    raw.map(str::trim)
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(DEFAULT_MIN_HEADROOM_MB)
        .saturating_mul(1 << 20)
}

fn min_headroom_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| parse_min_headroom_bytes(std::env::var("UCL_PIX_MIN_HEADROOM_MB").ok().as_deref()))
}

fn parse_max_captures(raw: Option<&str>) -> u32 {
    raw.map(str::trim)
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_CAPTURES)
}

fn max_captures() -> u32 {
    static MAX: OnceLock<u32> = OnceLock::new();
    *MAX.get_or_init(|| parse_max_captures(std::env::var("UCL_PIX_MAX_CAPTURES").ok().as_deref()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GpuMemorySnapshot {
    pub(crate) local_used: u64,
    pub(crate) local_budget: u64,
    pub(crate) nonlocal_used: u64,
    pub(crate) nonlocal_budget: u64,
}

impl GpuMemorySnapshot {
    pub(crate) fn total_used(self) -> u64 {
        self.local_used.saturating_add(self.nonlocal_used)
    }

    pub(crate) fn total_budget(self) -> u64 {
        self.local_budget.saturating_add(self.nonlocal_budget)
    }

    pub(crate) fn total_headroom(self) -> u64 {
        self.total_budget().saturating_sub(self.total_used())
    }

    /// True when the capture has enough headroom below the OS total GPU budget (or gate disabled).
    pub(crate) fn has_capture_headroom(self, min_headroom_bytes: u64) -> bool {
        if min_headroom_bytes == 0 {
            return true;
        }
        let budget = self.total_budget();
        if budget == 0 {
            return true;
        }
        self.total_headroom() >= min_headroom_bytes
    }

    fn summary_text(self) -> String {
        format!(
            "local {}/{} MB, non-local {}/{} MB, total {}/{} MB (headroom {} MB)",
            self.local_used >> 20,
            self.local_budget >> 20,
            self.nonlocal_used >> 20,
            self.nonlocal_budget >> 20,
            self.total_used() >> 20,
            self.total_budget() >> 20,
            self.total_headroom() >> 20,
        )
    }
}

fn parse_version_key(name: &str) -> Option<Vec<u64>> {
    let mut parts = Vec::new();
    for seg in name.split('.') {
        if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        parts.push(seg.parse::<u64>().ok()?);
    }
    (!parts.is_empty()).then_some(parts)
}

/// Find the highest-versioned `<pix_root>\<ver>\WinPixGpuCapturer.dll` under an installed
/// Microsoft PIX root directory.
pub(crate) fn find_latest_installed_dll(pix_root: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(pix_root).ok()?;
    let mut best: Option<(Vec<u64>, PathBuf)> = None;
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Some(key) = parse_version_key(&name) else {
            continue;
        };
        let candidate = dir.join(DLL);
        if !candidate.is_file() {
            continue;
        }
        if best.as_ref().is_none_or(|(best_key, _)| key > *best_key) {
            best = Some((key, candidate));
        }
    }
    best.map(|(_, p)| p)
}

pub(crate) fn resolve_dll_path(explicit: Option<&OsStr>, program_files: Option<&Path>) -> OsString {
    if let Some(p) = explicit.filter(|p| !p.is_empty()) {
        return p.to_os_string();
    }
    if let Some(pf) = program_files {
        let root = pf.join("Microsoft PIX");
        if let Some(found) = find_latest_installed_dll(&root) {
            return found.into_os_string();
        }
    }
    OsString::from(DLL)
}

struct Api {
    path: String,
    capture_next_frame: CaptureNextFrameFn,
    set_global_target_window: Option<SetGlobalTargetWindowFn>,
}

#[cfg(test)]
thread_local! {
    static TEST_LOADS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

fn load_dll(dll: &OsStr) -> Result<Api, String> {
    use windows_sys::Win32::Foundation::{FreeLibrary, GetLastError};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    #[cfg(test)]
    TEST_LOADS.with(|n| n.set(n.get() + 1));

    let path = dll.to_string_lossy().into_owned();
    let wide = crate::util::wide(&path);
    // SAFETY: `wide` is a NUL-terminated UTF-16 path.
    let h = unsafe { LoadLibraryW(wide.as_ptr()) };
    if h.is_null() {
        return Err(format!("cannot load {path} (error {})", unsafe { GetLastError() }));
    }
    // SAFETY: `h` is a loaded module and symbol names are NUL-terminated ASCII.
    let capture_next_frame: CaptureNextFrameFn = match unsafe { GetProcAddress(h, b"CaptureNextFrame\0".as_ptr()) } {
        Some(f) => unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, CaptureNextFrameFn>(f) },
        None => {
            unsafe { FreeLibrary(h) };
            return Err(format!("{path} has no CaptureNextFrame export"));
        }
    };
    let set_global_target_window = unsafe { GetProcAddress(h, b"SetGlobalTargetWindow\0".as_ptr()) }
        .map(|f| unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, SetGlobalTargetWindowFn>(f) });
    Ok(Api {
        path,
        capture_next_frame,
        set_global_target_window,
    })
}

fn loader_for(cfg: Config, explicit: Option<&OsStr>, program_files: Option<&Path>) -> Option<Result<Api, String>> {
    if cfg == Config::Off {
        return None;
    }
    let path = resolve_dll_path(explicit, program_files);
    Some(load_dll(&path))
}

static API: OnceLock<Option<Api>> = OnceLock::new();
static WINDOW_SET: AtomicBool = AtomicBool::new(false);
static CAPTURES_REQUESTED: AtomicU32 = AtomicU32::new(0);
static TIMER_EXHAUSTED: AtomicBool = AtomicBool::new(false);

fn api() -> Option<&'static Api> {
    if !enabled() {
        return None;
    }
    API.get_or_init(|| {
        let explicit = std::env::var_os("UCL_PIX_DLL");
        let pf = std::env::var_os("ProgramFiles")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"));
        match loader_for(config(), explicit.as_deref(), Some(&pf))? {
            Ok(api) => {
                crate::xlog_info!(
                    "PIX capture: loaded {} (mode={:?}, min_headroom={} MB, max_captures={})",
                    api.path,
                    config(),
                    min_headroom_bytes() >> 20,
                    max_captures(),
                );
                Some(api)
            }
            Err(e) => {
                crate::xlog_warn!("PIX capture: {e} – UCL goes on without GPU captures");
                None
            }
        }
    })
    .as_ref()
}

/// Load `WinPixGpuCapturer.dll` BEFORE the process creates its DXGI factory or D3D12 device
/// so PIX hooks D3D12 cleanly. Complete no-op when `UCL_PIX_CAPTURE` is unset/off.
pub fn load_before_device() {
    if !enabled() {
        return;
    }
    let _ = api();
}

/// Inform PIX which HWND owns UCL's swap chain (once, when `UCL_PIX_CAPTURE` is enabled).
pub fn set_target_window(hwnd: *mut c_void) {
    if !enabled() || hwnd.is_null() {
        return;
    }
    let Some(api) = api() else { return };
    let Some(set_hwnd) = api.set_global_target_window else { return };
    if !WINDOW_SET.swap(true, Ordering::AcqRel) {
        // SAFETY: `hwnd` is UCL's live presenter window and `set_hwnd` is resolved from `WinPixGpuCapturer.dll`.
        unsafe { set_hwnd(hwnd) };
    }
}

fn output_dir() -> PathBuf {
    std::env::var_os("UCL_PIX_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .or_else(|| crate::log::dir().map(Path::to_path_buf))
        .or_else(|| std::env::var_os("UCL_DATA_ROOT").filter(|d| !d.is_empty()).map(PathBuf::from))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
}

fn trigger_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(root) = std::env::var_os("UCL_DATA_ROOT").filter(|d| !d.is_empty()) {
        out.push(PathBuf::from(root).join("pix_capture.req"));
    }
    if let Some(logs) = crate::log::dir() {
        let p = logs.join("pix_capture.req");
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

pub(crate) fn consume_trigger_file_in(paths: &[PathBuf]) -> Option<PathBuf> {
    for p in paths {
        if p.is_file() {
            let _ = std::fs::remove_file(p);
            return Some(p.clone());
        }
    }
    None
}

unsafe fn query_gpu_memory_snapshot() -> Option<GpuMemorySnapshot> {
    let raw_dev = crate::hle::d3d12x::real::device_raw();
    let dev = ID3D12Device::from_raw_borrowed(&raw_dev)?;
    let luid = dev.GetAdapterLuid();
    let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
    let adapter: IDXGIAdapter3 = factory.EnumAdapterByLuid(luid).ok()?;
    let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let mut nonlocal = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    adapter
        .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local)
        .ok()?;
    adapter
        .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut nonlocal)
        .ok()?;
    Some(GpuMemorySnapshot {
        local_used: local.CurrentUsage,
        local_budget: local.Budget,
        nonlocal_used: nonlocal.CurrentUsage,
        nonlocal_budget: nonlocal.Budget,
    })
}

/// Called once per `PresentX`: checks trigger file (`pix_capture.req`) or elapsed seconds,
/// checks total GPU memory headroom before capturing, and requests a 1-frame `.wpix` capture.
pub fn present(frame: u64) {
    if !enabled() {
        return;
    }
    if CAPTURES_REQUESTED.load(Ordering::Acquire) >= max_captures() {
        return;
    }
    static T0: OnceLock<Instant> = OnceLock::new();
    let t0 = *T0.get_or_init(Instant::now);

    let trigger_reason = if consume_trigger_file_in(&trigger_paths()).is_some() {
        Some("trigger file pix_capture.req")
    } else if let Config::AfterSeconds(secs) = config() {
        if !TIMER_EXHAUSTED.load(Ordering::Acquire) && t0.elapsed() >= Duration::from_secs(secs) {
            TIMER_EXHAUSTED.store(true, Ordering::Release);
            Some("elapsed seconds timer")
        } else {
            None
        }
    } else {
        None
    };
    let Some(reason) = trigger_reason else { return };

    let Some(api) = api() else { return };
    let mem = unsafe { query_gpu_memory_snapshot() };
    let min_hr = min_headroom_bytes();
    if let Some(snap) = mem {
        if !snap.has_capture_headroom(min_hr) {
            crate::xlog_warn!(
                "PIX capture: skipped on frame {frame} ({reason}) – {} < {} MB minimum headroom; falling back to tiny-UAV probe",
                snap.summary_text(),
                min_hr >> 20,
            );
            return;
        }
    }

    let dir = output_dir();
    let _ = std::fs::create_dir_all(&dir);
    let out_path = dir.join(format!("pix_capture_f{frame}.wpix"));
    let out_str = out_path.to_string_lossy().into_owned();
    let wide = crate::util::wide(&out_str);

    // SAFETY: `wide` is NUL-terminated UTF-16 and `capture_next_frame` is resolved from `WinPixGpuCapturer.dll`.
    let hr = unsafe { (api.capture_next_frame)(wide.as_ptr(), 1) };
    let mem_str = mem.map_or_else(|| "gpu memory unavailable".to_string(), GpuMemorySnapshot::summary_text);
    if hr >= 0 {
        CAPTURES_REQUESTED.fetch_add(1, Ordering::AcqRel);
        crate::xlog_info!(
            "PIX capture: requested 1 frame -> {out_str} on frame {frame} ({reason}; {mem_str}, hr={hr:#x})"
        );
    } else {
        crate::xlog_warn!(
            "PIX capture: CaptureNextFrame failed on frame {frame} ({reason}; {mem_str}, hr={hr:#x})"
        );
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;

    #[test]
    fn config_parsing_defaults_off_and_supports_file_or_seconds() {
        assert_eq!(parse_config(None), Config::Off);
        assert_eq!(parse_config(Some("")), Config::Off);
        assert_eq!(parse_config(Some("0")), Config::Off);
        assert_eq!(parse_config(Some("off")), Config::Off);
        assert_eq!(parse_config(Some("false")), Config::Off);
        assert_eq!(parse_config(Some("1")), Config::FileOnly);
        assert_eq!(parse_config(Some("file")), Config::FileOnly);
        assert_eq!(parse_config(Some("req")), Config::FileOnly);
        assert_eq!(parse_config(Some("300")), Config::AfterSeconds(300));
        assert_eq!(parse_min_headroom_bytes(None), 1024 << 20);
        assert_eq!(parse_min_headroom_bytes(Some("0")), 0);
        assert_eq!(parse_min_headroom_bytes(Some("512")), 512 << 20);
        assert_eq!(parse_max_captures(None), 1);
        assert_eq!(parse_max_captures(Some("0")), 1);
        assert_eq!(parse_max_captures(Some("3")), 3);
    }

    #[test]
    fn headroom_gate_skips_within_1gb_and_allows_above_ceiling() {
        const MB: u64 = 1 << 20;
        let tight = GpuMemorySnapshot {
            local_used: 5500 * MB,
            local_budget: 5226 * MB,
            nonlocal_used: 6200 * MB,
            nonlocal_budget: 7395 * MB,
        };
        // total used = 11700 MB, total budget = 12621 MB -> headroom = 921 MB < 1024 MB.
        assert_eq!(tight.total_headroom(), 921 * MB);
        assert!(!tight.has_capture_headroom(1024 * MB));
        assert!(tight.has_capture_headroom(512 * MB));
        assert!(tight.has_capture_headroom(0));

        let safe = GpuMemorySnapshot {
            local_used: 5000 * MB,
            local_budget: 5226 * MB,
            nonlocal_used: 5500 * MB,
            nonlocal_budget: 7395 * MB,
        };
        // total used = 10500 MB, total budget = 12621 MB -> headroom = 2121 MB >= 1024 MB.
        assert_eq!(safe.total_headroom(), 2121 * MB);
        assert!(safe.has_capture_headroom(1024 * MB));
    }

    #[test]
    fn find_latest_installed_dll_picks_highest_version_dir() {
        let base = std::env::temp_dir().join(format!(
            "ucl-pix-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("Microsoft PIX");
        for (ver, has_dll) in [
            ("2501.0", true),
            ("2611.2", true),
            ("2611.19", true),
            ("2700.1", false),
            ("ARM64", true),
        ] {
            let d = root.join(ver);
            std::fs::create_dir_all(&d).unwrap();
            if has_dll {
                std::fs::write(d.join(DLL), b"fake").unwrap();
            }
        }
        let found = find_latest_installed_dll(&root).expect("should pick 2611.19");
        assert_eq!(found, root.join("2611.19").join(DLL));

        // Explicit override beats auto-discovery.
        let explicit = resolve_dll_path(Some(OsStr::new(r"C:\custom\WinPixGpuCapturer.dll")), Some(&base));
        assert_eq!(explicit, OsStr::new(r"C:\custom\WinPixGpuCapturer.dll"));

        // Auto-discovery picks newest installed DLL when explicit is None.
        let auto = resolve_dll_path(None, Some(&base));
        assert_eq!(auto, root.join("2611.19").join(DLL).into_os_string());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn disabled_loader_does_not_load_and_missing_dll_returns_err() {
        let before = TEST_LOADS.with(|n| n.get());
        assert!(loader_for(Config::Off, Some(OsStr::new("nonexistent-pix.dll")), None).is_none());
        assert_eq!(TEST_LOADS.with(|n| n.get()), before, "disabled config must never call LoadLibraryW");

        let res = loader_for(Config::FileOnly, Some(OsStr::new("ucl-definitely-missing-pix-12345.dll")), None);
        assert!(matches!(res, Some(Err(_))), "missing DLL must return Err cleanly, not panic");
        assert_eq!(TEST_LOADS.with(|n| n.get()), before + 1);
    }

    #[test]
    fn trigger_file_is_consumed_once() {
        let dir = std::env::temp_dir().join(format!("ucl-pix-req-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let req = dir.join("pix_capture.req");
        std::fs::write(&req, b"uniform frame\n").unwrap();
        let paths = vec![dir.join("missing.req"), req.clone()];
        assert_eq!(consume_trigger_file_in(&paths), Some(req.clone()));
        assert!(!req.exists(), "trigger file must be deleted on consumption");
        assert_eq!(consume_trigger_file_in(&paths), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

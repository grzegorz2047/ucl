//! Process-wide logger. The file handle is opened once at startup (before any file
//! hooks are installed) so logging never re-enters the VFS.

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Level {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
    Trace = 4,
}

impl Level {
    pub fn parse(s: &str) -> Level {
        match s.to_ascii_lowercase().as_str() {
            "error" => Level::Error,
            "warn" | "warning" => Level::Warn,
            "debug" => Level::Debug,
            "trace" => Level::Trace,
            _ => Level::Info,
        }
    }
    fn tag(self) -> &'static str {
        match self {
            Level::Error => "ERROR",
            Level::Warn => "WARN ",
            Level::Info => "INFO ",
            Level::Debug => "DEBUG",
            Level::Trace => "TRACE",
        }
    }
}

static FILE: Mutex<Option<File>> = Mutex::new(None);
static LEVEL: AtomicU8 = AtomicU8::new(Level::Info as u8);
static ECHO: AtomicBool = AtomicBool::new(true);
static ORIGIN: OnceLock<Origin> = OnceLock::new();
static ORIGIN_LOGGED: AtomicBool = AtomicBool::new(false);
/// The folder of the log file `init` opened (`dir`).
static DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

/// Windows FILETIME ticks (100 ns) between 1601-01-01 and 1970-01-01.
const FILETIME_UNIX_EPOCH_100NS: i64 = 116_444_736_000_000_000;

struct Origin {
    instant: Instant,
    unix_ms: i64,
    tz_offset_min: i32,
    qpc: i64,
    qpf: i64,
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = m as i64;
    let d = d as i64;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    (y + i64::from(m <= 2), m as u32, d as u32)
}

fn systemtime_to_unix_min(st: &windows_sys::Win32::Foundation::SYSTEMTIME) -> i64 {
    days_from_civil(st.wYear as i64, st.wMonth as u32, st.wDay as u32) * 1440
        + (st.wHour as i64) * 60
        + (st.wMinute as i64)
}

fn capture_origin() -> Origin {
    use windows_sys::Win32::Foundation::{FILETIME, SYSTEMTIME};
    use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    use windows_sys::Win32::System::SystemInformation::{
        GetLocalTime, GetSystemTime, GetSystemTimePreciseAsFileTime,
    };
    let instant = Instant::now();
    let mut qpc = 0i64;
    let mut qpf = 0i64;
    let mut ft = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let mut utc_st: SYSTEMTIME = unsafe { std::mem::zeroed() };
    let mut loc_st: SYSTEMTIME = unsafe { std::mem::zeroed() };
    unsafe {
        QueryPerformanceCounter(&mut qpc);
        QueryPerformanceFrequency(&mut qpf);
        GetSystemTimePreciseAsFileTime(&mut ft);
        GetSystemTime(&mut utc_st);
        GetLocalTime(&mut loc_st);
    }
    let ft_100ns = (((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64)) as i64;
    let unix_ms = (ft_100ns - FILETIME_UNIX_EPOCH_100NS).div_euclid(10_000);
    // Difference between local and UTC minutes (seconds rounded to nearest minute to avoid a
    // minute-rollover off-by-one between the two back-to-back calls).
    let utc_s = systemtime_to_unix_min(&utc_st) * 60 + utc_st.wSecond as i64;
    let loc_s = systemtime_to_unix_min(&loc_st) * 60 + loc_st.wSecond as i64;
    let diff_s = loc_s - utc_s;
    let tz_offset_min = if diff_s >= 0 { (diff_s + 30) / 60 } else { (diff_s - 30) / 60 } as i32;
    Origin { instant, unix_ms, tz_offset_min, qpc, qpf }
}

fn origin() -> &'static Origin {
    ORIGIN.get_or_init(capture_origin)
}

fn format_iso_ms(ms: i64, suffix: &str) -> String {
    let secs = ms.div_euclid(1000);
    let rem_ms = ms.rem_euclid(1000);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    let hh = sod / 3600;
    let mm = (sod % 3600) / 60;
    let ss = sod % 60;
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{rem_ms:03}{suffix}")
}

fn format_origin(unix_ms: i64, tz_offset_min: i32, qpc: i64, qpf: i64) -> String {
    let utc = format_iso_ms(unix_ms, "Z");
    let sign = if tz_offset_min >= 0 { '+' } else { '-' };
    let abs = tz_offset_min.unsigned_abs();
    let tz = format!("{sign}{:02}:{:02}", abs / 60, abs % 60);
    let local = format_iso_ms(unix_ms + (tz_offset_min as i64) * 60_000, &tz);
    format!("log origin: utc {utc}, local {local}, qpc {qpc} (freq {qpf} Hz)")
}

fn write_origin_once() {
    if ORIGIN_LOGGED.swap(true, Ordering::AcqRel) {
        return;
    }
    let o = origin();
    let text = format_origin(o.unix_ms, o.tz_offset_min, o.qpc, o.qpf);
    let t = o.instant.elapsed().as_secs_f64();
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let line = format!("[{t:9.3}][{tid:5}][{}] {text}\n", Level::Info.tag());
    if let Ok(mut g) = FILE.try_lock().or_else(|_| FILE.lock()) {
        if let Some(f) = g.as_mut() {
            let _ = f.write_all(line.as_bytes());
            let _ = f.flush();
        }
    }
    if ECHO.load(Ordering::Relaxed) && enabled(Level::Info) {
        let _ = std::io::stderr().write_all(format!("ucl: {text}\n").as_bytes());
    }
}

/// Seconds since the log started (the host's start) – the times log lines carry.
pub fn uptime() -> f64 {
    origin().instant.elapsed().as_secs_f64()
}

pub fn init(path: Option<&Path>, level: Level, echo_stderr: bool) {
    origin();
    LEVEL.store(level as u8, Ordering::Relaxed);
    ECHO.store(echo_stderr, Ordering::Relaxed);
    let mut opened = false;
    if let Some(p) = path {
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(f) = File::create(p) {
            if let Ok(mut g) = FILE.lock() {
                *g = Some(f);
                opened = true;
            }
        }
    }
    if opened {
        if let Some(dir) = path.and_then(Path::parent) {
            let _ = DIR.set(dir.to_path_buf());
        }
        write_origin_once();
    }
}

/// The folder of the log file, once one was opened (other diagnostic files go next to it).
pub fn dir() -> Option<&'static Path> {
    DIR.get().map(|d| d.as_path())
}

pub fn enabled(level: Level) -> bool {
    level as u8 <= LEVEL.load(Ordering::Relaxed)
}

pub fn write(level: Level, args: std::fmt::Arguments<'_>) {
    if !enabled(level) {
        return;
    }
    let t = origin().instant.elapsed().as_secs_f64();
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let line = format!("[{t:9.3}][{tid:5}][{}] {args}\n", level.tag());
    if let Some(mut g) = lock_file() {
        if let Some(f) = g.as_mut() {
            let _ = f.write_all(line.as_bytes());
            if level <= Level::Warn || (level == Level::Info && crate::debug_tools::live_flush()) {
                let _ = f.flush();
            }
        }
    }
    // (stderr has a lock too)
    if ECHO.load(Ordering::Relaxed) && level <= Level::Info && !crate::eh::other_threads_killed() {
        let _ = std::io::stderr().write_all(format!("ucl: {args}\n").as_bytes());
    }
}

fn lock_file() -> Option<MutexGuard<'static, Option<File>>> {
    if crate::eh::other_threads_killed() {
        return crate::report::lock_within(&FILE, Duration::from_millis(50));
    }
    FILE.try_lock().or_else(|_| FILE.lock()).ok()
}

#[cfg(all(test, feature = "t-core-host"))]
pub(crate) fn lock_for_test() -> MutexGuard<'static, Option<File>> {
    FILE.lock().unwrap()
}

pub fn flush() {
    if let Some(mut g) = lock_file() {
        if let Some(f) = g.as_mut() {
            let _ = f.flush();
        }
    }
}

/// A panic goes to the log as well as to stderr.
pub fn log_panics() {
    let print = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        write(Level::Error, format_args!("thread '{}' {}", std::thread::current().name().unwrap_or(""), info.to_string().replace('\n', " ")));
        print(info);
    }));
}

#[macro_export]
macro_rules! xlog_error { ($($a:tt)*) => { $crate::log::write($crate::log::Level::Error, format_args!($($a)*)) } }
#[macro_export]
macro_rules! xlog_warn { ($($a:tt)*) => { $crate::log::write($crate::log::Level::Warn, format_args!($($a)*)) } }
#[macro_export]
macro_rules! xlog_info { ($($a:tt)*) => { $crate::log::write($crate::log::Level::Info, format_args!($($a)*)) } }
#[macro_export]
macro_rules! xlog_debug { ($($a:tt)*) => { if $crate::log::enabled($crate::log::Level::Debug) { $crate::log::write($crate::log::Level::Debug, format_args!($($a)*)) } } }
#[macro_export]
macro_rules! xlog_trace { ($($a:tt)*) => { if $crate::log::enabled($crate::log::Level::Trace) { $crate::log::write($crate::log::Level::Trace, format_args!($($a)*)) } } }

#[cfg(test)]
mod tests;

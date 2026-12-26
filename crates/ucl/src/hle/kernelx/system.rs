//! Exception filter, debug output, app-state notifications, threads/system info, OEM registry, and module loader.

use super::*;

/// The title's own unhandled-exception filter goes behind UCL's (`eh`): UCL's crash report
/// first, then the title's handler (its crash reporter) as on the console.
pub unsafe extern "system" fn SetUnhandledExceptionFilter(f: usize) -> usize {
    crate::eh::set_title_filter(f)
}

/// Suppresses identical consecutive `OutputDebugString` bursts so a tight guest retry loop
/// cannot saturate the global logger lock or fill the log file with millions of copies.
const DEBUG_OUTPUT_BURST_LIMIT: u64 = 3;

#[derive(Default)]
struct DebugOutputDedup {
    last: String,
    repeats: u64,
}

impl DebugOutputDedup {
    fn record(&mut self, msg: &str) -> (Option<u64>, bool) {
        if self.repeats > 0 && self.last == msg {
            self.repeats += 1;
            return (None, self.repeats <= DEBUG_OUTPUT_BURST_LIMIT);
        }
        let suppressed = self.repeats.saturating_sub(DEBUG_OUTPUT_BURST_LIMIT);
        self.last.clear();
        self.last.push_str(msg);
        self.repeats = 1;
        ((suppressed > 0).then_some(suppressed), true)
    }
}

fn log_debug_output(msg: &str) {
    static DEDUP: std::sync::Mutex<DebugOutputDedup> = std::sync::Mutex::new(DebugOutputDedup {
        last: String::new(),
        repeats: 0,
    });
    let (suppressed, emit) = {
        let mut g = DEDUP.lock().unwrap_or_else(|e| e.into_inner());
        g.record(msg)
    };
    if let Some(n) = suppressed {
        crate::xlog_info!("[debug] (suppressed {n} identical messages)");
    }
    if emit {
        crate::xlog_info!("[debug] {msg}");
    }
}

/// The title's debug output (console builds print a lot there) goes to UCL's log as well.
pub unsafe extern "system" fn OutputDebugStringA(s: *const u8) {
    if let Some(m) = from_ansi_ptr(s) {
        log_debug_output(m.trim_end());
    }
}

pub unsafe extern "system" fn OutputDebugStringW(s: *const u16) {
    if let Some(m) = from_wide_ptr(s) {
        log_debug_output(m.trim_end());
    }
}

/// Close a handle; if it is a find handle tracked by the VFS hooks (some console callers pass
/// a `FindFirstFileW` handle to `CloseHandle`), close it through `FindClose` semantics so it
/// does not raise `STATUS_INVALID_HANDLE` under a debugger or leak a merged find state.
pub unsafe extern "system" fn CloseHandle(h: HANDLE) -> BOOL {
    if let Some(ok) = crate::vfs_hooks::close_if_find_handle(h) {
        return ok;
    }
    fnd::CloseHandle(h)
}

// ---------------------------------------------------------------------------------------
// App state (minappmodelx.dll, appnotify.h)
// ---------------------------------------------------------------------------------------

/// The registration handed out: the callbacks are never called (UCL does not suspend titles
/// or constrain them for the system UI).
static APP_NOTIFICATION: u8 = 0;

/// `ULONG RegisterAppStateChangeNotification(routine, context, PAPPSTATE_REGISTRATION* out)`
pub unsafe extern "system" fn RegisterAppStateChangeNotification(_routine: usize, _ctx: *mut c_void, out: *mut *const u8) -> u32 {
    if out.is_null() {
        return fnd::ERROR_INVALID_PARAMETER;
    }
    *out = &APP_NOTIFICATION;
    0
}

pub unsafe extern "system" fn UnregisterAppStateChangeNotification(_registration: *const u8) {}

/// `ULONG RegisterAppConstrainedChangeNotification(routine, context, PAPPCONSTRAIN_REGISTRATION* out)`
pub unsafe extern "system" fn RegisterAppConstrainedChangeNotification(routine: usize, ctx: *mut c_void, out: *mut *const u8) -> u32 {
    RegisterAppStateChangeNotification(routine, ctx, out)
}

pub unsafe extern "system" fn UnregisterAppConstrainedChangeNotification(_registration: *const u8) {}

// ---------------------------------------------------------------------------------------
// Threads / system info
// ---------------------------------------------------------------------------------------

// (Set/GetThreadDescription fail with HRESULT_FROM_NT of the status: 0xD0000008 for a bad handle)
fn hresult_to_win32(hr: i32) -> u32 {
    if (hr as u32 & 0xFFFF_0000) == 0x8007_0000 {
        hr as u32 & 0xFFFF
    } else if hr as u32 & 0x1000_0000 != 0 {
        unsafe { RtlNtStatusToDosError(hr & !0x1000_0000) }
    } else {
        fnd::ERROR_INVALID_PARAMETER
    }
}

/// a sleep is taken in steps of at most this, so that time held from then on is not counted
pub(super) const SLEEP_STEP_MS: u32 = 20;
/// how often a sleep looks whether the title is still held
const SLEEP_HELD_POLL_MS: u32 = 5;
/// the shortest sleep that is a wait for time: a shorter one is a poll and is passed on as it is
pub(super) const SLEEP_HOLD_MIN_MS: u32 = 100;

/// Sleep(ms): `ms` of the title's time. The time UCL holds one of the title's threads in a bind
/// for a pipeline still being built (`pso_async::pso_held`, unbounded) or during a bounded UCL
/// non-PSO stall (`present::ucl_stall_held`: active VRAM/OS-trim reclaim, contended `AWAY` waits,
/// long texture refresh upload batches `>= 250 ms`, non-PSO `PcCall`s `>= 250 ms`, or an in-flight
/// `Present` stalled `>= 1 s`, all capped at 120 s) is not the title's: a console title never
/// waits there. A retail title's own stall check – a thread that ticks once a second with Sleep
/// and ends the process after 30 ticks without a sign of its main thread – ended it while the
/// driver built pipelines (#505, #232) or during severe OS-trim / paging stalls. Only a sleep of
/// `SLEEP_HOLD_MIN_MS` or more is taken so: a thread that polls with short sleeps (streaming,
/// sound) goes on while a bind or stall waits. `UCL_SLEEP_HOLD=<ms>` sets that length, `0`: the
/// PC's Sleep as it is.
pub unsafe extern "system" fn Sleep(ms: u32) {
    static MIN: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let Some(min) = *MIN.get_or_init(|| sleep_hold_min(std::env::var("UCL_SLEEP_HOLD").ok().as_deref())) else {
        return thr::Sleep(ms);
    };
    title_sleep_with_stall_cap(
        ms,
        min,
        |ms| thr::Sleep(ms),
        crate::hle::d3d12x::pso_async::pso_held,
        crate::hle::d3d12x::present::ucl_stall_held,
        std::time::Duration::from_millis(crate::hle::d3d12x::present::STALL_HOLD_MAX_MS),
    )
}

/// `UCL_SLEEP_HOLD`: the shortest sleep whose held time is not counted (`None`: no sleep).
pub(super) fn sleep_hold_min(v: Option<&str>) -> Option<u32> {
    match v.map(str::trim) {
        None => Some(SLEEP_HOLD_MIN_MS),
        Some("0") => None,
        Some(v) => Some(v.parse().unwrap_or(SLEEP_HOLD_MIN_MS)),
    }
}

/// `ms` of time in which the title was not `held`, slept through `sleep` (a yield, an endless
/// sleep and one shorter than `min` as they are).
#[cfg(test)]
pub(super) fn title_sleep(ms: u32, min: u32, sleep: impl Fn(u32), held: impl Fn() -> bool) {
    title_sleep_with_stall_cap(ms, min, sleep, held, || false, std::time::Duration::ZERO)
}

/// `ms` of title time slept through `sleep`, pausing while `pso_held()` is true (unbounded,
/// preserving long cold shader/pipeline builds) or while `stall_held()` is true (strictly bounded
/// by `stall_cap` per sleep call so a livelocked stall producer can never hang `Sleep` forever).
pub(super) fn title_sleep_with_stall_cap(
    ms: u32,
    min: u32,
    sleep: impl Fn(u32),
    pso_held: impl Fn() -> bool,
    stall_held: impl Fn() -> bool,
    stall_cap: std::time::Duration,
) {
    if ms == 0 || ms == thr::INFINITE || ms < min {
        return sleep(ms);
    }
    let mut left = std::time::Duration::from_millis(ms as u64);
    let mut stall_paused = std::time::Duration::ZERO;
    while !left.is_zero() {
        if pso_held() {
            sleep(SLEEP_HELD_POLL_MS);
            continue;
        }
        if stall_paused < stall_cap && stall_held() {
            let t = std::time::Instant::now();
            sleep(SLEEP_HELD_POLL_MS);
            // Count at least SLEEP_HELD_POLL_MS per poll so non-sleeping test fakes advance the cap.
            let dt = t.elapsed().max(std::time::Duration::from_millis(SLEEP_HELD_POLL_MS as u64));
            stall_paused = stall_paused.saturating_add(dt);
            continue;
        }
        let t = std::time::Instant::now();
        sleep((left.as_millis() as u32).clamp(1, SLEEP_STEP_MS));
        left = left.saturating_sub(t.elapsed());
    }
}

pub unsafe extern "system" fn SetThreadName(h: HANDLE, name: *const u16) -> BOOL {
    if let Some(n) = from_wide_ptr(name) {
        crate::xlog_debug!("SetThreadName({n})");
    }
    let hr = thr::SetThreadDescription(h, name);
    if hr < 0 {
        fnd::SetLastError(hresult_to_win32(hr));
        return 0;
    }
    1
}

pub unsafe extern "system" fn GetThreadName(h: HANDLE, buf: *mut u16, len: usize, ret_len: *mut usize) -> BOOL {
    if buf.is_null() && len > 0 {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut p: *mut u16 = std::ptr::null_mut();
    let hr = thr::GetThreadDescription(h, &mut p);
    if hr < 0 || p.is_null() {
        fnd::SetLastError(hresult_to_win32(hr));
        return 0;
    }
    let s = from_wide_ptr(p).unwrap_or_default();
    fnd::LocalFree(p as *mut c_void);
    let n = s.encode_utf16().count();
    if !ret_len.is_null() {
        *ret_len = n;
    }
    if buf.is_null() || len <= n {
        fnd::SetLastError(fnd::ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    write_wide_out(&s, buf, len.min(u32::MAX as usize) as u32);
    1
}

pub unsafe extern "system" fn SetThreadpoolAffinityMask(_pool: *mut c_void, _mask: usize) -> BOOL {
    1
}

/// An affinity mask the PC takes. The title sees the PC's processors, so a mask made from them
/// passes unchanged. A console mask (its 7 cores / 14 threads) that names processors outside the
/// process's affinity – a PC with fewer processors, or a process limited to some – makes Windows
/// fail the call (ERROR_INVALID_PARAMETER) when none of its processors is there or any is outside
/// the process's mask: it is cut to the processors there are, and when none is left, each console
/// processor goes to the PC's processor at its index modulo their count.
pub fn fit_affinity_mask(mask: usize, allowed: usize) -> usize {
    if mask == 0 || allowed == 0 || mask & !allowed == 0 {
        return mask;
    }
    if mask & allowed != 0 {
        return mask & allowed;
    }
    let pcs: Vec<u32> = (0..usize::BITS).filter(|b| allowed >> b & 1 != 0).collect();
    (0..usize::BITS).filter(|b| mask >> b & 1 != 0).fold(0, |m, b| m | 1 << pcs[b as usize % pcs.len()])
}

/// The process's affinity mask; 0 (masks pass unchanged) with more than one processor group.
pub(super) fn process_affinity() -> usize {
    unsafe {
        if thr::GetActiveProcessorGroupCount() != 1 {
            return 0;
        }
        let (mut process, mut system) = (0usize, 0usize);
        if thr::GetProcessAffinityMask(thr::GetCurrentProcess(), &mut process, &mut system) == 0 {
            return 0;
        }
        process
    }
}

fn fitted_affinity(mask: usize, what: &str) -> usize {
    static LOGGED: std::sync::Mutex<std::collections::BTreeSet<usize>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    keep_last_error(|| {
        let allowed = process_affinity();
        let fit = fit_affinity_mask(mask, allowed);
        if fit != mask && LOGGED.lock().unwrap_or_else(|e| e.into_inner()).insert(mask) {
            crate::xlog_info!("{what}: mask {mask:#x} names processors outside the process's {allowed:#x} – {fit:#x}");
        }
        core_order::for_windows(fit, allowed)
    })
}

pub unsafe extern "system" fn SetThreadAffinityMask(h: HANDLE, mask: usize) -> usize {
    let fit = fitted_affinity(mask, "SetThreadAffinityMask");
    let prev = core_order::for_title(thr::SetThreadAffinityMask(h, fit));
    if prev != 0 {
        keep_last_error(|| unsafe {
            process::maybe_lift_helper_thread(h, fit);
        });
    }
    prev
}

/// Title `SetThreadPriority`: transparent passthrough by default; when `UCL_CLAMP_TIME_CRITICAL`
/// is enabled (`1`/`on`/`true`), clamps `THREAD_PRIORITY_TIME_CRITICAL` (`15`) down to
/// `THREAD_PRIORITY_ABOVE_NORMAL` (`1`) so title worker threads cannot starve DWM/UCL/OS threads.
pub unsafe extern "system" fn SetThreadPriority(h: HANDLE, priority: i32) -> BOOL {
    let effective = keep_last_error(|| crate::hle::thread_priority::sanitize_title_thread_priority(priority));
    thr::SetThreadPriority(h, effective)
}

pub unsafe extern "system" fn SetThreadGroupAffinity(h: HANDLE, a: *const GROUP_AFFINITY, prev: *mut GROUP_AFFINITY) -> BOOL {
    if a.is_null() || (*a).Group != 0 {
        return thr::SetThreadGroupAffinity(h, a, prev);
    }
    let mut fit = *a;
    fit.Mask = fitted_affinity(fit.Mask, "SetThreadGroupAffinity");
    let ok = thr::SetThreadGroupAffinity(h, &fit, prev);
    if ok != 0 && !prev.is_null() && (*prev).Group == 0 {
        (*prev).Mask = core_order::for_title((*prev).Mask);
    }
    ok
}

pub unsafe extern "system" fn QueryProcessorSchedulingStatistics(out: *mut [u64; 3]) {
    if out.is_null() {
        return;
    }
    let mut idle = std::mem::zeroed::<fnd::FILETIME>();
    let mut kern = std::mem::zeroed::<fnd::FILETIME>();
    let mut user = std::mem::zeroed::<fnd::FILETIME>();
    thr::GetSystemTimes(&mut idle, &mut kern, &mut user);
    let ft = |f: fnd::FILETIME| ((f.dwHighDateTime as u64) << 32) | f.dwLowDateTime as u64;
    let (i, k, u) = (ft(idle), ft(kern), ft(user));
    *out = [(k + u).saturating_sub(i), i, k + u];
}

pub unsafe extern "system" fn GetConsoleType() -> u32 {
    crate::state::config().console_type(crate::hle::era_winrt::is_era_mode())
}

#[repr(C)]
pub struct SystemOsVersionInfo {
    pub major: u8,
    pub minor: u8,
    pub build: u16,
    pub revision: u16,
}

#[repr(C)]
struct OsVersionInfoW {
    size: u32,
    major: u32,
    minor: u32,
    build: u32,
    platform: u32,
    csd: [u16; 128],
}

#[link(name = "ntdll", kind = "raw-dylib")]
extern "system" {
    fn RtlGetVersion(info: *mut OsVersionInfoW) -> i32;
    fn NtQueryTimerResolution(coarsest: *mut u32, finest: *mut u32, current: *mut u32) -> i32;
    fn NtSetTimerResolution(desired: u32, set: u8, current: *mut u32) -> i32;
    fn RtlNtStatusToDosError(status: i32) -> u32;
}

pub fn host_os_version() -> (u32, u32, u32) {
    unsafe {
        let mut v: OsVersionInfoW = std::mem::zeroed();
        v.size = std::mem::size_of::<OsVersionInfoW>() as u32;
        RtlGetVersion(&mut v);
        (v.major, v.minor, v.build)
    }
}

/// The finest timer Windows offers (0.5 ms) for the title: with the default 15.6 ms tick every
/// sleep rounds up (a retail game's audio mixer ran at a third of real time). Windows 11 keeps
/// it while the window is hidden only when told to.
pub fn fine_timer() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, ProcessPowerThrottling, SetProcessInformation, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
    };
    let state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        StateMask: 0,
    };
    let size = std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32;
    let kept = unsafe { SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state as *const _ as *const c_void, size) } != 0;
    // in 100 ns units; "finest" is the smallest period the system supports
    let (mut coarsest, mut finest, mut was) = (0u32, 0u32, 0u32);
    if unsafe { NtQueryTimerResolution(&mut coarsest, &mut finest, &mut was) } < 0 || finest == 0 {
        crate::xlog_warn!("timer: NtQueryTimerResolution failed – Windows' default resolution");
        return;
    }
    let mut now = 0u32;
    let status = unsafe { NtSetTimerResolution(finest, 1, &mut now) };
    crate::xlog_info!(
        "timer: {} (was {:.2} ms, now {:.2} ms; kept while the window is hidden: {})",
        if status >= 0 { "finest resolution for the title" } else { "raising the resolution failed" },
        was as f64 / 10_000.0,
        now as f64 / 10_000.0,
        if kept { "yes" } else { "no" }
    );
}

pub unsafe extern "system" fn GetSystemOSVersion(out: *mut SystemOsVersionInfo) {
    if out.is_null() {
        return;
    }
    let (major, minor, build) = host_os_version();
    *out = SystemOsVersionInfo { major: major as u8, minor: minor as u8, build: build as u16, revision: 0 };
}

// ---------------------------------------------------------------------------------------
// Registry: the console mode
// ---------------------------------------------------------------------------------------
//
// The GDK thunks a title links compute XSystemGetDeviceType from
// HKLM\Software\Microsoft\Windows NT\CurrentVersion\OEM, value ConsoleMode (REG_DWORD):
// 0x64 Series X (XboxScarlettAnaconda), 0x60 Series S (Lockhart), 0x68 devkit, 0x40 / 0x50 /
// 0x58 Xbox One S / X / devkit, no key = PC – read from the thunk in the game's XCurl.dll.
// Only that key is answered here; everything else goes to the real registry.

const OEM_KEY: &str = "software\\microsoft\\windows nt\\currentversion\\oem";
/// handle of the answered key (never reaches the real registry)
pub(super) const OEM_HANDLE: usize = 0x5843_4C4F; // "UCLO"

pub(super) fn console_mode() -> u32 {
    if crate::state::config().is_series_s() {
        0x60
    } else {
        0x64
    }
}

unsafe fn is_oem_key(root: usize, path: *const u16) -> bool {
    let hklm = windows_sys::Win32::System::Registry::HKEY_LOCAL_MACHINE as usize;
    root == hklm && from_wide_ptr(path).is_some_and(|p| p.trim_start_matches('\\').eq_ignore_ascii_case(OEM_KEY))
}

pub unsafe extern "system" fn RegOpenKeyExW(root: usize, path: *const u16, options: u32, sam: u32, out: *mut usize) -> u32 {
    if is_oem_key(root, path) && !out.is_null() {
        crate::xlog_debug!("registry: OEM key → console mode {:#x}", console_mode());
        *out = OEM_HANDLE;
        return 0;
    }
    windows_sys::Win32::System::Registry::RegOpenKeyExW(root as _, path, options, sam, out as _)
}

pub unsafe extern "system" fn RegOpenKeyW(root: usize, path: *const u16, out: *mut usize) -> u32 {
    if is_oem_key(root, path) && !out.is_null() {
        *out = OEM_HANDLE;
        return 0;
    }
    windows_sys::Win32::System::Registry::RegOpenKeyW(root as _, path, out as _)
}

pub unsafe extern "system" fn RegQueryValueExW(key: usize, name: *const u16, reserved: *mut u32, ty: *mut u32, data: *mut u8, size: *mut u32) -> u32 {
    if key != OEM_HANDLE {
        return windows_sys::Win32::System::Registry::RegQueryValueExW(key as _, name, reserved, ty, data, size);
    }
    const ERROR_FILE_NOT_FOUND: u32 = 2;
    const ERROR_MORE_DATA: u32 = 234;
    if !from_wide_ptr(name).is_some_and(|n| n.eq_ignore_ascii_case("ConsoleMode")) {
        return ERROR_FILE_NOT_FOUND;
    }
    if !ty.is_null() {
        *ty = 4; // REG_DWORD
    }
    if !data.is_null() {
        if size.is_null() || *size < 4 {
            if !size.is_null() {
                *size = 4;
            }
            return ERROR_MORE_DATA;
        }
        std::ptr::copy_nonoverlapping(console_mode().to_le_bytes().as_ptr(), data, 4);
    }
    if !size.is_null() {
        *size = 4;
    }
    0
}

pub unsafe extern "system" fn RegCloseKey(key: usize) -> u32 {
    if key == OEM_HANDLE {
        0
    } else {
        windows_sys::Win32::System::Registry::RegCloseKey(key as _)
    }
}

// ---------------------------------------------------------------------------------------
// Modules
// ---------------------------------------------------------------------------------------

pub(super) const LOAD_AS_DATA: u32 = 0x2 | 0x20 | 0x40; // DATAFILE | IMAGE_RESOURCE | DATAFILE_EXCLUSIVE

fn blocked_by_offline_network(name: &str, offline: bool) -> bool {
    if !offline {
        return false;
    }
    let base = name.rsplit(['\\', '/']).next().unwrap_or(name);
    base.eq_ignore_ascii_case("nsisvc.dll")
}

fn load_library_impl(name: Option<String>) -> usize {
    let Some(name) = name else {
        unsafe { fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER) };
        return 0;
    };
    if blocked_by_offline_network(&name, crate::hle::offline_network::enabled()) {
        crate::xlog_info!("UCL_NETWORK=0: LoadLibrary({name}) → NULL (offline)");
        unsafe { fnd::SetLastError(fnd::ERROR_MOD_NOT_FOUND) };
        return 0;
    }
    match resolver::load_library(&name) {
        Some(h) => {
            crate::xlog_debug!("LoadLibrary({name}) → {h:#x}");
            h
        }
        None => {
            crate::xlog_warn!("LoadLibrary({name}) → NULL");
            unsafe { fnd::SetLastError(fnd::ERROR_MOD_NOT_FOUND) };
            0
        }
    }
}

pub unsafe extern "system" fn LoadLibraryW(name: *const u16) -> usize {
    load_library_impl(from_wide_ptr(name))
}

pub unsafe extern "system" fn LoadLibraryA(name: *const u8) -> usize {
    load_library_impl(from_ansi_ptr(name))
}

unsafe fn load_as_data(name: &str, file: HANDLE, flags: u32) -> usize {
    let real = crate::vfs::get().and_then(|v| v.real_path_for_read(name)).unwrap_or_else(|| name.to_string());
    ll::LoadLibraryExW(crate::util::wide(&real).as_ptr(), file, flags) as usize
}

pub unsafe extern "system" fn LoadLibraryExW(name: *const u16, file: HANDLE, flags: u32) -> usize {
    if flags & LOAD_AS_DATA != 0 {
        let Some(name) = from_wide_ptr(name) else {
            fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
            return 0;
        };
        return load_as_data(&name, file, flags);
    }
    load_library_impl(from_wide_ptr(name))
}

pub unsafe extern "system" fn LoadLibraryExA(name: *const u8, file: HANDLE, flags: u32) -> usize {
    if flags & LOAD_AS_DATA != 0 {
        let Some(name) = from_ansi_ptr(name) else {
            fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
            return 0;
        };
        return load_as_data(&name, file, flags);
    }
    load_library_impl(from_ansi_ptr(name))
}

pub unsafe extern "system" fn LoadPackagedLibrary(name: *const u16, _reserved: u32) -> usize {
    load_library_impl(from_wide_ptr(name))
}

pub unsafe extern "system" fn GetProcAddress(h: usize, name: *const u8) -> usize {
    if name.is_null() {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
        return 0;
    }
    let what = if (name as usize) >> 16 == 0 {
        ImportName::Ordinal(name as usize as u16)
    } else {
        ImportName::Name { hint: 0, name: crate::util::from_cstr_ptr(name).unwrap_or_default() }
    };
    let h = if h == 0 { modules::main_module().map(|m| m.base).unwrap_or(0) } else { h };
    match resolver::get_proc_address(h, &what) {
        Some(a) => a,
        None => {
            fnd::SetLastError(fnd::ERROR_PROC_NOT_FOUND);
            0
        }
    }
}

fn module_handle_impl(name: &str) -> usize {
    module_handle_in(crate::hle::registry(), name)
}

pub(super) fn module_handle_in(reg: &crate::hle::Registry, name: &str) -> usize {
    let key = dll_key(name);
    match reg.route(&key) {
        Some(crate::hle::Route::Hle(i)) => {
            let m = &reg.modules[*i];
            if m.aliases_are_system() && key != m.name {
                // Real Windows DLLs (kernel32 / kernelbase / advapi32 / Windows API sets) keep
                // their genuine HMODULE; console-only aliases (advapi32legacy, kernel32legacy,
                // minappmodelx) fall back to the HLE pseudo handle, matching LoadLibrary.
                // SAFETY: `wide(name)` produces a valid NUL-terminated UTF-16 string.
                let real = unsafe { ll::GetModuleHandleW(crate::util::wide(name).as_ptr()) as usize };
                if real != 0 {
                    return real;
                }
            }
            return modules::hle_handle(m.name);
        }
        Some(crate::hle::Route::Stub) => {
            // Return the pseudo handle only if the @stub DLL has already been loaded or imported,
            // preserving GetModuleHandle's non-loading probe semantics for optional DLLs.
            return modules::find_hle_handle(&key).unwrap_or(0);
        }
        Some(crate::hle::Route::System) => {
            // SAFETY: `wide(name)` produces a valid NUL-terminated UTF-16 string.
            return unsafe { ll::GetModuleHandleW(crate::util::wide(name).as_ptr()) as usize };
        }
        None => {}
    }
    if let Some(m) = modules::find_mapped_by_name(&key) {
        return m.base;
    }
    // SAFETY: `wide(name)` produces a valid NUL-terminated UTF-16 string.
    unsafe { ll::GetModuleHandleW(crate::util::wide(name).as_ptr()) as usize }
}

fn main_or_real_base() -> usize {
    modules::main_module()
        .map(|m| m.base)
        .unwrap_or_else(|| unsafe { ll::GetModuleHandleW(std::ptr::null()) as usize })
}

pub unsafe extern "system" fn GetModuleHandleW(name: *const u16) -> usize {
    match from_wide_ptr(name) {
        None => main_or_real_base(),
        Some(n) => {
            let h = module_handle_impl(&n);
            if h == 0 {
                fnd::SetLastError(fnd::ERROR_MOD_NOT_FOUND);
            }
            h
        }
    }
}

pub unsafe extern "system" fn GetModuleHandleA(name: *const u8) -> usize {
    match from_ansi_ptr(name) {
        None => main_or_real_base(),
        Some(n) => {
            let h = module_handle_impl(&n);
            if h == 0 {
                fnd::SetLastError(fnd::ERROR_MOD_NOT_FOUND);
            }
            h
        }
    }
}

const FROM_ADDRESS: u32 = 0x4;

unsafe fn module_handle_ex(flags: u32, name: Option<String>, addr: usize, out: *mut usize) -> BOOL {
    if out.is_null() {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
        return 0;
    }
    let h = if flags & FROM_ADDRESS != 0 {
        match modules::image_base_for_addr(addr) {
            Some(b) => b,
            None => {
                let mut r = std::ptr::null_mut();
                if ll::GetModuleHandleExW(flags, addr as *const u16, &mut r) != 0 {
                    r as usize
                } else {
                    0
                }
            }
        }
    } else {
        match name {
            None => main_or_real_base(),
            Some(n) => module_handle_impl(&n),
        }
    };
    *out = h;
    if h == 0 {
        fnd::SetLastError(fnd::ERROR_MOD_NOT_FOUND);
        0
    } else {
        1
    }
}

pub unsafe extern "system" fn GetModuleHandleExW(flags: u32, name: *const u16, out: *mut usize) -> BOOL {
    let n = if flags & FROM_ADDRESS != 0 { None } else { from_wide_ptr(name) };
    module_handle_ex(flags, n, name as usize, out)
}

pub unsafe extern "system" fn GetModuleHandleExA(flags: u32, name: *const u8, out: *mut usize) -> BOOL {
    let n = if flags & FROM_ADDRESS != 0 { None } else { from_ansi_ptr(name) };
    module_handle_ex(flags, n, name as usize, out)
}

fn module_path_for(h: usize) -> Option<String> {
    let main = modules::main_module();
    if h == 0 || main.as_ref().map(|m| m.base) == Some(h) {
        return main.map(|m| m.path.to_string_lossy().into_owned());
    }
    if let Some(m) = modules::find_mapped_by_base(h) {
        return Some(m.path.to_string_lossy().into_owned());
    }
    modules::hle_name_by_handle(h).map(|n| format!("C:\\Windows\\System32\\{n}"))
}

pub unsafe extern "system" fn GetModuleFileNameW(h: usize, buf: *mut u16, size: u32) -> u32 {
    match module_path_for(h) {
        Some(p) => write_wide_out(&p, buf, size),
        None => ll::GetModuleFileNameW(h as _, buf, size),
    }
}

pub unsafe extern "system" fn GetModuleFileNameA(h: usize, buf: *mut u8, size: u32) -> u32 {
    match module_path_for(h) {
        Some(p) => write_ansi_out(&p, buf, size),
        None => ll::GetModuleFileNameA(h as _, buf, size),
    }
}

/// ERA runtimes form relative URIs from the current directory and G:\ paths.
/// Expose the package drive only while both names refer to the same game root.
/// The host keeps its real working directory for relative file opens.
pub unsafe extern "system" fn GetCurrentDirectoryW(size: u32, buf: *mut u16) -> u32 {
    let vfs = if crate::hle::era_winrt::is_era_mode() { crate::vfs::get() } else { None };
    current_directory_w(vfs, size, buf)
}

unsafe fn current_directory_w(era_vfs: Option<&crate::vfs::Vfs>, size: u32, buf: *mut u16) -> u32 {
    if era_vfs.is_some_and(crate::vfs::Vfs::at_package_root) {
        const ROOT: [u16; 4] = [b'G' as u16, b':' as u16, b'\\' as u16, 0];
        // Only the required size includes the terminator.
        if size < ROOT.len() as u32 || buf.is_null() {
            return ROOT.len() as u32;
        }
        std::ptr::copy_nonoverlapping(ROOT.as_ptr(), buf, ROOT.len());
        return ROOT.len() as u32 - 1;
    }
    windows_sys::Win32::System::Environment::GetCurrentDirectoryW(size, buf)
}

/// The title's command line when overridden by the launcher or config/patches.toml:
/// NUL-terminated leaked wide and ANSI copies so previously returned pointers stay valid.
static COMMAND_LINE: std::sync::Mutex<Option<(&'static [u16], &'static [u8])>> = std::sync::Mutex::new(None);

/// `ucl run --in-process` / runtime args override: the command line GetCommandLineW /
/// GetCommandLineA hand the title, also written to the UCRT's cached copies (`_wcmdln` / `_acmdln`),
/// which a title's CRT startup builds argv from. Leaked so older returned pointers remain valid.
pub fn set_command_line(line: &str) {
    let w: &'static [u16] = Box::leak(line.encode_utf16().chain(Some(0)).collect::<Box<[u16]>>());
    let mut a = vec![0u8; line.len() * 4 + 1];
    let n = unsafe { write_ansi_out(line, a.as_mut_ptr(), a.len() as u32) } as usize;
    a.truncate(n + 1);
    let a: &'static [u8] = Box::leak(a.into_boxed_slice());
    *COMMAND_LINE.lock().unwrap_or_else(|e| e.into_inner()) = Some((w, a));
    unsafe { set_ucrt_command_line(w.as_ptr(), a.as_ptr()) };
}

/// Append `extra_args` to the current command line (whether already set by `--in-process` or
/// coming from the OS process command line) instead of replacing launcher-provided CLI args.
pub fn append_command_line_args(extra_args: &[String]) {
    if extra_args.is_empty() {
        return;
    }
    let current = {
        let guard = COMMAND_LINE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((w, _)) = *guard {
            let len = w.iter().position(|&c| c == 0).unwrap_or(w.len());
            String::from_utf16_lossy(&w[..len])
        } else {
            unsafe {
                let raw = windows_sys::Win32::System::Environment::GetCommandLineW();
                if raw.is_null() {
                    String::new()
                } else {
                    let mut len = 0usize;
                    while len < 32768 && *raw.add(len) != 0 {
                        len += 1;
                    }
                    String::from_utf16_lossy(std::slice::from_raw_parts(raw, len))
                }
            }
        }
    };
    let combined = crate::config::append_command_line(&current, extra_args);
    set_command_line(&combined);
}

unsafe fn set_ucrt_command_line(w: *const u16, a: *const u8) {
    let ucrt = ll::GetModuleHandleW(crate::util::wide("ucrtbase.dll").as_ptr());
    if ucrt.is_null() {
        return;
    }
    type Wide = unsafe extern "C" fn() -> *mut *const u16;
    type Ansi = unsafe extern "C" fn() -> *mut *const u8;
    if let Some(f) = ll::GetProcAddress(ucrt, c"__p__wcmdln".as_ptr().cast()) {
        *std::mem::transmute::<unsafe extern "system" fn() -> isize, Wide>(f)() = w;
    }
    if let Some(f) = ll::GetProcAddress(ucrt, c"__p__acmdln".as_ptr().cast()) {
        *std::mem::transmute::<unsafe extern "system" fn() -> isize, Ansi>(f)() = a;
    }
}

/// # Safety
/// No preconditions: it is `unsafe` only as the `kernel32` export the title calls.
pub unsafe extern "system" fn GetCommandLineW() -> *const u16 {
    let ptr = COMMAND_LINE.lock().unwrap_or_else(|e| e.into_inner()).map(|(w, _)| w.as_ptr());
    match ptr {
        Some(p) => p,
        None => windows_sys::Win32::System::Environment::GetCommandLineW(),
    }
}

/// # Safety
/// No preconditions: it is `unsafe` only as the `kernel32` export the title calls.
pub unsafe extern "system" fn GetCommandLineA() -> *const u8 {
    let ptr = COMMAND_LINE.lock().unwrap_or_else(|e| e.into_inner()).map(|(_, a)| a.as_ptr());
    match ptr {
        Some(p) => p,
        None => windows_sys::Win32::System::Environment::GetCommandLineA(),
    }
}

pub unsafe extern "system" fn FreeLibrary(h: usize) -> BOOL {
    if modules::find_mapped_by_base(h).is_some() || modules::hle_name_by_handle(h).is_some() {
        return 1;
    }
    fnd::FreeLibrary(h as _)
}

/// A thread-pool callback asks for its module to be freed when it returns (the title's
/// msvcp140 does, for the reference it took on itself). A module UCL mapped is not in Windows'
/// loader – the pool's FreeLibrary fails and raises 0xC000070E in the worker (game A: 20
/// workers at once, then a fail-fast). UCL's modules are never unloaded: nothing to do for them.
pub unsafe extern "system" fn FreeLibraryWhenCallbackReturns(instance: *mut c_void, h: usize) {
    let main = modules::main_module().is_some_and(|m| m.base == h);
    if main || modules::find_mapped_by_base(h).is_some() || modules::hle_name_by_handle(h).is_some() {
        return;
    }
    thr::FreeLibraryWhenCallbackReturns(instance as _, h as _)
}

pub unsafe extern "system" fn DisableThreadLibraryCalls(h: usize) -> BOOL {
    if let Some(m) = modules::find_mapped_by_base(h) {
        m.no_thread_calls.store(true, Ordering::Relaxed);
        return 1;
    }
    ll::DisableThreadLibraryCalls(h as _)
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    fn real_sleep(ms: u32) {
        std::thread::sleep(Duration::from_millis(ms as u64));
    }

    #[test]
    fn era_current_directory_reports_the_mounted_package_root() {
        let import = ImportName::Name { hint: 0, name: "GetCurrentDirectoryW".into() };
        assert_eq!(resolver::classify("kernelx.dll", &import), resolver::Source::Hle(crate::hle::KERNELX.into()));

        let cwd = std::env::current_dir().unwrap();
        let mounts = vec![("G:".into(), cwd.to_string_lossy().into_owned())];
        let vfs = crate::vfs::Vfs::new(&cwd, &std::env::temp_dir(), mounts);
        unsafe {
            let mut out = [0xaaaa; 5];
            assert_eq!(current_directory_w(Some(&vfs), 0, std::ptr::null_mut()), 4);
            assert_eq!(current_directory_w(Some(&vfs), 3, out.as_mut_ptr()), 4);
            assert_eq!(out, [0xaaaa; 5]);
            assert_eq!(current_directory_w(Some(&vfs), 4, out.as_mut_ptr()), 3);
            assert_eq!(&out[..4], &crate::util::wide(r"G:\")[..]);
            assert_eq!(out[4], 0xaaaa);
        }
    }

    #[test]
    fn current_directory_keeps_the_host_path_outside_the_era_package_root() {
        let cwd = std::env::current_dir().unwrap();
        let other = cwd.join("other-package");
        let mounts = vec![("G:".into(), other.to_string_lossy().into_owned())];
        let remapped = crate::vfs::Vfs::new(&cwd, &std::env::temp_dir(), mounts.clone());
        let elsewhere = crate::vfs::Vfs::new(&other, &std::env::temp_dir(), mounts);
        let expected = crate::util::wide(&cwd.to_string_lossy());
        for vfs in [None, Some(&remapped), Some(&elsewhere)] {
            let mut out = vec![0u16; expected.len()];
            let n = unsafe { current_directory_w(vfs, out.len() as u32, out.as_mut_ptr()) };
            assert_eq!(n as usize, expected.len() - 1);
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn title_sleep_pauses_during_raii_stall_hold_and_resumes_immediately_on_drop() {
        let start = Instant::now();
        std::thread::scope(|s| {
            let guard = crate::hle::d3d12x::present::stall_hold();
            assert!(crate::hle::d3d12x::present::ucl_stall_held());
            s.spawn(move || {
                real_sleep(200);
                drop(guard);
            });
            title_sleep_with_stall_cap(
                60,
                60,
                real_sleep,
                || false,
                crate::hle::d3d12x::present::ucl_stall_held,
                Duration::from_secs(10),
            );
        });
        let took = start.elapsed();
        assert!(
            took >= Duration::from_millis(245),
            "returned after {took:?}: active stall_hold time was counted toward title sleep"
        );
        assert!(
            took < Duration::from_secs(2),
            "returned after {took:?}: sleep did not resume promptly after StallHoldGuard dropped"
        );
        assert!(!crate::hle::d3d12x::present::ucl_stall_held());
    }

    #[test]
    fn title_sleep_respects_stall_cap_so_infinite_stall_cannot_hang_forever() {
        let start = Instant::now();
        title_sleep_with_stall_cap(
            40,
            40,
            real_sleep,
            || false,
            || true,
            Duration::from_millis(100),
        );
        let took = start.elapsed();
        assert!(
            took >= Duration::from_millis(130),
            "returned after {took:?}: expected ~100 ms capped stall hold + 40 ms sleep"
        );
        assert!(
            took < Duration::from_secs(2),
            "returned after {took:?}: stall cap failed to release sleep"
        );

        // Deterministic cap-bound check: once `stall_paused >= stall_cap`, `stall_held()` is
        // short-circuited and never polled again; at 5 ms minimum per poll, a 25 ms cap allows
        // at most 5 stall polls before normal sleep countdown runs to completion.
        let stall_checks = std::cell::Cell::new(0usize);
        let in_stall_poll = std::cell::Cell::new(false);
        title_sleep_with_stall_cap(
            20,
            20,
            |ms| {
                if in_stall_poll.replace(false) {
                    assert_eq!(ms, SLEEP_HELD_POLL_MS);
                } else {
                    real_sleep(ms);
                }
            },
            || false,
            || {
                stall_checks.set(stall_checks.get() + 1);
                in_stall_poll.set(true);
                true
            },
            Duration::from_millis(25),
        );
        assert!(
            (1..=5).contains(&stall_checks.get()),
            "expected 1..=5 capped stall polls for 25 ms cap, got {}",
            stall_checks.get()
        );
    }

    #[test]
    fn pso_hold_does_not_consume_non_pso_stall_cap() {
        let pso = AtomicBool::new(true);
        let stall = AtomicBool::new(false);
        let start = Instant::now();
        std::thread::scope(|s| {
            s.spawn(|| {
                real_sleep(100);
                stall.store(true, Ordering::Release);
                pso.store(false, Ordering::Release);
                real_sleep(100);
                stall.store(false, Ordering::Release);
            });
            title_sleep_with_stall_cap(
                50,
                50,
                real_sleep,
                || pso.load(Ordering::Acquire),
                || stall.load(Ordering::Acquire),
                Duration::from_millis(150),
            );
        });
        let took = start.elapsed();
        assert!(
            took >= Duration::from_millis(235),
            "returned after {took:?}: expected 100 ms PSO hold + 100 ms stall hold + 50 ms sleep"
        );
    }

    #[test]
    fn short_zero_and_infinite_sleeps_bypass_stall_hold() {
        let calls = std::cell::RefCell::new(Vec::new());
        let record = |ms: u32| calls.borrow_mut().push(ms);
        title_sleep_with_stall_cap(0, SLEEP_HOLD_MIN_MS, record, || true, || true, Duration::from_secs(120));
        title_sleep_with_stall_cap(thr::INFINITE, SLEEP_HOLD_MIN_MS, record, || true, || true, Duration::from_secs(120));
        title_sleep_with_stall_cap(SLEEP_HOLD_MIN_MS - 1, SLEEP_HOLD_MIN_MS, record, || false, || true, Duration::from_secs(120));
        assert_eq!(*calls.borrow(), [0, thr::INFINITE, SLEEP_HOLD_MIN_MS - 1]);
    }

    #[test]
    fn non_pso_pc_call_uses_bounded_stall_cap_instead_of_unbounded_pso_hold() {
        // A long non-PSO PcCall (e.g. wedged submit/refresh) must NOT trip unbounded `pso_held()`:
        // it routes through `stall_held()` and releases once `stall_cap` elapses.
        let mut pc_calls = crate::hle::d3d12x::pso_async::PcCalls::new();
        let t0 = Instant::now();
        let cap = Duration::from_millis(80);
        pc_calls.begin(1, 42, t0);
        assert!(pc_calls.holds_bounded(
            42,
            t0 + crate::hle::d3d12x::pso_async::PC_CALL_HOLDS_AFTER,
            Duration::from_secs(120),
        ));
        let pc_cell = std::cell::RefCell::new(pc_calls);
        let probe_t = t0 + crate::hle::d3d12x::pso_async::PC_CALL_HOLDS_AFTER;
        let start = Instant::now();
        title_sleep_with_stall_cap(
            30,
            30,
            real_sleep,
            crate::hle::d3d12x::pso_async::pso_held,
            || pc_cell.borrow_mut().holds_bounded(42, probe_t, Duration::from_secs(120)),
            cap,
        );
        let took = start.elapsed();
        assert!(
            took >= Duration::from_millis(100),
            "returned after {took:?}: expected ~80 ms bounded stall hold + 30 ms sleep"
        );
        assert!(
            took < Duration::from_secs(2),
            "returned after {took:?}: non-PSO PcCall bypassed bounded stall_cap"
        );
    }

    #[test]
    fn debug_output_dedup_suppresses_consecutive_bursts_and_reports_count() {
        let mut d = DebugOutputDedup::default();
        assert_eq!(d.record("alpha"), (None, true));
        assert_eq!(d.record("alpha"), (None, true));
        assert_eq!(d.record("alpha"), (None, true));
        assert_eq!(d.record("alpha"), (None, false));
        assert_eq!(d.record("alpha"), (None, false));
        assert_eq!(d.record("beta"), (Some(2), true));
        assert_eq!(d.record("gamma"), (None, true));
    }

    #[test]
    fn offline_network_blocks_only_nsisvc_dll_case_insensitively() {
        assert!(blocked_by_offline_network("nsisvc.dll", true));
        assert!(blocked_by_offline_network("NSISVC.DLL", true));
        assert!(blocked_by_offline_network(r"C:\Windows\System32\NsiSvc.dll", true));
        assert!(blocked_by_offline_network("sys/nsisvc.dll", true));
        assert!(!blocked_by_offline_network("nsisvc.dll", false));
        assert!(!blocked_by_offline_network("nsisvc.dll.bak", true));
        assert!(!blocked_by_offline_network("winnsi.dll", true));
        assert!(!blocked_by_offline_network("kernelbase.dll", true));
    }
}

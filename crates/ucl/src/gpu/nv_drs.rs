//! Startup read-only NVIDIA DRS query for the D3D12 shader-code heap quota (`0x001ABC0F`).
//!
//! Uses only the public read-only NVAPI DRS interface IDs and structs to inspect whether the
//! active driver profile overrides the shader heap quota (e.g. `2048 MiB = 0x80000000`) or leaves
//! it at the driver's default (`512 MiB`). Strictly read-only: no DRS write, save, profile
//! creation, or deletion entry points are ever resolved or invoked. Never panics when
//! `nvapi64.dll` is absent, on non-NVIDIA / WARP / Wine hosts, or when any NVAPI call fails.

use std::ffi::c_void;
use std::sync::OnceLock;

/// PCI vendor ID for NVIDIA adapters.
const NVIDIA_VENDOR_ID: u32 = 0x10DE;

/// NVIDIA DRS setting ID controlling the per-device D3D12 shader-code heap quota (bytes).
pub(crate) const SHADER_HEAP_SETTING_ID: u32 = 0x001A_BC0F;

/// Driver default shader-code heap quota when `0x001ABC0F` is unset in both exe and base profiles.
pub(crate) const DEFAULT_SHADER_HEAP_BYTES: u64 = 512 << 20;

const NVAPI_UNICODE_STRING_MAX: usize = 2048;
const NVAPI_BINARY_DATA_MAX: usize = 4096;

// Public read-only NVAPI interface IDs (strictly no SaveSettings / SetSetting / Create / Delete).
const ID_INITIALIZE: u32 = 0x0150_E828;
const ID_UNLOAD: u32 = 0xD22B_DD7E;
const ID_CREATE_SESSION: u32 = 0x0694_D52E;
const ID_DESTROY_SESSION: u32 = 0xDAD9_CFF8;
const ID_LOAD_SETTINGS: u32 = 0x375D_BD6B;
const ID_FIND_APPLICATION_BY_NAME: u32 = 0xEEE5_66B2;
const ID_GET_BASE_PROFILE: u32 = 0xDA84_66A0;
const ID_GET_SETTING: u32 = 0x73BF_8338;

const NVAPI_OK: i32 = 0;
const NVAPI_SETTING_NOT_FOUND: i32 = -160;
const NVAPI_EXECUTABLE_NOT_FOUND: i32 = -166;
const NVDRS_DWORD_TYPE: i32 = 0;

/// Equivalent to `NVDRS_SETTING` union value under pack(4): 4100 bytes, 4-byte aligned, with the
/// DWORD value at offset 0.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct NvDrsSettingValue {
    u32_val: u32,
    _rest: [u8; NVAPI_BINARY_DATA_MAX],
}

/// Equivalent to `NVDRS_SETTING_V1` (pack 4, 12320 bytes).
#[repr(C)]
#[allow(dead_code)]
struct NvDrsSettingV1 {
    version: u32,
    setting_name: [u16; NVAPI_UNICODE_STRING_MAX],
    setting_id: u32,
    setting_type: i32,
    setting_location: i32,
    is_current_predefined: u32,
    is_predefined_valid: u32,
    predefined: NvDrsSettingValue,
    current: NvDrsSettingValue,
}

/// Equivalent to `NVDRS_APPLICATION_V4` (20492 bytes).
#[repr(C)]
#[allow(dead_code)]
struct NvDrsApplicationV4 {
    version: u32,
    is_predefined: u32,
    app_name: [u16; NVAPI_UNICODE_STRING_MAX],
    user_friendly_name: [u16; NVAPI_UNICODE_STRING_MAX],
    launcher: [u16; NVAPI_UNICODE_STRING_MAX],
    file_in_folder: [u16; NVAPI_UNICODE_STRING_MAX],
    flags: u32,
    command_line: [u16; NVAPI_UNICODE_STRING_MAX],
}

const fn make_version(struct_bytes: usize, ver: u32) -> u32 {
    (struct_bytes as u32) | (ver << 16)
}

const NVDRS_SETTING_VER1: u32 = make_version(std::mem::size_of::<NvDrsSettingV1>(), 1);
const NVDRS_APPLICATION_VER4: u32 = make_version(std::mem::size_of::<NvDrsApplicationV4>(), 4);

const _: () = {
    assert!(std::mem::size_of::<NvDrsSettingValue>() == 4100);
    assert!(std::mem::align_of::<NvDrsSettingValue>() == 4);
    assert!(std::mem::size_of::<NvDrsSettingV1>() == 12_320);
    assert!(std::mem::align_of::<NvDrsSettingV1>() == 4);
    assert!(std::mem::size_of::<NvDrsApplicationV4>() == 20_492);
    assert!(std::mem::align_of::<NvDrsApplicationV4>() == 4);
    assert!(NVDRS_SETTING_VER1 == 0x0001_3020);
    assert!(NVDRS_APPLICATION_VER4 == 0x0004_500C);
};

type NvQueryInterfaceFn = unsafe extern "C" fn(u32) -> *const c_void;
type NvInitializeFn = unsafe extern "C" fn() -> i32;
type NvUnloadFn = unsafe extern "C" fn() -> i32;
type NvCreateSessionFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type NvDestroySessionFn = unsafe extern "C" fn(*mut c_void) -> i32;
type NvLoadSettingsFn = unsafe extern "C" fn(*mut c_void) -> i32;
type NvGetBaseProfileFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type NvFindApplicationByNameFn =
    unsafe extern "C" fn(*mut c_void, *const u16, *mut *mut c_void, *mut NvDrsApplicationV4) -> i32;
type NvGetSettingFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut NvDrsSettingV1) -> i32;

/// Origin reported by `NVDRS_SETTING::settingLocation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SettingLocation {
    CurrentProfile,
    GlobalProfile,
    BaseProfile,
    DriverDefault,
    Unknown(i32),
}

impl SettingLocation {
    pub(crate) const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::CurrentProfile,
            1 => Self::GlobalProfile,
            2 => Self::BaseProfile,
            3 => Self::DriverDefault,
            other => Self::Unknown(other),
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::CurrentProfile => "current profile",
            Self::GlobalProfile => "global profile",
            Self::BaseProfile => "base profile",
            Self::DriverDefault => "driver default",
            Self::Unknown(_) => "unknown location",
        }
    }
}

/// Decoded read-only value for one DRS setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DrsSettingReading {
    pub(crate) bytes: u32,
    pub(crate) setting_type: i32,
    pub(crate) location: SettingLocation,
    pub(crate) is_current_predefined: bool,
}

/// Failure reason when the read-only NVAPI DRS probe could not inspect the setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeFailure {
    DllLoadFailed(u32),
    MissingExport,
    MissingInterface(u32),
    InitializeFailed(i32),
    CreateSessionFailed(i32),
    LoadSettingsFailed(i32),
    QueryFailed(i32),
}

/// Classified startup result for the NVIDIA DRS shader-heap quota query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QuotaProbe {
    ExeOverride(DrsSettingReading),
    BaseOverride(DrsSettingReading),
    DriverDefault { exe_profile_found: bool },
    Unavailable(ProbeFailure),
}

/// Combine optional exe-profile and base-profile readings into one `QuotaProbe`.
pub(crate) fn resolve_quota_probe(
    exe_profile_found: bool,
    exe_setting: Option<DrsSettingReading>,
    base_setting: Option<DrsSettingReading>,
) -> QuotaProbe {
    if let Some(s) = exe_setting {
        QuotaProbe::ExeOverride(s)
    } else if let Some(s) = base_setting {
        QuotaProbe::BaseOverride(s)
    } else {
        QuotaProbe::DriverDefault { exe_profile_found }
    }
}

/// Encode `text` into a NUL-terminated fixed-capacity UTF-16 NVAPI string buffer (always leaves
/// the final element as `0`).
pub(crate) fn encode_utf16_z(text: &str) -> Vec<u16> {
    let mut buf = vec![0u16; NVAPI_UNICODE_STRING_MAX];
    for (dst, unit) in buf.iter_mut().take(NVAPI_UNICODE_STRING_MAX - 1).zip(text.encode_utf16()) {
        *dst = unit;
    }
    buf
}

fn format_reading(scope: &str, s: DrsSettingReading) -> String {
    let predef = if s.is_current_predefined { ", predefined" } else { "" };
    if s.setting_type != NVDRS_DWORD_TYPE {
        return format!(
            "D3D12.X: NVIDIA DRS shader heap quota ({SHADER_HEAP_SETTING_ID:#010x}): non-DWORD type {} (raw {:#010x}, {scope}, from {}{predef})",
            s.setting_type,
            s.bytes,
            s.location.label(),
        );
    }
    let mib = u64::from(s.bytes) >> 20;
    format!(
        "D3D12.X: NVIDIA DRS shader heap quota ({SHADER_HEAP_SETTING_ID:#010x}): {mib} MiB ({:#010x}, {scope}, from {}{predef})",
        s.bytes,
        s.location.label(),
    )
}

/// Format a single crisp startup info line for the NVAPI DRS shader-heap quota probe.
pub(crate) fn format_quota_log_line(probe: QuotaProbe) -> String {
    match probe {
        QuotaProbe::ExeOverride(s) => format_reading("exe profile", s),
        QuotaProbe::BaseOverride(s) => format_reading("base profile", s),
        QuotaProbe::DriverDefault { exe_profile_found: true } => format!(
            "D3D12.X: NVIDIA DRS shader heap quota ({SHADER_HEAP_SETTING_ID:#010x}): {} MiB (driver default; unset in exe and base profiles)",
            DEFAULT_SHADER_HEAP_BYTES >> 20,
        ),
        QuotaProbe::DriverDefault { exe_profile_found: false } => format!(
            "D3D12.X: NVIDIA DRS shader heap quota ({SHADER_HEAP_SETTING_ID:#010x}): {} MiB (driver default; no exe profile, unset in base profile)",
            DEFAULT_SHADER_HEAP_BYTES >> 20,
        ),
        QuotaProbe::Unavailable(reason) => {
            let detail = match reason {
                ProbeFailure::DllLoadFailed(err) => format!("nvapi64.dll unavailable (win32 err {err})"),
                ProbeFailure::MissingExport => "nvapi64.dll missing nvapi_QueryInterface export".to_string(),
                ProbeFailure::MissingInterface(id) => format!("nvapi_QueryInterface missing {id:#010x}"),
                ProbeFailure::InitializeFailed(rc) => format!("NvAPI_Initialize failed ({rc})"),
                ProbeFailure::CreateSessionFailed(rc) => format!("NvAPI_DRS_CreateSession failed ({rc})"),
                ProbeFailure::LoadSettingsFailed(rc) => format!("NvAPI_DRS_LoadSettings failed ({rc})"),
                ProbeFailure::QueryFailed(rc) => format!("NvAPI_DRS query failed ({rc})"),
            };
            format!("D3D12.X: NVIDIA DRS shader heap quota ({SHADER_HEAP_SETTING_ID:#010x}): unavailable ({detail})")
        }
    }
}

/// Whether this adapter/host should run the startup NVAPI DRS read-only probe.
pub(crate) const fn should_probe(vendor: u32, warp: bool, under_wine: bool) -> bool {
    !warp && !under_wine && vendor == NVIDIA_VENDOR_ID
}

struct NvDrsGuard {
    dll: windows_sys::Win32::Foundation::HMODULE,
    unload: Option<NvUnloadFn>,
    destroy_session: Option<NvDestroySessionFn>,
    initialized: bool,
    session: *mut c_void,
}

impl Drop for NvDrsGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.session.is_null() {
                if let Some(f) = self.destroy_session {
                    let _ = f(self.session);
                }
                self.session = std::ptr::null_mut();
            }
            if self.initialized {
                if let Some(f) = self.unload {
                    let _ = f();
                }
                self.initialized = false;
            }
            if !self.dll.is_null() {
                windows_sys::Win32::Foundation::FreeLibrary(self.dll);
                self.dll = std::ptr::null_mut();
            }
        }
    }
}

unsafe fn query_fn(q: NvQueryInterfaceFn, id: u32) -> Result<*const c_void, ProbeFailure> {
    let ptr = q(id);
    if ptr.is_null() {
        Err(ProbeFailure::MissingInterface(id))
    } else {
        Ok(ptr)
    }
}

unsafe fn read_setting(
    get_setting: NvGetSettingFn,
    session: *mut c_void,
    profile: *mut c_void,
    setting_id: u32,
) -> Result<Option<DrsSettingReading>, ProbeFailure> {
    // Heap-allocate 4-byte aligned zeroed storage to avoid putting 12 KiB on the stack.
    let mut storage = vec![0u32; std::mem::size_of::<NvDrsSettingV1>() / 4];
    let setting = &mut *(storage.as_mut_ptr() as *mut NvDrsSettingV1);
    setting.version = NVDRS_SETTING_VER1;
    let rc = get_setting(session, profile, setting_id, setting as *mut NvDrsSettingV1);
    if rc == NVAPI_SETTING_NOT_FOUND {
        return Ok(None);
    }
    if rc != NVAPI_OK {
        return Err(ProbeFailure::QueryFailed(rc));
    }
    Ok(Some(DrsSettingReading {
        bytes: setting.current.u32_val,
        setting_type: setting.setting_type,
        location: SettingLocation::from_raw(setting.setting_location),
        is_current_predefined: setting.is_current_predefined != 0,
    }))
}

fn current_exe_basename() -> Option<String> {
    let path = std::env::current_exe().ok()?;
    let name = path.file_name()?.to_string_lossy().into_owned();
    (!name.is_empty()).then_some(name)
}

unsafe fn probe_shader_heap_quota_raw(exe_name: Option<&str>) -> QuotaProbe {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32};

    let dll = LoadLibraryExW(
        windows_sys::w!("nvapi64.dll"),
        std::ptr::null_mut(),
        LOAD_LIBRARY_SEARCH_SYSTEM32,
    );
    if dll.is_null() {
        return QuotaProbe::Unavailable(ProbeFailure::DllLoadFailed(GetLastError()));
    }
    let mut guard = NvDrsGuard {
        dll,
        unload: None,
        destroy_session: None,
        initialized: false,
        session: std::ptr::null_mut(),
    };
    let Some(qi_raw) = GetProcAddress(dll, b"nvapi_QueryInterface\0".as_ptr()) else {
        return QuotaProbe::Unavailable(ProbeFailure::MissingExport);
    };
    let qi: NvQueryInterfaceFn = std::mem::transmute(qi_raw);

    let init_fn: NvInitializeFn = match query_fn(qi, ID_INITIALIZE) {
        Ok(p) => std::mem::transmute(p),
        Err(e) => return QuotaProbe::Unavailable(e),
    };
    let unload_fn: NvUnloadFn = match query_fn(qi, ID_UNLOAD) {
        Ok(p) => std::mem::transmute(p),
        Err(e) => return QuotaProbe::Unavailable(e),
    };
    let create_session: NvCreateSessionFn = match query_fn(qi, ID_CREATE_SESSION) {
        Ok(p) => std::mem::transmute(p),
        Err(e) => return QuotaProbe::Unavailable(e),
    };
    let destroy_session: NvDestroySessionFn = match query_fn(qi, ID_DESTROY_SESSION) {
        Ok(p) => std::mem::transmute(p),
        Err(e) => return QuotaProbe::Unavailable(e),
    };
    let load_settings: NvLoadSettingsFn = match query_fn(qi, ID_LOAD_SETTINGS) {
        Ok(p) => std::mem::transmute(p),
        Err(e) => return QuotaProbe::Unavailable(e),
    };
    let get_base_profile: NvGetBaseProfileFn = match query_fn(qi, ID_GET_BASE_PROFILE) {
        Ok(p) => std::mem::transmute(p),
        Err(e) => return QuotaProbe::Unavailable(e),
    };
    let find_app: NvFindApplicationByNameFn = match query_fn(qi, ID_FIND_APPLICATION_BY_NAME) {
        Ok(p) => std::mem::transmute(p),
        Err(e) => return QuotaProbe::Unavailable(e),
    };
    let get_setting: NvGetSettingFn = match query_fn(qi, ID_GET_SETTING) {
        Ok(p) => std::mem::transmute(p),
        Err(e) => return QuotaProbe::Unavailable(e),
    };

    guard.unload = Some(unload_fn);
    guard.destroy_session = Some(destroy_session);

    let rc = init_fn();
    if rc != NVAPI_OK {
        return QuotaProbe::Unavailable(ProbeFailure::InitializeFailed(rc));
    }
    guard.initialized = true;

    let mut session: *mut c_void = std::ptr::null_mut();
    let rc = create_session(&mut session);
    if rc != NVAPI_OK || session.is_null() {
        return QuotaProbe::Unavailable(ProbeFailure::CreateSessionFailed(rc));
    }
    guard.session = session;

    let rc = load_settings(session);
    if rc != NVAPI_OK {
        return QuotaProbe::Unavailable(ProbeFailure::LoadSettingsFailed(rc));
    }

    let mut exe_profile_found = false;
    let mut exe_setting = None;
    if let Some(name) = exe_name.filter(|s| !s.is_empty()) {
        let wide = encode_utf16_z(name);
        let mut prof: *mut c_void = std::ptr::null_mut();
        let mut app_storage = vec![0u32; std::mem::size_of::<NvDrsApplicationV4>() / 4];
        let app = &mut *(app_storage.as_mut_ptr() as *mut NvDrsApplicationV4);
        app.version = NVDRS_APPLICATION_VER4;
        let rc = find_app(session, wide.as_ptr(), &mut prof, app as *mut NvDrsApplicationV4);
        if rc == NVAPI_OK && !prof.is_null() {
            exe_profile_found = true;
            match read_setting(get_setting, session, prof, SHADER_HEAP_SETTING_ID) {
                Ok(v) => exe_setting = v,
                Err(e) => return QuotaProbe::Unavailable(e),
            }
        } else if rc != NVAPI_EXECUTABLE_NOT_FOUND {
            return QuotaProbe::Unavailable(ProbeFailure::QueryFailed(rc));
        }
    }

    let mut base_profile: *mut c_void = std::ptr::null_mut();
    let rc = get_base_profile(session, &mut base_profile);
    let base_setting = if rc == NVAPI_OK && !base_profile.is_null() {
        match read_setting(get_setting, session, base_profile, SHADER_HEAP_SETTING_ID) {
            Ok(v) => v,
            Err(e) => return QuotaProbe::Unavailable(e),
        }
    } else if exe_setting.is_some() {
        None
    } else {
        return QuotaProbe::Unavailable(ProbeFailure::QueryFailed(rc));
    };

    resolve_quota_probe(exe_profile_found, exe_setting, base_setting)
}

/// Query and log the active NVIDIA DRS shader-code heap quota once at D3D12 device startup.
/// Strictly read-only and no-op on non-NVIDIA, WARP, or Wine hosts.
pub(crate) fn log_shader_heap_quota_once(vendor: u32, warp: bool) {
    if !should_probe(vendor, warp, crate::util::under_wine()) {
        return;
    }
    static ONCE: OnceLock<()> = OnceLock::new();
    let _ = ONCE.get_or_init(|| {
        let exe = current_exe_basename();
        let probe = unsafe { probe_shader_heap_quota_raw(exe.as_deref()) };
        crate::xlog_info!("{}", format_quota_log_line(probe));
    });
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;

    #[test]
    fn struct_layouts_and_versions_match_nvapi_abi() {
        assert_eq!(std::mem::size_of::<NvDrsSettingValue>(), 4100);
        assert_eq!(std::mem::align_of::<NvDrsSettingValue>(), 4);
        assert_eq!(std::mem::size_of::<NvDrsSettingV1>(), 12_320);
        assert_eq!(std::mem::align_of::<NvDrsSettingV1>(), 4);
        assert_eq!(std::mem::size_of::<NvDrsApplicationV4>(), 20_492);
        assert_eq!(std::mem::align_of::<NvDrsApplicationV4>(), 4);
        assert_eq!(NVDRS_SETTING_VER1, 0x0001_3020);
        assert_eq!(NVDRS_APPLICATION_VER4, 0x0004_500C);
        assert_eq!(make_version(12_320, 1), 0x0001_3020);
        assert_eq!(make_version(20_492, 4), 0x0004_500C);
    }

    #[test]
    fn should_probe_gates_non_nvidia_warp_and_wine() {
        assert!(should_probe(0x10DE, false, false));
        assert!(!should_probe(0x10DE, true, false));
        assert!(!should_probe(0x10DE, false, true));
        assert!(!should_probe(0x1002, false, false));
        assert!(!should_probe(0x8086, false, false));
        assert!(!should_probe(0, false, false));
    }

    #[test]
    fn encode_utf16_z_terminates_and_truncates_safely() {
        let short = encode_utf16_z("host_app");
        assert_eq!(short.len(), NVAPI_UNICODE_STRING_MAX);
        assert_eq!(&short[..8], &[b'h' as u16, b'o' as u16, b's' as u16, b't' as u16, b'_' as u16, b'a' as u16, b'p' as u16, b'p' as u16]);
        assert_eq!(short[8], 0);
        assert_eq!(short[NVAPI_UNICODE_STRING_MAX - 1], 0);

        let long_input = "a".repeat(NVAPI_UNICODE_STRING_MAX + 50);
        let long = encode_utf16_z(&long_input);
        assert_eq!(long.len(), NVAPI_UNICODE_STRING_MAX);
        assert_eq!(long[NVAPI_UNICODE_STRING_MAX - 2], b'a' as u16);
        assert_eq!(long[NVAPI_UNICODE_STRING_MAX - 1], 0);
    }

    #[test]
    fn resolve_and_format_quota_probe_variants() {
        let raised = DrsSettingReading {
            bytes: 0x8000_0000,
            setting_type: NVDRS_DWORD_TYPE,
            location: SettingLocation::CurrentProfile,
            is_current_predefined: false,
        };
        let base_raised = DrsSettingReading {
            bytes: 0x4000_0000,
            setting_type: NVDRS_DWORD_TYPE,
            location: SettingLocation::BaseProfile,
            is_current_predefined: true,
        };

        // Exe override takes precedence over base override.
        let p_exe = resolve_quota_probe(true, Some(raised), Some(base_raised));
        assert_eq!(p_exe, QuotaProbe::ExeOverride(raised));
        let line_exe = format_quota_log_line(p_exe);
        assert!(line_exe.contains("0x001abc0f"), "got: {line_exe}");
        assert!(line_exe.contains("2048 MiB"), "got: {line_exe}");
        assert!(line_exe.contains("0x80000000"), "got: {line_exe}");
        assert!(line_exe.contains("exe profile"), "got: {line_exe}");
        assert!(line_exe.contains("current profile"), "got: {line_exe}");

        // Base override applies when exe setting is unset.
        let p_base = resolve_quota_probe(false, None, Some(base_raised));
        assert_eq!(p_base, QuotaProbe::BaseOverride(base_raised));
        let line_base = format_quota_log_line(p_base);
        assert!(line_base.contains("1024 MiB"), "got: {line_base}");
        assert!(line_base.contains("0x40000000"), "got: {line_base}");
        assert!(line_base.contains("base profile"), "got: {line_base}");
        assert!(line_base.contains("predefined"), "got: {line_base}");

        // Unset in both profiles -> 512 MiB driver default.
        let p_def_with = resolve_quota_probe(true, None, None);
        assert_eq!(p_def_with, QuotaProbe::DriverDefault { exe_profile_found: true });
        let line_def_with = format_quota_log_line(p_def_with);
        assert!(line_def_with.contains("512 MiB"), "got: {line_def_with}");
        assert!(line_def_with.contains("driver default; unset in exe and base profiles"), "got: {line_def_with}");

        let p_def_without = resolve_quota_probe(false, None, None);
        let line_def_without = format_quota_log_line(p_def_without);
        assert!(line_def_without.contains("512 MiB"), "got: {line_def_without}");
        assert!(line_def_without.contains("no exe profile"), "got: {line_def_without}");

        // Non-DWORD unexpected setting type does not misreport MiB.
        let weird = DrsSettingReading {
            bytes: 42,
            setting_type: 2,
            location: SettingLocation::Unknown(99),
            is_current_predefined: false,
        };
        let line_weird = format_quota_log_line(QuotaProbe::ExeOverride(weird));
        assert!(line_weird.contains("non-DWORD type 2"), "got: {line_weird}");
        assert!(line_weird.contains("unknown location"), "got: {line_weird}");

        // Unavailable / failure reasons format cleanly without panicking.
        let failures = [
            (ProbeFailure::DllLoadFailed(126), "win32 err 126"),
            (ProbeFailure::MissingExport, "nvapi_QueryInterface"),
            (ProbeFailure::MissingInterface(ID_GET_SETTING), "0x73bf8338"),
            (ProbeFailure::InitializeFailed(-2), "NvAPI_Initialize failed (-2)"),
            (ProbeFailure::CreateSessionFailed(-1), "NvAPI_DRS_CreateSession failed (-1)"),
            (ProbeFailure::LoadSettingsFailed(-7), "NvAPI_DRS_LoadSettings failed (-7)"),
            (ProbeFailure::QueryFailed(-163), "NvAPI_DRS query failed (-163)"),
        ];
        for (fail, expected) in failures {
            let line = format_quota_log_line(QuotaProbe::Unavailable(fail));
            assert!(line.contains("unavailable"), "got: {line}");
            assert!(line.contains(expected), "expected {expected} in {line}");
        }
    }

    #[test]
    fn setting_location_maps_known_and_unknown_values() {
        assert_eq!(SettingLocation::from_raw(0), SettingLocation::CurrentProfile);
        assert_eq!(SettingLocation::from_raw(1), SettingLocation::GlobalProfile);
        assert_eq!(SettingLocation::from_raw(2), SettingLocation::BaseProfile);
        assert_eq!(SettingLocation::from_raw(3), SettingLocation::DriverDefault);
        assert_eq!(SettingLocation::from_raw(-1), SettingLocation::Unknown(-1));
        assert_eq!(SettingLocation::from_raw(4), SettingLocation::Unknown(4));
        assert_eq!(SettingLocation::GlobalProfile.label(), "global profile");
        assert_eq!(SettingLocation::DriverDefault.label(), "driver default");
    }
}

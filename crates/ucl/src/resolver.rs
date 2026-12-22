//! Import resolution policy (design §5.2).
//!
//! For `dll!function`:
//! 1. routing/aliases → HLE module (+ cross-HLE lookup, + system fallback for the
//!    kernel family), `@system` or `@stub`;
//! 2. a DLL shipped in the game folder → mapped by our loader;
//! 3. a real Windows DLL → LoadLibrary/GetProcAddress;
//! 4. otherwise → automatic logging stub.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};

use serde::Serialize;

use crate::hle::{registry, HleModule, Route};
use crate::modules;
use crate::pe::{ExportTarget, ImportName};
use crate::stubs;
use crate::util::{dll_key, wide};

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", content = "detail")]
pub enum Source {
    /// Implemented by the HLE module the DLL routes to.
    Hle(String),
    /// Implemented by a different HLE module (cross lookup).
    HleOther(String),
    /// Real Windows DLL.
    System(String),
    /// DLL from the game folder, mapped by UCL.
    GameDll(String),
    Stub,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImportRecord {
    pub importer: String,
    pub dll: String,
    pub function: String,
    pub delay: bool,
    pub source: Source,
}

static RECORDS: Mutex<Vec<ImportRecord>> = Mutex::new(Vec::new());
static SEARCH_DIRS: RwLock<Vec<PathBuf>> = RwLock::new(Vec::new());
static SYS_CACHE: Mutex<Option<HashMap<String, usize>>> = Mutex::new(None);

pub fn set_search_dirs(dirs: Vec<PathBuf>) {
    *SEARCH_DIRS.write().unwrap() = dirs;
}

pub fn records() -> Vec<ImportRecord> {
    RECORDS.lock().map(|v| v.clone()).unwrap_or_default()
}

fn fname(what: &ImportName) -> String {
    what.to_string()
}

/// Real Windows module handle. Never maps through our loader. Bare names are cached by
/// `dll_key`; a name with a directory loads that path, as Windows does, and failures are not
/// cached (a later load may succeed).
pub fn system_module(dll: &str) -> Option<usize> {
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    if dll.contains(['\\', '/', ':']) {
        let h = unsafe { LoadLibraryW(wide(dll).as_ptr()) } as usize;
        return (h != 0).then_some(h);
    }
    let key = dll_key(dll);
    if let Some(&h) = SYS_CACHE.lock().unwrap().as_ref().and_then(|m| m.get(&key)) {
        return Some(h);
    }
    let h = unsafe { LoadLibraryW(wide(dll).as_ptr()) } as usize;
    if h == 0 {
        return None;
    }
    SYS_CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, h);
    Some(h)
}

pub fn system_proc_in(h: usize, what: &ImportName) -> Option<usize> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    let p = unsafe {
        match what {
            ImportName::Name { name, .. } => {
                let c = std::ffi::CString::new(name.as_str()).ok()?;
                GetProcAddress(h as _, c.as_ptr() as *const u8)
            }
            ImportName::Ordinal(o) => GetProcAddress(h as _, *o as usize as *const u8),
        }
    };
    p.map(|f| f as usize)
}

pub fn system_proc(dll: &str, what: &ImportName) -> Option<usize> {
    system_proc_in(system_module(dll)?, what)
}

fn hle_name_for<'a>(m: &'a HleModule, dll: &str, what: &'a ImportName) -> Option<&'a str> {
    match what {
        ImportName::Name { name, .. } => Some(name.as_str()),
        ImportName::Ordinal(o) => m
            .ordinals
            .get(o)
            .copied()
            .or_else(|| stubs::db().ordinal_name(dll, *o)),
    }
}

/// HLE lookup with cross-module search and (kernel family) system fallback.
fn resolve_hle(m: &HleModule, key: &str, what: &ImportName) -> Option<(usize, Source)> {
    resolve_hle_for_mode(m, key, what, crate::hle::era_winrt::is_era_mode())
}

// The registry is built before ERA detection. Keep ERA-only exports out
// of the shared export table and the cross-module name search.
fn guest_export(m: &HleModule, key: &str, name: &str, era: bool) -> Option<usize> {
    if era && m.name == key {
        match (key, name) {
            (crate::hle::KERNELX, "WaitForSingleObject") => return Some(crate::hle::kernelx::process::WaitForSingleObject as usize),
            (crate::hle::MMDEVAPI, "RefreshWasapiDeviceList") => return Some(crate::hle::wasapi::refresh_wasapi_device_list as usize),
            (crate::hle::MFPLAT, "MFCreateNV12ToRGB32ConverterX") => return Some(crate::hle::mfplat::MFCreateNV12ToRGB32ConverterX as usize),
            _ => {}
        }
    }
    m.exports.get(name).copied()
}

fn resolve_hle_for_mode(m: &HleModule, key: &str, what: &ImportName, era: bool) -> Option<(usize, Source)> {
    let fallback_what = if let Some(name) = hle_name_for(m, key, what) {
        if let Some(a) = guest_export(m, key, name, era) {
            return Some((a, Source::Hle(m.name.to_string())));
        }
        if let Some((other, a)) = registry().find_any(name) {
            return Some((a, Source::HleOther(other.name.to_string())));
        }
        Some(ImportName::Name { hint: 0, name: name.to_string() })
    } else {
        None
    };
    let query = fallback_what.as_ref().unwrap_or(what);
    let ordinal_only = fallback_what.is_none();
    for &c in m.fallback {
        let c = if c == crate::hle::SELF {
            if key == m.name {
                continue;
            }
            key
        } else {
            c
        };
        // Raw ordinals are DLL-specific: never resolve one DLL's ordinal in a different DLL.
        if ordinal_only && c != key {
            continue;
        }
        if let Some(a) = system_proc(c, query) {
            return Some((a, Source::System(c.to_string())));
        }
    }
    if let Some(name) = hle_name_for(m, key, what) {
        if let Some(&a) = m.fallback_exports.get(name) {
            return Some((a, Source::Hle(m.name.to_string())));
        }
    }
    None
}

/// Find a DLL shipped with the game (case-insensitive file name match).
pub fn find_game_dll(name: &str) -> Option<PathBuf> {
    let p = Path::new(name);
    if p.is_absolute() && p.is_file() {
        return Some(p.to_path_buf());
    }
    let key = dll_key(name);
    for dir in SEARCH_DIRS.read().ok()?.iter() {
        let direct = dir.join(name);
        if direct.is_file() {
            return Some(direct);
        }
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                if e.file_name().to_string_lossy().to_ascii_lowercase() == key && e.path().is_file() {
                    return Some(e.path());
                }
            }
        }
    }
    None
}

pub fn resolve_export_of_mapped(m: &modules::MappedModule, what: &ImportName, depth: u32) -> Option<usize> {
    resolve_export_of_mapped_inner(m, what, depth, false)
}

fn resolve_export_of_mapped_inner(
    m: &modules::MappedModule,
    what: &ImportName,
    depth: u32,
    allow_stub: bool,
) -> Option<usize> {
    let t = match what {
        ImportName::Name { name, .. } => m.exports.by_name.get(name)?,
        ImportName::Ordinal(o) => m.exports.by_ordinal.get(&(*o as u32))?,
    };
    match t {
        ExportTarget::Rva(r) => Some(m.base + *r as usize),
        ExportTarget::Forwarder(f) => {
            if depth > 8 {
                return None;
            }
            let (dll, func) = f.rsplit_once('.')?;
            if dll.is_empty() || func.is_empty() {
                return None;
            }
            let what = match func.strip_prefix('#') {
                Some(n) => ImportName::Ordinal(n.parse().ok()?),
                None => ImportName::Name { hint: 0, name: func.to_string() },
            };
            let target_key = if dll.to_ascii_lowercase().ends_with(".dll") {
                dll_key(dll)
            } else {
                dll_key(&format!("{dll}.dll"))
            };
            resolve_inner_opt(&target_key, &what, depth + 1, allow_stub).map(|(a, _)| a)
        }
    }
}

fn stub_for(key: &str, fallback_dll: Option<&str>, what: &ImportName) -> (usize, Source) {
    let name = fname(what);
    let ret = stubs::db().return_for_with_fallback(key, fallback_dll, &name);
    (stubs::make_stub(key, &name, ret), Source::Stub)
}

fn resolve_inner(key: &str, what: &ImportName, depth: u32) -> (usize, Source) {
    resolve_inner_opt(key, what, depth, true).expect("allow_stub=true always resolves")
}

// ERA's memory and scheduler ABIs differ from desktop ntdll. Keep these
// overrides local to guest lookups, including delay imports and GetProcAddress.
fn era_ntdll_export(key: &str, what: &ImportName, era: bool) -> Option<usize> {
    if !era || key != "ntdll.dll" {
        return None;
    }
    let ImportName::Name { name, .. } = what else { return None };
    match name.as_str() {
        "NtEnable32BitProcess" => Some(crate::hle::kernelx::era32::NtEnable32BitProcess as usize),
        "NtMapUserPhysicalPages" => Some(crate::hle::kernelx::era32::NtMapUserPhysicalPages as usize),
        "NtSetInformationProcess" => Some(crate::hle::kernelx::process::NtSetInformationProcess as usize),
        "NtSetInformationThread" => Some(crate::hle::kernelx::process::NtSetInformationThread as usize),
        "NtQueryInformationThread" => Some(crate::hle::kernelx::process::NtQueryInformationThread as usize),
        _ => None,
    }
}

fn resolve_inner_opt(key: &str, what: &ImportName, depth: u32, allow_stub: bool) -> Option<(usize, Source)> {
    if let Some(addr) = era_ntdll_export(key, what, crate::hle::era_winrt::is_era_mode()) {
        return Some((addr, Source::HleOther(crate::hle::KERNELX.into())));
    }
    let reg = registry();
    if key == "d3d11.dll" && crate::hle::d3d11x::intercept_d3d11_dll() {
        if let Some(m) = reg.module_by_name(crate::hle::D3D11X) {
            return resolve_hle(m, key, what)
                .or_else(|| system_proc(key, what).map(|a| (a, Source::System(key.to_string()))))
                .or_else(|| allow_stub.then(|| stub_for(key, Some(m.name), what)));
        }
    }
    match reg.route(key) {
        Some(Route::Stub) => {
            return allow_stub.then(|| {
                modules::hle_handle(key);
                stub_for(key, None, what)
            });
        }
        Some(Route::System) => {
            return match system_proc(key, what) {
                Some(a) => Some((a, Source::System(key.to_string()))),
                None => allow_stub.then(|| stub_for(key, None, what)),
            }
        }
        Some(Route::Hle(i)) => {
            if matches!(key, "d3d12_x.dll" | "d3d11_x.dll" | "xg_x.dll" | "xg.dll") {
                crate::hle::xg::set_xbox_one_mode(true);
            }
            if matches!(key, "d3d11_x.dll" | "vccorlib110.dll") {
                crate::hle::era_winrt::set_era_mode(true);
            }
            let m = &reg.modules[*i];
            let fallback = (m.name != key).then_some(m.name);
            return resolve_hle(m, key, what).or_else(|| allow_stub.then(|| stub_for(key, fallback, what)));
        }
        None => {}
    }
    // DLL shipped with the game → our loader
    if let Some(m) = modules::find_mapped_by_name(key) {
        if let Some(a) = resolve_export_of_mapped_inner(&m, what, depth, allow_stub) {
            return Some((a, Source::GameDll(key.to_string())));
        }
        return allow_stub.then(|| stub_for(key, None, what));
    }
    if let Some(path) = find_game_dll(key) {
        match crate::loader::load_game_dll(&path) {
            Ok(m) => {
                if let Some(a) = resolve_export_of_mapped_inner(&m, what, depth, allow_stub) {
                    return Some((a, Source::GameDll(key.to_string())));
                }
                return allow_stub.then(|| stub_for(key, None, what));
            }
            Err(e) => crate::xlog_error!("failed to load {}: {e}", path.display()),
        }
    }
    // Real Windows DLL
    if let Some(a) = system_proc(key, what) {
        return Some((a, Source::System(key.to_string())));
    }
    // A known console function imported from an unexpected DLL
    if let ImportName::Name { name, .. } = what {
        if let Some((m, a)) = reg.find_any(name) {
            return Some((a, Source::HleOther(m.name.to_string())));
        }
    }
    allow_stub.then(|| stub_for(key, None, what))
}

/// `UCL_TRACE_IMPORTS`: which imports get a call tracer (arguments and result of every call
/// logged). Comma-separated: `1`/`hle` – every HLE function (the default); `all` – system
/// functions too (a data export imported from a system DLL would be wrapped as well, so this
/// is for short runs); any other word – a prefix of `dll!Function` to include, `-word` one to
/// exclude (e.g. `hle,-kernelx!GetTickCount,gameinput`).
struct TraceFilter {
    hle: bool,
    all: bool,
    include: Vec<String>,
    exclude: Vec<String>,
}

fn trace_filter() -> Option<&'static TraceFilter> {
    static FILTER: std::sync::OnceLock<Option<TraceFilter>> = std::sync::OnceLock::new();
    FILTER
        .get_or_init(|| {
            let v = std::env::var("UCL_TRACE_IMPORTS").ok()?;
            let mut f = TraceFilter { hle: false, all: false, include: Vec::new(), exclude: Vec::new() };
            for w in v.split(',').map(|w| w.trim().to_ascii_lowercase()).filter(|w| !w.is_empty()) {
                match w.as_str() {
                    "1" | "hle" => f.hle = true,
                    "all" => f.all = true,
                    _ => match w.strip_prefix('-') {
                        Some(x) => f.exclude.push(x.to_string()),
                        None => f.include.push(w),
                    },
                }
            }
            if !f.all && f.include.is_empty() {
                f.hle = true;
            }
            Some(f)
        })
        .as_ref()
}

impl TraceFilter {
    fn wants(&self, key: &str, function: &str, source: &Source) -> bool {
        let full = format!("{key}!{function}").to_ascii_lowercase();
        if self.exclude.iter().any(|p| full.starts_with(p.as_str())) {
            return false;
        }
        match source {
            Source::Stub => false, // a stub logs its own calls
            Source::Hle(_) | Source::HleOther(_) if self.hle => true,
            _ => self.all || self.include.iter().any(|p| full.starts_with(p.as_str())),
        }
    }
}

fn is_memory_status_import(name: &str) -> bool {
    name.eq_ignore_ascii_case("GlobalMemoryStatusEx")
        || name.eq_ignore_ascii_case("GlobalMemoryStatus")
        || name.eq_ignore_ascii_case("K32GetProcessMemoryInfo")
        || name.eq_ignore_ascii_case("GetProcessMemoryInfo")
}

/// Resolve one static/delay import and record the outcome for the report.
pub fn resolve_import(dll: &str, what: &ImportName, importer: &str, delay: bool) -> usize {
    let key = dll_key(dll);
    let (mut addr, source) = resolve_inner(&key, what, 0);
    if matches!(source, Source::GameDll(_)) && crate::hle::bink::is_bink_dll(&key) {
        addr = crate::hle::bink::wrap(&fname(what), addr);
    } else if matches!(source, Source::System(_)) && (key == "vulkan-1.dll" || key == "winevulkan.dll") {
        addr = crate::hle::d3d12x::present::wrap_vulkan_proc(&fname(what), addr);
    }
    crate::xlog_debug!("import {importer}: {key}!{what} → {source:?}");
    if let Some(f) = trace_filter() {
        if f.wants(&key, &fname(what), &source) {
            addr = crate::hle::d3d12x::guard::make_call_tracer(addr, format!("{key}!{what}"));
        }
    }
    if let ImportName::Name { name: sym, .. } = what {
        if is_memory_status_import(sym) {
            let mut wrapped = false;
            if matches!(source, Source::System(_))
                && sym.eq_ignore_ascii_case("GlobalMemoryStatusEx")
                && addr != 0
            {
                addr = crate::hle::kernelx::wrap_global_memory_status_ex(addr);
                wrapped = true;
            }
            crate::xlog_info!(
                "memory query import: {importer} imports {key}!{sym} (delay={delay}, source={source:?}, wrapped={wrapped})"
            );
        }
    }
    RECORDS.lock().unwrap().push(ImportRecord {
        importer: importer.to_string(),
        dll: key,
        function: fname(what),
        delay,
        source,
    });
    addr
}

/// Dry-run classification used by `ucl inspect` (does not map game DLLs).
pub fn classify(dll: &str, what: &ImportName) -> Source {
    let key = dll_key(dll);
    if era_ntdll_export(&key, what, crate::hle::era_winrt::is_era_mode()).is_some() {
        return Source::HleOther(crate::hle::KERNELX.into());
    }
    let reg = registry();
    if key == "d3d11.dll" && crate::hle::d3d11x::intercept_d3d11_dll() {
        if let Some(m) = reg.module_by_name(crate::hle::D3D11X) {
            if let Some((_, s)) = resolve_hle(m, &key, what) {
                return s;
            }
            if system_proc(&key, what).is_some() {
                return Source::System(key);
            }
            return Source::Stub;
        }
    }
    match reg.route(&key) {
        Some(Route::Stub) => Source::Stub,
        Some(Route::System) => {
            if system_proc(&key, what).is_some() {
                Source::System(key)
            } else {
                Source::Stub
            }
        }
        Some(Route::Hle(i)) => resolve_hle(&reg.modules[*i], &key, what).map(|x| x.1).unwrap_or(Source::Stub),
        None => {
            if find_game_dll(&key).is_some() {
                return Source::GameDll(key);
            }
            if system_proc(&key, what).is_some() {
                return Source::System(key);
            }
            if let ImportName::Name { name, .. } = what {
                if let Some((m, _)) = reg.find_any(name) {
                    return Source::HleOther(m.name.to_string());
                }
            }
            Source::Stub
        }
    }
}

// ---------------------------------------------------------------------------------------
// Runtime LoadLibrary / GetProcAddress semantics (used by kernelx shims)
// ---------------------------------------------------------------------------------------

/// LoadLibrary as seen by the game. Returns an HMODULE-like value or None.
pub fn load_library(name: &str) -> Option<usize> {
    let key = dll_key(name);
    let reg = registry();
    if key == "d3d11.dll" && crate::hle::d3d11x::intercept_d3d11_dll() {
        return Some(modules::hle_handle(crate::hle::D3D11X));
    }
    match reg.route(&key) {
        Some(Route::Hle(i)) => {
            if matches!(key.as_str(), "d3d12_x.dll" | "d3d11_x.dll" | "xg_x.dll" | "xg.dll") {
                crate::hle::xg::set_xbox_one_mode(true);
            }
            if matches!(key.as_str(), "d3d11_x.dll" | "vccorlib110.dll") {
                crate::hle::era_winrt::set_era_mode(true);
            }
            let m = &reg.modules[*i];
            if m.aliases_are_system() && key != m.name {
                // kernel32 / kernelbase / api sets: hand out the real module; GetProcAddress
                // on it still prefers our overrides.
                if let Some(h) = system_module(name) {
                    return Some(h);
                }
            }
            return Some(modules::hle_handle(m.name));
        }
        Some(Route::Stub) => return Some(modules::hle_handle(&key)),
        Some(Route::System) => return system_module(name),
        None => {}
    }
    if let Some(m) = modules::find_mapped_by_name(&key) {
        return Some(m.base);
    }
    let candidate = crate::vfs::get()
        .and_then(|v| v.real_path_for_read(name))
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| find_game_dll(name));
    if let Some(path) = candidate {
        let under_game = crate::vfs::get().map(|v| v.is_game_path(&path)).unwrap_or(false);
        if under_game || find_game_dll(&key).is_some() {
            match crate::loader::load_game_dll(&path) {
                Ok(m) => return Some(m.base),
                Err(e) => {
                    crate::xlog_error!("LoadLibrary({name}): {e}");
                    return None;
                }
            }
        }
    }
    system_module(name)
}

/// GetProcAddress as seen by the game. Missing functions return None (no stub) so
/// that optional-API probing works.
pub fn get_proc_address(h: usize, what: &ImportName) -> Option<usize> {
    let mut res = get_proc_address_inner(h, what, crate::hle::era_winrt::is_era_mode());
    if let ImportName::Name { name: sym, .. } = what {
        if is_memory_status_import(sym) {
            if let Some(addr) = res {
                if sym.eq_ignore_ascii_case("GlobalMemoryStatusEx")
                    && modules::find_mapped_by_base(h).is_none()
                    && addr != 0
                {
                    res = Some(crate::hle::kernelx::wrap_global_memory_status_ex(addr));
                }
            }
            log_memory_status_get_proc_address(h, sym, res.is_some());
        }
    }
    res
}

#[inline(never)]
fn log_memory_status_get_proc_address(h: usize, sym: &str, found: bool) {
    use std::sync::atomic::{AtomicU64, Ordering};
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;

    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) >= 32 {
        return;
    }
    let target = if let Some(name) = modules::hle_name_by_handle(h) {
        name
    } else if let Some(m) = modules::find_mapped_by_base(h) {
        m.name.clone()
    } else {
        let mut buf = [0u16; 260];
        let n = unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW(h as _, buf.as_mut_ptr(), 260) };
        if n > 0 {
            dll_key(&String::from_utf16_lossy(&buf[..n as usize]))
        } else {
            format!("{h:#x}")
        }
    };
    let mut frames = [std::ptr::null_mut::<std::ffi::c_void>(); 4];
    let n = unsafe { RtlCaptureStackBackTrace(2, frames.len() as u32, frames.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    let caller = if n == 0 {
        "unknown".to_string()
    } else {
        frames[..n]
            .iter()
            .map(|&f| modules::describe_address(f as usize))
            .collect::<Vec<_>>()
            .join(" < ")
    };
    crate::xlog_info!(
        "memory query GetProcAddress: {target}!{sym} -> {} (from {caller})",
        if found { "resolved" } else { "NULL" },
    );
}

fn get_proc_address_inner(h: usize, what: &ImportName, era: bool) -> Option<usize> {
    let reg = registry();
    if let Some(name) = modules::hle_name_by_handle(h) {
        let r = match reg.module_by_name(&name).or_else(|| reg.hle_for(&name)) {
            Some(m) => resolve_hle_for_mode(m, &name, what, era).map(|x| x.0),
            None => None,
        };
        if r.is_none() {
            crate::xlog_warn!("GetProcAddress({name}, {what}) → NULL (not implemented)");
        }
        return r;
    }
    if let Some(m) = modules::find_mapped_by_base(h) {
        let mut addr = resolve_export_of_mapped(&m, what, 0)?;
        let key = dll_key(&m.name);
        if crate::hle::bink::is_bink_dll(&key) {
            addr = crate::hle::bink::wrap(&fname(what), addr);
        }
        return Some(addr);
    }
    // A real module: kernel-family modules prefer our overrides.
    let mut buf = [0u16; 260];
    let n = unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW(h as _, buf.as_mut_ptr(), 260) };
    if n > 0 {
        let full = String::from_utf16_lossy(&buf[..n as usize]);
        let key = dll_key(&full);
        if let Some(addr) = era_ntdll_export(&key, what, era) {
            return Some(addr);
        }
        if let Some(m) = reg.hle_for(&key) {
            if let ImportName::Name { name, .. } = what {
                if let Some(a) = guest_export(m, &key, name, era) {
                    return Some(a);
                }
            }
        }
        if key == "vulkan-1.dll" || key == "winevulkan.dll" {
            if let ImportName::Name { name, .. } = what {
                if let Some(real) = system_proc_in(h, what) {
                    return Some(crate::hle::d3d12x::present::wrap_vulkan_proc(name, real));
                }
            }
        }
    }
    system_proc_in(h, what)
}

#[cfg(all(test, feature = "t-core-host"))]
#[test]
fn era_video_factory_does_not_override_desktop_or_other_modules() {
    let key = crate::hle::MFPLAT;
    let module = registry().hle_for(key).unwrap();
    let name = "MFCreateNV12ToRGB32ConverterX";
    let entry = ImportName::Name { hint: 0, name: name.into() };
    let addr = crate::hle::mfplat::MFCreateNV12ToRGB32ConverterX as usize;
    assert_eq!(resolve_hle_for_mode(module, key, &entry, true), Some((addr, Source::Hle(key.into()))));
    assert_eq!(guest_export(module, key, name, false), None);
    assert_eq!(guest_export(module, "other.dll", name, true), None);
    assert!(registry().find_any(name).is_none());
}

#[cfg(all(test, feature = "t-core-host"))]
#[test]
fn era_endpoint_refresh_only_resolves_on_guest_mmdevapi() {
    let key = crate::hle::MMDEVAPI;
    let module = registry().hle_for(key).unwrap();
    let name = "RefreshWasapiDeviceList";
    let entry = ImportName::Name { hint: 0, name: name.into() };
    let refresh: extern "system" fn() = crate::hle::wasapi::refresh_wasapi_device_list;
    assert_eq!(resolve_hle_for_mode(module, key, &entry, true), Some((refresh as usize, Source::Hle(key.into()))));
    assert_eq!(guest_export(module, key, name, false), None);
    assert_eq!(guest_export(module, "other.dll", name, true), None);
    assert_eq!(guest_export(module, key, &name.to_ascii_lowercase(), true), None);
    assert!(registry().find_any(name).is_none());
    let guest = modules::hle_handle(key);
    assert_eq!(get_proc_address_inner(guest, &entry, true), Some(refresh as usize));
    assert_eq!(get_proc_address_inner(guest, &entry, false), system_proc(key, &entry));
}

#[cfg(all(test, feature = "t-core-host"))]
#[test]
fn era_ntdll_overrides_are_scoped_to_named_guest_exports() {
    let ntdll = system_module("ntdll.dll").unwrap();
    let kernel = system_module("kernel32.dll").unwrap();
    let name = |s: &str| ImportName::Name { hint: 0, name: s.into() };
    for (symbol, addr) in [
        ("NtEnable32BitProcess", crate::hle::kernelx::era32::NtEnable32BitProcess as usize),
        ("NtMapUserPhysicalPages", crate::hle::kernelx::era32::NtMapUserPhysicalPages as usize),
        ("NtSetInformationProcess", crate::hle::kernelx::process::NtSetInformationProcess as usize),
        ("NtSetInformationThread", crate::hle::kernelx::process::NtSetInformationThread as usize),
        ("NtQueryInformationThread", crate::hle::kernelx::process::NtQueryInformationThread as usize),
    ] {
        let entry = name(symbol);
        assert_eq!(era_ntdll_export("ntdll.dll", &entry, true), Some(addr));
        assert_eq!(get_proc_address_inner(ntdll, &entry, true), Some(addr));
        assert_eq!(get_proc_address_inner(ntdll, &entry, false), system_proc_in(ntdll, &entry));
        assert_eq!(get_proc_address_inner(kernel, &entry, true), system_proc_in(kernel, &entry));
        let lower = name(&symbol.to_ascii_lowercase());
        assert_eq!(get_proc_address_inner(ntdll, &lower, true), system_proc_in(ntdll, &lower));
    }
    for other in [name("NtQuerySystemTime"), ImportName::Ordinal(1)] {
        assert_eq!(get_proc_address_inner(ntdll, &other, true), system_proc_in(ntdll, &other));
    }
}


#[cfg(all(test, feature = "t-core-host"))]
#[test]
fn era_single_wait_is_isolated_from_native_and_other_modules() {
    let key = crate::hle::KERNELX;
    let module = registry().hle_for(key).unwrap();
    let name = "WaitForSingleObject";
    let entry = ImportName::Name { hint: 0, name: name.into() };
    let addr = crate::hle::kernelx::process::WaitForSingleObject as usize;
    assert_eq!(resolve_hle_for_mode(module, key, &entry, true), Some((addr, Source::Hle(key.into()))));
    assert_eq!(get_proc_address_inner(modules::hle_handle(key), &entry, true), Some(addr));
    assert_ne!(guest_export(module, key, name, false), Some(addr));
    assert_ne!(guest_export(module, "other.dll", name, true), Some(addr));
}

#[cfg(test)]
mod tests;

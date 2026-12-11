//! `UCL_AFTERMATH=1`: NVIDIA Nsight Aftermath GPU crash dumps, for diagnostic runs on the PC.
//!
//! The SDK's library (`GFSDK_Aftermath_Lib.x64.dll`; never part of the repository) is loaded at
//! run time from `UCL_AFTERMATH_DLL`, else by its plain name (the normal DLL search). Crash dumps
//! are enabled before the process's first D3D12 device (`agility::create_device`, next to DRED)
//! and the title's device is initialised for them (`real::init`). On a device removal, a crash or
//! an ending with an error the report waits for the dump (`wait_for_dump`: `GRACE` while none has
//! started, else up to `WAIT`) and for its decoding (`DECODE_WAIT`), never longer and never
//! decoding itself: only the dump's own thread decodes. The dump (`.nv-gpudmp`), its JSON decoding
//! (`.nv-gpudmp.json`) and the shaders' debug information (`.nvdbg`) go to `UCL_AFTERMATH_DIR`,
//! else next to ucl.log.
//!
//! Feature flags (`flags_for`): `1` = markers, resource tracking and shader error reporting;
//! the driver tracks resources on its own: UCL never calls `DX12_UpdateResourceInfo`, because
//! from UCL's resource-creation and `SetName` hooks (inside D3D12Core, under its lock) it took
//! nvapi's lock in the opposite order to the driver's threads and the title stood still
//! (drvfault-a, 2026-12-07);
//! `full` adds shader debug information (more shader compile time, and the library keeps every
//! shader's debug information in process memory until a crash: RAM figures of such a run are not
//! comparable) and the driver's call-stack markers for every draw, dispatch and copy (very high CPU
//! cost while recording; R495+ drivers honour it, and on R495–R530 the markers too, only while the
//! Aftermath monitor runs); `UCL_AFTERMATH_FLAGS=<hex>` sets them exactly. With `UCL_DRED_EI=1`
//! too, each noted ExecuteIndirect gets a marker with its list serial (`ei_marker`).
//!
//! A missing library or a failing call logs one warning and UCL goes on unchanged. Off (unset):
//! nothing is loaded, every entry point returns after one cached check.

use std::collections::HashMap;
use std::ffi::{c_void, OsString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

pub(crate) mod ffi;

/// How long a report waits for the driver's dump once it has started.
pub const WAIT: Duration = Duration::from_secs(10);

/// How long a removal report waits for a dump to start (the SDK's sample waits 3 s): a removal
/// the driver made from user mode may have none.
pub const GRACE: Duration = Duration::from_secs(3);

/// How long a report waits for the dump's thread to decode it (the report's other threads give
/// up after 60 s; the raw dump is on disk either way).
pub const DECODE_WAIT: Duration = Duration::from_secs(20);

/// The default library name (found by the normal DLL search).
pub const DLL: &str = "GFSDK_Aftermath_Lib.x64.dll";

/// `UCL_AFTERMATH=1` (no shader debug information: its in-process cache would change the RAM
/// the removals under study run short of)
pub const DEFAULT_FLAGS: u32 = ffi::MARKERS | ffi::RESOURCE_TRACKING | ffi::SHADER_ERROR_REPORTING;

/// The device's feature flags for `UCL_AFTERMATH` = `raw` and `UCL_AFTERMATH_FLAGS` = `exact`;
/// `None`: off.
pub(crate) fn flags_for(raw: Option<&str>, exact: Option<&str>) -> Option<u32> {
    let base = match raw.map(str::trim)? {
        "" | "0" | "off" | "false" => return None,
        "full" => DEFAULT_FLAGS | ffi::SHADER_DEBUG_INFO | ffi::CALL_STACKS,
        _ => DEFAULT_FLAGS,
    };
    let exact = exact.map(str::trim).and_then(|e| u32::from_str_radix(e.trim_start_matches("0x"), 16).ok());
    Some(exact.unwrap_or(base))
}

fn flags() -> Option<u32> {
    static FLAGS: OnceLock<Option<u32>> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        let var = |n| std::env::var(n).ok();
        flags_for(var("UCL_AFTERMATH").as_deref(), var("UCL_AFTERMATH_FLAGS").as_deref())
    })
}

/// `UCL_AFTERMATH` is on.
pub fn on() -> bool {
    flags().is_some()
}

/// The library's entry points UCL calls.
pub(crate) struct Api {
    pub(crate) path: String,
    pub(crate) enable: ffi::EnableGpuCrashDumps,
    /// (tests turn the dumps off again; a run keeps them to its end)
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) disable: ffi::DisableGpuCrashDumps,
    pub(crate) status: ffi::GetCrashDumpStatus,
    pub(crate) dx12_initialize: ffi::Dx12Initialize,
    create_context: ffi::Dx12CreateContextHandle,
    release_context: ffi::ReleaseContextHandle,
    set_marker: ffi::SetEventMarker,
    debug_info_id: ffi::GetShaderDebugInfoIdentifier,
    create_decoder: ffi::CreateDecoder,
    destroy_decoder: ffi::DestroyDecoder,
    generate_json: ffi::GenerateJson,
    get_json: ffi::GetJson,
}

#[cfg(test)]
thread_local! {
    /// Tests: `load` calls on this thread.
    pub(crate) static LOADS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Load the library at `dll` and find every entry point.
pub(crate) fn load(dll: &std::ffi::OsStr) -> Result<Api, String> {
    use windows_sys::Win32::Foundation::{FreeLibrary, GetLastError};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    #[cfg(test)]
    LOADS.with(|n| n.set(n.get() + 1));
    let path = dll.to_string_lossy().into_owned();
    let wide = crate::util::wide(&path);
    // SAFETY: `wide` is a NUL-terminated UTF-16 path.
    let h = unsafe { LoadLibraryW(wide.as_ptr()) };
    if h.is_null() {
        return Err(format!("cannot load {path} (error {})", unsafe { GetLastError() }));
    }
    macro_rules! entry {
        ($name:literal) => {
            // SAFETY: `h` is a loaded module, the name NUL-terminated; the type is UCL's
            // declaration of that export (`ffi`).
            match unsafe { GetProcAddress(h, concat!($name, "\0").as_ptr()) } {
                Some(f) => unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, _>(f) },
                None => {
                    unsafe { FreeLibrary(h) };
                    return Err(format!("{path} has no {}", $name));
                }
            }
        };
    }
    Ok(Api {
        enable: entry!("GFSDK_Aftermath_EnableGpuCrashDumps"),
        disable: entry!("GFSDK_Aftermath_DisableGpuCrashDumps"),
        status: entry!("GFSDK_Aftermath_GetCrashDumpStatus"),
        dx12_initialize: entry!("GFSDK_Aftermath_DX12_Initialize"),
        create_context: entry!("GFSDK_Aftermath_DX12_CreateContextHandle"),
        release_context: entry!("GFSDK_Aftermath_ReleaseContextHandle"),
        set_marker: entry!("GFSDK_Aftermath_SetEventMarker"),
        debug_info_id: entry!("GFSDK_Aftermath_GetShaderDebugInfoIdentifier"),
        create_decoder: entry!("GFSDK_Aftermath_GpuCrashDump_CreateDecoder"),
        destroy_decoder: entry!("GFSDK_Aftermath_GpuCrashDump_DestroyDecoder"),
        generate_json: entry!("GFSDK_Aftermath_GpuCrashDump_GenerateJSON"),
        get_json: entry!("GFSDK_Aftermath_GpuCrashDump_GetJSON"),
        path,
    })
}

/// The library for `flags` (`None`: off, nothing loaded) from `dll` (`None`: `DLL`).
pub(crate) fn loader(flags: Option<u32>, dll: Option<OsString>) -> Option<Result<Api, String>> {
    flags?;
    Some(load(&dll.unwrap_or_else(|| DLL.into())))
}

/// The process's library: loaded on first use while the switch is on; `None` when off or not
/// loadable (warned once).
fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    if !on() {
        return None;
    }
    API.get_or_init(|| match loader(flags(), std::env::var_os("UCL_AFTERMATH_DLL"))? {
        Ok(api) => Some(api),
        Err(e) => {
            crate::xlog_warn!("Aftermath: {e} – UCL goes on without GPU crash dumps");
            None
        }
    })
    .as_ref()
}

/// Where the dumps go: `UCL_AFTERMATH_DIR`, else the log's folder, else the working folder.
fn dir() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        std::env::var_os("UCL_AFTERMATH_DIR")
            .filter(|d| !d.is_empty())
            .map(PathBuf::from)
            .or_else(|| crate::log::dir().map(Path::to_path_buf))
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
    })
}

/// `EnableGpuCrashDumps` succeeded.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// `DX12_Initialize` succeeded for the title's device.
static INITIALISED: AtomicBool = AtomicBool::new(false);
/// Dumps written so far (their file names count with it).
static DUMPS: AtomicU32 = AtomicU32::new(0);
/// Dumps not decoded yet: their file and bytes.
static PENDING: Mutex<Vec<(PathBuf, Vec<u8>)>> = Mutex::new(Vec::new());
/// Dumps written whose decoding has not ended (decoded or failed): what a report waits for
/// without taking a lock.
static UNDECODED: AtomicU32 = AtomicU32::new(0);
/// Files written: dumps, JSON decodings.
static WRITTEN: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
/// Shader debug information the driver handed over (for the decoder's lookups).
static DEBUG_INFO: Mutex<Option<HashMap<ffi::DebugInfoId, Vec<u8>>>> = Mutex::new(None);
/// One decoding at a time (only the dumps' own threads decode).
static DECODING: Mutex<()> = Mutex::new(());

thread_local! {
    /// This thread decodes dumps: a crash in the decoder does not wait for itself.
    static DECODER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// "<UCL version> <commit>", for the dump's description (C string).
static VERSION_TEXT: OnceLock<Vec<u8>> = OnceLock::new();
static DIR_TEXT: OnceLock<Vec<u8>> = OnceLock::new();

/// The commit of this build: `COMMIT.txt` next to ucl.exe (`ucl-release.sh` writes it).
fn build_commit() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|exe| std::fs::read_to_string(exe.with_file_name("COMMIT.txt")).ok())
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .unwrap_or_else(|| "commit unknown".into())
}

fn c_text(s: String) -> Vec<u8> {
    let mut b: Vec<u8> = s.into_bytes().into_iter().filter(|&c| c != 0).collect();
    b.push(0);
    b
}

/// The dump features for the device's `flags`: shader debug information, when it is made at
/// all, handed over only for a crash (deferred), not at every shader compile.
pub(crate) fn dump_features(flags: u32) -> u32 {
    if flags & ffi::SHADER_DEBUG_INFO != 0 { ffi::DEFER_DEBUG_INFO } else { 0 }
}

/// Enable GPU crash dumps with `api` and the dump `features`, UCL's callbacks.
pub(crate) fn enable_with(api: &Api, features: u32) -> Result<(), u32> {
    // SAFETY: the callbacks match the library's declarations and live for the process.
    let r = unsafe {
        (api.enable)(ffi::VERSION, ffi::WATCH_DX, features, Some(on_dump), Some(on_debug_info), Some(on_description), None, std::ptr::null_mut())
    };
    if ffi::succeeded(r) { Ok(()) } else { Err(r) }
}

/// Before the process's first D3D12 device: crash dumps on (once; nothing when off).
pub fn enable_once() {
    if !on() {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let Some(api) = api() else { return };
        VERSION_TEXT.get_or_init(|| c_text(format!("{} {}", env!("CARGO_PKG_VERSION"), build_commit())));
        DIR_TEXT.get_or_init(|| c_text(format!("ucl.log and dumps: {}", dir().display())));
        let _ = std::fs::create_dir_all(dir());
        let flags = flags().unwrap_or(DEFAULT_FLAGS);
        match enable_with(api, dump_features(flags)) {
            Ok(()) => {
                ENABLED.store(true, Ordering::Release);
                crate::xlog_info!("Aftermath: GPU crash dumps on ({}), into {}", api.path, dir().display());
                if flags & ffi::SHADER_DEBUG_INFO != 0 {
                    crate::xlog_info!("Aftermath: shader debug info on: every shader's is kept in process memory until a crash and compiles take longer – RAM and timing are not comparable with runs without it");
                }
                // (the SDK names the PIX capture layer as a conflict, not DRED: UCL_DRED stays as set)
                if crate::hle::d3d12x::dred::on() {
                    crate::xlog_info!("Aftermath: UCL_DRED is on too; both are kept (the SDK names only a PIX capture as a conflict)");
                }
            }
            Err(r) => crate::xlog_warn!("Aftermath: EnableGpuCrashDumps failed: {} – UCL goes on without GPU crash dumps", ffi::result_text(r)),
        }
    });
}

/// `DX12_Initialize(flags)` on `device` (an `ID3D12Device`).
pub(crate) fn initialize_with(api: &Api, flags: u32, device: *mut c_void) -> Result<(), u32> {
    // SAFETY: `device` is a live ID3D12Device.
    let r = unsafe { (api.dx12_initialize)(ffi::VERSION, flags, device) };
    if ffi::succeeded(r) { Ok(()) } else { Err(r) }
}

/// What `flags` turn on, for the log.
pub(crate) fn flag_names(flags: u32) -> String {
    let names = [
        (ffi::MARKERS, "markers"),
        (ffi::RESOURCE_TRACKING, "resource tracking"),
        (ffi::SHADER_DEBUG_INFO, "shader debug info"),
        (ffi::SHADER_ERROR_REPORTING, "shader error reporting"),
        (ffi::CALL_STACKS, "call stacks"),
    ];
    let on: Vec<&str> = names.iter().filter(|(f, _)| flags & f != 0).map(|(_, n)| *n).collect();
    if on.is_empty() { "minimum".into() } else { on.join(", ") }
}

/// Right after the title's device is created (before its first list or resource): Aftermath's
/// features for it. Aftermath serves one device, the first one initialised.
pub fn initialize_device(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) {
    if !on() {
        return;
    }
    let Some(api) = api() else { return };
    initialize_on(api, flags().unwrap_or(DEFAULT_FLAGS), windows::core::Interface::as_raw(device));
}

/// `initialize_with`, remembered and logged: whether markers can be given.
/// A failure (another vendor's device, an old driver) warns and leaves everything else as it is.
pub(crate) fn initialize_on(api: &Api, flags: u32, device: *mut c_void) -> bool {
    match initialize_with(api, flags, device) {
        Ok(()) => {
            INITIALISED.store(true, Ordering::Release);
            crate::xlog_info!("Aftermath: the title's device is initialised ({flags:#x}: {})", flag_names(flags));
            true
        }
        Err(r) => {
            crate::xlog_warn!(
                "Aftermath: DX12_Initialize failed: {} – {}",
                ffi::result_text(r),
                if ENABLED.load(Ordering::Acquire) { "dumps without markers or shader debug info" } else { "no GPU crash dumps" }
            );
            false
        }
    }
}

/// list → its Aftermath context
static CONTEXTS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// Before an `ExecuteIndirect` on `list` (recording): a marker with `text()`.
pub unsafe fn ei_marker(list: *mut c_void, text: impl FnOnce() -> String) {
    if !on() || list.is_null() || !INITIALISED.load(Ordering::Acquire) || flags().unwrap_or(0) & ffi::MARKERS == 0 {
        return;
    }
    let Some(api) = api() else { return };
    let context = {
        let mut g = CONTEXTS.lock().unwrap();
        let map = g.get_or_insert_with(HashMap::new);
        match map.get(&(list as usize)) {
            Some(&c) => c,
            None => {
                let mut c: ffi::ContextHandle = std::ptr::null_mut();
                // (the list records now, as the call requires)
                let r = (api.create_context)(list, &mut c);
                if !ffi::succeeded(r) || c.is_null() {
                    static TOLD: Once = Once::new();
                    TOLD.call_once(|| crate::xlog_warn!("Aftermath: no marker context for a list: {}", ffi::result_text(r)));
                    return;
                }
                map.insert(list as usize, c as usize);
                c as usize
            }
        }
    };
    let t = c_text(text());
    // (a sized marker: the library keeps a copy, at most 1 KiB)
    (api.set_marker)(context as ffi::ContextHandle, t.as_ptr().cast(), t.len().min(1024) as u32);
}

/// A list was released: its context goes with it (its address may be another list's next).
pub fn forget_list(list: *mut c_void) {
    if !on() {
        return;
    }
    let Some(c) = CONTEXTS.lock().unwrap().as_mut().and_then(|m| m.remove(&(list as usize))) else { return };
    if let Some(api) = api() {
        // SAFETY: `c` came from `create_context` and is released once.
        unsafe { (api.release_context)(c as ffi::ContextHandle) };
    }
}

fn status(api: &Api) -> u32 {
    let mut s = ffi::STATUS_UNKNOWN;
    // SAFETY: `s` is a valid out-pointer.
    let r = unsafe { (api.status)(&mut s) };
    if ffi::succeeded(r) { s } else { ffi::STATUS_UNKNOWN }
}

/// Poll `status` every `step` until the dump is finished or failed: at most `wait`, and at most
/// `grace` while none has started (`not started`/`unknown` and `dumps()` = 0). The last status.
pub(crate) fn wait_status(mut status: impl FnMut() -> u32, dumps: impl Fn() -> u32, grace: Duration, wait: Duration, step: Duration) -> u32 {
    let started = Instant::now();
    loop {
        let s = status();
        let none = matches!(s, ffi::STATUS_NOT_STARTED | ffi::STATUS_UNKNOWN) && dumps() == 0;
        let limit = if none { grace } else { wait };
        if s == ffi::STATUS_FINISHED || s == ffi::STATUS_FAILED || started.elapsed() >= limit {
            return s;
        }
        std::thread::sleep(step);
    }
}

/// Wait every `step` until `undecoded()` is 0, at most `limit`; whether it is.
pub(crate) fn wait_decoded(undecoded: impl Fn() -> u32, limit: Duration, step: Duration) -> bool {
    let started = Instant::now();
    loop {
        if undecoded() == 0 {
            return true;
        }
        if started.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(step);
    }
}

/// A report (`why`): wait for Aftermath's dump and for its thread to decode it, then log the
/// status and the files. Bounded (`GRACE`, `WAIT`, `DECODE_WAIT`), takes no lock that a crashed
/// or stuck thread may hold, and never decodes itself: it is also called from the crash filter and
/// at the process's end (where the loader lock may be held). `removed`: the device was removed,
/// so a dump may still start; otherwise (a crash, an ending) it returns at once when none has.
pub fn wait_for_dump(why: &str, removed: bool) {
    if !on() || !ENABLED.load(Ordering::Acquire) {
        return;
    }
    let Some(api) = api() else { return };
    let started = Instant::now();
    let dumps = || DUMPS.load(Ordering::Acquire);
    let s = status(api);
    if !removed && matches!(s, ffi::STATUS_NOT_STARTED | ffi::STATUS_UNKNOWN) && dumps() == 0 {
        crate::xlog_info!("Aftermath at {why}: no GPU crash dump ({})", ffi::status_text(s));
        return;
    }
    let s = wait_status(|| status(api), dumps, if removed { GRACE } else { Duration::ZERO }, WAIT, Duration::from_millis(50));
    // (the decoder's own crash: it would wait for itself)
    let decoded = DECODER.with(|d| d.get()) || wait_decoded(|| UNDECODED.load(Ordering::Acquire), DECODE_WAIT, Duration::from_millis(50));
    let files = match WRITTEN.try_lock() {
        Ok(w) => w.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "),
        Err(_) => "busy".into(),
    };
    crate::xlog_error!(
        "Aftermath at {why}: dump {} after {} ms{}; files: [{files}]",
        ffi::status_text(s),
        started.elapsed().as_millis(),
        if decoded { "" } else { " (decoding not done: decode the .nv-gpudmp offline)" },
    );
    crate::log::flush();
}

/// Decode every dump not decoded yet into `<dump>.json`.
fn decode_pending(api: &Api) {
    let _one = DECODING.lock().unwrap_or_else(|e| e.into_inner());
    let pending = std::mem::take(&mut *PENDING.lock().unwrap());
    // (the dumps taken are counted done whichever way this ends, also by a panic in it)
    struct Left(u32);
    impl Drop for Left {
        fn drop(&mut self) {
            UNDECODED.fetch_sub(self.0, Ordering::AcqRel);
        }
    }
    let mut left = Left(pending.len() as u32);
    for (path, bytes) in pending {
        let mut json = path.clone().into_os_string();
        json.push(".json");
        let json = PathBuf::from(json);
        match decode(api, &bytes).and_then(|text| std::fs::write(&json, text).map_err(|e| e.to_string())) {
            Ok(()) => {
                crate::xlog_error!("Aftermath: decoded into {}", json.display());
                WRITTEN.lock().unwrap().push(json);
            }
            Err(e) => crate::xlog_warn!("Aftermath: {} not decoded: {e}", path.display()),
        }
        left.0 -= 1;
        UNDECODED.fetch_sub(1, Ordering::AcqRel);
    }
}

/// `dump` as JSON with all information the decoder has (shader lines from the debug
/// information the driver handed over).
pub(crate) fn decode(api: &Api, dump: &[u8]) -> Result<Vec<u8>, String> {
    let mut decoder: ffi::DecoderHandle = std::ptr::null_mut();
    // SAFETY: `dump` is readable for its length; `decoder` a valid out-pointer.
    let r = unsafe { (api.create_decoder)(ffi::VERSION, dump.as_ptr().cast(), dump.len() as u32, &mut decoder) };
    if !ffi::succeeded(r) || decoder.is_null() {
        return Err(format!("CreateDecoder: {}", ffi::result_text(r)));
    }
    let out = (|| {
        let mut size = 0u32;
        // SAFETY: `decoder` is live; the lookup matches its declaration.
        let r = unsafe { (api.generate_json)(decoder, ffi::DECODE_ALL, ffi::FORMAT_UTF8, Some(find_debug_info), None, None, std::ptr::null_mut(), &mut size) };
        if !ffi::succeeded(r) || r == ffi::NOT_AVAILABLE {
            return Err(format!("GenerateJSON: {}", ffi::result_text(r)));
        }
        let mut text = vec![0u8; size as usize];
        // SAFETY: `text` has `size` bytes.
        let r = unsafe { (api.get_json)(decoder, size, text.as_mut_ptr()) };
        if !ffi::succeeded(r) {
            return Err(format!("GetJSON: {}", ffi::result_text(r)));
        }
        while text.last() == Some(&0) {
            text.pop();
        }
        Ok(text)
    })();
    // SAFETY: created above, destroyed once.
    unsafe { (api.destroy_decoder)(decoder) };
    out
}

/// The decoder asks for a shader's debug information.
unsafe extern "C" fn find_debug_info(id: *const ffi::DebugInfoId, set: ffi::SetData, _user: *mut c_void) {
    if id.is_null() {
        return;
    }
    if let Some(info) = DEBUG_INFO.lock().unwrap().as_ref().and_then(|m| m.get(&*id)) {
        set(info.as_ptr().cast(), info.len() as u32);
    }
}

/// The driver's thread: a GPU crash dump. Written at once; decoded off this thread.
unsafe extern "C" fn on_dump(dump: *const c_void, size: u32, _user: *mut c_void) {
    if dump.is_null() || size == 0 {
        return;
    }
    let bytes = std::slice::from_raw_parts(dump as *const u8, size as usize).to_vec();
    let n = DUMPS.fetch_add(1, Ordering::AcqRel);
    let path = dir().join(format!("ucl-{}-{n}.nv-gpudmp", std::process::id()));
    match std::fs::write(&path, &bytes) {
        Ok(()) => {
            crate::xlog_error!("Aftermath: GPU crash dump {} ({size} B)", path.display());
            WRITTEN.lock().unwrap().push(path.clone());
        }
        Err(e) => crate::xlog_warn!("Aftermath: GPU crash dump ({size} B) not written to {}: {e}", path.display()),
    }
    UNDECODED.fetch_add(1, Ordering::AcqRel);
    PENDING.lock().unwrap().push((path, bytes));
    crate::log::flush();
    // decoded once the driver is done (its debug information in), on a thread of its own: reports
    // only wait for it, bounded
    let spawned = std::thread::Builder::new().name("ucl aftermath decode".into()).spawn(|| {
        DECODER.with(|d| d.set(true));
        let Some(api) = api() else { return };
        let started = Instant::now();
        while !matches!(status(api), ffi::STATUS_FINISHED | ffi::STATUS_FAILED) && started.elapsed() < WAIT {
            std::thread::sleep(Duration::from_millis(50));
        }
        decode_pending(api);
    });
    if let Err(e) = spawned {
        crate::xlog_warn!("Aftermath: no thread to decode the dump ({e}): decode the .nv-gpudmp offline");
        if let Ok(mut p) = PENDING.lock() {
            UNDECODED.fetch_sub(p.len() as u32, Ordering::AcqRel);
            p.clear();
        }
    }
}

/// The driver's thread: one shader's debug information (only for a crash: deferred).
unsafe extern "C" fn on_debug_info(info: *const c_void, size: u32, _user: *mut c_void) {
    if info.is_null() || size == 0 {
        return;
    }
    let bytes = std::slice::from_raw_parts(info as *const u8, size as usize).to_vec();
    let mut id = ffi::DebugInfoId::default();
    let named = api().is_some_and(|api| ffi::succeeded((api.debug_info_id)(ffi::VERSION, info, size, &mut id)));
    let name = if named {
        format!("shader-{:016x}-{:016x}.nvdbg", id.id[0], id.id[1])
    } else {
        format!("shader-unnamed-{}-{size}.nvdbg", std::process::id())
    };
    if let Err(e) = std::fs::write(dir().join(&name), &bytes) {
        crate::xlog_warn!("Aftermath: shader debug info {name} not written: {e}");
    }
    if named {
        DEBUG_INFO.lock().unwrap().get_or_insert_with(HashMap::new).insert(id, bytes);
    }
}

/// The driver's thread, before the dump: what wrote it.
unsafe extern "C" fn on_description(add: ffi::AddDescription, _user: *mut c_void) {
    add(ffi::KEY_APPLICATION, b"ucl\0".as_ptr());
    if let Some(v) = VERSION_TEXT.get() {
        add(ffi::KEY_VERSION, v.as_ptr());
    }
    if let Some(d) = DIR_TEXT.get() {
        add(ffi::KEY_USER, d.as_ptr());
    }
}

#[cfg(test)]
mod tests;

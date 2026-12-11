//! UCL's own declarations of the few Nsight Aftermath calls it makes (ABI of SDK 2026.3, API
//! version 2.27). Only what `aftermath` uses; the SDK's files stay outside the repository.

use std::ffi::c_void;

/// The API version the library checks each versioned call against.
pub const VERSION: u32 = 0x21B;

/// Results: success is anything without the failure prefix in the top 12 bits.
pub const SUCCESS: u32 = 0x1;
pub const NOT_AVAILABLE: u32 = 0x2;
pub const FAIL: u32 = 0xBAD0_0000;

/// `EnableGpuCrashDumps`: watch D3D devices; hand shader debug info over only for a crash.
pub const WATCH_DX: u32 = 0x1;
pub const DEFER_DEBUG_INFO: u32 = 0x1;

/// `DX12_Initialize` feature flags.
pub const MARKERS: u32 = 0x1;
pub const RESOURCE_TRACKING: u32 = 0x2;
pub const SHADER_DEBUG_INFO: u32 = 0x8;
pub const SHADER_ERROR_REPORTING: u32 = 0x10;
pub const CALL_STACKS: u32 = 0x4000_0000;

/// Crash dump description keys.
pub const KEY_APPLICATION: u32 = 0x1;
pub const KEY_VERSION: u32 = 0x2;
pub const KEY_USER: u32 = 0x1_0000;

/// `GetCrashDumpStatus` values.
pub const STATUS_NOT_STARTED: u32 = 0;
pub const STATUS_COLLECTING: u32 = 1;
pub const STATUS_FAILED: u32 = 2;
pub const STATUS_CALLBACK: u32 = 3;
pub const STATUS_FINISHED: u32 = 4;
pub const STATUS_UNKNOWN: u32 = 5;

/// JSON decoding: every kind of information; UTF-8, not condensed.
pub const DECODE_ALL: u32 = 0x3FFF;
pub const FORMAT_UTF8: u32 = 0x2;

/// Identifies one shader's debug information (`.nvdbg`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DebugInfoId {
    pub id: [u64; 2],
}

/// Opaque handles: pointers to the library's objects.
pub type ContextHandle = *mut c_void;
pub type DecoderHandle = *mut c_void;

pub type AddDescription = unsafe extern "C" fn(key: u32, value: *const u8);
pub type DumpCallback = unsafe extern "C" fn(dump: *const c_void, size: u32, user: *mut c_void);
pub type DebugInfoCallback = unsafe extern "C" fn(info: *const c_void, size: u32, user: *mut c_void);
pub type DescriptionCallback = unsafe extern "C" fn(add: AddDescription, user: *mut c_void);
/// (not used: UCL's markers carry their text)
pub type ResolveMarkerCallback = unsafe extern "C" fn(*const c_void, u32, *mut c_void, *const c_void);
pub type SetData = unsafe extern "C" fn(data: *const c_void, size: u32);
pub type DebugInfoLookup = unsafe extern "C" fn(id: *const DebugInfoId, set: SetData, user: *mut c_void);
/// (shader binaries and source debug data: UCL passes none)
pub type OtherLookup = unsafe extern "C" fn(*const c_void, SetData, *mut c_void);

pub type EnableGpuCrashDumps = unsafe extern "C" fn(
    version: u32,
    watched: u32,
    flags: u32,
    dump: Option<DumpCallback>,
    debug_info: Option<DebugInfoCallback>,
    description: Option<DescriptionCallback>,
    resolve_marker: Option<ResolveMarkerCallback>,
    user: *mut c_void,
) -> u32;
pub type DisableGpuCrashDumps = unsafe extern "C" fn() -> u32;
pub type GetCrashDumpStatus = unsafe extern "C" fn(status: *mut u32) -> u32;
pub type Dx12Initialize = unsafe extern "C" fn(version: u32, flags: u32, device: *mut c_void) -> u32;
pub type Dx12CreateContextHandle = unsafe extern "C" fn(list: *mut c_void, out: *mut ContextHandle) -> u32;
pub type ReleaseContextHandle = unsafe extern "C" fn(handle: ContextHandle) -> u32;
pub type SetEventMarker = unsafe extern "C" fn(handle: ContextHandle, data: *const c_void, size: u32) -> u32;
pub type GetShaderDebugInfoIdentifier = unsafe extern "C" fn(version: u32, info: *const c_void, size: u32, out: *mut DebugInfoId) -> u32;
pub type CreateDecoder = unsafe extern "C" fn(version: u32, dump: *const c_void, size: u32, out: *mut DecoderHandle) -> u32;
pub type DestroyDecoder = unsafe extern "C" fn(decoder: DecoderHandle) -> u32;
pub type GenerateJson = unsafe extern "C" fn(
    decoder: DecoderHandle,
    decode: u32,
    format: u32,
    debug_info: Option<DebugInfoLookup>,
    shader: Option<OtherLookup>,
    source: Option<OtherLookup>,
    user: *mut c_void,
    size: *mut u32,
) -> u32;
pub type GetJson = unsafe extern "C" fn(decoder: DecoderHandle, size: u32, out: *mut u8) -> u32;

/// Whether `r` is a success (`NOT_AVAILABLE` included).
pub fn succeeded(r: u32) -> bool {
    r & 0xFFF0_0000 != FAIL
}

/// `r` for a log line.
pub fn result_text(r: u32) -> String {
    if succeeded(r) {
        return match r {
            SUCCESS => "success".into(),
            NOT_AVAILABLE => "not available".into(),
            _ => format!("{r:#x}"),
        };
    }
    let why = match r & 0xF_FFFF {
        1 => "version mismatch",
        2 => "not initialised",
        3 => "adapter not supported",
        4 => "invalid parameter",
        5 => "unknown",
        6 => "API error",
        7 => "NvAPI incompatible",
        9 => "already initialised",
        10 => "D3D debug layer not compatible",
        11 => "driver init failed",
        12 => "driver version not supported",
        13 => "out of memory",
        16 => "feature not enabled",
        20 => "D3D DLL not supported",
        21 => "D3D DLL interception not supported",
        22 => "disabled on this system",
        23 => "not supported on this context",
        _ => "",
    };
    if why.is_empty() { format!("{r:#x}") } else { format!("{r:#x} ({why})") }
}

/// `GetCrashDumpStatus`'s value for a log line.
pub fn status_text(s: u32) -> &'static str {
    match s {
        STATUS_NOT_STARTED => "not started",
        STATUS_COLLECTING => "collecting data",
        STATUS_FAILED => "collecting data failed",
        STATUS_CALLBACK => "in UCL's callback",
        STATUS_FINISHED => "finished",
        _ => "unknown",
    }
}

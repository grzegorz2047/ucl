//! Xbox One ERA `d3d11_x.dll` HLE module (isolated from `d3d12_x.dll` / `d3d12_xs.dll`).
//!
//! Supports both Xbox One ERA D3D11X ABI generations (auto-selected via `pParameters->Version`):
//! - **ABI v1** (`6.2.11064..6.2.11294`, `version < 0x20000`, e.g. `0x10009`):
//!   - `IDXGIObject` has `SetPrivateDataInterfaceGraphics` at slot 5 (+1 shift on DXGI interfaces).
//!   - `ID3D11DeviceChild` has 8 slots (0..7); `ID3D11DeviceContextX` embeds `m_Function` at `+0x1A8`.
//! - **ABI v2+** (`>= 6.2.13004 / 6.2.13346`, `version >= 0x20000`, e.g. `0x20011` / `0x20012`):
//!   - `IDXGIObject` removes `SetPrivateDataInterfaceGraphics` (0 shift — matches PC DXGI slots).
//!   - `ID3D11DeviceChild` adds `SetName` at slot 8 (9 slots: 0..8).
//!   - `ID3D11DeviceContextX` embeds `D3D11XShaderUserDataManagerDraw` (`0x228` B), moves
//!     `m_OutOfLineFlags` to `+0x390` and `m_Function` to `+0x3D0`, inlines `IASetPrimitiveTopology`
//!     into `m_Topology` (`+0x170`), and adds `PIXBeginEventEx` / `PIXSetMarkerEx` in ContextX.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

mod constant_ring;
pub(crate) use constant_ring::is_guarded_read;
mod esram;
mod export_skip;
mod flat_views;
mod gpu_fill;
mod htile;
mod memexport;

/// Call it before a protection of guest memory that ends write access.
pub(crate) fn before_read_only(va: usize, len: usize) { memexport::before_read_only(va, len); }

pub(super) mod nv12;
mod placement_cache;
mod placement_uavs;
mod primitives;
mod queries;
mod seen_pages;
mod slot_diag;
pub(crate) mod tex_watch;
mod trident;
mod vb_cache;

use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0,
    D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Multithread, D3D11_BIND_VERTEX_BUFFER,
    D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_WRITE, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
    D3D11_CREATE_DEVICE_DEBUG, D3D11_CREATE_DEVICE_FLAG,
    D3D11_CREATE_DEVICE_PREVENT_INTERNAL_THREADING_OPTIMIZATIONS,
    D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL, D3D11_KEEP_UNORDERED_ACCESS_VIEWS,
    D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_WRITE_DISCARD, D3D11_SDK_VERSION,
    D3D11_SUBRESOURCE_DATA, D3D11_TEXTURE1D_DESC, D3D11_TEXTURE2D_DESC, D3D11_TEXTURE3D_DESC,
    D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC, D3D11_USAGE_IMMUTABLE, D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, IDXGIDevice, IDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS,
    DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_EFFECT_DISCARD,
    DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_IGNORE, DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_FORMAT, DXGI_SAMPLE_DESC,
};
use windows_core::Interface;

use crate::hle::era_winrt::{Guid, IID_IUNKNOWN};
use crate::util::{HRESULT, S_OK};

const E_ACCESSDENIED: HRESULT = 0x8007_0005_u32 as i32;
const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;

const D3D11X_MISC_FLAGS_MASK: u32 = 0x0C3E_0000;
const D3D11_PC_MISC_FLAGS_MASK: u32 = 0x0003_FFFF;

// D3D11 / DXGI / Xbox One D3D11X IIDs
const IID_IGRAPHICS_UNKNOWN: Guid = Guid::new(0xACEEEA63, 0xE0A9, 0x4A1C, [0xBB, 0xEC, 0x71, 0xB2, 0xF4, 0x85, 0xF7, 0x58]);
const IID_ID3D11_DEVICE: Guid = Guid::new(0xDB6F6DDB, 0xAC77, 0x4E88, [0x82, 0x53, 0x81, 0x9D, 0xF9, 0xBB, 0xF1, 0x40]);
const IID_ID3D11_DEVICE1: Guid = Guid::new(0xA04BFB29, 0x08EF, 0x43D6, [0xA4, 0x9C, 0xA9, 0xBD, 0xBD, 0xCB, 0xE6, 0x86]);
const IID_ID3D11_DEVICE2: Guid = Guid::new(0x9D06DFFA, 0xD1E5, 0x4D07, [0x83, 0xA8, 0x1B, 0xB1, 0x23, 0xF2, 0xF8, 0x41]);
const IID_ID3D11_DEVICEX: Guid = Guid::new(0x177700F9, 0x876A, 0x4436, [0xB3, 0x68, 0x36, 0xA6, 0x04, 0xF8, 0x2C, 0xEF]);
const IID_ID3D11_PERF_DEVICEX: Guid = Guid::new(0x88671610, 0x712E, 0x4F1E, [0x84, 0xAB, 0x01, 0xB5, 0x94, 0x8B, 0xD3, 0x73]);
const IID_ID3D11_CONTEXT: Guid = Guid::new(0xC0BFA96C, 0xE089, 0x44FB, [0x8E, 0xAF, 0x26, 0xF8, 0x79, 0x61, 0x90, 0xDA]);
const IID_ID3D11_CONTEXT1: Guid = Guid::new(0xBB2C6FAA, 0xB5FB, 0x4082, [0x8E, 0x6B, 0x38, 0x8B, 0x8C, 0xFA, 0x90, 0xE1]);
const IID_ID3D11_CONTEXT2: Guid = Guid::new(0x420D5B32, 0xB90C, 0x4DA4, [0xBE, 0xF0, 0x35, 0x9F, 0x6A, 0x24, 0xA8, 0x3A]);
const IID_ID3D11_CONTEXTX: Guid = Guid::new(0x48800095, 0x7134, 0x4BE7, [0x91, 0x86, 0xB8, 0x6B, 0xEC, 0xB2, 0x40, 0x4D]);
const IID_ID3D11_CONTEXTX_EARLY: Guid = Guid::new(0x9458FE06, 0xC78D, 0x47F7, [0x96, 0xA0, 0xEC, 0x7B, 0x72, 0x7B, 0xE1, 0xE9]);

/// Xbox One XDK `ID3D11DeviceContextX` IIDs share the prefix
/// `48800095-7134-4BE7-9186-B86BECB2xxxx` with the last two bytes encoding the XDK revision
/// (e.g. `404D`, `6477`), alongside the early ERA IID `9458FE06-C78D-47F7-96A0-EC7B727BE1E9`.
#[inline]
fn is_context_x_iid(g: Guid) -> bool {
    (g.data1 == IID_ID3D11_CONTEXTX.data1
        && g.data2 == IID_ID3D11_CONTEXTX.data2
        && g.data3 == IID_ID3D11_CONTEXTX.data3
        && g.data4[..6] == IID_ID3D11_CONTEXTX.data4[..6])
        || g == IID_ID3D11_CONTEXTX_EARLY
}
const IID_ID3D11_DEVICE_CHILD: Guid = Guid::new(0x1841E5C8, 0x16B0, 0x489B, [0xBC, 0xC8, 0x44, 0xCF, 0xB0, 0xD5, 0xDE, 0xAE]);
const IID_IDXGI_OBJECT: Guid = Guid::new(0xAEC22FB8, 0x76F3, 0x4639, [0x9B, 0xE0, 0x28, 0xEB, 0x43, 0xA6, 0x7A, 0x2E]);
const IID_IDXGI_DEVICE: Guid = Guid::new(0x54EC77FA, 0x1377, 0x44E6, [0x8C, 0x32, 0x88, 0xFD, 0x5F, 0x44, 0xC8, 0x4C]);
const IID_IDXGI_DEVICE1: Guid = Guid::new(0x77DB970F, 0x6276, 0x48BA, [0xBA, 0x28, 0x07, 0x01, 0x43, 0xB4, 0x39, 0x2C]);
const IID_IDXGI_DEVICE2: Guid = Guid::new(0x05008617, 0xFBFD, 0x4051, [0xA7, 0x90, 0x14, 0x48, 0x84, 0xB4, 0xF6, 0xA9]);
const IID_IDXGI_ADAPTER: Guid = Guid::new(0x2411E7E1, 0x12AC, 0x4CCF, [0xBD, 0x14, 0x97, 0x98, 0xE8, 0x53, 0x4D, 0xC0]);
const IID_IDXGI_ADAPTER1: Guid = Guid::new(0x29038F61, 0x3839, 0x4626, [0x91, 0xFD, 0x08, 0x68, 0x79, 0x01, 0x1A, 0x05]);
const IID_IDXGI_FACTORY: Guid = Guid::new(0x7B7166EC, 0x21C7, 0x44AE, [0xB2, 0x1A, 0xC9, 0xAE, 0x32, 0x1A, 0xE3, 0x69]);
const IID_IDXGI_FACTORY1: Guid = Guid::new(0x770AAE78, 0xF26F, 0x4DBA, [0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87]);
const IID_IDXGI_FACTORY2: Guid = Guid::new(0x50C83A1C, 0xE072, 0x4C48, [0x87, 0xB0, 0x36, 0x30, 0xFA, 0x36, 0xA6, 0xD0]);
const IID_IDXGI_SWAP_CHAIN: Guid = Guid::new(0x310D36A0, 0xD2E7, 0x4C0A, [0xAA, 0x04, 0x6A, 0x9D, 0x23, 0xB8, 0x88, 0x6A]);
const IID_IDXGI_SWAP_CHAIN1: Guid = Guid::new(0x790A45F7, 0x0D42, 0x4876, [0x98, 0x3A, 0x0A, 0x55, 0xCF, 0xE6, 0xF4, 0xAA]);
const IID_ID3D11_TEXTURE2D: Guid = Guid::new(0x6F15AAF2, 0xD208, 0x4E89, [0x9A, 0xB4, 0x48, 0x95, 0x35, 0xD3, 0x4F, 0x9C]);
const IID_ID3D11_MULTITHREAD: Guid = Guid::new(0x9B7E4E00, 0x342C, 0x4106, [0xA1, 0x9F, 0x4F, 0x27, 0x04, 0xF6, 0x89, 0xF0]);
const IID_ID3D11_COMMAND_LIST: Guid = Guid::new(0xA24BC4D1, 0x769E, 0x43F7, [0x80, 0x13, 0x98, 0xFF, 0x56, 0x6C, 0x18, 0xE2]);

#[repr(C)]
pub struct D3D11X_CREATE_DEVICE_PARAMETERS {
    pub Version: u32,
    pub Flags: u32,
    pub pOffchipTessellationBuffer: *mut c_void,
    pub pTessellationFactorsBuffer: *mut c_void,
    pub DeferredDeletionThreadAffinityMask: u32,
    pub ImmediateContextDeRingSizeBytes: u32,
    pub ImmediateContextCeRingSizeBytes: u32,
    pub ImmediateContextDeSegmentSizeBytes: u32,
    pub ImmediateContextCeSegmentSizeBytes: u32,
}

fn convert_misc_flags(misc: u32) -> u32 {
    (misc & !D3D11X_MISC_FLAGS_MASK) & D3D11_PC_MISC_FLAGS_MASK
}

#[inline(always)]
unsafe fn pc_slot(obj: *mut c_void, slot: usize) -> usize {
    let vtbl = *(obj as *const *const usize);
    *vtbl.add(slot)
}

static FENCE_COUNTER: AtomicU64 = AtomicU64::new(1);
static LAST_DEV_WRAPPER: AtomicUsize = AtomicUsize::new(0);
/// `true` when `D3D11XCreateDeviceX` was called with `Version >= 0x20000` (`ABI >= 6.2.13004.0`).
static D3D11X_ABI_V2: AtomicBool = AtomicBool::new(false);
/// `true` when early Xbox One ERA title (`kernelx.dll` + `d3d11.dll`) routes `d3d11.dll` here.
static INTERCEPT_D3D11_DLL: AtomicBool = AtomicBool::new(false);
/// `true` when `D3D11CreateDevice` (standard 0-shift PC D3D11/DXGI ABI) was used instead of `D3D11XCreateDeviceX`.
static D3D11_STD_ABI: AtomicBool = AtomicBool::new(false);

pub fn set_intercept_d3d11_dll(v: bool) {
    INTERCEPT_D3D11_DLL.store(v, Ordering::Release);
}

pub fn intercept_d3d11_dll() -> bool {
    INTERCEPT_D3D11_DLL.load(Ordering::Acquire)
}

#[inline(always)]
fn is_abi_v2() -> bool {
    D3D11X_ABI_V2.load(Ordering::Acquire)
}

#[inline(always)]
fn is_std_d3d11() -> bool {
    D3D11_STD_ABI.load(Ordering::Acquire)
}

#[inline(always)]
fn is_dxgi_zero_shift() -> bool {
    is_abi_v2() || is_std_d3d11()
}

static STAT_DRAW: AtomicU64 = AtomicU64::new(0);
static STAT_DRAW_IDX: AtomicU64 = AtomicU64::new(0);
static STAT_DRAW_IDX_INST: AtomicU64 = AtomicU64::new(0);
static STAT_DRAW_OTHER: AtomicU64 = AtomicU64::new(0);
static STAT_DISPATCH: AtomicU64 = AtomicU64::new(0);

/// `(draws, dispatches, dirty_exports)` for stall diagnostics.
pub fn stall_activity() -> (u64, u64, usize) {
    let draws = STAT_DRAW
        .load(Ordering::Relaxed)
        .saturating_add(STAT_DRAW_IDX.load(Ordering::Relaxed))
        .saturating_add(STAT_DRAW_IDX_INST.load(Ordering::Relaxed))
        .saturating_add(STAT_DRAW_OTHER.load(Ordering::Relaxed));
    (draws, STAT_DISPATCH.load(Ordering::Relaxed), memexport::dirty_count())
}
static STAT_FAST_CB: AtomicU64 = AtomicU64::new(0);
static STAT_FAST_VB: AtomicU64 = AtomicU64::new(0);
static STAT_VS: AtomicU64 = AtomicU64::new(0);
static STAT_PS: AtomicU64 = AtomicU64::new(0);
static STAT_IL: AtomicU64 = AtomicU64::new(0);
static STAT_GPU_FLUSH: AtomicU64 = AtomicU64::new(0);
static STAT_OM_RT: AtomicU64 = AtomicU64::new(0);
static STAT_CLEAR_RTV: AtomicU64 = AtomicU64::new(0);
static STAT_MAP_OK: AtomicU64 = AtomicU64::new(0);
static STAT_MAP_ERR: AtomicU64 = AtomicU64::new(0);
static STAT_UNMAP: AtomicU64 = AtomicU64::new(0);
static STAT_SYNC_BYTES: AtomicU64 = AtomicU64::new(0);
static STAT_SYNC_CALLS: AtomicU64 = AtomicU64::new(0);
static STAT_FINISH_CL: AtomicU64 = AtomicU64::new(0);
static STAT_EXEC_CL: AtomicU64 = AtomicU64::new(0);
static STAT_CREATE_BUF: AtomicU64 = AtomicU64::new(0);
static STAT_CREATE_TEX2D: AtomicU64 = AtomicU64::new(0);
static STAT_CREATE_SHD: AtomicU64 = AtomicU64::new(0);
static STAT_BATCH: AtomicU64 = AtomicU64::new(0);

unsafe fn drain_info_queue(pc_dev: *mut c_void, max_new: usize) {
    if pc_dev.is_null() {
        return;
    }
    const IID_INFO_QUEUE: Guid = Guid::new(0x6543DBB6, 0x1B48, 0x42F5, [0xAB, 0x82, 0xE9, 0x7E, 0xC7, 0x43, 0x26, 0xF6]);
    let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(pc_dev, 0));
    let mut iq: *mut c_void = ptr::null_mut();
    if qi(pc_dev, &IID_INFO_QUEUE, &mut iq) >= 0 && !iq.is_null() {
        // ID3D11InfoQueue: 4=ClearStoredMessages, 5=GetMessage, 8=GetNumStoredMessages
        let clear: unsafe extern "system" fn(*mut c_void) =
            std::mem::transmute(pc_slot(iq, 4));
        let get_msg: unsafe extern "system" fn(*mut c_void, u64, *mut u8, *mut usize) -> HRESULT =
            std::mem::transmute(pc_slot(iq, 5));
        let get_num: unsafe extern "system" fn(*mut c_void) -> u64 =
            std::mem::transmute(pc_slot(iq, 8));
        let total = get_num(iq);
        if total > 0 {
            static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<(u32, u32)>>> =
                std::sync::OnceLock::new();
            let seen = SEEN.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
            let mut printed = 0usize;
            for idx in 0..total.min(256) {
                let mut sz: usize = 0;
                let _ = get_msg(iq, idx, ptr::null_mut(), &mut sz);
                if sz >= 32 && sz <= 65536 {
                    let mut buf = vec![0u8; sz];
                    if get_msg(iq, idx, buf.as_mut_ptr(), &mut sz) >= 0 {
                        let sev = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
                        let id = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
                        // Only log Corruption(0), Error(1), Warning(2)
                        if sev <= 2 && seen.lock().unwrap().insert((sev, id)) {
                            let p_desc = ptr::read_unaligned(buf.as_ptr().add(16) as *const *const u8);
                            let desc_len = ptr::read_unaligned(buf.as_ptr().add(24) as *const usize);
                            if !p_desc.is_null() && desc_len > 0 && desc_len < sz {
                                let s = String::from_utf8_lossy(std::slice::from_raw_parts(p_desc, desc_len.saturating_sub(1)));
                                crate::xlog_warn!("d3d11x: [D3D11DBG sev={sev} id={id}] {s}");
                                printed += 1;
                                if printed >= max_new {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            clear(iq);
        }
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(pc_slot(iq, 2));
        rel(iq);
    }
}

unsafe fn log_device_removed_reason(pc_dev: *mut c_void, site: &str) {
    if pc_dev.is_null() {
        return;
    }
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) >= 3 {
        return;
    }
    let get_reason: unsafe extern "system" fn(*mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(pc_dev, 39));
    let reason = get_reason(pc_dev);
    crate::xlog_error!(
        "d3d11x: DEVICE REMOVED at {site}! GetDeviceRemovedReason() = {:#x}",
        reason as u32
    );
    drain_info_queue(pc_dev, 30);
}

// ---------------------------------------------------------------------------------------
// D3D11ChildWrapper (Xbox One ABI 6.2.11064..6.2.11294):
// - ID3D11DeviceChild has SetPrivateDataInterfaceGraphics @ slot 7 (+1 shift)
// - ID3D11Resource adds GetDescriptor @ slot 11 (+2 shift on Buffer/Texture::GetDesc @ slot 12!)
// - ID3D11View: GetResource @ slot 8 (PC 7), GetDesc @ slot 9 (PC 8)
// - States/Shaders/InputLayout: GetDesc @ slot 8 (PC 7)
// ---------------------------------------------------------------------------------------

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChildKind {
    Resource = 0,
    View = 1,
    State = 2,
}

const DESC_RES_MAGIC: u64 = 0x5543_4C44_5245_5331; // "UCLDRES1"
const DESC_SRV_MAGIC: u64 = 0x5543_4C44_5352_5631; // "UCLDSRV1"
const DESC_SMP_MAGIC: u64 = 0x5543_4C44_534D_5031; // "UCLDSMP1"
const DESC_CB_MAGIC: u64 = 0x5543_4C44_4342_3031;  // "UCLDCB01"
const DESC_PLACEMENT_CB: u32 = 0x5543_4256; // "UCBV", byte length, placement VA
const DESC_UAV_MAGIC: u64 = 0x5543_4C44_5541_5631; // "UCLDUAV1"

// Guest code may change bits 14 and 15 of descriptor word 1 after composition.
const SRV_MUTABLE_FLAGS: u64 = 0xc000 << 32;

fn is_srv_magic(header: u64) -> bool {
    (header ^ DESC_SRV_MAGIC) & !SRV_MUTABLE_FLAGS == 0
}

#[repr(C, align(16))]
struct D3D11ChildObj {
    vtbl: *const [usize; 16], // 0x00
    refs: AtomicU32,          // 0x08
    kind: u32,                // 0x0C (ChildKind)
    dev_wrapper: *mut c_void, // 0x10 (ID3D11DeviceChildData::m_pDevice)
    inner: *mut c_void,       // 0x18 (real PC ID3D11DeviceChild*)
    /// Zeroed padding covering Xbox One inline fields (`m_Descriptor` @ 0x20..0x40,
    /// `m_pAllocationStart` @ 0x30 / 0x40 / 0x50, `DescriptorSize`, `CeRamType`) so
    /// inline XDK helpers that read `[obj + 0x30]` or `[obj + 0x50]` read 0 instead of heap garbage.
    /// `D3D11ChildObj` is 16-byte aligned because inline sampler batching executes `movdqa [pSampler + 0x20]`.
    xbox_data: [u64; 12],     // 0x20..0x80
    placement_va: *mut c_void,// 0x80: CPU VA passed to CreatePlacementBuffer
    placement_size: u32,      // 0x88: ByteWidth of placement buffer
    placement_bind: u32,      // 0x8C: BindFlags of placement buffer
    sc_owner: *mut c_void,    // 0x90: owning DxgiSwapChain1Obj if created by GetBuffer
    default_pc_srv: AtomicUsize, // 0x98: lazily cached PC ID3D11ShaderResourceView for ComposeShaderResourceView(NULL)
    view_w: u32,              // 0xA0: effective mip width for RTV/DSV compatibility checks
    view_h: u32,              // 0xA4: effective mip height for RTV/DSV compatibility checks
    view_ms: u32,             // 0xA8: sample count for RTV/DSV compatibility checks
    has_cb_sizes: u8,         // 0xAC: 1 if DXBC RDEF/SHEX CB sizes were parsed for this shader
    placement_fast_ok: u8,    // 0xAD: 1 if DEFAULT CreatePlacementBuffer VA verified readable for full ByteWidth
    view_owns_res_ref: u8,    // 0xAE: 1 if xbox_data[0] holds an AddRef'd ChildKind::Resource wrapper
    mem_export: u8,           // 0xAF: 1 if the shader declares the memory export views
    cb_sizes: [u32; 14],      // 0xB0: declared byte size per CB slot 0..13 (0 = unused)
    view_bind: u32,           // 0xE8: underlying texture BindFlags for RTV/DSV classification
    // All views share the set of resident mip levels with the resource.
    pending_texture: Option<std::sync::Arc<StreamedTexture>>,
    // Identity only. Never dereference a context borrowed from the parent device.
    placement_context: *mut c_void,
    // The DMA thread can access the resource, but never the immediate context's IA state.
    vertex_upload: Option<Box<Mutex<VertexUpload>>>,
    dma_written: AtomicBool,
    trident_data: Mutex<trident::ResourceData>,
    // Private resource helpers copy the low flag bit at +0x16c inline.
    inline_tail: [u8; 0x28],
    // Shader whose host compile waits for its first use. `inner` stays null until then.
    lazy: Option<Box<LazyShader>>,
    // For compute shaders: `0x100 | bitmask` of declared UAV slots u0..u7 (`0` = unknown).
    cs_uav_mask: u16,
    /// For a graphics shader whose code was checked.
    views: Option<Arc<export_skip::Shader>>,
    // Variant of a converted shader that reads the constant ring's table from a buffer.
    // It takes the place of `inner` on the host, see `constant_ring::set_shader`.
    table_shader: RetainedPc,
}

/// Lowered bytecode of a shader whose host `Create*Shader` call is deferred to first use.
struct LazyShader {
    pc_dev: *mut c_void,
    pc_slot: usize,
    // Taken by the first resolve. A failed compile leaves `None`, so it is not retried.
    bytecode: Mutex<Option<Box<[u8]>>>,
}

/// Deferred compute shader compilation (`UCL_D3D11_LAZY_CS=0` restores eager creation).
fn lazy_cs_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("UCL_D3D11_LAZY_CS").ok().as_deref() != Some("0"))
}

/// Late readback for 1-4 MiB inline compute UAVs (`UCL_CS_UAV_LATE=0` disables).
fn cs_uav_late_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("UCL_CS_UAV_LATE").ok().as_deref() != Some("0"))
}

static STAT_LAZY_CS_DEFERRED: AtomicU64 = AtomicU64::new(0);
static STAT_LAZY_CS_COMPILED: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
unsafe fn child_inner_slot<'a>(obj: *const D3D11ChildObj) -> &'a std::sync::atomic::AtomicPtr<c_void> {
    std::sync::atomic::AtomicPtr::from_ptr(ptr::addr_of!((*obj).inner) as *mut *mut c_void)
}

/// Host object of a known child wrapper, compiling a deferred shader on first use.
#[inline(always)]
unsafe fn child_pc(this: *mut c_void) -> *mut c_void {
    let inner = child_inner_slot(this as *const D3D11ChildObj).load(Ordering::Acquire);
    if inner.is_null() { resolve_lazy_child(this) } else { inner }
}

#[cold]
#[inline(never)]
unsafe fn resolve_lazy_child(this: *mut c_void) -> *mut c_void {
    let obj = this as *const D3D11ChildObj;
    let Some(lazy) = (*obj).lazy.as_deref() else {
        return ptr::null_mut();
    };
    let slot = child_inner_slot(obj);
    let mut bytecode = lazy.bytecode.lock().unwrap_or_else(|e| e.into_inner());
    let current = slot.load(Ordering::Acquire);
    if !current.is_null() {
        return current;
    }
    let Some(bc) = bytecode.take() else {
        return ptr::null_mut();
    };
    let create: unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(lazy.pc_dev, lazy.pc_slot));
    let mut pc: *mut c_void = ptr::null_mut();
    let hr = create(lazy.pc_dev, bc.as_ptr().cast(), bc.len(), ptr::null_mut(), &mut pc);
    let n = STAT_LAZY_CS_COMPILED.fetch_add(1, Ordering::Relaxed) + 1;
    if hr < 0 || pc.is_null() {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!(
                "d3d11x: deferred shader compile (slot {}, len={}) failed hr={:#x}; binding NULL",
                lazy.pc_slot, bc.len(), hr as u32
            );
        }
        return ptr::null_mut();
    }
    if n.is_power_of_two() || n % 256 == 0 {
        crate::xlog_info!(
            "d3d11x: compiled deferred shader #{n} on first use (deferred so far: {})",
            STAT_LAZY_CS_DEFERRED.load(Ordering::Relaxed)
        );
    }
    if lazy.pc_slot == 18 { flat_views::attach(lazy.pc_dev, pc, &bc); }
    // The code may have a converted shader already, and draws with either one can be left out.
    if let Some(checked) = &(*obj).views { checked.made(pc); }
    slot.store(pc, Ordering::Release);
    pc
}

const _: () = assert!(std::mem::offset_of!(D3D11ChildObj, inline_tail) <= 0x16c
    && std::mem::offset_of!(D3D11ChildObj, inline_tail) + 0x28 > 0x16c);

/// Parses the bitmask of declared UAV slots `u0..u7` from an SM5.0 DXBC compute shader.
/// Returns `Some(0x100 | mask)` when the shader chunk was parsed cleanly, or `None` if unknown.
fn parse_dxbc_cs_uav_mask(blob: &[u8]) -> Option<u16> {
    let rd = |o: usize| blob.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    if rd(0)? != u32::from_le_bytes(*b"DXBC") {
        return None;
    }
    let chunk_count = rd(28)?.min(64) as usize;
    let mut saw_code = false;
    let mut mask = 0u8;
    for i in 0..chunk_count {
        let c = rd(32 + 4 * i)? as usize;
        let tag = rd(c)?.to_le_bytes();
        if &tag != b"SHEX" && &tag != b"SHDR" {
            continue;
        }
        let ver = rd(c + 8)?;
        if (ver & 0xff) >= 0x51 {
            // SM5.1 uses range-bound UAV declarations; treat as unknown.
            return None;
        }
        let end = rd(c + 12)? as usize;
        if end < 2 {
            return None;
        }
        saw_code = true;
        let mut at = 2usize;
        while at < end {
            let op = rd(c + 8 + 4 * at)?;
            let len = if op & 0x7ff == 0x35 { rd(c + 12 + 4 * at)? } else { (op >> 24) & 0x7f };
            if len == 0 {
                return None;
            }
            if (0x9c..=0x9e).contains(&(op & 0x7ff)) {
                let op_tok = rd(c + 12 + 4 * at)?;
                if (op_tok & 0x8000_0000) != 0 {
                    return None;
                }
                let reg = rd(c + 16 + 4 * at)?;
                if reg < 8 {
                    mask |= 1u8 << reg;
                }
            }
            at += len as usize;
        }
    }
    saw_code.then_some(0x100 | mask as u16)
}

unsafe fn parse_dxbc_cs_uav_mask_raw(bc: *const c_void, len: usize) -> u16 {
    if bc.is_null() || len < 32 {
        return 0;
    }
    parse_dxbc_cs_uav_mask(std::slice::from_raw_parts(bc as *const u8, len)).unwrap_or(0)
}

/// Parses exact declared constant-buffer byte widths per slot `0..13` from a DXBC blob
/// (`RDEF` reflection chunk, with `SHEX`/`SHDR` `dcl_constantbuffer` fallback).
unsafe fn parse_dxbc_cb_sizes(bc: *const c_void, len: usize) -> Option<[u32; 14]> {
    if bc.is_null() || len < 36 {
        return None;
    }
    let blob = std::slice::from_raw_parts(bc as *const u8, len);
    if &blob[0..4] != b"DXBC" {
        return None;
    }
    let rd_u32 = |off: usize| -> Option<u32> {
        let end = off.checked_add(4)?;
        if end > blob.len() { return None; }
        Some(u32::from_le_bytes([blob[off], blob[off + 1], blob[off + 2], blob[off + 3]]))
    };
    let chunk_count = rd_u32(28)? as usize;
    if chunk_count == 0 || chunk_count > 64 || 32 + chunk_count * 4 > blob.len() {
        return None;
    }
    let mut shex_chunk: Option<(usize, usize)> = None;
    for i in 0..chunk_count {
        let co = rd_u32(32 + i * 4)? as usize;
        if co + 8 > blob.len() { continue; }
        let tag = &blob[co..co + 4];
        let csz = rd_u32(co + 4)? as usize;
        let pay = co + 8;
        if pay.saturating_add(csz) > blob.len() { continue; }
        if tag == b"RDEF" && csz >= 28 {
            let cb_count = rd_u32(pay)? as usize;
            let cb_off = rd_u32(pay + 4)? as usize;
            let rb_count = rd_u32(pay + 8)? as usize;
            let rb_off = rd_u32(pay + 12)? as usize;
            let read_cstr = |rel: usize| -> &[u8] {
                let start = pay.saturating_add(rel);
                if start >= pay + csz { return &[]; }
                let rem = &blob[start..(pay + csz)];
                let end = rem.iter().position(|&b| b == 0).unwrap_or(rem.len());
                &rem[..end]
            };
            let mut cb_defs: Vec<(&[u8], u32)> = Vec::with_capacity(cb_count.min(32));
            for ci in 0..cb_count.min(64) {
                let base = pay.saturating_add(cb_off).saturating_add(ci * 24);
                if base + 24 > pay + csz { break; }
                // RDEF CB struct (24 B): +0 name_off, +4 var_count, +8 var_off, +12 size, +16 flags, +20 type
                let name_rel = rd_u32(base).unwrap_or(0) as usize;
                let size = rd_u32(base + 12).unwrap_or(0);
                cb_defs.push((read_cstr(name_rel), size));
            }
            let mut sizes = [0u32; 14];
            for ri in 0..rb_count.min(128) {
                let base = pay.saturating_add(rb_off).saturating_add(ri * 32);
                if base + 32 > pay + csz { break; }
                let input_type = rd_u32(base + 4).unwrap_or(u32::MAX);
                if input_type != 0 { continue; } // D3D_SIT_CBUFFER == 0
                let name_rel = rd_u32(base).unwrap_or(0) as usize;
                let bind_point = rd_u32(base + 20).unwrap_or(u32::MAX) as usize;
                let bind_count = rd_u32(base + 24).unwrap_or(1).max(1) as usize;
                let name = read_cstr(name_rel);
                let sz = cb_defs
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, s)| *s)
                    .filter(|&s| s > 0)
                    .unwrap_or(65536);
                let aligned = ((sz.max(16) + 15) & !15).min(65536);
                for b in 0..bind_count {
                    let s = bind_point + b;
                    if s < 14 {
                        sizes[s] = sizes[s].max(aligned);
                    }
                }
            }
            return Some(sizes);
        } else if tag == b"SHEX" || tag == b"SHDR" {
            shex_chunk = Some((pay, csz));
        }
    }
    if let Some((pay, csz)) = shex_chunk {
        if csz >= 12 {
            let mut sizes = [0u32; 14];
            let mut pos = pay + 8;
            let end = pay + csz;
            let mut found = false;
            while pos + 4 <= end {
                let tok = rd_u32(pos).unwrap_or(0);
                let op = tok & 0x7FF;
                let inst_len = ((tok >> 24) & 0x7F) as usize;
                if inst_len == 0 || pos + inst_len * 4 > end {
                    break;
                }
                // D3D10_SB_OPCODE_DCL_CONSTANT_BUFFER == 0x59
                if op == 0x59 && inst_len >= 4 {
                    let slot = rd_u32(pos + 8).unwrap_or(u32::MAX) as usize;
                    let vec4s = rd_u32(pos + 12).unwrap_or(0);
                    if slot < 14 && vec4s > 0 {
                        let bytes = vec4s.saturating_mul(16).clamp(16, 65536);
                        sizes[slot] = sizes[slot].max(bytes);
                        found = true;
                    }
                }
                pos += inst_len * 4;
            }
            if found {
                return Some(sizes);
            }
        }
    }
    None
}

const _: () = assert!(std::mem::align_of::<D3D11ChildObj>() == 16);
const _: () = assert!(std::mem::offset_of!(D3D11ChildObj, xbox_data) == 0x20);

#[repr(C)]
struct D3D11BoxRaw {
    left: u32,
    top: u32,
    front: u32,
    right: u32,
    bottom: u32,
    back: u32,
}

#[repr(C)]
struct D3D11MappedSubresourceRaw {
    p_data: *mut u8,
    row_pitch: u32,
    depth_pitch: u32,
}

#[inline(always)]
unsafe fn child_kind_of(p: *mut c_void) -> Option<ChildKind> {
    if p.is_null() {
        return None;
    }
    let v = *(p as *const usize);
    if v == child_res_vtbl() as *const _ as usize || v == child_res_vtbl_v2() as *const _ as usize {
        Some(ChildKind::Resource)
    } else if v == child_view_vtbl() as *const _ as usize || v == child_view_vtbl_v2() as *const _ as usize {
        Some(ChildKind::View)
    } else if v == child_state_vtbl() as *const _ as usize || v == child_state_vtbl_v2() as *const _ as usize {
        Some(ChildKind::State)
    } else {
        None
    }
}

unsafe fn readable_cpu_bytes(p: *const c_void) -> usize {
    let addr = p as usize;
    if addr < 0x10000 || addr >= 0x0000_7FFF_FFFF_0000 {
        return 0;
    }
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ,
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY,
        PAGE_READWRITE, PAGE_WRITECOPY,
    };
    let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    if VirtualQuery(p, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
        return 0;
    }
    if mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0 {
        return 0;
    }
    let prot = mbi.Protect & 0xFF;
    let ok_prot = matches!(
        prot,
        PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY
    );
    if !ok_prot {
        return 0;
    }
    (mbi.BaseAddress as usize + mbi.RegionSize).saturating_sub(addr)
}

unsafe fn writable_cpu_bytes(p: *const c_void) -> usize {
    let addr = p as usize;
    if addr < 0x10000 {
        return 0;
    }
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT,
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS,
        PAGE_READWRITE, PAGE_WRITECOPY,
    };
    let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    if VirtualQuery(p, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
        return 0;
    }
    if mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0 {
        return 0;
    }
    let prot = mbi.Protect & 0xFF;
    let ok_prot = matches!(
        prot,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    );
    if !ok_prot {
        return 0;
    }
    (mbi.BaseAddress as usize + mbi.RegionSize).saturating_sub(addr)
}

fn dispatch_epoch(va: usize, len: usize) -> (u64, u64, u64, u64) {
    (
        crate::hle::kernelx::era32::map_epoch(),
        crate::hle::kernelx::memory_changes::now(),
        crate::hle::kernelx::residency_epoch(),
        tex_watch::protect_count(va, len),
    )
}

unsafe fn dispatch_prefixes_with(
    va: usize,
    len: usize,
    query_w: impl FnOnce(*const c_void) -> usize,
    query_r: impl FnOnce(*const c_void) -> usize,
) -> (usize, usize) {
    if len == 0 {
        return (0, 0);
    }
    type Kept = ((usize, usize), (u64, u64, u64, u64), (usize, usize));
    thread_local! {
        static KEPT: std::cell::RefCell<Vec<Kept>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let before = dispatch_epoch(va, len);
    let hit = KEPT.with(|k| {
        k.borrow()
            .iter()
            .find(|e| e.0 == (va, len) && e.1 == before)
            .map(|e| e.2)
    });
    if let Some(got) = hit {
        return got;
    }
    let writable = query_w(va as *const c_void);
    let readable = if writable >= len {
        writable
    } else {
        query_r(va as *const c_void)
    };
    let answer = (writable.min(len), readable.min(len));
    if readable >= len && dispatch_epoch(va, len) == before {
        KEPT.with(|k| {
            let mut k = k.borrow_mut();
            k.retain(|e| e.0 != (va, len));
            if k.len() >= 16 {
                k.remove(0);
            }
            k.push(((va, len), before, answer));
        });
    }
    answer
}

/// Writable and readable bytes at `va` for a dispatch buffer of `len` bytes.
/// An answer covering the whole buffer is kept until the memory map, residency,
/// a protection, or a page watch intersecting `[va, va + len)` changes.
unsafe fn dispatch_prefixes(va: usize, len: usize) -> (usize, usize) {
    dispatch_prefixes_with(
        va,
        len,
        |p| unsafe { writable_cpu_prefix(p, len) },
        |p| unsafe { readable_cpu_bytes(p) },
    )
}

// VirtualQuery may walk a large uniform allocation even for a small update.
// Only use a fresh working-set result for a single resident read/write page.
// Crossing a page can cross an allocation boundary and truncate the copy.
unsafe fn resident_rw_page(p: *const c_void, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const PAGE: usize = 4096;
    let addr = p as usize;
    if !(0x10000..0x0000_7FFF_FFFF_0000).contains(&addr)
        || len == 0 || len > PAGE - addr % PAGE || crate::util::under_wine()
    {
        return false;
    }
    let mut entry = PSAPI_WORKING_SET_EX_INFORMATION { VirtualAddress: p.cast_mut(), ..Default::default() };
    let size = std::mem::size_of_val(&entry) as u32;
    if K32QueryWorkingSetEx(GetCurrentProcess(), ptr::addr_of_mut!(entry).cast(), size) == 0 {
        return false;
    }
    let state = crate::ram_telemetry::win32::parse_ws_ex_flags(entry.VirtualAttributes.Flags);
    state.valid && state.win32_protection == PAGE_READWRITE
}

#[cfg(test)]
thread_local! {
    /// How often this thread has asked for the state of a range of pages.
    static PAGE_CHECKS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// True if every page of the range is resident with one of the protections in `allowed`.
/// False only means that `VirtualQuery` has to decide.
unsafe fn resident_pages(p: *const c_void, len: usize, allowed: u32) -> bool {
    #[cfg(test)]
    PAGE_CHECKS.with(|n| n.set(n.get() + 1));
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const PAGE: usize = 4096;
    let addr = p as usize;
    let Some(end) = addr.checked_add(len) else { return false };
    if addr < 0x10000 || end > 0x0000_7FFF_FFFF_0000 || len == 0 || crate::util::under_wine() {
        return false;
    }
    let mut page = addr & !(PAGE - 1);
    let mut entries = [PSAPI_WORKING_SET_EX_INFORMATION::default(); 256];
    while page < end {
        let n = (end - page).div_ceil(PAGE).min(entries.len());
        for (i, e) in entries[..n].iter_mut().enumerate() {
            e.VirtualAddress = (page + i * PAGE) as *mut c_void;
        }
        let size = std::mem::size_of_val(&entries[..n]) as u32;
        if K32QueryWorkingSetEx(GetCurrentProcess(), entries.as_mut_ptr().cast(), size) == 0 {
            return false;
        }
        for e in &entries[..n] {
            let state = crate::ram_telemetry::win32::parse_ws_ex_flags(e.VirtualAttributes.Flags);
            if !state.valid || !state.win32_protection.is_power_of_two() || state.win32_protection & allowed == 0 {
                return false;
            }
        }
        page += n * PAGE;
    }
    true
}

/// `readable_cpu_bytes` stops where the protection changes, as at a watched page. This goes on
/// until `need` bytes are found.
unsafe fn readable_run(p: *const c_void, need: usize) -> usize {
    let mut n = readable_cpu_bytes(p);
    while n != 0 && n < need {
        match readable_cpu_bytes((p as usize + n) as *const c_void) {
            0 => break,
            more => n += more,
        }
    }
    n
}

/// Readable bytes at `p` for a caller that uses at most `need` of them. `VirtualQuery` walks
/// all pages up to the end of a uniform region, which takes milliseconds in the 512 MB of
/// guest memory of an emulator, so ask it only if the pages themselves don't answer. A title
/// with such memory asks more than a thousand times a frame, so there a read of each page answers. Not where a
/// read could commit a page that is committed on first use.
unsafe fn readable_cpu_prefix(p: *const c_void, need: usize) -> usize {
    memexport::before_cpu_read(p as usize, need);
    let can_touch = crate::hle::kernelx::era32::active() && !crate::hle::kernelx::lazy::in_use();
    if can_touch && constant_ring::touch_guest(p as usize, need) {
        return need;
    }
    // PAGE_READONLY, READWRITE, WRITECOPY and their executable forms.
    if resident_pages(p, need, 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80) { need } else { readable_run(p, need) }
}

unsafe fn writable_cpu_prefix(p: *const c_void, need: usize) -> usize {
    tex_watch::before_kernel_write(p as usize, need);
    if resident_pages(p, need, 0x04 | 0x40) { return need; }
    // Another thread may have begun to watch a page again.
    tex_watch::unwatched(p as usize, need, || writable_cpu_bytes(p))
}

/// False for a placement buffer that no shader resource view can read, such as one made
/// only for UAVs, or for a view of it. Guest memory behind such a buffer says nothing
/// about what the GPU has written.
unsafe fn can_back_srv(obj: *mut c_void) -> bool {
    let kind = child_kind_of(obj);
    if !matches!(kind, Some(ChildKind::Resource | ChildKind::View)) {
        return true;
    }
    let child = &*(obj as *const D3D11ChildObj);
    // Without an address there is nothing to upload, so don't ask the host object.
    if child.placement_va.is_null() || child.inner.is_null() {
        return true;
    }
    let mut owned = RetainedPc(ptr::null_mut());
    let mut res = child.inner;
    if kind == Some(ChildKind::View) {
        let get_res: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) = std::mem::transmute(pc_slot(res, 7));
        get_res(res, &mut owned.0);
        res = owned.as_ptr();
        if res.is_null() {
            return true;
        }
    }
    let mut dim = 0u32;
    let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) = std::mem::transmute(pc_slot(res, 7));
    get_type(res, &mut dim);
    if dim != 1 {
        return true;
    }
    let mut desc = D3D11_BUFFER_DESC::default();
    let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
        std::mem::transmute(pc_slot(res, 10));
    get_desc(res, &mut desc);
    // D3D11_BIND_SHADER_RESOURCE that the title asked for
    desc.BindFlags & 8 != 0 && !(desc.BindFlags & 0x80 != 0 && placement_uavs::added_srv_access(res))
}

enum UpdateSource<'a> {
    Immediate(*const c_void),
    Recorded(&'a [u8]),
}

/// Mirrors a buffer `UpdateSubresource` write back into a placement buffer's backing CPU VA.
/// On unified memory, `UpdateSubresource` updates the placement VA in place; mirroring keeps
/// subsequent placement bind syncs coherent instead of overwriting the GPU buffer with stale data.
unsafe fn mirror_update_into_placement_buf(
    dst_wrap: *mut c_void,
    dst_sub: u32,
    dst_box: Option<(u32, u32)>,
    source: UpdateSource<'_>,
) {
    let (src_data, src_len) = match source {
        UpdateSource::Immediate(p) => (p, usize::MAX),
        UpdateSource::Recorded(data) => (data.as_ptr().cast(), data.len()),
    };
    if dst_sub != 0 || src_data.is_null() || src_len == 0 || child_kind_of(dst_wrap) != Some(ChildKind::Resource) {
        return;
    }
    let child = &*(dst_wrap as *const D3D11ChildObj);
    if child.placement_va.is_null() || child.placement_size == 0 {
        return;
    }
    let bw = child.placement_size as usize;
    let (off, req_len) = match dst_box {
        Some((left, right)) => (left as usize, right.saturating_sub(left) as usize),
        None => (0, bw),
    };
    if off >= bw || req_len == 0 {
        return;
    }
    let dst_ptr = (child.placement_va as *mut u8).add(off);
    if dst_ptr as *const c_void == src_data {
        return;
    }
    let mut len = req_len.min(bw - off).min(src_len);
    if !resident_rw_page(dst_ptr.cast(), len) {
        len = len.min(writable_cpu_prefix(dst_ptr.cast(), len));
    }
    // A recorded update owns all of its source bytes for the duration of replay.
    if len != 0 && matches!(source, UpdateSource::Immediate(_)) && !resident_rw_page(src_data, len) {
        len = len.min(readable_cpu_bytes(src_data));
    }
    if len != 0 {
        ptr::copy(src_data.cast::<u8>(), dst_ptr, len);
    }
}

/// Syncs CPU bytes `[src_va .. src_va + max_len)` into PC D3D11 buffer `pc_res` at `dst_offset`.
/// Returns the PC buffer's `ByteWidth` (or 0 if `pc_res` is not a valid D3D11 Buffer).
unsafe fn sync_pc_buffer_range(
    inner: *mut c_void,
    pc_res: *mut c_void,
    src_va: *const c_void,
    dst_offset: usize,
    max_len: usize,
) -> u32 {
    if pc_res.is_null() {
        return 0;
    }
    let mut dim: u32 = 0;
    let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) =
        std::mem::transmute(pc_slot(pc_res, 7));
    get_type(pc_res, &mut dim);
    if dim != 1 {
        return 0; // Not a D3D11 Buffer
    }
    let mut desc: D3D11_BUFFER_DESC = std::mem::zeroed();
    let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
        std::mem::transmute(pc_slot(pc_res, 10));
    get_desc(pc_res, &mut desc);
    let bw = desc.ByteWidth as usize;
    if bw == 0 || dst_offset >= bw {
        return desc.ByteWidth;
    }
    let is_cb = (desc.BindFlags & 4) != 0; // D3D11_BIND_CONSTANT_BUFFER
    let avail = readable_cpu_prefix(src_va, if is_cb { bw } else { (bw - dst_offset).min(max_len) });
    if avail == 0 {
        return desc.ByteWidth;
    }
    if is_cb && dst_offset != 0 {
        return desc.ByteWidth;
    }
    let copy_len = if is_cb {
        bw.min(avail)
    } else {
        (bw - dst_offset).min(avail).min(max_len)
    };
    if copy_len == 0 {
        return desc.ByteWidth;
    }
    if desc.Usage == D3D11_USAGE_DEFAULT {
        if is_cb { placement_cache::invalidate(pc_res); } else { memexport::overwritten(pc_res); }
        STAT_SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        let upd: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D11BoxRaw, *const c_void, u32, u32) =
            std::mem::transmute(pc_slot(inner, 48));
        if is_cb {
            STAT_SYNC_BYTES.fetch_add(bw as u64, Ordering::Relaxed);
            if avail >= bw {
                upd(inner, pc_res, 0, ptr::null(), src_va, 0, 0);
            } else if bw <= 65536 {
                let mut padded = [0u8; 65536];
                ptr::copy_nonoverlapping(src_va as *const u8, padded.as_mut_ptr(), copy_len);
                upd(inner, pc_res, 0, ptr::null(), padded.as_ptr() as *const c_void, 0, 0);
            }
        } else if dst_offset == 0 && copy_len == bw {
            STAT_SYNC_BYTES.fetch_add(bw as u64, Ordering::Relaxed);
            upd(inner, pc_res, 0, ptr::null(), src_va, 0, 0);
        } else {
            STAT_SYNC_BYTES.fetch_add(copy_len as u64, Ordering::Relaxed);
            let dst_box = D3D11BoxRaw {
                left: dst_offset as u32,
                top: 0,
                front: 0,
                right: (dst_offset + copy_len) as u32,
                bottom: 1,
                back: 1,
            };
            upd(inner, pc_res, 0, &dst_box, src_va, 0, 0);
        }
    } else if desc.Usage.0 == 2 && dst_offset == 0 {
        // D3D11_USAGE_DYNAMIC: Map(WRITE_DISCARD = 4) -> memcpy -> Unmap
        let map_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
            std::mem::transmute(pc_slot(inner, 14));
        let mut mapped = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
        if map_fn(inner, pc_res, 0, 4, 0, &mut mapped) >= 0 && !mapped.p_data.is_null() {
            ptr::copy_nonoverlapping(src_va as *const u8, mapped.p_data, copy_len);
            let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
                std::mem::transmute(pc_slot(inner, 15));
            unmap_fn(inner, pc_res, 0);
        }
    }
    desc.ByteWidth
}

/// Syncs CPU memory (`va_override` or `child.placement_va`) into a PC D3D11 buffer.
/// Safe for both `DEFAULT` (via `UpdateSubresource`) and `DYNAMIC` (via `Map(WRITE_DISCARD)`).
unsafe fn sync_placement_buffer(
    inner: *mut c_void,
    child_ptr: *mut c_void,
    va_override: *const c_void,
    max_slice: usize,
) -> u32 {
    if child_kind_of(child_ptr) != Some(ChildKind::Resource) {
        return 0;
    }
    let child = &*(child_ptr as *const D3D11ChildObj);
    let va = if !va_override.is_null() {
        va_override
    } else {
        child.placement_va as *const c_void
    };
    sync_known_placement_buffer(inner, child, va, max_slice)
}

// Both callers have already identified the resource and resolved the source address.
#[inline]
unsafe fn sync_known_placement_buffer(
    inner: *mut c_void, child: &D3D11ChildObj, va: *const c_void, max_slice: usize,
) -> u32 {
    if child.placement_fast_ok != 0
        && va == child.placement_va as *const c_void
        && child.placement_size > 0
        && max_slice >= child.placement_size as usize
    {
        memexport::before_cpu_read(va as usize, child.placement_size as usize);
        if placement_cache::unchanged(inner, child, va) {
            return child.placement_size;
        }
        STAT_SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        STAT_SYNC_BYTES.fetch_add(child.placement_size as u64, Ordering::Relaxed);
        let upd: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D11BoxRaw, *const c_void, u32, u32) =
            std::mem::transmute(pc_slot(inner, 48));
        memexport::overwritten(child.inner);
        upd(inner, child.inner, 0, ptr::null(), va, 0, 0);
        return child.placement_size;
    }
    sync_pc_buffer_range(inner, child.inner, va, 0, max_slice)
}

/// Syncs CPU memory `va` into the underlying PC buffer of a placement SRV/UAV view.
unsafe fn sync_placement_view_buffer(inner: *mut c_void, view_ptr: *mut c_void, va: *const c_void) {
    if child_kind_of(view_ptr) != Some(ChildKind::View) || va.is_null() {
        return;
    }
    let pc_view = (*(view_ptr as *const D3D11ChildObj)).inner;
    if pc_view.is_null() {
        return;
    }
    let get_res: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) =
        std::mem::transmute(pc_slot(pc_view, 7));
    let mut pc_res: *mut c_void = ptr::null_mut();
    get_res(pc_view, &mut pc_res);
    if !pc_res.is_null() {
        let _ = sync_pc_buffer_range(inner, pc_res, va, 0, usize::MAX);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(pc_res, 2));
        rel(pc_res);
    }
}

use std::collections::{HashMap, HashSet, VecDeque};

static LIVE_CHILD_WRAPS: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();

#[inline]
fn register_live_child(p: *mut c_void) {
    if !p.is_null() {
        LIVE_CHILD_WRAPS
            .get_or_init(|| Mutex::new(HashSet::new()))
            .lock()
            .unwrap()
            .insert(p as usize);
    }
}

#[inline]
fn unregister_live_child(p: *mut c_void) {
    if let Some(set) = LIVE_CHILD_WRAPS.get() {
        set.lock().unwrap().remove(&(p as usize));
    }
}

#[inline]
fn is_live_child(p: *mut c_void) -> bool {
    !p.is_null()
        && LIVE_CHILD_WRAPS
            .get()
            .is_some_and(|set| set.lock().unwrap().contains(&(p as usize)))
}

/// The wrapper that a view descriptor names beside its host view `srv`: the view itself, or the
/// resource it was composed from. The title can keep a descriptor longer than the wrapper, and
/// another object can have its address by then. Null if it is gone or doesn't belong to `srv`.
unsafe fn view_owner(wrap: *mut c_void, srv: *mut c_void) -> *mut c_void {
    if !is_live_child(wrap) { return ptr::null_mut(); }
    let child = &*(wrap as *const D3D11ChildObj);
    let inner = child_inner_slot(child).load(Ordering::Acquire);
    let owns = match child_kind_of(wrap) {
        Some(ChildKind::View) => inner == srv,
        Some(ChildKind::Resource) => child.default_pc_srv.load(Ordering::Acquire) == srv as usize || {
            let get_res: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) = std::mem::transmute(pc_slot(srv, 7));
            let mut res = RetainedPc(ptr::null_mut());
            get_res(srv, &mut res.0);
            !inner.is_null() && res.as_ptr() == inner
        },
        _ => false,
    };
    if owns { wrap } else { ptr::null_mut() }
}

struct SrvLifetimePool {
    quarantine: VecDeque<usize>,
    evicted: HashSet<usize>,
}

static SRV_POOL: OnceLock<Mutex<SrvLifetimePool>> = OnceLock::new();
const SRV_QUARANTINE_CAP: usize = 4096;

#[inline]
fn register_pc_srv(pc_srv: *mut c_void) {
    if !pc_srv.is_null() {
        let pool = SRV_POOL.get_or_init(|| {
            Mutex::new(SrvLifetimePool {
                quarantine: VecDeque::new(),
                evicted: HashSet::new(),
            })
        });
        pool.lock().unwrap().evicted.remove(&(pc_srv as usize));
    }
}

#[inline]
fn is_live_pc_srv(pc_srv: *mut c_void) -> bool {
    if pc_srv.is_null() {
        return false;
    }
    SRV_POOL
        .get()
        .map_or(true, |pool| !pool.lock().unwrap().evicted.contains(&(pc_srv as usize)))
}

/// Defers `IUnknown::Release` on a PC `ID3D11ShaderResourceView` through a bounded
/// quarantine so inline CE-RAM descriptors copied out of Xbox One SRV wrappers remain
/// valid across the release-before-draw pattern used by retail D3D11.X command encoders.
unsafe fn defer_release_pc_srv(pc_srv: *mut c_void) {
    if pc_srv.is_null() {
        return;
    }
    let to_release = {
        let pool = SRV_POOL.get_or_init(|| {
            Mutex::new(SrvLifetimePool {
                quarantine: VecDeque::new(),
                evicted: HashSet::new(),
            })
        });
        let mut g = pool.lock().unwrap();
        g.quarantine.push_back(pc_srv as usize);
        if g.quarantine.len() > SRV_QUARANTINE_CAP {
            let old = g.quarantine.pop_front().unwrap();
            if !g.quarantine.contains(&old) {
                g.evicted.insert(old);
            }
            Some(old as *mut c_void)
        } else {
            None
        }
    };
    if let Some(old) = to_release {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(pc_slot(old, 2));
        rel(old);
    }
}

/// Views of the raw descriptor caches that wait for their release. The guest never had their
/// addresses, so they must not take places in `SRV_POOL` and push out views that guest
/// descriptors still name.
struct RetiredViews(VecDeque<usize>);

static RETIRED_VIEWS: Mutex<RetiredViews> = Mutex::new(RetiredViews(VecDeque::new()));
/// Leaves time for a caller that is about to bind the view it just got.
const RETIRED_VIEWS_CAP: usize = 256;

impl RetiredViews {
    /// Adds a view and returns the one to release now.
    fn push(&mut self, pc_srv: usize) -> Option<usize> {
        self.0.push_back(pc_srv);
        if self.0.len() > RETIRED_VIEWS_CAP { self.0.pop_front() } else { None }
    }
}

unsafe fn retire_cached_pc_srv(pc_srv: *mut c_void) {
    if pc_srv.is_null() {
        return;
    }
    export_skip::forget_buffer(pc_srv);
    let old = RETIRED_VIEWS.lock().unwrap().push(pc_srv as usize);
    if let Some(old) = old {
        let old = old as *mut c_void;
        // Another thread could have filled it since. The next view may get the same address.
        export_skip::forget_buffer(old);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(old, 2));
        rel(old);
    }
}

unsafe fn wrap_child(inner: *mut c_void, kind: ChildKind, dev_wrapper: *mut c_void) -> *mut c_void {
    if inner.is_null() {
        return ptr::null_mut();
    }
    if is_std_d3d11() {
        return inner;
    }
    new_child(inner, kind, dev_wrapper, None)
}

/// Wraps a shader whose host object is created on first use.
unsafe fn wrap_lazy_shader(
    pc_dev: *mut c_void, pc_slot: usize, bytecode: Box<[u8]>, dev_wrapper: *mut c_void,
) -> *mut c_void {
    let lazy = LazyShader { pc_dev, pc_slot, bytecode: Mutex::new(Some(bytecode)) };
    new_child(ptr::null_mut(), ChildKind::State, dev_wrapper, Some(Box::new(lazy)))
}

/// Creates the variant of a converted shader for `constant_ring`'s buffer. The shader as it
/// came is compiled when something needs it, so that the title doesn't wait for both.
/// Null if there is no such variant.
unsafe fn create_table_shader(
    this: *mut c_void, slot: usize, bc: *const c_void, len: usize, class_linkage: *mut c_void,
) -> *mut c_void {
    if !is_abi_v2() || is_std_d3d11() || bc.is_null() || !class_linkage.is_null() {
        return ptr::null_mut();
    }
    let bytes = std::slice::from_raw_parts(bc as *const u8, len);
    let Some(patched) = super::d3d11x_dxbc::rewrite_table_to_buffer(bytes) else { return ptr::null_mut() };
    let dev = (*(this as *const D3D11DeviceXObj)).inner;
    let create: unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(dev, slot));
    let mut pc = ptr::null_mut();
    if create(dev, patched.as_ptr().cast(), patched.len(), ptr::null_mut(), &mut pc) < 0 || pc.is_null() {
        return ptr::null_mut();
    }
    let w = wrap_lazy_shader(dev, slot, bytes.into(), this);
    (*(w as *mut D3D11ChildObj)).table_shader = RetainedPc(pc);
    w
}

/// Host shader of a new wrapper, without a compile of the one that waits for its first use.
unsafe fn first_host_shader(w: *mut c_void) -> *mut c_void {
    let child = &*(w as *const D3D11ChildObj);
    if child.table_shader.as_ptr().is_null() { child.inner } else { child.table_shader.as_ptr() }
}

unsafe fn new_child(
    inner: *mut c_void, kind: ChildKind, dev_wrapper: *mut c_void, lazy: Option<Box<LazyShader>>,
) -> *mut c_void {
    let v2 = is_abi_v2();
    let vtbl = match (kind, v2) {
        (ChildKind::Resource, false) => child_res_vtbl(),
        (ChildKind::View, false) => child_view_vtbl(),
        (ChildKind::State, false) => child_state_vtbl(),
        (ChildKind::Resource, true) => child_res_vtbl_v2(),
        (ChildKind::View, true) => child_view_vtbl_v2(),
        (ChildKind::State, true) => child_state_vtbl_v2(),
    };
    let dev = if dev_wrapper.is_null() {
        LAST_DEV_WRAPPER.load(Ordering::Acquire) as *mut c_void
    } else {
        dev_wrapper
    };
    let w = Box::into_raw(Box::new(D3D11ChildObj {
        vtbl,
        refs: AtomicU32::new(1),
        kind: kind as u32,
        dev_wrapper: dev,
        inner,
        xbox_data: [0u64; 12],
        placement_va: ptr::null_mut(),
        placement_size: 0,
        placement_bind: 0,
        sc_owner: ptr::null_mut(),
        default_pc_srv: AtomicUsize::new(0),
        view_w: 0,
        view_h: 0,
        view_ms: 0,
        has_cb_sizes: 0,
        placement_fast_ok: 0,
        view_owns_res_ref: 0,
        mem_export: 0,
        cb_sizes: [0; 14],
        view_bind: 0,
        pending_texture: None,
        placement_context: ptr::null_mut(),
        vertex_upload: None,
        dma_written: AtomicBool::new(false),
        trident_data: Mutex::default(),
        inline_tail: [0; 0x28],
        lazy,
        cs_uav_mask: 0,
        views: None,
        table_shader: RetainedPc(ptr::null_mut()),
    })) as *mut c_void;
    register_live_child(w);
    w
}

#[inline(always)]
unsafe fn unwrap_pc_child(p: *mut c_void) -> *mut c_void {
    if p.is_null() {
        return ptr::null_mut();
    }
    let v = *(p as *const usize);
    if v == child_res_vtbl() as *const _ as usize
        || v == child_view_vtbl() as *const _ as usize
        || v == child_state_vtbl() as *const _ as usize
        || v == child_res_vtbl_v2() as *const _ as usize
        || v == child_view_vtbl_v2() as *const _ as usize
        || v == child_state_vtbl_v2() as *const _ as usize
    {
        child_pc(p)
    } else {
        p
    }
}

#[inline(always)]
unsafe fn unwrap_pc_array<'a>(
    arr: *const *mut c_void,
    count: usize,
    scratch: &'a mut [*mut c_void; 128],
) -> *const *mut c_void {
    if arr.is_null() || count == 0 {
        return arr;
    }
    let n = count.min(scratch.len());
    for i in 0..n {
        scratch[i] = unwrap_pc_child(*arr.add(i));
    }
    scratch.as_ptr()
}

unsafe extern "system" fn child_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    let obj = &*(this as *mut D3D11ChildObj);
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IGRAPHICS_UNKNOWN {
        child_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    let inner = child_pc(this);
    if inner.is_null() {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 0));
    let mut pc_out: *mut c_void = ptr::null_mut();
    let hr = qi(inner, riid, &mut pc_out);
    if hr >= 0 && !pc_out.is_null() {
        if pc_out == inner {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(pc_out, 2));
            rel(pc_out);
            child_add_ref(this);
            *ppv = this;
        } else {
            let kind = match obj.kind {
                0 => ChildKind::Resource,
                1 => ChildKind::View,
                _ => ChildKind::State,
            };
            *ppv = wrap_child(pc_out, kind, obj.dev_wrapper);
        }
    } else {
        *ppv = ptr::null_mut();
    }
    hr
}

unsafe extern "system" fn child_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut D3D11ChildObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn child_release(this: *mut c_void) -> u32 {
    let obj = this as *mut D3D11ChildObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        unregister_live_child(this);
        if !(*obj).sc_owner.is_null() {
            let sc = &*((*obj).sc_owner as *const DxgiSwapChain1Obj);
            if sc.magic == SWAPCHAIN_WRAPPER_MAGIC {
                if let Ok(mut list) = sc.buf_wrappers.lock() {
                    list.retain(|&p| p != this as usize);
                }
            }
            (*obj).sc_owner = ptr::null_mut();
        }
        let srv = (*obj).default_pc_srv.swap(0, Ordering::AcqRel) as *mut c_void;
        if !srv.is_null() {
            defer_release_pc_srv(srv);
        }
        // A deferred shader that was never used has no host object to release.
        let inner = child_inner_slot(obj).load(Ordering::Acquire);
        if (*obj).xbox_data[2] == DESC_SRV_MAGIC || (*obj).xbox_data[2] == DESC_UAV_MAGIC {
            defer_release_pc_srv(inner);
        } else if !inner.is_null() {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(inner, 2));
            rel(inner);
        }
        if (*obj).view_owns_res_ref != 0 {
            let res_wrap = (*obj).xbox_data[0] as usize as *mut c_void;
            if !res_wrap.is_null() {
                child_release(res_wrap);
            }
        }
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn child_get_device(this: *mut c_void, out: *mut *mut c_void) {
    if !out.is_null() {
        let obj = &*(this as *mut D3D11ChildObj);
        if !obj.dev_wrapper.is_null() {
            dev_add_ref(obj.dev_wrapper);
        }
        *out = obj.dev_wrapper;
    }
}

unsafe extern "system" fn child_get_private_data(this: *mut c_void, g: *const Guid, sz: *mut u32, data: *mut c_void) -> HRESULT {
    let inner = child_pc(this);
    if inner.is_null() {
        return crate::util::E_FAIL;
    }
    let f: unsafe extern "system" fn(*mut c_void, *const Guid, *mut u32, *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 4));
    f(inner, g, sz, data)
}

unsafe extern "system" fn child_set_private_data(this: *mut c_void, g: *const Guid, sz: u32, data: *const c_void) -> HRESULT {
    let inner = child_pc(this);
    if inner.is_null() {
        return crate::util::E_FAIL;
    }
    let f: unsafe extern "system" fn(*mut c_void, *const Guid, u32, *const c_void) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 5));
    f(inner, g, sz, data)
}

unsafe extern "system" fn child_set_private_data_iface(this: *mut c_void, g: *const Guid, data: *const c_void) -> HRESULT {
    let inner = child_pc(this);
    if inner.is_null() {
        return crate::util::E_FAIL;
    }
    let f: unsafe extern "system" fn(*mut c_void, *const Guid, *const c_void) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 6));
    f(inner, g, data)
}

unsafe extern "system" fn child_noop(_: *mut c_void, _: usize, _: usize, _: usize) -> HRESULT { S_OK }

// Resource-specific slots (Xbox 8..12 -> PC 7..10, skipping Xbox slot 11 GetDescriptor)
unsafe extern "system" fn res_get_type(this: *mut c_void, dim: *mut u32) {
    let obj = &*(this as *mut D3D11ChildObj);
    let f: unsafe extern "system" fn(*mut c_void, *mut u32) = std::mem::transmute(pc_slot(obj.inner, 7));
    f(obj.inner, dim);
}
unsafe extern "system" fn res_set_evict(this: *mut c_void, prio: u32) {
    let obj = &*(this as *mut D3D11ChildObj);
    let f: unsafe extern "system" fn(*mut c_void, u32) = std::mem::transmute(pc_slot(obj.inner, 8));
    f(obj.inner, prio);
}
unsafe extern "system" fn res_get_evict(this: *mut c_void) -> u32 {
    let obj = &*(this as *mut D3D11ChildObj);
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(obj.inner, 9));
    f(obj.inner)
}
unsafe extern "system" fn res_get_descriptor(this: *mut c_void, out: *mut u8) {
    if !out.is_null() {
        ptr::write_unaligned(out as *mut u64, DESC_RES_MAGIC);
        ptr::write_unaligned(out.add(8) as *mut u64, this as usize as u64);
        ptr::write_unaligned(out.add(16) as *mut u64, 0);
        ptr::write_unaligned(out.add(24) as *mut u64, 0);
    }
}
unsafe extern "system" fn res_get_desc(this: *mut c_void, desc: *mut c_void) {
    let obj = &*(this as *mut D3D11ChildObj);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) = std::mem::transmute(pc_slot(obj.inner, 10));
    f(obj.inner, desc);
}

// View-specific slots (Xbox 8 = GetResource -> PC 7, Xbox 9 = GetDesc -> PC 8)
unsafe extern "system" fn view_get_resource(this: *mut c_void, out: *mut *mut c_void) {
    if out.is_null() {
        return;
    }
    let obj = &*(this as *mut D3D11ChildObj);
    let f: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) =
        std::mem::transmute(pc_slot(obj.inner, 7));
    let mut pc_res: *mut c_void = ptr::null_mut();
    f(obj.inner, &mut pc_res);
    *out = wrap_child(pc_res, ChildKind::Resource, obj.dev_wrapper);
}
unsafe extern "system" fn view_get_desc(this: *mut c_void, desc: *mut c_void) {
    let obj = &*(this as *mut D3D11ChildObj);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) = std::mem::transmute(pc_slot(obj.inner, 8));
    f(obj.inner, desc);
}

// State-specific slot (Xbox 8 = GetDesc -> PC 7)
unsafe extern "system" fn state_get_desc(this: *mut c_void, desc: *mut c_void) {
    let inner = child_pc(this);
    if inner.is_null() {
        return;
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) = std::mem::transmute(pc_slot(inner, 7));
    f(inner, desc);
}

fn child_res_vtbl() -> &'static [usize; 16] {
    static V: std::sync::OnceLock<[usize; 16]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [child_noop as usize; 16];
        s[0] = child_qi as usize;
        s[1] = child_add_ref as usize;
        s[2] = child_release as usize;
        s[3] = child_get_device as usize;
        s[4] = child_get_private_data as usize;
        s[5] = child_set_private_data as usize;
        s[6] = child_set_private_data_iface as usize;
        s[7] = child_noop as usize; // SetPrivateDataInterfaceGraphics
        s[8] = res_get_type as usize;
        s[9] = res_set_evict as usize;
        s[10] = res_get_evict as usize;
        s[11] = res_get_descriptor as usize;
        s[12] = res_get_desc as usize;
        s
    })
}

fn child_view_vtbl() -> &'static [usize; 16] {
    static V: std::sync::OnceLock<[usize; 16]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [child_noop as usize; 16];
        s[0] = child_qi as usize;
        s[1] = child_add_ref as usize;
        s[2] = child_release as usize;
        s[3] = child_get_device as usize;
        s[4] = child_get_private_data as usize;
        s[5] = child_set_private_data as usize;
        s[6] = child_set_private_data_iface as usize;
        s[7] = child_noop as usize; // SetPrivateDataInterfaceGraphics
        s[8] = view_get_resource as usize;
        s[9] = view_get_desc as usize;
        s
    })
}

fn child_state_vtbl() -> &'static [usize; 16] {
    static V: std::sync::OnceLock<[usize; 16]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [child_noop as usize; 16];
        s[0] = child_qi as usize;
        s[1] = child_add_ref as usize;
        s[2] = child_release as usize;
        s[3] = child_get_device as usize;
        s[4] = child_get_private_data as usize;
        s[5] = child_set_private_data as usize;
        s[6] = child_set_private_data_iface as usize;
        s[7] = child_noop as usize; // SetPrivateDataInterfaceGraphics
        s[8] = state_get_desc as usize;
        s
    })
}

// ABI v2+ (6.2.13004+): ID3D11DeviceChild adds SetName(LPCWSTR) at slot 8 (+1 shift vs v1)
fn child_res_vtbl_v2() -> &'static [usize; 16] {
    static V: std::sync::OnceLock<[usize; 16]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [child_noop as usize; 16];
        s[0] = child_qi as usize;
        s[1] = child_add_ref as usize;
        s[2] = child_release as usize;
        s[3] = child_get_device as usize;
        s[4] = child_get_private_data as usize;
        s[5] = child_set_private_data as usize;
        s[6] = child_set_private_data_iface as usize;
        s[7] = child_noop as usize; // SetPrivateDataInterfaceGraphics
        s[8] = child_noop as usize; // SetName
        s[9] = res_get_type as usize;
        s[10] = res_set_evict as usize;
        s[11] = res_get_evict as usize;
        s[12] = res_get_descriptor as usize;
        s[13] = res_get_desc as usize;
        s
    })
}

fn child_view_vtbl_v2() -> &'static [usize; 16] {
    static V: std::sync::OnceLock<[usize; 16]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [child_noop as usize; 16];
        s[0] = child_qi as usize;
        s[1] = child_add_ref as usize;
        s[2] = child_release as usize;
        s[3] = child_get_device as usize;
        s[4] = child_get_private_data as usize;
        s[5] = child_set_private_data as usize;
        s[6] = child_set_private_data_iface as usize;
        s[7] = child_noop as usize; // SetPrivateDataInterfaceGraphics
        s[8] = child_noop as usize; // SetName
        s[9] = view_get_resource as usize;
        s[10] = view_get_desc as usize;
        s
    })
}

fn child_state_vtbl_v2() -> &'static [usize; 16] {
    static V: std::sync::OnceLock<[usize; 16]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [child_noop as usize; 16];
        s[0] = child_qi as usize;
        s[1] = child_add_ref as usize;
        s[2] = child_release as usize;
        s[3] = child_get_device as usize;
        s[4] = child_get_private_data as usize;
        s[5] = child_set_private_data as usize;
        s[6] = child_set_private_data_iface as usize;
        s[7] = child_noop as usize; // SetPrivateDataInterfaceGraphics
        s[8] = child_noop as usize; // SetName
        s[9] = state_get_desc as usize;
        s
    })
}

// ---------------------------------------------------------------------------------------
// DXGISwapChain1Wrapper (Xbox One IDXGIObject +1 shift: Present @ 9, GetBuffer @ 10, ...)
// ---------------------------------------------------------------------------------------

const SWAPCHAIN_WRAPPER_MAGIC: u64 = 0x5543_4C53_4331_3158; // "UCLSC11X"

// All live CoreWindow wrappers for one HWND must agree before the first native
// swap chain is created. Keep no strong references after the last wrapper drops.
struct SwapWindow {
    hwnd: usize,
    blt: OnceLock<bool>,
}

impl SwapWindow {
    fn use_blt(&self) -> bool {
        *self.blt.get_or_init(|| false)
    }
}

fn register_swap_window(
    windows: &Mutex<Vec<Weak<SwapWindow>>>, hwnd: usize, forced: Option<bool>,
) -> Option<Arc<SwapWindow>> {
    let mut windows = windows.lock().unwrap();
    windows.retain(|w| w.strong_count() != 0);
    if let Some(window) = windows.iter().filter_map(Weak::upgrade).find(|w| w.hwnd == hwnd) {
        // First native use can race this request. Never compete for its flip slot
        // or let a stereo request claim the slot of a pending chain.
        if forced == Some(false) || !*window.blt.get_or_init(|| true) {
            return None;
        }
        return Some(window);
    }
    let window = Arc::new(SwapWindow { hwnd, blt: OnceLock::new() });
    if let Some(blt) = forced {
        let _ = window.blt.set(blt);
    }
    windows.push(Arc::downgrade(&window));
    Some(window)
}

struct HostSwapChain {
    native: OnceLock<Result<RetainedPc, HRESULT>>,
    factory: RetainedPc,
    device: RetainedPc,
    window: Arc<SwapWindow>,
    guest: DXGI_SWAP_CHAIN_DESC1,
}

impl HostSwapChain {
    unsafe fn get(&self) -> Result<*mut c_void, HRESULT> {
        match self.native.get_or_init(|| create_host_swap_chain(self)) {
            Ok(chain) => Ok(chain.as_ptr()),
            Err(hr) => Err(*hr),
        }
    }
}

#[repr(C)]
struct DxgixPresentArrayParams {
    disable: u32,
    use_previous_buffer: u32,
    src_left: i32,
    src_top: i32,
    src_right: i32,
    src_bottom: i32,
    dst_x: i32,
    dst_y: i32,
    scale_vert: f32,
    scale_horz: f32,
    cookie: u64,
    flags: u32,
    _pad: u32,
}

const _: () = assert!(std::mem::size_of::<DxgixPresentArrayParams>() == 0x38);
const _: () = assert!(std::mem::offset_of!(DxgixPresentArrayParams, src_left) == 0x08);
const _: () = assert!(std::mem::offset_of!(DxgixPresentArrayParams, dst_x) == 0x18);
const _: () = assert!(std::mem::offset_of!(DxgixPresentArrayParams, scale_vert) == 0x20);
const _: () = assert!(std::mem::offset_of!(DxgixPresentArrayParams, scale_horz) == 0x24);

/// Validated strict sub-rect to crop from the proxy texture when the presenter scales it to fill the output.
fn present_crop(p: &DxgixPresentArrayParams, out_w: u32, out_h: u32) -> Option<(u32, u32, u32, u32)> {
    if p.disable != 0 || p.use_previous_buffer != 0 || p.dst_x != 0 || p.dst_y != 0 {
        return None;
    }
    if p.src_left < 0 || p.src_top < 0 || p.src_right <= p.src_left || p.src_bottom <= p.src_top {
        return None;
    }
    let (l, t, r, b) = (p.src_left as u32, p.src_top as u32, p.src_right as u32, p.src_bottom as u32);
    if r > out_w || b > out_h {
        return None;
    }
    let (w, h) = (r - l, b - t);
    if l == 0 && t == 0 && w == out_w && h == out_h {
        return None;
    }
    if !p.scale_horz.is_finite() || !p.scale_vert.is_finite() || p.scale_horz <= 0.0 || p.scale_vert <= 0.0 {
        return None;
    }
    if (w as f32 * p.scale_horz - out_w as f32).abs() > 1.0
        || (h as f32 * p.scale_vert - out_h as f32).abs() > 1.0
    {
        return None;
    }
    Some((l, t, w, h))
}

#[inline]
fn pack_size(w: u32, h: u32) -> u64 {
    ((w as u64) << 32) | (h as u64)
}

#[inline]
fn unpack_size(v: u64) -> (u32, u32) {
    ((v >> 32) as u32, v as u32)
}

#[repr(C)]
struct DxgiSwapChain1Obj {
    vtbl: *const [usize; 32],
    refs: AtomicU32,
    _pad: u32,
    magic: u64,
    host: HostSwapChain,
    dev_wrapper: *mut c_void, // owning D3D11DeviceXObj
    proxy_tex: AtomicUsize,   // proxy PC ID3D11Texture2D handed out by GetBuffer
    proxy_size: AtomicU64,    // guest-visible proxy (width << 32 | height)
    host_size: AtomicU64,     // current host backbuffer (width << 32 | height)
    buf_wrappers: std::sync::Mutex<Vec<usize>>, // live D3D11ChildObj* pointing to proxy_tex
}

unsafe fn sc_make_proxy_tex(dev_wrapper: *mut c_void, w: u32, h: u32, fmt: u32) -> *mut c_void {
    if dev_wrapper.is_null() {
        return ptr::null_mut();
    }
    let pc_dev = unwrap_pc_device(dev_wrapper);
    if pc_dev.is_null() {
        return ptr::null_mut();
    }
    let desc = D3D11_TEXTURE2D_DESC {
        Width: w.max(1),
        Height: h.max(1),
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT(fmt as i32),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: 0x20 | 0x08, // D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let f: unsafe extern "system" fn(*mut c_void, *const D3D11_TEXTURE2D_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(pc_dev, 5));
    let mut tex: *mut c_void = ptr::null_mut();
    let hr = f(pc_dev, &desc, ptr::null(), &mut tex);
    if hr < 0 {
        crate::xlog_warn!("d3d11x: sc_make_proxy_tex({w}x{h}, fmt={fmt}) failed hr={:#x}", hr as u32);
        ptr::null_mut()
    } else {
        tex
    }
}

unsafe fn sc_blit_proxy_to_backbuffer(
    obj: &DxgiSwapChain1Obj,
    inner: *mut c_void,
    params: Option<&DxgixPresentArrayParams>,
) {
    if !obj.dev_wrapper.is_null() {
        let dev = &*(obj.dev_wrapper as *const D3D11DeviceXObj);
        if !dev.ctx_wrapper.is_null() {
            memexport::flushed(dev.ctx_wrapper);
        }
    }
    let proxy = obj.proxy_tex.load(Ordering::Acquire) as *mut c_void;
    if proxy.is_null() || obj.dev_wrapper.is_null() {
        return;
    }
    let dev = &*(obj.dev_wrapper as *const D3D11DeviceXObj);
    if dev.ctx_wrapper.is_null() {
        return;
    }
    let (pw, ph) = unpack_size(obj.proxy_size.load(Ordering::Acquire));
    let crop = if pw > 0 && ph > 0 { params.and_then(|p| present_crop(p, pw, ph)) } else { None };
    let (want_w, want_h) = crop.map_or((pw, ph), |(_, _, w, h)| (w, h));
    let (mut hw, mut hh) = unpack_size(obj.host_size.load(Ordering::Acquire));
    // Host blt-model chains ignore SetSourceSize; match the host buffer to the crop
    // and let DXGI_SCALING_STRETCH fill the window.
    if want_w > 0 && want_h > 0 && (want_w != hw || want_h != hh) {
        let resize: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32) -> HRESULT =
            std::mem::transmute(pc_slot(inner, 13));
        let hr = resize(inner, 0, want_w, want_h, 0, 0);
        if hr >= 0 {
            obj.host_size.store(pack_size(want_w, want_h), Ordering::Release);
            hw = want_w;
            hh = want_h;
        } else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                crate::xlog_warn!(
                    "d3d11x: host swapchain crop resize ({want_w}x{want_h}) failed hr={:#x}; using 1:1 copy",
                    hr as u32
                );
            });
        }
    }
    let imm_ctx = ctx_inner(dev.ctx_wrapper);
    let get_buf: unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 9));
    let mut pc_bb: *mut c_void = ptr::null_mut();
    let hr = get_buf(inner, 0, &IID_ID3D11_TEXTURE2D, &mut pc_bb);
    if hr >= 0 && !pc_bb.is_null() {
        if let Some((l, t, w, h)) = crop.filter(|&(_, _, w, h)| hw == w && hh == h) {
            let src_box = D3D11BoxRaw { left: l, top: t, front: 0, right: l + w, bottom: t + h, back: 1 };
            let copy_sub: unsafe extern "system" fn(
                *mut c_void, *mut c_void, u32, u32, u32, u32, *mut c_void, u32, *const D3D11BoxRaw,
            ) = std::mem::transmute(pc_slot(imm_ctx, 46));
            copy_sub(imm_ctx, pc_bb, 0, 0, 0, 0, proxy, 0, &src_box);
        } else {
            let copy: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute(pc_slot(imm_ctx, 47));
            copy(imm_ctx, pc_bb, proxy);
        }
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(pc_slot(pc_bb, 2));
        rel(pc_bb);
    }
}

unsafe fn wrap_dxgi_swapchain1(host: HostSwapChain, dev_wrapper: *mut c_void, w: u32, h: u32, fmt: u32) -> *mut c_void {
    let dev = if dev_wrapper.is_null() {
        LAST_DEV_WRAPPER.load(Ordering::Acquire) as *mut c_void
    } else {
        dev_wrapper
    };
    if !dev.is_null() {
        dev_add_ref(dev);
    }
    let proxy = sc_make_proxy_tex(dev, w, h, fmt);
    let wh = pack_size(w.max(1), h.max(1));
    Box::into_raw(Box::new(DxgiSwapChain1Obj {
        vtbl: if is_dxgi_zero_shift() { dxgi_swapchain1_vtbl_v2() } else { dxgi_swapchain1_vtbl() },
        refs: AtomicU32::new(1),
        _pad: 0,
        magic: SWAPCHAIN_WRAPPER_MAGIC,
        host,
        dev_wrapper: dev,
        proxy_tex: AtomicUsize::new(proxy as usize),
        proxy_size: AtomicU64::new(wh),
        host_size: AtomicU64::new(wh),
        buf_wrappers: std::sync::Mutex::new(Vec::new()),
    })) as *mut c_void
}

unsafe fn swap_chain_wrapper<'a>(p: *mut c_void) -> Option<&'a DxgiSwapChain1Obj> {
    if p.is_null() {
        return None;
    }
    let vt = *(p as *const *const [usize; 32]);
    if !ptr::eq(vt, dxgi_swapchain1_vtbl()) && !ptr::eq(vt, dxgi_swapchain1_vtbl_v2()) {
        return None;
    }
    Some(&*p.cast::<DxgiSwapChain1Obj>())
}

unsafe extern "system" fn sc_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IGRAPHICS_UNKNOWN || g == IID_IDXGI_OBJECT || g == IID_IDXGI_SWAP_CHAIN || g == IID_IDXGI_SWAP_CHAIN1 {
        sc_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    crate::xlog_info!("d3d11x: DXGISwapChain1::QI unknown {g}");
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn sc_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut DxgiSwapChain1Obj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn sc_release(this: *mut c_void) -> u32 {
    let obj = this as *mut DxgiSwapChain1Obj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        if let Ok(mut list) = (*obj).buf_wrappers.lock() {
            for w_addr in list.drain(..) {
                let w = w_addr as *mut D3D11ChildObj;
                (*w).sc_owner = ptr::null_mut();
            }
        }
        let proxy = (*obj).proxy_tex.swap(0, Ordering::AcqRel) as *mut c_void;
        if !proxy.is_null() {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(proxy, 2));
            rel(proxy);
        }
        if !(*obj).dev_wrapper.is_null() {
            dev_release((*obj).dev_wrapper);
        }
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn sc_noop(_: *mut c_void, _: usize, _: usize, _: usize, _: usize, _: usize) -> HRESULT { S_OK }
unsafe fn maybe_dump_proxy_bmp(sc_wrapper: *mut c_void, frame_idx: u32) {
    if !matches!(frame_idx, 30 | 180 | 600 | 1200)
        && !(matches!(frame_idx, 900 | 1050 | 1080 | 1500 | 1800 | 2100 | 2400 | 3000) && d3d11_diag_enabled())
    {
        return;
    }
    let Ok(base) = std::env::var("UCL_D3D11_DUMP_PATH") else {
        return;
    };
    if base.is_empty() || sc_wrapper.is_null() {
        return;
    }
    let Some(obj) = swap_chain_wrapper(sc_wrapper) else { return };
    if obj.dev_wrapper.is_null() {
        return;
    }
    let proxy = obj.proxy_tex.load(Ordering::Acquire) as *mut c_void;
    let pc_dev = unwrap_pc_device(obj.dev_wrapper);
    let dev = &*(obj.dev_wrapper as *const D3D11DeviceXObj);
    if proxy.is_null() || pc_dev.is_null() || dev.ctx_wrapper.is_null() {
        return;
    }
    let imm_ctx = ctx_inner(dev.ctx_wrapper);
    let mut desc: D3D11_TEXTURE2D_DESC = std::mem::zeroed();
    let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) =
        std::mem::transmute(pc_slot(proxy, 10));
    get_desc(proxy, &mut desc);
    if desc.Width == 0 || desc.Height == 0 {
        return;
    }
    let mut stg_desc = desc;
    stg_desc.Usage = windows::Win32::Graphics::Direct3D11::D3D11_USAGE_STAGING;
    stg_desc.BindFlags = 0;
    stg_desc.CPUAccessFlags = 0x20000; // D3D11_CPU_ACCESS_READ
    stg_desc.MiscFlags = 0;
    let create_t2d: unsafe extern "system" fn(*mut c_void, *const D3D11_TEXTURE2D_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(pc_dev, 5));
    let mut stg: *mut c_void = ptr::null_mut();
    if create_t2d(pc_dev, &stg_desc, ptr::null(), &mut stg) < 0 || stg.is_null() {
        return;
    }
    let copy: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
        std::mem::transmute(pc_slot(imm_ctx, 47));
    copy(imm_ctx, stg, proxy);
    let mut mapped = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
    let map_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
        std::mem::transmute(pc_slot(imm_ctx, 14));
    if map_fn(imm_ctx, stg, 0, 1 /* D3D11_MAP_READ */, 0, &mut mapped) >= 0 && !mapped.p_data.is_null() {
        let w = desc.Width as usize;
        let h = desc.Height as usize;
        let is_rgba = matches!(desc.Format.0, 28 | 29);
        let is_rgb10 = desc.Format.0 == 24 && d3d11_diag_enabled();
        let row_bytes = w * 3;
        let pad = (4 - (row_bytes % 4)) % 4;
        let stride = row_bytes + pad;
        let img_bytes = stride * h;
        let file_sz = 54 + img_bytes;
        let mut bmp = Vec::with_capacity(file_sz);
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&(file_sz as u32).to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());
        bmp.extend_from_slice(&54u32.to_le_bytes());
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&(w as i32).to_le_bytes());
        bmp.extend_from_slice(&(h as i32).to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&24u16.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());
        bmp.extend_from_slice(&(img_bytes as u32).to_le_bytes());
        bmp.extend_from_slice(&[0u8; 16]);
        let mut non_black: u64 = 0;
        for y in (0..h).rev() {
            let row = mapped.p_data.add(y * mapped.row_pitch as usize);
            for x in 0..w {
                let p = row.add(x * 4);
                let (b, g, r) = if is_rgb10 {
                    let v = u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]);
                    ((((v >> 20) & 0x3FF) >> 2) as u8, (((v >> 10) & 0x3FF) >> 2) as u8, ((v & 0x3FF) >> 2) as u8)
                } else if is_rgba {
                    (*p.add(2), *p.add(1), *p)
                } else {
                    (*p, *p.add(1), *p.add(2))
                };
                if (r | g | b) > 4 {
                    non_black += 1;
                }
                bmp.push(b);
                bmp.push(g);
                bmp.push(r);
            }
            for _ in 0..pad {
                bmp.push(0);
            }
        }
        let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
            std::mem::transmute(pc_slot(imm_ctx, 15));
        unmap_fn(imm_ctx, stg, 0);
        let path = format!("{base}_{frame_idx}.bmp");
        if std::fs::write(&path, &bmp).is_ok() {
            crate::xlog_info!("d3d11x: dumped frame #{frame_idx} ({w}x{h}, non_black={non_black}) -> {path}");
        }
    }
    let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(stg, 2));
    rel(stg);
}

unsafe extern "system" fn sc_present(this: *mut c_void, sync: u32, flags: u32) -> HRESULT {
    tex_watch::on_frame();
    crate::hle::era_winrt::pump_era_messages();
    let obj = &*(this as *mut DxgiSwapChain1Obj);
    static N: AtomicU32 = AtomicU32::new(0);
    let c = N.fetch_add(1, Ordering::Relaxed);
    if c < 5 {
        crate::xlog_info!("d3d11x: IDXGISwapChain::Present(#{c}, sync={sync}, flags={flags:#x}) ENTER");
    }
    maybe_dump_proxy_bmp(this, c);
    if d3d11_diag_enabled() {
        if DIAG_TRACE_ACTIVE.swap(false, Ordering::Relaxed) {
            diag_flush_pass("present");
            crate::xlog_info!(
                "d3d11x: DIAG frame#{} END slots: s154={} s156={} s158={} s160={} s199={} s200={}",
                c,
                DIAG_S154.load(Ordering::Relaxed),
                DIAG_S156.load(Ordering::Relaxed),
                DIAG_S158.load(Ordering::Relaxed),
                DIAG_S160.load(Ordering::Relaxed),
                DIAG_S199.load(Ordering::Relaxed),
                DIAG_S200.load(Ordering::Relaxed),
            );
        }
        if c % 600 == 599 {
            DIAG_PASS_IDX.store(0, Ordering::Relaxed);
            DIAG_PASS_DRAWS.store(0, Ordering::Relaxed);
            DIAG_PASS_DISPATCH.store(0, Ordering::Relaxed);
            crate::xlog_info!("d3d11x: DIAG frame#{} BEGIN", c + 1);
            DIAG_TRACE_ACTIVE.store(true, Ordering::Relaxed);
        }
    }
    let inner = match obj.host.get() { Ok(inner) => inner, Err(hr) => return hr };
    sc_blit_proxy_to_backbuffer(obj, inner, None);
    let f: unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT = std::mem::transmute(pc_slot(inner, 8));
    let hr = f(inner, sync.min(1), 0);
    if hr == S_OK {
        super::era_winrt::note_present();
    }
    if c < 5 || c % 300 == 0 {
        crate::xlog_info!("d3d11x: IDXGISwapChain::Present(#{c}, sync={sync}, flags={flags:#x}) -> {hr:#x}");
    }
    hr
}
unsafe extern "system" fn sc_get_buffer(this: *mut c_void, buf: u32, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    let obj = &*(this as *mut DxgiSwapChain1Obj);
    let proxy = obj.proxy_tex.load(Ordering::Acquire) as *mut c_void;
    if !proxy.is_null() {
        let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(pc_slot(proxy, 0));
        let mut pc_buf: *mut c_void = ptr::null_mut();
        let hr = qi(proxy, riid, &mut pc_buf);
        if !ppv.is_null() {
            if hr >= 0 && !pc_buf.is_null() {
                let wrap = wrap_child(pc_buf, ChildKind::Resource, obj.dev_wrapper);
                if pc_buf == proxy && !is_std_d3d11() {
                    (*(wrap as *mut D3D11ChildObj)).sc_owner = this;
                    if let Ok(mut list) = obj.buf_wrappers.lock() {
                        list.push(wrap as usize);
                    }
                }
                *ppv = wrap;
            } else {
                *ppv = ptr::null_mut();
            }
        }
        crate::xlog_info!("d3d11x: IDXGISwapChain::GetBuffer(buf={buf} -> proxy) -> hr={hr:#x}");
        return hr;
    }
    let inner = match obj.host.get() { Ok(inner) => inner, Err(hr) => return hr };
    let f: unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 9));
    let pc_idx = 0u32;
    let mut pc_buf: *mut c_void = ptr::null_mut();
    let hr = f(inner, pc_idx, riid, &mut pc_buf);
    if !ppv.is_null() {
        *ppv = if hr >= 0 && !pc_buf.is_null() {
            wrap_child(pc_buf, ChildKind::Resource, obj.dev_wrapper)
        } else {
            ptr::null_mut()
        };
    }
    crate::xlog_info!("d3d11x: IDXGISwapChain::GetBuffer(buf={buf} -> pc={pc_idx}) -> hr={hr:#x}");
    hr
}
unsafe extern "system" fn sc_get_desc(this: *mut c_void, desc: *mut c_void) -> HRESULT {
    let obj = &*(this as *mut DxgiSwapChain1Obj);
    let inner = match obj.host.get() { Ok(inner) => inner, Err(hr) => return hr };
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT = std::mem::transmute(pc_slot(inner, 12));
    let hr = f(inner, desc);
    if hr >= 0 && !desc.is_null() {
        let (pw, ph) = unpack_size(obj.proxy_size.load(Ordering::Acquire));
        if pw > 0 && ph > 0 {
            let dims = desc as *mut u32;
            ptr::write_unaligned(dims, pw);
            ptr::write_unaligned(dims.add(1), ph);
        }
    }
    hr
}
unsafe extern "system" fn sc_resize_buffers(this: *mut c_void, count: u32, w: u32, h: u32, fmt: u32, flags: u32) -> HRESULT {
    let obj = &*(this as *mut DxgiSwapChain1Obj);
    let inner = match obj.host.get() { Ok(inner) => inner, Err(hr) => return hr };
    // Zero preserves one buffer for blt or the existing flip count (at least two).
    let pc_count = if count < 2 || obj.host.window.use_blt() { 0 } else { count };
    let pc_fmt = match fmt {
        29 => 28, // R8G8B8A8_UNORM_SRGB -> R8G8B8A8_UNORM
        91 => 87, // B8G8R8A8_UNORM_SRGB -> B8G8R8A8_UNORM
        93 => 88, // B8G8R8X8_UNORM_SRGB -> B8G8R8X8_UNORM
        other => other,
    };
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 13));
    let hr = f(inner, pc_count, w, h, pc_fmt, 0);
    if hr >= 0 {
        let mut sc_desc: DXGI_SWAP_CHAIN_DESC1 = std::mem::zeroed();
        let gd1: unsafe extern "system" fn(*mut c_void, *mut DXGI_SWAP_CHAIN_DESC1) -> HRESULT =
            std::mem::transmute(pc_slot(inner, 18));
        let (new_w, new_h, new_fmt) = if gd1(inner, &mut sc_desc) >= 0 {
            (sc_desc.Width, sc_desc.Height, sc_desc.Format.0 as u32)
        } else {
            (w.max(1), h.max(1), if pc_fmt == 0 { 28 } else { pc_fmt })
        };
        let wh = pack_size(new_w.max(1), new_h.max(1));
        obj.host_size.store(wh, Ordering::Release);
        let new_proxy = sc_make_proxy_tex(obj.dev_wrapper, new_w, new_h, new_fmt);
        if !new_proxy.is_null() {
            obj.proxy_size.store(wh, Ordering::Release);
            let old_proxy = obj.proxy_tex.swap(new_proxy as usize, Ordering::AcqRel) as *mut c_void;
            if let Ok(list) = obj.buf_wrappers.lock() {
                let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(new_proxy, 1));
                for &w_addr in list.iter() {
                    let wrapper = &mut *(w_addr as *mut D3D11ChildObj);
                    add_ref(new_proxy);
                    let prev_inner = wrapper.inner;
                    wrapper.inner = new_proxy;
                    if !prev_inner.is_null() {
                        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                            std::mem::transmute(pc_slot(prev_inner, 2));
                        rel(prev_inner);
                    }
                }
            }
            if !old_proxy.is_null() {
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(old_proxy, 2));
                rel(old_proxy);
            }
        }
    }
    crate::xlog_info!(
        "d3d11x: IDXGISwapChain::ResizeBuffers(count={count}->{pc_count}, {w}x{h}, fmt={fmt}->{pc_fmt}, flags={flags:#x}) -> hr={:#x}",
        hr as u32
    );
    hr
}
unsafe extern "system" fn sc_get_desc1(this: *mut c_void, desc: *mut c_void) -> HRESULT {
    let obj = &*(this as *mut DxgiSwapChain1Obj);
    let inner = match obj.host.get() { Ok(inner) => inner, Err(hr) => return hr };
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT = std::mem::transmute(pc_slot(inner, 18));
    let hr = f(inner, desc);
    if hr >= 0 && !desc.is_null() {
        let (pw, ph) = unpack_size(obj.proxy_size.load(Ordering::Acquire));
        if pw > 0 && ph > 0 {
            let dims = desc as *mut u32;
            ptr::write_unaligned(dims, pw);
            ptr::write_unaligned(dims.add(1), ph);
        }
    }
    hr
}
unsafe extern "system" fn sc_present1(this: *mut c_void, sync: u32, flags: u32, params: *const c_void) -> HRESULT {
    tex_watch::on_frame();
    crate::hle::era_winrt::pump_era_messages();
    static N: AtomicU32 = AtomicU32::new(0);
    let c = N.fetch_add(1, Ordering::Relaxed);
    if c < 5 {
        crate::xlog_info!("d3d11x: IDXGISwapChain1::Present1(#{c}, sync={sync}, flags={flags:#x}) ENTER");
    }
    maybe_dump_proxy_bmp(this, c);
    if d3d11_diag_enabled() {
        if DIAG_TRACE_ACTIVE.swap(false, Ordering::Relaxed) {
            diag_flush_pass("present");
            crate::xlog_info!(
                "d3d11x: DIAG frame#{} END slots: s154={} s156={} s158={} s160={} s199={} s200={}",
                c,
                DIAG_S154.load(Ordering::Relaxed),
                DIAG_S156.load(Ordering::Relaxed),
                DIAG_S158.load(Ordering::Relaxed),
                DIAG_S160.load(Ordering::Relaxed),
                DIAG_S199.load(Ordering::Relaxed),
                DIAG_S200.load(Ordering::Relaxed),
            );
        }
        if c % 600 == 599 {
            DIAG_PASS_IDX.store(0, Ordering::Relaxed);
            DIAG_PASS_DRAWS.store(0, Ordering::Relaxed);
            DIAG_PASS_DISPATCH.store(0, Ordering::Relaxed);
            crate::xlog_info!("d3d11x: DIAG frame#{} BEGIN", c + 1);
            DIAG_TRACE_ACTIVE.store(true, Ordering::Relaxed);
        }
    }
    let obj = &*(this as *mut DxgiSwapChain1Obj);
    let inner = match obj.host.get() { Ok(inner) => inner, Err(hr) => return hr };
    sc_blit_proxy_to_backbuffer(obj, inner, None);
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const c_void) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 22));
    let hr = f(inner, sync.min(1), 0, params);
    if hr == S_OK {
        super::era_winrt::note_present();
    }
    if c < 5 || c % 300 == 0 {
        crate::xlog_info!("d3d11x: IDXGISwapChain1::Present1(#{c}, sync={sync}, flags={flags:#x}) -> {hr:#x}");
    }
    hr
}

unsafe extern "system" fn sc_get_device(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    let obj = &*(this as *mut DxgiSwapChain1Obj);
    let dev = if !obj.dev_wrapper.is_null() {
        obj.dev_wrapper
    } else {
        LAST_DEV_WRAPPER.load(Ordering::Acquire) as *mut c_void
    };
    if dev.is_null() {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    dev_qi(dev, riid, ppv)
}

fn dxgi_swapchain1_vtbl() -> &'static [usize; 32] {
    static V: std::sync::OnceLock<[usize; 32]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sc_noop as usize; 32];
        s[0] = sc_qi as usize;
        s[1] = sc_add_ref as usize;
        s[2] = sc_release as usize;
        // Xbox One ABI v1 IDXGIObject (+1 shift):
        // 8 = IDXGIDeviceSubObject::GetDevice
        // 9 = Present, 10 = GetBuffer, 13 = GetDesc, 14 = ResizeBuffers, 19 = GetDesc1, 23 = Present1
        s[8] = sc_get_device as usize;
        s[9] = sc_present as usize;
        s[10] = sc_get_buffer as usize;
        s[13] = sc_get_desc as usize;
        s[14] = sc_resize_buffers as usize;
        s[19] = sc_get_desc1 as usize;
        s[23] = sc_present1 as usize;
        s
    })
}

fn dxgi_swapchain1_vtbl_v2() -> &'static [usize; 32] {
    static V: std::sync::OnceLock<[usize; 32]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sc_noop as usize; 32];
        s[0] = sc_qi as usize;
        s[1] = sc_add_ref as usize;
        s[2] = sc_release as usize;
        // Xbox One ABI v2+ IDXGIObject (0 shift — matches PC DXGI):
        // 7 = IDXGIDeviceSubObject::GetDevice
        // 8 = Present, 9 = GetBuffer, 12 = GetDesc, 13 = ResizeBuffers, 18 = GetDesc1, 22 = Present1
        s[7] = sc_get_device as usize;
        s[8] = sc_present as usize;
        s[9] = sc_get_buffer as usize;
        s[12] = sc_get_desc as usize;
        s[13] = sc_resize_buffers as usize;
        s[18] = sc_get_desc1 as usize;
        s[22] = sc_present1 as usize;
        s
    })
}

// ---------------------------------------------------------------------------------------
// DXGIFactory2Wrapper (Xbox One IDXGIObject +1 shift: CreateSwapChainForHwnd @ 16, CoreWindow @ 17)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct DxgiFactory2Obj {
    vtbl: *const [usize; 28],
    refs: AtomicU32,
    inner: *mut c_void,
}

unsafe fn wrap_dxgi_factory2(inner: IDXGIFactory2) -> *mut c_void {
    Box::into_raw(Box::new(DxgiFactory2Obj {
        vtbl: if is_dxgi_zero_shift() { dxgi_factory2_vtbl_v2() } else { dxgi_factory2_vtbl() },
        refs: AtomicU32::new(1),
        inner: inner.into_raw(),
    })) as *mut c_void
}

unsafe extern "system" fn fac_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IGRAPHICS_UNKNOWN || g == IID_IDXGI_OBJECT || g == IID_IDXGI_FACTORY || g == IID_IDXGI_FACTORY1 || g == IID_IDXGI_FACTORY2 {
        fac_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    crate::xlog_info!("d3d11x: DXGIFactory2::QI unknown {g}");
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn fac_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut DxgiFactory2Obj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn fac_release(this: *mut c_void) -> u32 {
    let obj = this as *mut DxgiFactory2Obj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot((*obj).inner, 2));
        rel((*obj).inner);
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}

fn pc_swap_chain_desc(mut desc: DXGI_SWAP_CHAIN_DESC1, blt: bool) -> DXGI_SWAP_CHAIN_DESC1 {
    // PC DXGI flip-model swapchains forbid _SRGB formats directly (RTVs can still use _SRGB).
    match desc.Format.0 {
        29 => desc.Format.0 = 28, // R8G8B8A8_UNORM_SRGB -> R8G8B8A8_UNORM
        91 => desc.Format.0 = 87, // B8G8R8A8_UNORM_SRGB -> B8G8R8A8_UNORM
        93 => desc.Format.0 = 88, // B8G8R8X8_UNORM_SRGB -> B8G8R8X8_UNORM
        _ => {}
    }
    desc.SampleDesc.Count = 1;
    desc.SampleDesc.Quality = 0;
    desc.Scaling = DXGI_SCALING_STRETCH;
    // DXGI allows only one flip chain per HWND. Select blt before creating the first
    // chain when several CoreWindow swap chains share the host window. Stereo needs flip.
    if blt && !desc.Stereo.as_bool() {
        desc.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
        desc.BufferCount = 1;
        desc.AlphaMode = DXGI_ALPHA_MODE_UNSPECIFIED;
    } else {
        if desc.SwapEffect != DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL {
            desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        }
        desc.BufferCount = desc.BufferCount.max(2);
        desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    }
    desc.Flags = 0; // strip Xbox-only swapchain flags
    desc.BufferUsage.0 &= 0x0000_01F0; // strip Xbox-only usage flags (e.g. 0x400)
    if desc.BufferUsage.0 == 0 {
        desc.BufferUsage.0 = 0x20; // DXGI_USAGE_RENDER_TARGET_OUTPUT
    }
    desc
}

unsafe fn create_host_swap_chain(host: &HostSwapChain) -> Result<RetainedPc, HRESULT> {
    let blt = host.window.use_blt();
    let hwnd = host.window.hwnd;
    let factory = host.factory.as_ptr();
    let pc_dev = host.device.as_ptr();
    let guest = host.guest;
    let desc = pc_swap_chain_desc(guest, blt);
    crate::xlog_info!(
        "d3d11x: CreateSwapChainForCoreWindow -> CreateSwapChainForHwnd({}x{}, fmt={:?}, bufs={}, effect={:?}->{:?}, usage={:#x}->{:#x}, hwnd={:#x})",
        desc.Width, desc.Height, desc.Format, desc.BufferCount, guest.SwapEffect, desc.SwapEffect,
        guest.BufferUsage.0, desc.BufferUsage.0, hwnd
    );
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        HWND,
        *const DXGI_SWAP_CHAIN_DESC1,
        *const c_void,
        *mut c_void,
        *mut *mut c_void,
    ) -> HRESULT = std::mem::transmute(pc_slot(factory, 15));
    let mut sc: *mut c_void = ptr::null_mut();
    let hr = f(factory, pc_dev, HWND(hwnd as _), &desc, ptr::null(), ptr::null_mut(), &mut sc);
    crate::xlog_info!("d3d11x: CreateSwapChainForHwnd -> hr={:#x} sc={:#x}", hr as u32, sc as usize);
    if hr < 0 {
        return Err(hr);
    }
    if sc.is_null() {
        return Err(E_POINTER);
    }
    Ok(RetainedPc(sc))
}

unsafe extern "system" fn fac_create_sc_core_window(
    this: *mut c_void,
    p_device: *mut c_void,
    _p_window: *mut c_void,
    p_desc: *const DXGI_SWAP_CHAIN_DESC1,
    _p_restrict: *mut c_void,
    pp_swap_chain: *mut *mut c_void,
) -> HRESULT {
    if pp_swap_chain.is_null() {
        return E_POINTER;
    }
    *pp_swap_chain = ptr::null_mut();
    if p_desc.is_null() {
        return E_POINTER;
    }
    let pc_dev = unwrap_pc_device(p_device);
    if pc_dev.is_null() {
        return E_POINTER;
    }
    let obj = &*(this as *mut DxgiFactory2Obj);
    let hwnd = crate::hle::era_winrt::ensure_era_window();
    if hwnd.is_null() {
        return E_INVALIDARG;
    }
    let guest = *p_desc;
    let forced = match std::env::var("UCL_D3D11_BLT").as_deref() {
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        _ => None,
    };
    let desc = pc_swap_chain_desc(guest, false);
    // Only postpone creation when a proxy can stand in for a valid window buffer.
    let can_defer = guest.Width != 0 && guest.Height != 0 && matches!(desc.Format.0, 10 | 24 | 28 | 87);
    static WINDOWS: Mutex<Vec<Weak<SwapWindow>>> = Mutex::new(Vec::new());
    let forced = if guest.Stereo.as_bool() { Some(false) } else { forced };
    let Some(window) = register_swap_window(&WINDOWS, hwnd as usize, forced) else {
        if guest.Stereo.as_bool() {
            return E_INVALIDARG;
        }
        use std::io::Write;
        let tip = "Window already uses flip. Run $env:UCL_D3D11_BLT = '1' in PowerShell and restart the title there.";
        crate::xlog_warn!("d3d11x: {tip}");
        let _ = writeln!(std::io::stderr(), "ucl: {tip}");
        return E_ACCESSDENIED;
    };
    let host = HostSwapChain {
        native: OnceLock::new(),
        factory: RetainedPc::from_raw(obj.inner),
        device: RetainedPc::from_raw(pc_dev),
        window,
        guest,
    };
    let dev_wrap = if (*(p_device as *const D3D11DeviceXObj)).magic == DEVICE_WRAPPER_MAGIC {
        p_device
    } else if (*(p_device as *const DxgiDeviceObj)).magic == DXGI_DEVICE_WRAPPER_MAGIC {
        (*(p_device as *const DxgiDeviceObj)).dev_wrapper
    } else {
        ptr::null_mut()
    };
    let wrapper = wrap_dxgi_swapchain1(host, dev_wrap, desc.Width, desc.Height, desc.Format.0 as u32);
    let sc = &*(wrapper as *const DxgiSwapChain1Obj);
    if !can_defer || sc.host.window.blt.get().is_some() || sc.proxy_tex.load(Ordering::Acquire) == 0 {
        if let Err(hr) = sc.host.get() {
            sc_release(wrapper);
            return hr;
        }
    }
    *pp_swap_chain = wrapper;
    S_OK
}
unsafe extern "system" fn fac_create_sc_hwnd(
    this: *mut c_void,
    p_device: *mut c_void,
    _hwnd: HWND,
    p_desc: *const DXGI_SWAP_CHAIN_DESC1,
    _fs_desc: *const c_void,
    p_restrict: *mut c_void,
    pp_swap_chain: *mut *mut c_void,
) -> HRESULT {
    fac_create_sc_core_window(this, p_device, ptr::null_mut(), p_desc, p_restrict, pp_swap_chain)
}
unsafe extern "system" fn fac_fwd_4(_: *mut c_void, _: usize, _: usize, _: usize, _: usize) -> HRESULT { S_OK }

fn dxgi_factory2_vtbl() -> &'static [usize; 28] {
    static V: std::sync::OnceLock<[usize; 28]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [fac_fwd_4 as usize; 28];
        s[0] = fac_qi as usize;
        s[1] = fac_add_ref as usize;
        s[2] = fac_release as usize;
        // Xbox One ABI v1 IDXGIObject +1 shift: 16 = CreateSwapChainForHwnd, 17 = CreateSwapChainForCoreWindow
        s[16] = fac_create_sc_hwnd as usize;
        s[17] = fac_create_sc_core_window as usize;
        s
    })
}

fn dxgi_factory2_vtbl_v2() -> &'static [usize; 28] {
    static V: std::sync::OnceLock<[usize; 28]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [fac_fwd_4 as usize; 28];
        s[0] = fac_qi as usize;
        s[1] = fac_add_ref as usize;
        s[2] = fac_release as usize;
        // Xbox One ABI v2+ IDXGIObject 0 shift: 15 = CreateSwapChainForHwnd, 16 = CreateSwapChainForCoreWindow
        s[15] = fac_create_sc_hwnd as usize;
        s[16] = fac_create_sc_core_window as usize;
        s
    })
}

// ---------------------------------------------------------------------------------------
// DXGIAdapterWrapper (Xbox One IDXGIObject +1 shift: GetParent @ 7, GetDesc @ 9, GetDesc1 @ 11)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct DxgiAdapterObj {
    vtbl: *const [usize; 14],
    refs: AtomicU32,
    inner: *mut c_void,
}

unsafe fn wrap_dxgi_adapter(inner: *mut c_void) -> *mut c_void {
    Box::into_raw(Box::new(DxgiAdapterObj {
        vtbl: if is_dxgi_zero_shift() { dxgi_adapter_vtbl_v2() } else { dxgi_adapter_vtbl() },
        refs: AtomicU32::new(1),
        inner,
    })) as *mut c_void
}

unsafe extern "system" fn adp_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IGRAPHICS_UNKNOWN || g == IID_IDXGI_OBJECT || g == IID_IDXGI_ADAPTER || g == IID_IDXGI_ADAPTER1 {
        adp_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn adp_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut DxgiAdapterObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn adp_release(this: *mut c_void) -> u32 {
    let obj = this as *mut DxgiAdapterObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        if !(*obj).inner.is_null() {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot((*obj).inner, 2));
            rel((*obj).inner);
        }
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn adp_get_parent(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IDXGI_FACTORY || g == IID_IDXGI_FACTORY1 || g == IID_IDXGI_FACTORY2 || g == IID_IUNKNOWN {
        // Prefer the real parent IDXGIFactory2 from this adapter so factory/device always match.
        let obj = &*(this as *mut DxgiAdapterObj);
        if !obj.inner.is_null() {
            let f: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(pc_slot(obj.inner, 6));
            let mut raw_fac: *mut c_void = ptr::null_mut();
            let hr = f(obj.inner, &IID_IDXGI_FACTORY2, &mut raw_fac);
            if hr >= 0 && !raw_fac.is_null() {
                *ppv = Box::into_raw(Box::new(DxgiFactory2Obj {
                    vtbl: if is_dxgi_zero_shift() { dxgi_factory2_vtbl_v2() } else { dxgi_factory2_vtbl() },
                    refs: AtomicU32::new(1),
                    inner: raw_fac,
                })) as *mut c_void;
                return S_OK;
            }
        }
        match CreateDXGIFactory2::<IDXGIFactory2>(DXGI_CREATE_FACTORY_FLAGS(0)) {
            Ok(fac) => {
                *ppv = wrap_dxgi_factory2(fac);
                return S_OK;
            }
            Err(e) => return e.code().0,
        }
    }
    crate::xlog_info!("d3d11x: DXGIAdapter::GetParent unknown {g}");
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
#[repr(C)]
struct VirtualDxgiOutputObj {
    vtbl: *const [usize; 19],
    refs: AtomicU32,
    _pad: u32,
    inner: *mut c_void,
}

#[repr(C)]
struct DxgiOutputDescRaw {
    device_name: [u16; 32],
    desktop_coordinates: [i32; 4],
    attached_to_desktop: i32,
    rotation: u32,
    monitor: usize,
}

#[repr(C)]
struct DxgiGammaControlCapabilitiesRaw {
    scale_and_offset_supported: i32,
    max_converted_value: f32,
    min_converted_value: f32,
    num_gamma_control_points: u32,
    control_point_positions: [f32; 1025],
}

unsafe extern "system" fn vout_qi(
    this: *mut c_void,
    riid: *const crate::hle::era_winrt::Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    if riid.is_null() {
        *ppv = ptr::null_mut();
        return E_INVALIDARG;
    }
    use crate::hle::era_winrt::{Guid, IID_IUNKNOWN};
    const IID_IDXGI_OBJECT: Guid =
        Guid::new(0xAEC22FB8, 0x76F3, 0x4639, [0x9B, 0xE0, 0x28, 0xEB, 0x43, 0xA6, 0x7A, 0x2E]);
    const IID_IDXGI_OUTPUT: Guid =
        Guid::new(0xAE02EEDB, 0xC735, 0x4690, [0x8D, 0x52, 0x5A, 0x8D, 0xC2, 0x02, 0x13, 0xAA]);
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IDXGI_OBJECT || g == IID_IDXGI_OUTPUT {
        vout_add_ref(this);
        *ppv = this;
        S_OK
    } else {
        *ppv = ptr::null_mut();
        E_NOINTERFACE
    }
}

unsafe extern "system" fn vout_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut VirtualDxgiOutputObj))
        .refs
        .fetch_add(1, Ordering::Relaxed)
        + 1
}

unsafe extern "system" fn vout_release(this: *mut c_void) -> u32 {
    let obj = this as *mut VirtualDxgiOutputObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        let inner = (*obj).inner;
        if !inner.is_null() {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(inner, 2));
            rel(inner);
        }
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn vout_ok(_: *mut c_void) -> HRESULT {
    S_OK
}

unsafe extern "system" fn vout_release_ownership(_: *mut c_void) {}

unsafe extern "system" fn vout_get_private_data(
    _: *mut c_void,
    _: *const c_void,
    size: *mut u32,
    _: *mut c_void,
) -> HRESULT {
    use windows::Win32::Graphics::Dxgi::DXGI_ERROR_NOT_FOUND;
    if !size.is_null() {
        *size = 0;
    }
    DXGI_ERROR_NOT_FOUND.0
}

unsafe extern "system" fn vout_get_parent(
    _: *mut c_void,
    _: *const crate::hle::era_winrt::Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !ppv.is_null() {
        *ppv = ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn vout_get_desc(this: *mut c_void, out: *mut DxgiOutputDescRaw) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let inner = (*(this as *const VirtualDxgiOutputObj)).inner;
    if !inner.is_null() {
        let f: unsafe extern "system" fn(*mut c_void, *mut DxgiOutputDescRaw) -> HRESULT =
            std::mem::transmute(pc_slot(inner, 7));
        let hr = f(inner, out);
        if hr >= 0 {
            return hr;
        }
    }
    let mut desc = DxgiOutputDescRaw {
        device_name: [0; 32],
        desktop_coordinates: [0, 0, 1920, 1080],
        attached_to_desktop: 1,
        rotation: 1,
        monitor: 0,
    };
    for (i, ch) in "\\\\.\\DISPLAY1".encode_utf16().enumerate() {
        desc.device_name[i] = ch;
    }
    *out = desc;
    S_OK
}

unsafe extern "system" fn vout_get_display_mode_list(
    _: *mut c_void,
    _: u32,
    _: u32,
    num_modes: *mut u32,
    _: *mut c_void,
) -> HRESULT {
    if num_modes.is_null() {
        return E_INVALIDARG;
    }
    *num_modes = 0;
    S_OK
}

unsafe extern "system" fn vout_find_closest_mode(
    _: *mut c_void,
    to_match: *const u8,
    closest: *mut u8,
    _: *mut c_void,
) -> HRESULT {
    if to_match.is_null() || closest.is_null() {
        return E_INVALIDARG;
    }
    ptr::copy_nonoverlapping(to_match, closest, 28); // sizeof(DXGI_MODE_DESC)
    S_OK
}

unsafe extern "system" fn vout_get_gamma_caps(
    _: *mut c_void,
    out: *mut DxgiGammaControlCapabilitiesRaw,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // Console display hardware exposes a 10-bit (1024-entry) gamma LUT. Desktop
    // DXGI outputs in windowed mode either fail GetGammaControlCapabilities or
    // report fewer points, leaving console gamma-LUT builders with uninitialized
    // tail entries. Always report the full 1024-point linear ramp [0.0..=1.0].
    let caps = &mut *out;
    caps.scale_and_offset_supported = 1;
    caps.max_converted_value = 1.0;
    caps.min_converted_value = 0.0;
    caps.num_gamma_control_points = 1024;
    caps.control_point_positions.fill(0.0);
    for i in 0..1024 {
        caps.control_point_positions[i] = (i as f32) / 1023.0;
    }
    S_OK
}

unsafe extern "system" fn vout_get_gamma_control(_: *mut c_void, out: *mut u8) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    ptr::write_bytes(out, 0, 12324); // sizeof(DXGI_GAMMA_CONTROL)
    S_OK
}

unsafe extern "system" fn vout_get_frame_stats(_: *mut c_void, out: *mut u8) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    ptr::write_bytes(out, 0, 32); // sizeof(DXGI_FRAME_STATISTICS)
    S_OK
}

fn virtual_dxgi_output_vtbl() -> &'static [usize; 19] {
    static V: std::sync::OnceLock<[usize; 19]> = std::sync::OnceLock::new();
    V.get_or_init(|| [
        vout_qi as usize,
        vout_add_ref as usize,
        vout_release as usize,
        vout_ok as usize,                   // 3: SetPrivateData
        vout_ok as usize,                   // 4: SetPrivateDataInterface
        vout_get_private_data as usize,     // 5: GetPrivateData
        vout_get_parent as usize,           // 6: GetParent
        vout_get_desc as usize,             // 7: GetDesc
        vout_get_display_mode_list as usize,// 8: GetDisplayModeList
        vout_find_closest_mode as usize,    // 9: FindClosestMatchingMode
        vout_ok as usize,                   // 10: WaitForVBlank
        vout_ok as usize,                   // 11: TakeOwnership
        vout_release_ownership as usize,    // 12: ReleaseOwnership
        vout_get_gamma_caps as usize,       // 13: GetGammaControlCapabilities
        vout_ok as usize,                   // 14: SetGammaControl
        vout_get_gamma_control as usize,    // 15: GetGammaControl
        vout_ok as usize,                   // 16: SetDisplaySurface
        vout_ok as usize,                   // 17: GetDisplaySurfaceData
        vout_get_frame_stats as usize,      // 18: GetFrameStatistics
    ])
}

fn new_virtual_dxgi_output(inner: *mut c_void) -> *mut c_void {
    Box::into_raw(Box::new(VirtualDxgiOutputObj {
        vtbl: virtual_dxgi_output_vtbl(),
        refs: AtomicU32::new(1),
        _pad: 0,
        inner,
    })) as *mut c_void
}

// The zero-shift ABI uses the desktop IDXGIOutput layout. Wrap output 0 so
// GetGammaControlCapabilities always reports the console's 1024-point LUT and
// SetGammaControl never mutates the host desktop gamma ramp; synthesize a
// virtual output when headless/software adapters expose no physical outputs.
unsafe extern "system" fn adp_enum_outputs(this: *mut c_void, index: u32, out: *mut *mut c_void) -> HRESULT {
    use windows::Win32::Graphics::Dxgi::DXGI_ERROR_NOT_FOUND;
    if out.is_null() { return E_POINTER; }
    *out = ptr::null_mut();
    let inner = (*this.cast::<DxgiAdapterObj>()).inner;
    if inner.is_null() { return DXGI_ERROR_NOT_FOUND.0; }
    let enumerate: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 7));
    let mut output = ptr::null_mut();
    let hr = enumerate(inner, index, &mut output);
    if hr == DXGI_ERROR_NOT_FOUND.0 && index == 0 {
        crate::xlog_info!("d3d11x: DXGIAdapter::EnumOutputs(0) -> virtual output fallback");
        *out = new_virtual_dxgi_output(ptr::null_mut());
        return S_OK;
    }
    if hr < 0 { return hr; }
    if output.is_null() { return DXGI_ERROR_NOT_FOUND.0; }
    *out = if index == 0 { new_virtual_dxgi_output(output) } else { output };
    hr
}

unsafe extern "system" fn adp_get_desc(this: *mut c_void, desc: *mut c_void) -> HRESULT {
    let obj = &*(this as *mut DxgiAdapterObj);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT = std::mem::transmute(pc_slot(obj.inner, 8));
    f(obj.inner, desc)
}
unsafe extern "system" fn adp_get_desc1(this: *mut c_void, desc: *mut c_void) -> HRESULT {
    let obj = &*(this as *mut DxgiAdapterObj);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT = std::mem::transmute(pc_slot(obj.inner, 10));
    f(obj.inner, desc)
}

fn dxgi_adapter_vtbl() -> &'static [usize; 14] {
    static V: std::sync::OnceLock<[usize; 14]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [fac_fwd_4 as usize; 14];
        s[0] = adp_qi as usize;
        s[1] = adp_add_ref as usize;
        s[2] = adp_release as usize;
        // Xbox One ABI v1 IDXGIObject +1 shift: 7 = GetParent, 9 = GetDesc, 11 = GetDesc1
        s[7] = adp_get_parent as usize;
        s[9] = adp_get_desc as usize;
        s[11] = adp_get_desc1 as usize;
        s
    })
}

fn dxgi_adapter_vtbl_v2() -> &'static [usize; 14] {
    static V: std::sync::OnceLock<[usize; 14]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [fac_fwd_4 as usize; 14];
        s[0] = adp_qi as usize;
        s[1] = adp_add_ref as usize;
        s[2] = adp_release as usize;
        // Xbox One ABI v2+ IDXGIObject 0 shift: 6 = GetParent, 8 = GetDesc, 10 = GetDesc1
        s[6] = adp_get_parent as usize;
        s[7] = adp_enum_outputs as usize;
        s[8] = adp_get_desc as usize;
        s[10] = adp_get_desc1 as usize;
        s
    })
}

// ---------------------------------------------------------------------------------------
// DXGIDeviceWrapper (Xbox One IDXGIObject +1 shift: GetParent @ 7, GetAdapter @ 8)
// ---------------------------------------------------------------------------------------

const DXGI_DEVICE_WRAPPER_MAGIC: u64 = 0x5543_4C44_5847_4944; // "UCLDXGID"

#[repr(C)]
struct DxgiDeviceObj {
    vtbl: *const [usize; 20],
    refs: AtomicU32,
    _pad: u32,
    magic: u64,
    inner: *mut c_void,
    dev_wrapper: *mut c_void,
}

unsafe fn wrap_dxgi_device(inner: IDXGIDevice, dev_wrapper: *mut c_void) -> *mut c_void {
    if !dev_wrapper.is_null() {
        dev_add_ref(dev_wrapper);
    }
    Box::into_raw(Box::new(DxgiDeviceObj {
        vtbl: if is_dxgi_zero_shift() { dxgi_device_vtbl_v2() } else { dxgi_device_vtbl() },
        refs: AtomicU32::new(1),
        _pad: 0,
        magic: DXGI_DEVICE_WRAPPER_MAGIC,
        inner: inner.into_raw(),
        dev_wrapper,
    })) as *mut c_void
}

unsafe extern "system" fn ddev_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IGRAPHICS_UNKNOWN || g == IID_IDXGI_OBJECT || g == IID_IDXGI_DEVICE || g == IID_IDXGI_DEVICE1 || g == IID_IDXGI_DEVICE2 {
        ddev_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn ddev_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut DxgiDeviceObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn ddev_release(this: *mut c_void) -> u32 {
    let obj = this as *mut DxgiDeviceObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot((*obj).inner, 2));
        rel((*obj).inner);
        if !(*obj).dev_wrapper.is_null() {
            dev_release((*obj).dev_wrapper);
        }
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn ddev_get_adapter(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *mut DxgiDeviceObj);
    let f: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 7));
    let mut adp: *mut c_void = ptr::null_mut();
    let hr = f(obj.inner, &mut adp);
    if hr >= 0 && !adp.is_null() {
        *out = wrap_dxgi_adapter(adp);
    } else {
        *out = ptr::null_mut();
    }
    hr
}
unsafe extern "system" fn ddev_get_parent(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    let mut adp: *mut c_void = ptr::null_mut();
    let hr = ddev_get_adapter(this, &mut adp);
    if hr < 0 { return hr; }
    if *riid == IID_IDXGI_ADAPTER || *riid == IID_IDXGI_ADAPTER1 {
        *ppv = adp;
        return S_OK;
    }
    let hr2 = adp_get_parent(adp, riid, ppv);
    adp_release(adp);
    hr2
}

fn dxgi_device_vtbl() -> &'static [usize; 20] {
    static V: std::sync::OnceLock<[usize; 20]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [fac_fwd_4 as usize; 20];
        s[0] = ddev_qi as usize;
        s[1] = ddev_add_ref as usize;
        s[2] = ddev_release as usize;
        // Xbox One ABI v1 IDXGIObject +1 shift: 7 = GetParent, 8 = GetAdapter
        s[7] = ddev_get_parent as usize;
        s[8] = ddev_get_adapter as usize;
        s
    })
}

fn dxgi_device_vtbl_v2() -> &'static [usize; 20] {
    static V: std::sync::OnceLock<[usize; 20]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [fac_fwd_4 as usize; 20];
        s[0] = ddev_qi as usize;
        s[1] = ddev_add_ref as usize;
        s[2] = ddev_release as usize;
        // Xbox One ABI v2+ IDXGIObject 0 shift: 6 = GetParent, 7 = GetAdapter
        s[6] = ddev_get_parent as usize;
        s[7] = ddev_get_adapter as usize;
        s
    })
}

// ---------------------------------------------------------------------------------------
// Inheriting Software Deferred Command Lists (Xbox One D3D11.X command lists inherit the
// caller context's render targets, viewports, states, and shader bindings, and support
// nested ExecuteCommandList inside deferred contexts — unlike PC D3D11's state-isolated CLs).
// ---------------------------------------------------------------------------------------

const CMDLIST_WRAPPER_MAGIC: u64 = 0x5543_4C43_4D44_4C53; // "UCLCMDLS"

struct RetainedPc(*mut c_void);
unsafe impl Send for RetainedPc {}
unsafe impl Sync for RetainedPc {}

impl RetainedPc {
    #[inline(always)]
    unsafe fn from_raw(p: *mut c_void) -> Self {
        if !p.is_null() {
            let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(p, 1));
            add_ref(p);
        }
        Self(p)
    }
    #[inline(always)]
    fn as_ptr(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for RetainedPc {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(self.0, 2));
                rel(self.0);
            }
        }
    }
}

struct RetainedChild(*mut c_void);
unsafe impl Send for RetainedChild {}
unsafe impl Sync for RetainedChild {}

impl RetainedChild {
    #[inline(always)]
    unsafe fn from_raw(p: *mut c_void) -> Self {
        if child_kind_of(p).is_some() {
            child_add_ref(p);
            Self(p)
        } else {
            Self(ptr::null_mut())
        }
    }
    #[inline(always)]
    fn as_ptr(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for RetainedChild {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                child_release(self.0);
            }
        }
    }
}

enum RecCmd {
    /// `views`: a bit for each view that the shader declares.
    /// `views`: resources that the shader reads, for a compute shader its `cs_uav_mask`.
    SetShader { pc_slot: usize, obj: RetainedPc, views: u64 },
    IASetInputLayout(RetainedPc),
    IASetPrimitiveTopology(u32),
    BindRawSingle { pc_slot: usize, slot: u32, obj: RetainedPc },
    BindSlotArray { pc_slot: usize, start: u32, objs: Vec<RetainedPc> },
    BindCbSingle { pc_slot: usize, stage: u8, slot: u32, wrap: RetainedChild, pc: RetainedPc },
    BindCbArray { pc_slot: usize, stage: u8, start: u32, wraps: Vec<RetainedChild>, pcs: Vec<RetainedPc> },
    BindSrvSingle { pc_slot: usize, slot: u32, wrap: RetainedChild, pc: RetainedPc },
    BindSrvArray { pc_slot: usize, start: u32, wraps: Vec<RetainedChild>, pcs: Vec<RetainedPc> },
    RemapCb { dst_stage: u8, dst_slot: u8, src_stage: u8, src_slot: u8 },
    RemapSrv { dst_stage: u8, dst_slot: u8, src_stage: u8, src_slot: u8 },
    CSSetUavs { start: u32, uavs: Vec<RetainedPc>, init_counts: Vec<u32> },
    UploadAndBindDynamicCb { stage: u8, slot: u32, data: Vec<u8> },
    UploadAndBindDynamicVb { slot: u32, stride: u32, data: Vec<u8> },
    IASetVertexBuffers {
        start: u32,
        wraps: Vec<RetainedChild>,
        pcs: Vec<RetainedPc>,
        strides: Vec<u32>,
        offsets: Vec<u32>,
    },
    IASetIndexBuffer { wrap: RetainedChild, pc_buf: RetainedPc, pc_fmt: u32, offset: u32 },
    SOSetTargets { bufs: Vec<RetainedPc>, offsets: Vec<u32> },
    OMSetRenderTargets { rtvs: Vec<RetainedPc>, dsv: RetainedPc },
    OMSetRenderTargetsAndUavs {
        // An empty array unbinds views. KEEP leaves the caller's bindings intact.
        keep_rtvs: bool,
        keep_uavs: bool,
        rtvs: Vec<RetainedPc>,
        dsv: RetainedPc,
        uav_start: u32,
        uavs: Vec<RetainedPc>,
        init_counts: Vec<u32>,
    },
    OMSetBlendState { state: RetainedPc, factor: [f32; 4], sample_mask: u32 },
    OMSetSampleMask(u32),
    OMSetDepthStencilState { state: RetainedPc, stencil_ref: u32 },
    RSSetState(RetainedPc),
    RSSetViewports(Vec<[f32; 6]>),
    RSSetScissorRects(Vec<[i32; 4]>),
    ClearRtv { rtv: RetainedPc, rgba: [f32; 4] },
    ClearUavUint { uav: RetainedPc, vals: [u32; 4] },
    ClearUavFloat { uav: RetainedPc, vals: [f32; 4] },
    ClearDsv { dsv: RetainedPc, flags: u32, depth: f32, stencil: u8 },
    DrawIndexed { count: u32, start: u32, base_vertex: i32 },
    Draw { count: u32, start: u32 },
    DrawIndexedInstanced {
        idx_count: u32,
        inst_count: u32,
        start_idx: u32,
        base_vtx: i32,
        start_inst: u32,
    },
    DrawInstanced { vtx_count: u32, inst_count: u32, start_vtx: u32, start_inst: u32 },
    DrawAuto,
    DrawIndexedInstancedIndirect { buf: RetainedPc, offset: u32 },
    DrawInstancedIndirect { buf: RetainedPc, offset: u32 },
    Dispatch { x: u32, y: u32, z: u32 },
    DispatchIndirect { buf: RetainedPc, offset: u32 },
    CopySubresourceRegion {
        dst: RetainedPc,
        dst_sub: u32,
        dx: u32,
        dy: u32,
        dz: u32,
        src: RetainedPc,
        src_sub: u32,
        has_box: bool,
        src_box: [u32; 6],
    },
    CopyResource { dst: RetainedPc, src: RetainedPc },
    UpdateSubresource {
        wrap: RetainedChild,
        dst: RetainedPc,
        dst_sub: u32,
        has_box: bool,
        dst_box: [u32; 6],
        data: Vec<u8>,
        row_pitch: u32,
        depth_pitch: u32,
    },
    UploadMap {
        pc_res: RetainedPc,
        subresource: u32,
        map_type: u32,
        data: Vec<u8>,
        row_pitch: u32,
        is_tex2d: bool,
    },
    CopyStructureCount { dst: RetainedPc, off: u32, src_uav: RetainedPc },
    GenerateMips(RetainedPc),
    SetResourceMinLod { res: RetainedPc, lod: f32, pending: Option<std::sync::Arc<StreamedTexture>> },
    ResolveSubresource { dst: RetainedPc, dst_sub: u32, src: RetainedPc, src_sub: u32, fmt: u32 },
    Begin(RetainedPc),
    End(RetainedPc),
    Query(queries::Command),
    SetPredication { pred: RetainedPc, value: i32 },
    ExecuteCommandList { cmds: std::sync::Arc<Vec<RecCmd>>, restore: bool },
}

struct ActiveDeferredMap {
    pc_res: *mut c_void,
    subresource: u32,
    map_type: u32,
    row_pitch: u32,
    is_tex2d: bool,
    data: Vec<u8>,
}

struct DeferredRecorder {
    cmds: Vec<RecCmd>,
    active_maps: Vec<ActiveDeferredMap>,
    suppressed_dummy_om: bool,
}

impl DeferredRecorder {
    fn new() -> Self {
        Self {
            cmds: Vec::with_capacity(64),
            active_maps: Vec::new(),
            suppressed_dummy_om: false,
        }
    }
}

#[repr(C)]
struct D3D11CmdListObj {
    vtbl: *const [usize; 12],
    refs: AtomicU32,
    _pad: u32,
    magic: u64,
    dev_wrapper: *mut c_void,
    cmds: std::sync::Arc<Vec<RecCmd>>,
}

unsafe extern "system" fn cmdlist_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    let g = *riid;
    if g == IID_IUNKNOWN
        || g == IID_IGRAPHICS_UNKNOWN
        || g == IID_ID3D11_DEVICE_CHILD
        || g == IID_ID3D11_COMMAND_LIST
    {
        cmdlist_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn cmdlist_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut D3D11CmdListObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn cmdlist_release(this: *mut c_void) -> u32 {
    let obj = this as *mut D3D11CmdListObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        if !(*obj).dev_wrapper.is_null() {
            dev_release((*obj).dev_wrapper);
        }
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn cmdlist_get_device(this: *mut c_void, out: *mut *mut c_void) {
    if !out.is_null() {
        let dev = (*(this as *const D3D11CmdListObj)).dev_wrapper;
        if !dev.is_null() {
            dev_add_ref(dev);
        }
        *out = dev;
    }
}

unsafe extern "system" fn cmdlist_get_context_flags(_this: *mut c_void) -> u32 {
    0
}

unsafe extern "system" fn cmdlist_noop(_: *mut c_void, _: usize, _: usize, _: usize) -> HRESULT {
    S_OK
}

fn cmdlist_vtbl() -> &'static [usize; 12] {
    static V: std::sync::OnceLock<[usize; 12]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [cmdlist_noop as usize; 12];
        s[0] = cmdlist_qi as usize;
        s[1] = cmdlist_add_ref as usize;
        s[2] = cmdlist_release as usize;
        s[3] = cmdlist_get_device as usize;
        // 4..7 = PrivateData, 8 = GetContextFlags (v1) / SetName (v2), 9 = GetContextFlags (v2)
        s[8] = cmdlist_get_context_flags as usize;
        s[9] = cmdlist_get_context_flags as usize;
        s
    })
}

unsafe fn wrap_recorded_cmd_list(cmds: Vec<RecCmd>, dev_wrapper: *mut c_void) -> *mut c_void {
    if !dev_wrapper.is_null() {
        dev_add_ref(dev_wrapper);
    }
    Box::into_raw(Box::new(D3D11CmdListObj {
        vtbl: cmdlist_vtbl(),
        refs: AtomicU32::new(1),
        _pad: 0,
        magic: CMDLIST_WRAPPER_MAGIC,
        dev_wrapper,
        cmds: std::sync::Arc::new(cmds),
    })) as *mut c_void
}

unsafe fn upload_and_bind_dynamic_cb_imm(
    imm_ctx: *mut c_void, stage: usize, slot: usize, data: &[u8], bound: Option<&mut ReplayCbs<'_>>,
) {
    if stage >= 6 || slot >= 14 || data.is_empty() {
        return;
    }
    let hdr = &*(imm_ctx as *const D3D11ContextXObj);
    if hdr.abi_v2 != 1 {
        return;
    }
    let v2 = &mut *(imm_ctx as *mut D3D11ContextXV2Obj);
    let inner = v2.inner;
    let pc_dev = unwrap_pc_device(v2.dev_wrapper);
    if pc_dev.is_null() {
        return;
    }
    const STAGE_PC_CB_SLOT: [usize; 6] = [7, 62, 66, 22, 16, 71];
    let need = ((data.len() as u32).max(16) + 15) & !15;
    let tier = if need <= CB_BUCKET_SIZES[0] {
        0
    } else if need <= CB_BUCKET_SIZES[1] {
        1
    } else if need <= CB_BUCKET_SIZES[2] {
        2
    } else {
        3
    };
    let bucket_bytes = CB_BUCKET_SIZES[tier];
    let mut pc_cb = v2.cb_buckets[stage][slot][tier];
    if pc_cb.is_null() {
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: bucket_bytes,
            Usage: windows::Win32::Graphics::Direct3D11::D3D11_USAGE(2), // DYNAMIC
            BindFlags: 4,                                               // CONSTANT_BUFFER
            CPUAccessFlags: 0x10000,                                    // WRITE
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        let create_buf: unsafe extern "system" fn(*mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(pc_slot(pc_dev, 3));
        let mut created: *mut c_void = ptr::null_mut();
        if create_buf(pc_dev, &desc, ptr::null(), &mut created) >= 0 && !created.is_null() {
            v2.cb_buckets[stage][slot][tier] = created;
            pc_cb = created;
        } else {
            return;
        }
    }
    let map_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 14));
    let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 15));
    let mut mapped = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
    if map_fn(inner, pc_cb, 0, 4, 0, &mut mapped) >= 0 && !mapped.p_data.is_null() {
        let copy_len = data.len().min(bucket_bytes as usize);
        let src = v2.export_skip.keep_constants((stage, slot, tier), data.as_ptr(), copy_len, need as usize);
        ptr::copy_nonoverlapping(src, mapped.p_data, copy_len);
        if copy_len < need as usize && (need as usize) <= bucket_bytes as usize {
            ptr::write_bytes(mapped.p_data.add(copy_len), 0, (need as usize) - copy_len);
        }
        unmap_fn(inner, pc_cb, 0);
        STAT_SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        STAT_SYNC_BYTES.fetch_add(copy_len as u64, Ordering::Relaxed);
        v2.pending_cbs[stage][slot] = PendingPlaceCb::EMPTY;
        // A failed allocation or map must leave the previous logical source in place.
        if let Some(bound) = bound {
            bound.forget(stage, slot as u32, 1);
        }
        v2_shadow_cb_one(imm_ctx, STAGE_PC_CB_SLOT[stage], slot as u32, ptr::null_mut(), pc_cb);
        bind_raw_pc_slot(inner, STAGE_PC_CB_SLOT[stage], slot as u32, pc_cb);
    }
}

// cb_shadow keeps the logical source for remaps. Track the physical PC
// bindings separately and only within one top-level software command list.
// A bound CB cannot also be a render target or UAV. SRVs can be implicitly
// unbound, so the same shortcut would be unsafe for shader resources.
struct ReplayCbs<'a> {
    physical: [[usize; 14]; 6],
    // The top-level list also owns the nested lists. A borrowed pair can
    // represent an explicit NULL binding. None means consult cb_shadow.
    borrowed: Option<[[Option<(&'a RetainedChild, &'a RetainedPc)>; 14]; 6]>,
}

impl ReplayCbs<'_> {
    #[inline]
    fn forget(&mut self, stage: usize, start: u32, count: usize) {
        if let Some(entries) = &mut self.borrowed {
            let first = (start as usize).min(14);
            entries[stage][first..(first + count).min(14)].fill(None);
        }
    }
    const UNKNOWN: usize = usize::MAX; // distinct from a known NULL binding

    #[inline]
    fn repeat(&mut self, stage: usize, slot: usize, pc: *mut c_void) -> bool {
        if stage >= 6 || slot >= 14 {
            return false;
        }
        let current = &mut self.physical[stage][slot];
        std::mem::replace(current, pc as usize) == pc as usize
    }
}

// A top-level list keeps every recorded view alive, including in its nested
// lists. Some(&RetainedPc(NULL)) is an explicit unbind, None inherits the
// context's source. This tracks logical remaps only, never driver bindings.
type ReplaySrvStage<'a> = [Option<&'a RetainedPc>; 128];

#[inline(always)]
fn borrow_replay_srvs<'a>(
    srvs: &mut [ReplaySrvStage<'a>], pc_slot_idx: usize, start: u32, views: &'a [RetainedPc],
) {
    let Some(stage) = pc_srv_slot_to_stage(pc_slot_idx) else { return };
    let Some(slots) = srvs.get_mut(stage) else { return };
    for (slot, view) in slots.iter_mut().skip(start as usize).zip(views) {
        *slot = Some(view);
    }
}

unsafe fn replay_recorded_cmds(imm_ctx: *mut c_void, cmds: &[RecCmd], depth: u32, restore: bool) {
    constant_ring::leave_buffers(imm_ctx, ctx_inner(imm_ctx));
    let v2 = depth < 16 && !cmds.is_empty() && (*imm_ctx.cast::<D3D11ContextXObj>()).abi_v2 == 1;
    let borrowed = if v2 && !(*imm_ctx.cast::<D3D11ContextXV2Obj>()).cb_shadow.is_null() {
        Some([[None; 14]; 6])
    } else {
        None
    };
    let mut bound = ReplayCbs { physical: [[ReplayCbs::UNKNOWN; 14]; 6], borrowed };
    // Keep the 768 optional references off the stack and share them across nested calls.
    let mut srvs = if v2 && !(*imm_ctx.cast::<D3D11ContextXV2Obj>()).srv_shadow.is_null() {
        vec![[None; 128]; 6]
    } else {
        Vec::new()
    };
    replay_with_bindings(imm_ctx, cmds, depth, restore, &mut bound, &mut srvs);
    // Retain the final sources before the caller can release the list.
    if let Some(entries) = &bound.borrowed {
        for (stage, slots) in entries.iter().enumerate() {
            for (slot, entry) in slots.iter().enumerate() {
                if let Some((wrap, pc)) = entry {
                    v2_shadow_cb_one(imm_ctx, STAGE_PC_CB_SLOT[stage], slot as u32, wrap.as_ptr(), pc.as_ptr());
                }
            }
        }
    }
    for (stage, slots) in srvs.iter().enumerate() {
        for (slot, entry) in slots.iter().enumerate() {
            if let Some(view) = entry {
                v2_shadow_srv_one(imm_ctx, STAGE_PC_SRV_SLOT[stage], slot as u32, view.as_ptr());
            }
        }
    }
}

unsafe fn replay_with_bindings<'a>(
    imm_ctx: *mut c_void, cmds: &'a [RecCmd], depth: u32, restore: bool, bound: &mut ReplayCbs<'a>,
    srvs: &mut [ReplaySrvStage<'a>],
) {
    if depth >= 16 || cmds.is_empty() {
        return;
    }
    let inner = ctx_inner(imm_ctx);
    let is_v2 = (*(imm_ctx as *const D3D11ContextXObj)).abi_v2 == 1;
    // V2 lists inherit the caller's rasterizer on entry. On exit, restore
    // it if requested, otherwise reset only a list-local override. Leaving
    // an overlay's culling mode active changes subsequent geometry lists.
    let mut caller_rs = RetainedPc(ptr::null_mut());
    if is_v2 && restore {
        let get: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) =
            std::mem::transmute(pc_slot(inner, 94));
        get(inner, &mut caller_rs.0); // RSGetState supplies the reference.
    }
    let mut local_rs_bound = false;
    let mut ptr_scratch = [ptr::null_mut(); 128];
    let trace = DIAG_TRACE_ACTIVE.load(Ordering::Relaxed);
    let mut remaining = cmds.iter();
    while let Some(cmd) = remaining.next() {
        memexport::before_recorded(imm_ctx, inner, cmd);
        match cmd {
            RecCmd::SetShader { pc_slot: s, obj, views } => {
                if *s == 69 && is_v2 {
                    (*imm_ctx.cast::<D3D11ContextXV2Obj>()).cs_uav_mask = *views as u16;
                }
                constant_ring::note_geometry(imm_ctx, *s, obj.as_ptr());
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
                    std::mem::transmute(pc_slot(inner, *s));
                f(inner, obj.as_ptr(), ptr::null(), 0);
            }
            RecCmd::IASetInputLayout(obj) => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(pc_slot(inner, 17));
                f(inner, obj.as_ptr());
            }
            RecCmd::IASetPrimitiveTopology(topo) => {
                let f: unsafe extern "system" fn(*mut c_void, u32) =
                    std::mem::transmute(pc_slot(inner, 24));
                f(inner, *topo);
            }
            RecCmd::BindRawSingle { pc_slot: s, slot, obj } => {
                borrow_replay_srvs(srvs, *s, *slot, std::slice::from_ref(obj));
                v2_shadow_cb_one(imm_ctx, *s, *slot, ptr::null_mut(), obj.as_ptr());
                if !pc_cb_slot_to_stage(*s).is_some_and(|st| {
                    bound.forget(st, *slot, 1);
                    bound.repeat(st, *slot as usize, obj.as_ptr())
                }) {
                    bind_raw_pc_slot(inner, *s, *slot, obj.as_ptr());
                }
            }
            RecCmd::BindSlotArray { pc_slot: s, start, objs } => {
                let n = objs.len().min(ptr_scratch.len());
                for i in 0..n {
                    ptr_scratch[i] = objs[i].as_ptr();
                }
                borrow_replay_srvs(srvs, *s, *start, &objs[..n]);
                v2_shadow_cb_arr(imm_ctx, *s, *start, &[], &ptr_scratch[..n]);
                if let Some(st) = pc_cb_slot_to_stage(*s) {
                    bound.forget(st, *start, n);
                    bound.physical[st].fill(ReplayCbs::UNKNOWN);
                }
                let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
                    std::mem::transmute(pc_slot(inner, *s));
                f(inner, *start, n as u32, ptr_scratch.as_ptr());
            }
            RecCmd::BindCbSingle { pc_slot: s, stage, slot, wrap, pc } => {
                sync_child_if_placement(inner, wrap.as_ptr(), ptr::null());
                if is_v2 && (*stage as usize) < 6 && (*slot as usize) < 14 {
                    (*(imm_ctx as *mut D3D11ContextXV2Obj)).pending_cbs[*stage as usize][*slot as usize] =
                        PendingPlaceCb::EMPTY;
                }
                if let Some(entries) = &mut bound.borrowed {
                    if let Some(st) = pc_cb_slot_to_stage(*s).filter(|_| *slot < 14) {
                        entries[st][*slot as usize] = Some((wrap, pc));
                    }
                } else {
                    v2_shadow_cb_one(imm_ctx, *s, *slot, wrap.as_ptr(), pc.as_ptr());
                }
                // Placement memory can change even when the binding does not.
                if !bound.repeat(*stage as usize, *slot as usize, pc.as_ptr()) {
                    bind_raw_pc_slot(inner, *s, *slot, pc.as_ptr());
                }
            }
            RecCmd::BindCbArray { pc_slot: s, stage, start, wraps, pcs } => {
                let n = pcs.len().min(ptr_scratch.len());
                let mut wrap_scratch = [ptr::null_mut(); 128];
                for i in 0..n {
                    let w = if i < wraps.len() { wraps[i].as_ptr() } else { ptr::null_mut() };
                    if !w.is_null() {
                        sync_child_if_placement(inner, w, ptr::null());
                    }
                    if is_v2 && (*stage as usize) < 6 {
                        let sl = (*start as usize).saturating_add(i);
                        if sl < 14 {
                            (*(imm_ctx as *mut D3D11ContextXV2Obj)).pending_cbs[*stage as usize][sl] =
                                PendingPlaceCb::EMPTY;
                        }
                    }
                    wrap_scratch[i] = w;
                    ptr_scratch[i] = pcs[i].as_ptr();
                }
                v2_shadow_cb_arr(imm_ctx, *s, *start, &wrap_scratch[..n], &ptr_scratch[..n]);
                if let Some(st) = pc_cb_slot_to_stage(*s) {
                    bound.forget(st, *start, n);
                    bound.physical[st].fill(ReplayCbs::UNKNOWN);
                }
                let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
                    std::mem::transmute(pc_slot(inner, *s));
                f(inner, *start, n as u32, ptr_scratch.as_ptr());
            }
            RecCmd::BindSrvSingle { pc_slot: s, slot, wrap, pc } => {
                sync_child_if_placement(inner, wrap.as_ptr(), ptr::null());
                borrow_replay_srvs(srvs, *s, *slot, std::slice::from_ref(pc));
                // Only merge adjacent views in the same shader stage. Samplers
                // share this command, but have a different slot limit.
                ptr_scratch[0] = pc.as_ptr();
                let mut n = 1;
                if *slot < 127 && pc_srv_slot_to_stage(*s).is_some() {
                    while let Some(RecCmd::BindSrvSingle { pc_slot, slot: next, wrap, pc }) = remaining.as_slice().first() {
                        if pc_slot != s || *next != *slot + n as u32 || *next >= 128 {
                            break;
                        }
                        sync_child_if_placement(inner, wrap.as_ptr(), ptr::null());
                        borrow_replay_srvs(srvs, *s, *next, std::slice::from_ref(pc));
                        ptr_scratch[n] = pc.as_ptr();
                        n += 1;
                        remaining.next();
                    }
                }
                bind_pc_slots(inner, *s, *slot, &ptr_scratch[..n]);
            }
            RecCmd::BindSrvArray { pc_slot: s, start, wraps, pcs } => {
                let n = pcs.len().min(ptr_scratch.len());
                for i in 0..n {
                    if i < wraps.len() {
                        sync_child_if_placement(inner, wraps[i].as_ptr(), ptr::null());
                    }
                    ptr_scratch[i] = pcs[i].as_ptr();
                }
                borrow_replay_srvs(srvs, *s, *start, &pcs[..n]);
                let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
                    std::mem::transmute(pc_slot(inner, *s));
                f(inner, *start, n as u32, ptr_scratch.as_ptr());
            }
            RecCmd::RemapCb { dst_stage, dst_slot, src_stage, src_slot } => {
                exec_remap_cb_imm(imm_ctx, *dst_stage as usize, *dst_slot as usize, *src_stage as usize, *src_slot as usize, Some(bound));
            }
            RecCmd::RemapSrv { dst_stage, dst_slot, src_stage, src_slot } => {
                exec_remap_srv_imm(
                    imm_ctx, *dst_stage as usize, *dst_slot as usize, *src_stage as usize, *src_slot as usize,
                    Some((&mut remaining, &mut ptr_scratch)), srvs,
                );
            }
            RecCmd::CSSetUavs { start, uavs, init_counts } => {
                let n = uavs.len().min(ptr_scratch.len());
                if (*(imm_ctx as *const D3D11ContextXObj)).abi_v2 == 1 {
                    let v2 = &mut *(imm_ctx as *mut D3D11ContextXV2Obj);
                    for i in 0..n {
                        let sl = (*start as usize).saturating_add(i);
                        if sl < 8 {
                            v2.ce_inline_uavs[sl].active = false;
                            v2.ce_inline_uavs[sl].dispatch_armed = false;
                        }
                    }
                }
                for i in 0..n {
                    ptr_scratch[i] = uavs[i].as_ptr();
                }
                let ic_ptr = if init_counts.is_empty() { ptr::null() } else { init_counts.as_ptr() };
                let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32) =
                    std::mem::transmute(pc_slot(inner, 68));
                f(inner, *start, n as u32, ptr_scratch.as_ptr(), ic_ptr);
            }
            RecCmd::UploadAndBindDynamicCb { stage, slot, data } => {
                if let Some(bindings) = bound.physical.get_mut(*stage as usize) {
                    bindings.fill(ReplayCbs::UNKNOWN);
                }
                upload_and_bind_dynamic_cb_imm(imm_ctx, *stage as usize, *slot as usize, data, Some(bound));
            }
            RecCmd::UploadAndBindDynamicVb { slot, stride, data } => {
                upload_and_bind_ce_inline_vb_imm(imm_ctx, inner, *slot, data, *stride);
            }
            RecCmd::IASetVertexBuffers { start, wraps, pcs, strides, offsets } => {
                let n = pcs.len().min(ptr_scratch.len());
                for i in 0..n {
                    if i < wraps.len() {
                        sync_child_if_placement(inner, wraps[i].as_ptr(), ptr::null());
                    }
                    ptr_scratch[i] = pcs[i].as_ptr();
                }
                let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32, *const u32) =
                    std::mem::transmute(pc_slot(inner, 18));
                f(inner, *start, n as u32, ptr_scratch.as_ptr(), strides.as_ptr(), offsets.as_ptr());
            }
            RecCmd::IASetIndexBuffer { wrap, pc_buf, pc_fmt, offset } => {
                sync_child_if_placement(inner, wrap.as_ptr(), ptr::null());
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) =
                    std::mem::transmute(pc_slot(inner, 19));
                f(inner, pc_buf.as_ptr(), *pc_fmt, *offset);
            }
            RecCmd::SOSetTargets { bufs, offsets } => {
                let n = bufs.len().min(ptr_scratch.len());
                for i in 0..n {
                    ptr_scratch[i] = bufs[i].as_ptr();
                }
                let off_ptr = if offsets.is_empty() { ptr::null() } else { offsets.as_ptr() };
                let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *const u32) =
                    std::mem::transmute(pc_slot(inner, 37));
                f(inner, n as u32, ptr_scratch.as_ptr(), off_ptr);
            }
            RecCmd::OMSetRenderTargets { rtvs, dsv } => {
                let n = rtvs.len().min(ptr_scratch.len());
                for i in 0..n {
                    ptr_scratch[i] = rtvs[i].as_ptr();
                }
                let rtv_ptr = if n == 0 { ptr::null() } else { ptr_scratch.as_ptr() };
                diag_log_om(n, rtv_ptr, dsv.as_ptr(), 0, 0);
                htile::targets(imm_ctx, inner, n, rtv_ptr, dsv.as_ptr());
                let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void) =
                    std::mem::transmute(pc_slot(inner, 33));
                f(inner, n as u32, rtv_ptr, dsv.as_ptr());
            }
            RecCmd::OMSetRenderTargetsAndUavs { keep_rtvs, keep_uavs, rtvs, dsv, uav_start, uavs, init_counts } => {
                let nr = rtvs.len().min(8);
                let mut r_arr = [ptr::null_mut(); 8];
                for i in 0..nr {
                    r_arr[i] = rtvs[i].as_ptr();
                }
                let nu = uavs.len().min(ptr_scratch.len());
                for i in 0..nu {
                    ptr_scratch[i] = uavs[i].as_ptr();
                }
                let ic_ptr = if init_counts.is_empty() { ptr::null() } else { init_counts.as_ptr() };
                let num_rtvs = if *keep_rtvs { D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL } else { nr as u32 };
                let num_uavs = if *keep_uavs { D3D11_KEEP_UNORDERED_ACCESS_VIEWS } else { nu as u32 };
                let pc_rtvs = if nr == 0 { ptr::null() } else { r_arr.as_ptr() };
                let pc_uavs = if nu == 0 { ptr::null() } else { ptr_scratch.as_ptr() };
                diag_log_om(nr, pc_rtvs, dsv.as_ptr(), *uav_start, nu);
                htile::targets(imm_ctx, inner, num_rtvs as usize, pc_rtvs, dsv.as_ptr());
                let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void, u32, u32, *const *mut c_void, *const u32) =
                    std::mem::transmute(pc_slot(inner, 34));
                f(inner, num_rtvs, pc_rtvs, dsv.as_ptr(), *uav_start, num_uavs, pc_uavs, ic_ptr);
            }
            RecCmd::OMSetBlendState { state, factor, sample_mask } => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32, u32) =
                    std::mem::transmute(pc_slot(inner, 35));
                f(inner, state.as_ptr(), factor.as_ptr(), *sample_mask);
            }
            RecCmd::OMSetSampleMask(mask) => apply_sample_mask(inner, *mask),
            RecCmd::OMSetDepthStencilState { state, stencil_ref } => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
                    std::mem::transmute(pc_slot(inner, 36));
                f(inner, state.as_ptr(), *stencil_ref);
            }
            RecCmd::RSSetState(state) => {
                set_pc_rasterizer(inner, state.as_ptr());
                local_rs_bound = !state.as_ptr().is_null();
            }
            RecCmd::RSSetViewports(vps) => {
                let f: unsafe extern "system" fn(*mut c_void, u32, *const [f32; 6]) =
                    std::mem::transmute(pc_slot(inner, 44));
                f(inner, vps.len() as u32, if vps.is_empty() { ptr::null() } else { vps.as_ptr() });
            }
            RecCmd::RSSetScissorRects(rects) => {
                let f: unsafe extern "system" fn(*mut c_void, u32, *const [i32; 4]) =
                    std::mem::transmute(pc_slot(inner, 45));
                f(inner, rects.len() as u32, if rects.is_empty() { ptr::null() } else { rects.as_ptr() });
            }
            RecCmd::ClearRtv { rtv, rgba } => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32) =
                    std::mem::transmute(pc_slot(inner, 50));
                f(inner, rtv.as_ptr(), rgba.as_ptr());
            }
            RecCmd::ClearUavUint { uav, vals } => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const u32) =
                    std::mem::transmute(pc_slot(inner, 51));
                f(inner, uav.as_ptr(), vals.as_ptr());
            }
            RecCmd::ClearUavFloat { uav, vals } => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32) =
                    std::mem::transmute(pc_slot(inner, 52));
                f(inner, uav.as_ptr(), vals.as_ptr());
            }
            RecCmd::ClearDsv { dsv, flags, depth, stencil } => {
                if trace {
                    crate::xlog_info!(
                        "d3d11x: DIAG ClearDSV(rec, dsv=[{}], flags={flags:#x}, depth={depth}, stencil={stencil})",
                        diag_describe_view(dsv.as_ptr())
                    );
                }
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, f32, u8) =
                    std::mem::transmute(pc_slot(inner, 53));
                f(inner, dsv.as_ptr(), *flags, *depth, *stencil);
            }
            RecCmd::DrawIndexed { count, start, base_vertex } => {
                if trace {
                    DIAG_PASS_DRAWS.fetch_add(1, Ordering::Relaxed);
                    if DIAG_1920_OM_ACTIVE.load(Ordering::Relaxed) {
                        let dn = DIAG_DUMP_COUNT.fetch_add(1, Ordering::Relaxed);
                        if matches!(dn, 0 | 1 | 2 | 10 | 50 | 200) {
                            dump_pc_draw_state(imm_ctx, dn as u64, *count, *start, *base_vertex);
                        }
                    } else if DIAG_VIDEO_OM_ACTIVE.load(Ordering::Relaxed) {
                        let vn = DIAG_VIDEO_DUMP_COUNT.fetch_add(1, Ordering::Relaxed);
                        if vn < 4 {
                            dump_pc_draw_state(imm_ctx, vn as u64, *count, *start, *base_vertex);
                        }
                    }
                }
                let f: unsafe extern "system" fn(*mut c_void, u32, u32, i32) =
                    std::mem::transmute(pc_slot(inner, 12));
                f(inner, *count, *start, *base_vertex);
            }
            RecCmd::Draw { count, start } => {
                if trace {
                    DIAG_PASS_DRAWS.fetch_add(1, Ordering::Relaxed);
                    if DIAG_VIDEO_OM_ACTIVE.load(Ordering::Relaxed) {
                        let vn = DIAG_VIDEO_DUMP_COUNT.fetch_add(1, Ordering::Relaxed);
                        if vn < 4 {
                            dump_pc_draw_state(imm_ctx, vn as u64, *count, *start, 0);
                        }
                    }
                }
                let f: unsafe extern "system" fn(*mut c_void, u32, u32) =
                    std::mem::transmute(pc_slot(inner, 13));
                f(inner, *count, *start);
            }
            RecCmd::DrawIndexedInstanced { idx_count, inst_count, start_idx, base_vtx, start_inst } => {
                if trace {
                    DIAG_PASS_DRAWS.fetch_add(1, Ordering::Relaxed);
                    if DIAG_1920_OM_ACTIVE.load(Ordering::Relaxed) {
                        let dn = DIAG_DUMP_COUNT.fetch_add(1, Ordering::Relaxed);
                        if matches!(dn, 0 | 1 | 2 | 10 | 50 | 200) {
                            crate::xlog_info!(
                                "d3d11x: DIAG DrawIdxInst(dn={dn}, idx={idx_count}, inst={inst_count}, start={start_idx}, base={base_vtx}, sinst={start_inst})"
                            );
                            dump_pc_draw_state(imm_ctx, dn as u64, *idx_count, *start_idx, *base_vtx);
                        }
                    }
                }
                let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32) =
                    std::mem::transmute(pc_slot(inner, 20));
                f(inner, *idx_count, *inst_count, *start_idx, *base_vtx, *start_inst);
            }
            RecCmd::DrawInstanced { vtx_count, inst_count, start_vtx, start_inst } => {
                if trace { DIAG_PASS_DRAWS.fetch_add(1, Ordering::Relaxed); }
                let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32) =
                    std::mem::transmute(pc_slot(inner, 21));
                f(inner, *vtx_count, *inst_count, *start_vtx, *start_inst);
            }
            RecCmd::DrawAuto => {
                if trace { DIAG_PASS_DRAWS.fetch_add(1, Ordering::Relaxed); }
                let f: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(pc_slot(inner, 38));
                f(inner);
            }
            RecCmd::DrawIndexedInstancedIndirect { buf, offset } => {
                if trace { DIAG_PASS_DRAWS.fetch_add(1, Ordering::Relaxed); }
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
                    std::mem::transmute(pc_slot(inner, 39));
                f(inner, buf.as_ptr(), *offset);
            }
            RecCmd::DrawInstancedIndirect { buf, offset } => {
                if trace { DIAG_PASS_DRAWS.fetch_add(1, Ordering::Relaxed); }
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
                    std::mem::transmute(pc_slot(inner, 40));
                f(inner, buf.as_ptr(), *offset);
            }
            RecCmd::Dispatch { x, y, z } => {
                if trace { DIAG_PASS_DISPATCH.fetch_add(1, Ordering::Relaxed); }
                flat_views::with_fitting_shader(inner, || htile::dispatch(imm_ctx, inner, *x, *y, *z));
                placement_uavs::dispatched(imm_ctx, inner);
            }
            RecCmd::DispatchIndirect { buf, offset } => {
                htile::discard_pending(imm_ctx);
                if trace { DIAG_PASS_DISPATCH.fetch_add(1, Ordering::Relaxed); }
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
                    std::mem::transmute(pc_slot(inner, 42));
                flat_views::with_fitting_shader(inner, || f(inner, buf.as_ptr(), *offset));
                placement_uavs::dispatched(imm_ctx, inner);
            }
            RecCmd::CopySubresourceRegion { dst, dst_sub, dx, dy, dz, src, src_sub, has_box, src_box } => {
                let b_ptr = if *has_box { src_box.as_ptr() as *const c_void } else { ptr::null() };
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, *mut c_void, u32, *const c_void) =
                    std::mem::transmute(pc_slot(inner, 46));
                placement_cache::invalidate(dst.as_ptr());
                f(inner, dst.as_ptr(), *dst_sub, *dx, *dy, *dz, src.as_ptr(), *src_sub, b_ptr);
            }
            RecCmd::CopyResource { dst, src } => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
                    std::mem::transmute(pc_slot(inner, 47));
                placement_cache::invalidate(dst.as_ptr());
                f(inner, dst.as_ptr(), src.as_ptr());
            }
            RecCmd::UpdateSubresource { wrap, dst, dst_sub, has_box, dst_box, data, row_pitch, depth_pitch } => {
                let box_range = if *has_box { Some((dst_box[0], dst_box[3])) } else { None };
                mirror_update_into_placement_buf(wrap.as_ptr(), *dst_sub, box_range, UpdateSource::Recorded(data));
                let b_ptr = if *has_box { dst_box.as_ptr() as *const D3D11BoxRaw } else { ptr::null() };
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D11BoxRaw, *const c_void, u32, u32) =
                    std::mem::transmute(pc_slot(inner, 48));
                placement_cache::invalidate(dst.as_ptr());
                f(inner, dst.as_ptr(), *dst_sub, b_ptr, data.as_ptr() as *const c_void, *row_pitch, *depth_pitch);
            }
            RecCmd::UploadMap { pc_res, subresource, map_type, data, row_pitch, is_tex2d } => {
                let map_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
                    std::mem::transmute(pc_slot(inner, 14));
                let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
                    std::mem::transmute(pc_slot(inner, 15));
                let mut mapped = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
                placement_cache::invalidate(pc_res.as_ptr());
                let mut hr = map_fn(inner, pc_res.as_ptr(), *subresource, *map_type, 0, &mut mapped);
                if hr < 0 && *map_type != 4 {
                    hr = map_fn(inner, pc_res.as_ptr(), *subresource, 4, 0, &mut mapped);
                }
                if hr >= 0 && !mapped.p_data.is_null() {
                    if *is_tex2d && *row_pitch > 0 && mapped.row_pitch > 0 {
                        let rp = *row_pitch as usize;
                        let rows = data.len() / rp;
                        let copy_w = rp.min(mapped.row_pitch as usize);
                        for r in 0..rows {
                            ptr::copy_nonoverlapping(
                                data.as_ptr().add(r * rp),
                                mapped.p_data.add(r * mapped.row_pitch as usize),
                                copy_w,
                            );
                        }
                    } else if !data.is_empty() {
                        ptr::copy_nonoverlapping(data.as_ptr(), mapped.p_data, data.len());
                    }
                    unmap_fn(inner, pc_res.as_ptr(), *subresource);
                }
            }
            RecCmd::CopyStructureCount { dst, off, src_uav } => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void) =
                    std::mem::transmute(pc_slot(inner, 49));
                placement_cache::invalidate(dst.as_ptr());
                f(inner, dst.as_ptr(), *off, src_uav.as_ptr());
            }
            RecCmd::GenerateMips(srv) => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(pc_slot(inner, 54));
                f(inner, srv.as_ptr());
            }
            RecCmd::SetResourceMinLod { res, lod, pending } => {
                set_pc_min_lod(inner, res.as_ptr(), *lod, pending.as_deref());
            }
            RecCmd::ResolveSubresource { dst, dst_sub, src, src_sub, fmt } => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, u32) =
                    std::mem::transmute(pc_slot(inner, 57));
                f(inner, dst.as_ptr(), *dst_sub, src.as_ptr(), *src_sub, *fmt);
            }
            RecCmd::Query(query) => { query.execute(); }
            RecCmd::Begin(q) => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(pc_slot(inner, 27));
                f(inner, q.as_ptr());
            }
            RecCmd::End(q) => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(pc_slot(inner, 28));
                f(inner, q.as_ptr());
            }
            RecCmd::SetPredication { pred, value } => {
                let f: unsafe extern "system" fn(*mut c_void, *mut c_void, i32) =
                    std::mem::transmute(pc_slot(inner, 30));
                f(inner, pred.as_ptr(), *value);
            }
            RecCmd::ExecuteCommandList { cmds, restore } => {
                replay_with_bindings(imm_ctx, cmds, depth + 1, *restore, bound, srvs);
            }
        }
    }
    if is_v2 && (restore || local_rs_bound) {
        set_pc_rasterizer(inner, caller_rs.as_ptr());
    }
}

// ---------------------------------------------------------------------------------------
// D3D11ContextXWrapper — exact Xbox One layout with embedded inline `m_Function` @ 0x1A8!
// ---------------------------------------------------------------------------------------

const CTX_VTBL_LEN: usize = 300;

#[repr(C)]
struct D3D11ContextXObj {
    vtbl: *const [usize; CTX_VTBL_LEN],    // 0x000
    refs: AtomicU32,                       // 0x008
    abi_v2: u32,                           // 0x00C (0 = ABI v1)
    dev_wrapper: *mut c_void,              // 0x010 (ID3D11DeviceChildData::m_pDevice)
    private_data: *mut c_void,             // 0x018 (ID3D11DeviceChildData::m_pPrivateData)
    tiny_device: [u8; 0x148],              // 0x020..0x168 (D3D11XTinyDevice)
    out_of_line_flags: [u8; 0x40],         // 0x168..0x1A8 (byte 0 = 1 -> out-of-line calls!)
    m_function: [usize; CTX_VTBL_LEN],     // 0x1A8.. (inline copy of vtbl!)
    inner: *mut c_void,                    // real PC ID3D11DeviceContext
    batch_start: usize,
    batch_capacity: u32,
    recorder: *mut DeferredRecorder,       // non-null on deferred contexts (inheriting SW CL)
}

#[derive(Clone, Copy)]
struct BoundPlacementBuf {
    child: *mut c_void, // AddRef'd D3D11ChildObj
    base_va: usize,
    byte_width: u32,
    stride: u32,         // vertex stride (VB) or index size 2/4 (IB)
    pending_sync: bool,  // true for va==NULL placeholder VB/IB synced right before Draw*
    draw_range: bool,    // immediate VB ring, or a zero-offset placement IB supplying its bounds
    synced_len: usize,   // bytes already uploaded for current bind
    dirty_lo: usize,     // usize::MAX when clean
    dirty_hi: usize,     // 0 when clean
}

impl BoundPlacementBuf {
    const EMPTY: Self = Self {
        child: ptr::null_mut(),
        base_va: 0,
        byte_width: 0,
        stride: 0,
        pending_sync: false,
        draw_range: false,
        synced_len: 0,
        dirty_lo: usize::MAX,
        dirty_hi: 0,
    };
}

#[derive(Clone, Copy)]
struct PendingPlaceCb {
    base_va: usize,
    dirty: bool,
    uploaded_bytes: u32,
}

impl PendingPlaceCb {
    const EMPTY: Self = Self {
        base_va: 0,
        dirty: false,
        uploaded_bytes: 0,
    };
}

const CB_BUCKET_SIZES: [u32; 4] = [1024, 4096, 16384, 65536];

const CE_RING_DWORDS: usize = 4096;
const CE_RING_HEADROOM: usize = 128;

#[derive(Copy, Clone)]
struct CeGpuVb {
    buf: *mut c_void,
    cap: u32,
    src_buf: *mut c_void,
    src_off: u32,
    len: usize,
    range_gen: u64,
    net_swap: u32,
}

impl CeGpuVb {
    const EMPTY: Self = Self {
        buf: ptr::null_mut(),
        cap: 0,
        src_buf: ptr::null_mut(),
        src_off: 0,
        len: 0,
        range_gen: 0,
        net_swap: 0,
    };
}

#[derive(Copy, Clone)]
struct CeInlineUav {
    gpu_buf: *mut c_void,
    staging_buf: *mut c_void,
    pc_uav: *mut c_void,
    cap_bytes: u32,
    stride: u32,
    num_elements: u32,
    va: usize,
    byte_len: usize,
    active: bool,
    resident: bool,
    own: bool,
    fresh_seed: bool,
    dispatch_armed: bool,
}

impl CeInlineUav {
    const EMPTY: Self = Self {
        gpu_buf: ptr::null_mut(),
        staging_buf: ptr::null_mut(),
        pc_uav: ptr::null_mut(),
        cap_bytes: 0,
        stride: 0,
        num_elements: 0,
        va: 0,
        byte_len: 0,
        active: false,
        resident: false,
        own: false,
        fresh_seed: false,
        dispatch_armed: false,
    };
}

#[repr(C)]
struct D3D11ContextXV2Obj {
    vtbl: *const [usize; CTX_VTBL_LEN],    // 0x000
    refs: AtomicU32,                       // 0x008
    abi_v2: u32,                           // 0x00C (1 = ABI v2+)
    dev_wrapper: *mut c_void,              // 0x010 (ID3D11DeviceChildData::m_pDevice)
    private_data: *mut c_void,             // 0x018 (ID3D11DeviceChildData::m_pPrivateData)
    tiny_device_head: [u8; 0x30],          // 0x020..0x050 (incl. batch ptrs @ 0x40, 0x48)
    ce_current: *mut u32,                  // 0x050 (D3D11XTinyDevice::m_pCeCurrent)
    ce_end: *mut u32,                      // 0x058 (D3D11XTinyDevice::m_pCeEnd)
    tiny_device_tail: [u8; 0x108],         // 0x060..0x168
    // D3D11XShaderUserDataManagerDraw (0x228 B = 0x168..0x390):
    udm_dirty_flags: u32,                  // 0x168
    udm_reserved1: u32,                    // 0x16C
    udm_topology: u64,                     // 0x170 (inline IASetPrimitiveTopology writes here)
    udm_input_layout: *mut c_void,         // 0x178
    udm_vs: *mut c_void,                   // 0x180
    udm_ps: *mut c_void,                   // 0x188
    udm_reserved2: [u32; 128],             // 0x190..0x390
    out_of_line_flags: [u8; 0x40],         // 0x390..0x3D0 (byte 0 = 0xFF -> all out-of-line!)
    m_function: [usize; CTX_VTBL_LEN],     // 0x3D0.. (inline copy of vtbl!)
    inner: *mut c_void,                    // real PC ID3D11DeviceContext
    last_topology: u64,                    // cached udm_topology for change detection
    bound_vbs: [BoundPlacementBuf; 16],    // tracked placement VBs + deferred dirty ranges
    bound_ib: BoundPlacementBuf,           // tracked placement IB + deferred dirty range
    batch_start: usize,                    // active BeginResourceBatch buffer start
    batch_capacity: u32,                   // active BeginResourceBatch buffer capacity
    // Per-context DXBC-sized deferred FastCB optimization (stages: 0=VS,1=HS,2=DS,3=GS,4=PS,5=CS)
    shader_cb_known: [bool; 6],
    shader_cb_sizes: [[u32; 14]; 6],
    pending_cbs: [[PendingPlaceCb; 14]; 6],
    cb_buckets: [[[*mut c_void; 4]; 14]; 6], // lazily created DYNAMIC CBs (1K/4K/16K/64K)
    cached_va_base: usize,                 // cached VirtualQuery readable region start
    cached_va_end: usize,                  // cached VirtualQuery readable region end
    deferred_targets: Option<DeferredTargets>,
    htile: htile::State,
    mem_export: memexport::State,
    export_skip: export_skip::State,
    trident_registers: OnceLock<Box<[AtomicU32; 1024]>>,
    index_copy: primitives::IndexCopy,     // CPU copy of indices given through the virtual GPU interface
    recorder: *mut DeferredRecorder,       // non-null on deferred contexts (inheriting SW CL)
    srv_shadow: *mut [[RetainedPc; 128]; 6], // immediate-context bound SRVs per stage (for slot 160 remap)
    cb_shadow: *mut [[(RetainedChild, RetainedPc); 14]; 6], // immediate-context bound CBs per stage (for slot 159 remap)
    ce_ring_base: *mut u32,                // owned CE ring buffer base (CE_RING_DWORDS u32s)
    ce_inline_vbs: [(*mut c_void, u32); 16], // dynamic PC VBs for inline raw-VA CE vertex buffers
    ce_inline_vbs_small: [[*mut c_void; 4]; 16], // lazy 4/16/64/128 KiB dynamic PC VBs per slot
    ce_gpu_vbs: [CeGpuVb; 16],             // default PC VBs for GPU-forwarded dirty memexport VBs
    ce_inline_uavs: [CeInlineUav; 8],      // structured GPU+staging buffers for inline CS UAVs
    ce_uav_seeds: [Vec<u8>; 8],            // pre-dispatch baseline bytes for diff-only UAV readback
    cs_uav_mask: u16,                      // 0x100 | bitmask of currently bound CS u0..u7 (0 = unknown)
    trident_ib_ring: Mutex<trident::IbRing>,
    inline_vbs: vb_cache::VbCache,         // buffers of inline vertex data that stays the same
    tables: constant_ring::Tables,         // where the bound shaders read the constant ring's table
}

const STAGE_PC_CB_SLOT: [usize; 6] = [7, 62, 66, 22, 16, 71];
const STAGE_PC_SRV_SLOT: [usize; 6] = [25, 59, 63, 31, 8, 67];

#[inline(always)]
const fn pc_cb_slot_to_stage(pc_slot_idx: usize) -> Option<usize> {
    match pc_slot_idx {
        7  => Some(0), // VS
        62 => Some(1), // HS
        66 => Some(2), // DS
        22 => Some(3), // GS
        16 => Some(4), // PS
        71 => Some(5), // CS
        _  => None,
    }
}

// Keep the remap source alive independently of placement uploads and PC binds.
// Different wrappers may refer to the same PC buffer.
#[inline(always)]
unsafe fn update_shadow_cb(entry: &mut (RetainedChild, RetainedPc), wrap: *mut c_void, pc: *mut c_void) {
    match (entry.0.as_ptr() != wrap, entry.1.as_ptr() != pc) {
        (true, true) => *entry = (RetainedChild::from_raw(wrap), RetainedPc::from_raw(pc)),
        (true, false) => entry.0 = RetainedChild::from_raw(wrap),
        (false, true) => entry.1 = RetainedPc::from_raw(pc),
        (false, false) => {}
    }
}

#[inline(always)]
unsafe fn v2_shadow_cb_one(
    imm_ctx: *mut c_void,
    pc_slot_idx: usize,
    slot: u32,
    wrap: *mut c_void,
    pc_cb: *mut c_void,
) {
    let Some(stage) = pc_cb_slot_to_stage(pc_slot_idx) else { return };
    if slot >= 14 || (*(imm_ctx as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    let v2 = &*(imm_ctx as *const D3D11ContextXV2Obj);
    if !v2.cb_shadow.is_null() {
        update_shadow_cb(&mut (*v2.cb_shadow)[stage][slot as usize], wrap, pc_cb);
    }
}

#[inline(always)]
unsafe fn v2_shadow_cb_arr(
    imm_ctx: *mut c_void,
    pc_slot_idx: usize,
    start: u32,
    wraps: &[*mut c_void],
    pcs: &[*mut c_void],
) {
    let Some(stage) = pc_cb_slot_to_stage(pc_slot_idx) else { return };
    if (*(imm_ctx as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    let v2 = &*(imm_ctx as *const D3D11ContextXV2Obj);
    if v2.cb_shadow.is_null() {
        return;
    }
    for (i, &p) in pcs.iter().enumerate() {
        let sl = (start as usize).saturating_add(i);
        if sl < 14 {
            let w = if i < wraps.len() { wraps[i] } else { ptr::null_mut() };
            update_shadow_cb(&mut (*v2.cb_shadow)[stage][sl], w, p);
        }
    }
}

unsafe fn v2_clear_cb_shadow(imm_ctx: *mut c_void) {
    if (*(imm_ctx as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    let v2 = &*(imm_ctx as *const D3D11ContextXV2Obj);
    if !v2.cb_shadow.is_null() {
        for st in &mut *v2.cb_shadow {
            for sl in st.iter_mut() {
                *sl = (RetainedChild(ptr::null_mut()), RetainedPc(ptr::null_mut()));
            }
        }
    }
}

unsafe fn exec_remap_cb_imm(
    imm_ctx: *mut c_void,
    dst_stage: usize,
    dst_slot: usize,
    src_stage: usize,
    src_slot: usize,
    bound: Option<&mut ReplayCbs<'_>>,
) {
    if dst_stage >= 6 || src_stage >= 6 || dst_slot >= 14 || src_slot >= 14 {
        return;
    }
    if (*(imm_ctx as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    let v2 = &mut *(imm_ctx as *mut D3D11ContextXV2Obj);
    if v2.cb_shadow.is_null() {
        return;
    }
    let borrowed = bound.as_ref().and_then(|b| b.borrowed.as_ref())
        .and_then(|entries| entries[src_stage][src_slot]);
    let (wrap_ptr, pc_cb) = if let Some((wrap, pc)) = borrowed {
        (wrap.as_ptr(), pc.as_ptr())
    } else {
        let entry = &(*v2.cb_shadow)[src_stage][src_slot];
        (entry.0.as_ptr(), entry.1.as_ptr())
    };
    v2.pending_cbs[dst_stage][dst_slot] = PendingPlaceCb::EMPTY;
    if d3d11_diag_enabled() {
        let n = DIAG_S159.fetch_add(1, Ordering::Relaxed);
        if !pc_cb.is_null() {
            DIAG_S159_NONNULL.fetch_add(1, Ordering::Relaxed);
        }
        if n < 16 {
            crate::xlog_info!(
                "d3d11x: DIAG RemapCb(#{n}, dst=({dst_stage},{dst_slot}) <= src=({src_stage},{src_slot}) -> pc_cb={:#x})",
                pc_cb as usize
            );
        }
    }
    sync_child_if_placement(v2.inner, wrap_ptr, ptr::null());
    // Bind directly to PC D3D11 without overwriting cb_shadow[dst_stage][dst_slot],
    // preserving identity-remap restore semantics.
    if !bound.is_some_and(|b| b.repeat(dst_stage, dst_slot, pc_cb)) {
        bind_raw_pc_slot(v2.inner, STAGE_PC_CB_SLOT[dst_stage], dst_slot as u32, pc_cb);
    }
}

unsafe extern "system" fn ctx_remap_cb_v2(
    this: *mut c_void,
    dst_stage: u32,
    dst_slot: u32,
    src_stage: u32,
    src_slot: u32,
) {
    if dst_stage >= 6 || src_stage >= 6 || dst_slot >= 14 || src_slot >= 14 {
        return;
    }
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::RemapCb {
            dst_stage: dst_stage as u8,
            dst_slot: dst_slot as u8,
            src_stage: src_stage as u8,
            src_slot: src_slot as u8,
        });
        return;
    }
    exec_remap_cb_imm(this, dst_stage as usize, dst_slot as usize, src_stage as usize, src_slot as usize, None);
}

#[inline(always)]
const fn pc_srv_slot_to_stage(pc_slot_idx: usize) -> Option<usize> {
    match pc_slot_idx {
        25 => Some(0), // VS
        59 => Some(1), // HS
        63 => Some(2), // DS
        31 => Some(3), // GS
        8  => Some(4), // PS
        67 => Some(5), // CS
        _  => None,
    }
}

#[inline(always)]
unsafe fn update_shadow_srv(entry: &mut RetainedPc, pc: *mut c_void) {
    if entry.as_ptr() != pc {
        *entry = RetainedPc::from_raw(pc);
    }
}

#[inline(always)]
unsafe fn v2_shadow_srv_one(imm_ctx: *mut c_void, pc_slot_idx: usize, slot: u32, pc_srv: *mut c_void) {
    let Some(stage) = pc_srv_slot_to_stage(pc_slot_idx) else { return };
    if slot >= 128 || (*(imm_ctx as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    let v2 = &*(imm_ctx as *const D3D11ContextXV2Obj);
    if !v2.srv_shadow.is_null() {
        update_shadow_srv(&mut (*v2.srv_shadow)[stage][slot as usize], pc_srv);
        constant_ring::note_views(imm_ctx, stage, slot as usize, 1);
    }
}

#[inline(always)]
unsafe fn v2_shadow_srv_arr(imm_ctx: *mut c_void, pc_slot_idx: usize, start: u32, pcs: &[*mut c_void]) {
    let Some(stage) = pc_srv_slot_to_stage(pc_slot_idx) else { return };
    if (*(imm_ctx as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    let v2 = &*(imm_ctx as *const D3D11ContextXV2Obj);
    if v2.srv_shadow.is_null() {
        return;
    }
    for (i, &p) in pcs.iter().enumerate() {
        let sl = (start as usize).saturating_add(i);
        if sl < 128 {
            update_shadow_srv(&mut (*v2.srv_shadow)[stage][sl], p);
        }
    }
    constant_ring::note_views(imm_ctx, stage, start as usize, pcs.len());
}

unsafe fn v2_clear_srv_shadow(imm_ctx: *mut c_void) {
    if (*(imm_ctx as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    let v2 = &mut *(imm_ctx as *mut D3D11ContextXV2Obj);
    v2.tables = constant_ring::Tables::new();
    if !v2.srv_shadow.is_null() {
        for st in &mut *v2.srv_shadow {
            for sl in st.iter_mut() {
                *sl = RetainedPc(ptr::null_mut());
            }
        }
    }
}

unsafe fn exec_remap_srv_imm(
    imm_ctx: *mut c_void,
    dst_stage: usize,
    dst_slot: usize,
    src_stage: usize,
    src_slot: usize,
    batch: Option<(&mut std::slice::Iter<'_, RecCmd>, &mut [*mut c_void; 128])>,
    srvs: &[ReplaySrvStage<'_>],
) {
    if dst_stage >= 6 || src_stage >= 6 || dst_slot >= 128 || src_slot >= 128 {
        return;
    }
    if (*(imm_ctx as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    let v2 = &*(imm_ctx as *const D3D11ContextXV2Obj);
    if v2.srv_shadow.is_null() {
        return;
    }
    let source = |stage: usize, slot: usize| {
        srvs.get(stage).and_then(|slots| slots[slot])
            .unwrap_or_else(|| &(*v2.srv_shadow)[stage][slot]).as_ptr()
    };
    let pc_srv = source(src_stage, src_slot);
    let mut from_table = constant_ring::has_buffer(src_slot);
    if d3d11_diag_enabled() {
        let n = DIAG_S160.fetch_add(1, Ordering::Relaxed);
        if !pc_srv.is_null() {
            DIAG_S160_NONNULL.fetch_add(1, Ordering::Relaxed);
        }
        if n < 16 {
            crate::xlog_info!(
                "d3d11x: DIAG RemapSrv(#{n}, dst=({dst_stage},{dst_slot}) <= src=({src_stage},{src_slot}) -> pc_srv={:#x})",
                pc_srv as usize
            );
        }
    } else if let Some((remaining, views)) = batch {
        // Remaps only read the original bindings, even when a destination
        // is the source of the next remap. Leave the shadow untouched.
        views[0] = pc_srv;
        let mut n = 1;
        while let Some(RecCmd::RemapSrv { dst_stage: stage, dst_slot: slot, src_stage: src, src_slot: index }) =
            remaining.as_slice().first()
        {
            if *stage as usize != dst_stage || *slot as usize != dst_slot + n
                || *slot >= 128 || *src >= 6 || *index >= 128
            {
                break;
            }
            views[n] = source(*src as usize, *index as usize);
            from_table |= constant_ring::has_buffer(*index as usize);
            n += 1;
            remaining.next();
        }
        bind_pc_slots(v2.inner, STAGE_PC_SRV_SLOT[dst_stage], dst_slot as u32, &views[..n]);
        constant_ring::note_remap(imm_ctx, dst_stage, dst_slot, n, from_table);
        return;
    }
    bind_raw_pc_slot(v2.inner, STAGE_PC_SRV_SLOT[dst_stage], dst_slot as u32, pc_srv);
    constant_ring::note_remap(imm_ctx, dst_stage, dst_slot, 1, from_table);
}

unsafe extern "system" fn ctx_remap_srv_v2(
    this: *mut c_void,
    dst_stage: u32,
    dst_slot: u32,
    src_stage: u32,
    src_slot: u32,
) {
    if dst_stage >= 6 || src_stage >= 6 || dst_slot >= 128 || src_slot >= 128 {
        return;
    }
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::RemapSrv {
            dst_stage: dst_stage as u8,
            dst_slot: dst_slot as u8,
            src_stage: src_stage as u8,
            src_slot: src_slot as u8,
        });
        return;
    }
    exec_remap_srv_imm(this, dst_stage as usize, dst_slot as usize, src_stage as usize, src_slot as usize, None, &[]);
}

// Compile-time verification of Xbox One inline context struct layouts!
const _: () = assert!(std::mem::offset_of!(D3D11ContextXObj, tiny_device) == 0x20);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXV2Obj, tiny_device_head) == 0x20);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXObj, out_of_line_flags) == 0x168);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXObj, m_function) == 0x1A8);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXV2Obj, ce_current) == 0x50);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXV2Obj, ce_end) == 0x58);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXV2Obj, udm_dirty_flags) == 0x168);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXV2Obj, udm_topology) == 0x170);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXV2Obj, udm_input_layout) == 0x178);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXV2Obj, udm_vs) == 0x180);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXV2Obj, udm_ps) == 0x188);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXV2Obj, out_of_line_flags) == 0x390);
const _: () = assert!(std::mem::offset_of!(D3D11ContextXV2Obj, m_function) == 0x3D0);

const CTX_STD_VTBL_LEN: usize = 160;

#[repr(C)]
struct D3D11ContextStdObj {
    vtbl: *const [usize; CTX_STD_VTBL_LEN], // 0x000
    refs: AtomicU32,                        // 0x008
    abi_v2: u32,                            // 0x00C (2 = standard PC 0-shift D3D11)
    dev_wrapper: *mut c_void,               // 0x010
    inner: *mut c_void,                     // 0x018 (real PC ID3D11DeviceContext[1/2])
}

#[inline(always)]
unsafe fn ctx_inner(this: *mut c_void) -> *mut c_void {
    // Only the header is common. A standard context ends at offset 0x20.
    match (*this.cast::<D3D11ContextXObj>()).abi_v2 {
        1 => (*(this as *const D3D11ContextXV2Obj)).inner,
        2 => (*(this as *const D3D11ContextStdObj)).inner,
        _ => (*this.cast::<D3D11ContextXObj>()).inner,
    }
}

#[inline(always)]
unsafe fn ctx_recorder(this: *mut c_void) -> Option<&'static mut DeferredRecorder> {
    let p = match (*this.cast::<D3D11ContextXObj>()).abi_v2 {
        1 => (*(this as *const D3D11ContextXV2Obj)).recorder,
        0 => (*this.cast::<D3D11ContextXObj>()).recorder,
        _ => ptr::null_mut(),
    };
    if p.is_null() {
        None
    } else {
        Some(&mut *p)
    }
}

fn decode_xbox_v2_topology(raw: u64) -> Option<u32> {
    if raw == 0 {
        return None;
    }
    if raw <= 64 {
        return Some(raw as u32);
    }
    let pt = ((raw >> 41) & 0x3F) as u32;
    let d3d = match pt {
        1 => 1,   // POINTLIST
        2 => 2,   // LINELIST
        3 => 3,   // LINESTRIP
        4 => 4,   // DI_PT_TRILIST -> TRIANGLELIST
        5 => 4,   // DI_PT_TRIFAN -> TRIANGLELIST (expanded in ctx_draw)
        6 => 5,   // DI_PT_TRISTRIP -> TRIANGLESTRIP
        9 => {
            // DI_PT_PATCH: control-point count is encoded in bits 52..63
            let cp = ((raw >> 52) & 0xFF) as u32;
            if (1..=32).contains(&cp) { 32 + cp } else { 33 }
        }
        10 => 10, // LINELIST_ADJ
        11 => 11, // LINESTRIP_ADJ
        12 => 12, // TRIANGLELIST_ADJ
        13 => 13, // TRIANGLESTRIP_ADJ
        17 => 4,  // DI_PT_RECTLIST -> TRIANGLELIST (fullscreen 3-vert tri)
        other if (33..=64).contains(&other) => other,
        _ => 4,
    };
    Some(d3d)
}

#[inline(always)]
unsafe fn ctx_drain_ce_ring(this: *mut c_void) {
    let hdr = &*(this as *const D3D11ContextXObj);
    if hdr.abi_v2 != 1 {
        return;
    }
    let obj = &mut *(this as *mut D3D11ContextXV2Obj);
    let base = obj.ce_ring_base;
    if base.is_null() {
        return;
    }
    let cur = obj.ce_current;
    obj.ce_current = base;
    obj.ce_end = base.add(CE_RING_DWORDS - CE_RING_HEADROOM);
    if !cur.is_null() && cur > base && cur <= base.add(CE_RING_DWORDS) {
        let bytes = (cur as usize) - (base as usize);
        replay_ce_packets(this, base as *const u8, bytes as u32, false);
    }
}

#[inline(always)]
unsafe fn ctx_sync_v2_topology(this: *mut c_void) {
    let hdr = &*(this as *const D3D11ContextXObj);
    if hdr.abi_v2 != 1 {
        return;
    }
    ctx_drain_ce_ring(this);
    let obj = &mut *(this as *mut D3D11ContextXV2Obj);
    // Retail XDK v2+ inline IASetInputLayout / VSSetShader / PSSetShader write
    // directly to udm_input_layout (+0x178), udm_vs (+0x180), udm_ps (+0x188)
    // and set udm_dirty_flags (+0x168) bits 0x08 (IL), 0x10 (VS), 0x20 (PS).
    let dirty = obj.udm_dirty_flags;
    if (dirty & (0x08 | 0x10 | 0x20)) != 0 {
        obj.udm_dirty_flags = dirty & !(0x08 | 0x10 | 0x20);
        if (dirty & 0x08) != 0 {
            let il = obj.udm_input_layout;
            ctx_ia_set_input_layout(this, il);
        }
        if (dirty & 0x10) != 0 {
            let vs = obj.udm_vs;
            ctx_vs_set_shader(this, vs);
        }
        if (dirty & 0x20) != 0 {
            let ps = obj.udm_ps;
            ctx_ps_set_shader(this, ps);
        }
    }
    let obj = &mut *(this as *mut D3D11ContextXV2Obj);
    let d3d_topo = decode_xbox_v2_topology(obj.udm_topology).unwrap_or(4);
    if obj.udm_topology != obj.last_topology {
        obj.last_topology = obj.udm_topology;
        let pt = if obj.udm_topology <= 64 {
            obj.udm_topology as u32
        } else {
            ((obj.udm_topology >> 41) & 0x3F) as u32
        };
        static N: AtomicU32 = AtomicU32::new(0);
        static SEEN_PT: AtomicU64 = AtomicU64::new(0);
        let bit = 1u64.wrapping_shl(pt & 63);
        let newly_seen = (SEEN_PT.fetch_or(bit, Ordering::Relaxed) & bit) == 0;
        if newly_seen || N.fetch_add(1, Ordering::Relaxed) < 6 {
            crate::xlog_info!(
                "d3d11x: v2 m_Topology={:#018x} (pt={pt}) -> D3D_PRIMITIVE_TOPOLOGY={d3d_topo}",
                obj.udm_topology
            );
        }
    }
    // Always sync PC topology before draw: ClearState() resets PC D3D11's topology to
    // D3D_PRIMITIVE_TOPOLOGY_UNDEFINED (0) without changing Xbox's inline `udm_topology`.
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::IASetPrimitiveTopology(d3d_topo));
        return;
    }
    let f: unsafe extern "system" fn(*mut c_void, u32) =
        std::mem::transmute(pc_slot(obj.inner, 24));
    f(obj.inner, d3d_topo);
}

unsafe fn wrap_context_x(inner: *mut c_void, dev_wrapper: *mut c_void) -> *mut c_void {
    wrap_context_x_mode(inner, dev_wrapper, false)
}

unsafe fn wrap_context_x_mode(inner: *mut c_void, dev_wrapper: *mut c_void, is_deferred: bool) -> *mut c_void {
    let recorder = if is_deferred {
        Box::into_raw(Box::new(DeferredRecorder::new()))
    } else {
        ptr::null_mut()
    };
    let mut flags = [0u8; 0x40];
    if is_abi_v2() {
        // Bit 0 (0x01) forces FastResources/CE-RAM out-of-line; Bit 1 (0x02) forces
        // IASetInputLayout, VSSetShader, and PSSetShader out-of-line through m_Function.
        flags[0] = 0xFF;
        let vtbl = context_x_vtbl_v2();
        let ce_ring_base = Box::into_raw(Box::new([0u32; CE_RING_DWORDS])) as *mut u32;
        let ce_end = ce_ring_base.add(CE_RING_DWORDS - CE_RING_HEADROOM);
        Box::into_raw(Box::new(D3D11ContextXV2Obj {
            vtbl,
            refs: AtomicU32::new(1),
            abi_v2: 1,
            dev_wrapper,
            private_data: ptr::null_mut(),
            tiny_device_head: [0u8; 0x30],
            ce_current: ce_ring_base,
            ce_end,
            tiny_device_tail: [0u8; 0x108],
            udm_dirty_flags: 0,
            udm_reserved1: 0,
            udm_topology: 0,
            udm_input_layout: ptr::null_mut(),
            udm_vs: ptr::null_mut(),
            udm_ps: ptr::null_mut(),
            udm_reserved2: [0u32; 128],
            out_of_line_flags: flags,
            m_function: *vtbl,
            inner,
            last_topology: 0,
            bound_vbs: [BoundPlacementBuf::EMPTY; 16],
            bound_ib: BoundPlacementBuf::EMPTY,
            batch_start: 0,
            batch_capacity: 0,
            shader_cb_known: [false; 6],
            shader_cb_sizes: [[0; 14]; 6],
            pending_cbs: [[PendingPlaceCb::EMPTY; 14]; 6],
            cb_buckets: [[[ptr::null_mut(); 4]; 14]; 6],
            cached_va_base: 0,
            cached_va_end: 0,
            deferred_targets: is_deferred.then(DeferredTargets::default),
            htile: htile::State::default(),
            mem_export: memexport::State::default(),
            export_skip: export_skip::State::default(),
            trident_registers: OnceLock::new(),
            index_copy: primitives::IndexCopy::default(),
            recorder,
            srv_shadow: if is_deferred {
                ptr::null_mut()
            } else {
                Box::into_raw(Box::new(std::array::from_fn(|_| {
                    std::array::from_fn(|_| RetainedPc(ptr::null_mut()))
                })))
            },
            cb_shadow: if is_deferred {
                ptr::null_mut()
            } else {
                Box::into_raw(Box::new(std::array::from_fn(|_| {
                    std::array::from_fn(|_| (RetainedChild(ptr::null_mut()), RetainedPc(ptr::null_mut())))
                })))
            },
            ce_ring_base,
            ce_inline_vbs: [(ptr::null_mut(), 0); 16],
            ce_inline_vbs_small: [[ptr::null_mut(); 4]; 16],
            ce_gpu_vbs: [CeGpuVb::EMPTY; 16],
            ce_inline_uavs: [CeInlineUav::EMPTY; 8],
            ce_uav_seeds: std::array::from_fn(|_| Vec::new()),
            cs_uav_mask: 0,
            trident_ib_ring: Mutex::new(trident::IbRing::default()),
            inline_vbs: vb_cache::VbCache::default(),
            tables: constant_ring::Tables::new(),
        })) as *mut c_void
    } else {
        flags[0] = 1; // ABI v1 m_OutOfLineFlags = 1
        let vtbl = context_x_vtbl();
        Box::into_raw(Box::new(D3D11ContextXObj {
            vtbl,
            refs: AtomicU32::new(1),
            abi_v2: 0,
            dev_wrapper,
            private_data: ptr::null_mut(),
            tiny_device: [0u8; 0x148],
            out_of_line_flags: flags,
            m_function: *vtbl,
            inner,
            batch_start: 0,
            batch_capacity: 0,
            recorder,
        })) as *mut c_void
    }
}

unsafe extern "system" fn ctx_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    if riid.is_null() { *ppv = ptr::null_mut(); return E_POINTER; }
    let g = *riid;
    if matches!(g, trident::CONTEXT | trident::CONTEXT_AUX) && (*this.cast::<D3D11ContextXObj>()).abi_v2 == 1 {
        return trident::create(this, g, ppv);
    }
    if g == IID_IUNKNOWN
        || g == IID_IGRAPHICS_UNKNOWN
        || g == IID_ID3D11_DEVICE_CHILD
        || g == IID_ID3D11_CONTEXT
        || g == IID_ID3D11_CONTEXT1
        || g == IID_ID3D11_CONTEXT2
        || is_context_x_iid(g)
    {
        ctx_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    crate::xlog_info!("d3d11x: ID3D11DeviceContextX::QI unknown {g}");
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn ctx_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut D3D11ContextXObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn ctx_release(this: *mut c_void) -> u32 {
    let obj = this as *mut D3D11ContextXObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        if (*obj).abi_v2 == 1 {
            memexport::detach(this);
        }
        let inner = ctx_inner(this);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(inner, 2));
        rel(inner);
        if (*obj).abi_v2 == 2 {
            drop(Box::from_raw(this as *mut D3D11ContextStdObj));
        } else if (*obj).abi_v2 != 0 {
            let v2 = this as *mut D3D11ContextXV2Obj;
            for entry in &mut (*v2).bound_vbs {
                if !entry.child.is_null() {
                    cancel_vertex_range(entry);
                    child_release(entry.child);
                    entry.child = ptr::null_mut();
                }
            }
            if !(*v2).bound_ib.child.is_null() {
                child_release((*v2).bound_ib.child);
                (*v2).bound_ib.child = ptr::null_mut();
            }
            for st in &mut (*v2).cb_buckets {
                for sl in st {
                    for b in sl {
                        if !b.is_null() {
                            let rel_b: unsafe extern "system" fn(*mut c_void) -> u32 =
                                std::mem::transmute(pc_slot(*b, 2));
                            rel_b(*b);
                            *b = ptr::null_mut();
                        }
                    }
                }
            }
            if !(*v2).recorder.is_null() {
                drop(Box::from_raw((*v2).recorder));
                (*v2).recorder = ptr::null_mut();
            }
            if !(*v2).srv_shadow.is_null() {
                drop(Box::from_raw((*v2).srv_shadow));
                (*v2).srv_shadow = ptr::null_mut();
            }
            if !(*v2).cb_shadow.is_null() {
                drop(Box::from_raw((*v2).cb_shadow));
                (*v2).cb_shadow = ptr::null_mut();
            }
            release_ce_inline_vbs(v2);
            for vb in &mut (*v2).ce_gpu_vbs {
                if !vb.buf.is_null() {
                    let rel_b: unsafe extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute(pc_slot(vb.buf, 2));
                    rel_b(vb.buf);
                }
                *vb = CeGpuVb::EMPTY;
            }
            for uav in &mut (*v2).ce_inline_uavs {
                for p in [uav.pc_uav, uav.staging_buf, uav.gpu_buf] {
                    if !p.is_null() {
                        let rel_p: unsafe extern "system" fn(*mut c_void) -> u32 =
                            std::mem::transmute(pc_slot(p, 2));
                        rel_p(p);
                    }
                }
                *uav = CeInlineUav::EMPTY;
            }
            if !(*v2).ce_ring_base.is_null() {
                drop(Box::from_raw((*v2).ce_ring_base as *mut [u32; CE_RING_DWORDS]));
                (*v2).ce_ring_base = ptr::null_mut();
                (*v2).ce_current = ptr::null_mut();
                (*v2).ce_end = ptr::null_mut();
            }
            drop(Box::from_raw(v2));
        } else {
            if !(*obj).recorder.is_null() {
                drop(Box::from_raw((*obj).recorder));
                (*obj).recorder = ptr::null_mut();
            }
            drop(Box::from_raw(obj));
        }
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn ctx_get_device(this: *mut c_void, out: *mut *mut c_void) {
    if !out.is_null() {
        let obj = &*(this as *mut D3D11ContextXObj);
        if !obj.dev_wrapper.is_null() {
            dev_add_ref(obj.dev_wrapper);
        }
        *out = obj.dev_wrapper;
    }
}
unsafe extern "system" fn ctx_noop(_: *mut c_void, _: usize, _: usize, _: usize, _: usize) -> HRESULT { S_OK }
unsafe extern "system" fn ctx_insert_fence(this: *mut c_void, _: u32) -> u64 {
    let fence = FENCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    memexport::note_fence(this, fence);
    fence
}

unsafe fn bind_single_slot(inner: *mut c_void, pc_slot_idx: usize, slot: u32, obj: *mut c_void) {
    let pc_obj = unwrap_pc_child(obj);
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        std::mem::transmute(pc_slot(inner, pc_slot_idx));
    f(inner, slot, 1, &pc_obj);
}

#[inline(always)]
unsafe fn sync_child_if_placement(inner: *mut c_void, obj: *mut c_void, va_override: *const c_void) {
    if obj.is_null() {
        return;
    }
    match child_kind_of(obj) {
        Some(ChildKind::Resource) => {
            // ComposeShaderResourceView retains the resource itself as the
            // auxiliary pointer, while ordinary SRVs retain their view.
            let resource = &*(obj as *const D3D11ChildObj);
            if let Some(pending) = &resource.pending_texture {
                sync_streamed_texture(inner, pending, || resource.inner);
                return;
            }
            let eff_va = if !va_override.is_null() {
                va_override
            } else {
                resource.placement_va as *const c_void
            };
            if !eff_va.is_null() {
                sync_known_placement_buffer(inner, resource, eff_va, usize::MAX);
            }
        }
        Some(ChildKind::View) => {
            let view = &*(obj as *const D3D11ChildObj);
            if let Some(pending) = &view.pending_texture {
                let mut res = RetainedPc(ptr::null_mut());
                sync_streamed_texture(inner, pending, || {
                    let get_res: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) =
                        std::mem::transmute(pc_slot(view.inner, 7));
                    get_res(view.inner, &mut res.0);
                    res.0
                });
                return;
            }
            let eff_va = if !va_override.is_null() {
                va_override
            } else {
                view.placement_va as *const c_void
            };
            if !eff_va.is_null() {
                sync_placement_view_buffer(inner, obj, eff_va);
            }
        }
        _ => {}
    }
}

unsafe fn ctx_record_sync_buf_range(
    rec: &mut DeferredRecorder,
    pc_res: *mut c_void,
    src_va: *const c_void,
    dst_offset: usize,
    max_len: usize,
) -> u32 {
    if pc_res.is_null() {
        return 0;
    }
    let mut dim: u32 = 0;
    let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) =
        std::mem::transmute(pc_slot(pc_res, 7));
    get_type(pc_res, &mut dim);
    if dim != 1 {
        return 0;
    }
    let mut desc: D3D11_BUFFER_DESC = std::mem::zeroed();
    let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
        std::mem::transmute(pc_slot(pc_res, 10));
    get_desc(pc_res, &mut desc);
    let bw = desc.ByteWidth as usize;
    if bw == 0 || dst_offset >= bw {
        return desc.ByteWidth;
    }
    let is_cb = (desc.BindFlags & 4) != 0;
    let flush_len = if is_cb { bw } else { (bw - dst_offset).min(max_len) };
    memexport::before_cpu_read(src_va as usize, flush_len);
    let avail = readable_cpu_bytes(src_va);
    if avail == 0 {
        return desc.ByteWidth;
    }
    if is_cb && dst_offset != 0 {
        return desc.ByteWidth;
    }
    let copy_len = if is_cb {
        bw.min(avail)
    } else {
        (bw - dst_offset).min(avail).min(max_len)
    };
    if copy_len == 0 {
        return desc.ByteWidth;
    }
    let mut data = vec![0u8; if is_cb { bw } else { copy_len }];
    ptr::copy_nonoverlapping(src_va as *const u8, data.as_mut_ptr(), copy_len);
    if desc.Usage == D3D11_USAGE_DEFAULT {
        let full = is_cb || (dst_offset == 0 && copy_len == bw);
        rec.cmds.push(RecCmd::UpdateSubresource {
            wrap: RetainedChild(ptr::null_mut()),
            dst: RetainedPc::from_raw(pc_res),
            dst_sub: 0,
            has_box: !full,
            dst_box: [dst_offset as u32, 0, 0, (dst_offset + copy_len) as u32, 1, 1],
            data,
            row_pitch: 0,
            depth_pitch: 0,
        });
    } else if desc.Usage.0 == 2 && dst_offset == 0 {
        rec.cmds.push(RecCmd::UploadMap {
            pc_res: RetainedPc::from_raw(pc_res),
            subresource: 0,
            map_type: 4,
            row_pitch: copy_len as u32,
            is_tex2d: false,
            data,
        });
    }
    desc.ByteWidth
}

unsafe fn ctx_record_sync_placement_buf(
    rec: &mut DeferredRecorder,
    child_ptr: *mut c_void,
    va_override: *const c_void,
    max_slice: usize,
) -> u32 {
    if child_kind_of(child_ptr) != Some(ChildKind::Resource) {
        return 0;
    }
    let child = &*(child_ptr as *const D3D11ChildObj);
    let va = if !va_override.is_null() {
        va_override
    } else {
        child.placement_va as *const c_void
    };
    ctx_record_sync_buf_range(rec, child.inner, va, 0, max_slice)
}

unsafe fn ctx_record_sync_placement_view(rec: &mut DeferredRecorder, view_ptr: *mut c_void, va: *const c_void) {
    if child_kind_of(view_ptr) != Some(ChildKind::View) || va.is_null() {
        return;
    }
    let pc_view = (*(view_ptr as *const D3D11ChildObj)).inner;
    if pc_view.is_null() {
        return;
    }
    let get_res: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) =
        std::mem::transmute(pc_slot(pc_view, 7));
    let mut pc_res: *mut c_void = ptr::null_mut();
    get_res(pc_view, &mut pc_res);
    if !pc_res.is_null() {
        let _ = ctx_record_sync_buf_range(rec, pc_res, va, 0, usize::MAX);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(pc_res, 2));
        rel(pc_res);
    }
}

macro_rules! ctx_fast_bind {
    ($name:ident, $pc_slot:expr) => {
        unsafe extern "system" fn $name(this: *mut c_void, slot: u32, res: *mut c_void) {
            if let Some(rec) = ctx_recorder(this) {
                rec.cmds.push(RecCmd::BindSrvSingle {
                    pc_slot: $pc_slot,
                    slot,
                    wrap: RetainedChild::from_raw(res),
                    pc: RetainedPc::from_raw(unwrap_pc_child(res)),
                });
                return;
            }
            let inner = ctx_inner(this);
            sync_child_if_placement(inner, res, ptr::null());
            v2_shadow_srv_one(this, $pc_slot, slot, unwrap_pc_child(res));
            bind_single_slot(inner, $pc_slot, slot, res);
        }
    };
}
macro_rules! ctx_fast_cb_bind {
    ($name:ident, $pc_slot:expr, $stage:expr) => {
        unsafe extern "system" fn $name(this: *mut c_void, slot: u32, res: *mut c_void) {
            if (*(this as *const D3D11ContextXObj)).abi_v2 != 0 && (slot as usize) < 14 {
                (*(this as *mut D3D11ContextXV2Obj)).pending_cbs[$stage][slot as usize] = PendingPlaceCb::EMPTY;
            }
            STAT_FAST_CB.fetch_add(1, Ordering::Relaxed);
            if let Some(rec) = ctx_recorder(this) {
                rec.cmds.push(RecCmd::BindCbSingle {
                    pc_slot: $pc_slot,
                    stage: $stage as u8,
                    slot,
                    wrap: RetainedChild::from_raw(res),
                    pc: RetainedPc::from_raw(unwrap_pc_child(res)),
                });
                return;
            }
            let inner = ctx_inner(this);
            sync_child_if_placement(inner, res, ptr::null());
            v2_shadow_cb_one(this, $pc_slot, slot, res, unwrap_pc_child(res));
            bind_single_slot(inner, $pc_slot, slot, res);
        }
    };
}
macro_rules! ctx_place_bind {
    ($name:ident, $pc_slot:expr) => {
        unsafe extern "system" fn $name(this: *mut c_void, slot: u32, res: *mut c_void, va: *mut c_void) {
            if let Some(rec) = ctx_recorder(this) {
                if !va.is_null() {
                    if child_kind_of(res) == Some(ChildKind::View) {
                        ctx_record_sync_placement_view(rec, res, va);
                    } else {
                        let _ = ctx_record_sync_placement_buf(rec, res, va, usize::MAX);
                    }
                }
                rec.cmds.push(RecCmd::BindSrvSingle {
                    pc_slot: $pc_slot,
                    slot,
                    wrap: RetainedChild::from_raw(res),
                    pc: RetainedPc::from_raw(unwrap_pc_child(res)),
                });
                return;
            }
            let inner = ctx_inner(this);
            sync_child_if_placement(inner, res, va);
            v2_shadow_srv_one(this, $pc_slot, slot, unwrap_pc_child(res));
            bind_single_slot(inner, $pc_slot, slot, res);
        }
    };
}
macro_rules! ctx_place_cb_bind {
    ($name:ident, $pc_slot:expr, $stage:expr) => {
        unsafe extern "system" fn $name(this: *mut c_void, slot: u32, res: *mut c_void, va: *mut c_void) {
            if (*(this as *const D3D11ContextXObj)).abi_v2 != 0 && (slot as usize) < 14 {
                (*(this as *mut D3D11ContextXV2Obj)).pending_cbs[$stage][slot as usize] = PendingPlaceCb::EMPTY;
            }
            STAT_FAST_CB.fetch_add(1, Ordering::Relaxed);
            if let Some(rec) = ctx_recorder(this) {
                if !va.is_null() {
                    let _ = ctx_record_sync_placement_buf(rec, res, va, usize::MAX);
                }
                rec.cmds.push(RecCmd::BindCbSingle {
                    pc_slot: $pc_slot,
                    stage: $stage as u8,
                    slot,
                    wrap: RetainedChild::from_raw(res),
                    pc: RetainedPc::from_raw(unwrap_pc_child(res)),
                });
                return;
            }
            let inner = ctx_inner(this);
            sync_child_if_placement(inner, res, va);
            v2_shadow_cb_one(
                this,
                $pc_slot,
                slot,
                if va.is_null() { res } else { ptr::null_mut() },
                unwrap_pc_child(res),
            );
            bind_single_slot(inner, $pc_slot, slot, res);
        }
    };
}

ctx_fast_cb_bind!(ctx_ps_fast_cb, 16, 4); ctx_fast_bind!(ctx_ps_fast_srv, 8);  ctx_fast_bind!(ctx_ps_fast_smp, 10);
ctx_fast_cb_bind!(ctx_vs_fast_cb, 7, 0);  ctx_fast_bind!(ctx_vs_fast_srv, 25); ctx_fast_bind!(ctx_vs_fast_smp, 26);
ctx_fast_cb_bind!(ctx_gs_fast_cb, 22, 3); ctx_fast_bind!(ctx_gs_fast_srv, 31); ctx_fast_bind!(ctx_gs_fast_smp, 32);
ctx_fast_cb_bind!(ctx_cs_fast_cb, 71, 5); ctx_fast_bind!(ctx_cs_fast_srv, 67); ctx_fast_bind!(ctx_cs_fast_smp, 70);
ctx_fast_cb_bind!(ctx_hs_fast_cb, 62, 1); ctx_fast_bind!(ctx_hs_fast_srv, 59); ctx_fast_bind!(ctx_hs_fast_smp, 61);
ctx_fast_cb_bind!(ctx_ds_fast_cb, 66, 2); ctx_fast_bind!(ctx_ds_fast_srv, 63); ctx_fast_bind!(ctx_ds_fast_smp, 65);

ctx_place_cb_bind!(ctx_ps_place_cb, 16, 4); ctx_place_bind!(ctx_ps_place_srv, 8);
ctx_place_cb_bind!(ctx_vs_place_cb, 7, 0);  ctx_place_bind!(ctx_vs_place_srv, 25);
ctx_place_cb_bind!(ctx_gs_place_cb, 22, 3); ctx_place_bind!(ctx_gs_place_srv, 31);
ctx_place_cb_bind!(ctx_cs_place_cb, 71, 5); ctx_place_bind!(ctx_cs_place_srv, 67);
ctx_place_cb_bind!(ctx_hs_place_cb, 62, 1); ctx_place_bind!(ctx_hs_place_srv, 59);
ctx_place_cb_bind!(ctx_ds_place_cb, 66, 2); ctx_place_bind!(ctx_ds_place_srv, 63);

unsafe extern "system" fn ctx_ia_fast_vb(this: *mut c_void, slot: u32, vb: *mut c_void, stride: u32) {
    // The address-less fast entry point replaces any previous placement binding.
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 && slot < 16
        && ((*(this as *const D3D11ContextXV2Obj)).bound_vbs[slot as usize].draw_range
            || (child_kind_of(vb) == Some(ChildKind::Resource)
                && (*vb.cast::<D3D11ChildObj>()).vertex_upload.is_some()))
    {
        track_bound_vb(this, slot, vb, ptr::null(), 0, stride, false);
    }
    finish_vertex_ranges(this, Some(vb));
    bind_fast_vb(this, slot, vb, stride);
}
unsafe fn bind_fast_vb(this: *mut c_void, slot: u32, vb: *mut c_void, stride: u32) {
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::IASetVertexBuffers {
            start: slot,
            wraps: vec![RetainedChild::from_raw(vb)],
            pcs: vec![RetainedPc::from_raw(unwrap_pc_child(vb))],
            strides: vec![stride],
            offsets: vec![0],
        });
        return;
    }
    let inner = ctx_inner(this);
    sync_child_if_placement(inner, vb, ptr::null());
    let pc_vb = unwrap_pc_child(vb);
    let offset = 0u32;
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32, *const u32) =
        std::mem::transmute(pc_slot(inner, 18));
    f(inner, slot, 1, &pc_vb, &stride, &offset);
}
#[inline(always)]
unsafe fn is_placeholder_alias(child_ptr: *mut c_void) -> bool {
    if child_kind_of(child_ptr) != Some(ChildKind::Resource) {
        return false;
    }
    let child = &*(child_ptr as *const D3D11ChildObj);
    child.placement_va.is_null() && child.placement_size > 4 * 1024 * 1024
}

#[inline(always)]
unsafe fn is_placeholder_cb(child_ptr: *mut c_void) -> bool {
    if child_kind_of(child_ptr) != Some(ChildKind::Resource) {
        return false;
    }
    let child = &*(child_ptr as *const D3D11ChildObj);
    child.placement_va.is_null() && (child.placement_bind & 4) != 0 && child.placement_size == 65536
}

#[inline(always)]
unsafe fn v2_readable_bytes_cached(v2: &mut D3D11ContextXV2Obj, va: usize) -> usize {
    if va >= v2.cached_va_base && va < v2.cached_va_end {
        return v2.cached_va_end - va;
    }
    let avail = readable_cpu_bytes(va as *const c_void);
    if avail >= 65536 {
        v2.cached_va_base = va;
        v2.cached_va_end = va.saturating_add(avail);
    }
    avail
}

#[inline(always)]
unsafe fn v2_record_shader_cb_sizes(this: *mut c_void, stage: usize, shd: *mut c_void) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 0 || stage >= 6 {
        return;
    }
    if stage == 0 {
        memexport::shader(this, shd);
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    if !shd.is_null() && child_kind_of(shd) == Some(ChildKind::State) {
        let child = &*(shd as *const D3D11ChildObj);
        v2.export_skip.set_shader(stage, shd, child.views.as_ref());
        v2.shader_cb_known[stage] = child.has_cb_sizes != 0;
        v2.shader_cb_sizes[stage] = child.cb_sizes;
        if stage == 5 {
            v2.cs_uav_mask = child.cs_uav_mask;
        }
    } else {
        v2.export_skip.set_shader(stage, shd, None);
        v2.shader_cb_known[stage] = false;
        v2.shader_cb_sizes[stage] = [0; 14];
        if stage == 5 {
            v2.cs_uav_mask = 0;
        }
    }
}

unsafe fn v2_flush_pending_cbs(this: *mut c_void) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 0 {
        return;
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    if !v2.recorder.is_null() {
        let rec = &mut *v2.recorder;
        for stage in 0..6usize {
            let known = v2.shader_cb_known[stage];
            for slot in 0..14usize {
                let entry = v2.pending_cbs[stage][slot];
                if entry.base_va == 0 {
                    continue;
                }
                let need = if known {
                    let sz = v2.shader_cb_sizes[stage][slot];
                    if sz == 0 {
                        continue;
                    }
                    sz
                } else {
                    65536
                };
                if !entry.dirty && entry.uploaded_bytes >= need {
                    continue;
                }
                memexport::before_cpu_read(entry.base_va, need as usize);
                let avail = v2_readable_bytes_cached(v2, entry.base_va);
                if avail == 0 {
                    continue;
                }
                let copy_len = (need as usize).min(avail);
                let mut data = vec![0u8; need as usize];
                ptr::copy_nonoverlapping(entry.base_va as *const u8, data.as_mut_ptr(), copy_len);
                rec.cmds.push(RecCmd::UploadAndBindDynamicCb {
                    stage: stage as u8,
                    slot: slot as u32,
                    data,
                });
                v2.pending_cbs[stage][slot].dirty = false;
                v2.pending_cbs[stage][slot].uploaded_bytes = need;
            }
        }
        return;
    }
    let inner = v2.inner;
    let pc_dev = unwrap_pc_device(v2.dev_wrapper);
    if pc_dev.is_null() {
        return;
    }
    const STAGE_PC_CB_SLOT: [usize; 6] = [7, 62, 66, 22, 16, 71]; // VS, HS, DS, GS, PS, CS
    let map_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 14));
    let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 15));

    for stage in 0..6usize {
        let known = v2.shader_cb_known[stage];
        for slot in 0..14usize {
            let entry = v2.pending_cbs[stage][slot];
            if entry.base_va == 0 {
                continue;
            }
            let need = if known {
                let sz = v2.shader_cb_sizes[stage][slot];
                if sz == 0 {
                    continue; // Active shader does not declare this CB slot
                }
                sz
            } else {
                65536
            };
            if !entry.dirty && entry.uploaded_bytes >= need {
                continue;
            }
            let tier = if need <= CB_BUCKET_SIZES[0] {
                0
            } else if need <= CB_BUCKET_SIZES[1] {
                1
            } else if need <= CB_BUCKET_SIZES[2] {
                2
            } else {
                3
            };
            let bucket_bytes = CB_BUCKET_SIZES[tier];
            let mut pc_cb = v2.cb_buckets[stage][slot][tier];
            if pc_cb.is_null() {
                let desc = D3D11_BUFFER_DESC {
                    ByteWidth: bucket_bytes,
                    Usage: windows::Win32::Graphics::Direct3D11::D3D11_USAGE(2), // DYNAMIC
                    BindFlags: 4,                                               // CONSTANT_BUFFER
                    CPUAccessFlags: 0x10000,                                    // WRITE
                    MiscFlags: 0,
                    StructureByteStride: 0,
                };
                let create_buf: unsafe extern "system" fn(*mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
                    std::mem::transmute(pc_slot(pc_dev, 3));
                let mut created: *mut c_void = ptr::null_mut();
                if create_buf(pc_dev, &desc, ptr::null(), &mut created) >= 0 && !created.is_null() {
                    v2.cb_buckets[stage][slot][tier] = created;
                    pc_cb = created;
                } else {
                    continue;
                }
            }
            memexport::before_cpu_read(entry.base_va, need as usize);
            let avail = v2_readable_bytes_cached(v2, entry.base_va);
            if avail == 0 {
                continue;
            }
            let copy_len = (need as usize).min(avail);
            let mut mapped = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
            if map_fn(inner, pc_cb, 0, 4, 0, &mut mapped) >= 0 && !mapped.p_data.is_null() {
                let src = v2.export_skip.keep_constants(
                    (stage, slot, tier), entry.base_va as *const u8, copy_len, need as usize,
                );
                ptr::copy_nonoverlapping(src, mapped.p_data, copy_len);
                if copy_len < need as usize {
                    ptr::write_bytes(mapped.p_data.add(copy_len), 0, (need as usize) - copy_len);
                }
                unmap_fn(inner, pc_cb, 0);
                STAT_SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
                STAT_SYNC_BYTES.fetch_add(need as u64, Ordering::Relaxed);
                v2_shadow_cb_one(this, STAGE_PC_CB_SLOT[stage], slot as u32, ptr::null_mut(), pc_cb);
                bind_raw_pc_slot(inner, STAGE_PC_CB_SLOT[stage], slot as u32, pc_cb);
                v2.pending_cbs[stage][slot].dirty = false;
                v2.pending_cbs[stage][slot].uploaded_bytes = need;
            }
        }
    }
}

unsafe fn track_bound_vb(
    this: *mut c_void,
    slot: u32,
    child_ptr: *mut c_void,
    va: *const c_void,
    bw: u32,
    stride: u32,
    pending_sync: bool,
) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 0 || slot as usize >= 16 {
        return;
    }
    let valid_child = if child_kind_of(child_ptr) == Some(ChildKind::Resource) { child_ptr } else { ptr::null_mut() };
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    let entry = &mut v2.bound_vbs[slot as usize];
    let old = entry.child;
    // A replacement VA for the same ring supersedes its pending bytes. Before
    // losing the last address on a different binding, finish the previous one.
    if entry.draw_range && (old != valid_child || va.is_null()) {
        upload_vertex_range(v2.inner, entry, None);
        cancel_vertex_range(entry);
    }
    if old != valid_child {
        if !valid_child.is_null() {
            child_add_ref(valid_child);
        }
        if !old.is_null() {
            child_release(old);
        }
    }
    *entry = BoundPlacementBuf {
        child: valid_child,
        base_va: va as usize,
        byte_width: bw,
        stride,
        pending_sync,
        draw_range: false,
        synced_len: 0,
        dirty_lo: usize::MAX,
        dirty_hi: 0,
    };
}

unsafe fn track_bound_ib(
    this: *mut c_void,
    child_ptr: *mut c_void,
    va: *const c_void,
    bw: u32,
    idx_bytes: u32,
    pending_sync: bool,
) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 0 {
        return;
    }
    let valid_child = if child_kind_of(child_ptr) == Some(ChildKind::Resource) { child_ptr } else { ptr::null_mut() };
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    let old = v2.bound_ib.child;
    if old != valid_child {
        if !valid_child.is_null() {
            child_add_ref(valid_child);
        }
        if !old.is_null() {
            child_release(old);
        }
    }
    v2.index_copy.clear();
    v2.bound_ib = BoundPlacementBuf {
        child: valid_child,
        base_va: va as usize,
        byte_width: bw,
        stride: idx_bytes,
        pending_sync,
        draw_range: false,
        synced_len: 0,
        dirty_lo: usize::MAX,
        dirty_hi: 0,
    };
}

unsafe fn ctx_reset_v2_tracked_state(this: *mut c_void) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 0 {
        return;
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    v2.last_topology = 0;
    if let Some(targets) = &mut v2.deferred_targets {
        *targets = DeferredTargets::default();
    }
    for entry in &mut v2.bound_vbs {
        if !entry.child.is_null() {
            cancel_vertex_range(entry);
            child_release(entry.child);
        }
        *entry = BoundPlacementBuf::EMPTY;
    }
    if !v2.bound_ib.child.is_null() {
        child_release(v2.bound_ib.child);
    }
    v2.bound_ib = BoundPlacementBuf::EMPTY;
    v2.index_copy.clear();
    v2.shader_cb_known = [false; 6];
    v2.shader_cb_sizes = [[0; 14]; 6];
    v2.pending_cbs = [[PendingPlaceCb::EMPTY; 14]; 6];
    v2.cs_uav_mask = 0;
    for vb in &mut v2.ce_gpu_vbs {
        vb.range_gen = 0;
    }
    for uav in &mut v2.ce_inline_uavs {
        uav.active = false;
        uav.fresh_seed = false;
        uav.dispatch_armed = false;
    }
}

#[inline(always)]
unsafe fn sync_pending_entry(inner: *mut c_void, recorder: *mut DeferredRecorder, entry: &mut BoundPlacementBuf, needed: usize) {
    if entry.child.is_null() || entry.base_va == 0 || entry.byte_width == 0 {
        return;
    }
    if !entry.pending_sync && needed <= entry.synced_len {
        return;
    }
    let clamped = needed.clamp(1, entry.byte_width as usize);
    let pc_res = (*(entry.child as *const D3D11ChildObj)).inner;
    if !recorder.is_null() {
        let _ = ctx_record_sync_buf_range(&mut *recorder, pc_res, entry.base_va as *const c_void, 0, clamped);
    } else {
        let _ = sync_pc_buffer_range(inner, pc_res, entry.base_va as *const c_void, 0, clamped);
    }
    entry.pending_sync = false;
    entry.synced_len = clamped;
}

unsafe fn ctx_sync_pending_non_indexed(this: *mut c_void, vertex_count: u32, start_vertex: u32, min_inst_verts: u32) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 0 {
        return;
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    let inner = v2.inner;
    let rec = v2.recorder;
    let vtx_end = (start_vertex as usize).saturating_add(vertex_count as usize).max(min_inst_verts as usize);
    for entry in &mut v2.bound_vbs {
        if entry.pending_sync || (entry.synced_len > 0 && vtx_end.saturating_mul(entry.stride.max(1) as usize) > entry.synced_len) {
            let stride = entry.stride.max(1) as usize;
            let needed = vtx_end.saturating_mul(stride).max(stride);
            sync_pending_entry(inner, rec, entry, needed);
        }
    }
}

#[derive(Default)]
struct VertexUpload {
    address: usize,
    lo: usize,
    hi: usize,
}

// Never let DMA retain a source address after a binding ends, even if a
// partially committed range prevented the last upload from reaching its end.
unsafe fn cancel_vertex_range(vb: &mut BoundPlacementBuf) {
    if vb.draw_range {
        let child = &*vb.child.cast::<D3D11ChildObj>();
        *child.vertex_upload.as_ref().unwrap().lock().unwrap() = VertexUpload::default();
        vb.dirty_lo = usize::MAX;
        vb.dirty_hi = 0;
    }
    vb.draw_range = false;
}

// A transient VB can be much larger than the vertices consumed by a draw.
// Only defer a pure, immediate IA binding. Deferred lists must still snapshot
// their source bytes at record time. Larger heap aliases have their own path.
fn vertex_ring(child: &D3D11ChildObj, slot: u32, stride: u32, deferred: bool) -> bool {
    !deferred && slot < 16 && stride != 0 && child.vertex_upload.is_some()
        && !child.dma_written.load(Ordering::Acquire)
}

// Keep the unused suffix dirty. A later draw may extend the prefix, or
// FlushGpuCacheRange may rewind it as the ring wraps. An unknown draw range
// (including indirect draws and command list inheritance) drains all bytes.
unsafe fn upload_vertex_range(inner: *mut c_void, vb: &mut BoundPlacementBuf, vertices: Option<usize>) {
    let child = &*vb.child.cast::<D3D11ChildObj>();
    let mut pending = child.vertex_upload.as_ref().unwrap().lock().unwrap();
    if child.dma_written.load(Ordering::Acquire) {
        vb.draw_range = false;
        vb.dirty_lo = usize::MAX;
        vb.dirty_hi = 0;
        return;
    }
    let off = vb.dirty_lo;
    // Input layouts can contain elements that extend past a stride. Cover the
    // maximum D3D11 element offset and one four-component 32-bit attribute.
    let end = vertices.map_or(vb.dirty_hi, |n| {
        n.saturating_mul(vb.stride as usize).saturating_add(2048 + 16).min(vb.dirty_hi)
    });
    if off >= end {
        return;
    }
    let Some(address) = vb.base_va.checked_add(off) else { return };
    let src = address as *const c_void;
    memexport::before_cpu_read(address, end - off);
    let len = (end - off).min(readable_cpu_bytes(src));
    if len == 0 {
        return;
    }
    // Placement buffers are always created with D3D11_USAGE_DEFAULT.
    let dst = child.inner;
    let region = D3D11BoxRaw {
        left: off as u32, top: 0, front: 0, right: (off + len) as u32, bottom: 1, back: 1,
    };
    let update: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D11BoxRaw, *const c_void, u32, u32) =
        std::mem::transmute(pc_slot(inner, 48));
    update(inner, dst, 0, &region, src, 0, 0);
    STAT_SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
    STAT_SYNC_BYTES.fetch_add(len as u64, Ordering::Relaxed);
    vb.dirty_lo = off + len;
    if vb.dirty_lo == vb.dirty_hi {
        vb.dirty_lo = usize::MAX;
        vb.dirty_hi = 0;
    }
    pending.lo = vb.dirty_lo;
    pending.hi = vb.dirty_hi;
}

// A copy or an inherited draw can consume bytes beyond the last indexed
// draw. A write to the IB can also invalidate the CPU indices used for sizing.
unsafe fn finish_vertex_ranges(this: *mut c_void, resource: Option<*mut c_void>) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    if !v2.recorder.is_null() {
        return;
    }
    if resource.is_none_or(|r| r == v2.bound_ib.child) {
        v2.bound_ib.draw_range = false;
    }
    for vb in &mut v2.bound_vbs {
        if vb.draw_range && resource.is_none_or(|r| r == vb.child) {
            upload_vertex_range(v2.inner, vb, None);
            cancel_vertex_range(vb);
        }
    }
}

unsafe fn ctx_sync_pending_indexed(
    this: *mut c_void,
    index_count: u32,
    start_index: u32,
    base_vertex: i32,
    min_inst_verts: u32,
) -> Option<usize> {
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 0 {
        return None;
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    let inner = v2.inner;
    let rec = v2.recorder;
    let idx_stride = v2.bound_ib.stride.clamp(2, 4) as usize;
    let ib_needed = (start_index as usize)
        .saturating_add(index_count as usize)
        .saturating_mul(idx_stride)
        .max(idx_stride);
    if v2.bound_ib.pending_sync || (v2.bound_ib.synced_len > 0 && ib_needed > v2.bound_ib.synced_len) {
        sync_pending_entry(inner, rec, &mut v2.bound_ib, ib_needed);
    }

    let any_vb_pending = v2.bound_vbs.iter().any(|e| e.pending_sync || e.synced_len > 0
        || (e.draw_range && e.dirty_lo < e.dirty_hi && v2.bound_ib.draw_range));
    if !any_vb_pending {
        return None;
    }
    // Determine exact max vertex index from CPU IB when readable so we upload exact mesh bytes
    // (avoiding both 256 KiB waste on small meshes and 256 KiB truncation on large 3D meshes).
    let mut max_vtx_end: Option<usize> = None;
    let mut cut_index = false;
    if v2.bound_ib.base_va != 0 && index_count > 0 && index_count <= 2_000_000
        && matches!(idx_stride, 2 | 4)
        && ib_needed <= v2.bound_ib.byte_width as usize
    {
        memexport::before_cpu_read(v2.bound_ib.base_va, ib_needed);
        if readable_cpu_bytes(v2.bound_ib.base_va as *const c_void) >= ib_needed {
            let mut max_idx: u32 = 0;
            if idx_stride == 2 {
                let p = (v2.bound_ib.base_va as *const u16).add(start_index as usize);
                for i in 0..index_count as usize {
                    let v = p.add(i).read_unaligned();
                    cut_index |= v == 0xFFFF;
                    if v != 0xFFFF && (v as u32) > max_idx {
                        max_idx = v as u32;
                    }
                }
            } else {
                let p = (v2.bound_ib.base_va as *const u32).add(start_index as usize);
                for i in 0..index_count as usize {
                    let v = p.add(i).read_unaligned();
                    cut_index |= v == 0xFFFF_FFFF;
                    if v != 0xFFFF_FFFF && v > max_idx {
                        max_idx = v;
                    }
                }
            }
            let end = (base_vertex.max(0) as usize)
                .saturating_add(max_idx as usize)
                .saturating_add(1)
                .max(min_inst_verts as usize);
            max_vtx_end = Some(end);
        }
    }
    for entry in &mut v2.bound_vbs {
        if !entry.pending_sync && entry.synced_len == 0 {
            continue;
        }
        let stride = entry.stride.max(1) as usize;
        let needed = match max_vtx_end {
            Some(end) => end.saturating_mul(stride).max(stride),
            None => 256 * 1024,
        };
        if entry.pending_sync || needed > entry.synced_len {
            sync_pending_entry(inner, rec, entry, needed);
        }
    }
    // A strip cut can be a real vertex for a list. For these VBs we must
    // preserve the full upload if the CPU index range is ambiguous.
    max_vtx_end.filter(|_| v2.bound_ib.draw_range && !v2.bound_ib.child.is_null() && !cut_index && base_vertex >= 0
        && !(*v2.bound_ib.child.cast::<D3D11ChildObj>()).dma_written.load(Ordering::Acquire))
}

unsafe fn ctx_sync_pending_indirect(this: *mut c_void) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 0 {
        return;
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    let inner = v2.inner;
    let rec = v2.recorder;
    if v2.bound_ib.pending_sync {
        sync_pending_entry(inner, rec, &mut v2.bound_ib, 256 * 1024);
    }
    for entry in &mut v2.bound_vbs {
        if entry.pending_sync {
            sync_pending_entry(inner, rec, entry, 256 * 1024);
        }
    }
}

/// Xbox One calls `FlushGpuCacheRange(flags, va + offset, size)` BEFORE CPU `memcpy`
/// into `NO_OVERWRITE` ring buffers. Record the dirty byte range here and perform the
/// actual PC `UpdateSubresource` upload right before `Draw*` (after `memcpy` completes!).
unsafe extern "system" fn ctx_flush_gpu_cache_range(
    this: *mut c_void,
    _flags: u32,
    p_base: *const c_void,
    size_bytes: usize,
) {
    STAT_GPU_FLUSH.fetch_add(1, Ordering::Relaxed);
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 0 {
        return;
    }
    // A GPU barrier. Readers fetch exports themselves; the CPU waits for a fence first.
    if !p_base.is_null() && size_bytes != 0 {
        memexport::before_cpu_read(p_base as usize, size_bytes);
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    let mark_dirty = |entry: &mut BoundPlacementBuf| {
        if entry.child.is_null() || entry.base_va == 0 || entry.byte_width == 0 {
            return;
        }
        let bw = entry.byte_width as usize;
        let mut pending = if entry.draw_range {
            let child = &*entry.child.cast::<D3D11ChildObj>();
            child.vertex_upload.as_ref().map(|upload| upload.lock().unwrap())
        } else {
            None
        };
        if pending.is_some() && (*entry.child.cast::<D3D11ChildObj>()).dma_written.load(Ordering::Acquire) {
            entry.draw_range = false;
            entry.dirty_lo = usize::MAX;
            entry.dirty_hi = 0;
            pending = None;
        }
        if p_base.is_null() || size_bytes == 0 {
            entry.dirty_lo = 0;
            entry.dirty_hi = bw;
        } else {
            let flush_lo = p_base as usize;
            let flush_hi = flush_lo.saturating_add(size_bytes);
            let buf_end = entry.base_va.saturating_add(bw);
            let lo = flush_lo.max(entry.base_va);
            let hi = flush_hi.min(buf_end);
            if lo < hi {
                entry.dirty_lo = entry.dirty_lo.min(lo - entry.base_va);
                entry.dirty_hi = entry.dirty_hi.max(hi - entry.base_va);
            }
        }
        if let Some(mut upload) = pending {
            upload.lo = entry.dirty_lo;
            upload.hi = entry.dirty_hi;
        }
    };
    for entry in &mut v2.bound_vbs {
        mark_dirty(entry);
    }
    mark_dirty(&mut v2.bound_ib);
}

#[inline(always)]
unsafe fn ctx_flush_dirty_placement_buffers(this: *mut c_void) {
    flush_dirty_ranges(this, None);
}

unsafe fn flush_dirty_ranges(this: *mut c_void, vertex_end: Option<usize>) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 0 {
        return;
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    let inner = v2.inner;
    let rec = v2.recorder;
    let flush_one = |entry: &mut BoundPlacementBuf, tag: &str| {
        if !entry.child.is_null() && entry.base_va != 0 && entry.dirty_lo < entry.dirty_hi {
            let off = entry.dirty_lo;
            let len = entry.dirty_hi - entry.dirty_lo;
            let pc_res = (*(entry.child as *const D3D11ChildObj)).inner;
            if !rec.is_null() {
                let _ = ctx_record_sync_buf_range(&mut *rec, pc_res, (entry.base_va + off) as *const c_void, off, len);
            } else {
                let _ = sync_pc_buffer_range(inner, pc_res, (entry.base_va + off) as *const c_void, off, len);
            }
            entry.dirty_lo = usize::MAX;
            entry.dirty_hi = 0;
            static N: AtomicU32 = AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 6 {
                crate::xlog_info!("d3d11x: DirtySync({tag}, off={off}, len={len}, bw={})", entry.byte_width);
            }
        }
    };
    for entry in &mut v2.bound_vbs {
        if entry.draw_range {
            upload_vertex_range(inner, entry, vertex_end);
        } else {
            flush_one(entry, "VB");
        }
    }
    flush_one(&mut v2.bound_ib, "IB");
}

/// Reports resources as uncompressed so the caller skips in-place decompression.
unsafe extern "system" fn ctx_v2_query_compression(
    _: *mut c_void, _: *mut c_void, _: *mut c_void, _: u32,
) -> u32 {
    0
}

unsafe extern "system" fn ctx_v2_s248(_this: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize) {
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 4 {
        crate::xlog_info!("d3d11x: v2 m_Function[248](a1={a1:#x}, a2={a2:#x}, a3={a3:#x}, a4={a4:#x})");
    }
}

unsafe extern "system" fn ctx_ia_place_vb(this: *mut c_void, slot: u32, vb: *mut c_void, va: *mut c_void, stride: u32) {
    finish_vertex_ranges(this, Some(vb));
    let inner = ctx_inner(this);
    let rec = ctx_recorder(this);
    let (bw, pending) = if !va.is_null() && is_placeholder_alias(vb) && (*(this as *const D3D11ContextXObj)).abi_v2 != 0 {
        ((*(vb as *const D3D11ChildObj)).placement_size, true)
    } else if !va.is_null() {
        let cap = if is_placeholder_alias(vb) { 256 * 1024 } else { usize::MAX };
        if let Some(r) = rec {
            (ctx_record_sync_placement_buf(r, vb, va, cap), false)
        } else {
            (sync_placement_buffer(inner, vb, va, cap), false)
        }
    } else {
        (0, false)
    };
    track_bound_vb(this, slot, vb, va, bw, stride, pending);
    bind_fast_vb(this, slot, vb, stride);
}
unsafe extern "system" fn ctx_ia_fast_ib(this: *mut c_void, hw_fmt: u32, ib: *mut c_void) {
    ctx_ia_set_index_buffer(this, ib, hw_fmt, 0);
}
unsafe extern "system" fn ctx_ia_place_ib(this: *mut c_void, hw_fmt: u32, ib: *mut c_void, va: *mut c_void) {
    let inner = ctx_inner(this);
    let idx_bytes = if hw_fmt == 1 || hw_fmt == 42 { 4 } else { 2 };
    let (bw, pending) = if !va.is_null() && is_placeholder_alias(ib) && (*(this as *const D3D11ContextXObj)).abi_v2 != 0 {
        ((*(ib as *const D3D11ChildObj)).placement_size, true)
    } else if !va.is_null() {
        let cap = if is_placeholder_alias(ib) { 256 * 1024 } else { usize::MAX };
        if let Some(r) = ctx_recorder(this) {
            (ctx_record_sync_placement_buf(r, ib, va, cap), false)
        } else {
            (sync_placement_buffer(inner, ib, va, cap), false)
        }
    } else {
        (0, false)
    };
    static N: AtomicU32 = AtomicU32::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed);
    if k < 5 {
        crate::xlog_info!("d3d11x: IAPlaceIB(#{k}, fmt={hw_fmt}, va={:#x}, ib={:#x}, bw={bw}, deferred={pending})", va as usize, ib as usize);
    }
    track_bound_ib(this, ib, va, bw, idx_bytes, pending);
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 && !va.is_null() && !pending
        && matches!(hw_fmt, 0 | 1 | 42 | 57) && child_kind_of(ib) == Some(ChildKind::Resource)
    {
        let child = &*(ib as *const D3D11ChildObj);
        let v2 = &mut *this.cast::<D3D11ContextXV2Obj>();
        // A partial upload can leave old indices on the GPU even if the CPU
        // mapping becomes readable between this bind and the next draw.
        v2.bound_ib.draw_range = v2.recorder.is_null() && child.placement_bind == 2
            && bw != 0 && readable_cpu_bytes(va) >= bw as usize;
    }
    bind_index_buffer_inner(this, ib, hw_fmt, 0);
}
unsafe extern "system" fn ctx_om_set_dss_x(this: *mut c_void, dss: *mut c_void) {
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::OMSetDepthStencilState {
            state: RetainedPc::from_raw(unwrap_pc_child(dss)),
            stencil_ref: 0,
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 36));
    f(inner, unwrap_pc_child(dss), 0);
}
unsafe extern "system" fn ctx_make_ce_space(this: *mut c_void) -> *mut u32 {
    if !this.is_null() && (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
        let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
        if !v2.ce_ring_base.is_null() {
            ctx_drain_ce_ring(this);
            return v2.ce_ring_base;
        }
    }
    // Thread-local scratch buffer fallback for ABI v1 and unit-test contexts.
    thread_local! {
        static CE_SCRATCH: std::cell::UnsafeCell<[u32; 1024]> =
            const { std::cell::UnsafeCell::new([0u32; 1024]) };
    }
    CE_SCRATCH.with(|c| c.get() as *mut u32)
}
/// Xbox One D3D11X inline out-of-line fast resource table (`SetFastResources_Debug`).
/// Entries are 20 bytes: `[u32 header (tag_stage_slot_kind), u64 pObject, u64 pBaseAddress]`.
/// - ABI v1 stage map: `0=VS, 1=PS, 2=GS, 3=HS, 4=DS, 5|6=CS`.
/// - ABI v2 (`D3D11_STAGE`) map: `0=VS, 1=HS, 2=DS, 3=GS, 4=PS, 5=CS, 6=IA`.
unsafe extern "system" fn ctx_set_fast_resources_debug(
    this: *mut c_void,
    p_start: *const u32,
    p_end: *const u32,
) {
    if p_start.is_null() || p_end.is_null() || p_end <= p_start {
        return;
    }
    let inner = ctx_inner(this);
    let v2 = (*(this as *const D3D11ContextXObj)).abi_v2 != 0;
    let mut cur = p_start as *const u8;
    let end = p_end as *const u8;
    while (end as usize).saturating_sub(cur as usize) >= 20 {
        let hdr = ptr::read_unaligned(cur as *const u32);
        let res = ptr::read_unaligned(cur.add(4) as *const *mut c_void);
        let base_addr = ptr::read_unaligned(cur.add(12) as *const *mut c_void);
        let tag = hdr >> 24;
        let stage_raw = (hdr >> 16) & 0xFF;
        let stage = stage_raw & 0x0F;
        let slot = (hdr >> 8) & 0xFF;
        let count = hdr & 0xFF;
        let obj_kind = child_kind_of(res);

        // Handle IA Placement/Fast Vertex Buffer (v2: tag 0x90/0x91, stage 6):
        // Upper 16 bits of `base_addr` hold Stride; lower 48 bits hold pBaseAddress.
        if v2 && count == 1 && matches!(tag, 0x90 | 0x91) && stage == 6 {
            let raw = base_addr as u64;
            let stride = (raw >> 48) as u32;
            let va = (raw & 0x0000_FFFF_FFFF_FFFF) as *const c_void;
            let is_def = ctx_recorder(this).is_some();
            let mut ring = false;
            if obj_kind == Some(ChildKind::Resource) && !is_def {
                let child = &*res.cast::<D3D11ChildObj>();
                if child.vertex_upload.is_some() {
                    // A shared PC buffer cannot expose two distinct backing addresses.
                    // Preserve bind order with the eager path for multi-slot use.
                    let slots = &(*this.cast::<D3D11ContextXV2Obj>()).bound_vbs;
                    if !va.is_null() && vertex_ring(child, slot, stride, is_def)
                        && !slots.iter().enumerate().any(|(i, e)| i != slot as usize && e.child == res)
                    {
                        let mut pending = child.vertex_upload.as_ref().unwrap().lock().unwrap();
                        if !child.dma_written.load(Ordering::Acquire) {
                            *pending = VertexUpload { address: va as usize, lo: 0, hi: child.placement_size as usize };
                            ring = true;
                        }
                    } else {
                        finish_vertex_ranges(this, Some(res));
                    }
                }
            }
            let (bw, pending) = if ring {
                ((*(res as *const D3D11ChildObj)).placement_size, false)
            } else if !va.is_null() && is_placeholder_alias(res) {
                ((*(res as *const D3D11ChildObj)).placement_size, true)
            } else if !res.is_null() {
                if let Some(rec) = ctx_recorder(this) {
                    if !va.is_null() {
                        (ctx_record_sync_placement_buf(rec, res, va, usize::MAX), false)
                    } else {
                        ((*(res as *const D3D11ChildObj)).placement_size, false)
                    }
                } else {
                    (sync_placement_buffer(inner, res, va, usize::MAX), false)
                }
            } else {
                (0, false)
            };
            track_bound_vb(this, slot, res, va, bw, stride, pending);
            if ring {
                let entry = &mut (*this.cast::<D3D11ContextXV2Obj>()).bound_vbs[slot as usize];
                entry.draw_range = true;
                entry.dirty_lo = 0;
                entry.dirty_hi = bw as usize;
            }
            let pc_vb = unwrap_pc_child(res);
            let offset = 0u32;
            let n = STAT_FAST_VB.fetch_add(1, Ordering::Relaxed);
            if n < 6 {
                crate::xlog_info!(
                    "d3d11x: FastVB(#{n}, slot={slot}, stride={stride}, va={:#x}, vb={:#x}, bw={bw}, deferred={pending})",
                    va as usize, res as usize
                );
            }
            if is_def {
                if let Some(rec) = ctx_recorder(this) {
                    rec.cmds.push(RecCmd::IASetVertexBuffers {
                        start: slot,
                        wraps: vec![if va.is_null() { RetainedChild::from_raw(res) } else { RetainedChild(ptr::null_mut()) }],
                        pcs: vec![RetainedPc::from_raw(pc_vb)],
                        strides: vec![stride],
                        offsets: vec![offset],
                    });
                }
            } else {
                let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32, *const u32) =
                    std::mem::transmute(pc_slot(inner, 18));
                f(inner, slot, 1, &pc_vb, &stride, &offset);
            }
            cur = cur.add(20);
            continue;
        }

        // Sync placement SRV/UAV backing buffers (both explicit placement 0x81/0x89 and
        // fast binds 0x80/0x88 referencing a CreatePlacementBuffer-backed view).
        if matches!(tag, 0x80 | 0x81 | 0x88 | 0x89) && obj_kind == Some(ChildKind::View) {
            if let Some(rec) = ctx_recorder(this) {
                if !base_addr.is_null() {
                    ctx_record_sync_placement_view(rec, res, base_addr);
                }
            } else {
                sync_child_if_placement(inner, res, base_addr);
            }
        }

        // Sync placement CB CPU bytes when `res` is a shader CB Resource (`stage < 6` on v2).
        // Fall back to `child.placement_va` when `base_addr` is NULL (e.g. FastCB on a placement CB).
        let is_cb_tag = (matches!(tag, 0x90 | 0x91) && (!v2 || stage < 6))
            || (tag == 0xA0 && obj_kind == Some(ChildKind::Resource));
        if is_cb_tag && obj_kind == Some(ChildKind::Resource) {
            let eff_va = if !base_addr.is_null() {
                base_addr as *const c_void
            } else {
                (*(res as *const D3D11ChildObj)).placement_va as *const c_void
            };
            if !eff_va.is_null() {
                if v2 && count == 1 && (stage as usize) < 6 && (slot as usize) < 14 && is_placeholder_cb(res) {
                    let v2_obj = &mut *(this as *mut D3D11ContextXV2Obj);
                    v2_obj.pending_cbs[stage as usize][slot as usize] = PendingPlaceCb {
                        base_va: eff_va as usize,
                        dirty: true,
                        uploaded_bytes: 0,
                    };
                    STAT_FAST_CB.fetch_add(1, Ordering::Relaxed);
                    cur = cur.add(20);
                    continue;
                }
                if let Some(rec) = ctx_recorder(this) {
                    if !base_addr.is_null() {
                        let _ = ctx_record_sync_placement_buf(rec, res, base_addr, usize::MAX);
                    }
                } else {
                    let _ = sync_placement_buffer(inner, res, eff_va, usize::MAX);
                }
            }
        }

        if count == 1 {
            let norm_stage = if v2 {
                stage
            } else {
                match stage {
                    0 => 0,
                    1 => 4,
                    2 => 3,
                    3 => 1,
                    4 => 2,
                    _ => 5,
                }
            };
            match tag {
                // 0x00: Non-batch Descriptor SRV / Sampler fallback (`SetFastResources_Debug`)
                0x00 => {
                    if !res.is_null() && readable_cpu_bytes(res) >= 16 {
                        let magic = ptr::read_unaligned(res as *const u64);
                        let raw_pc = ptr::read_unaligned((res as *const u8).add(8) as *const u64) as *mut c_void;
                        let bound_pc = if is_srv_magic(magic) {
                            Some(raw_pc)
                        } else {
                            sync_addressed_srv_for_stage(this, inner, magic, raw_pc, norm_stage, slot)
                        };
                        if let Some(eff_pc) = bound_pc {
                            let pc_srv_slot = match norm_stage {
                                0 => Some(25), 1 => Some(59), 2 => Some(63),
                                3 => Some(31), 4 => Some(8),  5 => Some(67),
                                _ => None,
                            };
                            if let Some(s) = pc_srv_slot {
                                if let Some(rec) = ctx_recorder(this) {
                                    rec.cmds.push(RecCmd::BindRawSingle { pc_slot: s, slot, obj: RetainedPc::from_raw(eff_pc) });
                                } else if !constant_ring::keeps_buffer(this, s, slot, eff_pc) {
                                    v2_shadow_srv_one(this, s, slot, eff_pc);
                                    bind_raw_pc_slot(inner, s, slot, eff_pc);
                                }
                            }
                        } else if magic == DESC_SMP_MAGIC {
                            let pc_smp_slot = match norm_stage {
                                0 => Some(26), 1 => Some(61), 2 => Some(65),
                                3 => Some(32), 4 => Some(10), 5 => Some(70),
                                _ => None,
                            };
                            if let Some(s) = pc_smp_slot {
                                if let Some(rec) = ctx_recorder(this) {
                                    rec.cmds.push(RecCmd::BindRawSingle { pc_slot: s, slot, obj: RetainedPc::from_raw(raw_pc) });
                                } else {
                                    v2_shadow_srv_one(this, s, slot, raw_pc);
                                    bind_raw_pc_slot(inner, s, slot, raw_pc);
                                }
                            }
                        }
                    }
                }
                // SRV fast / placement bind (0x80 / 0x81)
                0x80 | 0x81 if obj_kind != Some(ChildKind::State) => {
                    let pc_srv_slot = match norm_stage {
                        0 => Some(25), 1 => Some(59), 2 => Some(63),
                        3 => Some(31), 4 => Some(8),  5 => Some(67),
                        _ => None,
                    };
                    if let Some(s) = pc_srv_slot {
                        if let Some(rec) = ctx_recorder(this) {
                            rec.cmds.push(RecCmd::BindSrvSingle {
                                pc_slot: s,
                                slot,
                                wrap: if base_addr.is_null() { RetainedChild::from_raw(res) } else { RetainedChild(ptr::null_mut()) },
                                pc: RetainedPc::from_raw(unwrap_pc_child(res)),
                            });
                        } else {
                            v2_shadow_srv_one(this, s, slot, unwrap_pc_child(res));
                            bind_single_slot(inner, s, slot, res);
                        }
                    }
                }
                // CB fast / placement bind (0x90 / 0x91; stage 6 on v2 is IA placement VB, skip CB bind)
                0x90 | 0x91 => {
                    let pc_cb_slot = if v2 && stage >= 6 {
                        None
                    } else {
                        match norm_stage {
                            0 => Some(7),  1 => Some(62), 2 => Some(66),
                            3 => Some(22), 4 => Some(16), 5 => Some(71),
                            _ => None,
                        }
                    };
                    if let Some(s) = pc_cb_slot {
                        if v2 && (norm_stage as usize) < 6 && (slot as usize) < 14 {
                            (*(this as *mut D3D11ContextXV2Obj)).pending_cbs[norm_stage as usize][slot as usize] =
                                PendingPlaceCb::EMPTY;
                        }
                        STAT_FAST_CB.fetch_add(1, Ordering::Relaxed);
                        if let Some(rec) = ctx_recorder(this) {
                            rec.cmds.push(RecCmd::BindCbSingle {
                                pc_slot: s,
                                stage: norm_stage as u8,
                                slot,
                                wrap: if base_addr.is_null() { RetainedChild::from_raw(res) } else { RetainedChild(ptr::null_mut()) },
                                pc: RetainedPc::from_raw(unwrap_pc_child(res)),
                            });
                        } else {
                            v2_shadow_cb_one(
                                this,
                                s,
                                slot,
                                if base_addr.is_null() { res } else { ptr::null_mut() },
                                unwrap_pc_child(res),
                            );
                            bind_single_slot(inner, s, slot, res);
                        }
                    }
                }
                // 0xA0: Sampler (ChildKind::State) on v2, or CB (ChildKind::Resource) on v1
                0xA0 => {
                    if obj_kind == Some(ChildKind::State) {
                        let pc_smp_slot = match norm_stage {
                            0 => Some(26), 1 => Some(61), 2 => Some(65),
                            3 => Some(32), 4 => Some(10), 5 => Some(70),
                            _ => None,
                        };
                        if let Some(s) = pc_smp_slot {
                            if let Some(rec) = ctx_recorder(this) {
                                rec.cmds.push(RecCmd::BindRawSingle {
                                    pc_slot: s,
                                    slot,
                                    obj: RetainedPc::from_raw(unwrap_pc_child(res)),
                                });
                            } else {
                                bind_single_slot(inner, s, slot, res);
                            }
                        }
                    } else {
                        let pc_cb_slot = match norm_stage {
                            0 => Some(7),  1 => Some(62), 2 => Some(66),
                            3 => Some(22), 4 => Some(16), 5 => Some(71),
                            _ => None,
                        };
                        if let Some(s) = pc_cb_slot {
                            STAT_FAST_CB.fetch_add(1, Ordering::Relaxed);
                            if let Some(rec) = ctx_recorder(this) {
                                rec.cmds.push(RecCmd::BindCbSingle {
                                    pc_slot: s,
                                    stage: norm_stage as u8,
                                    slot,
                                    wrap: if base_addr.is_null() { RetainedChild::from_raw(res) } else { RetainedChild(ptr::null_mut()) },
                                    pc: RetainedPc::from_raw(unwrap_pc_child(res)),
                                });
                            } else {
                                v2_shadow_cb_one(
                                    this,
                                    s,
                                    slot,
                                    if base_addr.is_null() { res } else { ptr::null_mut() },
                                    unwrap_pc_child(res),
                                );
                                bind_single_slot(inner, s, slot, res);
                            }
                        }
                    }
                }
                // 0x88 / 0x89: CS UAV bind
                0x88 | 0x89 if stage == 5 => {
                    let pc_uav = unwrap_pc_child(res);
                    let init_cnt = u32::MAX;
                    if let Some(rec) = ctx_recorder(this) {
                        rec.cmds.push(RecCmd::CSSetUavs {
                            start: slot,
                            uavs: vec![RetainedPc::from_raw(pc_uav)],
                            init_counts: vec![init_cnt],
                        });
                    } else {
                        let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32) =
                            std::mem::transmute(pc_slot(inner, 68));
                        f(inner, slot, 1, &pc_uav, &init_cnt);
                    }
                }
                _ => {
                    static N: AtomicU32 = AtomicU32::new(0);
                    if N.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::xlog_info!("d3d11x: SetFastResources_Debug unknown hdr={hdr:#x} res={:#x}", res as usize);
                    }
                }
            }
        }
        cur = cur.add(20);
    }
}

#[inline(always)]
unsafe fn bind_raw_pc_slot(inner: *mut c_void, pc_slot_idx: usize, slot: u32, pc_obj: *mut c_void) {
    bind_pc_slots(inner, pc_slot_idx, slot, &[pc_obj]);
}

#[inline(always)]
unsafe fn bind_pc_slots(inner: *mut c_void, pc_slot_idx: usize, start: u32, objects: &[*mut c_void]) {
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        std::mem::transmute(pc_slot(inner, pc_slot_idx));
    f(inner, start, objects.len() as u32, objects.as_ptr());
}

unsafe extern "system" fn ctx_begin_resource_batch(
    this: *mut c_void,
    p_buf: *mut c_void,
    buf_size: u32,
) {
    let start = p_buf as usize;
    let limit = start.saturating_add(buf_size as usize);
    // m_TinyDevice.m_pBatchCurrent @ ctx+0x40, m_pBatchLimit @ ctx+0x48
    ptr::write((this as *mut u8).add(0x40) as *mut usize, start);
    ptr::write((this as *mut u8).add(0x48) as *mut usize, limit);
    let hdr = &mut *(this as *mut D3D11ContextXObj);
    if hdr.abi_v2 != 0 {
        let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
        v2.batch_start = start;
        v2.batch_capacity = buf_size;
    } else {
        hdr.batch_start = start;
        hdr.batch_capacity = buf_size;
    }
}

unsafe extern "system" fn ctx_end_resource_batch(
    this: *mut c_void,
    p_size_needed: *mut u32,
) -> u32 {
    let cur = ptr::read((this as *const u8).add(0x40) as *const usize);
    ptr::write((this as *mut u8).add(0x40) as *mut usize, 0);
    ptr::write((this as *mut u8).add(0x48) as *mut usize, 0);
    let hdr = &mut *(this as *mut D3D11ContextXObj);
    let (start, cap) = if hdr.abi_v2 != 0 {
        let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
        let s = v2.batch_start;
        let c = v2.batch_capacity;
        v2.batch_start = 0;
        v2.batch_capacity = 0;
        (s, c)
    } else {
        let s = hdr.batch_start;
        let c = hdr.batch_capacity;
        hdr.batch_start = 0;
        hdr.batch_capacity = 0;
        (s, c)
    };
    let mut used = if start != 0 && cur >= start {
        (cur - start) as u32
    } else {
        0
    };
    if cap > 0 && used > cap {
        used = cap;
    }
    if !p_size_needed.is_null() {
        *p_size_needed = used;
    }
    used
}

const CE_VB_SMALL_CLASSES: [u32; 4] = [4096, 16384, 65536, 131072];

#[inline(always)]
const fn ce_vb_small_class(len: usize) -> Option<(usize, u32)> {
    if len == 0 {
        None
    } else if len <= 4096 {
        Some((0, CE_VB_SMALL_CLASSES[0]))
    } else if len <= 16384 {
        Some((1, CE_VB_SMALL_CLASSES[1]))
    } else if len <= 65536 {
        Some((2, CE_VB_SMALL_CLASSES[2]))
    } else if len <= 131072 {
        Some((3, CE_VB_SMALL_CLASSES[3]))
    } else {
        None
    }
}

/// Zero-allocation fallback when creating a small size-class buffer fails:
/// reuse any larger existing small-class buffer or adequate growable buffer on the same slot.
unsafe fn find_existing_ce_inline_vb(
    v2: &D3D11ContextXV2Obj,
    slot_idx: usize,
    min_small_cls: usize,
    len: usize,
) -> *mut c_void {
    for j in min_small_cls..CE_VB_SMALL_CLASSES.len() {
        let p = v2.ce_inline_vbs_small[slot_idx][j];
        if !p.is_null() {
            return p;
        }
    }
    let (p, cap) = v2.ce_inline_vbs[slot_idx];
    if !p.is_null() && (cap as usize) >= len {
        return p;
    }
    ptr::null_mut()
}

unsafe fn release_ce_inline_vbs(v2: *mut D3D11ContextXV2Obj) {
    for (b, cap) in &mut (*v2).ce_inline_vbs {
        if !b.is_null() {
            let rel_b: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(*b, 2));
            rel_b(*b);
            *b = ptr::null_mut();
            *cap = 0;
        }
    }
    for classes in &mut (*v2).ce_inline_vbs_small {
        for b in classes {
            if !b.is_null() {
                let rel_b: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(*b, 2));
                rel_b(*b);
                *b = ptr::null_mut();
            }
        }
    }
}

unsafe fn upload_and_bind_ce_inline_vb_imm(
    this: *mut c_void,
    inner: *mut c_void,
    slot: u32,
    data: &[u8],
    stride: u32,
) -> bool {
    let slot_idx = slot as usize;
    let len = data.len();
    if slot_idx >= 16 || len == 0 || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 {
        return false;
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    if v2.dev_wrapper.is_null() {
        return false;
    }
    let create_dyn_vb = |byte_width: u32| -> *mut c_void {
        let pc_dev = unwrap_pc_device(v2.dev_wrapper);
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: byte_width,
            Usage: D3D11_USAGE_DYNAMIC,
            BindFlags: D3D11_BIND_VERTEX_BUFFER.0 as u32,
            CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        let create_buf: unsafe extern "system" fn(
            *mut c_void,
            *const D3D11_BUFFER_DESC,
            *const c_void,
            *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 3));
        let mut new_buf: *mut c_void = ptr::null_mut();
        let hr = create_buf(pc_dev, &desc, ptr::null(), &mut new_buf);
        if hr < 0 || new_buf.is_null() {
            ptr::null_mut()
        } else {
            new_buf
        }
    };
    let pc_buf = if let Some((ci, cls_cap)) = ce_vb_small_class(len) {
        let existing = v2.ce_inline_vbs_small[slot_idx][ci];
        if !existing.is_null() {
            existing
        } else {
            let new_buf = create_dyn_vb(cls_cap);
            if !new_buf.is_null() {
                v2.ce_inline_vbs_small[slot_idx][ci] = new_buf;
                new_buf
            } else {
                let fb = find_existing_ce_inline_vb(v2, slot_idx, ci + 1, len);
                if fb.is_null() {
                    return false;
                }
                fb
            }
        }
    } else {
        let (old_buf, old_cap) = v2.ce_inline_vbs[slot_idx];
        if !old_buf.is_null() && (old_cap as usize) >= len {
            old_buf
        } else {
            let needed = (len as u32).next_power_of_two().max(4096);
            let new_buf = create_dyn_vb(needed);
            if new_buf.is_null() {
                return false;
            }
            if !old_buf.is_null() {
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(old_buf, 2));
                rel(old_buf);
            }
            v2.ce_inline_vbs[slot_idx] = (new_buf, needed);
            new_buf
        }
    };
    let map_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11_MAPPED_SUBRESOURCE) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 14));
    let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 15));
    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    let hr = map_fn(inner, pc_buf, 0, D3D11_MAP_WRITE_DISCARD.0 as u32, 0, &mut mapped);
    if hr < 0 || mapped.pData.is_null() {
        return false;
    }
    ptr::copy_nonoverlapping(data.as_ptr(), mapped.pData as *mut u8, len);
    unmap_fn(inner, pc_buf, 0);
    bind_ce_vb(v2, inner, slot, pc_buf, stride);
    true
}

/// Net byte-swap needed to convert a host `memexport` buffer (`u60` already holds 8-in-32;
/// `u56` holds raw guest bytes) into the requested GCN `endian_swap` mode (`0..=3`).
#[inline(always)]
const fn ce_export_net_swap(dword: bool, endian_swap: u32) -> u32 {
    let req = endian_swap & 3;
    if dword { req ^ 2 } else { req }
}

unsafe fn upload_and_bind_ce_gpu_vb(
    this: *mut c_void,
    inner: *mut c_void,
    slot: u32,
    span: memexport::ExportSpan,
    len: usize,
    stride: u32,
    endian_swap: u32,
) -> bool {
    let slot_idx = slot as usize;
    let Ok(len_u32) = u32::try_from(len) else {
        return false;
    };
    let Some(src_end) = span.src_off.checked_add(len_u32) else {
        return false;
    };
    if slot_idx >= 16 || len_u32 == 0 || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 {
        return false;
    }
    let net_swap = ce_export_net_swap(span.dword, endian_swap);
    // Dword exports are swapped by aligned dwords, the CPU path swaps from the start of the range.
    if (span.dword || net_swap != 0) && (len_u32 | span.src_off) & 3 != 0 {
        return false;
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    if v2.dev_wrapper.is_null() {
        return false;
    }
    let pc_dev = unwrap_pc_device(v2.dev_wrapper);
    if pc_dev.is_null() {
        return false;
    }
    let mut gpu_vb = v2.ce_gpu_vbs[slot_idx];
    let cache_hit = !gpu_vb.buf.is_null()
        && (gpu_vb.cap as usize) >= len
        && gpu_vb.src_buf == span.src_buf
        && gpu_vb.src_off == span.src_off
        && gpu_vb.len == len
        && gpu_vb.range_gen == span.range_gen
        && gpu_vb.range_gen != 0
        && gpu_vb.net_swap == net_swap;
    if !cache_hit {
        if gpu_vb.buf.is_null() || (gpu_vb.cap as usize) < len {
            let needed = len_u32.next_power_of_two().max(4096);
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: needed,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_VERTEX_BUFFER.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: 0,
                StructureByteStride: 0,
            };
            let create_buf: unsafe extern "system" fn(
                *mut c_void,
                *const D3D11_BUFFER_DESC,
                *const c_void,
                *mut *mut c_void,
            ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 3));
            let mut new_buf: *mut c_void = ptr::null_mut();
            let hr = create_buf(pc_dev, &desc, ptr::null(), &mut new_buf);
            if hr < 0 || new_buf.is_null() {
                return false;
            }
            if !gpu_vb.buf.is_null() {
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(gpu_vb.buf, 2));
                rel(gpu_vb.buf);
            }
            gpu_vb = CeGpuVb { buf: new_buf, cap: needed, ..CeGpuVb::EMPTY };
            v2.ce_gpu_vbs[slot_idx] = gpu_vb;
        }
        // Invalidate cached generation before copying so a failed copy never leaves stale metadata.
        v2.ce_gpu_vbs[slot_idx].range_gen = 0;
        if net_swap == 0 {
            let area = D3D11BoxRaw {
                left: span.src_off,
                top: 0,
                front: 0,
                right: src_end,
                bottom: 1,
                back: 1,
            };
            let copy_sub: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                u32,
                u32,
                u32,
                u32,
                *mut c_void,
                u32,
                *const D3D11BoxRaw,
            ) = std::mem::transmute(pc_slot(inner, 46));
            copy_sub(inner, gpu_vb.buf, 0, 0, 0, 0, span.src_buf, 0, &area);
        } else if !gpu_buf_swap::copy_swapped(
            pc_dev,
            inner,
            span.src_buf,
            span.src_off,
            gpu_vb.buf,
            len_u32,
            net_swap,
        ) {
            return false;
        }
        gpu_vb.src_buf = span.src_buf;
        gpu_vb.src_off = span.src_off;
        gpu_vb.len = len;
        gpu_vb.range_gen = span.range_gen;
        gpu_vb.net_swap = net_swap;
        v2.ce_gpu_vbs[slot_idx] = gpu_vb;
    }
    bind_ce_vb(v2, inner, slot, gpu_vb.buf, stride);
    true
}

/// Binds a host buffer in place of a placement buffer that the slot may have.
unsafe fn bind_ce_vb(v2: &mut D3D11ContextXV2Obj, inner: *mut c_void, slot: u32, pc_buf: *mut c_void, stride: u32) {
    let entry = &mut v2.bound_vbs[slot as usize];
    if !entry.child.is_null() {
        cancel_vertex_range(entry);
        child_release(entry.child);
        *entry = BoundPlacementBuf::EMPTY;
    }
    let offset = 0u32;
    let set_vb: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        *const *mut c_void,
        *const u32,
        *const u32,
    ) = std::mem::transmute(pc_slot(inner, 18));
    set_vb(inner, slot, 1, &pc_buf, &stride, &offset);
    STAT_FAST_VB.fetch_add(1, Ordering::Relaxed);
}

fn apply_gcn_endian_swap(data: &mut [u8], endian_swap: u32) {
    match endian_swap {
        1 => {
            // 8-in-16 byte swap.
            for c in data.chunks_exact_mut(2) {
                c.swap(0, 1);
            }
        }
        2 => {
            // 8-in-32 byte swap (big-endian 32-bit words -> little-endian).
            for c in data.chunks_exact_mut(4) {
                let v = u32::from_ne_bytes([c[0], c[1], c[2], c[3]]).swap_bytes();
                c.copy_from_slice(&v.to_ne_bytes());
            }
        }
        3 => {
            // 16-in-32 halfword swap.
            for c in data.chunks_exact_mut(4) {
                let (a, b, d, e) = (c[0], c[1], c[2], c[3]);
                c[0] = d;
                c[1] = e;
                c[2] = a;
                c[3] = b;
            }
        }
        _ => {}
    }
}

unsafe fn upload_and_bind_ce_inline_vb(
    this: *mut c_void,
    inner: *mut c_void,
    slot: u32,
    va: usize,
    byte_len: usize,
    stride: u32,
    endian_swap: u32,
) -> bool {
    let slot_idx = slot as usize;
    if slot_idx >= 16 || va < 0x10000 || byte_len == 0 || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 {
        return false;
    }
    let req_len = byte_len.min(16 * 1024 * 1024);
    if ctx_recorder(this).is_none() && !inner.is_null() {
        let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
        if let Some(buf) = v2.inline_vbs.get(va, req_len, endian_swap) {
            bind_ce_vb(v2, inner, slot, buf, stride);
            return true;
        }
        if let Some(span) = memexport::find_gpu_span(this, va, req_len, false) {
            if upload_and_bind_ce_gpu_vb(this, inner, slot, span, req_len, stride, endian_swap) {
                return true;
            }
        }
    }
    let avail = readable_cpu_prefix(va as *const c_void, req_len);
    let len = req_len.min(avail);
    if len == 0 {
        return false;
    }
    let slice = std::slice::from_raw_parts(va as *const u8, len);
    if ctx_recorder(this).is_none() && !inner.is_null() && len == req_len {
        let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
        if let Some(buf) = v2.inline_vbs.make(unwrap_pc_device(v2.dev_wrapper), slice, endian_swap) {
            bind_ce_vb(v2, inner, slot, buf, stride);
            return true;
        }
    }
    if let Some(rec) = ctx_recorder(this) {
        let mut owned = slice.to_vec();
        if endian_swap != 0 {
            apply_gcn_endian_swap(&mut owned, endian_swap);
        }
        rec.cmds.push(RecCmd::UploadAndBindDynamicVb {
            slot,
            stride,
            data: owned,
        });
        STAT_FAST_VB.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    if endian_swap != 0 {
        thread_local! {
            static VB_SWAP_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        return VB_SWAP_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.resize(len, 0);
            buf.copy_from_slice(slice);
            apply_gcn_endian_swap(&mut buf, endian_swap);
            upload_and_bind_ce_inline_vb_imm(this, inner, slot, &buf, stride)
        });
    }
    upload_and_bind_ce_inline_vb_imm(this, inner, slot, slice, stride)
}

unsafe fn get_or_create_raw_gcn_sampler(this: *mut c_void, words: [u32; 4]) -> *mut c_void {
    use std::collections::HashMap;
    static CACHE: OnceLock<Mutex<HashMap<(usize, [u32; 4]), usize>>> = OnceLock::new();
    let dev_wrapper = (*(this as *const D3D11ContextXObj)).dev_wrapper;
    if dev_wrapper.is_null() {
        return ptr::null_mut();
    }
    let pc_dev = unwrap_pc_device(dev_wrapper);
    if pc_dev.is_null() {
        return ptr::null_mut();
    }
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (pc_dev as usize, words);
    if let Some(&cached) = cache.lock().unwrap().get(&key) {
        return cached as *mut c_void;
    }
    let decoded = decode_gcn_sampler_desc(words);
    let create_smp: unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(pc_dev, 23));
    let mut pc_smp: *mut c_void = ptr::null_mut();
    let hr = create_smp(pc_dev, &decoded as *const _ as *const c_void, &mut pc_smp);
    if hr < 0 || pc_smp.is_null() {
        return ptr::null_mut();
    }
    cache.lock().unwrap().insert(key, pc_smp as usize);
    pc_smp
}

/// Decodes AMD GCN Sea Islands `SQ_IMG_RSRC` (`DATA_FORMAT`, `NUM_FORMAT`, `DST_SEL_XYZW`)
/// to a PC `DXGI_FORMAT` value.
fn decode_gcn_img_dxgi_format(data_fmt: u32, num_fmt: u32, dst_sel: (u32, u32, u32, u32)) -> Option<u32> {
    let is_bgra = dst_sel == (6, 5, 4, 7);
    let is_bgrx = dst_sel == (6, 5, 4, 1);
    let is_alpha_only = dst_sel == (0, 0, 0, 4);
    match data_fmt {
        1 => match num_fmt {
            0 if is_alpha_only => Some(65), // A8_UNORM
            0 => Some(61),                  // R8_UNORM
            1 => Some(63),                  // R8_SNORM
            4 => Some(62),                  // R8_UINT
            5 => Some(64),                  // R8_SINT
            _ => Some(61),
        },
        2 => match num_fmt {
            7 => Some(54), // R16_FLOAT
            0 => Some(56), // R16_UNORM
            4 => Some(57), // R16_UINT
            1 => Some(58), // R16_SNORM
            5 => Some(59), // R16_SINT
            _ => Some(56),
        },
        3 => match num_fmt {
            0 => Some(49), // R8G8_UNORM
            4 => Some(50), // R8G8_UINT
            1 => Some(51), // R8G8_SNORM
            5 => Some(52), // R8G8_SINT
            _ => Some(49),
        },
        4 => match num_fmt {
            7 => Some(41), // R32_FLOAT
            4 => Some(42), // R32_UINT
            5 => Some(43), // R32_SINT
            _ => Some(41),
        },
        5 => match num_fmt {
            7 => Some(34), // R16G16_FLOAT
            0 => Some(35), // R16G16_UNORM
            4 => Some(36), // R16G16_UINT
            1 => Some(37), // R16G16_SNORM
            5 => Some(38), // R16G16_SINT
            _ => Some(35),
        },
        6 => Some(26), // R11G11B10_FLOAT
        8 | 9 => match num_fmt {
            4 => Some(25), // R10G10B10A2_UINT
            _ => Some(24), // R10G10B10A2_UNORM
        },
        10 => {
            if is_bgra {
                Some(if num_fmt == 9 { 91 } else { 87 }) // B8G8R8A8_UNORM(_SRGB)
            } else if is_bgrx {
                Some(if num_fmt == 9 { 93 } else { 88 }) // B8G8R8X8_UNORM(_SRGB)
            } else {
                match num_fmt {
                    9 => Some(29), // R8G8B8A8_UNORM_SRGB
                    4 => Some(30), // R8G8B8A8_UINT
                    1 => Some(31), // R8G8B8A8_SNORM
                    5 => Some(32), // R8G8B8A8_SINT
                    _ => Some(28), // R8G8B8A8_UNORM
                }
            }
        }
        11 => match num_fmt {
            4 => Some(17), // R32G32_UINT
            5 => Some(18), // R32G32_SINT
            _ => Some(16), // R32G32_FLOAT
        },
        12 => match num_fmt {
            7 => Some(10), // R16G16B16A16_FLOAT
            0 => Some(11), // R16G16B16A16_UNORM
            4 => Some(12), // R16G16B16A16_UINT
            1 => Some(13), // R16G16B16A16_SNORM
            5 => Some(14), // R16G16B16A16_SINT
            _ => Some(10),
        },
        14 => match num_fmt {
            4 => Some(3), // R32G32B32A32_UINT
            5 => Some(4), // R32G32B32A32_SINT
            _ => Some(2), // R32G32B32A32_FLOAT
        },
        16 => Some(85),  // B5G6R5_UNORM
        17 => Some(86),  // B5G5R5A1_UNORM
        19 => Some(115), // B4G4R4A4_UNORM
        35 => Some(if num_fmt == 9 { 72 } else { 71 }), // BC1
        36 => Some(if num_fmt == 9 { 75 } else { 74 }), // BC2
        37 => Some(if num_fmt == 9 { 78 } else { 77 }), // BC3
        38 => Some(if num_fmt == 1 { 81 } else { 80 }), // BC4
        39 => Some(if num_fmt == 1 { 84 } else { 83 }), // BC5
        40 => Some(if num_fmt == 1 || num_fmt == 5 { 96 } else { 95 }), // BC6H
        41 => Some(if num_fmt == 9 { 99 } else { 98 }), // BC7
        _ => None,
    }
}

fn should_arm_watch(clean_hits: u32) -> bool {
    clean_hits >= 2 && clean_hits.is_power_of_two()
}

/// Tells whether the guest bytes behind a cached texture or buffer changed. This runs for every
/// raw descriptor of a draw, so up to 256 KiB is read in 8-byte words; larger data is sampled.
/// Every step can be undone, so a change inside one word always gives another hash.
#[inline]
fn guest_bytes_hash(bytes: &[u8]) -> u64 {
    const BYTE_PRIME: u64 = 0x0000_0100_0000_01B3;
    const WORD_MUL: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    if bytes.len() > 262_144 {
        for &b in bytes.iter().step_by(bytes.len() / 65_536) {
            h = (h ^ b as u64).wrapping_mul(BYTE_PRIME);
        }
        return h;
    }
    // The product only carries upwards. Bring the high half back down for the next word.
    let mix = |h: u64, w: u64| {
        let x = (h ^ w).wrapping_mul(WORD_MUL);
        x ^ (x >> 32)
    };
    let mut rest = bytes;
    // Each word waits for the product of the one before it. Eight independent lanes keep the
    // multiplier busy; joining them only pays off for longer data.
    if bytes.len() >= 256 {
        // Different seeds and a join in order: lanes that trade their words give another hash.
        let mut lanes: [u64; 8] = std::array::from_fn(|i| h.wrapping_add((i as u64).wrapping_mul(WORD_MUL)));
        let mut blocks = bytes.chunks_exact(64);
        for block in &mut blocks {
            for (lane, w) in lanes.iter_mut().zip(block.chunks_exact(8)) {
                *lane = mix(*lane, u64::from_le_bytes(w.try_into().unwrap()));
            }
        }
        for lane in lanes {
            h = mix(h, lane);
        }
        rest = blocks.remainder();
    }
    let mut words = rest.chunks_exact(8);
    for w in &mut words {
        h = mix(h, u64::from_le_bytes(w.try_into().unwrap()));
    }
    for &b in words.remainder() {
        h = (h ^ b as u64).wrapping_mul(BYTE_PRIME);
    }
    h
}

/// Computes the linear element index inside a 32×32 macro-tiled 2D surface
/// (Durango compatibility texture addressing, `SQ_IMG_RSRC_WORD7[19:17] == 4`)
/// for element coordinates `(x, y)` with `aligned_pitch` rounded up to a
/// multiple of 32 elements and element byte size `1 << log2_bpe`.
#[inline]
fn legacy_tiled_2d_element_offset(x: usize, y: usize, aligned_pitch: usize, log2_bpe: u32) -> usize {
    let macro_off = ((x >> 5) + (y >> 5) * (aligned_pitch >> 5)) << (log2_bpe + 7);
    let micro_off = ((x & 7) + ((y & 6) << 2)) << log2_bpe;
    let offset = macro_off
        + ((micro_off & !0xF) << 1)
        + (micro_off & 0xF)
        + ((y & 8) << (3 + log2_bpe))
        + ((y & 1) << 4);
    let byte_off = ((offset & !0x1FF) << 3)
        + ((offset & 0x1C0) << 2)
        + (offset & 0x3F)
        + ((y & 16) << 7)
        + (((((y & 8) >> 2) + (x >> 3)) & 3) << 6);
    byte_off >> log2_bpe
}

/// Detiles a 32×32 macro-tiled 2D surface (`SQ_IMG_RSRC_WORD7[19:17] == 4`)
/// into a tightly packed linear mip-0 buffer (`bw * bh * bpe` bytes).
fn detile_legacy_2d_mip0(
    src: &[u8],
    bw: usize,
    bh: usize,
    aligned_pitch: usize,
    log2_bpe: u32,
) -> Vec<u8> {
    let bpe = 1usize << log2_bpe;
    let dst_row_pitch = bw * bpe;
    let mut out = vec![0u8; bh * dst_row_pitch];
    if log2_bpe == 2 {
        let src_elems = src.len() >> 2;
        for y in 0..bh {
            let y_macro = (y >> 5) * (aligned_pitch >> 5);
            let y_micro = (y & 6) << 2;
            let y_8_shift = (y & 8) << 5;
            let y_1_shift = (y & 1) << 4;
            let y_16_shift = (y & 16) << 7;
            let y_8_bank = (y & 8) >> 2;
            let dst_row = y * dst_row_pitch;
            for x in 0..bw {
                let macro_off = ((x >> 5) + y_macro) << 9;
                let micro_off = ((x & 7) + y_micro) << 2;
                let offset = macro_off
                    + ((micro_off & !0xF) << 1)
                    + (micro_off & 0xF)
                    + y_8_shift
                    + y_1_shift;
                let byte_off = ((offset & !0x1FF) << 3)
                    + ((offset & 0x1C0) << 2)
                    + (offset & 0x3F)
                    + y_16_shift
                    + (((y_8_bank + (x >> 3)) & 3) << 6);
                let src_elem = byte_off >> 2;
                if src_elem < src_elems {
                    let s = src_elem << 2;
                    let d = dst_row + (x << 2);
                    out[d..d + 4].copy_from_slice(&src[s..s + 4]);
                }
            }
        }
    } else {
        for y in 0..bh {
            let dst_row = y * dst_row_pitch;
            for x in 0..bw {
                let src_off = legacy_tiled_2d_element_offset(x, y, aligned_pitch, log2_bpe) * bpe;
                let dst_off = dst_row + x * bpe;
                if src_off + bpe <= src.len() {
                    out[dst_off..dst_off + bpe].copy_from_slice(&src[src_off..src_off + bpe]);
                }
            }
        }
    }
    out
}

/// Where a packed 4:2:2 image keeps its samples. Four bytes hold two texels: each has its
/// own green, both share red and blue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Packed422 {
    green: [usize; 2],
    red: usize,
    blue: usize,
}

/// The byte order of a GCN packed 4:2:2 data format (32 = GB_GR, 33 = BG_RG).
fn gcn_packed_422(data_fmt: u32) -> Option<Packed422> {
    match data_fmt {
        32 => Some(Packed422 { green: [1, 3], red: 0, blue: 2 }), // R8G8_B8G8
        33 => Some(Packed422 { green: [0, 2], red: 1, blue: 3 }), // G8R8_G8B8
        _ => None,
    }
}

/// Expands tightly packed 4:2:2 rows to four bytes per texel. D3D11 views cannot reorder
/// components, so the descriptor's `DST_SEL` is applied here too.
fn expand_packed_422(
    src: &[u8],
    width: usize,
    height: usize,
    order: Packed422,
    dst_sel: (u32, u32, u32, u32),
) -> Vec<u8> {
    let mut out = vec![0u8; width * height * 4];
    let src_pitch = width.div_ceil(2) * 4;
    if src_pitch == 0 {
        return out;
    }
    let sel = [dst_sel.0, dst_sel.1, dst_sel.2, dst_sel.3];
    for (row, dst_row) in src.chunks_exact(src_pitch).zip(out.chunks_exact_mut(width * 4)) {
        for (x, texel) in dst_row.chunks_exact_mut(4).enumerate() {
            let pair = &row[x / 2 * 4..][..4];
            for (value, sel) in texel.iter_mut().zip(sel) {
                *value = match sel {
                    4 => pair[order.red],
                    5 => pair[order.green[x % 2]],
                    6 => pair[order.blue],
                    1 | 7 => 0xFF, // the format has no alpha
                    _ => 0,
                };
            }
        }
    }
    out
}

/// Computes the PC `ID3D11Texture2D` allocation `(alloc_w, alloc_h, mip_levels, target_mip)`
/// for a 2D texture of logical size `(width, height)` and compression `block_dim`.
///
/// PC D3D11 requires top-level (`mip 0`) dimensions of block-compressed (`block_dim == 4`)
/// textures to be multiples of 4, while allowing non-multiple-of-4 sub-mips. Allocating a
/// parent mip chain whose `target_mip` has exact size `(width, height)` preserves normalized
/// UVs and `GetDimensions` without CPU decompression.
fn pc_bc_texture_alloc_layout(width: u32, height: u32, block_dim: usize) -> (u32, u32, u32, u32) {
    if block_dim != 4 || (width % 4 == 0 && height % 4 == 0) {
        return (width, height, 1, 0);
    }
    const MAX_DIM: u32 = 16384; // D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION
    if width % 2 == 0 && height % 2 == 0 && width <= MAX_DIM / 2 && height <= MAX_DIM / 2 {
        return (width * 2, height * 2, 2, 1);
    }
    if width <= MAX_DIM / 4 && height <= MAX_DIM / 4 {
        return (width * 4, height * 4, 3, 2);
    }
    (width.next_multiple_of(4), height.next_multiple_of(4), 1, 0)
}

/// Builds a 24-byte `D3D11_SHADER_RESOURCE_VIEW_DESC` (`D3D11_SRV_DIMENSION_TEXTURE2D == 4`)
/// exposing a single mip level (`MostDetailedMip = most_detailed_mip`, `MipLevels = 1`).
fn tex2d_mip_srv_desc(dxgi_fmt: u32, most_detailed_mip: u32) -> [u8; 24] {
    let mut srv = [0u8; 24];
    srv[0..4].copy_from_slice(&dxgi_fmt.to_le_bytes());
    srv[4..8].copy_from_slice(&4u32.to_le_bytes());
    srv[8..12].copy_from_slice(&most_detailed_mip.to_le_bytes());
    srv[12..16].copy_from_slice(&1u32.to_le_bytes());
    srv
}

struct CachedRawTex {
    pc_tex: usize,
    pc_srv: usize,
    pc_uav: usize,
    mip_level: u32,
    hash: u64,
    uav_gen: u64,
    gpu_uav_gen: u64,
    export_src: (usize, u32, u64, u32),
    watch_token: Option<tex_watch::WatchToken>,
    clean_hits: u32,
}

struct RawTexCache {
    map: HashMap<(usize, [u32; 6]), CachedRawTex>,
    order: VecDeque<(usize, [u32; 6])>,
}

unsafe fn release_cached_raw_tex(old: CachedRawTex) {
    retire_cached_pc_srv(old.pc_srv as *mut c_void);
    let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
        std::mem::transmute(pc_slot(old.pc_tex as *mut c_void, 2));
    if old.pc_uav != 0 {
        rel(old.pc_uav as *mut c_void);
    }
    rel(old.pc_tex as *mut c_void);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExportTexPlan {
    copy_mode: u32,
    src_pitch: u32,
    need_bytes: usize,
    /// Texels across one element: 4 for BC formats, else 1.
    block_dim: u32,
    log2_bpe: u32,
    /// Format of the texture that the shader writes and that is then copied.
    temp_fmt: u32,
    bw: u32,
    bh: u32,
}

/// Plans a GPU compute detile/blit from a dirty `memexport` buffer into a cached BC1-BC5 or
/// 32-bit `TEXTURE2D`, or returns `None` when the existing CPU path must be used.
fn raw_export_tex_plan(
    tile_mode: u32,
    compat_tile_mode: u32,
    dxgi_fmt: u32,
    width: u32,
    height: u32,
    pitch_texels: u32,
) -> Option<ExportTexPlan> {
    if !(tile_mode == 0 || tile_mode == 8) || width == 0 || height == 0 || width > 8192 || height > 8192 {
        return None;
    }
    let tiled = match compat_tile_mode {
        4 => true,
        0 | 2 => false,
        _ => return None,
    };
    let (block_dim, log2_bpe, temp_fmt) = match dxgi_fmt {
        71 | 72 | 80 | 81 => (4u32, 3u32, 17u32), // BC1, BC4 through R32G32_UINT
        74 | 75 | 77 | 78 | 83 | 84 => (4, 4, 3), // BC2, BC3, BC5 through R32G32B32A32_UINT
        // A copy needs the same typeless group on both sides.
        28 | 29 => (1, 2, 27), // R8G8B8A8
        87 | 91 => (1, 2, 90), // B8G8R8A8
        88 | 93 => (1, 2, 92), // B8G8R8X8
        41..=43 => (1, 2, 39), // R32
        _ => return None,
    };
    let (bw, bh, bpe) = (width.div_ceil(block_dim), height.div_ceil(block_dim), 1usize << log2_bpe);
    let pitch_blocks = if pitch_texels >= width { pitch_texels.div_ceil(block_dim) } else { bw };
    let (copy_mode, src_pitch, need_bytes) = if tiled {
        let aligned_pitch = (pitch_blocks as usize).checked_add(31)? & !31usize;
        let aligned_h = (bh as usize).checked_add(31)? & !31usize;
        (4u32, u32::try_from(aligned_pitch).ok()?, aligned_pitch.checked_mul(aligned_h)?.checked_mul(bpe)?)
    } else {
        let elems = (bh as usize - 1).checked_mul(pitch_blocks as usize)?.checked_add(bw as usize)?;
        (0u32, pitch_blocks, elems.checked_mul(bpe)?)
    };
    (need_bytes > 0 && need_bytes <= gpu_uav_blit::MAX_BYTES as usize)
        .then_some(ExportTexPlan { copy_mode, src_pitch, need_bytes, block_dim, log2_bpe, temp_fmt, bw, bh })
}

#[allow(clippy::too_many_arguments)]
unsafe fn try_raw_gcn_tex_srv_from_export(
    pc_dev: *mut c_void,
    inner: *mut c_void,
    cache: &Mutex<RawTexCache>,
    key: (usize, [u32; 6]),
    span: memexport::ExportSpan,
    plan: ExportTexPlan,
    dxgi_fmt: u32,
    width: u32,
    height: u32,
    eff_endian: u32,
) -> Option<*mut c_void> {
    let len_u32 = u32::try_from(plan.need_bytes).ok()?;
    let net_swap = ce_export_net_swap(span.dword, eff_endian);
    if len_u32 == 0 || span.range_gen == 0 || span.src_buf.is_null() || ((span.src_off | len_u32) & 3) != 0 {
        return None;
    }
    let _src_end = span.src_off.checked_add(len_u32)?;
    let export_src = (span.src_buf as usize, span.src_off, span.range_gen, net_swap);
    let (alloc_w, alloc_h, mip_levels, target_mip) =
        pc_bc_texture_alloc_layout(width, height, plan.block_dim as usize);
    // An entry with a UAV keeps other bytes: its texture is R8G8B8A8 whatever the format is.
    let existing = cache.lock().unwrap().map.get(&key).map(|e| (e.pc_tex, e.pc_srv, e.pc_uav, e.mip_level, e.export_src));
    let (pc_tex, pc_srv, is_new) = match existing {
        Some((t, s, 0, mip, cur)) if mip == target_mip => {
            if cur == export_src {
                return Some(s as *mut c_void);
            }
            (t as *mut c_void, s as *mut c_void, false)
        }
        _ => {
            let tex_desc = D3D11_TEXTURE2D_DESC {
                Width: alloc_w,
                Height: alloc_h,
                MipLevels: mip_levels,
                ArraySize: 1,
                Format: DXGI_FORMAT(dxgi_fmt as i32),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: 0x08, // SRV only, like a texture that the CPU fills
                CPUAccessFlags: 0,
                MiscFlags: 0,
            };
            let create_tex: unsafe extern "system" fn(*mut c_void, *const D3D11_TEXTURE2D_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(pc_slot(pc_dev, 5));
            let create_srv: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(pc_slot(pc_dev, 7));
            let mut nt: *mut c_void = ptr::null_mut();
            if create_tex(pc_dev, &tex_desc, ptr::null(), &mut nt) < 0 || nt.is_null() {
                return None;
            }
            let srv_desc = tex2d_mip_srv_desc(dxgi_fmt, target_mip);
            let mut ns: *mut c_void = ptr::null_mut();
            if create_srv(pc_dev, nt, srv_desc.as_ptr().cast(), &mut ns) < 0 || ns.is_null() {
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(nt, 2));
                rel(nt);
                return None;
            }
            (nt, ns, true)
        }
    };
    let ok = gpu_uav_blit::copy_export_buf_to_tex(
        pc_dev, inner, span.src_buf, span.src_off, len_u32, pc_tex, target_mip,
        plan.bw, plan.bh, plan.copy_mode | (net_swap << 3), plan.src_pitch, plan.temp_fmt,
    );
    if !ok {
        if is_new {
            for obj in [pc_srv, pc_tex] {
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(obj, 2));
                rel(obj);
            }
        }
        return None;
    }
    if is_new {
        register_pc_srv(pc_srv);
        let (replaced, evicted) = {
            let mut g = cache.lock().unwrap();
            let replaced = g.map.insert(key, CachedRawTex {
                pc_tex: pc_tex as usize, pc_srv: pc_srv as usize, pc_uav: 0,
                mip_level: target_mip, hash: 0, uav_gen: u64::MAX, gpu_uav_gen: 0,
                export_src, watch_token: None, clean_hits: 0,
            });
            if replaced.is_none() { g.order.push_back(key); }
            let evicted = (g.order.len() > 1024).then(|| g.order.pop_front().and_then(|k| g.map.remove(&k))).flatten();
            (replaced, evicted)
        };
        for old in [replaced, evicted].into_iter().flatten() {
            release_cached_raw_tex(old);
        }
    } else if let Some(e) = cache.lock().unwrap().map.get_mut(&key) {
        if e.pc_tex == pc_tex as usize {
            e.hash = 0;
            e.uav_gen = u64::MAX;
            e.gpu_uav_gen = 0;
            e.export_src = export_src;
            e.watch_token = None;
            e.clean_hits = 0;
        }
    }
    Some(pc_srv)
}

/// Decodes a raw 32-byte GCN `SQ_IMG_RSRC` (`T#`) 2D texture descriptor from CE RAM into
/// a cached PC `ID3D11Texture2D` + `ID3D11ShaderResourceView`, refreshing mip 0 when guest
/// memory changes (e.g., dynamically rasterized font atlases or streamed UI textures).
unsafe fn get_or_create_raw_gcn_srv(
    this: *mut c_void,
    inner: *mut c_void,
    words: [u32; 8],
) -> *mut c_void {
    static CACHE: OnceLock<Mutex<RawTexCache>> = OnceLock::new();

    let log_drop = |reason: &str, va: usize, w: u32, h: u32, img_type: u32, df: u32, nf: u32, tile: u32, ct: u32| {
        if d3d11_diag_enabled() {
            static DROP_N: AtomicU32 = AtomicU32::new(0);
            if DROP_N.fetch_add(1, Ordering::Relaxed) < 24 {
                crate::xlog_info!(
                    "d3d11x: DIAG CE raw T# DROP reason={reason} type={img_type} va={va:#x} {w}x{h} df={df} nf={nf} tile={tile} compat={ct}"
                );
            }
        }
    };
    let img_type = (words[3] >> 28) & 0xF;
    let va = (((words[0] as u64) | (((words[1] & 0xFF) as u64) << 32)) << 8) as usize;
    let data_fmt = (words[1] >> 20) & 0x3F;
    let num_fmt = (words[1] >> 26) & 0xF;
    let gcn_endian = (words[1] >> 30) & 3;
    let width = (words[2] & 0x3FFF) + 1;
    let height = if img_type == 8 { 1 } else { ((words[2] >> 14) & 0x3FFF) + 1 };
    let tile_mode = (words[3] >> 20) & 0x1F;
    let compat_tile_mode = (words[7] >> 17) & 7;
    if img_type != 9 && img_type != 8 {
        if img_type != 0 {
            log_drop("img_type", va, width, height, img_type, data_fmt, num_fmt, tile_mode, compat_tile_mode);
        }
        return ptr::null_mut();
    }
    let dst_sel = (
        words[3] & 7,
        (words[3] >> 3) & 7,
        (words[3] >> 6) & 7,
        (words[3] >> 9) & 7,
    );
    let pitch_texels = ((words[4] >> 13) & 0x3FFF) + 1;
    // Durango compatibility texture fields in SQ_IMG_RSRC_WORD7:
    //   [19:17]: addressing mode (0=default, 2=2D linear, 3=3D linear, 4=2D 32x32 tiled, 5=3D tiled)
    //   [22:21]: endian swap mode (0=NONE, 1=8IN16, 2=8IN32, 3=16IN32)
    let compat_endian = (words[7] >> 21) & 3;
    let eff_endian = if gcn_endian != 0 { gcn_endian } else { compat_endian };
    if va < 0x10000 || width > 8192 || height > 8192 {
        log_drop("bounds", va, width, height, img_type, data_fmt, num_fmt, tile_mode, compat_tile_mode);
        return ptr::null_mut();
    }
    let packed_422 = gcn_packed_422(data_fmt);
    let pc_fmt = match (packed_422, num_fmt) {
        (None, _) => decode_gcn_img_dxgi_format(data_fmt, num_fmt, dst_sel),
        // Expanded to R8G8B8A8 below.
        (Some(_), 0) => Some(28),
        (Some(_), 9) => Some(29),
        (Some(_), _) => None,
    };
    let Some(dxgi_fmt) = pc_fmt else {
        log_drop("fmt", va, width, height, img_type, data_fmt, num_fmt, tile_mode, compat_tile_mode);
        return ptr::null_mut();
    };
    let Some((log2_bpe, block_dim_u32)) = crate::hle::xg::element(dxgi_fmt) else {
        log_drop("xg_elem", va, width, height, img_type, data_fmt, num_fmt, tile_mode, compat_tile_mode);
        return ptr::null_mut();
    };
    let bpe = 1usize << log2_bpe;
    let block_dim = block_dim_u32 as usize;
    // Texels across one source element. A packed 4:2:2 element is a pair in four bytes,
    // the same size as the expanded texel, so `bpe` holds for both.
    let block_w = if packed_422.is_some() { 2 } else { block_dim };
    let dev_wrapper = (*(this as *const D3D11ContextXObj)).dev_wrapper;
    if dev_wrapper.is_null() {
        return ptr::null_mut();
    }
    let pc_dev = unwrap_pc_device(dev_wrapper);
    if pc_dev.is_null() {
        return ptr::null_mut();
    }

    let tex_desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT(dxgi_fmt as i32),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: 0x8, // D3D11_BIND_SHADER_RESOURCE
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };

    let bw = (width as usize).div_ceil(block_w);
    let bh = (height as usize).div_ceil(block_dim);
    let dst_row_pitch = bw * bpe;
    let is_legacy_tiled_2d = (tile_mode == 8 || tile_mode == 0) && compat_tile_mode == 4;
    let key = (
        pc_dev as usize,
        [words[0], words[1], words[2], words[3], words[4], words[7]],
    );
    let cache = CACHE.get_or_init(|| {
        Mutex::new(RawTexCache {
            map: HashMap::new(),
            order: VecDeque::new(),
        })
    });

    // Fast path: detile/blit textures straight from a dirty memexport buffer on the GPU
    // before `before_cpu_read` stalls for a CPU readback.
    if ctx_recorder(this).is_none() && !inner.is_null() && packed_422.is_none() {
        if let Some(plan) = raw_export_tex_plan(tile_mode, compat_tile_mode, dxgi_fmt, width, height, pitch_texels) {
            // Once the export has landed, a resident UAV of this address is used first below. Do the
            // same here, or the texture would change between the two.
            let resident = plan.block_dim == 1
                && has_gpu_resident_uav(pc_dev as usize, va, bh.saturating_mul(dst_row_pitch));
            if !resident
                && !has_pending_gpu_resident_uav(pc_dev as usize, va, plan.need_bytes)
                && with_ce_uav_shadow(va, plan.need_bytes, |_| ()).is_none()
            {
                // `find_gpu_span` compares all bytes of a compute output that has landed. A watch
                // saves that for one that many draws use.
                let made = cache.lock().unwrap().map.get(&key).filter(|e| e.export_src.2 != 0)
                    .map(|e| (e.pc_srv, e.export_src, e.clean_hits));
                let landed = made.filter(|m| memexport::output_current(this, va, plan.need_bytes, m.1));
                if let Some((srv, src, _)) = landed {
                    // Asked after `output_current`: what lands in between ends the watch.
                    if cache.lock().unwrap().map.get(&key).filter(|e| e.export_src == src)
                        .and_then(|e| e.watch_token.as_ref()).is_some_and(|t| tex_watch::is_clean(t, guest_bytes_hash))
                    {
                        return srv as *mut c_void;
                    }
                }
                // Armed before the comparison, so no write can fall between the two.
                let token = landed
                    .filter(|m| m.2 >= 8 && m.2.is_power_of_two())
                    .and_then(|_| tex_watch::arm_range(va, plan.need_bytes, guest_bytes_hash));
                if let Some(span) = memexport::find_gpu_span(this, va, plan.need_bytes, true) {
                    if let Some(srv) = try_raw_gcn_tex_srv_from_export(
                        pc_dev, inner, cache, key, span, plan, dxgi_fmt, width, height, eff_endian,
                    ) {
                        if let Some((_, src, hits)) = landed {
                            if let Some(e) = cache.lock().unwrap().map.get_mut(&key).filter(|e| e.export_src == src) {
                                e.watch_token = token;
                                e.clean_hits = hits.saturating_add(1);
                            }
                        }
                        return srv;
                    }
                }
            }
        }
    }

    // Bound of the source in any layout: rows and pitch rounded up to a macro tile.
    let src_span = bh.next_multiple_of(32)
        * (pitch_texels.max(width) as usize).div_ceil(block_w).next_multiple_of(32)
        * bpe;
    memexport::before_cpu_read(va, src_span);
    // Fast path: if a persistent GPU-resident CS UAV covers this linear 32bpp texture,
    // copy directly GPU-to-GPU via compute shader with zero CPU staging readback or upload.
    if let Some(res_uav) = lookup_gpu_resident_uav(pc_dev as usize, va, bh.saturating_mul(dst_row_pitch)) {
        if let Some((copy_mode, src_pitch)) = raw_uav_gpu_copy_mode(
            tile_mode,
            is_legacy_tiled_2d,
            eff_endian,
            dxgi_fmt,
            width,
            height,
            pitch_texels,
            res_uav.stride,
            res_uav.byte_len,
        )
        .filter(|_| packed_422.is_none())
        {
            if ctx_recorder(this).is_none() && !inner.is_null() {
                let existing = {
                    let g = cache.lock().unwrap();
                    g.map.get(&key).map(|e| (e.pc_tex, e.pc_srv, e.pc_uav, e.gpu_uav_gen))
                };
                let (pc_tex, pc_srv, pc_uav, last_gen, replaced) = match existing {
                    Some((t, s, u, gen)) if u != 0 => (t as *mut c_void, s as *mut c_void, u as *mut c_void, gen, None),
                    old => {
                        let rw_desc = D3D11_TEXTURE2D_DESC {
                            Width: width,
                            Height: height,
                            MipLevels: 1,
                            ArraySize: 1,
                            // R8G8B8A8_UNORM (swizzled in copy CS; supports UAV), or R16_UNORM as it is
                            Format: DXGI_FORMAT(if dxgi_fmt == 56 { 56 } else { 28 }),
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Usage: D3D11_USAGE_DEFAULT,
                            BindFlags: 0x08 | 0x80, // SRV | UAV
                            CPUAccessFlags: 0,
                            MiscFlags: 0,
                        };
                        let create_tex: unsafe extern "system" fn(
                            *mut c_void, *const D3D11_TEXTURE2D_DESC, *const c_void, *mut *mut c_void,
                        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 5));
                        let mut nt: *mut c_void = ptr::null_mut();
                        if create_tex(pc_dev, &rw_desc, ptr::null(), &mut nt) >= 0 && !nt.is_null() {
                            let create_srv: unsafe extern "system" fn(
                                *mut c_void, *mut c_void, *const c_void, *mut *mut c_void,
                            ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 7));
                            let create_uav: unsafe extern "system" fn(
                                *mut c_void, *mut c_void, *const c_void, *mut *mut c_void,
                            ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 8));
                            let mut ns: *mut c_void = ptr::null_mut();
                            let mut nu: *mut c_void = ptr::null_mut();
                            if create_srv(pc_dev, nt, ptr::null(), &mut ns) >= 0 && !ns.is_null()
                                && create_uav(pc_dev, nt, ptr::null(), &mut nu) >= 0 && !nu.is_null()
                            {
                                register_pc_srv(ns);
                                (nt, ns, nu, u64::MAX, old)
                            } else {
                                let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                                    std::mem::transmute(pc_slot(nt, 2));
                                if !ns.is_null() { rel(ns); }
                                if !nu.is_null() { rel(nu); }
                                rel(nt);
                                (ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), u64::MAX, None)
                            }
                        } else {
                            (ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), u64::MAX, None)
                        }
                    }
                };
                if !pc_srv.is_null() && !pc_uav.is_null() {
                    let ok = if last_gen != res_uav.write_gen {
                        gpu_uav_blit::copy_buf_to_tex(
                            pc_dev,
                            inner,
                            res_uav.pc_srv as *mut c_void,
                            pc_uav,
                            width,
                            height,
                            copy_mode,
                            src_pitch,
                        )
                    } else {
                        true
                    };
                    if ok {
                        let mut evicted = None;
                        {
                            let mut g = cache.lock().unwrap();
                            if last_gen == u64::MAX {
                                g.map.insert(
                                    key,
                                    CachedRawTex {
                                        pc_tex: pc_tex as usize,
                                        pc_srv: pc_srv as usize,
                                        pc_uav: pc_uav as usize,
                                        mip_level: 0,
                                        hash: 0,
                                        uav_gen: 0,
                                        gpu_uav_gen: res_uav.write_gen,
                                        export_src: (0, 0, 0, 0),
                                        watch_token: None,
                                        clean_hits: 0,
                                    },
                                );
                                if !g.order.contains(&key) {
                                    g.order.push_back(key);
                                }
                                if g.order.len() > 1024 {
                                    evicted = g.order.pop_front().and_then(|old_k| g.map.remove(&old_k));
                                }
                            } else if let Some(e) = g.map.get_mut(&key) {
                                e.gpu_uav_gen = res_uav.write_gen;
                            }
                        }
                        if let Some((ot, os, _, _)) = replaced {
                            retire_cached_pc_srv(os as *mut c_void);
                            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                                std::mem::transmute(pc_slot(ot as *mut c_void, 2));
                            rel(ot as *mut c_void);
                        }
                        if let Some(old) = evicted {
                            release_cached_raw_tex(old);
                        }
                        let write_gen = res_uav.write_gen;
                        res_uav.release();
                        static GPU_COPY_N: AtomicU32 = AtomicU32::new(0);
                        if GPU_COPY_N.fetch_add(1, Ordering::Relaxed) < 6 {
                            crate::xlog_info!(
                                "d3d11x: CE GPU-to-GPU UAV->T# va={va:#x} {width}x{height} dxgi={dxgi_fmt} mode={copy_mode} gen={write_gen}"
                            );
                        }
                        return pc_srv;
                    }
                    if last_gen == u64::MAX {
                        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                            std::mem::transmute(pc_slot(pc_tex, 2));
                        rel(pc_uav);
                        rel(pc_srv);
                        rel(pc_tex);
                    }
                }
            }
        }
        res_uav.release();
        // Incompatible T# layout for GPU-to-GPU copy: lazily sync into CPU shadow if stale.
        lazy_readback_gpu_resident_uav(pc_dev as usize, inner, va, bh.saturating_mul(dst_row_pitch));
    }

    let cur_uav_gen = memexport::generation(va, src_span);
    let fast_need_bytes = if is_legacy_tiled_2d {
        let pe = if pitch_texels >= width { (pitch_texels as usize).div_ceil(block_w) } else { bw };
        pe.next_multiple_of(32) * bh.next_multiple_of(32) * bpe
    } else if tile_mode == 8 || tile_mode == 0 {
        let pe = if pitch_texels >= width { (pitch_texels as usize).div_ceil(block_w) } else { bw };
        if bh > 0 { (bh - 1) * (pe * bpe) + dst_row_pitch } else { 0 }
    } else {
        0
    };
    // A texture made from an export on the GPU stays right when the export lands, as long as
    // guest memory keeps the same bytes.
    if fast_need_bytes > 0 && with_ce_uav_shadow(va, fast_need_bytes, |_| ()).is_none() {
        let made = cache.lock().unwrap().map.get(&key).filter(|e| e.export_src.2 != 0).map(|e| {
            let watched = e.watch_token.as_ref().is_some_and(|t| tex_watch::is_clean(t, guest_bytes_hash));
            (e.pc_srv, e.export_src, e.clean_hits, watched)
        });
        if let Some((srv, export_src, hits, watched)) =
            made.filter(|m| memexport::export_current(this, va, fast_need_bytes, m.1))
        {
            if watched {
                return srv as *mut c_void;
            }
            // Armed before the comparison, so no write can fall between the two.
            let token = (hits == 0 || hits.is_power_of_two())
                .then(|| tex_watch::arm_range(va, fast_need_bytes, guest_bytes_hash))
                .flatten();
            // Without a watch each bind compares all bytes. One upload is cheaper than many of these.
            if (token.is_some() || hits < 4) && memexport::export_landed(this, va, fast_need_bytes, export_src) {
                let mut g = cache.lock().unwrap();
                if let Some(e) = g.map.get_mut(&key).filter(|e| e.export_src == export_src) {
                    e.watch_token = token;
                    e.clean_hits = hits.saturating_add(1);
                }
                return srv as *mut c_void;
            }
        }
    }
    if tex_watch::enabled()
        && fast_need_bytes > 0
        && with_ce_uav_shadow(va, fast_need_bytes, |_| ()).is_none()
    {
        let hit = {
            let g = cache.lock().unwrap();
            g.map.get(&key).and_then(|e| {
                (e.uav_gen == cur_uav_gen
                    && e.gpu_uav_gen == 0
                    && e.watch_token.as_ref().is_some_and(|t| tex_watch::is_clean(t, guest_bytes_hash)))
                    .then_some(e.pc_srv as *mut c_void)
            })
        };
        if let Some(srv) = hit {
            return srv;
        }
    }

    // Fast-path source validation and hash before copying/detiling so unchanged cached
    // textures avoid per-draw allocations and detiling work.
    let (raw_src_len, raw_hash) = if is_legacy_tiled_2d {
        let pitch_elems = if pitch_texels >= width {
            (pitch_texels as usize).div_ceil(block_w)
        } else {
            bw
        };
        let aligned_pitch = pitch_elems.next_multiple_of(32);
        let aligned_bh = bh.next_multiple_of(32);
        let need_bytes = aligned_pitch * aligned_bh * bpe;
        if need_bytes == 0 {
            return ptr::null_mut();
        }
        let h = with_ce_uav_shadow(va, need_bytes, guest_bytes_hash).or_else(|| {
            (readable_cpu_prefix(va as *const c_void, need_bytes) >= need_bytes)
                .then(|| guest_bytes_hash(std::slice::from_raw_parts(va as *const u8, need_bytes)))
        });
        let Some(h) = h else {
            log_drop("unreadable_legacy", va, width, height, img_type, data_fmt, num_fmt, tile_mode, compat_tile_mode);
            return ptr::null_mut();
        };
        (need_bytes, h)
    } else if tile_mode == 8 || tile_mode == 0 {
        let pitch_elems = if pitch_texels >= width {
            (pitch_texels as usize).div_ceil(block_w)
        } else {
            bw
        };
        let src_row_pitch = pitch_elems * bpe;
        let need_bytes = if bh > 0 {
            (bh - 1) * src_row_pitch + dst_row_pitch
        } else {
            0
        };
        if need_bytes == 0 {
            return ptr::null_mut();
        }
        let h = with_ce_uav_shadow(va, need_bytes, guest_bytes_hash).or_else(|| {
            (readable_cpu_prefix(va as *const c_void, need_bytes) >= need_bytes)
                .then(|| guest_bytes_hash(std::slice::from_raw_parts(va as *const u8, need_bytes)))
        });
        let Some(h) = h else {
            log_drop("unreadable_lin", va, width, height, img_type, data_fmt, num_fmt, tile_mode, compat_tile_mode);
            return ptr::null_mut();
        };
        (need_bytes, h)
    } else {
        (0usize, 0u64)
    };

    if raw_src_len > 0 {
        let (hit_srv, try_arm) = {
            let mut g = cache.lock().unwrap();
            if let Some(entry) = g.map.get_mut(&key) {
                if entry.hash == raw_hash && entry.uav_gen == cur_uav_gen {
                    entry.watch_token = None;
                    entry.clean_hits = entry.clean_hits.saturating_add(1);
                    let arm = tex_watch::enabled()
                        && entry.gpu_uav_gen == 0
                        && should_arm_watch(entry.clean_hits);
                    (Some(entry.pc_srv as *mut c_void), arm)
                } else {
                    (None, false)
                }
            } else {
                (None, false)
            }
        };
        if let Some(srv) = hit_srv {
            if try_arm && with_ce_uav_shadow(va, raw_src_len, |_| ()).is_none() {
                if let Some(tok) = tex_watch::arm_range(va, raw_src_len, guest_bytes_hash) {
                    let rehash = guest_bytes_hash(std::slice::from_raw_parts(va as *const u8, raw_src_len));
                    if rehash == raw_hash {
                        let mut g = cache.lock().unwrap();
                        if let Some(e) = g.map.get_mut(&key) {
                            if e.hash == raw_hash && e.uav_gen == cur_uav_gen {
                                e.watch_token = Some(tok);
                            }
                        }
                    }
                }
            }
            return srv;
        }
    }

    let mut linear_mip0: Vec<u8> = if is_legacy_tiled_2d {
        let pitch_elems = if pitch_texels >= width {
            (pitch_texels as usize).div_ceil(block_w)
        } else {
            bw
        };
        let aligned_pitch = pitch_elems.next_multiple_of(32);
        with_ce_uav_shadow(va, raw_src_len, |src| {
            detile_legacy_2d_mip0(src, bw, bh, aligned_pitch, log2_bpe)
        })
        .unwrap_or_else(|| {
            let src_slice = std::slice::from_raw_parts(va as *const u8, raw_src_len);
            detile_legacy_2d_mip0(src_slice, bw, bh, aligned_pitch, log2_bpe)
        })
    } else if tile_mode == 8 || tile_mode == 0 {
        let pitch_elems = if pitch_texels >= width {
            (pitch_texels as usize).div_ceil(block_w)
        } else {
            bw
        };
        let src_row_pitch = pitch_elems * bpe;
        let copy_rows = |src: *const u8| {
            let mut out = vec![0u8; bh * dst_row_pitch];
            for row in 0..bh {
                ptr::copy_nonoverlapping(
                    src.add(row * src_row_pitch),
                    out.as_mut_ptr().add(row * dst_row_pitch),
                    dst_row_pitch,
                );
            }
            out
        };
        with_ce_uav_shadow(va, raw_src_len, |src| copy_rows(src.as_ptr()))
            .unwrap_or_else(|| copy_rows(va as *const u8))
    } else if packed_422.is_some() {
        log_drop("tiled_422", va, width, height, img_type, data_fmt, num_fmt, tile_mode, compat_tile_mode);
        return ptr::null_mut();
    } else if let Some((mut bufs, _)) = build_detiled_subresources(&tex_desc, tile_mode, va as *const c_void) {
        if bufs.is_empty() {
            log_drop("detile_empty", va, width, height, img_type, data_fmt, num_fmt, tile_mode, compat_tile_mode);
            return ptr::null_mut();
        }
        bufs.swap_remove(0)
    } else {
        log_drop("detile_fail", va, width, height, img_type, data_fmt, num_fmt, tile_mode, compat_tile_mode);
        return ptr::null_mut();
    };

    if eff_endian != 0 {
        apply_gcn_endian_swap(&mut linear_mip0, eff_endian);
    }
    let mut dst_row_pitch = dst_row_pitch;
    if let Some(order) = packed_422 {
        linear_mip0 = expand_packed_422(&linear_mip0, width as usize, height as usize, order, dst_sel);
        dst_row_pitch = width as usize * bpe;
    }

    let hash = if raw_src_len > 0 { raw_hash } else { guest_bytes_hash(&linear_mip0) };

    // The GPU copy above makes its texture in another format, so these bytes don't fit into it.
    if ctx_recorder(this).is_none() && !inner.is_null() {
        let mut g = cache.lock().unwrap();
        if g.map.get(&key).is_some_and(|e| e.pc_uav != 0) {
            let copied = g.map.remove(&key);
            g.order.retain(|k| *k != key);
            drop(g);
            if let Some(old) = copied { release_cached_raw_tex(old); }
        }
    }

    {
        let mut g = cache.lock().unwrap();
        if let Some(entry) = g.map.get_mut(&key) {
            let pc_tex = entry.pc_tex as *mut c_void;
            let pc_srv = entry.pc_srv as *mut c_void;
            let mip_level = entry.mip_level;
            let changed = entry.hash != hash || entry.uav_gen != cur_uav_gen;
            if changed && ctx_recorder(this).is_none() && !inner.is_null() {
                entry.hash = hash;
                entry.uav_gen = cur_uav_gen;
                entry.export_src = (0, 0, 0, 0);
                entry.watch_token = None;
                entry.clean_hits = 0;
                drop(g);
                let update: unsafe extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    u32,
                    *const c_void,
                    *const c_void,
                    u32,
                    u32,
                ) = std::mem::transmute(pc_slot(inner, 48));
                update(
                    inner,
                    pc_tex,
                    mip_level,
                    ptr::null(),
                    linear_mip0.as_ptr().cast(),
                    dst_row_pitch as u32,
                    linear_mip0.len() as u32,
                );
                return pc_srv;
            }
            return pc_srv;
        }
    }

    let (alloc_w, alloc_h, mip_levels, target_mip) =
        pc_bc_texture_alloc_layout(width, height, block_dim);
    let create_desc = D3D11_TEXTURE2D_DESC {
        Width: alloc_w,
        Height: alloc_h,
        MipLevels: mip_levels,
        ..tex_desc
    };
    let init = D3D11_SUBRESOURCE_DATA {
        pSysMem: linear_mip0.as_ptr().cast(),
        SysMemPitch: dst_row_pitch as u32,
        SysMemSlicePitch: linear_mip0.len() as u32,
    };
    let create_tex: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11_TEXTURE2D_DESC,
        *const D3D11_SUBRESOURCE_DATA,
        *mut *mut c_void,
    ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 5));
    let mut pc_tex: *mut c_void = ptr::null_mut();
    let hr_t = if target_mip == 0 {
        create_tex(pc_dev, &create_desc, &init, &mut pc_tex)
    } else if ctx_recorder(this).is_none() && !inner.is_null() {
        let hr = create_tex(pc_dev, &create_desc, ptr::null(), &mut pc_tex);
        if hr >= 0 && !pc_tex.is_null() {
            let update: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                u32,
                *const c_void,
                *const c_void,
                u32,
                u32,
            ) = std::mem::transmute(pc_slot(inner, 48));
            update(
                inner,
                pc_tex,
                target_mip,
                ptr::null(),
                linear_mip0.as_ptr().cast(),
                dst_row_pitch as u32,
                linear_mip0.len() as u32,
            );
        }
        hr
    } else {
        let mut dummy_mips: Vec<Vec<u8>> = Vec::with_capacity(target_mip as usize);
        let mut inits: Vec<D3D11_SUBRESOURCE_DATA> = Vec::with_capacity(mip_levels as usize);
        for m in 0..target_mip {
            let mw = (alloc_w >> m).max(1) as usize;
            let mh = (alloc_h >> m).max(1) as usize;
            let mpitch = mw.div_ceil(block_dim) * bpe;
            let msize = mh.div_ceil(block_dim) * mpitch;
            dummy_mips.push(vec![0u8; msize]);
        }
        for (m, buf) in dummy_mips.iter().enumerate() {
            let mw = (alloc_w >> m).max(1) as usize;
            let mpitch = mw.div_ceil(block_dim) * bpe;
            inits.push(D3D11_SUBRESOURCE_DATA {
                pSysMem: buf.as_ptr().cast(),
                SysMemPitch: mpitch as u32,
                SysMemSlicePitch: buf.len() as u32,
            });
        }
        inits.push(init);
        create_tex(pc_dev, &create_desc, inits.as_ptr(), &mut pc_tex)
    };
    if hr_t < 0 || pc_tex.is_null() {
        log_drop("create_tex", va, width, height, img_type, data_fmt, num_fmt, tile_mode, compat_tile_mode);
        return ptr::null_mut();
    }
    let create_srv: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        *mut *mut c_void,
    ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 7));
    let mut pc_srv: *mut c_void = ptr::null_mut();
    let srv_desc_buf = tex2d_mip_srv_desc(dxgi_fmt, target_mip);
    let srv_desc_ptr = if target_mip == 0 {
        ptr::null()
    } else {
        srv_desc_buf.as_ptr().cast()
    };
    let hr_s = create_srv(pc_dev, pc_tex, srv_desc_ptr, &mut pc_srv);
    if hr_s < 0 || pc_srv.is_null() {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(pc_slot(pc_tex, 2));
        rel(pc_tex);
        return ptr::null_mut();
    }
    register_pc_srv(pc_srv);

    let evicted = {
        let mut g = cache.lock().unwrap();
        g.map.insert(
            key,
            CachedRawTex {
                pc_tex: pc_tex as usize,
                pc_srv: pc_srv as usize,
                pc_uav: 0,
                mip_level: target_mip,
                hash,
                uav_gen: cur_uav_gen,
                gpu_uav_gen: 0,
                export_src: (0, 0, 0, 0),
                watch_token: None,
                clean_hits: 0,
            },
        );
        g.order.push_back(key);
        if g.order.len() > 1024 {
            g.order.pop_front().and_then(|old_k| g.map.remove(&old_k))
        } else {
            None
        }
    };
    if let Some(old) = evicted {
        release_cached_raw_tex(old);
    }

    static RAW_TEX_N: AtomicU32 = AtomicU32::new(0);
    if RAW_TEX_N.fetch_add(1, Ordering::Relaxed) < 12 {
        crate::xlog_info!(
            "d3d11x: CE raw GCN T# va={va:#x} {width}x{height} dxgi={dxgi_fmt} tile={tile_mode} compat_tile={compat_tile_mode} pitch={pitch_texels} endian={eff_endian} -> pc_srv={pc_srv:p}"
        );
    }
    pc_srv
}

/// Maps GCN `SQ_BUF_RSRC_WORD3` `(BUF_DATA_FORMAT, BUF_NUM_FORMAT)` to a typed `DXGI_FORMAT`.
fn decode_gcn_buf_dxgi_format(data_fmt: u32, num_fmt: u32) -> Option<u32> {
    match (data_fmt, num_fmt) {
        (1, 0) => Some(61),  // R8_UNORM
        (1, 1) => Some(63),  // R8_SNORM
        (1, 4) => Some(62),  // R8_UINT
        (1, 5) => Some(64),  // R8_SINT
        (2, 0) => Some(56),  // R16_UNORM
        (2, 1) => Some(58),  // R16_SNORM
        (2, 4) => Some(57),  // R16_UINT
        (2, 5) => Some(59),  // R16_SINT
        (2, 7) => Some(54),  // R16_FLOAT
        (3, 0) => Some(49),  // R8G8_UNORM
        (3, 1) => Some(51),  // R8G8_SNORM
        (3, 4) => Some(50),  // R8G8_UINT
        (3, 5) => Some(52),  // R8G8_SINT
        (4, 4) => Some(42),  // R32_UINT
        (4, 5) => Some(43),  // R32_SINT
        (4, 7) => Some(41),  // R32_FLOAT
        (5, 0) => Some(35),  // R16G16_UNORM
        (5, 1) => Some(37),  // R16G16_SNORM
        (5, 4) => Some(36),  // R16G16_UINT
        (5, 5) => Some(38),  // R16G16_SINT
        (5, 7) => Some(34),  // R16G16_FLOAT
        (10, 0) => Some(28), // R8G8B8A8_UNORM
        (10, 1) => Some(31), // R8G8B8A8_SNORM
        (10, 4) => Some(30), // R8G8B8A8_UINT
        (10, 5) => Some(32), // R8G8B8A8_SINT
        (11, 4) => Some(17), // R32G32_UINT
        (11, 5) => Some(18), // R32G32_SINT
        (11, 7) => Some(16), // R32G32_FLOAT
        (12, 0) => Some(11), // R16G16B16A16_UNORM
        (12, 1) => Some(13), // R16G16B16A16_SNORM
        (12, 4) => Some(12), // R16G16B16A16_UINT
        (12, 5) => Some(14), // R16G16B16A16_SINT
        (12, 7) => Some(10), // R16G16B16A16_FLOAT
        (13, 4) => Some(7),  // R32G32B32_UINT
        (13, 5) => Some(8),  // R32G32B32_SINT
        (13, 7) => Some(6),  // R32G32B32_FLOAT
        (14, 4) => Some(3),  // R32G32B32A32_UINT
        (14, 5) => Some(4),  // R32G32B32A32_SINT
        (14, 7) => Some(2),  // R32G32B32A32_FLOAT
        _ => None,
    }
}

struct CachedRawBuf {
    pc_buf: usize,
    pc_srv: usize,
    byte_width: u32,
    hash: u64,
    uav_gen: u64,
    export_src: (usize, u32, u64, u32),
    watch_token: Option<tex_watch::WatchToken>,
    clean_hits: u32,
}

#[derive(Default)]
struct RawBufCache {
    map: HashMap<(usize, [u32; 4]), CachedRawBuf>,
    order: VecDeque<(usize, [u32; 4])>,
}

fn has_pending_gpu_resident_uav(pc_dev: usize, va: usize, len: usize) -> bool {
    if !HAS_GPU_RESIDENT_UAVS.load(Ordering::Acquire) || len == 0 {
        return false;
    }
    let Some(end) = va.checked_add(len) else {
        return true;
    };
    gpu_resident_uav_store().lock().unwrap().entries.iter().any(|e| {
        e.pc_dev == pc_dev
            && e.readback_gen < e.write_gen
            && va < e.va.saturating_add(e.byte_len)
            && end > e.va
    })
}

unsafe fn try_raw_gcn_buf_srv_from_export(
    pc_dev: *mut c_void,
    inner: *mut c_void,
    cache: &Mutex<RawBufCache>,
    key: (usize, [u32; 4]),
    span: memexport::ExportSpan,
    num_elems: u32,
    upload_len: usize,
    elem_stride: u32,
    is_structured: bool,
    dxgi_fmt: u32,
    endian_swap: u32,
) -> Option<*mut c_void> {
    let len_u32 = u32::try_from(upload_len).ok()?;
    let net_swap = ce_export_net_swap(span.dword, endian_swap);
    let src_end = span.src_off.checked_add(len_u32)?;
    if len_u32 == 0
        || span.range_gen == 0
        || ((span.dword || net_swap != 0) && (len_u32 | span.src_off) & 3 != 0)
    {
        return None;
    }
    let export_src = (span.src_buf as usize, span.src_off, span.range_gen, net_swap);
    let existing = cache.lock().unwrap().map.get(&key).map(|e| {
        (e.pc_buf as *mut c_void, e.pc_srv as *mut c_void, e.byte_width, e.export_src)
    });
    let (pc_buf, pc_srv, is_new) = if let Some((b, s, bw, cur)) = existing {
        if bw != len_u32 {
            return None;
        }
        if cur == export_src {
            return Some(s);
        }
        (b, s, false)
    } else {
        let bd = D3D11_BUFFER_DESC {
            ByteWidth: len_u32,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: 0x8, // D3D11_BIND_SHADER_RESOURCE
            CPUAccessFlags: 0,
            MiscFlags: if is_structured { 0x40 } else { 0 },
            StructureByteStride: if is_structured { elem_stride } else { 0 },
        };
        let create_buf: unsafe extern "system" fn(
            *mut c_void,
            *const D3D11_BUFFER_DESC,
            *const D3D11_SUBRESOURCE_DATA,
            *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 3));
        let create_srv: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 7));
        let mut pc_buf: *mut c_void = ptr::null_mut();
        if create_buf(pc_dev, &bd, ptr::null(), &mut pc_buf) < 0 || pc_buf.is_null() {
            return None;
        }
        let srv_desc: [u32; 6] = [dxgi_fmt, 1 /* BUFFER */, 0, num_elems, 0, 0];
        let mut pc_srv: *mut c_void = ptr::null_mut();
        if create_srv(pc_dev, pc_buf, srv_desc.as_ptr().cast(), &mut pc_srv) < 0
            || pc_srv.is_null()
        {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(pc_buf, 2));
            rel(pc_buf);
            return None;
        }
        (pc_buf, pc_srv, true)
    };
    let copied = if net_swap == 0 {
        let area = D3D11BoxRaw {
            left: span.src_off,
            top: 0,
            front: 0,
            right: src_end,
            bottom: 1,
            back: 1,
        };
        let copy_sub: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            u32,
            *mut c_void,
            u32,
            *const D3D11BoxRaw,
        ) = std::mem::transmute(pc_slot(inner, 46));
        copy_sub(inner, pc_buf, 0, 0, 0, 0, span.src_buf, 0, &area);
        true
    } else {
        gpu_buf_swap::copy_swapped(
            pc_dev,
            inner,
            span.src_buf,
            span.src_off,
            pc_buf,
            len_u32,
            net_swap,
        )
    };
    if !copied {
        if is_new {
            let rel_s: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(pc_srv, 2));
            let rel_b: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(pc_buf, 2));
            rel_s(pc_srv);
            rel_b(pc_buf);
        }
        return None;
    }
    if is_new {
        register_pc_srv(pc_srv);
        let (replaced, evicted) = {
            let mut g = cache.lock().unwrap();
            let replaced = g.map.insert(
                key,
                CachedRawBuf {
                    pc_buf: pc_buf as usize,
                    pc_srv: pc_srv as usize,
                    byte_width: len_u32,
                    hash: 0,
                    uav_gen: u64::MAX,
                    export_src,
                    watch_token: None,
                    clean_hits: 0,
                },
            );
            if replaced.is_none() {
                g.order.push_back(key);
            }
            let evicted = if g.order.len() > 1024 {
                g.order.pop_front().and_then(|old_k| g.map.remove(&old_k))
            } else {
                None
            };
            (replaced, evicted)
        };
        for old in [replaced, evicted].into_iter().flatten() {
            retire_cached_pc_srv(old.pc_srv as *mut c_void);
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(old.pc_buf as *mut c_void, 2));
            rel(old.pc_buf as *mut c_void);
        }
    } else {
        {
            let mut g = cache.lock().unwrap();
            if let Some(e) = g.map.get_mut(&key) {
                if e.pc_buf == pc_buf as usize {
                    e.hash = 0;
                    e.uav_gen = u64::MAX;
                    e.export_src = export_src;
                    e.watch_token = None;
                    e.clean_hits = 0;
                }
            }
        }
    }
    export_skip::Filling::unknown().done(pc_srv);
    Some(pc_srv)
}

/// Decodes a raw 16-byte GCN `SQ_BUF_RSRC` (`V#`) buffer SRV descriptor from CE RAM into
/// a cached PC `ID3D11Buffer` + `ID3D11ShaderResourceView`, honoring hardware endian-swap bits.
unsafe fn get_or_create_raw_gcn_buf_srv(
    this: *mut c_void,
    inner: *mut c_void,
    words: [u32; 4],
) -> *mut c_void {
    static CACHE: OnceLock<Mutex<RawBufCache>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(RawBufCache::default()));
    get_or_create_raw_gcn_buf_srv_in(this, inner, words, cache)
}

/// The kept view of `[va, va + len)` if a page watch covers all of it and has seen no write.
/// Watched pages are committed and readable, so nobody has to ask for their state. Exports to the
/// range have to be in guest memory already.
fn watched_raw_buf(
    cache: &Mutex<RawBufCache>, key: &(usize, [u32; 4]), va: usize, len: usize,
) -> Option<*mut c_void> {
    if len == 0 || !tex_watch::enabled() || with_ce_uav_shadow(va, len, |_| ()).is_some() { return None; }
    let uav_gen = memexport::generation(va, len) ^ export_skip::fill_again();
    let g = cache.lock().unwrap();
    let e = g.map.get(key)?;
    let clean = |t: &tex_watch::WatchToken| t.fully_watched() && tex_watch::is_clean(t, guest_bytes_hash);
    (e.byte_width as usize == len
        && e.uav_gen == uav_gen
        && e.export_src.2 == 0
        && e.watch_token.as_ref().is_some_and(clean))
        .then_some(e.pc_srv as *mut c_void)
}

unsafe fn get_or_create_raw_gcn_buf_srv_in(
    this: *mut c_void,
    inner: *mut c_void,
    words: [u32; 4],
    cache: &Mutex<RawBufCache>,
) -> *mut c_void {

    let va = (words[0] as usize) | (((words[1] & 0x0FFF) as usize) << 32);
    let endian_swap = (words[1] >> 14) & 3;
    let stride = (words[1] >> 16) & 0x3FFF;
    let num_records = words[2];
    if va < 0x10000 || num_records == 0 {
        return ptr::null_mut();
    }
    let data_fmt = (words[3] >> 15) & 0xF;
    let num_fmt = (words[3] >> 12) & 0x7;
    let typed_dxgi = decode_gcn_buf_dxgi_format(data_fmt, num_fmt);
    let (elem_stride, is_structured, dxgi_fmt) = if stride > 0 {
        if let Some(df) = typed_dxgi {
            let elem_bytes = crate::hle::xg::element(df).map(|(l, _)| 1u32 << l).unwrap_or(stride);
            if elem_bytes == stride {
                (stride, false, df)
            } else {
                (stride, true, 0u32)
            }
        } else {
            (stride, true, 0u32)
        }
    } else if let Some(df) = typed_dxgi {
        let elem_bytes = crate::hle::xg::element(df).map(|(l, _)| 1u32 << l).unwrap_or(4);
        (elem_bytes, false, df)
    } else {
        (4u32, false, 42u32) // fallback R32_UINT
    };
    let byte_len = if stride > 0 {
        (num_records as usize).saturating_mul(stride as usize)
    } else {
        num_records as usize
    };
    let dev_wrapper = (*(this as *const D3D11ContextXObj)).dev_wrapper;
    if dev_wrapper.is_null() {
        return ptr::null_mut();
    }
    let pc_dev = unwrap_pc_device(dev_wrapper);
    if pc_dev.is_null() {
        return ptr::null_mut();
    }
    let key = (pc_dev as usize, words);
    let req_len = byte_len.min(16 * 1024 * 1024);
    lazy_readback_gpu_resident_uav(pc_dev as usize, inner, va, req_len);
    let gpu_elems = (req_len / (elem_stride.max(1) as usize)) as u32;
    let gpu_len = (gpu_elems as usize) * (elem_stride.max(1) as usize);
    if ctx_recorder(this).is_none()
        && !inner.is_null()
        && gpu_elems != 0
        && gpu_len != 0
        && !has_pending_gpu_resident_uav(pc_dev as usize, va, gpu_len)
        && with_ce_uav_shadow(va, gpu_len, |_| ()).is_none()
    {
        if let Some(span) = memexport::find_gpu_span(this, va, gpu_len, false) {
            if let Some(pc_srv) = try_raw_gcn_buf_srv_from_export(
                pc_dev,
                inner,
                cache,
                key,
                span,
                gpu_elems,
                gpu_len,
                elem_stride,
                is_structured,
                dxgi_fmt,
                endian_swap,
            ) {
                return pc_srv;
            }
        }
    }
    memexport::before_cpu_read(va, req_len);
    if let Some(pc_srv) = watched_raw_buf(cache, &key, va, gpu_len) {
        return pc_srv;
    }
    let avail = readable_cpu_prefix(va as *const c_void, req_len);
    let shadow_len = with_ce_uav_shadow(va, req_len, |s| s.len()).unwrap_or(0);
    let eff_len = byte_len.min(avail.max(shadow_len)).min(16 * 1024 * 1024);
    let num_elems = (eff_len / (elem_stride.max(1) as usize)) as u32;
    let upload_len = (num_elems as usize) * (elem_stride.max(1) as usize);
    if num_elems == 0 || upload_len == 0 {
        return ptr::null_mut();
    }
    let shadow_copy = with_ce_uav_shadow(va, upload_len, |s| s.to_vec());
    let cur_uav_gen = memexport::generation(va, upload_len) ^ export_skip::fill_again();
    if tex_watch::enabled() && shadow_copy.is_none() {
        let hit = {
            let g = cache.lock().unwrap();
            g.map.get(&key).and_then(|e| {
                (e.byte_width == upload_len as u32
                    && e.uav_gen == cur_uav_gen
                    && e.export_src.2 == 0
                    && e.watch_token.as_ref().is_some_and(|t| tex_watch::is_clean(t, guest_bytes_hash)))
                    .then_some(e.pc_srv as *mut c_void)
            })
        };
        if let Some(srv) = hit {
            return srv;
        }
    }
    let raw_slice = match shadow_copy.as_deref() {
        Some(s) => s,
        None => std::slice::from_raw_parts(va as *const u8, upload_len),
    };
    let hash = guest_bytes_hash(raw_slice);
    let (stale_entry, try_arm_srv) = {
        let mut g = cache.lock().unwrap();
        if let Some(entry) = g.map.get_mut(&key) {
            if entry.byte_width != upload_len as u32 {
                g.order.retain(|k| k != &key);
                (g.map.remove(&key), None)
            } else {
                let pc_buf = entry.pc_buf as *mut c_void;
                let pc_srv = entry.pc_srv as *mut c_void;
                let changed = entry.hash != hash
                    || entry.uav_gen != cur_uav_gen
                    || entry.export_src.2 != 0;
                if changed && ctx_recorder(this).is_none() && !inner.is_null() {
                    entry.hash = hash;
                    entry.uav_gen = cur_uav_gen;
                    entry.watch_token = None;
                    entry.clean_hits = 0;
                    entry.export_src = (0, 0, 0, 0);
                    drop(g);
                    let filling = export_skip::Filling::new(raw_slice, hash, words);
                    let bytes = filling.bytes(raw_slice);
                    let mut tmp;
                    let src_ptr = if endian_swap != 0 {
                        tmp = bytes.to_vec();
                        apply_gcn_endian_swap(&mut tmp, endian_swap);
                        tmp.as_ptr().cast()
                    } else {
                        bytes.as_ptr().cast()
                    };
                    let update: unsafe extern "system" fn(
                        *mut c_void, *mut c_void, u32, *const c_void, *const c_void, u32, u32,
                    ) = std::mem::transmute(pc_slot(inner, 48));
                    update(inner, pc_buf, 0, ptr::null(), src_ptr, 0, 0);
                    filling.done(pc_srv);
                    return pc_srv;
                }
                let arm = if !changed {
                    entry.watch_token = None;
                    entry.clean_hits = entry.clean_hits.saturating_add(1);
                    tex_watch::enabled() && should_arm_watch(entry.clean_hits)
                } else {
                    false
                };
                (None, Some((pc_srv, arm)))
            }
        } else {
            (None, None)
        }
    };
    if let Some((pc_srv, arm)) = try_arm_srv {
        if arm && shadow_copy.is_none() {
            if let Some(tok) = tex_watch::arm_range(va, upload_len, guest_bytes_hash) {
                let rehash = guest_bytes_hash(std::slice::from_raw_parts(va as *const u8, upload_len));
                if rehash == hash {
                    let mut g = cache.lock().unwrap();
                    if let Some(e) = g.map.get_mut(&key) {
                        if e.hash == hash && e.uav_gen == cur_uav_gen {
                            e.watch_token = Some(tok);
                        }
                    }
                }
            }
        }
        return pc_srv;
    }
    if let Some(old) = stale_entry {
        retire_cached_pc_srv(old.pc_srv as *mut c_void);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(pc_slot(old.pc_buf as *mut c_void, 2));
        rel(old.pc_buf as *mut c_void);
    }
    let filling = export_skip::Filling::new(raw_slice, hash, words);
    let bytes = filling.bytes(raw_slice);
    let mut swapped;
    let init_ptr = if endian_swap != 0 {
        swapped = bytes.to_vec();
        apply_gcn_endian_swap(&mut swapped, endian_swap);
        swapped.as_ptr().cast()
    } else {
        bytes.as_ptr().cast()
    };
    let buf_desc = D3D11_BUFFER_DESC {
        ByteWidth: upload_len as u32,
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: 0x8, // D3D11_BIND_SHADER_RESOURCE
        CPUAccessFlags: 0,
        MiscFlags: if is_structured { 0x40 } else { 0 },
        StructureByteStride: if is_structured { elem_stride } else { 0 },
    };
    let init = D3D11_SUBRESOURCE_DATA {
        pSysMem: init_ptr,
        SysMemPitch: 0,
        SysMemSlicePitch: 0,
    };
    let create_buf: unsafe extern "system" fn(
        *mut c_void, *const D3D11_BUFFER_DESC, *const D3D11_SUBRESOURCE_DATA, *mut *mut c_void,
    ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 3));
    let mut pc_buf: *mut c_void = ptr::null_mut();
    let hr_b = create_buf(pc_dev, &buf_desc, &init, &mut pc_buf);
    if hr_b < 0 || pc_buf.is_null() {
        return ptr::null_mut();
    }
    let srv_desc: [u32; 6] = [dxgi_fmt, 1 /* BUFFER */, 0, num_elems, 0, 0];
    let create_srv: unsafe extern "system" fn(
        *mut c_void, *mut c_void, *const c_void, *mut *mut c_void,
    ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 7));
    let mut pc_srv: *mut c_void = ptr::null_mut();
    let hr_s = create_srv(pc_dev, pc_buf, srv_desc.as_ptr().cast(), &mut pc_srv);
    if hr_s < 0 || pc_srv.is_null() {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(pc_buf, 2));
        rel(pc_buf);
        return ptr::null_mut();
    }
    filling.done(pc_srv);
    register_pc_srv(pc_srv);
    let (replaced, evicted) = {
        let mut g = cache.lock().unwrap();
        let replaced = g.map.insert(
            key,
            CachedRawBuf {
                pc_buf: pc_buf as usize,
                pc_srv: pc_srv as usize,
                byte_width: upload_len as u32,
                hash,
                uav_gen: cur_uav_gen,
                watch_token: None,
                clean_hits: 0,
                export_src: (0, 0, 0, 0),
            },
        );
        if replaced.is_none() {
            g.order.push_back(key);
        }
        let evicted = if g.order.len() > 1024 {
            g.order.pop_front().and_then(|old_k| g.map.remove(&old_k))
        } else {
            None
        };
        (replaced, evicted)
    };
    for old in [replaced, evicted].into_iter().flatten() {
        retire_cached_pc_srv(old.pc_srv as *mut c_void);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(pc_slot(old.pc_buf as *mut c_void, 2));
        rel(old.pc_buf as *mut c_void);
    }
    static RAW_BUF_N: AtomicU32 = AtomicU32::new(0);
    if RAW_BUF_N.fetch_add(1, Ordering::Relaxed) < 12 {
        crate::xlog_info!(
            "d3d11x: CE raw GCN V# va={va:#x} elems={num_elems} stride={elem_stride} dxgi={dxgi_fmt} struct={is_structured} endian={endian_swap} -> pc_srv={pc_srv:p}"
        );
    }
    pc_srv
}

static CE_UAV_READBACK_GEN: AtomicU64 = AtomicU64::new(0);
static HAS_CE_UAV_SHADOWS: AtomicBool = AtomicBool::new(false);
static HAS_GPU_RESIDENT_UAVS: AtomicBool = AtomicBool::new(false);

const CE_INLINE_UAV_MAX_BYTES: usize = 64 * 1024 * 1024;
const CE_UAV_SHADOW_CAP: usize = 4;
const GPU_RESIDENT_UAV_CAP: usize = 6;

/// Returns `(copy_mode, src_pitch_elems)` when a 32bpp or 16bpp raw GCN `T#` (linear or legacy 32x32
/// macro-tiled) can be blitted directly GPU-to-GPU from a persistent structured `uint` UAV buffer.
/// Low 2 bits of `copy_mode`: `0` = `R8G8B8A8_UNORM`, `1` = `B8G8R8A8_UNORM`,
/// `2` = `B8G8R8X8_UNORM` (alpha forced 1.0). Bit 2 (`0x4`): legacy 32x32 macro-tiled 2D layout.
/// With `MODE_16BPP` the low bits are `0` = `B5G6R5_UNORM`, `1` = `R16_UNORM`.
fn raw_uav_gpu_copy_mode(
    tile_mode: u32,
    is_legacy_tiled_2d: bool,
    eff_endian: u32,
    dxgi_fmt: u32,
    width: u32,
    height: u32,
    pitch_texels: u32,
    uav_stride: u32,
    uav_byte_len: usize,
) -> Option<(u32, u32)> {
    if !(tile_mode == 8 || tile_mode == 0)
        || eff_endian != 0
        || uav_stride != 4
        || width == 0
        || height == 0
    {
        return None;
    }
    let swizzle = match dxgi_fmt {
        28 => 0u32,
        87 => 1u32,
        88 => 2u32,
        85 => gpu_uav_blit::MODE_16BPP,
        56 => gpu_uav_blit::MODE_16BPP | 1,
        _ => return None,
    };
    let texel_bytes = if swizzle & gpu_uav_blit::MODE_16BPP != 0 { 2 } else { 4 };
    let pitch = if pitch_texels >= width { pitch_texels } else { width };
    if is_legacy_tiled_2d {
        let aligned_pitch = (pitch as usize).next_multiple_of(32);
        let aligned_h = (height as usize).next_multiple_of(32);
        let need_bytes = aligned_pitch.checked_mul(aligned_h)?.checked_mul(texel_bytes)?;
        if need_bytes > uav_byte_len {
            return None;
        }
        Some((swizzle | 4, aligned_pitch as u32))
    } else {
        if pitch != width {
            return None;
        }
        let need_bytes = (width as usize).checked_mul(height as usize)?.checked_mul(texel_bytes)?;
        if need_bytes > uav_byte_len {
            return None;
        }
        Some((swizzle, width))
    }
}

/// 32bpp (`log2_bpe == 2`) legacy 32x32 macro-tiled element index matching `gpu_uav_blit::COPY_CS`.
#[cfg(test)]
fn legacy_tiled_2d_u32_idx(x: u32, y: u32, aligned_pitch: u32) -> u32 {
    let macro_off = ((x >> 5) + (y >> 5) * (aligned_pitch >> 5)) << 9;
    let micro_off = ((x & 7) + ((y & 6) << 2)) << 2;
    let offset = macro_off
        + ((micro_off & !0xf) << 1)
        + (micro_off & 0xf)
        + ((y & 8) << 5)
        + ((y & 1) << 4);
    let byte_off = ((offset & !0x1ff) << 3)
        + ((offset & 0x1c0) << 2)
        + (offset & 0x3f)
        + ((y & 16) << 7)
        + (((((y & 8) >> 2) + (x >> 3)) & 3) << 6);
    byte_off >> 2
}

struct GpuResidentUavEntry {
    pc_dev: usize,
    pc_buf: usize,
    pc_uav: usize,
    pc_srv: usize,
    staging_buf: usize,
    va: usize,
    stride: u32,
    num_records: u32,
    byte_len: usize,
    write_gen: u64,
    readback_gen: u64,
    /// The title owns the buffer (see `placement_uavs`).
    title: bool,
}

struct GpuResidentUavStore {
    entries: VecDeque<GpuResidentUavEntry>,
}

impl GpuResidentUavStore {
    /// Takes out the oldest entry of a kind if there are `cap` of them.
    fn evict(&mut self, title: bool, cap: usize) -> Option<GpuResidentUavEntry> {
        if self.entries.iter().filter(|e| e.title == title).count() < cap { return None; }
        let oldest = self.entries.iter().position(|e| e.title == title)?;
        self.entries.remove(oldest)
    }
}

static GPU_RESIDENT_UAVS: OnceLock<Mutex<GpuResidentUavStore>> = OnceLock::new();

fn gpu_resident_uav_store() -> &'static Mutex<GpuResidentUavStore> {
    GPU_RESIDENT_UAVS.get_or_init(|| Mutex::new(GpuResidentUavStore { entries: VecDeque::new() }))
}

struct GpuResidentUavRef {
    pc_srv: usize,
    stride: u32,
    byte_len: usize,
    write_gen: u64,
}

impl GpuResidentUavRef {
    unsafe fn release(self) {
        if self.pc_srv != 0 {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(self.pc_srv as *mut c_void, 2));
            rel(self.pc_srv as *mut c_void);
        }
    }
}

/// True if any resident UAV entry (including pending readbacks) overlaps `[va, va + len)`.
fn has_overlapping_gpu_resident_uav(pc_dev: usize, va: usize, len: usize) -> bool {
    if !HAS_GPU_RESIDENT_UAVS.load(Ordering::Acquire) || len == 0 { return false; }
    let Some(end) = va.checked_add(len) else { return true; };
    gpu_resident_uav_store().lock().unwrap().entries.iter().any(|e| {
        e.pc_dev == pc_dev && va < e.va.saturating_add(e.byte_len) && end > e.va
    })
}

/// True if `lookup_gpu_resident_uav` finds an entry.
fn has_gpu_resident_uav(pc_dev: usize, va: usize, min_bytes: usize) -> bool {
    HAS_GPU_RESIDENT_UAVS.load(Ordering::Acquire)
        && min_bytes != 0
        && gpu_resident_uav_store().lock().unwrap().entries.iter().any(|e| {
            e.pc_dev == pc_dev && e.va == va && e.byte_len >= min_bytes && e.pc_srv != 0
        })
}

unsafe fn lookup_gpu_resident_uav(pc_dev: usize, va: usize, min_bytes: usize) -> Option<GpuResidentUavRef> {
    if !HAS_GPU_RESIDENT_UAVS.load(Ordering::Acquire) || min_bytes == 0 {
        return None;
    }
    placement_uavs::drop_stale(pc_dev, va);
    let g = gpu_resident_uav_store().lock().unwrap();
    // The newest content counts if several buffers were at this address.
    let fits = |e: &&GpuResidentUavEntry| {
        e.pc_dev == pc_dev && e.va == va && e.byte_len >= min_bytes && e.pc_srv != 0
    };
    {
        if let Some(e) = g.entries.iter().filter(fits).max_by_key(|e| e.write_gen) {
            let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(e.pc_srv as *mut c_void, 1));
            add_ref(e.pc_srv as *mut c_void);
            return Some(GpuResidentUavRef {
                pc_srv: e.pc_srv,
                stride: e.stride,
                byte_len: e.byte_len,
                write_gen: e.write_gen,
            });
        }
    }
    None
}

// The raw texture cache outlives individual buffer allocations. Reusing the
// same guest address must never also reuse its last texture generation.
fn next_resident_uav_gen() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    loop {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        if n != 0 && n != u64::MAX {
            return n;
        }
    }
}

fn bump_gpu_resident_uav_gen(pc_dev: usize, pc_buf: usize, va: usize, stride: u32, num_records: u32) {
    if !HAS_GPU_RESIDENT_UAVS.load(Ordering::Acquire) {
        return;
    }
    let mut g = gpu_resident_uav_store().lock().unwrap();
    mark_resident_uav_written(&mut g, pc_dev, pc_buf, va, stride, num_records);
}

fn mark_resident_uav_written(
    store: &mut GpuResidentUavStore,
    pc_dev: usize,
    pc_buf: usize,
    va: usize,
    stride: u32,
    num_records: u32,
) {
    for e in store.entries.iter_mut().rev() {
        if e.pc_dev == pc_dev
            && e.pc_buf == pc_buf
            && e.va == va
            && e.stride == stride
            && e.num_records == num_records
        {
            e.write_gen = next_resident_uav_gen();
            return;
        }
    }
}

unsafe fn lazy_readback_gpu_resident_uav(pc_dev: usize, inner: *mut c_void, va: usize, min_bytes: usize) {
    if !HAS_GPU_RESIDENT_UAVS.load(Ordering::Acquire) || inner.is_null() || min_bytes == 0 {
        return;
    }
    placement_uavs::drop_stale(pc_dev, va);
    let (gpu_buf, mut staging_buf, byte_len, write_gen) = {
        let g = gpu_resident_uav_store().lock().unwrap();
        let newest = g.entries.iter()
            .filter(|e| e.pc_dev == pc_dev && e.va == va && e.byte_len >= min_bytes)
            .max_by_key(|e| e.write_gen);
        let Some(e) = newest.filter(|e| e.readback_gen < e.write_gen) else {
            return;
        };
        let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(pc_slot(e.pc_buf as *mut c_void, 1));
        add_ref(e.pc_buf as *mut c_void);
        if e.staging_buf != 0 {
            add_ref(e.staging_buf as *mut c_void);
        }
        (e.pc_buf as *mut c_void, e.staging_buf as *mut c_void, e.byte_len, e.write_gen)
    };
    if staging_buf.is_null() {
        let stg_desc = D3D11_BUFFER_DESC {
            ByteWidth: byte_len as u32,
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: 0x20000,
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        let create_buf: unsafe extern "system" fn(
            *mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev as *mut c_void, 3));
        if create_buf(pc_dev as *mut c_void, &stg_desc, ptr::null(), &mut staging_buf) < 0
            || staging_buf.is_null()
        {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(gpu_buf, 2));
            rel(gpu_buf);
            return;
        }
        let mut g = gpu_resident_uav_store().lock().unwrap();
        if let Some(e) = g.entries.iter_mut().rev().find(|e| {
            e.pc_dev == pc_dev
                && e.pc_buf == gpu_buf as usize
                && e.va == va
                && e.byte_len == byte_len
        }) {
            if e.staging_buf == 0 {
                let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(staging_buf, 1));
                add_ref(staging_buf);
                e.staging_buf = staging_buf as usize;
            }
        }
    }
    let box_buf = D3D11BoxRaw { left: 0, top: 0, front: 0, right: byte_len as u32, bottom: 1, back: 1 };
    let copy_sub: unsafe extern "system" fn(
        *mut c_void, *mut c_void, u32, u32, u32, u32, *mut c_void, u32, *const D3D11BoxRaw,
    ) = std::mem::transmute(pc_slot(inner, 46));
    copy_sub(inner, staging_buf, 0, 0, 0, 0, gpu_buf, 0, &box_buf);
    let map_fn: unsafe extern "system" fn(
        *mut c_void, *mut c_void, u32, u32, u32, *mut D3D11_MAPPED_SUBRESOURCE,
    ) -> HRESULT = std::mem::transmute(pc_slot(inner, 14));
    let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 15));
    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    if map_fn(inner, staging_buf, 0, 1, 0, &mut mapped) >= 0 && !mapped.pData.is_null() {
        let src = std::slice::from_raw_parts(mapped.pData as *const u8, byte_len);
        // Lock order: gpu_resident_uav_store -> ce_uav_shadow_store. Verify buffer identity
        // before overwriting the CPU shadow so an evicted allocation never clobbers a new VA.
        let mut g = gpu_resident_uav_store().lock().unwrap();
        if let Some(e) = g.entries.iter_mut().rev().find(|e| {
            e.pc_dev == pc_dev
                && e.pc_buf == gpu_buf as usize
                && e.va == va
                && e.byte_len == byte_len
        }) {
            ce_uav_shadow_store_write(va, src);
            e.readback_gen = e.readback_gen.max(write_gen);
            CE_UAV_READBACK_GEN.fetch_add(1, Ordering::Release);
        }
        drop(g);
        unmap_fn(inner, staging_buf, 0);
    }
    let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(gpu_buf, 2));
    rel(staging_buf);
    rel(gpu_buf);
}

mod gpu_uav_blit {
    use super::*;
    use crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic;
    use windows::Win32::Graphics::Direct3D::D3D11_SRV_DIMENSION_BUFFER;
    use windows::Win32::Graphics::Direct3D11::{
        ID3D11Buffer, ID3D11ComputeShader, ID3D11Device, ID3D11DeviceContext, ID3D11Resource,
        ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11UnorderedAccessView,
        D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS,
        D3D11_BOX, D3D11_BUFFER_DESC as WinBufDesc, D3D11_BUFFER_SRV, D3D11_BUFFER_SRV_0,
        D3D11_BUFFER_SRV_1, D3D11_CPU_ACCESS_WRITE, D3D11_MAP_WRITE_DISCARD,
        D3D11_MAPPED_SUBRESOURCE as WinMapped, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
        D3D11_SHADER_RESOURCE_VIEW_DESC, D3D11_SHADER_RESOURCE_VIEW_DESC_0, D3D11_TEX2D_UAV,
        D3D11_UAV_DIMENSION_TEXTURE2D, D3D11_UNORDERED_ACCESS_VIEW_DESC,
        D3D11_UNORDERED_ACCESS_VIEW_DESC_0, D3D11_USAGE_DYNAMIC,
    };

    pub(super) const MAX_BYTES: u32 = 32 << 20;

    /// Bit of the copy mode: two texels in a dword.
    pub(super) const MODE_16BPP: u32 = 16;

    const COPY_CS: &str = r"
cbuffer Params : register(b0) { uint width; uint height; uint mode; uint src_pitch; };
StructuredBuffer<uint> src : register(t0);
RWTexture2D<unorm float4> dst : register(u0);
uint legacy_tiled_2d_idx(uint x, uint y, uint aligned_pitch, uint log2_bpe) {
    uint macro_off = ((x >> 5u) + (y >> 5u) * (aligned_pitch >> 5u)) << (log2_bpe + 7u);
    uint micro_off = ((x & 7u) + ((y & 6u) << 2u)) << log2_bpe;
    uint offset = macro_off
        + ((micro_off & ~0xfu) << 1u)
        + (micro_off & 0xfu)
        + ((y & 8u) << (3u + log2_bpe))
        + ((y & 1u) << 4u);
    uint byte_off = ((offset & ~0x1ffu) << 3u)
        + ((offset & 0x1c0u) << 2u)
        + (offset & 0x3fu)
        + ((y & 16u) << 7u)
        + (((((y & 8u) >> 2u) + (x >> 3u)) & 3u) << 6u);
    return byte_off >> log2_bpe;
}
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    uint half_texel = (mode >> 4u) & 1u;
    uint idx = ((mode & 4u) != 0u)
        ? legacy_tiled_2d_idx(id.x, id.y, src_pitch, 2u - half_texel)
        : (id.y * src_pitch + id.x);
    uint src_elems = 0u, src_stride = 0u;
    src.GetDimensions(src_elems, src_stride);
    if ((idx >> half_texel) >= src_elems) return;
    uint v = src[idx >> half_texel];
    uint swz = mode & 3u;
    if (half_texel != 0u) {
        v = (v >> ((idx & 1u) * 16u)) & 0xffffu;
        dst[id.xy] = (swz == 0u)
            ? float4(float(v >> 11u) / 31.0, float((v >> 5u) & 63u) / 63.0, float(v & 31u) / 31.0, 1.0)
            : float4(float(v) / 65535.0, 0.0, 0.0, 1.0);
        return;
    }
    float c0 = float(v & 0xffu) * (1.0 / 255.0);
    float c1 = float((v >> 8u) & 0xffu) * (1.0 / 255.0);
    float c2 = float((v >> 16u) & 0xffu) * (1.0 / 255.0);
    float c3 = float((v >> 24u) & 0xffu) * (1.0 / 255.0);
    dst[id.xy] = (swz == 0u) ? float4(c0, c1, c2, c3)
               : (swz == 1u) ? float4(c2, c1, c0, c3)
                             : float4(c2, c1, c0, 1.0);
}";

    /// Copies whole elements as raw dwords, so no format conversion takes part.
    const COPY_EXPORT_CS: &str = r"
cbuffer Params : register(b0) { uint width; uint height; uint mode; uint src_pitch; };
StructuredBuffer<uint> src : register(t0);
#if LOG2_BPE == 2
RWTexture2D<uint> dst : register(u0);
#elif LOG2_BPE == 3
RWTexture2D<uint2> dst : register(u0);
#else
RWTexture2D<uint4> dst : register(u0);
#endif
uint legacy_tiled_2d_elem(uint x, uint y, uint aligned_pitch, uint log2_bpe) {
    uint macro_off = ((x >> 5u) + (y >> 5u) * (aligned_pitch >> 5u)) << (log2_bpe + 7u);
    uint micro_off = ((x & 7u) + ((y & 6u) << 2u)) << log2_bpe;
    uint offset = macro_off + ((micro_off & ~0xfu) << 1u) + (micro_off & 0xfu)
        + ((y & 8u) << (3u + log2_bpe)) + ((y & 1u) << 4u);
    uint byte_off = ((offset & ~0x1ffu) << 3u) + ((offset & 0x1c0u) << 2u) + (offset & 0x3fu)
        + ((y & 16u) << 7u) + (((((y & 8u) >> 2u) + (x >> 3u)) & 3u) << 6u);
    return byte_off >> log2_bpe;
}
uint apply_swap(uint v, uint swap_mode) {
    if (swap_mode == 1u) return ((v & 0x00ff00ffu) << 8u) | ((v >> 8u) & 0x00ff00ffu);
    if (swap_mode == 2u) return ((v & 0x000000ffu) << 24u) | ((v & 0x0000ff00u) << 8u) | ((v >> 8u) & 0x0000ff00u) | ((v >> 24u) & 0x000000ffu);
    if (swap_mode == 3u) return (v << 16u) | (v >> 16u);
    return v;
}
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) return;
    uint elem = ((mode & 4u) != 0u) ? legacy_tiled_2d_elem(id.x, id.y, src_pitch, LOG2_BPE) : (id.y * src_pitch + id.x);
    uint base = elem * DWORDS;
    uint src_elems = 0u, src_stride = 0u;
    src.GetDimensions(src_elems, src_stride);
    if (base + (DWORDS - 1u) >= src_elems) return;
    uint sw = (mode >> 3u) & 3u;
#if LOG2_BPE == 2
    dst[id.xy] = apply_swap(src[base], sw);
#elif LOG2_BPE == 3
    dst[id.xy] = uint2(apply_swap(src[base], sw), apply_swap(src[base + 1u], sw));
#else
    dst[id.xy] = uint4(apply_swap(src[base], sw), apply_swap(src[base + 1u], sw), apply_swap(src[base + 2u], sw), apply_swap(src[base + 3u], sw));
#endif
}";

    struct Pipeline {
        pc_dev: usize,
        cs: Option<ID3D11ComputeShader>,
        /// Indexed by `log2_bpe - 2`.
        cs_export: [Option<ID3D11ComputeShader>; 3],
        cb: ID3D11Buffer,
        deferred: Option<ID3D11DeviceContext>,
        scratch_cap: u32,
        scratch_buf: Option<ID3D11Buffer>,
        scratch_srv: Option<ID3D11ShaderResourceView>,
        temps: Vec<((u32, u32, u32), ID3D11Texture2D, ID3D11UnorderedAccessView)>,
    }

    static PIPE: OnceLock<Mutex<Option<Pipeline>>> = OnceLock::new();

    unsafe fn ensure_base_pipeline(slot: &mut Option<Pipeline>, dev: &ID3D11Device, dev_key: usize) -> bool {
        if slot.as_ref().is_none_or(|p| p.pc_dev != dev_key) {
            let cb_desc = WinBufDesc {
                ByteWidth: 16,
                Usage: D3D11_USAGE_DYNAMIC,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                MiscFlags: 0,
                StructureByteStride: 0,
            };
            let mut cb = None;
            if dev.CreateBuffer(&cb_desc, None, Some(&mut cb)).is_err() {
                return false;
            }
            let Some(cb) = cb else { return false };
            *slot = Some(Pipeline {
                pc_dev: dev_key, cs: None, cs_export: [None, None, None], cb, deferred: None,
                scratch_cap: 0, scratch_buf: None, scratch_srv: None, temps: Vec::new(),
            });
        }
        true
    }

    unsafe fn ensure_scratch(p: &mut Pipeline, dev: &ID3D11Device, byte_len: u32) -> bool {
        if p.scratch_cap >= byte_len && p.scratch_buf.is_some() && p.scratch_srv.is_some() {
            return true;
        }
        let needed = byte_len.next_power_of_two().max(0x40000);
        let desc = WinBufDesc {
            ByteWidth: needed,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
            StructureByteStride: 4,
        };
        let mut buf: Option<ID3D11Buffer> = None;
        if dev.CreateBuffer(&desc, None, Some(&mut buf)).is_err() { return false; }
        let Some(buf) = buf else { return false };
        let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT(0),
            ViewDimension: D3D11_SRV_DIMENSION_BUFFER,
            Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D11_BUFFER_SRV {
                    Anonymous1: D3D11_BUFFER_SRV_0 { FirstElement: 0 },
                    Anonymous2: D3D11_BUFFER_SRV_1 { NumElements: needed / 4 },
                },
            },
        };
        let mut srv: Option<ID3D11ShaderResourceView> = None;
        if dev.CreateShaderResourceView(&*buf, Some(&srv_desc), Some(&mut srv)).is_err() || srv.is_none() {
            return false;
        }
        p.scratch_cap = needed;
        p.scratch_buf = Some(buf);
        p.scratch_srv = srv;
        true
    }

    unsafe fn ensure_temp(
        p: &mut Pipeline,
        dev: &ID3D11Device,
        bw: u32,
        bh: u32,
        temp_fmt: u32,
        uav_fmt: u32,
    ) -> Option<(ID3D11Texture2D, ID3D11UnorderedAccessView)> {
        let key = (bw, bh, temp_fmt);
        if let Some(pos) = p.temps.iter().position(|e| e.0 == key) {
            let e = p.temps.remove(pos);
            let out = (e.1.clone(), e.2.clone());
            p.temps.push(e);
            return Some(out);
        }
        let desc = D3D11_TEXTURE2D_DESC {
            Width: bw, Height: bh, MipLevels: 1, ArraySize: 1,
            Format: DXGI_FORMAT(temp_fmt as i32),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut tex: Option<ID3D11Texture2D> = None;
        if dev.CreateTexture2D(&desc, None, Some(&mut tex)).is_err() { return None; }
        let tex = tex?;
        let uav_desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT(uav_fmt as i32),
            ViewDimension: D3D11_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_UAV { MipSlice: 0 } },
        };
        let mut uav: Option<ID3D11UnorderedAccessView> = None;
        if dev.CreateUnorderedAccessView(&*tex, Some(&uav_desc), Some(&mut uav)).is_err() { return None; }
        let uav = uav?;
        if p.temps.len() >= 16 { p.temps.remove(0); }
        let out = (tex.clone(), uav.clone());
        p.temps.push((key, tex, uav));
        Some(out)
    }

    pub(super) unsafe fn copy_buf_to_tex(
        pc_dev_raw: *mut c_void,
        immediate_raw: *mut c_void,
        src_srv_raw: *mut c_void,
        dst_uav_raw: *mut c_void,
        width: u32,
        height: u32,
        mode: u32,
        src_pitch: u32,
    ) -> bool {
        let Some(dev) = ID3D11Device::from_raw_borrowed(&pc_dev_raw) else { return false };
        let Some(imm) = ID3D11DeviceContext::from_raw_borrowed(&immediate_raw) else { return false };
        let Some(src_srv) = ID3D11ShaderResourceView::from_raw_borrowed(&src_srv_raw) else { return false };
        let Some(dst_uav) = ID3D11UnorderedAccessView::from_raw_borrowed(&dst_uav_raw) else { return false };

        let slot = PIPE.get_or_init(|| Mutex::new(None));
        let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
        if !ensure_base_pipeline(&mut g, dev, pc_dev_raw as usize) { return false; }
        let p = g.as_mut().unwrap();
        if p.cs.is_none() {
            let Some(cs_bytes) = compile_fxc_dynamic(COPY_CS, "cs_5_0") else { return false };
            let mut cs = None;
            if dev.CreateComputeShader(&cs_bytes, None, Some(&mut cs)).is_err() { return false; }
            p.cs = cs;
        }
        if p.deferred.is_none() {
            let mut deferred = None;
            if dev.CreateDeferredContext(0, Some(&mut deferred)).is_err() { return false; }
            p.deferred = deferred;
        }
        let (Some(cs), Some(deferred)) = (p.cs.as_ref(), p.deferred.as_ref()) else { return false };
        let mut mapped = WinMapped::default();
        if deferred.Map(&p.cb, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped)).is_err()
            || mapped.pData.is_null()
        {
            return false;
        }
        let params: [u32; 4] = [width, height, mode, src_pitch];
        ptr::copy_nonoverlapping(params.as_ptr().cast::<u8>(), mapped.pData.cast::<u8>(), 16);
        deferred.Unmap(&p.cb, 0);
        deferred.CSSetShader(cs, None);
        deferred.CSSetConstantBuffers(0, Some(&[Some(p.cb.clone())]));
        deferred.CSSetShaderResources(0, Some(&[Some(src_srv.clone())]));
        deferred.CSSetUnorderedAccessViews(0, 1, Some(&Some(dst_uav.clone())), None);
        deferred.Dispatch(width.div_ceil(8), height.div_ceil(8), 1);
        deferred.CSSetShaderResources(0, Some(&[None]));
        deferred.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
        let mut list = None;
        if deferred.FinishCommandList(false, Some(&mut list)).is_err() { return false; }
        let Some(list) = list else { return false };
        imm.ExecuteCommandList(&list, true);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn copy_export_buf_to_tex(
        pc_dev_raw: *mut c_void,
        immediate_raw: *mut c_void,
        src_buf_raw: *mut c_void,
        src_off: u32,
        byte_len: u32,
        dst_tex_raw: *mut c_void,
        dst_subresource: u32,
        bw: u32,
        bh: u32,
        mode: u32,
        src_pitch: u32,
        temp_fmt: u32,
    ) -> bool {
        let (log2_bpe, uav_fmt, max_dim) = match temp_fmt {
            // Typeless R8G8B8A8, B8G8R8A8, B8G8R8X8 and R32, all allow a view as R32_UINT.
            27 | 90 | 92 | 39 => (2u32, 42u32, 8192),
            17 => (3, 17, 2048), // R32G32_UINT (64 bits/block: BC1/BC4)
            3 => (4, 3, 2048),   // R32G32B32A32_UINT (128 bits/block: BC2/BC3/BC5)
            _ => return false,
        };
        if bw == 0 || bh == 0 || bw > max_dim || bh > max_dim || byte_len == 0 || byte_len > MAX_BYTES
            || ((byte_len | src_off) & 3) != 0 || src_buf_raw.is_null() || dst_tex_raw.is_null()
            || src_pitch < bw || ((mode & 4) != 0 && (src_pitch & 31) != 0) || (mode & !0x1c) != 0
        {
            return false;
        }
        let Some(src_end) = src_off.checked_add(byte_len) else { return false };
        let Some(dev) = ID3D11Device::from_raw_borrowed(&pc_dev_raw) else { return false };
        let Some(imm) = ID3D11DeviceContext::from_raw_borrowed(&immediate_raw) else { return false };
        let Some(src_res) = ID3D11Resource::from_raw_borrowed(&src_buf_raw) else { return false };
        let Some(dst_res) = ID3D11Resource::from_raw_borrowed(&dst_tex_raw) else { return false };
        // The GPU skips copies and dispatches while a predicate says so.
        let mut predicate = None;
        imm.GetPredication(Some(&mut predicate), None);
        if predicate.is_some() { return false; }
        let slot = PIPE.get_or_init(|| Mutex::new(None));
        let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
        if !ensure_base_pipeline(&mut g, dev, pc_dev_raw as usize) { return false; }
        let p = g.as_mut().unwrap();
        let idx = (log2_bpe - 2) as usize;
        if p.cs_export[idx].is_none() {
            let dwords = 1u32 << idx;
            let src = format!("#define LOG2_BPE {log2_bpe}\n#define DWORDS {dwords}\n{COPY_EXPORT_CS}");
            let Some(bytes) = compile_fxc_dynamic(&src, "cs_5_0") else { return false };
            let mut cs = None;
            if dev.CreateComputeShader(&bytes, None, Some(&mut cs)).is_err() { return false; }
            p.cs_export[idx] = cs;
        }
        let Some(cs) = p.cs_export[idx].clone() else { return false };
        if !ensure_scratch(p, dev, byte_len) { return false; }
        let Some((temp_tex, dst_uav)) = ensure_temp(p, dev, bw, bh, temp_fmt, uav_fmt) else {
            return false;
        };
        let (Some(scratch_buf), Some(scratch_srv)) = (p.scratch_buf.as_ref(), p.scratch_srv.as_ref()) else {
            return false;
        };
        let src_area = D3D11_BOX { left: src_off, top: 0, front: 0, right: src_end, bottom: 1, back: 1 };
        imm.CopySubresourceRegion(&**scratch_buf, 0, 0, 0, 0, src_res, 0, Some(&src_area));

        let mut mapped = WinMapped::default();
        if imm.Map(&p.cb, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped)).is_err() { return false; }
        if mapped.pData.is_null() {
            imm.Unmap(&p.cb, 0);
            return false;
        }
        let params: [u32; 4] = [bw, bh, mode, src_pitch];
        ptr::copy_nonoverlapping(params.as_ptr().cast::<u8>(), mapped.pData.cast::<u8>(), 16);
        imm.Unmap(&p.cb, 0);

        let mut saved_cs: Option<ID3D11ComputeShader> = None;
        imm.CSGetShader(&mut saved_cs, None, None);
        let mut saved_cb: [Option<ID3D11Buffer>; 1] = [None];
        imm.CSGetConstantBuffers(0, Some(&mut saved_cb));
        let mut saved_srv: [Option<ID3D11ShaderResourceView>; 1] = [None];
        imm.CSGetShaderResources(0, Some(&mut saved_srv));
        let mut saved_uav: [Option<ID3D11UnorderedAccessView>; 1] = [None];
        imm.CSGetUnorderedAccessViews(0, Some(&mut saved_uav));

        imm.CSSetShader(&cs, None);
        imm.CSSetConstantBuffers(0, Some(&[Some(p.cb.clone())]));
        imm.CSSetShaderResources(0, Some(&[Some(scratch_srv.clone())]));
        imm.CSSetUnorderedAccessViews(0, 1, Some(&Some(dst_uav)), None);
        imm.Dispatch(bw.div_ceil(8), bh.div_ceil(8), 1);

        let keep_count: u32 = u32::MAX;
        imm.CSSetShaderResources(0, Some(&[None]));
        imm.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
        imm.CSSetShader(saved_cs.as_ref(), None);
        imm.CSSetConstantBuffers(0, Some(&saved_cb));
        imm.CSSetShaderResources(0, Some(&saved_srv));
        imm.CSSetUnorderedAccessViews(0, 1, Some(saved_uav.as_ptr()), Some(&keep_count));

        let box_blocks = D3D11_BOX { left: 0, top: 0, front: 0, right: bw, bottom: bh, back: 1 };
        imm.CopySubresourceRegion(dst_res, dst_subresource, 0, 0, 0, &*temp_tex, 0, Some(&box_blocks));
        true
    }
}

mod gpu_buf_swap {
    use super::*;
    use crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic;
    use windows::Win32::Graphics::Direct3D11::{
        ID3D11Buffer, ID3D11ComputeShader, ID3D11Device, ID3D11DeviceContext,
        ID3D11ShaderResourceView, ID3D11UnorderedAccessView, D3D11_BIND_CONSTANT_BUFFER,
        D3D11_BUFFER_DESC as WinBufDesc, D3D11_CPU_ACCESS_WRITE, D3D11_MAP_WRITE_DISCARD,
        D3D11_MAPPED_SUBRESOURCE as WinMapped, D3D11_USAGE_DYNAMIC,
    };

    /// Max byte length fitting in 65535 thread groups of 256 dwords (also prevents
    /// `next_power_of_two` overflow).
    const MAX_BYTES: u32 = 65_535 * 256 * 4;

    const SWAP_CS: &str = r"
cbuffer Params : register(b0) { uint dwords; uint mode; uint _p0; uint _p1; };
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dwords) return;
    uint v = src[id.x];
    if (mode == 1u) {
        v = ((v & 0x00ff00ffu) << 8u) | ((v >> 8u) & 0x00ff00ffu);
    } else if (mode == 2u) {
        v = ((v & 0x000000ffu) << 24u) | ((v & 0x0000ff00u) << 8u)
          | ((v >> 8u) & 0x0000ff00u) | ((v >> 24u) & 0x000000ffu);
    } else if (mode == 3u) {
        v = (v << 16u) | (v >> 16u);
    }
    dst[id.x] = v;
}";

    struct Pipeline {
        pc_dev: usize,
        cs: ID3D11ComputeShader,
        cb: ID3D11Buffer,
        deferred: ID3D11DeviceContext,
        cap: u32,
        src_buf: *mut c_void,
        src_srv: *mut c_void,
        dst_buf: *mut c_void,
        dst_uav: *mut c_void,
    }
    unsafe impl Send for Pipeline {}

    impl Drop for Pipeline {
        fn drop(&mut self) {
            unsafe {
                for p in [self.src_srv, self.src_buf, self.dst_uav, self.dst_buf] {
                    release_raw(p);
                }
            }
        }
    }

    static PIPE: OnceLock<Mutex<Option<Pipeline>>> = OnceLock::new();

    unsafe fn release_raw(obj: *mut c_void) {
        if !obj.is_null() {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(obj, 2));
            rel(obj);
        }
    }

    unsafe fn ensure_scratch(p: &mut Pipeline, pc_dev: *mut c_void, byte_len: u32) -> bool {
        if p.cap >= byte_len && !p.src_buf.is_null() {
            return true;
        }
        let needed = byte_len.next_power_of_two().max(4096);
        let elems = needed / 4;
        let create_buf: unsafe extern "system" fn(
            *mut c_void,
            *const D3D11_BUFFER_DESC,
            *const c_void,
            *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 3));
        let create_srv: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 7));
        let create_uav: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 8));
        let src_desc = D3D11_BUFFER_DESC {
            ByteWidth: needed,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: 0x08, // D3D11_BIND_SHADER_RESOURCE
            CPUAccessFlags: 0,
            MiscFlags: 0x40, // D3D11_RESOURCE_MISC_BUFFER_STRUCTURED
            StructureByteStride: 4,
        };
        let mut src_buf: *mut c_void = ptr::null_mut();
        if create_buf(pc_dev, &src_desc, ptr::null(), &mut src_buf) < 0 || src_buf.is_null() {
            return false;
        }
        let srv_desc: [u32; 6] = [0, 1 /* BUFFER */, 0, elems, 0, 0];
        let mut src_srv: *mut c_void = ptr::null_mut();
        if create_srv(pc_dev, src_buf, srv_desc.as_ptr().cast(), &mut src_srv) < 0
            || src_srv.is_null()
        {
            release_raw(src_buf);
            return false;
        }
        let dst_desc = D3D11_BUFFER_DESC {
            ByteWidth: needed,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: 0x80, // D3D11_BIND_UNORDERED_ACCESS
            CPUAccessFlags: 0,
            MiscFlags: 0x40, // D3D11_RESOURCE_MISC_BUFFER_STRUCTURED
            StructureByteStride: 4,
        };
        let mut dst_buf: *mut c_void = ptr::null_mut();
        if create_buf(pc_dev, &dst_desc, ptr::null(), &mut dst_buf) < 0 || dst_buf.is_null() {
            release_raw(src_srv);
            release_raw(src_buf);
            return false;
        }
        let uav_desc = D3D11BufferUavDescRaw {
            format: 0,
            view_dimension: 1,
            first_element: 0,
            num_elements: elems,
            flags: 0,
        };
        let mut dst_uav: *mut c_void = ptr::null_mut();
        if create_uav(pc_dev, dst_buf, &uav_desc as *const _ as *const c_void, &mut dst_uav) < 0
            || dst_uav.is_null()
        {
            release_raw(dst_buf);
            release_raw(src_srv);
            release_raw(src_buf);
            return false;
        }
        for old in [p.src_srv, p.src_buf, p.dst_uav, p.dst_buf] {
            release_raw(old);
        }
        p.cap = needed;
        p.src_buf = src_buf;
        p.src_srv = src_srv;
        p.dst_buf = dst_buf;
        p.dst_uav = dst_uav;
        true
    }

    pub(super) unsafe fn copy_swapped(
        pc_dev_raw: *mut c_void,
        immediate_raw: *mut c_void,
        src_buf_raw: *mut c_void,
        src_off: u32,
        dst_buf_raw: *mut c_void,
        byte_len: u32,
        mode: u32,
    ) -> bool {
        if byte_len == 0
            || byte_len > MAX_BYTES
            || (byte_len & 3) != 0
            || (src_off & 3) != 0
            || !(1..=3).contains(&mode)
        {
            return false;
        }
        let Some(src_end) = src_off.checked_add(byte_len) else {
            return false;
        };
        let Some(dev) = ID3D11Device::from_raw_borrowed(&pc_dev_raw) else {
            return false;
        };
        let Some(imm) = ID3D11DeviceContext::from_raw_borrowed(&immediate_raw) else {
            return false;
        };

        let slot = PIPE.get_or_init(|| Mutex::new(None));
        let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
        let dev_key = pc_dev_raw as usize;
        if g.as_ref().is_none_or(|p| p.pc_dev != dev_key) {
            let Some(cs_bytes) = compile_fxc_dynamic(SWAP_CS, "cs_5_0") else {
                return false;
            };
            let mut cs = None;
            if dev.CreateComputeShader(&cs_bytes, None, Some(&mut cs)).is_err() {
                return false;
            }
            let cb_desc = WinBufDesc {
                ByteWidth: 16,
                Usage: D3D11_USAGE_DYNAMIC,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                MiscFlags: 0,
                StructureByteStride: 0,
            };
            let mut cb = None;
            if dev.CreateBuffer(&cb_desc, None, Some(&mut cb)).is_err() {
                return false;
            }
            let mut deferred = None;
            if dev.CreateDeferredContext(0, Some(&mut deferred)).is_err() {
                return false;
            }
            let (Some(cs), Some(cb), Some(deferred)) = (cs, cb, deferred) else {
                return false;
            };
            *g = Some(Pipeline {
                pc_dev: dev_key,
                cs,
                cb,
                deferred,
                cap: 0,
                src_buf: ptr::null_mut(),
                src_srv: ptr::null_mut(),
                dst_buf: ptr::null_mut(),
                dst_uav: ptr::null_mut(),
            });
        }
        let p = g.as_mut().unwrap();
        if !ensure_scratch(p, pc_dev_raw, byte_len) {
            return false;
        }
        let Some(src_srv) = ID3D11ShaderResourceView::from_raw_borrowed(&p.src_srv) else {
            return false;
        };
        let Some(dst_uav) = ID3D11UnorderedAccessView::from_raw_borrowed(&p.dst_uav) else {
            return false;
        };

        let copy_sub: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            u32,
            *mut c_void,
            u32,
            *const D3D11BoxRaw,
        ) = std::mem::transmute(pc_slot(immediate_raw, 46));
        let src_area = D3D11BoxRaw {
            left: src_off,
            top: 0,
            front: 0,
            right: src_end,
            bottom: 1,
            back: 1,
        };
        copy_sub(immediate_raw, p.src_buf, 0, 0, 0, 0, src_buf_raw, 0, &src_area);

        let dwords = byte_len / 4;
        let mut mapped = WinMapped::default();
        if p.deferred
            .Map(&p.cb, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped))
            .is_err()
        {
            return false;
        }
        if mapped.pData.is_null() {
            p.deferred.Unmap(&p.cb, 0);
            return false;
        }
        let params: [u32; 4] = [dwords, mode, 0, 0];
        ptr::copy_nonoverlapping(params.as_ptr().cast::<u8>(), mapped.pData.cast::<u8>(), 16);
        p.deferred.Unmap(&p.cb, 0);
        p.deferred.CSSetShader(&p.cs, None);
        p.deferred.CSSetConstantBuffers(0, Some(&[Some(p.cb.clone())]));
        p.deferred.CSSetShaderResources(0, Some(&[Some(src_srv.clone())]));
        p.deferred.CSSetUnorderedAccessViews(0, 1, Some(&Some(dst_uav.clone())), None);
        p.deferred.Dispatch(dwords.div_ceil(256), 1, 1);
        p.deferred.CSSetShaderResources(0, Some(&[None]));
        p.deferred.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
        let mut list = None;
        if p.deferred.FinishCommandList(false, Some(&mut list)).is_err() {
            p.deferred.ClearState();
            return false;
        }
        let Some(list) = list else {
            p.deferred.ClearState();
            return false;
        };
        imm.ExecuteCommandList(&list, true);

        let dst_area = D3D11BoxRaw {
            left: 0,
            top: 0,
            front: 0,
            right: byte_len,
            bottom: 1,
            back: 1,
        };
        copy_sub(immediate_raw, dst_buf_raw, 0, 0, 0, 0, p.dst_buf, 0, &dst_area);
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CeInlineUavDesc {
    va: usize,
    stride: u32,
    num_records: u32,
    byte_len: usize,
}

/// Decodes a 16-byte raw GCN `SQ_BUF_RSRC` (`V#`) descriptor bound to a compute UAV slot.
/// Returns `None` for image descriptors (`TYPE >= 8`), invalid addresses, or out-of-range sizes.
fn decode_ce_inline_uav_desc(w0: u32, w1: u32, w2: u32, w3: u32) -> Option<CeInlineUavDesc> {
    if (w3 >> 28) >= 8 {
        return None;
    }
    let va = (w0 as usize) | (((w1 & 0x0FFF) as usize) << 32);
    if va < 0x10000 {
        return None;
    }
    let raw_stride = (w1 >> 16) & 0x3FFF;
    let (stride, num_records) = if raw_stride > 0 {
        (raw_stride, w2)
    } else if w2 >= 4 {
        (4, w2 / 4)
    } else {
        return None;
    };
    let byte_len = (num_records as usize).checked_mul(stride as usize)?;
    if byte_len == 0 || byte_len > CE_INLINE_UAV_MAX_BYTES {
        return None;
    }
    Some(CeInlineUavDesc { va, stride, num_records, byte_len })
}

struct CeUavShadow {
    va: usize,
    data: Vec<u8>,
}

struct CeUavShadowStore {
    entries: VecDeque<CeUavShadow>,
}

static CE_UAV_SHADOWS: OnceLock<Mutex<CeUavShadowStore>> = OnceLock::new();

fn ce_uav_shadow_store() -> &'static Mutex<CeUavShadowStore> {
    CE_UAV_SHADOWS.get_or_init(|| Mutex::new(CeUavShadowStore { entries: VecDeque::new() }))
}

fn ce_uav_shadow_store_write(va: usize, src: &[u8]) {
    let _no_suspend = crate::hle::kernelx::process::enter_no_suspend();
    let mut g = ce_uav_shadow_store().lock().unwrap();
    if let Some(pos) = g.entries.iter().position(|e| e.va == va) {
        let mut entry = g.entries.remove(pos).unwrap();
        entry.data.resize(src.len(), 0);
        entry.data.copy_from_slice(src);
        g.entries.push_back(entry);
    } else {
        if g.entries.len() >= CE_UAV_SHADOW_CAP {
            g.entries.pop_front();
        }
        g.entries.push_back(CeUavShadow { va, data: src.to_vec() });
    }
    HAS_CE_UAV_SHADOWS.store(true, Ordering::Release);
}

fn ce_uav_shadow_remove(va: usize) {
    if !HAS_CE_UAV_SHADOWS.load(Ordering::Acquire) {
        return;
    }
    let _no_suspend = crate::hle::kernelx::process::enter_no_suspend();
    let mut g = ce_uav_shadow_store().lock().unwrap();
    g.entries.retain(|e| e.va != va);
    if g.entries.is_empty() {
        HAS_CE_UAV_SHADOWS.store(false, Ordering::Release);
    }
}

fn with_ce_uav_shadow<R>(va: usize, len: usize, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    if !HAS_CE_UAV_SHADOWS.load(Ordering::Acquire) || len == 0 {
        return None;
    }
    let end = va.checked_add(len)?;
    let _no_suspend = crate::hle::kernelx::process::enter_no_suspend();
    let g = ce_uav_shadow_store().lock().unwrap();
    for entry in g.entries.iter().rev() {
        let e_end = entry.va.saturating_add(entry.data.len());
        if va >= entry.va && end <= e_end {
            let off = va - entry.va;
            return Some(f(&entry.data[off..off + len]));
        }
    }
    None
}

#[repr(C)]
struct D3D11BufferUavDescRaw {
    format: u32,
    view_dimension: u32,
    first_element: u32,
    num_elements: u32,
    flags: u32,
}

unsafe fn bind_ce_inline_uav(
    this: *mut c_void, inner: *mut c_void, slot: u32, va: usize, raw_stride: u32, raw_num_records: u32,
) -> bool {
    bind_ce_inline_uav_with(this, inner, slot, va, raw_stride, raw_num_records, true)
}

unsafe fn bind_ce_inline_uav_with(
    this: *mut c_void,
    inner: *mut c_void,
    slot: u32,
    va: usize,
    raw_stride: u32,
    raw_num_records: u32,
    allow_own: bool,
) -> bool {
    let slot_idx = slot as usize;
    let log_fail = |reason: &str| {
        static FAIL_N: AtomicU32 = AtomicU32::new(0);
        if FAIL_N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_info!(
                "d3d11x: CE CS UAV bind rejected slot={slot} va={va:#x} stride={raw_stride} records={raw_num_records}: {reason}"
            );
        }
    };
    if slot_idx >= 8 || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 || inner.is_null() {
        log_fail("invalid slot/context");
        return false;
    }
    if ctx_recorder(this).is_some() {
        log_fail("deferred command recorder active");
        return false;
    }
    let w0 = va as u32;
    let w1 = (((va >> 32) as u32) & 0x0FFF) | ((raw_stride & 0x3FFF) << 16);
    let Some(desc) = decode_ce_inline_uav_desc(w0, w1, raw_num_records, 0) else {
        log_fail("descriptor out of range");
        return false;
    };
    let (va, stride, num_records, byte_len) = (desc.va, desc.stride, desc.num_records, desc.byte_len);
    let (writable_bytes, readable_bytes) = dispatch_prefixes(va, byte_len);
    let mut has_shadow = with_ce_uav_shadow(va, byte_len, |_| ()).is_some();
    let v2_ptr = this as *mut D3D11ContextXV2Obj;
    if (*v2_ptr).dev_wrapper.is_null() {
        log_fail("null device wrapper");
        return false;
    }
    let pc_dev = unwrap_pc_device((*v2_ptr).dev_wrapper);
    if pc_dev.is_null() {
        log_fail("null PC device");
        return false;
    }
    let clash = (*v2_ptr).ce_inline_uavs.iter().enumerate().any(|(i, s)| {
        i != slot_idx && s.active && s.own && va < s.va.saturating_add(s.byte_len) && va.saturating_add(byte_len) > s.va
    });
    if allow_own && cs_uav_late_enabled() && writable_bytes >= byte_len && (1 << 20..=4 << 20).contains(&byte_len)
        && stride != 0 && (va | stride as usize | byte_len) & 3 == 0 && !has_shadow
        && !has_overlapping_gpu_resident_uav(pc_dev as usize, va, byte_len) && !clash
    {
        if let Some((own_buf, own_uav)) = memexport::own_buffer(this, slot_idx, va, byte_len, stride) {
            let uav = &mut (*v2_ptr).ce_inline_uavs[slot_idx];
            for p in [&mut uav.pc_uav, &mut uav.staging_buf, &mut uav.gpu_buf] {
                if !p.is_null() {
                    let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(*p, 2));
                    rel(*p); *p = ptr::null_mut();
                }
            }
            *uav = CeInlineUav {
                gpu_buf: own_buf, staging_buf: ptr::null_mut(), pc_uav: own_uav, cap_bytes: byte_len as u32,
                stride, num_elements: num_records, va, byte_len, active: true, resident: false, own: true,
                fresh_seed: false, dispatch_armed: false,
            };
            let init_cnt = 0xFFFF_FFFFu32;
            let set_uav: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32) =
                std::mem::transmute(pc_slot(inner, 68));
            set_uav(inner, slot, 1, &uav.pc_uav, &init_cnt);
            return true;
        }
    }
    memexport::before_cpu_read(va, byte_len);
    has_shadow = with_ce_uav_shadow(va, byte_len, |_| ()).is_some();
    if readable_bytes < byte_len && !has_shadow {
        log_fail(&format!(
            "cpu range unavailable (need={byte_len}, readable={readable_bytes}, writable={writable_bytes})"
        ));
        return false;
    }
    let v2 = &mut *v2_ptr;
    let uav = &mut v2.ce_inline_uavs[slot_idx];
    // Fast path for non-CPU-writable guest GPU buffers: keep a persistent VRAM buffer
    // (SRV | UAV) keyed by (pc_dev, va, stride, num_records) so repeated dispatches avoid
    // 44 MiB CPU uploads and staging readbacks.
    if writable_bytes < byte_len {
        let mut evicted: Option<GpuResidentUavEntry> = None;
        let bound_pair = {
            let mut g = gpu_resident_uav_store().lock().unwrap();
            if let Some(pos) = g.entries.iter().position(|e| {
                e.pc_dev == pc_dev as usize
                    && !e.title
                    && e.va == va
                    && e.stride == stride
                    && e.num_records == num_records
            }) {
                let e = g.entries.remove(pos).unwrap();
                let res = (e.pc_buf as *mut c_void, e.pc_uav as *mut c_void);
                // Retain private refs before dropping the store lock so concurrent eviction cannot release them.
                let add_ref_b: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(res.0, 1));
                let add_ref_u: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(res.1, 1));
                add_ref_b(res.0);
                add_ref_u(res.1);
                g.entries.push_back(e);
                Some((res.0, res.1, true))
            } else {
                None
            }
        };
        let (res_buf, res_uav, cache_hit) = match bound_pair {
            Some(pair) => pair,
            None => {
                let gpu_desc = D3D11_BUFFER_DESC {
                    ByteWidth: byte_len as u32,
                    Usage: D3D11_USAGE_DEFAULT,
                    BindFlags: 0x80 | 0x08, // UAV | SRV
                    CPUAccessFlags: 0,
                    MiscFlags: 0x40, // D3D11_RESOURCE_MISC_BUFFER_STRUCTURED
                    StructureByteStride: stride,
                };
                let create_buf: unsafe extern "system" fn(
                    *mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void,
                ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 3));
                let mut shadow_seed = None;
                if has_shadow {
                    shadow_seed = with_ce_uav_shadow(va, byte_len, |s| s.to_vec());
                }
                let seed_ptr = shadow_seed.as_ref().map(|v| v.as_ptr().cast::<c_void>()).unwrap_or(va as *const c_void);
                let init = D3D11_SUBRESOURCE_DATA { pSysMem: seed_ptr, SysMemPitch: 0, SysMemSlicePitch: 0 };
                let mut gpu_buf: *mut c_void = ptr::null_mut();
                let hr_g = create_buf(pc_dev, &gpu_desc, &init as *const _ as *const c_void, &mut gpu_buf);
                if hr_g < 0 || gpu_buf.is_null() {
                    log_fail(&format!("CreateBuffer(resident gpu, bytes={byte_len}, stride={stride}) hr={:#x}", hr_g as u32));
                    return false;
                }
                let uav_desc = D3D11BufferUavDescRaw {
                    format: 0, view_dimension: 1, first_element: 0, num_elements: num_records, flags: 0,
                };
                let create_uav: unsafe extern "system" fn(
                    *mut c_void, *mut c_void, *const c_void, *mut *mut c_void,
                ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 8));
                let mut pc_uav: *mut c_void = ptr::null_mut();
                let hr_u = create_uav(pc_dev, gpu_buf, &uav_desc as *const _ as *const c_void, &mut pc_uav);
                if hr_u < 0 || pc_uav.is_null() {
                    let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute(pc_slot(gpu_buf, 2));
                    rel(gpu_buf);
                    log_fail(&format!("CreateUnorderedAccessView(resident, elems={num_records}) hr={:#x}", hr_u as u32));
                    return false;
                }
                let srv_desc: [u32; 6] = [0, 1 /* BUFFER */, 0, num_records, 0, 0];
                let create_srv: unsafe extern "system" fn(
                    *mut c_void, *mut c_void, *const c_void, *mut *mut c_void,
                ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 7));
                let mut pc_srv: *mut c_void = ptr::null_mut();
                let hr_s = create_srv(pc_dev, gpu_buf, srv_desc.as_ptr().cast(), &mut pc_srv);
                if hr_s < 0 || pc_srv.is_null() {
                    let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute(pc_slot(gpu_buf, 2));
                    rel(pc_uav);
                    rel(gpu_buf);
                    log_fail(&format!("CreateShaderResourceView(resident, elems={num_records}) hr={:#x}", hr_s as u32));
                    return false;
                }
                let mut g = gpu_resident_uav_store().lock().unwrap();
                evicted = g.evict(false, GPU_RESIDENT_UAV_CAP);
                let initial = next_resident_uav_gen();
                // Retain private refs for the context slot before inserting into the shared store.
                let add_ref_b: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(gpu_buf, 1));
                let add_ref_u: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(pc_uav, 1));
                add_ref_b(gpu_buf);
                add_ref_u(pc_uav);
                g.entries.push_back(GpuResidentUavEntry {
                    pc_dev: pc_dev as usize,
                    pc_buf: gpu_buf as usize,
                    pc_uav: pc_uav as usize,
                    pc_srv: pc_srv as usize,
                    staging_buf: 0,
                    va,
                    stride,
                    num_records,
                    byte_len,
                    write_gen: initial,
                    readback_gen: initial,
                    title: false,
                });
                HAS_GPU_RESIDENT_UAVS.store(true, Ordering::Release);
                (gpu_buf, pc_uav, false)
            }
        };
        for p in [&mut uav.pc_uav, &mut uav.staging_buf, &mut uav.gpu_buf] {
            if !p.is_null() {
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(*p, 2));
                rel(*p);
                *p = ptr::null_mut();
            }
        }
        if let Some(old) = evicted {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(old.pc_buf as *mut c_void, 2));
            if old.staging_buf != 0 { rel(old.staging_buf as *mut c_void); }
            rel(old.pc_srv as *mut c_void);
            rel(old.pc_uav as *mut c_void);
            rel(old.pc_buf as *mut c_void);
        }
        uav.gpu_buf = res_buf;
        uav.pc_uav = res_uav;
        uav.cap_bytes = byte_len as u32;
        uav.stride = stride;
        uav.num_elements = num_records;
        uav.va = va;
        uav.byte_len = byte_len;
        uav.active = true;
        uav.resident = true;
        uav.own = false;

        let init_cnt = 0xFFFF_FFFFu32;
        let set_uav: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32) =
            std::mem::transmute(pc_slot(inner, 68));
        set_uav(inner, slot, 1, &uav.pc_uav, &init_cnt);
        static RES_UAV_N: AtomicU32 = AtomicU32::new(0);
        if RES_UAV_N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_info!(
                "d3d11x: CE resident GPU CS UAV slot={slot} va={va:#x} stride={stride} elems={num_records} bytes={byte_len} hit={cache_hit}"
            );
        }
        return true;
    }

    let need_buf = uav.gpu_buf.is_null()
        || uav.staging_buf.is_null()
        || (uav.cap_bytes as usize) < byte_len
        || uav.stride != stride;
    if need_buf {
        for p in [&mut uav.pc_uav, &mut uav.staging_buf, &mut uav.gpu_buf] {
            if !p.is_null() {
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(pc_slot(*p, 2));
                rel(*p);
                *p = ptr::null_mut();
            }
        }
        uav.cap_bytes = 0;
        uav.stride = 0;
        uav.num_elements = 0;

        let min_cap = (byte_len as u32).max(4096);
        let needed = min_cap.div_ceil(stride).saturating_mul(stride);
        let create_buf: unsafe extern "system" fn(
            *mut c_void,
            *const D3D11_BUFFER_DESC,
            *const c_void,
            *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 3));

        let gpu_desc = D3D11_BUFFER_DESC {
            ByteWidth: needed,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: 0x80, // D3D11_BIND_UNORDERED_ACCESS
            CPUAccessFlags: 0,
            MiscFlags: 0x40, // D3D11_RESOURCE_MISC_BUFFER_STRUCTURED
            StructureByteStride: stride,
        };
        let mut gpu_buf: *mut c_void = ptr::null_mut();
        let hr_g = create_buf(pc_dev, &gpu_desc, ptr::null(), &mut gpu_buf);
        if hr_g < 0 || gpu_buf.is_null() {
            log_fail(&format!("CreateBuffer(gpu, bytes={needed}, stride={stride}) hr={:#x}", hr_g as u32));
            return false;
        }
        let stg_desc = D3D11_BUFFER_DESC {
            ByteWidth: needed,
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: 0x20000, // D3D11_CPU_ACCESS_READ
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        let mut staging_buf: *mut c_void = ptr::null_mut();
        let hr_s = create_buf(pc_dev, &stg_desc, ptr::null(), &mut staging_buf);
        if hr_s < 0 || staging_buf.is_null() {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(gpu_buf, 2));
            rel(gpu_buf);
            log_fail(&format!("CreateBuffer(staging, bytes={needed}) hr={:#x}", hr_s as u32));
            return false;
        }
        uav.gpu_buf = gpu_buf;
        uav.staging_buf = staging_buf;
        uav.cap_bytes = needed;
        uav.stride = stride;
    }

    if uav.pc_uav.is_null() || uav.num_elements != num_records {
        if !uav.pc_uav.is_null() {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(uav.pc_uav, 2));
            rel(uav.pc_uav);
            uav.pc_uav = ptr::null_mut();
        }
        let uav_desc = D3D11BufferUavDescRaw {
            format: 0,         // DXGI_FORMAT_UNKNOWN
            view_dimension: 1, // D3D11_UAV_DIMENSION_BUFFER
            first_element: 0,
            num_elements: num_records,
            flags: 0,
        };
        let create_uav: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 8));
        let mut pc_uav: *mut c_void = ptr::null_mut();
        let hr_u = create_uav(pc_dev, uav.gpu_buf, &uav_desc as *const _ as *const c_void, &mut pc_uav);
        if hr_u < 0 || pc_uav.is_null() {
            log_fail(&format!("CreateUnorderedAccessView(elems={num_records}) hr={:#x}", hr_u as u32));
            return false;
        }
        uav.pc_uav = pc_uav;
        uav.num_elements = num_records;
    }

    // Seed GPU UAV buffer from shadow (for read-only guest regions with prior GPU writes)
    // or directly from guest RAM so partial-rect compute writes preserve untouched regions.
    let box_buf = D3D11BoxRaw {
        left: 0,
        top: 0,
        front: 0,
        right: byte_len as u32,
        bottom: 1,
        back: 1,
    };
    let update: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *const D3D11BoxRaw,
        *const c_void,
        u32,
        u32,
    ) = std::mem::transmute(pc_slot(inner, 48));
    let seed = &mut v2.ce_uav_seeds[slot_idx];
    seed.clear();
    let seeded_from_shadow = writable_bytes < byte_len
        && with_ce_uav_shadow(va, byte_len, |src| seed.extend_from_slice(src)).is_some();
    if seeded_from_shadow {
        // Not inside the closure: `memexport` takes the lock of the shadows after that of D3D11.
        update(inner, uav.gpu_buf, 0, &box_buf, seed.as_ptr().cast(), byte_len as u32, 0);
    } else if readable_bytes >= byte_len {
        let guest_slice = std::slice::from_raw_parts(va as *const u8, byte_len);
        seed.extend_from_slice(guest_slice);
        update(inner, uav.gpu_buf, 0, &box_buf, va as *const c_void, byte_len as u32, 0);
    }

    let init_cnt = 0xFFFF_FFFFu32;
    let set_uav: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32) =
        std::mem::transmute(pc_slot(inner, 68));
    set_uav(inner, slot, 1, &uav.pc_uav, &init_cnt);
    uav.va = va;
    uav.byte_len = byte_len;
    uav.active = true;
    uav.resident = false;
    uav.own = false;
    uav.fresh_seed = true;
    uav.dispatch_armed = false;

    static RAW_UAV_N: AtomicU32 = AtomicU32::new(0);
    if RAW_UAV_N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_info!(
            "d3d11x: CE raw GCN CS UAV slot={slot} va={va:#x} stride={stride} elems={num_records} bytes={byte_len} writable={} shadow={seeded_from_shadow}",
            writable_bytes >= byte_len
        );
    }
    true
}

/// Diff-writes only bytes that changed between `seed` and `gpu`, updating `seed` in place.
/// Returns the number of changed 4-byte words (plus 1 if any trailing bytes changed).
fn merge_ce_uav_diff(seed: &mut [u8], gpu: &[u8], mut write_word: impl FnMut(usize, &[u8])) -> usize {
    let len = seed.len().min(gpu.len());
    let mut changed = 0usize;
    let aligned = len & !3;
    let mut off = 0usize;
    while off < aligned {
        let a = &mut seed[off..off + 4];
        let b = &gpu[off..off + 4];
        if a != b {
            a.copy_from_slice(b);
            write_word(off, b);
            changed += 1;
        }
        off += 4;
    }
    if aligned < len && seed[aligned..len] != gpu[aligned..len] {
        seed[aligned..len].copy_from_slice(&gpu[aligned..len]);
        write_word(aligned, &gpu[aligned..len]);
        changed += 1;
    }
    changed
}

/// Verifies live PC CS UAV bindings and active shader UAV declarations before a compute
/// dispatch, refreshing any reused inline UAV's baseline snapshot so readback can never
/// write stale data over guest memory that has since been repurposed by the title.
unsafe fn ctx_prepare_ce_uavs_for_dispatch(this: *mut c_void, inner: *mut c_void) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 != 1 || inner.is_null() {
        return;
    }
    let v2 = this as *mut D3D11ContextXV2Obj;
    let get_uavs: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 106)); // CSGetUnorderedAccessViews
    let update: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *const D3D11BoxRaw,
        *const c_void,
        u32,
        u32,
    ) = std::mem::transmute(pc_slot(inner, 48));
    let mask = (*v2).cs_uav_mask;
    for slot in 0..8usize {
        (*v2).ce_inline_uavs[slot].dispatch_armed = false;
        let uav = (*v2).ce_inline_uavs[slot];
        if !uav.active || uav.gpu_buf.is_null() || uav.byte_len == 0 {
            continue;
        }
        let mut bound_ptr: *mut c_void = ptr::null_mut();
        get_uavs(inner, slot as u32, 1, &mut bound_ptr);
        let bound = RetainedPc(bound_ptr);
        if bound.as_ptr() != uav.pc_uav {
            (*v2).ce_inline_uavs[slot].active = false;
            (*v2).ce_inline_uavs[slot].fresh_seed = false;
            continue;
        }
        if mask != 0 && (mask & (1u16 << slot)) == 0 {
            (*v2).ce_inline_uavs[slot].fresh_seed = false;
            continue;
        }
        (*v2).ce_inline_uavs[slot].dispatch_armed = true;
        if uav.resident {
            continue;
        }
        if uav.own {
            if !memexport::begin_dispatch(this, inner, uav.gpu_buf, uav.va, uav.byte_len, uav.stride) {
                let ok = bind_ce_inline_uav_with(this, inner, slot as u32, uav.va, uav.stride, uav.num_elements, false);
                (*v2).ce_inline_uavs[slot].fresh_seed = false;
                (*v2).ce_inline_uavs[slot].dispatch_armed = ok;
                if !ok { (*v2).ce_inline_uavs[slot].active = false; }
            }
            continue;
        }
        if uav.fresh_seed {
            (*v2).ce_inline_uavs[slot].fresh_seed = false;
            continue;
        }
        // Reused inline UAV across multiple dispatches without rebind: refresh from current guest RAM.
        let readable = readable_cpu_prefix(uav.va as *const c_void, uav.byte_len);
        let writable = writable_cpu_prefix(uav.va as *const c_void, uav.byte_len);
        if readable >= uav.byte_len && writable >= uav.byte_len {
            let guest = std::slice::from_raw_parts(uav.va as *const u8, uav.byte_len);
            let seed = &mut (*v2).ce_uav_seeds[slot];
            if seed.as_slice() != guest {
                seed.clear();
                seed.extend_from_slice(guest);
                let box_buf = D3D11BoxRaw {
                    left: 0,
                    top: 0,
                    front: 0,
                    right: uav.byte_len as u32,
                    bottom: 1,
                    back: 1,
                };
                update(inner, uav.gpu_buf, 0, &box_buf, guest.as_ptr().cast(), uav.byte_len as u32, 0);
            }
        }
    }
}

/// Keeps the thread running between `begin_dispatch` and `finish_dispatch`, as a fence poll of
/// another thread says "pending" until then. `None` if no output has a buffer of its own.
unsafe fn own_dispatch_guard(this: *mut c_void) -> Option<crate::hle::kernelx::process::NoSuspendGuard> {
    if (*(this as *const D3D11ContextXObj)).abi_v2 != 1 { return None; }
    let v2 = this as *const D3D11ContextXV2Obj;
    (0..8).any(|i| { let u = (*v2).ce_inline_uavs[i]; u.active && u.own })
        .then(crate::hle::kernelx::process::enter_no_suspend)
}

unsafe fn ctx_finish_own_dispatches(this: *mut c_void) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 != 1 { return; }
    let v2_ptr = this as *mut D3D11ContextXV2Obj;
    for slot in 0..8 {
        let uav = (*v2_ptr).ce_inline_uavs[slot];
        if uav.dispatch_armed && uav.active && uav.own && !uav.gpu_buf.is_null() && uav.byte_len != 0 {
            (*v2_ptr).ce_inline_uavs[slot].dispatch_armed = false;
            memexport::finish_dispatch(this, uav.gpu_buf, uav.va, uav.byte_len, uav.stride);
        }
    }
}

unsafe fn ctx_readback_ce_uavs(this: *mut c_void, inner: *mut c_void) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 != 1 || inner.is_null() {
        return;
    }
    ctx_finish_own_dispatches(this);
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    let pc_dev = if v2.dev_wrapper.is_null() { 0 } else { unwrap_pc_device(v2.dev_wrapper) as usize };
    let mut any_written = false;
    for slot in 0..8 {
        let armed = v2.ce_inline_uavs[slot].dispatch_armed;
        v2.ce_inline_uavs[slot].dispatch_armed = false;
        let uav = v2.ce_inline_uavs[slot];
        if !armed || !uav.active || uav.gpu_buf.is_null() || uav.byte_len == 0 {
            continue;
        }
        if uav.resident {
            if pc_dev != 0 {
                bump_gpu_resident_uav_gen(pc_dev, uav.gpu_buf as usize, uav.va, uav.stride, uav.num_elements);
            }
            continue;
        }
        if uav.staging_buf.is_null() {
            continue;
        }
        // Exports and end-of-pipe values from before the dispatch must not land on top of it.
        memexport::before_cpu_read(uav.va, uav.byte_len);
        let can_write_guest = writable_cpu_prefix(uav.va as *const c_void, uav.byte_len) >= uav.byte_len;
        let box_buf = D3D11BoxRaw {
            left: 0,
            top: 0,
            front: 0,
            right: uav.byte_len as u32,
            bottom: 1,
            back: 1,
        };
        let copy_sub: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            u32,
            *mut c_void,
            u32,
            *const D3D11BoxRaw,
        ) = std::mem::transmute(pc_slot(inner, 46));
        copy_sub(inner, uav.staging_buf, 0, 0, 0, 0, uav.gpu_buf, 0, &box_buf);

        let map_fn: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            *mut D3D11_MAPPED_SUBRESOURCE,
        ) -> HRESULT = std::mem::transmute(pc_slot(inner, 14));
        let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
            std::mem::transmute(pc_slot(inner, 15));
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        if map_fn(inner, uav.staging_buf, 0, 1 /* D3D11_MAP_READ */, 0, &mut mapped) >= 0
            && !mapped.pData.is_null()
        {
            let src_slice = std::slice::from_raw_parts(mapped.pData as *const u8, uav.byte_len);
            let seed = &mut v2.ce_uav_seeds[slot];
            let changed_words = if can_write_guest {
                if seed.len() == uav.byte_len {
                    let changed = merge_ce_uav_diff(seed, src_slice, |off, bytes| {
                        ptr::copy_nonoverlapping(bytes.as_ptr(), (uav.va + off) as *mut u8, bytes.len());
                    });
                    if changed > 0 {
                        ce_uav_shadow_remove(uav.va);
                    }
                    changed
                } else {
                    ptr::copy_nonoverlapping(src_slice.as_ptr(), uav.va as *mut u8, uav.byte_len);
                    seed.clear();
                    seed.extend_from_slice(src_slice);
                    ce_uav_shadow_remove(uav.va);
                    uav.byte_len.div_ceil(4)
                }
            } else {
                // Guest backing pages are read-only (e.g. PAGE_READONLY | PAGE_GRAPHICS_READWRITE);
                // retain GPU output in a host shadow buffer for subsequent raw T#/V# SRVs.
                if seed.as_slice() != src_slice {
                    seed.clear();
                    seed.extend_from_slice(src_slice);
                    ce_uav_shadow_store_write(uav.va, src_slice);
                    1
                } else {
                    0
                }
            };
            unmap_fn(inner, uav.staging_buf, 0);
            if changed_words > 0 {
                any_written = true;
            }
            static RB_N: AtomicU32 = AtomicU32::new(0);
            let rbn = RB_N.fetch_add(1, Ordering::Relaxed);
            if rbn < 4 || (d3d11_dump_enabled() && matches!(rbn, 10 | 20 | 30 | 35)) {
                let sample_src = if can_write_guest {
                    std::slice::from_raw_parts(uav.va as *const u8, uav.byte_len)
                } else {
                    seed.as_slice()
                };
                let sample0 = if sample_src.len() >= 4 {
                    u32::from_le_bytes(sample_src[0..4].try_into().unwrap())
                } else {
                    0
                };
                let mid_off = (uav.byte_len / 2) & !3;
                let mid = if mid_off + 4 <= sample_src.len() {
                    u32::from_le_bytes(sample_src[mid_off..mid_off + 4].try_into().unwrap())
                } else {
                    0
                };
                let mut nz_cnt = 0u32;
                let mut first_nz = 0u32;
                if d3d11_dump_enabled() {
                    for ch in sample_src.chunks_exact(4) {
                        let p = u32::from_le_bytes(ch.try_into().unwrap());
                        if (p & 0x00FF_FFFF) != 0 {
                            if nz_cnt == 0 {
                                first_nz = p;
                            }
                            nz_cnt += 1;
                        }
                    }
                }
                crate::xlog_info!(
                    "d3d11x: CS UAV readback(#{rbn}, slot={slot} va={:#x} bytes={} changed={changed_words} guest_rw={can_write_guest} px0={sample0:#010x} mid={mid:#010x} nz={nz_cnt} first_nz={first_nz:#010x})",
                    uav.va, uav.byte_len
                );
            }
        }
    }
    if any_written {
        CE_UAV_READBACK_GEN.fetch_add(1, Ordering::Release);
    }
}

/// The last views that one `replay_ce_packets` has looked up, by the words of their descriptors.
/// Nothing runs between its packets, so all of them see the same state of guest memory.
struct SeenViews<const N: usize> {
    /// With a reference each, as the cache may drop a view meanwhile.
    views: [Option<([u32; N], RetainedPc)>; 8],
    next: usize,
    on: bool,
}

impl<const N: usize> SeenViews<N> {
    /// Keeps nothing unless `on`.
    fn new(on: bool) -> Self { SeenViews { views: std::array::from_fn(|_| None), next: 0, on } }

    fn forget(&mut self) { self.views = std::array::from_fn(|_| None); }

    /// The view for `words`, from `look` if it is not here. Null is not kept.
    unsafe fn find(&mut self, words: [u32; N], look: impl FnOnce() -> *mut c_void) -> *mut c_void {
        if let Some((_, view)) = self.views.iter().flatten().find(|v| v.0 == words) {
            return view.as_ptr();
        }
        let view = look();
        if self.on && !view.is_null() {
            self.views[self.next] = Some((words, RetainedPc::from_raw(view)));
            self.next = (self.next + 1) % self.views.len();
        }
        view
    }
}

/// Replays Xbox One CE-RAM resource packets from either an explicit
/// `SetFastResourcesFromBatch_Debug` batch or the context's inline CE ring.
unsafe fn replay_ce_packets(
    this: *mut c_void,
    p_batch: *const u8,
    size: u32,
    is_batch_api: bool,
) {
    if p_batch.is_null() || size < 4 {
        return;
    }
    thread_local! {
        /// Constants on their way from guest memory to a host buffer.
        static CB_BYTES: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
    }
    let mut cb_bytes = CB_BYTES.take();
    let inner = ctx_inner(this);
    let v2 = (*(this as *const D3D11ContextXObj)).abi_v2 != 0;
    let total = size as usize;
    let mut off = 0usize;
    let mut cb_binds = 0u32;
    let mut srv_binds = 0u32;
    let mut smp_binds = 0u32;
    let mut vb_binds = 0u32;
    // Deduplicate addressed-SRV uploads within one CE replay per (magic, template_srv, stage_bucket).
    let mut last_addr_srv: Option<(u64, *mut c_void, u32, *mut c_void)> = None;
    let immediate = ctx_recorder(this).is_none();
    let mut images = SeenViews::<8>::new(immediate);
    let mut buffers = SeenViews::<4>::new(immediate);
    while off + 4 <= total {
        let hdr = ptr::read_unaligned(p_batch.add(off) as *const u32);
        if hdr == 0 {
            break;
        }
        let ce_off = hdr & 0xFFFF;
        let dwords = ((hdr >> 16) & 0x0FFF) + 1;
        let payload_bytes = (dwords as usize) * 4;
        if off + 4 + payload_bytes > total {
            break;
        }
        let payload = p_batch.add(off + 4);
        // Verified Xbox One CE-RAM stage base table (stride 0x1370):
        // CS=0x0000, VS=0x1C40, HS=0x2FB0, DS=0x4320, GS=0x5690, PS=0x6A00, IA=0x7D70
        let (stage, base) = if ce_off < 0x1C40 {
            (5u32, 0x0000u32) // CS
        } else if ce_off < 0x2FB0 {
            (0u32, 0x1C40u32) // VS
        } else if ce_off < 0x4320 {
            (1u32, 0x2FB0u32) // HS
        } else if ce_off < 0x5690 {
            (2u32, 0x4320u32) // DS
        } else if ce_off < 0x6A00 {
            (3u32, 0x5690u32) // GS
        } else if ce_off < 0x7D70 {
            (4u32, 0x6A00u32) // PS
        } else {
            (6u32, 0x7D70u32) // IA
        };
        if stage <= 5 {
            let rel = ce_off - base;
            if rel < 0x0140 && payload_bytes >= 16 {
                let base_slot = rel / 0x10;
                let pc_cb_slot = match stage {
                    0 => 7,  // VS
                    1 => 62, // HS
                    2 => 66, // DS
                    3 => 22, // GS
                    4 => 16, // PS
                    _ => 71, // CS
                };
                let n_desc = (payload_bytes / 16).max(1);
                for di in 0..n_desc {
                    let p_desc = payload.add(di * 16);
                    let magic = ptr::read_unaligned(p_desc as *const u64);
                    let slot = base_slot + di as u32;
                    if magic == DESC_CB_MAGIC {
                        let cb_wrap = ptr::read_unaligned(p_desc.add(8) as *const u64) as *mut c_void;
                        if v2 && (slot as usize) < 14 {
                            (*(this as *mut D3D11ContextXV2Obj)).pending_cbs[stage as usize][slot as usize] =
                                PendingPlaceCb::EMPTY;
                        }
                        if is_live_child(cb_wrap) && child_kind_of(cb_wrap) == Some(ChildKind::Resource) {
                            let pc_cb = (*(cb_wrap as *const D3D11ChildObj)).inner;
                            if let Some(rec) = ctx_recorder(this) {
                                rec.cmds.push(RecCmd::BindCbSingle {
                                    pc_slot: pc_cb_slot,
                                    stage: stage as u8,
                                    slot,
                                    wrap: RetainedChild::from_raw(cb_wrap),
                                    pc: RetainedPc::from_raw(pc_cb),
                                });
                            } else {
                                sync_child_if_placement(inner, cb_wrap, ptr::null());
                                v2_shadow_cb_one(this, pc_cb_slot, slot, cb_wrap, pc_cb);
                                bind_raw_pc_slot(inner, pc_cb_slot, slot, pc_cb);
                            }
                            STAT_FAST_CB.fetch_add(1, Ordering::Relaxed);
                            cb_binds += 1;
                        }
                    } else if v2 && magic as u32 == DESC_PLACEMENT_CB && slot < 14 {
                        let len = (magic >> 32) as usize;
                        let va = ptr::read_unaligned(p_desc.add(8).cast::<usize>());
                        if !(16..=65536).contains(&len) || len % 16 != 0
                            || !seen_pages::read_constants(va, len, &mut cb_bytes)
                        {
                            continue;
                        }
                        let data = &cb_bytes[..len];
                        if let Some(rec) = ctx_recorder(this) {
                            rec.cmds.push(RecCmd::UploadAndBindDynamicCb {
                                stage: stage as u8, slot, data: data.to_vec(),
                            });
                            (*this.cast::<D3D11ContextXV2Obj>()).pending_cbs[stage as usize][slot as usize] =
                                PendingPlaceCb::EMPTY;
                        } else {
                            upload_and_bind_dynamic_cb_imm(this, stage as usize, slot as usize, data, None);
                        }
                        STAT_FAST_CB.fetch_add(1, Ordering::Relaxed);
                        cb_binds += 1;
                    } else if magic == 0 {
                        if v2 && (slot as usize) < 14 {
                            (*(this as *mut D3D11ContextXV2Obj)).pending_cbs[stage as usize][slot as usize] =
                                PendingPlaceCb::EMPTY;
                        }
                        if let Some(rec) = ctx_recorder(this) {
                            rec.cmds.push(RecCmd::BindRawSingle {
                                pc_slot: pc_cb_slot,
                                slot,
                                obj: RetainedPc(ptr::null_mut()),
                            });
                        } else {
                            v2_shadow_cb_one(this, pc_cb_slot, slot, ptr::null_mut(), ptr::null_mut());
                            bind_raw_pc_slot(inner, pc_cb_slot, slot, ptr::null_mut());
                        }
                        cb_binds += 1;
                    } else if v2 && slot < 14 {
                        // Raw GCN SQ_BUF_RSRC_WORD0..3 constant buffer descriptor.
                        let w0 = magic as u32;
                        let w1 = (magic >> 32) as u32;
                        let q1 = ptr::read_unaligned(p_desc.add(8) as *const u64);
                        let w2 = q1 as u32;
                        let va = (w0 as usize) | (((w1 & 0x0FFF) as usize) << 32);
                        let endian_swap = (w1 >> 14) & 3;
                        let stride = (w1 >> 16) & 0x3FFF;
                        let raw_len = if stride > 0 {
                            (w2 as usize).saturating_mul(stride as usize)
                        } else {
                            w2 as usize
                        };
                        let aligned_len = (raw_len + 15) & !15;
                        if va >= 0x10000
                            && raw_len > 0
                            && (16..=65536).contains(&aligned_len)
                            && seen_pages::read_constants(va, raw_len, &mut cb_bytes)
                        {
                            apply_gcn_endian_swap(&mut cb_bytes[..raw_len], endian_swap);
                            let data = &cb_bytes[..aligned_len];
                            if let Some(rec) = ctx_recorder(this) {
                                rec.cmds.push(RecCmd::UploadAndBindDynamicCb {
                                    stage: stage as u8,
                                    slot,
                                    data: data.to_vec(),
                                });
                                (*this.cast::<D3D11ContextXV2Obj>()).pending_cbs[stage as usize][slot as usize] =
                                    PendingPlaceCb::EMPTY;
                            } else {
                                upload_and_bind_dynamic_cb_imm(this, stage as usize, slot as usize, data, None);
                            }
                            STAT_FAST_CB.fetch_add(1, Ordering::Relaxed);
                            cb_binds += 1;
                            static RAW_CB_N: AtomicU32 = AtomicU32::new(0);
                            if RAW_CB_N.fetch_add(1, Ordering::Relaxed) < 6 {
                                crate::xlog_info!(
                                    "d3d11x: CE raw GCN CB stage={stage} slot={slot} va={va:#x} stride={stride} w2={w2} len={raw_len}"
                                );
                            }
                        } else {
                            static UNK_CB_N: AtomicU32 = AtomicU32::new(0);
                            if UNK_CB_N.fetch_add(1, Ordering::Relaxed) < 6 {
                                crate::xlog_info!(
                                    "d3d11x: CE CB unhandled stage={stage} slot={slot} q0={magic:#x} q1={q1:#x}"
                                );
                            }
                        }
                    }
                }
            } else if (0x0140..0x1140).contains(&rel) && payload_bytes >= 16 {
                let base_slot = (rel - 0x0140) / 0x20;
                let pc_srv_slot = match stage {
                    0 => 25, // VS
                    1 => 59, // HS
                    2 => 63, // DS
                    3 => 31, // GS
                    4 => 8,  // PS
                    _ => 67, // CS
                };
                let n_desc = (payload_bytes / 32).max(1);
                for di in 0..n_desc {
                    let p_desc = payload.add(di * 32);
                    let magic = ptr::read_unaligned(p_desc as *const u64);
                    let slot = base_slot + di as u32;
                    let pc_srv = ptr::read_unaligned(p_desc.add(8) as *const u64) as *mut c_void;
                    let bucket = addressed_srv_stage_bucket(stage);
                    let eff_pc_srv: Option<*mut c_void> = if is_srv_magic(magic) {
                        Some(pc_srv)
                    } else if let Some((lm, lp, lb, lbound)) = last_addr_srv {
                        if lm == magic && lp == pc_srv && lb == bucket {
                            Some(lbound)
                        } else if let Some(bound) = sync_addressed_srv_for_stage(this, inner, magic, pc_srv, stage, slot) {
                            last_addr_srv = Some((magic, pc_srv, bucket, bound));
                            Some(bound)
                        } else {
                            None
                        }
                    } else if let Some(bound) = sync_addressed_srv_for_stage(this, inner, magic, pc_srv, stage, slot) {
                        last_addr_srv = Some((magic, pc_srv, bucket, bound));
                        Some(bound)
                    } else {
                        None
                    };
                    if let Some(bind_srv) = eff_pc_srv {
                        if !is_live_pc_srv(bind_srv) {
                            continue;
                        }
                        let raw_aux = if is_srv_magic(magic) && payload_bytes >= di * 32 + 24 {
                            ptr::read_unaligned(p_desc.add(16) as *const u64) as *mut c_void
                        } else {
                            ptr::null_mut()
                        };
                        let aux_ptr = view_owner(raw_aux, bind_srv);
                        if let Some(rec) = ctx_recorder(this) {
                            rec.cmds.push(RecCmd::BindSrvSingle {
                                pc_slot: pc_srv_slot,
                                slot,
                                wrap: RetainedChild::from_raw(aux_ptr),
                                pc: RetainedPc::from_raw(bind_srv),
                            });
                        } else {
                            if !aux_ptr.is_null() && can_back_srv(aux_ptr) {
                                sync_child_if_placement(inner, aux_ptr, ptr::null());
                            }
                            if !constant_ring::keeps_buffer(this, pc_srv_slot, slot, bind_srv) {
                                v2_shadow_srv_one(this, pc_srv_slot, slot, bind_srv);
                                bind_raw_pc_slot(inner, pc_srv_slot, slot, bind_srv);
                            }
                        }
                        srv_binds += 1;
                    } else if magic == DESC_UAV_MAGIC {
                        let uav_srv = create_srv_from_pc_uav(this, pc_srv);
                        if !uav_srv.is_null() {
                            if let Some(rec) = ctx_recorder(this) {
                                rec.cmds.push(RecCmd::BindSrvSingle {
                                    pc_slot: pc_srv_slot,
                                    slot,
                                    wrap: RetainedChild(ptr::null_mut()),
                                    pc: RetainedPc::from_raw(uav_srv),
                                });
                            } else {
                                v2_shadow_srv_one(this, pc_srv_slot, slot, uav_srv);
                                bind_raw_pc_slot(inner, pc_srv_slot, slot, uav_srv);
                            }
                            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                                std::mem::transmute(pc_slot(uav_srv, 2));
                            rel(uav_srv);
                            srv_binds += 1;
                        }
                    } else if magic == 0 {
                        if let Some(rec) = ctx_recorder(this) {
                            rec.cmds.push(RecCmd::BindRawSingle {
                                pc_slot: pc_srv_slot,
                                slot,
                                obj: RetainedPc(ptr::null_mut()),
                            });
                        } else {
                            v2_shadow_srv_one(this, pc_srv_slot, slot, ptr::null_mut());
                            bind_raw_pc_slot(inner, pc_srv_slot, slot, ptr::null_mut());
                        }
                        srv_binds += 1;
                    } else if payload_bytes >= di * 32 + 16 {
                        // A console T# has bit 31 of its fourth dword set, a V# doesn't.
                        let is_image = payload_bytes >= di * 32 + 32
                            && ptr::read_unaligned(p_desc.add(12) as *const u32) >> 31 != 0;
                        let raw_srv = if is_image {
                            let words = ptr::read_unaligned(p_desc as *const [u32; 8]);
                            images.find(words, || get_or_create_raw_gcn_srv(this, inner, words))
                        } else {
                            let words = ptr::read_unaligned(p_desc as *const [u32; 4]);
                            buffers.find(words, || get_or_create_raw_gcn_buf_srv(this, inner, words))
                        };
                        if !raw_srv.is_null() {
                            if let Some(rec) = ctx_recorder(this) {
                                rec.cmds.push(RecCmd::BindSrvSingle {
                                    pc_slot: pc_srv_slot,
                                    slot,
                                    wrap: RetainedChild(ptr::null_mut()),
                                    pc: RetainedPc::from_raw(raw_srv),
                                });
                            } else {
                                v2_shadow_srv_one(this, pc_srv_slot, slot, raw_srv);
                                bind_raw_pc_slot(inner, pc_srv_slot, slot, raw_srv);
                            }
                            srv_binds += 1;
                        } else {
                            // An image that can't be made must not show the slot's previous image.
                            // Other unknown descriptors still leave the slot as it is.
                            if is_image {
                                if let Some(rec) = ctx_recorder(this) {
                                    rec.cmds.push(RecCmd::BindRawSingle {
                                        pc_slot: pc_srv_slot,
                                        slot,
                                        obj: RetainedPc(ptr::null_mut()),
                                    });
                                } else {
                                    v2_shadow_srv_one(this, pc_srv_slot, slot, ptr::null_mut());
                                    bind_raw_pc_slot(inner, pc_srv_slot, slot, ptr::null_mut());
                                }
                            }
                            static UNK_SRV_N: AtomicU32 = AtomicU32::new(0);
                            if UNK_SRV_N.fetch_add(1, Ordering::Relaxed) < 8 {
                                let w4 = ptr::read_unaligned(p_desc as *const [u32; 4]);
                                crate::xlog_info!(
                                    "d3d11x: CE SRV unhandled stage={stage} slot={slot} bytes={payload_bytes} w4={w4:08x?}"
                                );
                            }
                        }
                    }
                }
            } else if (0x1140..0x1240).contains(&rel) && payload_bytes >= 16 {
                let base_slot = (rel - 0x1140) / 0x10;
                let pc_smp_slot = match stage {
                    0 => 26, // VS
                    1 => 61, // HS
                    2 => 65, // DS
                    3 => 32, // GS
                    4 => 10, // PS
                    _ => 70, // CS
                };
                let n_desc = (payload_bytes / 16).max(1);
                for di in 0..n_desc {
                    let p_desc = payload.add(di * 16);
                    let magic = ptr::read_unaligned(p_desc as *const u64);
                    let slot = base_slot + di as u32;
                    if magic == DESC_SMP_MAGIC {
                        let pc_smp = ptr::read_unaligned(p_desc.add(8) as *const u64) as *mut c_void;
                        if let Some(rec) = ctx_recorder(this) {
                            rec.cmds.push(RecCmd::BindRawSingle {
                                pc_slot: pc_smp_slot,
                                slot,
                                obj: RetainedPc::from_raw(pc_smp),
                            });
                        } else {
                            bind_raw_pc_slot(inner, pc_smp_slot, slot, pc_smp);
                        }
                        smp_binds += 1;
                    } else if magic == 0 {
                        if let Some(rec) = ctx_recorder(this) {
                            rec.cmds.push(RecCmd::BindRawSingle {
                                pc_slot: pc_smp_slot,
                                slot,
                                obj: RetainedPc(ptr::null_mut()),
                            });
                        } else {
                            bind_raw_pc_slot(inner, pc_smp_slot, slot, ptr::null_mut());
                        }
                        smp_binds += 1;
                    } else {
                        // Raw GCN SQ_IMG_SAMP_WORD0..3 hardware sampler descriptor.
                        let words = ptr::read_unaligned(p_desc as *const [u32; 4]);
                        let pc_smp = get_or_create_raw_gcn_sampler(this, words);
                        if !pc_smp.is_null() {
                            if let Some(rec) = ctx_recorder(this) {
                                rec.cmds.push(RecCmd::BindRawSingle {
                                    pc_slot: pc_smp_slot,
                                    slot,
                                    obj: RetainedPc::from_raw(pc_smp),
                                });
                            } else {
                                bind_raw_pc_slot(inner, pc_smp_slot, slot, pc_smp);
                            }
                            smp_binds += 1;
                            static RAW_SMP_N: AtomicU32 = AtomicU32::new(0);
                            if RAW_SMP_N.fetch_add(1, Ordering::Relaxed) < 6 {
                                crate::xlog_info!(
                                    "d3d11x: CE raw GCN SMP stage={stage} slot={slot} w={words:08x?}"
                                );
                            }
                        } else {
                            static UNK_SMP_N: AtomicU32 = AtomicU32::new(0);
                            if UNK_SMP_N.fetch_add(1, Ordering::Relaxed) < 6 {
                                crate::xlog_info!(
                                    "d3d11x: CE SMP unhandled stage={stage} slot={slot} w={words:08x?}"
                                );
                            }
                        }
                    }
                }
            } else if stage == 5 && (0x1370..0x1B70).contains(&rel) && payload_bytes >= 16 {
                // CS UAV descriptors at CE-RAM base 0x1370 (32-byte slot stride, 16B SQ_BUF_RSRC or 32B view).
                // Binding one can change what a view has to show.
                images.forget();
                buffers.forget();
                let slot = (rel - 0x1370) / 0x20;
                if slot < 8 {
                    let q0 = ptr::read_unaligned(payload as *const u64);
                    let q1 = ptr::read_unaligned(payload.add(8) as *const u64);
                    if q0 == DESC_UAV_MAGIC {
                        if v2 {
                            let uav = &mut (*(this as *mut D3D11ContextXV2Obj)).ce_inline_uavs[slot as usize];
                            uav.active = false;
                            uav.fresh_seed = false;
                            uav.dispatch_armed = false;
                        }
                        let pc_uav = q1 as usize as *mut c_void;
                        if is_live_pc_srv(pc_uav) {
                            if let Some(rec) = ctx_recorder(this) {
                                rec.cmds.push(RecCmd::CSSetUavs {
                                    start: slot,
                                    uavs: vec![RetainedPc::from_raw(pc_uav)],
                                    init_counts: vec![0xFFFF_FFFF],
                                });
                            } else {
                                let init_cnt = 0xFFFF_FFFFu32;
                                let set_uav: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32) =
                                    std::mem::transmute(pc_slot(inner, 68));
                                set_uav(inner, slot, 1, &pc_uav, &init_cnt);
                            }
                            srv_binds += 1;
                        }
                    } else if q0 == 0 && q1 == 0 {
                        if v2 {
                            let uav = &mut (*(this as *mut D3D11ContextXV2Obj)).ce_inline_uavs[slot as usize];
                            uav.active = false;
                            uav.fresh_seed = false;
                            uav.dispatch_armed = false;
                        }
                        let null_uav: *mut c_void = ptr::null_mut();
                        let init_cnt = 0xFFFF_FFFFu32;
                        if let Some(rec) = ctx_recorder(this) {
                            rec.cmds.push(RecCmd::CSSetUavs {
                                start: slot,
                                uavs: vec![RetainedPc(ptr::null_mut())],
                                init_counts: vec![init_cnt],
                            });
                        } else {
                            let set_uav: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32) =
                                std::mem::transmute(pc_slot(inner, 68));
                            set_uav(inner, slot, 1, &null_uav, &init_cnt);
                        }
                        srv_binds += 1;
                    } else {
                        let w0 = q0 as u32;
                        let w1 = (q0 >> 32) as u32;
                        let w2 = q1 as u32;
                        let w3 = (q1 >> 32) as u32;
                        if (w3 >> 28) >= 8 {
                            // Image descriptor (32B); buffer UAV binding does not apply.
                            if v2 {
                                let uav = &mut (*(this as *mut D3D11ContextXV2Obj)).ce_inline_uavs[slot as usize];
                                uav.active = false;
                                uav.fresh_seed = false;
                                uav.dispatch_armed = false;
                            }
                            static IMG_UAV_N: AtomicU32 = AtomicU32::new(0);
                            if IMG_UAV_N.fetch_add(1, Ordering::Relaxed) < 8 {
                                crate::xlog_info!(
                                    "d3d11x: CE CS UAV skipped image descriptor slot={slot} type={}",
                                    w3 >> 28
                                );
                            }
                        } else {
                            let va = (w0 as usize) | (((w1 & 0x0FFF) as usize) << 32);
                            let stride = (w1 >> 16) & 0x3FFF;
                            if bind_ce_inline_uav(this, inner, slot, va, stride, w2) {
                                srv_binds += 1;
                            } else {
                                if v2 {
                                    let uav = &mut (*(this as *mut D3D11ContextXV2Obj)).ce_inline_uavs[slot as usize];
                                    uav.active = false;
                                    uav.fresh_seed = false;
                                    uav.dispatch_armed = false;
                                }
                                static UNK_UAV_N: AtomicU32 = AtomicU32::new(0);
                                if UNK_UAV_N.fetch_add(1, Ordering::Relaxed) < 8 {
                                    crate::xlog_info!(
                                        "d3d11x: CE CS UAV unhandled slot={slot} q0={q0:#x} q1={q1:#x}"
                                    );
                                }
                            }
                        }
                    }
                }
            } else if payload_bytes <= 4 {
                // Benign 1-dword CE NOP / padding packet.
            } else {
                static UNK_N: AtomicU32 = AtomicU32::new(0);
                if UNK_N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_info!(
                        "d3d11x: ResourceBatch unhandled stage={stage} ce_off={ce_off:#x} rel={rel:#x} bytes={payload_bytes}"
                    );
                }
            }
        } else {
            // Stage 6 (IA): Vertex Buffer descriptors at CE-RAM base 0x7D70 (16 bytes/slot).
            let rel = ce_off - base;
            if rel < 0x100 && payload_bytes >= 16 {
                let base_slot = rel / 0x10;
                let n_desc = (payload_bytes / 16).max(1);
                for di in 0..n_desc {
                    let slot = base_slot + di as u32;
                    if slot >= 16 {
                        break;
                    }
                    let p_desc = payload.add(di * 16);
                    let q0 = ptr::read_unaligned(p_desc as *const u64);
                    let q1 = ptr::read_unaligned(p_desc.add(8) as *const u64);
                    let cand_wrap = q1 as usize as *mut c_void;
                    let diff = q0.wrapping_sub(DESC_CB_MAGIC);
                    let is_wrapped_vb = (diff & 0xC000_FFFF_0000_0000) == 0
                        && is_live_child(cand_wrap)
                        && child_kind_of(cand_wrap) == Some(ChildKind::Resource);
                    if is_wrapped_vb {
                        // Retail inline IASetFastVertexBuffer copies [pVB + 0x20..+0x30]
                        // ([DESC_CB_MAGIC, vb_wrap]) and adds ((stride << 48) + byte_offset)
                        // to qword 0.
                        let stride = ((diff >> 48) & 0x3FFF) as u32;
                        let byte_off = (diff & 0xFFFF_FFFF) as u32;
                        let pc_vb = (*(cand_wrap as *const D3D11ChildObj)).inner;
                        if let Some(rec) = ctx_recorder(this) {
                            rec.cmds.push(RecCmd::IASetVertexBuffers {
                                start: slot,
                                wraps: vec![RetainedChild::from_raw(cand_wrap)],
                                pcs: vec![RetainedPc::from_raw(pc_vb)],
                                strides: vec![stride],
                                offsets: vec![byte_off],
                            });
                        } else {
                            sync_child_if_placement(inner, cand_wrap, ptr::null());
                            let set_vb: unsafe extern "system" fn(
                                *mut c_void,
                                u32,
                                u32,
                                *const *mut c_void,
                                *const u32,
                                *const u32,
                            ) = std::mem::transmute(pc_slot(inner, 18));
                            set_vb(inner, slot, 1, &pc_vb, &stride, &byte_off);
                        }
                        STAT_FAST_VB.fetch_add(1, Ordering::Relaxed);
                        vb_binds += 1;
                    } else if q0 == 0 && q1 == 0 {
                        let null_vb: *mut c_void = ptr::null_mut();
                        let zero = 0u32;
                        if let Some(rec) = ctx_recorder(this) {
                            rec.cmds.push(RecCmd::IASetVertexBuffers {
                                start: slot,
                                wraps: vec![RetainedChild(ptr::null_mut())],
                                pcs: vec![RetainedPc(ptr::null_mut())],
                                strides: vec![0],
                                offsets: vec![0],
                            });
                        } else {
                            let set_vb: unsafe extern "system" fn(
                                *mut c_void,
                                u32,
                                u32,
                                *const *mut c_void,
                                *const u32,
                                *const u32,
                            ) = std::mem::transmute(pc_slot(inner, 18));
                            set_vb(inner, slot, 1, &null_vb, &zero, &zero);
                        }
                        vb_binds += 1;
                    } else {
                        // Raw GCN SQ_BUF_RSRC_WORD0..3 placement vertex buffer descriptor:
                        // word0 = va[31:0], word1 = va[43:32] | swizzle[15:14] | stride[29:16],
                        // word2 = num_records.
                        let w0 = q0 as u32;
                        let w1 = (q0 >> 32) as u32;
                        let w2 = q1 as u32;
                        let va = (w0 as usize) | (((w1 & 0x0FFF) as usize) << 32);
                        let endian_swap = (w1 >> 14) & 3;
                        let stride = (w1 >> 16) & 0x3FFF;
                        let byte_len = if stride > 0 {
                            (w2 as usize).saturating_mul(stride as usize)
                        } else {
                            w2 as usize
                        };
                        if upload_and_bind_ce_inline_vb(this, inner, slot, va, byte_len, stride, endian_swap) {
                            vb_binds += 1;
                        }
                    }
                }
            } else if payload_bytes > 4 {
                static IA_UNK_N: AtomicU32 = AtomicU32::new(0);
                if IA_UNK_N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_info!(
                        "d3d11x: ResourceBatch unhandled stage={stage} ce_off={ce_off:#x} bytes={payload_bytes}"
                    );
                }
            }
        }
        off += 4 + payload_bytes;
    }
    CB_BYTES.set(cb_bytes);
    if is_batch_api {
        STAT_BATCH.fetch_add(1, Ordering::Relaxed);
        static BATCH_N: AtomicU32 = AtomicU32::new(0);
        let bn = BATCH_N.fetch_add(1, Ordering::Relaxed);
        if bn < 6 {
            crate::xlog_info!(
                "d3d11x: SetFastResourcesFromBatch_Debug(#{bn}, size={size} -> cbs={cb_binds}, srvs={srv_binds}, smps={smp_binds}, vbs={vb_binds})"
            );
        }
    } else if cb_binds > 0 || srv_binds > 0 || smp_binds > 0 || vb_binds > 0 {
        CE_RING_REPLAYED.store(true, Ordering::Relaxed);
        static CE_N: AtomicU32 = AtomicU32::new(0);
        let cn = CE_N.fetch_add(1, Ordering::Relaxed);
        if cn < 8 {
            crate::xlog_info!(
                "d3d11x: inline CE ring replay(#{cn}, size={size} -> cbs={cb_binds}, srvs={srv_binds}, smps={smp_binds}, vbs={vb_binds})"
            );
        }
    }
}

/// Replays Xbox One CE-RAM resource batches populated between `BeginResourceBatch` and
/// `EndResourceBatch` (`SetFastResourcesFromBatch_Debug`).
unsafe extern "system" fn ctx_set_fast_resources_from_batch_debug(
    this: *mut c_void,
    p_batch: *const u8,
    size: u32,
) {
    replay_ce_packets(this, p_batch, size, true);
}
unsafe extern "system" fn ctx_write_value_eop(this: *mut c_void, dst: *mut u32, val: u32, _flags: u32) {
    memexport::write_eop(this, dst as usize, val as u64, false);
}
unsafe extern "system" fn ctx_write_value_eop64(this: *mut c_void, dst: *mut u64, val: u64, _flags: u32) {
    memexport::write_eop(this, dst as usize, val, true);
}
unsafe extern "system" fn ctx_copy_mem_to_mem(_this: *mut c_void, dst: *mut u8, src: *const u8, sz: usize) {
    memexport::before_cpu_read_all();
    if !dst.is_null() && !src.is_null() && sz > 0 {
        ptr::copy(src, dst, sz);
    }
}
unsafe extern "system" fn ctx_fill_mem_u32(_this: *mut c_void, dst: *mut u32, sz: usize, val: u32) {
    memexport::before_cpu_read_all();
    if dst.is_null() || sz < 4 { return; }
    if gpu_fill::fill(dst, sz, val) {
        placement_uavs::filled(dst as usize, sz);
    } else {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            crate::xlog_warn!("d3d11x: cannot fill memory at {dst:p}, size {sz:#x}");
        }
    }
}
unsafe extern "system" fn ctx_clear_rtv_x(this: *mut c_void, rtv: *mut c_void, _flags: u32, rgba: *const f32) {
    if DIAG_TRACE_ACTIVE.load(Ordering::Relaxed) && !rgba.is_null() {
        let c = [*rgba, *rgba.add(1), *rgba.add(2), *rgba.add(3)];
        crate::xlog_info!(
            "d3d11x: DIAG ClearRTVx(imm, rtv=[{}], rgba={c:?})",
            diag_describe_view(unwrap_pc_child(rtv))
        );
    }
    if let Some(rec) = ctx_recorder(this) {
        let c = if !rgba.is_null() {
            [*rgba, *rgba.add(1), *rgba.add(2), *rgba.add(3)]
        } else {
            [0.0; 4]
        };
        rec.cmds.push(RecCmd::ClearRtv {
            rtv: RetainedPc::from_raw(unwrap_pc_child(rtv)),
            rgba: c,
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32) =
        std::mem::transmute(pc_slot(inner, 50));
    f(inner, unwrap_pc_child(rtv), rgba);
}

// Xbox One shader/draw adaptations (shared between ABI v1 and ABI v2):
unsafe extern "system" fn ctx_ps_set_shader(this: *mut c_void, ps: *mut c_void) {
    v2_record_shader_cb_sizes(this, 4, ps);
    if !ps.is_null() {
        STAT_PS.fetch_add(1, Ordering::Relaxed);
    }
    if let Some(rec) = ctx_recorder(this) {
        let (obj, views) = (RetainedPc::from_raw(unwrap_pc_child(ps)), export_skip::declared(ps));
        rec.cmds.push(RecCmd::SetShader { pc_slot: 9, obj, views });
        return;
    }
    constant_ring::set_shader(this, ctx_inner(this), 9, ps);
}
unsafe extern "system" fn ctx_vs_set_shader(this: *mut c_void, vs: *mut c_void) {
    v2_record_shader_cb_sizes(this, 0, vs);
    if !vs.is_null() {
        STAT_VS.fetch_add(1, Ordering::Relaxed);
    }
    if let Some(rec) = ctx_recorder(this) {
        let (obj, views) = (RetainedPc::from_raw(unwrap_pc_child(vs)), export_skip::declared(vs));
        rec.cmds.push(RecCmd::SetShader { pc_slot: 11, obj, views });
        return;
    }
    constant_ring::set_shader(this, ctx_inner(this), 11, vs);
}
unsafe extern "system" fn ctx_ia_set_input_layout(this: *mut c_void, il: *mut c_void) {
    if !il.is_null() {
        STAT_IL.fetch_add(1, Ordering::Relaxed);
    }
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::IASetInputLayout(RetainedPc::from_raw(unwrap_pc_child(il))));
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
        std::mem::transmute(pc_slot(inner, 17));
    f(inner, unwrap_pc_child(il));
}
unsafe extern "system" fn ctx_gs_set_shader(this: *mut c_void, gs: *mut c_void) {
    v2_record_shader_cb_sizes(this, 3, gs);
    if let Some(rec) = ctx_recorder(this) {
        let (obj, views) = (RetainedPc::from_raw(unwrap_pc_child(gs)), export_skip::declared(gs));
        rec.cmds.push(RecCmd::SetShader { pc_slot: 23, obj, views });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 23));
    constant_ring::note_geometry(this, 23, gs);
    f(inner, unwrap_pc_child(gs), ptr::null(), 0);
}
unsafe extern "system" fn ctx_hs_set_shader(this: *mut c_void, hs: *mut c_void) {
    v2_record_shader_cb_sizes(this, 1, hs);
    if let Some(rec) = ctx_recorder(this) {
        let (obj, views) = (RetainedPc::from_raw(unwrap_pc_child(hs)), export_skip::declared(hs));
        rec.cmds.push(RecCmd::SetShader { pc_slot: 60, obj, views });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 60));
    constant_ring::note_geometry(this, 60, hs);
    f(inner, unwrap_pc_child(hs), ptr::null(), 0);
}
unsafe extern "system" fn ctx_ds_set_shader(this: *mut c_void, ds: *mut c_void) {
    v2_record_shader_cb_sizes(this, 2, ds);
    if let Some(rec) = ctx_recorder(this) {
        let (obj, views) = (RetainedPc::from_raw(unwrap_pc_child(ds)), export_skip::declared(ds));
        rec.cmds.push(RecCmd::SetShader { pc_slot: 64, obj, views });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 64));
    constant_ring::note_geometry(this, 64, ds);
    f(inner, unwrap_pc_child(ds), ptr::null(), 0);
}
unsafe extern "system" fn ctx_cs_set_shader(this: *mut c_void, cs: *mut c_void) {
    v2_record_shader_cb_sizes(this, 5, cs);
    if let Some(rec) = ctx_recorder(this) {
        let v2 = (*this.cast::<D3D11ContextXObj>()).abi_v2 != 0;
        let views = if v2 { u64::from((*this.cast::<D3D11ContextXV2Obj>()).cs_uav_mask) } else { 0 };
        let obj = RetainedPc::from_raw(unwrap_pc_child(cs));
        rec.cmds.push(RecCmd::SetShader { pc_slot: 69, obj, views });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 69));
    f(inner, unwrap_pc_child(cs), ptr::null(), 0);
}
fn d3d11_dump_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("UCL_D3D11_DUMP").is_some())
}

#[inline]
fn d3d11_diag_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("UCL_D3D11_DIAG").ok().as_deref() == Some("1"))
}

static DIAG_TRACE_ACTIVE: AtomicBool = AtomicBool::new(false);
static CE_RING_REPLAYED: AtomicBool = AtomicBool::new(false);
static DIAG_1920_OM_ACTIVE: AtomicBool = AtomicBool::new(false);
static DIAG_VIDEO_OM_ACTIVE: AtomicBool = AtomicBool::new(false);
static DIAG_DUMP_COUNT: AtomicU32 = AtomicU32::new(0);
static DIAG_VIDEO_DUMP_COUNT: AtomicU32 = AtomicU32::new(0);
static DIAG_SUPPRESSED_1X1: AtomicU32 = AtomicU32::new(0);
static DIAG_PASS_DRAWS: AtomicU32 = AtomicU32::new(0);
static DIAG_PASS_DISPATCH: AtomicU32 = AtomicU32::new(0);
static DIAG_PASS_IDX: AtomicU32 = AtomicU32::new(0);
static DIAG_S154: AtomicU32 = AtomicU32::new(0);
static DIAG_S156: AtomicU32 = AtomicU32::new(0);
static DIAG_S158: AtomicU32 = AtomicU32::new(0);
static DIAG_S159: AtomicU32 = AtomicU32::new(0);
static DIAG_S159_NONNULL: AtomicU32 = AtomicU32::new(0);
static DIAG_S160: AtomicU32 = AtomicU32::new(0);
static DIAG_S160_NONNULL: AtomicU32 = AtomicU32::new(0);
static DIAG_S199: AtomicU32 = AtomicU32::new(0);
static DIAG_S200: AtomicU32 = AtomicU32::new(0);

unsafe fn diag_describe_view(pc_view: *mut c_void) -> String {
    if pc_view.is_null() {
        return "null".to_string();
    }
    let mut res: *mut c_void = ptr::null_mut();
    let get_res: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) =
        std::mem::transmute(pc_slot(pc_view, 7));
    get_res(pc_view, &mut res);
    if res.is_null() {
        return format!("view({:#x},res=null)", pc_view as usize);
    }
    let mut dim: u32 = 0;
    let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) =
        std::mem::transmute(pc_slot(res, 7));
    get_type(res, &mut dim);
    let out = if dim == 3 {
        let mut td: D3D11_TEXTURE2D_DESC = std::mem::zeroed();
        let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) =
            std::mem::transmute(pc_slot(res, 10));
        get_desc(res, &mut td);
        format!(
            "{}x{},fmt={},ms={},res={:#x}",
            td.Width, td.Height, td.Format.0, td.SampleDesc.Count, res as usize
        )
    } else {
        format!("dim={dim},res={:#x}", res as usize)
    };
    let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(res, 2));
    rel(res);
    out
}

unsafe fn diag_flush_pass(tag: &str) {
    let dr = DIAG_PASS_DRAWS.swap(0, Ordering::Relaxed);
    let dp = DIAG_PASS_DISPATCH.swap(0, Ordering::Relaxed);
    if dr > 0 || dp > 0 {
        let p = DIAG_PASS_IDX.load(Ordering::Relaxed);
        crate::xlog_info!("d3d11x: DIAG pass#{p} end ({tag}): draws={dr} dispatches={dp}");
    }
}

unsafe fn diag_log_om(
    num_rtvs: usize,
    pc_rtvs: *const *mut c_void,
    pc_dsv: *mut c_void,
    uav_start: u32,
    num_uavs: usize,
) {
    if !DIAG_TRACE_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    diag_flush_pass("om");
    let p = DIAG_PASS_IDX.fetch_add(1, Ordering::Relaxed) + 1;
    let mut rtv_desc = String::new();
    let n = if pc_rtvs.is_null() { 0 } else { num_rtvs.min(8) };
    for i in 0..n {
        let v = *pc_rtvs.add(i);
        if !v.is_null() {
            if !rtv_desc.is_empty() {
                rtv_desc.push_str(", ");
            }
            rtv_desc.push_str(&format!("rt{i}=[{}]", diag_describe_view(v)));
        }
    }
    let dsv_desc = diag_describe_view(pc_dsv);
    let is_main_1920 = rtv_desc.contains("1920x1080,fmt=26");
    let is_video_or_null = rtv_desc.contains("1920x1080,fmt=28") || (n > 0 && rtv_desc.is_empty());
    DIAG_1920_OM_ACTIVE.store(is_main_1920, Ordering::Relaxed);
    DIAG_VIDEO_OM_ACTIVE.store(is_video_or_null, Ordering::Relaxed);
    crate::xlog_info!(
        "d3d11x: DIAG pass#{p} OM(n_rt={n}, uav_start={uav_start}, n_uav={num_uavs}): {rtv_desc} dsv=[{dsv_desc}]"
    );
}

macro_rules! ctx_v2_diag_stub {
    ($name:ident, $slot:expr, $counter:ident) => {
        unsafe extern "system" fn $name(_: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize) -> HRESULT {
            let n = $counter.fetch_add(1, Ordering::Relaxed);
            if n < 8 {
                crate::xlog_info!(
                    "d3d11x: DIAG v2 slot[{}](#{n}, a1={a1:#x}, a2={a2:#x}, a3={a3:#x}, a4={a4:#x})",
                    $slot
                );
            }
            S_OK
        }
    };
}
ctx_v2_diag_stub!(ctx_v2_s154, 154, DIAG_S154);
ctx_v2_diag_stub!(ctx_v2_s156, 156, DIAG_S156);
ctx_v2_diag_stub!(ctx_v2_s158, 158, DIAG_S158);
ctx_v2_diag_stub!(ctx_v2_s199, 199, DIAG_S199);
ctx_v2_diag_stub!(ctx_v2_s200, 200, DIAG_S200);

unsafe fn dump_pc_draw_state(this: *mut c_void, draw_n: u64, count: u32, start: u32, base_vertex: i32) {
    let inner = ctx_inner(this);
    let rel = |p: *mut c_void| {
        if !p.is_null() {
            let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(p, 2));
            f(p);
        }
    };
    let mut vs: *mut c_void = ptr::null_mut();
    let mut ps: *mut c_void = ptr::null_mut();
    let mut il: *mut c_void = ptr::null_mut();
    let mut topo: u32 = 0;
    let mut n_cls: u32 = 0;
    let get_ps: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut *mut c_void, *mut u32) =
        std::mem::transmute(pc_slot(inner, 74));
    let get_vs: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut *mut c_void, *mut u32) =
        std::mem::transmute(pc_slot(inner, 76));
    let get_il: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 78));
    let get_topo: unsafe extern "system" fn(*mut c_void, *mut u32) =
        std::mem::transmute(pc_slot(inner, 83));
    get_ps(inner, &mut ps, ptr::null_mut(), &mut n_cls);
    get_vs(inner, &mut vs, ptr::null_mut(), &mut n_cls);
    get_il(inner, &mut il);
    get_topo(inner, &mut topo);

    let mut vbs = [ptr::null_mut(); 4];
    let mut strides = [0u32; 4];
    let mut offs = [0u32; 4];
    let get_vb: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void, *mut u32, *mut u32) =
        std::mem::transmute(pc_slot(inner, 79));
    let diagnostic = d3d11_diag_enabled();
    get_vb(inner, 0, if diagnostic { 4 } else { 1 }, vbs.as_mut_ptr(), strides.as_mut_ptr(), offs.as_mut_ptr());
    let vb0 = vbs[0];
    let stride0 = strides[0];
    let off0 = offs[0];

    let mut ib: *mut c_void = ptr::null_mut();
    let mut ib_fmt: u32 = 0;
    let mut ib_off: u32 = 0;
    let get_ib: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut u32, *mut u32) =
        std::mem::transmute(pc_slot(inner, 80));
    get_ib(inner, &mut ib, &mut ib_fmt, &mut ib_off);

    let mut vscb = [ptr::null_mut(); 4];
    let mut pscb = [ptr::null_mut(); 4];
    let mut pssrv = [ptr::null_mut(); 4];
    let mut pssmp = [ptr::null_mut(); 2];
    let get_vscb: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 72));
    let get_pssrv: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 73));
    let get_pssmp: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 75));
    let get_pscb: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 77));
    get_vscb(inner, 0, 4, vscb.as_mut_ptr());
    get_pscb(inner, 0, 4, pscb.as_mut_ptr());
    get_pssrv(inner, 0, 4, pssrv.as_mut_ptr());
    get_pssmp(inner, 0, 2, pssmp.as_mut_ptr());

    let mut rtvs = [ptr::null_mut(); 2];
    let mut dsv: *mut c_void = ptr::null_mut();
    let get_om: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 89));
    get_om(inner, 2, rtvs.as_mut_ptr(), &mut dsv);

    let mut rtv_wh = (0u32, 0u32, 0i32);
    if !rtvs[0].is_null() {
        let mut rres: *mut c_void = ptr::null_mut();
        let gr: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) = std::mem::transmute(pc_slot(rtvs[0], 7));
        gr(rtvs[0], &mut rres);
        if !rres.is_null() {
            let mut dim = 0u32;
            let gt: unsafe extern "system" fn(*mut c_void, *mut u32) = std::mem::transmute(pc_slot(rres, 7));
            gt(rres, &mut dim);
            if dim == 3 {
                let mut td: D3D11_TEXTURE2D_DESC = std::mem::zeroed();
                let gd: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) = std::mem::transmute(pc_slot(rres, 10));
                gd(rres, &mut td);
                rtv_wh = (td.Width, td.Height, td.Format.0);
            }
            rel(rres);
        }
    }

    let mut n_vp: u32 = 1;
    let mut vp = [0.0f32; 6];
    let get_vp: unsafe extern "system" fn(*mut c_void, *mut u32, *mut f32) =
        std::mem::transmute(pc_slot(inner, 95));
    get_vp(inner, &mut n_vp, vp.as_mut_ptr());

    let mut n_sc: u32 = 1;
    let mut sc = [0i32; 4];
    let get_sc: unsafe extern "system" fn(*mut c_void, *mut u32, *mut i32) =
        std::mem::transmute(pc_slot(inner, 96));
    get_sc(inner, &mut n_sc, sc.as_mut_ptr());

    let mut rs: *mut c_void = ptr::null_mut();
    let get_rs: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 94));
    get_rs(inner, &mut rs);
    let mut rs_words = [0u32; 10];
    if !rs.is_null() {
        let gd: unsafe extern "system" fn(*mut c_void, *mut u32) = std::mem::transmute(pc_slot(rs, 7));
        gd(rs, rs_words.as_mut_ptr());
    }

    let mut bs: *mut c_void = ptr::null_mut();
    let mut bf = [0.0f32; 4];
    let mut smask: u32 = 0;
    let get_bs: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut f32, *mut u32) =
        std::mem::transmute(pc_slot(inner, 91));
    get_bs(inner, &mut bs, bf.as_mut_ptr(), &mut smask);
    let mut bs_bytes = [0u8; 264];
    if !bs.is_null() {
        let gd: unsafe extern "system" fn(*mut c_void, *mut u8) = std::mem::transmute(pc_slot(bs, 7));
        gd(bs, bs_bytes.as_mut_ptr());
    }
    let rt0_blend_en = u32::from_le_bytes([bs_bytes[8], bs_bytes[9], bs_bytes[10], bs_bytes[11]]);
    let rt0_wmask = bs_bytes[36];

    let mut dss: *mut c_void = ptr::null_mut();
    let mut sref: u32 = 0;
    let get_dss: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut u32) =
        std::mem::transmute(pc_slot(inner, 92));
    get_dss(inner, &mut dss, &mut sref);
    let mut dss_words = [0u32; 16];
    if !dss.is_null() {
        let gd: unsafe extern "system" fn(*mut c_void, *mut u32) = std::mem::transmute(pc_slot(dss, 7));
        gd(dss, dss_words.as_mut_ptr());
    }

    if diagnostic {
        let mut pred: *mut c_void = ptr::null_mut();
        let mut pred_val: i32 = 0;
        let get_pred: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut i32) =
            std::mem::transmute(pc_slot(inner, 86));
        get_pred(inner, &mut pred, &mut pred_val);

        let sm_r = dss_words[4] & 0xFF;
        let sm_w = (dss_words[4] >> 8) & 0xFF;
        let s_ffunc = dss_words[8];
        let s_bfunc = dss_words[12];

        crate::xlog_info!(
            "d3d11x: DUMP DrawIdx(#{draw_n}, cnt={count}, start={start}, base={base_vertex}) vs={:#x} ps={:#x} il={:#x} topo={topo} vbs=[{:#x}(s={},o={}),{:#x}(s={},o={}),{:#x}(s={},o={}),{:#x}(s={},o={})] ib={:#x}(fmt={ib_fmt},o={ib_off}) rtv0={:#x}({}x{},fmt={}) dsv={:#x} vp({n_vp})=[{:.1},{:.1},{:.1},{:.1},{:.2},{:.2}] sc({n_sc})={sc:?} rs=(fill={},cull={},ccw={},clip={},scis={}) bs=(en={rt0_blend_en},wmask={rt0_wmask:#x},smask={smask:#x}) dss=(den={},dwm={},dfunc={},sen={},rm={sm_r:#x},wm={sm_w:#x},ff={s_ffunc},bf={s_bfunc},sref={sref}) pred=({:#x},{pred_val}) vscb=[{},{},{},{}] pscb=[{},{},{},{}] pssrv=[{},{},{},{}] pssmp=[{},{}]",
            vs as usize, ps as usize, il as usize,
            vbs[0] as usize, strides[0], offs[0],
            vbs[1] as usize, strides[1], offs[1],
            vbs[2] as usize, strides[2], offs[2],
            vbs[3] as usize, strides[3], offs[3],
            ib as usize,
            rtvs[0] as usize, rtv_wh.0, rtv_wh.1, rtv_wh.2, dsv as usize,
            vp[0], vp[1], vp[2], vp[3], vp[4], vp[5],
            rs_words[0], rs_words[1], rs_words[2], rs_words[6], rs_words[7],
            dss_words[0], dss_words[1], dss_words[2], dss_words[3] & 0xFF,
            pred as usize,
            (!vscb[0].is_null()) as u8, (!vscb[1].is_null()) as u8, (!vscb[2].is_null()) as u8, (!vscb[3].is_null()) as u8,
            (!pscb[0].is_null()) as u8, (!pscb[1].is_null()) as u8, (!pscb[2].is_null()) as u8, (!pscb[3].is_null()) as u8,
            (!pssrv[0].is_null()) as u8, (!pssrv[1].is_null()) as u8, (!pssrv[2].is_null()) as u8, (!pssrv[3].is_null()) as u8,
            (!pssmp[0].is_null()) as u8, (!pssmp[1].is_null()) as u8,
        );
        rel(pred);
    } else {
        crate::xlog_info!(
            "d3d11x: DUMP DrawIdx(#{draw_n}, cnt={count}, start={start}, base={base_vertex}) vs={:#x} ps={:#x} il={:#x} topo={topo} vb0={:#x}(s={stride0},o={off0}) ib={:#x}(fmt={ib_fmt},o={ib_off}) rtv0={:#x}({}x{},fmt={}) dsv={:#x} vp({n_vp})=[{:.1},{:.1},{:.1},{:.1},{:.2},{:.2}] sc({n_sc})={sc:?} rs=(fill={},cull={},ccw={},clip={},scis={}) bs=(en={rt0_blend_en},wmask={rt0_wmask:#x},smask={smask:#x}) dss=(den={},dwm={},dfunc={}) vscb=[{},{},{},{}] pscb=[{},{},{},{}] pssrv=[{},{},{},{}] pssmp=[{},{}]",
            vs as usize, ps as usize, il as usize,
            vb0 as usize, ib as usize,
            rtvs[0] as usize, rtv_wh.0, rtv_wh.1, rtv_wh.2, dsv as usize,
            vp[0], vp[1], vp[2], vp[3], vp[4], vp[5],
            rs_words[0], rs_words[1], rs_words[2], rs_words[6], rs_words[7],
            dss_words[0], dss_words[1], dss_words[2],
            (!vscb[0].is_null()) as u8, (!vscb[1].is_null()) as u8, (!vscb[2].is_null()) as u8, (!vscb[3].is_null()) as u8,
            (!pscb[0].is_null()) as u8, (!pscb[1].is_null()) as u8, (!pscb[2].is_null()) as u8, (!pscb[3].is_null()) as u8,
            (!pssrv[0].is_null()) as u8, (!pssrv[1].is_null()) as u8, (!pssrv[2].is_null()) as u8, (!pssrv[3].is_null()) as u8,
            (!pssmp[0].is_null()) as u8, (!pssmp[1].is_null()) as u8,
        );

        if (*(this as *const D3D11ContextXObj)).abi_v2 != 0 {
            let v2 = &*(this as *const D3D11ContextXV2Obj);
            if v2.bound_ib.base_va != 0 && readable_cpu_bytes(v2.bound_ib.base_va as *const c_void) >= (start as usize + 6) * 2 {
                let p = (v2.bound_ib.base_va as *const u16).add(start as usize);
                let idx = [*p, *p.add(1), *p.add(2), *p.add(3), *p.add(4), *p.add(5)];
                crate::xlog_info!("d3d11x: DUMP IB[start={start}]={idx:?}");
            }
            if v2.bound_vbs[0].base_va != 0 && stride0 >= 12 {
                let byte_off = (base_vertex.max(0) as usize) * (stride0 as usize);
                let p_va = (v2.bound_vbs[0].base_va + byte_off) as *const c_void;
                if readable_cpu_bytes(p_va) >= (stride0 as usize) * 4 {
                    let mut verts = String::new();
                    for vi in 0..4usize {
                        let fp = (v2.bound_vbs[0].base_va + byte_off + vi * stride0 as usize) as *const f32;
                        verts.push_str(&format!("v{vi}=({:.3},{:.3},{:.3}) ", *fp, *fp.add(1), *fp.add(2)));
                    }
                    crate::xlog_info!("d3d11x: DUMP VB0[base={base_vertex}] {verts}");
                }
            }
        }
    }

    // Synchronous GPU readback is reserved for explicit diagnostics.
    let pc_dev = if diagnostic {
        unwrap_pc_device((*(this as *const D3D11ContextXObj)).dev_wrapper)
    } else {
        ptr::null_mut()
    };
    if !pc_dev.is_null() {
        let read_gpu_buf = |pc_buf: *mut c_void, byte_off: u32, len: u32| -> Option<(u32, Vec<u8>)> {
            if pc_buf.is_null() || len == 0 {
                return None;
            }
            let mut bd: D3D11_BUFFER_DESC = std::mem::zeroed();
            let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
                std::mem::transmute(pc_slot(pc_buf, 10));
            get_desc(pc_buf, &mut bd);
            if byte_off >= bd.ByteWidth {
                return Some((bd.ByteWidth, Vec::new()));
            }
            let copy_len = len.min(bd.ByteWidth - byte_off);
            let mut sd = D3D11_BUFFER_DESC::default();
            sd.ByteWidth = copy_len.max(16);
            sd.Usage = windows::Win32::Graphics::Direct3D11::D3D11_USAGE_STAGING;
            sd.CPUAccessFlags = 0x20000; // D3D11_CPU_ACCESS_READ
            let create_buf: unsafe extern "system" fn(*mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(pc_slot(pc_dev, 3));
            let mut stg: *mut c_void = ptr::null_mut();
            if create_buf(pc_dev, &sd, ptr::null(), &mut stg) < 0 || stg.is_null() {
                return None;
            }
            let sbox = D3D11BoxRaw { left: byte_off, top: 0, front: 0, right: byte_off + copy_len, bottom: 1, back: 1 };
            let copy_sub: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, *mut c_void, u32, *const D3D11BoxRaw) =
                std::mem::transmute(pc_slot(inner, 46));
            copy_sub(inner, stg, 0, 0, 0, 0, pc_buf, 0, &sbox);
            let mut mapped = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
            let map_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
                std::mem::transmute(pc_slot(inner, 14));
            let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
                std::mem::transmute(pc_slot(inner, 15));
            let mut out = Vec::new();
            if map_fn(inner, stg, 0, 1, 0, &mut mapped) >= 0 && !mapped.p_data.is_null() {
                out.extend_from_slice(std::slice::from_raw_parts(mapped.p_data, copy_len as usize));
                unmap_fn(inner, stg, 0);
            }
            rel(stg);
            Some((bd.ByteWidth, out))
        };
        for ci in 0..4usize {
            if let Some((bw, bytes)) = read_gpu_buf(vscb[ci], 0, 64) {
                let nz = bytes.iter().filter(|&&b| b != 0).count();
                let mut fs = [0.0f32; 8];
                for fi in 0..8usize {
                    if bytes.len() >= (fi + 1) * 4 {
                        fs[fi] = f32::from_le_bytes([bytes[fi*4], bytes[fi*4+1], bytes[fi*4+2], bytes[fi*4+3]]);
                    }
                }
                crate::xlog_info!("d3d11x: DUMP GPU VSCB[{ci}](bw={bw}, nz={nz}/64): {fs:.3?}");
            }
        }
        let idx_sz = if ib_fmt == 42 { 4u32 } else { 2u32 };
        let ib_byte_off = ib_off.saturating_add(start.saturating_mul(idx_sz));
        if let Some((bw, bytes)) = read_gpu_buf(ib, ib_byte_off, 6 * idx_sz) {
            let mut idxs = [0u32; 6];
            for ii in 0..6usize {
                if idx_sz == 4 && bytes.len() >= (ii + 1) * 4 {
                    idxs[ii] = u32::from_le_bytes([bytes[ii*4], bytes[ii*4+1], bytes[ii*4+2], bytes[ii*4+3]]);
                } else if idx_sz == 2 && bytes.len() >= (ii + 1) * 2 {
                    idxs[ii] = u16::from_le_bytes([bytes[ii*2], bytes[ii*2+1]]) as u32;
                }
            }
            crate::xlog_info!("d3d11x: DUMP GPU IB(bw={bw}, byte_off={ib_byte_off}): {idxs:?}");
        }
        if let Some((bw, bytes)) = read_gpu_buf(vb0, off0, 32) {
            let nz = bytes.iter().filter(|&&b| b != 0).count();
            crate::xlog_info!("d3d11x: DUMP GPU VB0(bw={bw}, off={off0}, nz={nz}/32): {:02x?}", &bytes[..bytes.len().min(16)]);
        }
        if DIAG_VIDEO_OM_ACTIVE.load(Ordering::Relaxed) || DIAG_TRACE_ACTIVE.load(Ordering::Relaxed) {
            for si in 0..4usize {
                if !pssrv[si].is_null() {
                    crate::xlog_info!("d3d11x: DUMP GPU PSSRV[{si}]=[{}]", diag_describe_view(pssrv[si]));
                }
            }
            for ci in 0..2usize {
                if let Some((bw, bytes)) = read_gpu_buf(pscb[ci], 0, 64) {
                    let nz = bytes.iter().filter(|&&b| b != 0).count();
                    let mut fs = [0.0f32; 8];
                    for fi in 0..8usize {
                        if bytes.len() >= (fi + 1) * 4 {
                            fs[fi] = f32::from_le_bytes([bytes[fi*4], bytes[fi*4+1], bytes[fi*4+2], bytes[fi*4+3]]);
                        }
                    }
                    crate::xlog_info!("d3d11x: DUMP GPU PSCB[{ci}](bw={bw}, nz={nz}/64): {fs:.3?}");
                }
            }
        }
    }

    rel(vs); rel(ps); rel(il); rel(ib); rel(rs); rel(bs); rel(dss); rel(dsv);
    for p in vbs { rel(p); }
    for p in vscb { rel(p); }
    for p in pscb { rel(p); }
    for p in pssrv { rel(p); }
    for p in pssmp { rel(p); }
    for p in rtvs { rel(p); }
}

unsafe extern "system" fn ctx_draw_indexed(this: *mut c_void, start_and_count: u64, base_vertex: i32) {
    // Xbox One packs (IndexCount << 32) | StartIndexLocation in both v1 and v2.
    let start = (start_and_count & 0xFFFF_FFFF) as u32;
    let count = (start_and_count >> 32) as u32;
    ctx_sync_v2_topology(this);
    v2_flush_pending_cbs(this);
    let vertex_end = ctx_sync_pending_indexed(this, count, start, base_vertex, 0);
    flush_dirty_ranges(this, vertex_end);
    let n = STAT_DRAW_IDX.fetch_add(1, Ordering::Relaxed);
    if n < 5 {
        crate::xlog_info!("d3d11x: DrawIndexed(#{n}, count={count}, start={start}, base={base_vertex})");
    }
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::DrawIndexed { count, start, base_vertex });
        return;
    }
    let inner = ctx_inner(this);
    constant_ring::refresh_ctx(this, inner);
    if DIAG_TRACE_ACTIVE.load(Ordering::Relaxed) {
        let pass_d = DIAG_PASS_DRAWS.fetch_add(1, Ordering::Relaxed);
        if pass_d < 3 {
            DIAG_DUMP_COUNT.fetch_add(1, Ordering::Relaxed);
            dump_pc_draw_state(this, n, count, start, base_vertex);
        } else if DIAG_VIDEO_OM_ACTIVE.load(Ordering::Relaxed) {
            let vn = DIAG_VIDEO_DUMP_COUNT.fetch_add(1, Ordering::Relaxed);
            if vn < 4 {
                dump_pc_draw_state(this, n, count, start, base_vertex);
            }
        }
    }
    if d3d11_dump_enabled() && matches!(n, 0 | 1 | 3 | 10 | 100 | 500) {
        dump_pc_draw_state(this, n, count, start, base_vertex);
    }
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, i32) = std::mem::transmute(pc_slot(inner, 12));
    if d3d11_diag_enabled() {
        let pt = if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
            let t = (*(this as *const D3D11ContextXV2Obj)).udm_topology;
            if t <= 64 { t as u32 } else { ((t >> 41) & 0x3F) as u32 }
        } else { 0 };
        memexport::diag_draw(this, inner, "DrawIndexed", [count, 1, start, base_vertex as u32], pt);
    }
    // Desktop D3D11 has no quad or fan primitives, so those draw through a triangle list.
    let expanded = primitives::bind_expanded(this, inner, count, start);
    let (count, start) = expanded.as_ref().map_or((count, start), |e| (e.count, 0));
    let exports = memexport::begin(this, inner);
    f(inner, count, start, base_vertex);
    memexport::finish(this, inner, exports, [count, 1, start, base_vertex as u32]);
    if let Some(expanded) = expanded {
        expanded.restore(inner);
    }
}
unsafe extern "system" fn ctx_draw(this: *mut c_void, vertex_count: u32, start_vertex: u32) {
    ctx_sync_v2_topology(this);
    v2_flush_pending_cbs(this);
    ctx_sync_pending_non_indexed(this, vertex_count, start_vertex, 0);
    ctx_flush_dirty_placement_buffers(this);
    let n = STAT_DRAW.fetch_add(1, Ordering::Relaxed);
    if n < 5 {
        crate::xlog_info!("d3d11x: Draw(#{n}, verts={vertex_count}, start={start_vertex})");
    }
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::Draw { count: vertex_count, start: start_vertex });
        return;
    }
    let inner = ctx_inner(this);
    let diag = DIAG_TRACE_ACTIVE.load(Ordering::Relaxed) || d3d11_dump_enabled() || d3d11_diag_enabled();
    let late = !diag && export_skip::may_skip(this, vertex_count);
    if !late { constant_ring::refresh_ctx(this, inner); }
    if DIAG_TRACE_ACTIVE.load(Ordering::Relaxed) {
        let pass_d = DIAG_PASS_DRAWS.fetch_add(1, Ordering::Relaxed);
        if pass_d < 3 {
            DIAG_DUMP_COUNT.fetch_add(1, Ordering::Relaxed);
            dump_pc_draw_state(this, n, vertex_count, start_vertex, 0);
        } else if DIAG_VIDEO_OM_ACTIVE.load(Ordering::Relaxed) {
            let vn = DIAG_VIDEO_DUMP_COUNT.fetch_add(1, Ordering::Relaxed);
            if vn < 4 {
                dump_pc_draw_state(this, n, vertex_count, start_vertex, 0);
            }
        }
    }
    if d3d11_dump_enabled() {
        let dump_now = (matches!(n, 0 | 1 | 2 | 5 | 50) && d3d11_diag_enabled()) || {
            static CE_DUMP_N: AtomicU32 = AtomicU32::new(0);
            CE_RING_REPLAYED.load(Ordering::Relaxed) && CE_DUMP_N.fetch_add(1, Ordering::Relaxed) < 24
        };
        if dump_now {
            dump_pc_draw_state(this, n, vertex_count, start_vertex, 0);
        }
    }
    if d3d11_diag_enabled() {
        let pt = if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
            let t = (*(this as *const D3D11ContextXV2Obj)).udm_topology;
            if t <= 64 { t as u32 } else { ((t >> 41) & 0x3F) as u32 }
        } else { 0 };
        memexport::diag_draw(this, inner, "Draw", [vertex_count, 1, start_vertex, 0], pt);
    }
    let Err(peeked) = (if late {
        export_skip::repeats_late(this, inner, vertex_count, start_vertex)
    } else {
        export_skip::repeats(this, inner, vertex_count, start_vertex).map_err(|r| r.map(|r| (r, 0)))
    }) else { return };
    let registers = if late {
        #[cfg(test)]
        memexport::run_after_peek();
        constant_ring::refresh_ctx(this, inner);
        let uploaded = memexport::current_vertex_registers(inner);
        if uploaded.as_ref() != peeked.as_ref() {
            export_skip::forget_pending(this);
        }
        uploaded.map(|(regs, _)| regs)
    } else {
        peeked.map(|(regs, _)| regs)
    };
    let exports = memexport::begin_decoded(this, inner, registers);
    let mut drew_expanded = false;
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
        let udm_topo = (*(this as *const D3D11ContextXV2Obj)).udm_topology;
        if udm_topo > 64 {
            let pt = ((udm_topo >> 41) & 0x3F) as u32;
            if pt == 19 && vertex_count >= 4 {
                // DI_PT_QUADLIST: expand each 4-vertex quad into 2 triangles (0,1,2, 0,2,3)
                // using a cached device-scoped R32_UINT index buffer.
                drew_expanded = draw_quadlist_indexed(this, inner, vertex_count, start_vertex);
            } else if pt == 5 && vertex_count >= 3 {
                // DI_PT_TRIFAN: expand N-vertex triangle fan into (N-2) triangles
                // (0,1,2), (0,2,3), ..., (0,N-2,N-1) using a cached R32_UINT index buffer.
                drew_expanded = draw_trifan_indexed(this, inner, vertex_count, start_vertex);
            }
        }
    }
    if !drew_expanded {
        let f: unsafe extern "system" fn(*mut c_void, u32, u32) = std::mem::transmute(pc_slot(inner, 13));
        f(inner, vertex_count, start_vertex);
    }
    let left = memexport::finish(this, inner, exports, [vertex_count, 1, start_vertex, 0]);
    export_skip::ran(this, left);
}

unsafe fn draw_quadlist_indexed(
    this: *mut c_void,
    inner: *mut c_void,
    vertex_count: u32,
    start_vertex: u32,
) -> bool {
    static QUAD_IBS: OnceLock<Mutex<HashMap<usize, (usize, u32)>>> = OnceLock::new();
    let num_quads = vertex_count / 4;
    if num_quads == 0 {
        return false;
    }
    let dev_wrapper = (*(this as *const D3D11ContextXObj)).dev_wrapper;
    if dev_wrapper.is_null() {
        return false;
    }
    let pc_dev = unwrap_pc_device(dev_wrapper);
    if pc_dev.is_null() {
        return false;
    }
    let cache = QUAD_IBS.get_or_init(|| Mutex::new(HashMap::new()));
    let quad_ib: *mut c_void = {
        let g = cache.lock().unwrap();
        if let Some(&(ib, cap_quads)) = g.get(&(pc_dev as usize)) {
            if cap_quads >= num_quads {
                ib as *mut c_void
            } else {
                ptr::null_mut()
            }
        } else {
            ptr::null_mut()
        }
    };
    let quad_ib = if !quad_ib.is_null() {
        quad_ib
    } else {
        let cap_quads = num_quads.next_power_of_two().max(1024);
        let mut indices = Vec::with_capacity((cap_quads as usize) * 6);
        for q in 0..cap_quads {
            let b = q * 4;
            indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: (indices.len() * 4) as u32,
            Usage: D3D11_USAGE_IMMUTABLE,
            BindFlags: 0x2, // D3D11_BIND_INDEX_BUFFER
            CPUAccessFlags: 0,
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        let init = D3D11_SUBRESOURCE_DATA {
            pSysMem: indices.as_ptr().cast(),
            SysMemPitch: 0,
            SysMemSlicePitch: 0,
        };
        let create_buf: unsafe extern "system" fn(
            *mut c_void, *const D3D11_BUFFER_DESC, *const D3D11_SUBRESOURCE_DATA, *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 3));
        let mut new_ib: *mut c_void = ptr::null_mut();
        let hr = create_buf(pc_dev, &desc, &init, &mut new_ib);
        if hr < 0 || new_ib.is_null() {
            return false;
        }
        let old_ib = {
            let mut g = cache.lock().unwrap();
            g.insert(pc_dev as usize, (new_ib as usize, cap_quads)).map(|(old, _)| old as *mut c_void)
        };
        if let Some(old) = old_ib {
            if !old.is_null() {
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(old, 2));
                rel(old);
            }
        }
        new_ib
    };
    // Save current IB, bind quad IB, draw indexed triangles, restore previous IB.
    let get_ib: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut u32, *mut u32) =
        std::mem::transmute(pc_slot(inner, 80));
    let set_ib: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) =
        std::mem::transmute(pc_slot(inner, 19));
    let draw_idx: unsafe extern "system" fn(*mut c_void, u32, u32, i32) =
        std::mem::transmute(pc_slot(inner, 12));
    let mut prev_ib: *mut c_void = ptr::null_mut();
    let mut prev_fmt: u32 = 0;
    let mut prev_off: u32 = 0;
    get_ib(inner, &mut prev_ib, &mut prev_fmt, &mut prev_off);
    set_ib(inner, quad_ib, 42 /* DXGI_FORMAT_R32_UINT */, 0);
    draw_idx(inner, num_quads * 6, 0, start_vertex as i32);
    set_ib(inner, prev_ib, prev_fmt, prev_off);
    if !prev_ib.is_null() {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(prev_ib, 2));
        rel(prev_ib);
    }
    true
}

fn build_trifan_indices(cap_tris: u32) -> Vec<u32> {
    let mut indices = Vec::with_capacity((cap_tris as usize) * 3);
    for t in 0..cap_tris {
        indices.extend_from_slice(&[0, t + 1, t + 2]);
    }
    indices
}

unsafe fn draw_trifan_indexed(
    this: *mut c_void,
    inner: *mut c_void,
    vertex_count: u32,
    start_vertex: u32,
) -> bool {
    static FAN_IBS: OnceLock<Mutex<HashMap<usize, (usize, u32)>>> = OnceLock::new();
    let num_tris = vertex_count.saturating_sub(2);
    if num_tris == 0 {
        return false;
    }
    let dev_wrapper = (*(this as *const D3D11ContextXObj)).dev_wrapper;
    if dev_wrapper.is_null() {
        return false;
    }
    let pc_dev = unwrap_pc_device(dev_wrapper);
    if pc_dev.is_null() {
        return false;
    }
    let cache = FAN_IBS.get_or_init(|| Mutex::new(HashMap::new()));
    let fan_ib: *mut c_void = {
        let g = cache.lock().unwrap();
        if let Some(&(ib, cap_tris)) = g.get(&(pc_dev as usize)) {
            if cap_tris >= num_tris {
                ib as *mut c_void
            } else {
                ptr::null_mut()
            }
        } else {
            ptr::null_mut()
        }
    };
    let fan_ib = if !fan_ib.is_null() {
        fan_ib
    } else {
        let cap_tris = num_tris.next_power_of_two().max(1024);
        let indices = build_trifan_indices(cap_tris);
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: (indices.len() * 4) as u32,
            Usage: D3D11_USAGE_IMMUTABLE,
            BindFlags: 0x2, // D3D11_BIND_INDEX_BUFFER
            CPUAccessFlags: 0,
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        let init = D3D11_SUBRESOURCE_DATA {
            pSysMem: indices.as_ptr().cast(),
            SysMemPitch: 0,
            SysMemSlicePitch: 0,
        };
        let create_buf: unsafe extern "system" fn(
            *mut c_void, *const D3D11_BUFFER_DESC, *const D3D11_SUBRESOURCE_DATA, *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 3));
        let mut new_ib: *mut c_void = ptr::null_mut();
        let hr = create_buf(pc_dev, &desc, &init, &mut new_ib);
        if hr < 0 || new_ib.is_null() {
            return false;
        }
        let old_ib = {
            let mut g = cache.lock().unwrap();
            g.insert(pc_dev as usize, (new_ib as usize, cap_tris)).map(|(old, _)| old as *mut c_void)
        };
        if let Some(old) = old_ib {
            if !old.is_null() {
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(old, 2));
                rel(old);
            }
        }
        new_ib
    };
    let get_ib: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut u32, *mut u32) =
        std::mem::transmute(pc_slot(inner, 80));
    let set_ib: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) =
        std::mem::transmute(pc_slot(inner, 19));
    let draw_idx: unsafe extern "system" fn(*mut c_void, u32, u32, i32) =
        std::mem::transmute(pc_slot(inner, 12));
    let mut prev_ib: *mut c_void = ptr::null_mut();
    let mut prev_fmt: u32 = 0;
    let mut prev_off: u32 = 0;
    get_ib(inner, &mut prev_ib, &mut prev_fmt, &mut prev_off);
    set_ib(inner, fan_ib, 42 /* DXGI_FORMAT_R32_UINT */, 0);
    draw_idx(inner, num_tris * 3, 0, start_vertex as i32);
    set_ib(inner, prev_ib, prev_fmt, prev_off);
    if !prev_ib.is_null() {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(prev_ib, 2));
        rel(prev_ib);
    }
    true
}
unsafe extern "system" fn ctx_map(
    this: *mut c_void,
    res: *mut c_void,
    subresource: u32,
    map_type: u32,
    map_flags: u32,
    mapped: *mut c_void,
) -> HRESULT {
    let pc_res = unwrap_pc_child(res);
    if pc_res.is_null() {
        STAT_MAP_ERR.fetch_add(1, Ordering::Relaxed);
        static NULL_N: AtomicU32 = AtomicU32::new(0);
        if NULL_N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!("d3d11x: Map(res=NULL, sub={subresource}, type={map_type}) -> E_INVALIDARG");
        }
        return E_INVALIDARG;
    }
    if let Some(rec) = ctx_recorder(this) {
        if mapped.is_null() {
            return E_POINTER;
        }
        let mut dim: u32 = 0;
        let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) =
            std::mem::transmute(pc_slot(pc_res, 7));
        get_type(pc_res, &mut dim);
        let (size, row_pitch, depth_pitch, is_tex2d) = if dim == 1 {
            let mut desc: D3D11_BUFFER_DESC = std::mem::zeroed();
            let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
                std::mem::transmute(pc_slot(pc_res, 10));
            get_desc(pc_res, &mut desc);
            let sz = (desc.ByteWidth as usize).max(16);
            (sz, desc.ByteWidth, desc.ByteWidth, false)
        } else if dim == 3 {
            let mut desc: D3D11_TEXTURE2D_DESC = std::mem::zeroed();
            let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) =
                std::mem::transmute(pc_slot(pc_res, 10));
            get_desc(pc_res, &mut desc);
            let mips = desc.MipLevels.max(1);
            let mip = subresource % mips;
            let mw = (desc.Width >> mip).max(1) as usize;
            let mh = (desc.Height >> mip).max(1) as usize;
            let (elem_log2, blk) = crate::hle::xg::element(desc.Format.0 as u32).unwrap_or((2, 1));
            let bpe = 1usize << elem_log2;
            let blk = (blk as usize).max(1);
            let rp = ((mw + blk - 1) / blk) * bpe;
            let rows = (mh + blk - 1) / blk;
            let sz = (rp * rows).max(16);
            (sz, rp as u32, sz as u32, true)
        } else {
            (65536, 65536, 65536, false)
        };
        let mut data = vec![0u8; size];
        let out = &mut *(mapped as *mut D3D11MappedSubresourceRaw);
        out.p_data = data.as_mut_ptr();
        out.row_pitch = row_pitch;
        out.depth_pitch = depth_pitch;
        rec.active_maps.push(ActiveDeferredMap {
            pc_res,
            subresource,
            map_type,
            row_pitch,
            is_tex2d,
            data,
        });
        STAT_MAP_OK.fetch_add(1, Ordering::Relaxed);
        return S_OK;
    }
    if matches!(map_type, 4 | 5) {
        memexport::flush_views(this);
    } else {
        memexport::flush_all(this);
    }
    let inner = ctx_inner(this);
    let pc_flags = map_flags & 0x0010_0000; // only D3D11_MAP_FLAG_DO_NOT_WAIT is valid on PC
    if pc_flags & 0x0010_0000 != 0 {
        memexport::submit(this, false);
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 14));
    let hr = f(inner, pc_res, subresource, map_type, pc_flags, mapped);
    if hr >= 0 {
        STAT_MAP_OK.fetch_add(1, Ordering::Relaxed);
    } else {
        STAT_MAP_ERR.fetch_add(1, Ordering::Relaxed);
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!("d3d11x: Map(sub={subresource}, type={map_type}, flags={map_flags:#x}->{pc_flags:#x}) -> hr={:#x}", hr as u32);
        }
    }
    hr
}
unsafe extern "system" fn ctx_unmap(this: *mut c_void, res: *mut c_void, subresource: u32) {
    let pc_res = unwrap_pc_child(res);
    if pc_res.is_null() {
        return;
    }
    STAT_UNMAP.fetch_add(1, Ordering::Relaxed);
    if let Some(rec) = ctx_recorder(this) {
        if let Some(pos) = rec
            .active_maps
            .iter()
            .rposition(|m| m.pc_res == pc_res && m.subresource == subresource)
        {
            let m = rec.active_maps.swap_remove(pos);
            rec.cmds.push(RecCmd::UploadMap {
                pc_res: RetainedPc::from_raw(m.pc_res),
                subresource: m.subresource,
                map_type: m.map_type,
                data: m.data,
                row_pitch: m.row_pitch,
                is_tex2d: m.is_tex2d,
            });
        }
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 15));
    placement_cache::invalidate(pc_res);
    f(inner, pc_res, subresource);
}
unsafe extern "system" fn ctx_draw_indexed_instanced_v1(
    this: *mut c_void,
    index_count: u32,
    instance_count: u32,
    start_index: u32,
    base_vertex: i32,
    start_instance: u32,
) {
    let n = STAT_DRAW_IDX_INST.fetch_add(1, Ordering::Relaxed);
    if n < 5 {
        crate::xlog_info!(
            "d3d11x: DrawIndexedInstanced_v1(#{n}, idx={index_count}, inst={instance_count}, startIdx={start_index}, baseVtx={base_vertex}, startInst={start_instance})"
        );
    }
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::DrawIndexedInstanced {
            idx_count: index_count,
            inst_count: instance_count,
            start_idx: start_index,
            base_vtx: base_vertex,
            start_inst: start_instance,
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32) =
        std::mem::transmute(pc_slot(inner, 20));
    f(inner, index_count, instance_count, start_index, base_vertex, start_instance);
}
unsafe extern "system" fn ctx_draw_indexed_instanced_v2(
    this: *mut c_void,
    start_and_count: u64,
    base_and_start_inst: u64,
    instance_count: u32,
) {
    // Xbox One ABI v2+ (>= 6.2.13004):
    //   rdx = (IndexCountPerInstance << 32) | StartIndexLocation
    //   r8  = (StartInstanceLocation << 32) | (u32)(i32)BaseVertexLocation
    //   r9  = InstanceCount
    let start_index = (start_and_count & 0xFFFF_FFFF) as u32;
    let index_count = (start_and_count >> 32) as u32;
    let base_vertex = (base_and_start_inst & 0xFFFF_FFFF) as u32 as i32;
    let start_instance = (base_and_start_inst >> 32) as u32;
    ctx_sync_v2_topology(this);
    v2_flush_pending_cbs(this);
    let vertex_end = ctx_sync_pending_indexed(this, index_count, start_index, base_vertex, instance_count.saturating_add(start_instance));
    flush_dirty_ranges(this, vertex_end);
    let n = STAT_DRAW_IDX_INST.fetch_add(1, Ordering::Relaxed);
    if n < 5 {
        crate::xlog_info!(
            "d3d11x: DrawIndexedInstanced(#{n}, idx={index_count}, inst={instance_count}, startIdx={start_index}, baseVtx={base_vertex}, startInst={start_instance})"
        );
    }
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::DrawIndexedInstanced {
            idx_count: index_count,
            inst_count: instance_count,
            start_idx: start_index,
            base_vtx: base_vertex,
            start_inst: start_instance,
        });
        return;
    }
    let inner = ctx_inner(this);
    constant_ring::refresh_ctx(this, inner);
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32) =
        std::mem::transmute(pc_slot(inner, 20));
    if d3d11_diag_enabled() {
        let pt = if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
            let t = (*(this as *const D3D11ContextXV2Obj)).udm_topology;
            if t <= 64 { t as u32 } else { ((t >> 41) & 0x3F) as u32 }
        } else { 0 };
        memexport::diag_draw(this, inner, "DrawIdxInst", [index_count, instance_count, start_index, base_vertex as u32], pt);
    }
    let exports = memexport::begin(this, inner);
    f(inner, index_count, instance_count, start_index, base_vertex, start_instance);
    memexport::finish(this, inner, exports, [index_count, instance_count, start_index, base_vertex as u32]);
}
unsafe extern "system" fn ctx_draw_instanced(this: *mut c_void, v_count: u32, start_v_and_i: u64, inst_count: u32) {
    STAT_DRAW_OTHER.fetch_add(1, Ordering::Relaxed);
    let start_v = (start_v_and_i & 0xFFFF_FFFF) as u32;
    let start_i = (start_v_and_i >> 32) as u32;
    ctx_sync_v2_topology(this);
    v2_flush_pending_cbs(this);
    ctx_sync_pending_non_indexed(this, v_count, start_v, inst_count.saturating_add(start_i));
    ctx_flush_dirty_placement_buffers(this);
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::DrawInstanced {
            vtx_count: v_count,
            inst_count,
            start_vtx: start_v,
            start_inst: start_i,
        });
        return;
    }
    let inner = ctx_inner(this);
    constant_ring::refresh_ctx(this, inner);
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32) =
        std::mem::transmute(pc_slot(inner, 21));
    if d3d11_diag_enabled() {
        let pt = if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
            let t = (*(this as *const D3D11ContextXV2Obj)).udm_topology;
            if t <= 64 { t as u32 } else { ((t >> 41) & 0x3F) as u32 }
        } else { 0 };
        memexport::diag_draw(this, inner, "DrawInst", [v_count, inst_count, start_v, start_i], pt);
    }
    let exports = memexport::begin(this, inner);
    f(inner, v_count, inst_count, start_v, start_i);
    memexport::finish(this, inner, exports, [v_count, inst_count, start_v, start_i]);
}
unsafe extern "system" fn ctx_draw_auto(this: *mut c_void) {
    STAT_DRAW_OTHER.fetch_add(1, Ordering::Relaxed);
    ctx_sync_v2_topology(this);
    v2_flush_pending_cbs(this);
    ctx_sync_pending_indirect(this);
    ctx_flush_dirty_placement_buffers(this);
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::DrawAuto);
        return;
    }
    let inner = ctx_inner(this);
    constant_ring::refresh_ctx(this, inner);
    if d3d11_diag_enabled() {
        let pt = if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
            let t = (*(this as *const D3D11ContextXV2Obj)).udm_topology;
            if t <= 64 { t as u32 } else { ((t >> 41) & 0x3F) as u32 }
        } else { 0 };
        memexport::diag_draw(this, inner, "DrawAuto", [0; 4], pt);
    }
    let exports = memexport::begin(this, inner);
    let f: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(pc_slot(inner, 38));
    f(inner);
    memexport::finish(this, inner, exports, [0; 4]);
}
unsafe extern "system" fn ctx_draw_indexed_instanced_indirect(this: *mut c_void, buf: *mut c_void, aligned_off: u32) {
    STAT_DRAW_OTHER.fetch_add(1, Ordering::Relaxed);
    ctx_sync_v2_topology(this);
    v2_flush_pending_cbs(this);
    ctx_sync_pending_indirect(this);
    ctx_flush_dirty_placement_buffers(this);
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::DrawIndexedInstancedIndirect {
            buf: RetainedPc::from_raw(unwrap_pc_child(buf)),
            offset: aligned_off,
        });
        return;
    }
    let inner = ctx_inner(this);
    constant_ring::refresh_ctx(this, inner);
    if d3d11_diag_enabled() {
        let pt = if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
            let t = (*(this as *const D3D11ContextXV2Obj)).udm_topology;
            if t <= 64 { t as u32 } else { ((t >> 41) & 0x3F) as u32 }
        } else { 0 };
        memexport::diag_draw(this, inner, "DrawIdxInstIndirect", [aligned_off, 0, 0, 0], pt);
    }
    let exports = memexport::begin(this, inner);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(pc_slot(inner, 39));
    f(inner, unwrap_pc_child(buf), aligned_off);
    memexport::finish(this, inner, exports, [aligned_off, 0, 0, 0]);
}
unsafe extern "system" fn ctx_draw_instanced_indirect(this: *mut c_void, buf: *mut c_void, aligned_off: u32) {
    STAT_DRAW_OTHER.fetch_add(1, Ordering::Relaxed);
    ctx_sync_v2_topology(this);
    v2_flush_pending_cbs(this);
    ctx_sync_pending_indirect(this);
    ctx_flush_dirty_placement_buffers(this);
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::DrawInstancedIndirect {
            buf: RetainedPc::from_raw(unwrap_pc_child(buf)),
            offset: aligned_off,
        });
        return;
    }
    let inner = ctx_inner(this);
    constant_ring::refresh_ctx(this, inner);
    if d3d11_diag_enabled() {
        let pt = if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
            let t = (*(this as *const D3D11ContextXV2Obj)).udm_topology;
            if t <= 64 { t as u32 } else { ((t >> 41) & 0x3F) as u32 }
        } else { 0 };
        memexport::diag_draw(this, inner, "DrawInstIndirect", [aligned_off, 0, 0, 0], pt);
    }
    let exports = memexport::begin(this, inner);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(pc_slot(inner, 40));
    f(inner, unwrap_pc_child(buf), aligned_off);
    memexport::finish(this, inner, exports, [aligned_off, 0, 0, 0]);
}
/// Saves the currently bound OM RTVs/DSV and unbinds them before a Compute Shader dispatch
/// so a render target bound as a CS SRV (e.g., EDRAM resolve) does not trigger a PC D3D11
/// simultaneous-RTV-and-SRV hazard (which silently forces the CS SRV slot to NULL).
unsafe fn save_and_unbind_om_for_dispatch(inner: *mut c_void) -> ([*mut c_void; 8], *mut c_void, bool) {
    let mut rtvs = [ptr::null_mut(); 8];
    let mut dsv = ptr::null_mut();
    let get_om: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 89));
    get_om(inner, 8, rtvs.as_mut_ptr(), &mut dsv);
    let had_any = !dsv.is_null() || rtvs.iter().any(|p| !p.is_null());
    if had_any {
        let set_om: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void) =
            std::mem::transmute(pc_slot(inner, 33));
        set_om(inner, 0, ptr::null(), ptr::null_mut());
    }
    (rtvs, dsv, had_any)
}

unsafe fn restore_om_after_dispatch(inner: *mut c_void, rtvs: &[*mut c_void; 8], dsv: *mut c_void, had_any: bool) {
    if !had_any {
        return;
    }
    // Unbind CS SRV slots 0..4 first so restoring OM RTVs/DSV does not log a reverse hazard.
    let nulls = [ptr::null_mut::<c_void>(); 4];
    let set_cs_srv: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
        std::mem::transmute(pc_slot(inner, 67));
    set_cs_srv(inner, 0, 4, nulls.as_ptr());

    let set_om: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void) =
        std::mem::transmute(pc_slot(inner, 33));
    set_om(inner, 8, rtvs.as_ptr(), dsv);
    for &p in rtvs {
        if !p.is_null() {
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(p, 2));
            rel(p);
        }
    }
    if !dsv.is_null() {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(pc_slot(dsv, 2));
        rel(dsv);
    }
}

unsafe extern "system" fn ctx_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    STAT_DISPATCH.fetch_add(1, Ordering::Relaxed);
    if ctx_recorder(this).is_some() {
        ctx_drain_ce_ring(this);
        v2_flush_pending_cbs(this);
        if let Some(rec) = ctx_recorder(this) {
            rec.cmds.push(RecCmd::Dispatch { x, y, z });
        }
        return;
    }
    let inner = ctx_inner(this);
    if DIAG_TRACE_ACTIVE.load(Ordering::Relaxed) {
        DIAG_PASS_DISPATCH.fetch_add(1, Ordering::Relaxed);
    }
    let (saved_rtvs, saved_dsv, had_om) = save_and_unbind_om_for_dispatch(inner);
    ctx_drain_ce_ring(this);
    v2_flush_pending_cbs(this);
    let own = own_dispatch_guard(this);
    ctx_prepare_ce_uavs_for_dispatch(this, inner);
    memexport::before_dispatch(this, inner);
    flat_views::with_fitting_shader(inner, || htile::dispatch(this, inner, x, y, z));
    memexport::dispatched(inner);
    placement_uavs::dispatched(this, inner);
    ctx_finish_own_dispatches(this);
    drop(own);
    ctx_readback_ce_uavs(this, inner);
    restore_om_after_dispatch(inner, &saved_rtvs, saved_dsv, had_om);
}
unsafe extern "system" fn ctx_dispatch_indirect(this: *mut c_void, buf: *mut c_void, aligned_off: u32) {
    STAT_DISPATCH.fetch_add(1, Ordering::Relaxed);
    if ctx_recorder(this).is_some() {
        ctx_drain_ce_ring(this);
        v2_flush_pending_cbs(this);
        if let Some(rec) = ctx_recorder(this) {
            rec.cmds.push(RecCmd::DispatchIndirect {
                buf: RetainedPc::from_raw(unwrap_pc_child(buf)),
                offset: aligned_off,
            });
        }
        return;
    }
    let inner = ctx_inner(this);
    if DIAG_TRACE_ACTIVE.load(Ordering::Relaxed) {
        DIAG_PASS_DISPATCH.fetch_add(1, Ordering::Relaxed);
    }
    let (saved_rtvs, saved_dsv, had_om) = save_and_unbind_om_for_dispatch(inner);
    ctx_drain_ce_ring(this);
    v2_flush_pending_cbs(this);
    htile::discard_pending(this);
    let own = own_dispatch_guard(this);
    ctx_prepare_ce_uavs_for_dispatch(this, inner);
    memexport::before_dispatch(this, inner);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(pc_slot(inner, 42));
    flat_views::with_fitting_shader(inner, || f(inner, unwrap_pc_child(buf), aligned_off));
    memexport::dispatched(inner);
    placement_uavs::dispatched(this, inner);
    ctx_finish_own_dispatches(this);
    drop(own);
    ctx_readback_ce_uavs(this, inner);
    restore_om_after_dispatch(inner, &saved_rtvs, saved_dsv, had_om);
}
unsafe extern "system" fn ctx_ia_set_vertex_buffers(
    this: *mut c_void,
    start: u32,
    num: u32,
    pp_vbs: *const *mut c_void,
    strides: *const u32,
    offsets: *const u32,
) {
    let inner = ctx_inner(this);
    let is_def = ctx_recorder(this).is_some();
    if !pp_vbs.is_null() {
        let is_v2 = (*(this as *const D3D11ContextXObj)).abi_v2 != 0;
        for i in 0..(num as usize).min(16) {
            let vb = *pp_vbs.add(i);
            if !is_def {
                finish_vertex_ranges(this, Some(vb));
                sync_child_if_placement(inner, vb, ptr::null());
            }
            if is_v2 {
                let slot = start.saturating_add(i as u32);
                if slot < 16 {
                    let stride = if !strides.is_null() { *strides.add(i) } else { 0 };
                    let (va, bw) = if child_kind_of(vb) == Some(ChildKind::Resource) {
                        let c = &*(vb as *const D3D11ChildObj);
                        (c.placement_va as *const c_void, c.placement_size)
                    } else {
                        (ptr::null(), 0)
                    };
                    track_bound_vb(this, slot, vb, va, bw, stride, false);
                }
            }
        }
    }
    if let Some(rec) = ctx_recorder(this) {
        let n = (num as usize).min(16);
        let mut wraps = Vec::with_capacity(n);
        let mut pcs = Vec::with_capacity(n);
        let mut st = Vec::with_capacity(n);
        let mut off = Vec::with_capacity(n);
        for i in 0..n {
            let vb = if !pp_vbs.is_null() { *pp_vbs.add(i) } else { ptr::null_mut() };
            wraps.push(RetainedChild::from_raw(vb));
            pcs.push(RetainedPc::from_raw(unwrap_pc_child(vb)));
            st.push(if !strides.is_null() { *strides.add(i) } else { 0 });
            off.push(if !offsets.is_null() { *offsets.add(i) } else { 0 });
        }
        rec.cmds.push(RecCmd::IASetVertexBuffers {
            start,
            wraps,
            pcs,
            strides: st,
            offsets: off,
        });
        return;
    }
    let mut buf = [ptr::null_mut(); 128];
    let pc_arr = unwrap_pc_array(pp_vbs, num as usize, &mut buf);
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32, *const u32) =
        std::mem::transmute(pc_slot(inner, 18));
    f(inner, start, num, pc_arr, strides, offsets);
}
unsafe fn bind_index_buffer_inner(this: *mut c_void, buf: *mut c_void, fmt: u32, offset: u32) {
    let pc_fmt = match fmt {
        0 => 57, // DXGI_FORMAT_R16_UINT
        1 => 42, // DXGI_FORMAT_R32_UINT
        other => other,
    };
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 3 {
        crate::xlog_info!("d3d11x: IASetIndexBuffer(fmt={fmt} -> pc_fmt={pc_fmt}, off={offset})");
    }
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::IASetIndexBuffer {
            wrap: RetainedChild::from_raw(buf),
            pc_buf: RetainedPc::from_raw(unwrap_pc_child(buf)),
            pc_fmt,
            offset,
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) =
        std::mem::transmute(pc_slot(inner, 19));
    f(inner, unwrap_pc_child(buf), pc_fmt, offset);
}
unsafe extern "system" fn ctx_ia_set_index_buffer(this: *mut c_void, buf: *mut c_void, fmt: u32, offset: u32) {
    let inner = ctx_inner(this);
    let is_def = ctx_recorder(this).is_some();
    let (va, bw) = if !buf.is_null() {
        let va = if child_kind_of(buf) == Some(ChildKind::Resource) {
            (*(buf as *const D3D11ChildObj)).placement_va as *const c_void
        } else {
            ptr::null()
        };
        let bw = if is_def {
            if child_kind_of(buf) == Some(ChildKind::Resource) {
                (*(buf as *const D3D11ChildObj)).placement_size
            } else {
                0
            }
        } else {
            sync_placement_buffer(inner, buf, ptr::null(), usize::MAX)
        };
        (va, bw)
    } else {
        (ptr::null(), 0)
    };
    let idx_bytes = if fmt == 1 || fmt == 42 { 4 } else { 2 };
    track_bound_ib(this, buf, va, bw, idx_bytes, false);
    bind_index_buffer_inner(this, buf, fmt, offset);
}
unsafe extern "system" fn ctx_ia_set_index_buffer_v2(this: *mut c_void, arg1: usize, arg2: usize, offset: u32) {
    // ABI v2+ (6.2.13348): IASetIndexBuffer(HardwareIndexFormat, pIndexBuffer, Offset)
    // Guard against both (NULL, fmt) and (pBuf, fmt) by checking which arg looks like a pointer.
    let (buf, fmt) = if arg1 <= 0x1000 && (arg2 == 0 || arg2 > 0x1000) {
        (arg2 as *mut c_void, arg1 as u32)
    } else {
        (arg1 as *mut c_void, arg2 as u32)
    };
    ctx_ia_set_index_buffer(this, buf, fmt, offset);
}
unsafe extern "system" fn ctx_clear_state(this: *mut c_void) {
    finish_vertex_ranges(this, None);
    ctx_reset_v2_tracked_state(this);
    if let Some(rec) = ctx_recorder(this) {
        rec.suppressed_dummy_om = false;
        // On Xbox One D3D11.X, ClearState on a deferred context resets its local tracking
        // without emitting a ClearState that would wipe the immediate context on ExecuteCommandList.
        return;
    }
    memexport::flush_views(this);
    memexport::flushed(this);
    let inner = ctx_inner(this);
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
        let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
        v2.htile = htile::State::default();
        v2.udm_dirty_flags &= !(0x08 | 0x10 | 0x20);
        if !v2.ce_ring_base.is_null() {
            v2.ce_current = v2.ce_ring_base;
            v2.ce_end = v2.ce_ring_base.add(CE_RING_DWORDS - CE_RING_HEADROOM);
        }
        for uav in &mut v2.ce_inline_uavs {
            uav.active = false;
        }
    }
    v2_clear_srv_shadow(this);
    v2_clear_cb_shadow(this);
    let f: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(pc_slot(inner, 110));
    f(inner);
}

unsafe extern "system" fn ctx_flush(this: *mut c_void) {
    if ctx_recorder(this).is_some() {
        return;
    }
    memexport::flushed(this);
    memexport::submit(this, true);
}

unsafe extern "system" fn ctx_finish_command_list(
    this: *mut c_void,
    restore_state: i32,
    pp_cmd_list: *mut *mut c_void,
) -> HRESULT {
    ctx_drain_ce_ring(this);
    STAT_FINISH_CL.fetch_add(1, Ordering::Relaxed);
    let dev = (*(this as *const D3D11ContextXObj)).dev_wrapper;
    if let Some(rec) = ctx_recorder(this) {
        let cmds = std::mem::take(&mut rec.cmds);
        rec.active_maps.clear();
        if restore_state == 0 {
            rec.suppressed_dummy_om = false;
            ctx_reset_v2_tracked_state(this);
        }
        if !pp_cmd_list.is_null() {
            *pp_cmd_list = wrap_recorded_cmd_list(cmds, dev);
        }
        return S_OK;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, i32, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 114));
    let mut pc_cl: *mut c_void = ptr::null_mut();
    let hr = f(inner, restore_state, if pp_cmd_list.is_null() { ptr::null_mut() } else { &mut pc_cl });
    if restore_state == 0 {
        ctx_reset_v2_tracked_state(this);
    }
    if !pp_cmd_list.is_null() {
        *pp_cmd_list = if hr >= 0 && !pc_cl.is_null() {
            wrap_child(pc_cl, ChildKind::State, dev)
        } else {
            ptr::null_mut()
        };
    }
    hr
}
unsafe fn resolve_om_dsv(num: u32, pp_rtvs: *const *mut c_void, dsv: *mut c_void) -> *mut c_void {
    let pc_dsv = unwrap_pc_child(dsv);
    if pc_dsv.is_null() || pp_rtvs.is_null() || num == 0 {
        return pc_dsv;
    }
    if child_kind_of(dsv) != Some(ChildKind::View) {
        return pc_dsv;
    }
    let d = &*(dsv as *const D3D11ChildObj);
    if d.view_w == 0 || d.view_h == 0 {
        return pc_dsv;
    }
    for i in 0..(num as usize).min(8) {
        let rtv = *pp_rtvs.add(i);
        if !rtv.is_null() && child_kind_of(rtv) == Some(ChildKind::View) {
            let r = &*(rtv as *const D3D11ChildObj);
            if r.view_w > 0 && r.view_h > 0 && (r.view_w != d.view_w || r.view_h != d.view_h || r.view_ms != d.view_ms) {
                // Xbox One D3D11.X permits binding an RTV and DSV with different dimensions
                // (e.g. a 1920x1920 tactical map RT with a 1920x1080 DSV). PC D3D11 rejects
                // the entire OMSetRenderTargets call when dimensions differ, dropping all draws.
                static N: AtomicU32 = AtomicU32::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_info!(
                        "d3d11x: OMSetRenderTargets RTV({}x{}, ms={}) != DSV({}x{}, ms={}) -> unbinding mismatched DSV",
                        r.view_w, r.view_h, r.view_ms, d.view_w, d.view_h, d.view_ms
                    );
                }
                return ptr::null_mut();
            }
            break;
        }
    }
    pc_dsv
}

/// Detects Xbox One D3D11.X deferred-context `1x1` format-placeholder render target bindings.
///
/// On Xbox One D3D11.X, command lists intended to inherit the immediate context's active render
/// targets often bind `1x1` dummy RTV/DSV views solely to inform the Xbox runtime of output-merger
/// pixel/depth formats during deferred recording (relying on Xbox-specific state inheritance flags
/// on `ExecuteCommandList` so the placeholder never overwrites the immediate context's real target).
///
/// Unlike genuine `1x1` GPU reduction targets (e.g., HDR luminance/auto-exposure targets which have
/// `dsv == NULL` and shader-readable bind flags `SRV (0x8)` / `UAV (0x80)`), format placeholders
/// either include a `1x1` DSV or bind write-only `1x1` RTVs (`(BindFlags & 0x88) == 0`).
unsafe fn is_deferred_placeholder_om(num: u32, pp_rtvs: *const *mut c_void, dsv: *mut c_void) -> bool {
    let n = if num == u32::MAX || pp_rtvs.is_null() { 0 } else { (num as usize).min(8) };
    let mut rtv_count = 0usize;
    let mut all_rtvs_write_only = true;
    for i in 0..n {
        let rtv = *pp_rtvs.add(i);
        if rtv.is_null() {
            continue;
        }
        if child_kind_of(rtv) != Some(ChildKind::View) {
            return false;
        }
        let r = &*(rtv as *const D3D11ChildObj);
        if r.view_w != 1 || r.view_h != 1 {
            return false;
        }
        if (r.view_bind & 0x88) != 0 {
            all_rtvs_write_only = false;
        }
        rtv_count += 1;
    }
    let has_dsv = if !dsv.is_null() {
        if child_kind_of(dsv) != Some(ChildKind::View) {
            return false;
        }
        let d = &*(dsv as *const D3D11ChildObj);
        if d.view_w != 1 || d.view_h != 1 {
            return false;
        }
        true
    } else {
        false
    };
    if rtv_count == 0 && !has_dsv {
        return false;
    }
    has_dsv || all_rtvs_write_only
}

// Overlay passes save and restore the guest views while recording. The PC
// context can only report its own bindings and cannot return the original
// wrappers. Keep the guest references until the next bind or state reset.
#[derive(Default)]
struct DeferredTargets {
    rtvs: [Option<windows_core::IUnknown>; 8],
    dsv: Option<windows_core::IUnknown>,
}

unsafe fn record_deferred_targets(
    this: *mut c_void, num: u32, rtvs: *const *mut c_void, dsv: *mut c_void,
) {
    // Includes D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL for the UAV setter.
    if num > 8 || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    let Some(targets) = &mut (*(this as *mut D3D11ContextXV2Obj)).deferred_targets else { return };
    for (i, slot) in targets.rtvs.iter_mut().enumerate() {
        *slot = if i < num as usize && !rtvs.is_null() {
            windows_core::IUnknown::from_raw_borrowed(&*rtvs.add(i)).cloned()
        } else {
            None
        };
    }
    targets.dsv = windows_core::IUnknown::from_raw_borrowed(&dsv).cloned();
}

unsafe extern "system" fn ctx_om_set_render_targets(
    this: *mut c_void,
    num: u32,
    pp_rtvs: *const *mut c_void,
    dsv: *mut c_void,
) {
    STAT_OM_RT.fetch_add(1, Ordering::Relaxed);
    record_deferred_targets(this, num, pp_rtvs, dsv);
    let pc_dsv = resolve_om_dsv(num, pp_rtvs, dsv);
    if let Some(rec) = ctx_recorder(this) {
        if is_deferred_placeholder_om(num, pp_rtvs, dsv) {
            rec.suppressed_dummy_om = true;
            if d3d11_diag_enabled() {
                DIAG_SUPPRESSED_1X1.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        rec.suppressed_dummy_om = false;
        let n = (num as usize).min(8);
        let mut rtvs = Vec::with_capacity(n);
        if !pp_rtvs.is_null() {
            for i in 0..n {
                rtvs.push(RetainedPc::from_raw(unwrap_pc_child(*pp_rtvs.add(i))));
            }
        }
        rec.cmds.push(RecCmd::OMSetRenderTargets {
            rtvs,
            dsv: RetainedPc::from_raw(pc_dsv),
        });
        return;
    }
    let inner = ctx_inner(this);
    let mut buf = [ptr::null_mut(); 128];
    let pc_rtvs = unwrap_pc_array(pp_rtvs, num as usize, &mut buf);
    diag_log_om(num as usize, pc_rtvs, pc_dsv, 0, 0);
    htile::targets(this, inner, num as usize, pc_rtvs, pc_dsv);
    let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void) =
        std::mem::transmute(pc_slot(inner, 33));
    f(inner, num, pc_rtvs, pc_dsv);
}
unsafe extern "system" fn ctx_om_get_render_targets(
    this: *mut c_void,
    num: u32,
    pp_rtvs: *mut *mut c_void,
    pp_dsv: *mut *mut c_void,
) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
        if let Some(targets) = &(*(this as *const D3D11ContextXV2Obj)).deferred_targets {
            // Each returned interface owns a reference independent of the context.
            if !pp_rtvs.is_null() {
                for (i, view) in targets.rtvs.iter().take(num as usize).enumerate() {
                    *pp_rtvs.add(i) = view.clone().map_or(ptr::null_mut(), Interface::into_raw);
                }
            }
            if !pp_dsv.is_null() {
                *pp_dsv = targets.dsv.clone().map_or(ptr::null_mut(), Interface::into_raw);
            }
            return;
        }
    }
    let inner = ctx_inner(this);
    let dev = (*(this as *const D3D11ContextXObj)).dev_wrapper;
    let f: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 89));
    f(inner, num, pp_rtvs, pp_dsv);
    if !pp_rtvs.is_null() {
        for i in 0..(num as usize).min(8) {
            let p = *pp_rtvs.add(i);
            if !p.is_null() {
                *pp_rtvs.add(i) = wrap_child(p, ChildKind::View, dev);
            }
        }
    }
    if !pp_dsv.is_null() {
        let p = *pp_dsv;
        if !p.is_null() {
            *pp_dsv = wrap_child(p, ChildKind::View, dev);
        }
    }
}
unsafe extern "system" fn ctx_clear_rtv(this: *mut c_void, rtv: *mut c_void, rgba: *const f32) {
    let n = STAT_CLEAR_RTV.fetch_add(1, Ordering::Relaxed);
    if (d3d11_dump_enabled() && n < 10 || DIAG_TRACE_ACTIVE.load(Ordering::Relaxed)) && !rgba.is_null() {
        let c = [*rgba, *rgba.add(1), *rgba.add(2), *rgba.add(3)];
        if DIAG_TRACE_ACTIVE.load(Ordering::Relaxed) {
            crate::xlog_info!(
                "d3d11x: DIAG ClearRTV(imm, rtv=[{}], rgba={c:?})",
                diag_describe_view(unwrap_pc_child(rtv))
            );
        } else {
            crate::xlog_info!("d3d11x: DUMP ClearRTV(#{n}, rtv={:#x}, rgba={c:?})", rtv as usize);
        }
    }
    if let Some(rec) = ctx_recorder(this) {
        let c = if !rgba.is_null() {
            [*rgba, *rgba.add(1), *rgba.add(2), *rgba.add(3)]
        } else {
            [0.0; 4]
        };
        rec.cmds.push(RecCmd::ClearRtv {
            rtv: RetainedPc::from_raw(unwrap_pc_child(rtv)),
            rgba: c,
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32) =
        std::mem::transmute(pc_slot(inner, 50));
    f(inner, unwrap_pc_child(rtv), rgba);
}
unsafe extern "system" fn ctx_om_set_rt_uav(
    this: *mut c_void,
    num_rtvs: u32,
    pp_rtvs: *const *mut c_void,
    dsv: *mut c_void,
    uav_start: u32,
    num_uavs: u32,
    pp_uavs: *const *mut c_void,
    init_counts: *const u32,
) {
    let keep_rtvs = num_rtvs == D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL;
    let keep_uavs = num_uavs == D3D11_KEEP_UNORDERED_ACCESS_VIEWS;
    // Ignore the corresponding arguments before unwrapping or retaining any views.
    let (pp_rtvs, dsv) = if keep_rtvs { (ptr::null(), ptr::null_mut()) } else { (pp_rtvs, dsv) };
    let (pp_uavs, init_counts) = if keep_uavs { (ptr::null(), ptr::null()) } else { (pp_uavs, init_counts) };
    record_deferred_targets(this, num_rtvs, pp_rtvs, dsv);
    let pc_dsv = resolve_om_dsv(num_rtvs, pp_rtvs, dsv);
    if let Some(rec) = ctx_recorder(this) {
        let nu = if pp_uavs.is_null() { 0 } else { (num_uavs as usize).min(8) };
        if !keep_rtvs {
            rec.suppressed_dummy_om = nu == 0 && is_deferred_placeholder_om(num_rtvs, pp_rtvs, dsv);
            if rec.suppressed_dummy_om {
                if d3d11_diag_enabled() {
                    DIAG_SUPPRESSED_1X1.fetch_add(1, Ordering::Relaxed);
                }
                return;
            }
        }
        let nr = if pp_rtvs.is_null() { 0 } else { (num_rtvs as usize).min(8) };
        let mut rtvs = Vec::with_capacity(nr);
        for i in 0..nr {
            rtvs.push(RetainedPc::from_raw(unwrap_pc_child(*pp_rtvs.add(i))));
        }
        let mut uavs = Vec::with_capacity(nu);
        let mut ics = Vec::new();
        for i in 0..nu {
            uavs.push(RetainedPc::from_raw(unwrap_pc_child(*pp_uavs.add(i))));
        }
        if !init_counts.is_null() && nu > 0 {
            ics.extend_from_slice(std::slice::from_raw_parts(init_counts, nu));
        }
        rec.cmds.push(RecCmd::OMSetRenderTargetsAndUavs {
            keep_rtvs,
            keep_uavs,
            rtvs,
            dsv: RetainedPc::from_raw(pc_dsv),
            uav_start,
            uavs,
            init_counts: ics,
        });
        return;
    }
    let inner = ctx_inner(this);
    if !keep_uavs {
        memexport::bind(this, uav_start, num_uavs, pp_uavs);
    }
    let mut b1 = [ptr::null_mut(); 128];
    let mut b2 = [ptr::null_mut(); 128];
    let pc_rtvs = unwrap_pc_array(pp_rtvs, num_rtvs as usize, &mut b1);
    let pc_uavs = unwrap_pc_array(pp_uavs, num_uavs as usize, &mut b2);
    htile::targets(this, inner, num_rtvs as usize, pc_rtvs, pc_dsv);
    diag_log_om(
        if num_rtvs == u32::MAX { 0 } else { num_rtvs as usize },
        pc_rtvs,
        pc_dsv,
        uav_start,
        if num_uavs == u32::MAX { 0 } else { num_uavs as usize },
    );
    let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void, u32, u32, *const *mut c_void, *const u32) =
        std::mem::transmute(pc_slot(inner, 34));
    f(inner, num_rtvs, pc_rtvs, pc_dsv, uav_start, num_uavs, pc_uavs, init_counts);
}
unsafe extern "system" fn ctx_so_set_targets(
    this: *mut c_void,
    num: u32,
    pp_bufs: *const *mut c_void,
    offsets: *const u32,
) {
    if let Some(rec) = ctx_recorder(this) {
        let n = if pp_bufs.is_null() { 0 } else { (num as usize).min(4) };
        let mut bufs = Vec::with_capacity(n);
        for i in 0..n {
            bufs.push(RetainedPc::from_raw(unwrap_pc_child(*pp_bufs.add(i))));
        }
        let offs = if !offsets.is_null() && n > 0 {
            std::slice::from_raw_parts(offsets, n).to_vec()
        } else {
            Vec::new()
        };
        rec.cmds.push(RecCmd::SOSetTargets { bufs, offsets: offs });
        return;
    }
    let inner = ctx_inner(this);
    let mut buf = [ptr::null_mut(); 128];
    let pc_bufs = unwrap_pc_array(pp_bufs, num as usize, &mut buf);
    let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *const u32) =
        std::mem::transmute(pc_slot(inner, 37));
    f(inner, num, pc_bufs, offsets);
}
unsafe extern "system" fn ctx_copy_subresource_region(
    this: *mut c_void,
    dst: *mut c_void,
    dst_sub: u32,
    dx: u32,
    dy: u32,
    dz: u32,
    src: *mut c_void,
    src_sub: u32,
    src_box: *const c_void,
) {
    finish_vertex_ranges(this, Some(src));
    finish_vertex_ranges(this, Some(dst));
    if let Some(rec) = ctx_recorder(this) {
        let (has_box, b) = if !src_box.is_null() {
            let p = src_box as *const u32;
            (true, [*p, *p.add(1), *p.add(2), *p.add(3), *p.add(4), *p.add(5)])
        } else {
            (false, [0; 6])
        };
        rec.cmds.push(RecCmd::CopySubresourceRegion {
            dst: RetainedPc::from_raw(unwrap_pc_child(dst)),
            dst_sub,
            dx,
            dy,
            dz,
            src: RetainedPc::from_raw(unwrap_pc_child(src)),
            src_sub,
            has_box,
            src_box: b,
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, *mut c_void, u32, *const c_void) =
        std::mem::transmute(pc_slot(inner, 46));
    memexport::overwritten(unwrap_pc_child(dst));
    placement_cache::invalidate(unwrap_pc_child(dst));
    f(inner, unwrap_pc_child(dst), dst_sub, dx, dy, dz, unwrap_pc_child(src), src_sub, src_box);
}
unsafe extern "system" fn ctx_copy_resource(this: *mut c_void, dst: *mut c_void, src: *mut c_void) {
    finish_vertex_ranges(this, Some(src));
    finish_vertex_ranges(this, Some(dst));
    let pc_dst = unwrap_pc_child(dst);
    let pc_src = unwrap_pc_child(src);
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::CopyResource {
            dst: RetainedPc::from_raw(pc_dst),
            src: RetainedPc::from_raw(pc_src),
        });
        return;
    }
    let inner = ctx_inner(this);
    if !pc_dst.is_null() && !pc_src.is_null() {
        static MISMATCH_N: AtomicU32 = AtomicU32::new(0);
        let mut d1: u32 = 0;
        let mut d2: u32 = 0;
        let gt1: unsafe extern "system" fn(*mut c_void, *mut u32) = std::mem::transmute(pc_slot(pc_dst, 7));
        let gt2: unsafe extern "system" fn(*mut c_void, *mut u32) = std::mem::transmute(pc_slot(pc_src, 7));
        gt1(pc_dst, &mut d1);
        gt2(pc_src, &mut d2);
        if d1 == 3 && d2 == 3 {
            let mut desc1: D3D11_TEXTURE2D_DESC = std::mem::zeroed();
            let mut desc2: D3D11_TEXTURE2D_DESC = std::mem::zeroed();
            let gd1: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) = std::mem::transmute(pc_slot(pc_dst, 10));
            let gd2: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) = std::mem::transmute(pc_slot(pc_src, 10));
            gd1(pc_dst, &mut desc1);
            gd2(pc_src, &mut desc2);
            if desc1.Width != desc2.Width || desc1.Height != desc2.Height || desc1.SampleDesc.Count != desc2.SampleDesc.Count {
                if MISMATCH_N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!(
                        "d3d11x: CopyResource Tex2D mismatch dst={}x{} (fmt={:?}, ms={}) vs src={}x{} (fmt={:?}, ms={})",
                        desc1.Width, desc1.Height, desc1.Format, desc1.SampleDesc.Count,
                        desc2.Width, desc2.Height, desc2.Format, desc2.SampleDesc.Count
                    );
                }
            }
        }
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
        std::mem::transmute(pc_slot(inner, 47));
    memexport::overwritten(pc_dst);
    placement_cache::invalidate(pc_dst);
    f(inner, pc_dst, pc_src);
}
unsafe extern "system" fn ctx_update_subresource(
    this: *mut c_void,
    dst: *mut c_void,
    dst_sub: u32,
    dst_box: *const D3D11BoxRaw,
    src_data: *const c_void,
    row_pitch: u32,
    depth_pitch: u32,
) {
    finish_vertex_ranges(this, Some(dst));
    if !src_data.is_null() {
        memexport::before_cpu_read_all();
    }
    let pc_dst = unwrap_pc_child(dst);
    if let Some(rec) = ctx_recorder(this) {
        if pc_dst.is_null() || src_data.is_null() {
            return;
        }
        let mut dim: u32 = 0;
        let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) =
            std::mem::transmute(pc_slot(pc_dst, 7));
        get_type(pc_dst, &mut dim);
        let (has_box, b) = if !dst_box.is_null() {
            let bx = &*dst_box;
            (true, [bx.left, bx.top, bx.front, bx.right, bx.bottom, bx.back])
        } else {
            (false, [0; 6])
        };
        let byte_len = match dim {
            1 => {
                if has_box {
                    b[3].saturating_sub(b[0]) as usize
                } else {
                    let mut desc: D3D11_BUFFER_DESC = std::mem::zeroed();
                    let gd: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
                        std::mem::transmute(pc_slot(pc_dst, 10));
                    gd(pc_dst, &mut desc);
                    desc.ByteWidth as usize
                }
            }
            3 => {
                let mut desc: D3D11_TEXTURE2D_DESC = std::mem::zeroed();
                let gd: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) =
                    std::mem::transmute(pc_slot(pc_dst, 10));
                gd(pc_dst, &mut desc);
                let mip = dst_sub % desc.MipLevels.max(1);
                let h = if has_box {
                    b[4].saturating_sub(b[1]).max(1) as usize
                } else {
                    (desc.Height >> mip).max(1) as usize
                };
                let (_, blk) = crate::hle::xg::element(desc.Format.0 as u32).unwrap_or((2, 1));
                let blk = (blk as usize).max(1);
                let rows = (h + blk - 1) / blk;
                let from_rp = (row_pitch as usize).saturating_mul(rows);
                from_rp.max(depth_pitch as usize)
            }
            4 => {
                let mut desc: D3D11_TEXTURE3D_DESC = std::mem::zeroed();
                let gd: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE3D_DESC) =
                    std::mem::transmute(pc_slot(pc_dst, 10));
                gd(pc_dst, &mut desc);
                let mip = dst_sub % desc.MipLevels.max(1);
                let d = if has_box {
                    b[5].saturating_sub(b[2]).max(1) as usize
                } else {
                    (desc.Depth >> mip).max(1) as usize
                };
                (depth_pitch as usize).saturating_mul(d)
            }
            _ => row_pitch as usize,
        };
        let avail = readable_cpu_bytes(src_data);
        let copy_len = byte_len.min(avail);
        if copy_len > 0 {
            let mut data = vec![0u8; copy_len];
            ptr::copy_nonoverlapping(src_data as *const u8, data.as_mut_ptr(), copy_len);
            rec.cmds.push(RecCmd::UpdateSubresource {
                wrap: RetainedChild::from_raw(dst),
                dst: RetainedPc::from_raw(pc_dst),
                dst_sub,
                has_box,
                dst_box: b,
                data,
                row_pitch,
                depth_pitch,
            });
        }
        return;
    }
    let box_range = if !dst_box.is_null() {
        Some(((*dst_box).left, (*dst_box).right))
    } else {
        None
    };
    memexport::overwritten(pc_dst);
    mirror_update_into_placement_buf(dst, dst_sub, box_range, UpdateSource::Immediate(src_data));
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D11BoxRaw, *const c_void, u32, u32) =
        std::mem::transmute(pc_slot(inner, 48));
    placement_cache::invalidate(pc_dst);
    f(inner, pc_dst, dst_sub, dst_box, src_data, row_pitch, depth_pitch);
}
unsafe extern "system" fn ctx_copy_structure_count(this: *mut c_void, dst: *mut c_void, off: u32, src_uav: *mut c_void) {
    finish_vertex_ranges(this, Some(dst));
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::CopyStructureCount {
            dst: RetainedPc::from_raw(unwrap_pc_child(dst)),
            off,
            src_uav: RetainedPc::from_raw(unwrap_pc_child(src_uav)),
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void) =
        std::mem::transmute(pc_slot(inner, 49));
    placement_cache::invalidate(unwrap_pc_child(dst));
    f(inner, unwrap_pc_child(dst), off, unwrap_pc_child(src_uav));
}
unsafe extern "system" fn ctx_clear_dsv(this: *mut c_void, dsv: *mut c_void, flags: u32, depth: f32, stencil: u8) {
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::ClearDsv {
            dsv: RetainedPc::from_raw(unwrap_pc_child(dsv)),
            flags,
            depth,
            stencil,
        });
        return;
    }
    let inner = ctx_inner(this);
    if DIAG_TRACE_ACTIVE.load(Ordering::Relaxed) {
        crate::xlog_info!(
            "d3d11x: DIAG ClearDSV(imm, dsv=[{}], flags={flags:#x}, depth={depth}, stencil={stencil})",
            diag_describe_view(unwrap_pc_child(dsv))
        );
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, f32, u8) =
        std::mem::transmute(pc_slot(inner, 53));
    f(inner, unwrap_pc_child(dsv), flags, depth, stencil);
}
// A partial mip chain needs a host clamp until the next level arrives.
// Keep the guest's request even if it equals our current temporary clamp.
unsafe fn set_pc_min_lod(
    inner: *mut c_void, pc_res: *mut c_void, lod: f32, pending: Option<&StreamedTexture>,
) {
    let mut effective = lod;
    if let Some(texture) = pending {
        let first = texture.first.load(Ordering::Acquire);
        if first > 0 && (first as usize) < texture.layout.len() {
            effective = lod.max(first as f32);
            let restore = if effective > lod { lod.to_bits() } else { u32::MAX };
            texture.saved_lod.store(restore, Ordering::Relaxed);
        }
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, f32) =
        std::mem::transmute(pc_slot(inner, 55));
    f(inner, pc_res, effective);
}

unsafe extern "system" fn ctx_set_min_lod(this: *mut c_void, res: *mut c_void, lod: f32) {
    let pending = if child_kind_of(res) == Some(ChildKind::Resource) {
        (*res.cast::<D3D11ChildObj>()).pending_texture.as_ref()
    } else {
        None
    };
    let pc = unwrap_pc_child(res);
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::SetResourceMinLod {
            res: RetainedPc::from_raw(pc), lod, pending: pending.cloned(),
        });
        return;
    }
    set_pc_min_lod(ctx_inner(this), pc, lod, pending.map(|p| p.as_ref()));
}

unsafe extern "system" fn ctx_get_min_lod(this: *mut c_void, res: *mut c_void) -> f32 {
    if child_kind_of(res) == Some(ChildKind::Resource) {
        if let Some(texture) = &(*res.cast::<D3D11ChildObj>()).pending_texture {
            let saved = texture.saved_lod.load(Ordering::Relaxed);
            if saved != u32::MAX {
                return f32::from_bits(saved);
            }
        }
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) -> f32 =
        std::mem::transmute(pc_slot(inner, 56));
    f(inner, unwrap_pc_child(res))
}
unsafe extern "system" fn ctx_resolve_subresource(
    this: *mut c_void,
    dst: *mut c_void,
    dst_sub: u32,
    src: *mut c_void,
    src_sub: u32,
    fmt: u32,
) {
    let pc_dst = unwrap_pc_child(dst);
    let pc_src = unwrap_pc_child(src);
    let mut pc_fmt = fmt;
    if !pc_dst.is_null() && matches!(fmt, 29 | 91 | 93) {
        let mut dim: u32 = 0;
        let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) =
            std::mem::transmute(pc_slot(pc_dst, 7));
        get_type(pc_dst, &mut dim);
        if dim == 3 {
            let mut desc: D3D11_TEXTURE2D_DESC = std::mem::zeroed();
            let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) =
                std::mem::transmute(pc_slot(pc_dst, 10));
            get_desc(pc_dst, &mut desc);
            if matches!(desc.Format.0, 28 | 87 | 88) {
                pc_fmt = desc.Format.0 as u32;
            }
        }
    }
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::ResolveSubresource {
            dst: RetainedPc::from_raw(pc_dst),
            dst_sub,
            src: RetainedPc::from_raw(pc_src),
            src_sub,
            fmt: pc_fmt,
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, u32) =
        std::mem::transmute(pc_slot(inner, 57));
    f(inner, pc_dst, dst_sub, pc_src, src_sub, pc_fmt);
}
unsafe extern "system" fn ctx_ia_set_topology(this: *mut c_void, topo: u32) {
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::IASetPrimitiveTopology(topo));
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, u32) = std::mem::transmute(pc_slot(inner, 24));
    f(inner, topo);
}
unsafe extern "system" fn ctx_begin(this: *mut c_void, q: *mut c_void) {
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::Begin(RetainedPc::from_raw(unwrap_pc_child(q))));
        return;
    }
    export_skip::query_begins(this, q, unwrap_pc_child(q));
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) = std::mem::transmute(pc_slot(inner, 27));
    f(inner, unwrap_pc_child(q));
}
unsafe extern "system" fn ctx_end(this: *mut c_void, q: *mut c_void) {
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::End(RetainedPc::from_raw(unwrap_pc_child(q))));
        return;
    }
    memexport::flush_all(this);
    export_skip::query_ends(this, unwrap_pc_child(q));
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) = std::mem::transmute(pc_slot(inner, 28));
    f(inner, unwrap_pc_child(q));
}

unsafe extern "system" fn ctx_get_data(
    this: *mut c_void,
    q: *mut c_void,
    data: *mut c_void,
    sz: u32,
    flags: u32,
) -> HRESULT {
    memexport::flush_all(this);
    if flags & 1 != 0 {
        memexport::submit(this, false);
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, u32, u32) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 29));
    f(inner, unwrap_pc_child(q), data, sz, flags)
}
unsafe extern "system" fn ctx_set_predication(this: *mut c_void, pred: *mut c_void, val: i32) {
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::SetPredication {
            pred: RetainedPc::from_raw(unwrap_pc_child(pred)),
            value: val,
        });
        return;
    }
    let inner = ctx_inner(this);
    if !pred.is_null() { memexport::before_predicate(this); }
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, i32) = std::mem::transmute(pc_slot(inner, 30));
    f(inner, unwrap_pc_child(pred), val);
}
// The extended mask has four 16-bit pixel lanes. Desktop D3D11 has
// one mask for all pixels, so only a uniform pattern is representable.
fn uniform_sample_mask(mask: u64) -> Option<u32> {
    ((mask & 0xffff) * 0x0001_0001_0001_0001 == mask).then_some(mask as u32)
}

unsafe fn apply_sample_mask(inner: *mut c_void, mask: u32) {
    let get: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut f32, *mut u32) =
        std::mem::transmute(pc_slot(inner, 91));
    let set: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32, u32) =
        std::mem::transmute(pc_slot(inner, 35));
    let mut state = ptr::null_mut();
    let mut factor = [0.0; 4];
    let mut current = 0;
    get(inner, &mut state, factor.as_mut_ptr(), &mut current);
    let state = RetainedPc(state); // OMGetBlendState returns an owned reference.
    if current != mask {
        set(inner, state.as_ptr(), factor.as_ptr(), mask);
    }
}

unsafe extern "system" fn ctx_set_sample_mask_v2(this: *mut c_void, mask: u64) {
    let Some(mask) = uniform_sample_mask(mask) else { return };
    if let Some(rec) = ctx_recorder(this) {
        if let Some(RecCmd::OMSetBlendState { sample_mask, .. }) = rec.cmds.last_mut() {
            *sample_mask = mask;
        } else {
            // The blend state may be inherited from the executing context.
            rec.cmds.push(RecCmd::OMSetSampleMask(mask));
        }
    } else {
        apply_sample_mask(ctx_inner(this), mask);
    }
}

unsafe extern "system" fn ctx_om_set_blend_state(
    this: *mut c_void,
    state: *mut c_void,
    factor: *const f32,
    sample_mask: u32,
) {
    if let Some(rec) = ctx_recorder(this) {
        let bf = if !factor.is_null() {
            [*factor, *factor.add(1), *factor.add(2), *factor.add(3)]
        } else {
            [1.0, 1.0, 1.0, 1.0]
        };
        rec.cmds.push(RecCmd::OMSetBlendState {
            state: RetainedPc::from_raw(unwrap_pc_child(state)),
            factor: bf,
            sample_mask,
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32, u32) =
        std::mem::transmute(pc_slot(inner, 35));
    f(inner, unwrap_pc_child(state), factor, sample_mask);
}
unsafe extern "system" fn ctx_om_set_dss(this: *mut c_void, state: *mut c_void, stencil_ref: u32) {
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::OMSetDepthStencilState {
            state: RetainedPc::from_raw(unwrap_pc_child(state)),
            stencil_ref,
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 36));
    f(inner, unwrap_pc_child(state), stencil_ref);
}
unsafe fn set_pc_rasterizer(inner: *mut c_void, state: *mut c_void) {
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) = std::mem::transmute(pc_slot(inner, 43));
    f(inner, state);
}
unsafe extern "system" fn ctx_rs_set_state(this: *mut c_void, state: *mut c_void) {
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::RSSetState(RetainedPc::from_raw(unwrap_pc_child(state))));
        return;
    }
    set_pc_rasterizer(ctx_inner(this), unwrap_pc_child(state));
}
unsafe extern "system" fn ctx_rs_set_viewports(this: *mut c_void, num: u32, vps: *const [f32; 6]) {
    if let Some(rec) = ctx_recorder(this) {
        let n = if vps.is_null() { 0 } else { (num as usize).min(16) };
        let v = if n > 0 { std::slice::from_raw_parts(vps, n).to_vec() } else { Vec::new() };
        if rec.suppressed_dummy_om && !v.is_empty() && v.iter().all(|vp| vp[2] <= 1.0 && vp[3] <= 1.0) {
            return;
        }
        rec.cmds.push(RecCmd::RSSetViewports(v));
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, u32, *const [f32; 6]) =
        std::mem::transmute(pc_slot(inner, 44));
    f(inner, num, vps);
}
unsafe extern "system" fn ctx_rs_set_scissor_rects(this: *mut c_void, num: u32, rects: *const [i32; 4]) {
    if let Some(rec) = ctx_recorder(this) {
        let n = if rects.is_null() { 0 } else { (num as usize).min(16) };
        let r = if n > 0 { std::slice::from_raw_parts(rects, n).to_vec() } else { Vec::new() };
        if rec.suppressed_dummy_om
            && !r.is_empty()
            && r.iter().all(|rc| rc[2].saturating_sub(rc[0]) <= 1 && rc[3].saturating_sub(rc[1]) <= 1)
        {
            return;
        }
        rec.cmds.push(RecCmd::RSSetScissorRects(r));
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, u32, *const [i32; 4]) =
        std::mem::transmute(pc_slot(inner, 45));
    f(inner, num, rects);
}
unsafe extern "system" fn ctx_clear_uav_uint(this: *mut c_void, uav: *mut c_void, vals: *const u32) {
    if let Some(rec) = ctx_recorder(this) {
        let v = if !vals.is_null() {
            [*vals, *vals.add(1), *vals.add(2), *vals.add(3)]
        } else {
            [0; 4]
        };
        rec.cmds.push(RecCmd::ClearUavUint {
            uav: RetainedPc::from_raw(unwrap_pc_child(uav)),
            vals: v,
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const u32) =
        std::mem::transmute(pc_slot(inner, 51));
    memexport::overwritten_view(unwrap_pc_child(uav));
    placement_uavs::overwritten_view(unwrap_pc_child(uav));
    f(inner, unwrap_pc_child(uav), vals);
}
unsafe extern "system" fn ctx_clear_uav_float(this: *mut c_void, uav: *mut c_void, vals: *const f32) {
    if let Some(rec) = ctx_recorder(this) {
        let v = if !vals.is_null() {
            [*vals, *vals.add(1), *vals.add(2), *vals.add(3)]
        } else {
            [0.0; 4]
        };
        rec.cmds.push(RecCmd::ClearUavFloat {
            uav: RetainedPc::from_raw(unwrap_pc_child(uav)),
            vals: v,
        });
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32) =
        std::mem::transmute(pc_slot(inner, 52));
    memexport::overwritten_view(unwrap_pc_child(uav));
    placement_uavs::overwritten_view(unwrap_pc_child(uav));
    f(inner, unwrap_pc_child(uav), vals);
}
unsafe extern "system" fn ctx_generate_mips(this: *mut c_void, srv: *mut c_void) {
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::GenerateMips(RetainedPc::from_raw(unwrap_pc_child(srv))));
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) = std::mem::transmute(pc_slot(inner, 54));
    f(inner, unwrap_pc_child(srv));
}
unsafe extern "system" fn ctx_cs_set_uavs(
    this: *mut c_void,
    start: u32,
    num: u32,
    arr: *const *mut c_void,
    init_counts: *const u32,
) {
    if let Some(rec) = ctx_recorder(this) {
        let n = if arr.is_null() { 0 } else { (num as usize).min(8) };
        let mut uavs = Vec::with_capacity(n);
        for i in 0..n {
            uavs.push(RetainedPc::from_raw(unwrap_pc_child(*arr.add(i))));
        }
        let ics = if !init_counts.is_null() && n > 0 {
            std::slice::from_raw_parts(init_counts, n).to_vec()
        } else {
            Vec::new()
        };
        rec.cmds.push(RecCmd::CSSetUavs { start, uavs, init_counts: ics });
        return;
    }
    let inner = ctx_inner(this);
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
        let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
        for i in 0..(num as usize) {
            let sl = (start as usize).saturating_add(i);
            if sl < 8 {
                v2.ce_inline_uavs[sl].active = false;
            }
        }
    }
    let mut buf = [ptr::null_mut(); 128];
    let pc_arr = unwrap_pc_array(arr, num as usize, &mut buf);
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32) =
        std::mem::transmute(pc_slot(inner, 68));
    f(inner, start, num, pc_arr, init_counts);
}

macro_rules! ctx_fwd {
    ($name:ident, $pc_slot:expr) => {
        unsafe extern "system" fn $name(
            this: *mut c_void,
            a1: usize,
            a2: usize,
            a3: usize,
            a4: usize,
            a5: usize,
            a6: usize,
            a7: usize,
            a8: usize,
            a9: usize,
        ) -> usize {
            let inner = ctx_inner(this);
            // PS/VSGetShaderResources and PS/VSGetShader must return what the title has set.
            if matches!($pc_slot, 73 | 74 | 76 | 84) {
                constant_ring::leave_buffers(this, inner);
            }
            let f: unsafe extern "system" fn(*mut c_void, usize, usize, usize, usize, usize, usize, usize, usize, usize) -> usize =
                std::mem::transmute(pc_slot(inner, $pc_slot));
            f(inner, a1, a2, a3, a4, a5, a6, a7, a8, a9)
        }
    };
}

macro_rules! ctx_u1 {
    ($name:ident, $pc_slot:expr) => {
        unsafe extern "system" fn $name(
            this: *mut c_void,
            a1: *mut c_void,
            a2: usize,
            a3: usize,
            a4: usize,
            a5: usize,
            a6: usize,
        ) -> usize {
            let inner = ctx_inner(this);
            let f: unsafe extern "system" fn(*mut c_void, *mut c_void, usize, usize, usize, usize, usize) -> usize =
                std::mem::transmute(pc_slot(inner, $pc_slot));
            f(inner, unwrap_pc_child(a1), a2, a3, a4, a5, a6)
        }
    };
}

macro_rules! ctx_arr23 {
    ($name:ident, $pc_slot:expr) => {
        unsafe extern "system" fn $name(
            this: *mut c_void,
            start: u32,
            num: u32,
            arr: *const *mut c_void,
            a4: usize,
            a5: usize,
        ) {
            if let Some(rec) = ctx_recorder(this) {
                let n = if arr.is_null() { 0 } else { (num as usize).min(128) };
                let mut objs = Vec::with_capacity(n);
                for i in 0..n {
                    objs.push(RetainedPc::from_raw(unwrap_pc_child(*arr.add(i))));
                }
                rec.cmds.push(RecCmd::BindSlotArray { pc_slot: $pc_slot, start, objs });
                return;
            }
            let inner = ctx_inner(this);
            let mut buf = [ptr::null_mut(); 128];
            let pc_arr = unwrap_pc_array(arr, num as usize, &mut buf);
            let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, usize, usize) =
                std::mem::transmute(pc_slot(inner, $pc_slot));
            f(inner, start, num, pc_arr, a4, a5);
        }
    };
}

macro_rules! ctx_cb_arr {
    ($name:ident, $pc_slot:expr, $stage:expr) => {
        unsafe extern "system" fn $name(
            this: *mut c_void,
            start: u32,
            num: u32,
            arr: *const *mut c_void,
            a4: usize,
            a5: usize,
        ) {
            let is_v2 = (*(this as *const D3D11ContextXObj)).abi_v2 != 0;
            if let Some(rec) = ctx_recorder(this) {
                let n = if arr.is_null() { 0 } else { (num as usize).min(128) };
                let mut wraps = Vec::with_capacity(n);
                let mut pcs = Vec::with_capacity(n);
                for i in 0..n {
                    let cb = *arr.add(i);
                    if is_v2 {
                        let slot = (start as usize).saturating_add(i);
                        if slot < 14 {
                            (*(this as *mut D3D11ContextXV2Obj)).pending_cbs[$stage][slot] = PendingPlaceCb::EMPTY;
                        }
                    }
                    wraps.push(RetainedChild::from_raw(cb));
                    pcs.push(RetainedPc::from_raw(unwrap_pc_child(cb)));
                }
                rec.cmds.push(RecCmd::BindCbArray {
                    pc_slot: $pc_slot,
                    stage: $stage as u8,
                    start,
                    wraps,
                    pcs,
                });
                return;
            }
            let inner = ctx_inner(this);
            if !arr.is_null() {
                for i in 0..(num as usize).min(128) {
                    let cb = *arr.add(i);
                    sync_child_if_placement(inner, cb, ptr::null());
                    if is_v2 {
                        let slot = (start as usize).saturating_add(i);
                        if slot < 14 {
                            (*(this as *mut D3D11ContextXV2Obj)).pending_cbs[$stage][slot] = PendingPlaceCb::EMPTY;
                        }
                    }
                }
            }
            let mut buf = [ptr::null_mut(); 128];
            let pc_arr = unwrap_pc_array(arr, num as usize, &mut buf);
            let n_sh = (num as usize).min(128);
            if !arr.is_null() && !pc_arr.is_null() {
                v2_shadow_cb_arr(
                    this,
                    $pc_slot,
                    start,
                    std::slice::from_raw_parts(arr, n_sh),
                    &buf[..n_sh],
                );
            }
            let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, usize, usize) =
                std::mem::transmute(pc_slot(inner, $pc_slot));
            f(inner, start, num, pc_arr, a4, a5);
        }
    };
}

macro_rules! ctx_srv_v2 {
    ($name:ident, $pc_slot:expr) => {
        unsafe extern "system" fn $name(
            this: *mut c_void,
            a1: usize,
            a2: usize,
            a3: usize,
        ) {
            // Xbox One ABI v2+ (6.2.13348): XXSetShaderResources(ppSRVs, StartSlot, ((NumViews*8 - 1) << 16) | CeRamOffset)
            // Fall back to standard (StartSlot, NumViews, ppSRVs) if a1 <= 128 and a3 looks like a pointer.
            let (start, num, arr) = if a1 > 0x1000 {
                let dwords_m1 = (a3 >> 16) as u32;
                let count = ((dwords_m1.saturating_add(1)) / 8).clamp(1, 128);
                (a2 as u32, count, a1 as *const *mut c_void)
            } else if a3 > 0x1000 {
                (a1 as u32, (a2 as u32).min(128), a3 as *const *mut c_void)
            } else {
                return;
            };
            if let Some(rec) = ctx_recorder(this) {
                let n = if arr.is_null() { 0 } else { (num as usize).min(128) };
                let mut wraps = Vec::with_capacity(n);
                let mut pcs = Vec::with_capacity(n);
                for i in 0..n {
                    let s = *arr.add(i);
                    wraps.push(RetainedChild::from_raw(s));
                    pcs.push(RetainedPc::from_raw(unwrap_pc_child(s)));
                }
                rec.cmds.push(RecCmd::BindSrvArray {
                    pc_slot: $pc_slot,
                    start,
                    wraps,
                    pcs,
                });
                return;
            }
            let inner = ctx_inner(this);
            if !arr.is_null() {
                for i in 0..(num as usize).min(128) {
                    sync_child_if_placement(inner, *arr.add(i), ptr::null());
                }
            }
            let mut buf = [ptr::null_mut(); 128];
            let pc_arr = unwrap_pc_array(arr, num as usize, &mut buf);
            let n_sh = (num as usize).min(128);
            if !pc_arr.is_null() {
                v2_shadow_srv_arr(this, $pc_slot, start, &buf[..n_sh]);
            }
            let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
                std::mem::transmute(pc_slot(inner, $pc_slot));
            f(inner, start, num, pc_arr);
        }
    };
}

ctx_srv_v2!(ctx_ps_srv_v2, 8);
ctx_srv_v2!(ctx_vs_srv_v2, 25);
ctx_srv_v2!(ctx_gs_srv_v2, 31);
ctx_srv_v2!(ctx_hs_srv_v2, 59);
ctx_srv_v2!(ctx_ds_srv_v2, 63);
ctx_srv_v2!(ctx_cs_srv_v2, 67);

// Direct 1:1 forwards & unwrappers (Xbox slot N -> PC slot N-1, because of SetPrivateDataInterfaceGraphics @ slot 7)
ctx_fwd!(ctx_p04, 4); ctx_fwd!(ctx_p05, 5); ctx_fwd!(ctx_p06, 6);
ctx_cb_arr!(ctx_p07, 7, 0); ctx_arr23!(ctx_p08, 8); ctx_arr23!(ctx_p10, 10);
ctx_fwd!(ctx_p13, 13); ctx_u1!(ctx_p14, 14); ctx_u1!(ctx_p15, 15);
ctx_cb_arr!(ctx_p16, 16, 4); ctx_u1!(ctx_p17, 17); ctx_arr23!(ctx_p18, 18);
ctx_cb_arr!(ctx_p22, 22, 3); ctx_fwd!(ctx_p24, 24); ctx_arr23!(ctx_p25, 25);
ctx_arr23!(ctx_p26, 26); ctx_u1!(ctx_p27, 27); ctx_u1!(ctx_p28, 28);
ctx_u1!(ctx_p30, 30); ctx_arr23!(ctx_p31, 31);
ctx_arr23!(ctx_p32, 32);
ctx_u1!(ctx_p35, 35); ctx_u1!(ctx_p36, 36);
ctx_fwd!(ctx_p38, 38); ctx_u1!(ctx_p39, 39); ctx_u1!(ctx_p40, 40);
ctx_fwd!(ctx_p41, 41); ctx_u1!(ctx_p42, 42); ctx_u1!(ctx_p43, 43);
ctx_fwd!(ctx_p44, 44); ctx_fwd!(ctx_p45, 45);
ctx_u1!(ctx_p48, 48);
ctx_u1!(ctx_p50, 50); ctx_u1!(ctx_p51, 51); ctx_u1!(ctx_p52, 52);
unsafe extern "system" fn ctx_exec_command_list(this: *mut c_void, cmd_list: *mut c_void, restore: i32) {
    memexport::before_cpu_read_all();
    finish_vertex_ranges(this, None);
    let n = STAT_EXEC_CL.fetch_add(1, Ordering::Relaxed);
    if !cmd_list.is_null() && (*(cmd_list as *const D3D11CmdListObj)).magic == CMDLIST_WRAPPER_MAGIC {
        let cl = &*(cmd_list as *const D3D11CmdListObj);
        let is_nested = ctx_recorder(this).is_some();
        if n < 6 {
            crate::xlog_info!(
                "d3d11x: ExecuteCommandList(#{n}, cmds={}, nested={is_nested}, restore={restore})",
                cl.cmds.len()
            );
        }
        if let Some(rec) = ctx_recorder(this) {
            rec.cmds.push(RecCmd::ExecuteCommandList {
                cmds: std::sync::Arc::clone(&cl.cmds),
                restore: restore != 0,
            });
        } else {
            v2_flush_pending_cbs(this);
            ctx_flush_dirty_placement_buffers(this);
            if !cl.cmds.is_empty() {
                VLINE_SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
            }
            replay_recorded_cmds(this, &cl.cmds, 0, restore != 0);
        }
        return;
    }
    let inner = ctx_inner(this);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, i32) =
        std::mem::transmute(pc_slot(inner, 58));
    placement_cache::invalidate_all();
    constant_ring::leave_buffers(this, inner);
    f(inner, unwrap_pc_child(cmd_list), restore);
}
ctx_u1!(ctx_p54, 54); ctx_arr23!(ctx_p59, 59);
ctx_arr23!(ctx_p61, 61); ctx_cb_arr!(ctx_p62, 62, 1); ctx_arr23!(ctx_p63, 63);
ctx_arr23!(ctx_p65, 65); ctx_cb_arr!(ctx_p66, 66, 2); ctx_arr23!(ctx_p67, 67);
ctx_arr23!(ctx_p68, 68); ctx_arr23!(ctx_p70, 70); ctx_cb_arr!(ctx_p71, 71, 5);
ctx_fwd!(ctx_p72, 72); ctx_fwd!(ctx_p73, 73);
ctx_fwd!(ctx_p74, 74); ctx_fwd!(ctx_p75, 75); ctx_fwd!(ctx_p76, 76);
ctx_fwd!(ctx_p77, 77); ctx_fwd!(ctx_p78, 78); ctx_fwd!(ctx_p79, 79);
ctx_fwd!(ctx_p80, 80); ctx_fwd!(ctx_p81, 81); ctx_fwd!(ctx_p82, 82);
ctx_fwd!(ctx_p83, 83); ctx_fwd!(ctx_p84, 84); ctx_fwd!(ctx_p85, 85);
ctx_fwd!(ctx_p86, 86); ctx_fwd!(ctx_p87, 87); ctx_fwd!(ctx_p88, 88);
ctx_fwd!(ctx_p89, 89); ctx_fwd!(ctx_p90, 90); ctx_fwd!(ctx_p91, 91);
ctx_fwd!(ctx_p92, 92); ctx_fwd!(ctx_p93, 93); ctx_fwd!(ctx_p94, 94);
ctx_fwd!(ctx_p95, 95); ctx_fwd!(ctx_p96, 96); ctx_fwd!(ctx_p97, 97);
ctx_fwd!(ctx_p98, 98); ctx_fwd!(ctx_p99, 99); ctx_fwd!(ctx_p100, 100);
ctx_fwd!(ctx_p101, 101); ctx_fwd!(ctx_p102, 102); ctx_fwd!(ctx_p103, 103);
ctx_fwd!(ctx_p104, 104); ctx_fwd!(ctx_p105, 105); ctx_fwd!(ctx_p106, 106);
ctx_fwd!(ctx_p107, 107); ctx_fwd!(ctx_p108, 108); ctx_fwd!(ctx_p109, 109);
ctx_fwd!(ctx_p110, 110); ctx_fwd!(ctx_p112, 112);
ctx_fwd!(ctx_p113, 113); ctx_fwd!(ctx_p114, 114);

fn context_x_vtbl() -> &'static [usize; CTX_VTBL_LEN] {
    static V: std::sync::OnceLock<[usize; CTX_VTBL_LEN]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [ctx_noop as usize; CTX_VTBL_LEN];
        s[0] = ctx_qi as usize;
        s[1] = ctx_add_ref as usize;
        s[2] = ctx_release as usize;
        s[3] = ctx_get_device as usize;
        s[4] = ctx_p04 as usize;
        s[5] = ctx_p05 as usize;
        s[6] = ctx_p06 as usize;
        s[7] = ctx_noop as usize; // SetPrivateDataInterfaceGraphics
        // Xbox One ID3D11DeviceContext (ABI 6.2.11064..11294): slot k -> PC slot k-1
        s[8] = ctx_p07 as usize;  // VSSetConstantBuffers
        s[9] = ctx_p08 as usize;  // PSSetShaderResources
        s[10] = ctx_ps_set_shader as usize; // PSSetShader (1 arg)
        s[11] = ctx_p10 as usize; // PSSetSamplers
        s[12] = ctx_vs_set_shader as usize; // VSSetShader (1 arg)
        s[13] = ctx_draw_indexed as usize;  // DrawIndexed (packed u64: high=count, low=start)
        s[14] = ctx_draw as usize; // Draw
        s[15] = ctx_map as usize; // Map
        s[16] = ctx_unmap as usize; // Unmap
        s[17] = ctx_p16 as usize; // PSSetConstantBuffers
        s[18] = ctx_ia_set_input_layout as usize; // IASetInputLayout
        s[19] = ctx_ia_set_vertex_buffers as usize; // IASetVertexBuffers
        s[20] = ctx_ia_set_index_buffer as usize; // IASetIndexBuffer
        s[21] = ctx_draw_indexed_instanced_v1 as usize;
        s[22] = ctx_draw_instanced as usize;
        s[23] = ctx_p22 as usize; // GSSetConstantBuffers
        s[24] = ctx_gs_set_shader as usize; // GSSetShader
        s[25] = ctx_ia_set_topology as usize; // IASetPrimitiveTopology
        s[26] = ctx_p25 as usize; // VSSetShaderResources
        s[27] = ctx_p26 as usize; // VSSetSamplers
        s[28] = ctx_begin as usize; // Begin
        s[29] = ctx_end as usize; // End
        s[30] = ctx_get_data as usize; // GetData
        s[31] = ctx_set_predication as usize; // SetPredication
        s[32] = ctx_p31 as usize; // GSSetShaderResources
        s[33] = ctx_p32 as usize; // GSSetSamplers
        s[34] = ctx_om_set_render_targets as usize; // OMSetRenderTargets (ctx + 0x2B8!)
        s[35] = ctx_om_set_rt_uav as usize; s[36] = ctx_om_set_blend_state as usize; s[37] = ctx_om_set_dss as usize;
        s[38] = ctx_so_set_targets as usize; s[39] = ctx_draw_auto as usize; s[40] = ctx_draw_indexed_instanced_indirect as usize;
        s[41] = ctx_draw_instanced_indirect as usize; s[42] = ctx_dispatch as usize; s[43] = ctx_dispatch_indirect as usize;
        s[44] = ctx_rs_set_state as usize; s[45] = ctx_rs_set_viewports as usize; s[46] = ctx_rs_set_scissor_rects as usize;
        s[47] = ctx_copy_subresource_region as usize; s[48] = ctx_copy_resource as usize; s[49] = ctx_update_subresource as usize;
        s[50] = ctx_copy_structure_count as usize;
        s[51] = ctx_clear_rtv as usize; // ClearRenderTargetView (ctx + 0x340!)
        s[52] = ctx_clear_uav_uint as usize; s[53] = ctx_clear_uav_float as usize; s[54] = ctx_clear_dsv as usize;
        s[55] = ctx_generate_mips as usize; s[56] = ctx_set_min_lod as usize; s[57] = ctx_get_min_lod as usize;
        s[58] = ctx_resolve_subresource as usize; s[59] = ctx_exec_command_list as usize; s[60] = ctx_p59 as usize;
        s[61] = ctx_hs_set_shader as usize;
        s[62] = ctx_p61 as usize; s[63] = ctx_p62 as usize; s[64] = ctx_p63 as usize;
        s[65] = ctx_ds_set_shader as usize;
        s[66] = ctx_p65 as usize; s[67] = ctx_p66 as usize; s[68] = ctx_p67 as usize;
        s[69] = ctx_cs_set_uavs as usize;
        s[70] = ctx_cs_set_shader as usize;
        s[71] = ctx_p70 as usize; s[72] = ctx_p71 as usize; s[73] = ctx_p72 as usize;
        s[74] = ctx_p73 as usize; s[75] = ctx_p74 as usize; s[76] = ctx_p75 as usize;
        s[77] = ctx_p76 as usize; s[78] = ctx_p77 as usize; s[79] = ctx_p78 as usize;
        s[80] = ctx_p79 as usize; s[81] = ctx_p80 as usize; s[82] = ctx_p81 as usize;
        s[83] = ctx_p82 as usize; s[84] = ctx_p83 as usize; s[85] = ctx_p84 as usize;
        s[86] = ctx_p85 as usize; s[87] = ctx_p86 as usize; s[88] = ctx_p87 as usize;
        s[89] = ctx_p88 as usize; s[90] = ctx_om_get_render_targets as usize; s[91] = ctx_p90 as usize;
        s[92] = ctx_p91 as usize; s[93] = ctx_p92 as usize; s[94] = ctx_p93 as usize;
        s[95] = ctx_p94 as usize; s[96] = ctx_p95 as usize; s[97] = ctx_p96 as usize;
        s[98] = ctx_p97 as usize; s[99] = ctx_p98 as usize; s[100] = ctx_p99 as usize;
        s[101] = ctx_p100 as usize; s[102] = ctx_p101 as usize; s[103] = ctx_p102 as usize;
        s[104] = ctx_p103 as usize; s[105] = ctx_p104 as usize; s[106] = ctx_p105 as usize;
        s[107] = ctx_p106 as usize; s[108] = ctx_p107 as usize; s[109] = ctx_p108 as usize;
        s[110] = ctx_p109 as usize; s[111] = ctx_clear_state as usize; s[112] = ctx_flush as usize;
        s[113] = ctx_p112 as usize; s[114] = ctx_p113 as usize; s[115] = ctx_finish_command_list as usize;
        // ID3D11DeviceContextX (ABI 6.2.11064..6.2.11294, starting at slot 141 = PIXBeginEvent):
        s[155] = ctx_insert_fence as usize;
        s[161] = ctx_ps_fast_cb as usize;
        s[162] = ctx_ps_fast_srv as usize;
        s[163] = ctx_ps_fast_smp as usize;
        s[164] = ctx_vs_fast_cb as usize;
        s[165] = ctx_vs_fast_srv as usize;
        s[166] = ctx_vs_fast_smp as usize;
        s[167] = ctx_gs_fast_cb as usize;
        s[168] = ctx_gs_fast_srv as usize;
        s[169] = ctx_gs_fast_smp as usize;
        s[170] = ctx_cs_fast_cb as usize;
        s[171] = ctx_cs_fast_srv as usize;
        s[172] = ctx_cs_fast_smp as usize;
        s[173] = ctx_hs_fast_cb as usize;
        s[174] = ctx_hs_fast_srv as usize;
        s[175] = ctx_hs_fast_smp as usize;
        s[176] = ctx_ds_fast_cb as usize;
        s[177] = ctx_ds_fast_srv as usize;
        s[178] = ctx_ds_fast_smp as usize;
        s[179] = ctx_ia_fast_vb as usize;
        s[180] = ctx_ia_fast_ib as usize;
        s[181] = ctx_ps_place_cb as usize;
        s[182] = ctx_ps_place_srv as usize;
        s[183] = ctx_vs_place_cb as usize;
        s[184] = ctx_vs_place_srv as usize;
        s[185] = ctx_gs_place_cb as usize;
        s[186] = ctx_gs_place_srv as usize;
        s[187] = ctx_cs_place_cb as usize;
        s[188] = ctx_cs_place_srv as usize;
        s[189] = ctx_hs_place_cb as usize;
        s[190] = ctx_hs_place_srv as usize;
        s[191] = ctx_ds_place_cb as usize;
        s[192] = ctx_ds_place_srv as usize;
        s[193] = ctx_ia_place_vb as usize;
        s[194] = ctx_ia_place_ib as usize;
        s[207] = ctx_om_set_dss_x as usize;
        s[209] = ctx_make_ce_space as usize;
        s[210] = ctx_set_fast_resources_debug as usize;
        s[211] = ctx_begin_resource_batch as usize;
        s[212] = ctx_end_resource_batch as usize;
        s[213] = ctx_set_fast_resources_from_batch_debug as usize;
        s[215] = ctx_write_value_eop as usize;
        s[216] = ctx_copy_mem_to_mem as usize;
        s[217] = ctx_fill_mem_u32 as usize;
        s[226] = ctx_clear_rtv_x as usize;
        s[264] = ctx_write_value_eop64 as usize;
        s
    })
}

/// Xbox One ABI v2+ (`>= 6.2.13346`, `version >= 0x20000`):
/// - `ID3D11DeviceChild` adds `SetName` at slot 8 (+1 shift on slots 9..25 vs v1).
/// - `IASetPrimitiveTopology` is inlined into `D3D11XShaderUserDataManagerDraw::m_Topology` (+0x170)
///   and removed from the vtable, so slots 26..115 (`VSSetShaderResources`..`FinishCommandList`)
///   re-align with v1!
/// - `ID3D11DeviceContextX` adds `PIXBeginEventEx` (142) and `PIXSetMarkerEx` (145), shifting
///   ContextX methods by +2 (`InsertFence` @ 157, `MakeCeSpace` @ 211, `SetFastResources_Debug` @ 212).
fn context_x_vtbl_v2() -> &'static [usize; CTX_VTBL_LEN] {
    static V: std::sync::OnceLock<[usize; CTX_VTBL_LEN]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let v1 = context_x_vtbl();
        let mut s = [ctx_noop as usize; CTX_VTBL_LEN];
        // ID3D11DeviceChild (0..8)
        s[0..8].copy_from_slice(&v1[0..8]);
        s[8] = ctx_noop as usize; // SetName(LPCWSTR)
        // ID3D11DeviceContext BEFORE inline IASetPrimitiveTopology (9..25 = v1 8..24)
        s[9] = ctx_p07 as usize;                  // VSSetConstantBuffers
        s[10] = ctx_ps_srv_v2 as usize;           // PSSetShaderResources (v2 packed CE-RAM signature)
        s[11] = ctx_ps_set_shader as usize;       // PSSetShader
        s[12] = ctx_p10 as usize;                 // PSSetSamplers
        s[13] = ctx_vs_set_shader as usize;       // VSSetShader
        s[14] = ctx_draw_indexed as usize;        // DrawIndexed (packed u64)
        s[15] = ctx_draw as usize;                // Draw
        s[16] = ctx_map as usize;                 // Map
        s[17] = ctx_unmap as usize;               // Unmap
        s[18] = ctx_p16 as usize;                 // PSSetConstantBuffers
        s[19] = ctx_ia_set_input_layout as usize; // IASetInputLayout
        s[20] = ctx_ia_set_vertex_buffers as usize; // IASetVertexBuffers
        s[21] = ctx_ia_set_index_buffer_v2 as usize; // IASetIndexBuffer(hw_fmt, buf, off)
        s[22] = ctx_draw_indexed_instanced_v2 as usize;
        s[23] = ctx_draw_instanced as usize;
        s[24] = ctx_p22 as usize;                 // GSSetConstantBuffers
        s[25] = ctx_gs_set_shader as usize;       // GSSetShader
        // ID3D11DeviceContext AFTER removed inline IASetPrimitiveTopology (26..115 == v1 26..115!)
        s[26..=115].copy_from_slice(&v1[26..=115]);
        // Override remaining *SetShaderResources slots for ABI v2 packed CE-RAM signature
        s[26] = ctx_vs_srv_v2 as usize;           // VSSetShaderResources
        s[32] = ctx_gs_srv_v2 as usize;           // GSSetShaderResources
        s[60] = ctx_hs_srv_v2 as usize;           // HSSetShaderResources
        s[64] = ctx_ds_srv_v2 as usize;           // DSSetShaderResources
        s[68] = ctx_cs_srv_v2 as usize;           // CSSetShaderResources
        // ID3D11DeviceContextX (ABI >= 6.2.13346: +2 vs v1 for PIXBeginEventEx & PIXSetMarkerEx):
        if d3d11_diag_enabled() {
            s[154] = ctx_v2_s154 as usize;
            s[156] = ctx_v2_s156 as usize;
            s[158] = ctx_v2_s158 as usize;
            s[199] = ctx_v2_s199 as usize;
            s[200] = ctx_v2_s200 as usize;
        }
        s[155] = ctx_flush_gpu_cache_range as usize;
        s[157] = ctx_insert_fence as usize;
        s[159] = ctx_remap_cb_v2 as usize;
        s[160] = ctx_remap_srv_v2 as usize;
        s[163] = ctx_ps_fast_cb as usize;
        s[164] = ctx_ps_fast_srv as usize;
        s[165] = ctx_ps_fast_smp as usize;
        s[166] = ctx_vs_fast_cb as usize;
        s[167] = ctx_vs_fast_srv as usize;
        s[168] = ctx_vs_fast_smp as usize;
        s[169] = ctx_gs_fast_cb as usize;
        s[170] = ctx_gs_fast_srv as usize;
        s[171] = ctx_gs_fast_smp as usize;
        s[172] = ctx_cs_fast_cb as usize;
        s[173] = ctx_cs_fast_srv as usize;
        s[174] = ctx_cs_fast_smp as usize;
        s[175] = ctx_hs_fast_cb as usize;
        s[176] = ctx_hs_fast_srv as usize;
        s[177] = ctx_hs_fast_smp as usize;
        s[178] = ctx_ds_fast_cb as usize;
        s[179] = ctx_ds_fast_srv as usize;
        s[180] = ctx_ds_fast_smp as usize;
        s[181] = ctx_ia_fast_vb as usize;
        s[182] = ctx_ia_fast_ib as usize;
        s[183] = ctx_ps_place_cb as usize;
        s[184] = ctx_ps_place_srv as usize;
        s[185] = ctx_vs_place_cb as usize;
        s[186] = ctx_vs_place_srv as usize;
        s[187] = ctx_gs_place_cb as usize;
        s[188] = ctx_gs_place_srv as usize;
        s[189] = ctx_cs_place_cb as usize;
        s[190] = ctx_cs_place_srv as usize;
        s[191] = ctx_hs_place_cb as usize;
        s[192] = ctx_hs_place_srv as usize;
        s[193] = ctx_ds_place_cb as usize;
        s[194] = ctx_ds_place_srv as usize;
        s[195] = ctx_ia_place_vb as usize;
        s[196] = ctx_ia_place_ib as usize;
        s[209] = ctx_om_set_dss_x as usize;
        s[210] = ctx_set_sample_mask_v2 as usize;
        s[211] = ctx_make_ce_space as usize;
        s[212] = ctx_set_fast_resources_debug as usize;
        s[213] = ctx_begin_resource_batch as usize;
        s[214] = ctx_end_resource_batch as usize;
        s[215] = ctx_set_fast_resources_from_batch_debug as usize;
        s[217] = ctx_write_value_eop as usize;
        s[218] = ctx_copy_mem_to_mem as usize;
        s[219] = ctx_fill_mem_u32 as usize;
        s[228] = ctx_clear_rtv_x as usize;
        s[229] = ctx_v2_query_compression as usize;
        s[248] = ctx_v2_s248 as usize;
        s[254] = queries::wait_on_address as usize;
        s[255] = queries::write_timestamp as usize;
        s[266] = ctx_write_value_eop64 as usize;
        if d3d11_diag_enabled() {
            slot_diag::install(&mut s);
        }
        s
    })
}

// ---------------------------------------------------------------------------------------
// D3D11DeviceXWrapper (Xbox One ID3D11DeviceX vtable: extra slot 37 SetPrivateDataInterfaceGraphics)
// ---------------------------------------------------------------------------------------

const DEVICE_WRAPPER_MAGIC: u64 = 0x5543_4C44_3131_5844; // "UCLD11XD"

#[repr(C)]
struct D3D11DeviceXObj {
    vtbl: *const [usize; 90],
    refs: AtomicU32,
    abi_v2: u32,
    magic: u64,
    inner: *mut c_void,       // real PC ID3D11Device
    ctx_wrapper: *mut c_void, // wrapped D3D11ContextXObj
}

unsafe fn unwrap_pc_device(p: *mut c_void) -> *mut c_void {
    if p.is_null() {
        return ptr::null_mut();
    }
    let obj = p as *const D3D11DeviceXObj;
    if (*obj).magic == DEVICE_WRAPPER_MAGIC {
        (*obj).inner
    } else if (*(p as *const DxgiDeviceObj)).magic == DXGI_DEVICE_WRAPPER_MAGIC {
        (*(p as *const DxgiDeviceObj)).inner
    } else {
        p
    }
}

unsafe extern "system" fn dev_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    if riid.is_null() { *ppv = ptr::null_mut(); return E_POINTER; }
    let obj = &*(this as *mut D3D11DeviceXObj);
    let g = *riid;
    if g == trident::DEVICE && obj.abi_v2 == 1 {
        return trident::create(this, g, ppv);
    }
    if is_std_d3d11() && g == IID_ID3D11_PERF_DEVICEX {
        dev_add_ref(this);
        *ppv = Box::into_raw(Box::new(D3D11DeviceXEarlyObj {
            vtbl: device_x_early_vtbl(),
            refs: AtomicU32::new(1),
            _pad: 0,
            dev_wrapper: this,
        })) as *mut c_void;
        return S_OK;
    }
    if g == IID_IUNKNOWN
        || g == IID_IGRAPHICS_UNKNOWN
        || g == IID_ID3D11_DEVICE
        || g == IID_ID3D11_DEVICE1
        || g == IID_ID3D11_DEVICE2
        || g == IID_ID3D11_DEVICEX
        || g == IID_ID3D11_PERF_DEVICEX
    {
        dev_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    if g == IID_IDXGI_DEVICE || g == IID_IDXGI_DEVICE1 || g == IID_IDXGI_DEVICE2 {
        let pc_dev: ID3D11Device = ID3D11Device::from_raw_borrowed(&obj.inner).unwrap().clone();
        match pc_dev.cast::<IDXGIDevice>() {
            Ok(dxgi_dev) => {
                *ppv = wrap_dxgi_device(dxgi_dev, this);
                return S_OK;
            }
            Err(e) => return e.code().0,
        }
    }
    if g == IID_ID3D11_MULTITHREAD || is_std_d3d11() {
        let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(pc_slot(obj.inner, 0));
        let hr = qi(obj.inner, riid, ppv);
        if hr >= 0 {
            return hr;
        }
    }
    crate::xlog_info!("d3d11x: ID3D11DeviceX::QI unknown {g}");
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn dev_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut D3D11DeviceXObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn dev_release(this: *mut c_void) -> u32 {
    let obj = this as *mut D3D11DeviceXObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot((*obj).inner, 2));
        rel((*obj).inner);
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}

unsafe fn flush_initial_tex_data(
    dim: u32,
    width: u32,
    height: u32,
    depth: u32,
    array_sz: u32,
    mip_levels: u32,
    fmt: u32,
    data: *const c_void,
) {
    if data.is_null() {
        return;
    }
    let Some((elem_log2, blk_dim)) = crate::hle::xg::element(fmt) else {
        memexport::before_cpu_read_all();
        return;
    };
    let (bpe, blk) = (1usize << elem_log2, (blk_dim as usize).max(1));
    let max_dim = width.max(height).max(depth).max(1);
    let max_mips = (u32::BITS - max_dim.leading_zeros()).max(1);
    let mips = if mip_levels == 0 { max_mips } else { mip_levels.min(max_mips) } as usize;
    let slices = array_sz.max(1) as usize;
    let Some(total) = slices.checked_mul(mips) else {
        memexport::before_cpu_read_all();
        return;
    };
    let subs = std::slice::from_raw_parts(data.cast::<D3D11_SUBRESOURCE_DATA>(), total);
    for (idx, sub) in subs.iter().enumerate() {
        if sub.pSysMem.is_null() {
            continue;
        }
        let m = idx % mips;
        let w = (width >> m).max(1) as usize;
        let h = (height >> m).max(1) as usize;
        let dp = (depth >> m).max(1) as usize;
        let bytes = match dim {
            1 => w.div_ceil(blk).checked_mul(bpe),
            2 => {
                let row = if sub.SysMemPitch != 0 {
                    Some(sub.SysMemPitch as usize)
                } else {
                    w.div_ceil(blk).checked_mul(bpe)
                };
                row.and_then(|rp| rp.checked_mul(h.div_ceil(blk)))
            }
            3 if sub.SysMemSlicePitch != 0 => (sub.SysMemSlicePitch as usize).checked_mul(dp),
            _ => None,
        };
        match bytes {
            Some(len) => memexport::before_cpu_read(sub.pSysMem as usize, len),
            None => {
                memexport::before_cpu_read_all();
                return;
            }
        }
    }
}

unsafe extern "system" fn dev_create_buffer(
    this: *mut c_void,
    desc: *const D3D11_BUFFER_DESC,
    data: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    let mut d = *desc;
    d.MiscFlags = convert_misc_flags(d.MiscFlags);
    if d.Usage == D3D11_USAGE_IMMUTABLE && data.is_null() {
        d.Usage = D3D11_USAGE_DEFAULT;
    }
    if !data.is_null() {
        let src = (*data.cast::<D3D11_SUBRESOURCE_DATA>()).pSysMem;
        memexport::before_cpu_read(src as usize, d.ByteWidth as usize);
    }
    STAT_CREATE_BUF.fetch_add(1, Ordering::Relaxed);
    let f: unsafe extern "system" fn(*mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 3));
    let mut pc_out: *mut c_void = ptr::null_mut();
    let hr = f(obj.inner, &d, data, if out.is_null() { ptr::null_mut() } else { &mut pc_out });
    if !out.is_null() {
        *out = if hr >= 0 && !pc_out.is_null() {
            let w = wrap_child(pc_out, ChildKind::Resource, this);
            if !is_std_d3d11() {
                let child = &mut *(w as *mut D3D11ChildObj);
                // Inline 16-byte buffer descriptor @ +0x20 read by CE-RAM resource batch builders.
                child.xbox_data[0] = DESC_CB_MAGIC;
                child.xbox_data[1] = w as usize as u64;
            }
            w
        } else {
            ptr::null_mut()
        };
    }
    if hr < 0 {
        if hr as u32 == 0x887A_0005 {
            log_device_removed_reason(obj.inner, "CreateBuffer");
        }
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 12 {
            crate::xlog_warn!(
                "d3d11x: CreateBuffer failed hr={:#x} (bytes={}, usage={:?}, bind={:#x}, cpu={:#x}, misc={:#x}->{:#x})",
                hr as u32, d.ByteWidth, d.Usage, d.BindFlags, d.CPUAccessFlags, (*desc).MiscFlags, d.MiscFlags
            );
        }
    }
    hr
}

unsafe extern "system" fn dev_create_tex1d(
    this: *mut c_void,
    desc: *const D3D11_TEXTURE1D_DESC,
    data: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    let mut d = *desc;
    d.MiscFlags = convert_misc_flags(d.MiscFlags);
    if d.Usage == D3D11_USAGE_IMMUTABLE && data.is_null() {
        d.Usage = D3D11_USAGE_DEFAULT;
    }
    flush_initial_tex_data(1, d.Width, 1, 1, d.ArraySize, d.MipLevels, d.Format.0 as u32, data);
    let f: unsafe extern "system" fn(*mut c_void, *const D3D11_TEXTURE1D_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 4));
    let mut pc_out: *mut c_void = ptr::null_mut();
    let hr = f(obj.inner, &d, data, if out.is_null() { ptr::null_mut() } else { &mut pc_out });
    if !out.is_null() {
        *out = if hr >= 0 && !pc_out.is_null() {
            let w = wrap_child(pc_out, ChildKind::Resource, this);
            if !is_std_d3d11() {
                let child = &mut *(w as *mut D3D11ChildObj);
                // Inline 16-byte buffer descriptor @ +0x20 read by CE-RAM resource batch builders.
                child.xbox_data[0] = DESC_CB_MAGIC;
                child.xbox_data[1] = w as usize as u64;
            }
            w
        } else {
            ptr::null_mut()
        };
    }
    hr
}

unsafe extern "system" fn dev_create_tex2d(
    this: *mut c_void,
    desc: *const D3D11_TEXTURE2D_DESC,
    data: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    let mut d = *desc;
    d.MiscFlags = convert_misc_flags(d.MiscFlags);
    if d.SampleDesc.Quality != 0 && d.SampleDesc.Quality < 0xFFFF_FFFE {
        d.SampleDesc.Quality = 0;
    }
    if d.Usage == D3D11_USAGE_IMMUTABLE && data.is_null() {
        d.Usage = D3D11_USAGE_DEFAULT;
    }
    flush_initial_tex_data(
        2, d.Width, d.Height, 1, d.ArraySize, d.MipLevels, d.Format.0 as u32, data,
    );
    STAT_CREATE_TEX2D.fetch_add(1, Ordering::Relaxed);
    let f: unsafe extern "system" fn(*mut c_void, *const D3D11_TEXTURE2D_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 5));
    let mut pc_out: *mut c_void = ptr::null_mut();
    let hr = f(obj.inner, &d, data, if out.is_null() { ptr::null_mut() } else { &mut pc_out });
    if !out.is_null() {
        *out = if hr >= 0 && !pc_out.is_null() {
            let w = wrap_child(pc_out, ChildKind::Resource, this);
            if !is_std_d3d11() {
                let child = &mut *(w as *mut D3D11ChildObj);
                // Inline 16-byte buffer descriptor @ +0x20 read by CE-RAM resource batch builders.
                child.xbox_data[0] = DESC_CB_MAGIC;
                child.xbox_data[1] = w as usize as u64;
            }
            w
        } else {
            ptr::null_mut()
        };
    }
    if hr >= 0 && d3d11_diag_enabled() && d.Width == 1 && d.Height == 1 {
        static D1: AtomicU32 = AtomicU32::new(0);
        if D1.fetch_add(1, Ordering::Relaxed) < 32 {
            crate::xlog_info!(
                "d3d11x: DIAG Create1x1Tex(fmt={}, ms={}, bind={:#x}) -> pc={:#x}",
                d.Format.0, d.SampleDesc.Count, d.BindFlags, pc_out as usize
            );
        }
    }
    if hr >= 0 && d3d11_diag_enabled() && (d.SampleDesc.Count > 1 || (d.BindFlags & 0x60) != 0) {
        static DN: AtomicU32 = AtomicU32::new(0);
        if DN.fetch_add(1, Ordering::Relaxed) < 40 {
            crate::xlog_info!(
                "d3d11x: DIAG CreateTex2D({}x{}, mips={}, arr={}, fmt={}, ms={}, bind={:#x}) -> pc={:#x}",
                d.Width, d.Height, d.MipLevels, d.ArraySize, d.Format.0, d.SampleDesc.Count, d.BindFlags, pc_out as usize
            );
        }
    }
    if hr < 0 {
        if hr as u32 == 0x887A_0005 {
            log_device_removed_reason(obj.inner, "CreateTexture2D");
        }
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 12 {
            crate::xlog_warn!(
                "d3d11x: CreateTexture2D failed hr={:#x} ({}x{}, mips={}, arr={}, fmt={:?}, samples={}, bind={:#x}, misc={:#x}->{:#x})",
                hr as u32, d.Width, d.Height, d.MipLevels, d.ArraySize, d.Format, d.SampleDesc.Count, d.BindFlags, (*desc).MiscFlags, d.MiscFlags
            );
        }
    }
    hr
}

unsafe extern "system" fn dev_create_tex3d(
    this: *mut c_void,
    desc: *const D3D11_TEXTURE3D_DESC,
    data: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    let mut d = *desc;
    d.MiscFlags = convert_misc_flags(d.MiscFlags);
    if d.Usage == D3D11_USAGE_IMMUTABLE && data.is_null() {
        d.Usage = D3D11_USAGE_DEFAULT;
    }
    flush_initial_tex_data(3, d.Width, d.Height, d.Depth, 1, d.MipLevels, d.Format.0 as u32, data);
    let f: unsafe extern "system" fn(*mut c_void, *const D3D11_TEXTURE3D_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 6));
    let mut pc_out: *mut c_void = ptr::null_mut();
    let hr = f(obj.inner, &d, data, if out.is_null() { ptr::null_mut() } else { &mut pc_out });
    if !out.is_null() {
        *out = if hr >= 0 && !pc_out.is_null() {
            let w = wrap_child(pc_out, ChildKind::Resource, this);
            if !is_std_d3d11() {
                let child = &mut *(w as *mut D3D11ChildObj);
                // Inline 16-byte buffer descriptor @ +0x20 read by CE-RAM resource batch builders.
                child.xbox_data[0] = DESC_CB_MAGIC;
                child.xbox_data[1] = w as usize as u64;
            }
            w
        } else {
            ptr::null_mut()
        };
    }
    hr
}

/// Converts a `D3D11_UNORDERED_ACCESS_VIEW_DESC` (20 bytes) for a buffer UAV
/// (`D3D11_UAV_DIMENSION_BUFFER == 1`) into a matching `D3D11_SHADER_RESOURCE_VIEW_DESC`
/// (24 bytes). Console GPU descriptors allow reading a buffer UAV descriptor directly in
/// a shader resource slot; PC D3D11 requires an `ID3D11ShaderResourceView`.
fn uav_buffer_desc_to_srv_desc(uav_desc: [u8; 20]) -> Option<[u8; 24]> {
    let fmt = u32::from_le_bytes(uav_desc[0..4].try_into().ok()?);
    let dim = u32::from_le_bytes(uav_desc[4..8].try_into().ok()?);
    let first = u32::from_le_bytes(uav_desc[8..12].try_into().ok()?);
    let count = u32::from_le_bytes(uav_desc[12..16].try_into().ok()?);
    let flags = u32::from_le_bytes(uav_desc[16..20].try_into().ok()?);
    if dim != 1 || count == 0 {
        return None;
    }
    let mut srv = [0u8; 24];
    srv[0..4].copy_from_slice(&fmt.to_le_bytes());
    if (flags & 1) != 0 {
        // D3D11_BUFFER_UAV_FLAG_RAW -> D3D11_SRV_DIMENSION_BUFFEREX (11) + RAW (1).
        srv[4..8].copy_from_slice(&11u32.to_le_bytes());
        srv[8..12].copy_from_slice(&first.to_le_bytes());
        srv[12..16].copy_from_slice(&count.to_le_bytes());
        srv[16..20].copy_from_slice(&1u32.to_le_bytes());
    } else {
        // Typed buffer UAV -> D3D11_SRV_DIMENSION_BUFFER (1).
        srv[4..8].copy_from_slice(&1u32.to_le_bytes());
        srv[8..12].copy_from_slice(&first.to_le_bytes());
        srv[12..16].copy_from_slice(&count.to_le_bytes());
    }
    Some(srv)
}

unsafe fn create_srv_from_pc_uav(ctx_wrap: *mut c_void, pc_uav: *mut c_void) -> *mut c_void {
    if ctx_wrap.is_null() || pc_uav.is_null() || !is_live_pc_srv(pc_uav) {
        return ptr::null_mut();
    }
    let pc_dev = unwrap_pc_device((*(ctx_wrap as *const D3D11ContextXObj)).dev_wrapper);
    if pc_dev.is_null() {
        return ptr::null_mut();
    }
    let mut uav_desc = [0u8; 20];
    let get_desc: unsafe extern "system" fn(*mut c_void, *mut u8) =
        std::mem::transmute(pc_slot(pc_uav, 8));
    get_desc(pc_uav, uav_desc.as_mut_ptr());
    let Some(srv_desc) = uav_buffer_desc_to_srv_desc(uav_desc) else {
        return ptr::null_mut();
    };
    let mut pc_res: *mut c_void = ptr::null_mut();
    let get_res: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) =
        std::mem::transmute(pc_slot(pc_uav, 7));
    get_res(pc_uav, &mut pc_res);
    if pc_res.is_null() {
        return ptr::null_mut();
    }
    let mut pc_srv: *mut c_void = ptr::null_mut();
    let create_srv: unsafe extern "system" fn(*mut c_void, *mut c_void, *const u8, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(pc_dev, 7));
    let hr = create_srv(pc_dev, pc_res, srv_desc.as_ptr(), &mut pc_srv);
    let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
        std::mem::transmute(pc_slot(pc_res, 2));
    rel(pc_res);
    if hr >= 0 && !pc_srv.is_null() {
        pc_srv
    } else {
        ptr::null_mut()
    }
}

unsafe fn populate_view_resource_field(view_wrap: *mut c_void, res: *mut c_void) {
    if !view_wrap.is_null() && child_kind_of(res) == Some(ChildKind::Resource) {
        let child = &mut *(view_wrap as *mut D3D11ChildObj);
        child_add_ref(res);
        child.xbox_data[0] = res as usize as u64;
        child.view_owns_res_ref = 1;
    }
}

unsafe fn record_view_dims(view_wrap: *mut c_void, pc_res: *mut c_void, desc: *const c_void, is_dsv: bool) {
    if view_wrap.is_null() || pc_res.is_null() {
        return;
    }
    let mut dim: u32 = 0;
    let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) =
        std::mem::transmute(pc_slot(pc_res, 7));
    get_type(pc_res, &mut dim);
    if dim != 3 {
        return;
    }
    let mut td: D3D11_TEXTURE2D_DESC = std::mem::zeroed();
    let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) =
        std::mem::transmute(pc_slot(pc_res, 10));
    get_desc(pc_res, &mut td);
    let mut mip: u32 = 0;
    if !desc.is_null() {
        let view_dim = ptr::read_unaligned((desc as *const u8).add(4) as *const u32);
        if is_dsv {
            // D3D11_DSV_DIMENSION_TEXTURE2D(3), TEXTURE2DARRAY(4): MipSlice @ +12 (after Flags @ +8)
            if view_dim == 3 || view_dim == 4 {
                mip = ptr::read_unaligned((desc as *const u8).add(12) as *const u32);
            }
        } else {
            // D3D11_RTV_DIMENSION_TEXTURE2D(4), TEXTURE2DARRAY(5): MipSlice @ +8
            if view_dim == 4 || view_dim == 5 {
                mip = ptr::read_unaligned((desc as *const u8).add(8) as *const u32);
            }
        }
    }
    let shift = mip.min(15);
    let child = &mut *(view_wrap as *mut D3D11ChildObj);
    child.view_w = (td.Width >> shift).max(1);
    child.view_h = (td.Height >> shift).max(1);
    child.view_ms = td.SampleDesc.Count.max(1);
    child.view_bind = td.BindFlags;
}

macro_rules! dev_create_view {
    ($name:ident, $pc_slot:expr) => {
        unsafe extern "system" fn $name(
            this: *mut c_void,
            res: *mut c_void,
            desc: *const c_void,
            out: *mut *mut c_void,
        ) -> HRESULT {
            let obj = &*(this as *mut D3D11DeviceXObj);
            let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(pc_slot(obj.inner, $pc_slot));
            let pc_res = unwrap_pc_child(res);
            let mut pc_out: *mut c_void = ptr::null_mut();
            let mut hr = if $pc_slot == 7 && placement_uavs::added_srv_access(pc_res) {
                E_INVALIDARG
            } else {
                f(obj.inner, pc_res, desc, if out.is_null() { ptr::null_mut() } else { &mut pc_out })
            };
            // Xbox One D3D11.X exposes GCN MSAA FMASK metadata by creating an R8_UINT (62)
            // Texture2D (dim=4) SRV directly on an MSAA color texture. PC D3D11 rejects cross-format
            // non-MSAA views on MSAA targets; synthesize a matching identity FMASK R8_UINT texture
            // where every sample maps directly to its own uncompressed fragment index.
            if $pc_slot == 7 && hr < 0 && !is_std_d3d11() && !desc.is_null() && !pc_res.is_null() && !out.is_null() {
                let vfmt = ptr::read_unaligned(desc as *const u32);
                let vdim = ptr::read_unaligned((desc as *const u8).add(4) as *const u32);
                if vfmt == 62 && vdim == 4 {
                    if let Some(synth) = try_synthesize_fmask_srv(obj.inner, pc_res, desc) {
                        pc_out = synth;
                        hr = S_OK;
                    }
                } else if matches!(vfmt, 20 | 22 | 40 | 41 | 45 | 47 | 55) {
                    let mut rdim = 0u32;
                    let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) =
                        std::mem::transmute(pc_slot(pc_res, 7));
                    get_type(pc_res, &mut rdim);
                    if rdim == 3 {
                        let mut td: D3D11_TEXTURE2D_DESC = std::mem::zeroed();
                        let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) =
                            std::mem::transmute(pc_slot(pc_res, 10));
                        get_desc(pc_res, &mut td);
                        if let Some(mapped_fmt) = remap_depth_srv_format(td.Format.0 as u32, vfmt) {
                            let mut patched = [0u8; 24];
                            ptr::copy_nonoverlapping(desc as *const u8, patched.as_mut_ptr(), patched.len());
                            ptr::write_unaligned(patched.as_mut_ptr() as *mut u32, mapped_fmt);
                            let retry_hr = f(obj.inner, pc_res, patched.as_ptr().cast(), &mut pc_out);
                            if retry_hr >= 0 && !pc_out.is_null() {
                                hr = retry_hr;
                            }
                        }
                    }
                }
            }
            if !out.is_null() {
                let w = if hr >= 0 && !pc_out.is_null() { wrap_child(pc_out, ChildKind::View, this) } else { ptr::null_mut() };
                if !w.is_null() && !is_std_d3d11() {
                    // Console ID3D11View stores m_pResource at +0x20 (xbox_data[0]).
                    populate_view_resource_field(w, res);
                    if $pc_slot == 7 || $pc_slot == 8 {
                        register_pc_srv(pc_out);
                        // Inline 32-byte view descriptor @ +0x30 (after m_pResource @ +0x20)
                        // copied by CE-RAM resource batch builders.
                        let child = &mut *(w as *mut D3D11ChildObj);
                        child.xbox_data[2] = if $pc_slot == 7 { DESC_SRV_MAGIC } else { DESC_UAV_MAGIC };
                        child.xbox_data[3] = pc_out as usize as u64;
                        child.xbox_data[4] = w as usize as u64;
                        child.xbox_data[5] = 0;
                        if child_kind_of(res) == Some(ChildKind::Resource) {
                            let src = &*(res as *const D3D11ChildObj);
                            child.pending_texture = src.pending_texture.clone();
                            if !src.placement_va.is_null() && src.placement_size > 0 {
                                child.placement_va = src.placement_va;
                                child.placement_size = src.placement_size;
                            }
                        }
                    } else if $pc_slot == 9 || $pc_slot == 10 {
                        record_view_dims(w, pc_res, desc, $pc_slot == 10);
                    }
                }
                *out = w;
            }
            if hr < 0 {
                static N: AtomicU32 = AtomicU32::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 8 {
                    let (vfmt, vdim) = if !desc.is_null() {
                        (
                            ptr::read_unaligned(desc as *const u32),
                            ptr::read_unaligned((desc as *const u8).add(4) as *const u32),
                        )
                    } else {
                        (0, 0)
                    };
                    crate::xlog_warn!(
                        "d3d11x: {} failed hr={:#x} (pc_res={:#x}, view_fmt={vfmt}, view_dim={vdim})",
                        stringify!($name), hr as u32, pc_res as usize
                    );
                }
            }
            hr
        }
    };
}

/// Maps console depth/stencil SRV format requests to the PC-compatible format for a
/// typeless depth texture (`R24G8_TYPELESS`, `R32_TYPELESS`, `R16_TYPELESS`, `R32G8X24_TYPELESS`).
fn remap_depth_srv_format(res_fmt: u32, view_fmt: u32) -> Option<u32> {
    match (res_fmt, view_fmt) {
        (44, 20 | 40 | 41 | 45 | 55) => Some(46), // R24G8_TYPELESS -> R24_UNORM_X8_TYPELESS
        (44, 22) => Some(47),                     // R24G8_TYPELESS -> X24_TYPELESS_G8_UINT
        (39, 20 | 40 | 45 | 55) => Some(41),      // R32_TYPELESS -> R32_FLOAT
        (53, 20 | 40 | 45 | 55) => Some(56),      // R16_TYPELESS -> R16_UNORM
        (19, 20 | 40 | 45 | 55) => Some(21),      // R32G8X24_TYPELESS -> R32_FLOAT_X8X24_TYPELESS
        (19, 47) => Some(22),                     // R32G8X24_TYPELESS -> X32_TYPELESS_G8X24_UINT
        _ => None,
    }
}

dev_create_view!(dev_create_srv, 7);

/// Synthesize a non-MSAA `R8_UINT` identity FMASK SRV for an MSAA `Texture2D`.
/// On PC D3D11, samples in a `Texture2DMS` are already uncompressed at index `0..N-1`, so the
/// identity GCN FMASK byte maps sample `s` to fragment `s` (`0x10` for 2x MSAA, `0xE4` for 4x).
unsafe fn try_synthesize_fmask_srv(
    pc_dev: *mut c_void,
    pc_res: *mut c_void,
    desc: *const c_void,
) -> Option<*mut c_void> {
    let mut dim: u32 = 0;
    let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) =
        std::mem::transmute(pc_slot(pc_res, 7));
    get_type(pc_res, &mut dim);
    if dim != 3 {
        return None;
    }
    let mut td: D3D11_TEXTURE2D_DESC = std::mem::zeroed();
    let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) =
        std::mem::transmute(pc_slot(pc_res, 10));
    get_desc(pc_res, &mut td);
    if td.SampleDesc.Count <= 1 || td.Width == 0 || td.Height == 0 {
        return None;
    }
    // Universal single-fragment GCN FMASK (0x00): valid across all bit-widths (1/2/3/4-bit lanes),
    // always directing sample lookups to fragment 0 without risking out-of-bounds sample indices.
    let fmask_val: u8 = 0x00;
    let mut fdesc = D3D11_TEXTURE2D_DESC::default();
    fdesc.Width = td.Width;
    fdesc.Height = td.Height;
    fdesc.MipLevels = 1;
    fdesc.ArraySize = 1;
    fdesc.Format = DXGI_FORMAT(62); // DXGI_FORMAT_R8_UINT
    fdesc.SampleDesc = DXGI_SAMPLE_DESC { Count: 1, Quality: 0 };
    fdesc.Usage = D3D11_USAGE_IMMUTABLE;
    fdesc.BindFlags = 0x8; // D3D11_BIND_SHADER_RESOURCE
    let data = vec![fmask_val; (td.Width as usize) * (td.Height as usize)];
    #[repr(C)]
    struct SubresData {
        p_sys_mem: *const c_void,
        sys_mem_pitch: u32,
        sys_mem_slice_pitch: u32,
    }
    let init = SubresData {
        p_sys_mem: data.as_ptr() as *const c_void,
        sys_mem_pitch: td.Width,
        sys_mem_slice_pitch: td.Width * td.Height,
    };
    let create_tex: unsafe extern "system" fn(
        *mut c_void,
        *const D3D11_TEXTURE2D_DESC,
        *const SubresData,
        *mut *mut c_void,
    ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 5));
    let mut pc_fmask_tex: *mut c_void = ptr::null_mut();
    let hr_t = create_tex(pc_dev, &fdesc, &init, &mut pc_fmask_tex);
    if hr_t < 0 || pc_fmask_tex.is_null() {
        return None;
    }
    let create_srv: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        *mut *mut c_void,
    ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 7));
    let mut pc_srv: *mut c_void = ptr::null_mut();
    let hr_s = create_srv(pc_dev, pc_fmask_tex, desc, &mut pc_srv);
    let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
        std::mem::transmute(pc_slot(pc_fmask_tex, 2));
    rel(pc_fmask_tex);
    if hr_s >= 0 && !pc_srv.is_null() {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_info!(
                "d3d11x: synthesized identity FMASK R8_UINT SRV ({}x{}, ms={}, val={:#04x})",
                td.Width, td.Height, td.SampleDesc.Count, fmask_val
            );
        }
        Some(pc_srv)
    } else {
        None
    }
}
dev_create_view!(dev_create_uav, 8);
dev_create_view!(dev_create_rtv, 9);
dev_create_view!(dev_create_dsv, 10);

unsafe fn sanitize_shader_bytecode(bc: *const c_void, len: usize) -> super::d3d11x_dxbc::SanitizeResult {
    use super::d3d11x_dxbc::SanitizeResult;
    if bc.is_null() || len < 32 {
        return SanitizeResult::Unchanged;
    }
    let slice = std::slice::from_raw_parts(bc as *const u8, len);
    let res = super::d3d11x_dxbc::sanitize_xbox_sm5_dxbc(slice);
    match &res {
        SanitizeResult::Patched(patched) => {
            static LOG_N: AtomicU32 = AtomicU32::new(0);
            if LOG_N.fetch_add(1, Ordering::Relaxed) < 6 {
                crate::xlog_info!(
                    "d3d11x: lowered Xbox SM5 DXBC ({len} -> {} bytes)",
                    patched.len()
                );
            }
        }
        SanitizeResult::UnsupportedMicrocode => {
            static WARN_N: AtomicU32 = AtomicU32::new(0);
            if WARN_N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!(
                    "d3d11x: rejected console-microcode-only DXBC shell ({len} bytes, no SM5 body)"
                );
            }
        }
        SanitizeResult::Unchanged => {}
    }
    res
}

unsafe extern "system" fn dev_create_input_layout(
    this: *mut c_void,
    elems: *const c_void,
    num: u32,
    bc: *const c_void,
    len: usize,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    let f: unsafe extern "system" fn(*mut c_void, *const c_void, u32, *const c_void, usize, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 11));
    let sanitized = sanitize_shader_bytecode(bc, len);
    let (use_bc, use_len) = match &sanitized {
        super::d3d11x_dxbc::SanitizeResult::Patched(s) => (s.as_ptr() as *const c_void, s.len()),
        super::d3d11x_dxbc::SanitizeResult::Unchanged
        | super::d3d11x_dxbc::SanitizeResult::UnsupportedMicrocode => (bc, len),
    };
    let mut pc_out: *mut c_void = ptr::null_mut();
    let hr = f(obj.inner, elems, num, use_bc, use_len, if out.is_null() { ptr::null_mut() } else { &mut pc_out });
    if !out.is_null() {
        *out = if hr >= 0 && !pc_out.is_null() { wrap_child(pc_out, ChildKind::State, this) } else { ptr::null_mut() };
    }
    if hr < 0 {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!("d3d11x: CreateInputLayout(num={num}, len={len}) failed hr={:#x}", hr as u32);
        }
    }
    hr
}

unsafe extern "system" fn dev_create_vs(
    this: *mut c_void,
    bc: *const c_void,
    len: usize,
    cl: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    STAT_CREATE_SHD.fetch_add(1, Ordering::Relaxed);
    let f: unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 12));
    let sanitized = sanitize_shader_bytecode(bc, len);
    let (use_bc, use_len) = match &sanitized {
        super::d3d11x_dxbc::SanitizeResult::Patched(s) => (s.as_ptr() as *const c_void, s.len()),
        super::d3d11x_dxbc::SanitizeResult::Unchanged => (bc, len),
        super::d3d11x_dxbc::SanitizeResult::UnsupportedMicrocode => {
            if !out.is_null() {
                *out = ptr::null_mut();
            }
            return E_INVALIDARG;
        }
    };
    let mut pc_out: *mut c_void = ptr::null_mut();
    let converted = if out.is_null() { ptr::null_mut() } else { create_table_shader(this, 12, use_bc, use_len, cl) };
    let hr = if converted.is_null() {
        f(obj.inner, use_bc, use_len, cl, if out.is_null() { ptr::null_mut() } else { &mut pc_out })
    } else {
        S_OK
    };
    if !out.is_null() {
        *out = if hr >= 0 && !(pc_out.is_null() && converted.is_null()) {
            let w = if converted.is_null() { wrap_child(pc_out, ChildKind::State, this) } else { converted };
            if !is_std_d3d11() {
                (*(w as *mut D3D11ChildObj)).mem_export = u8::from(memexport::declared_raw(bc, len));
                (*(w as *mut D3D11ChildObj)).views =
                    export_skip::Shader::new(obj, first_host_shader(w), use_bc, use_len, true);
                if let Some(sizes) = parse_dxbc_cb_sizes(bc, len) {
                    let c = &mut *(w as *mut D3D11ChildObj);
                    c.has_cb_sizes = 1;
                    c.cb_sizes = sizes;
                }
            }
            w
        } else {
            ptr::null_mut()
        };
    }
    static OK_N: AtomicU32 = AtomicU32::new(0);
    static ERR_N: AtomicU32 = AtomicU32::new(0);
    if hr >= 0 {
        if OK_N.fetch_add(1, Ordering::Relaxed) < 3 {
            crate::xlog_info!("d3d11x: CreateVertexShader(len={len}) -> S_OK");
        }
    } else if ERR_N.fetch_add(1, Ordering::Relaxed) < 10 {
        let tag = if !bc.is_null() && len >= 4 {
            std::slice::from_raw_parts(bc as *const u8, 4)
        } else {
            &[]
        };
        crate::xlog_warn!("d3d11x: CreateVertexShader(len={len}, tag={tag:02x?}) -> hr={:#x}", hr as u32);
    }
    hr
}

unsafe extern "system" fn dev_create_ps(
    this: *mut c_void,
    bc: *const c_void,
    len: usize,
    cl: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    STAT_CREATE_SHD.fetch_add(1, Ordering::Relaxed);
    let f: unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 15));
    let sanitized = sanitize_shader_bytecode(bc, len);
    let (use_bc, use_len) = match &sanitized {
        super::d3d11x_dxbc::SanitizeResult::Patched(s) => (s.as_ptr() as *const c_void, s.len()),
        super::d3d11x_dxbc::SanitizeResult::Unchanged => (bc, len),
        super::d3d11x_dxbc::SanitizeResult::UnsupportedMicrocode => {
            if !out.is_null() {
                *out = ptr::null_mut();
            }
            return E_INVALIDARG;
        }
    };
    let mut pc_out: *mut c_void = ptr::null_mut();
    let converted = if out.is_null() { ptr::null_mut() } else { create_table_shader(this, 15, use_bc, use_len, cl) };
    let hr = if converted.is_null() {
        f(obj.inner, use_bc, use_len, cl, if out.is_null() { ptr::null_mut() } else { &mut pc_out })
    } else {
        S_OK
    };
    if !out.is_null() {
        *out = if hr >= 0 && !(pc_out.is_null() && converted.is_null()) {
            let w = if converted.is_null() { wrap_child(pc_out, ChildKind::State, this) } else { converted };
            if !is_std_d3d11() {
                let host = first_host_shader(w);
                let c = &mut *(w as *mut D3D11ChildObj);
                c.cs_uav_mask = parse_dxbc_cs_uav_mask_raw(bc, len);
                c.views = export_skip::Shader::new(obj, host, use_bc, use_len, false);
                if let Some(sizes) = parse_dxbc_cb_sizes(bc, len) {
                    c.has_cb_sizes = 1;
                    c.cb_sizes = sizes;
                }
            }
            w
        } else {
            ptr::null_mut()
        };
    }
    static OK_N: AtomicU32 = AtomicU32::new(0);
    static ERR_N: AtomicU32 = AtomicU32::new(0);
    if hr >= 0 {
        if OK_N.fetch_add(1, Ordering::Relaxed) < 3 {
            crate::xlog_info!("d3d11x: CreatePixelShader(len={len}) -> S_OK");
        }
    } else if ERR_N.fetch_add(1, Ordering::Relaxed) < 10 {
        let tag = if !bc.is_null() && len >= 4 {
            std::slice::from_raw_parts(bc as *const u8, 4)
        } else {
            &[]
        };
        crate::xlog_warn!("d3d11x: CreatePixelShader(len={len}, tag={tag:02x?}) -> hr={:#x}", hr as u32);
    }
    hr
}

macro_rules! dev_create_shader_wrap {
    ($name:ident, $pc_slot:expr) => {
        unsafe extern "system" fn $name(
            this: *mut c_void,
            bc: *const c_void,
            len: usize,
            cl: *mut c_void,
            out: *mut *mut c_void,
        ) -> HRESULT {
            let obj = &*(this as *mut D3D11DeviceXObj);
            let f: unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(pc_slot(obj.inner, $pc_slot));
            let sanitized = sanitize_shader_bytecode(bc, len);
            let (use_bc, use_len) = match &sanitized {
                super::d3d11x_dxbc::SanitizeResult::Patched(s) => (s.as_ptr() as *const c_void, s.len()),
                super::d3d11x_dxbc::SanitizeResult::Unchanged => (bc, len),
                super::d3d11x_dxbc::SanitizeResult::UnsupportedMicrocode => {
                    if !out.is_null() {
                        *out = ptr::null_mut();
                    }
                    return E_INVALIDARG;
                }
            };
            let mut pc_out: *mut c_void = ptr::null_mut();
            let hr = f(obj.inner, use_bc, use_len, cl, if out.is_null() { ptr::null_mut() } else { &mut pc_out });
            if !out.is_null() {
                *out = if hr >= 0 && !pc_out.is_null() {
                    let w = wrap_child(pc_out, ChildKind::State, this);
                    if !is_std_d3d11() {
                        (*(w as *mut D3D11ChildObj)).views =
                            export_skip::Shader::new(obj, pc_out, use_bc, use_len, false);
                        if let Some(sizes) = parse_dxbc_cb_sizes(bc, len) {
                            let c = &mut *(w as *mut D3D11ChildObj);
                            c.has_cb_sizes = 1;
                            c.cb_sizes = sizes;
                        }
                    }
                    w
                } else {
                    ptr::null_mut()
                };
            }
            if hr < 0 {
                static N: AtomicU32 = AtomicU32::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!("d3d11x: {} failed hr={:#x}", stringify!($name), hr as u32);
                }
            }
            hr
        }
    };
}

dev_create_shader_wrap!(dev_create_gs, 13);
dev_create_shader_wrap!(dev_create_hs, 16);
dev_create_shader_wrap!(dev_create_ds, 17);

unsafe extern "system" fn dev_create_cs(
    this: *mut c_void,
    bc: *const c_void,
    len: usize,
    cl: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    STAT_CREATE_SHD.fetch_add(1, Ordering::Relaxed);
    let sanitized = sanitize_shader_bytecode(bc, len);
    let (use_bc, use_len) = match &sanitized {
        super::d3d11x_dxbc::SanitizeResult::Patched(s) => (s.as_ptr() as *const c_void, s.len()),
        super::d3d11x_dxbc::SanitizeResult::Unchanged => (bc, len),
        super::d3d11x_dxbc::SanitizeResult::UnsupportedMicrocode => {
            if !out.is_null() {
                *out = ptr::null_mut();
            }
            return E_INVALIDARG;
        }
    };
    if cl.is_null() && !out.is_null() && !is_std_d3d11() && lazy_cs_enabled() && !use_bc.is_null() && use_len > 0 {
        let bytes = std::slice::from_raw_parts(use_bc as *const u8, use_len).to_vec().into_boxed_slice();
        let w = wrap_lazy_shader(obj.inner, 18, bytes, this);
        {
            let c = &mut *(w as *mut D3D11ChildObj);
            c.cs_uav_mask = parse_dxbc_cs_uav_mask_raw(bc, len);
            if let Some(sizes) = parse_dxbc_cb_sizes(bc, len) {
                c.has_cb_sizes = 1;
                c.cb_sizes = sizes;
            }
        }
        *out = w;
        let n = STAT_LAZY_CS_DEFERRED.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || n % 512 == 0 {
            crate::xlog_info!("d3d11x: deferred compute shader #{n} (len={len})");
        }
        return S_OK;
    }
    let f: unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 18));
    let mut pc_out: *mut c_void = ptr::null_mut();
    let hr = f(obj.inner, use_bc, use_len, cl, if out.is_null() { ptr::null_mut() } else { &mut pc_out });
    if !out.is_null() {
        *out = if hr >= 0 && !pc_out.is_null() {
            if cl.is_null() && !use_bc.is_null() && !is_std_d3d11() {
                flat_views::attach(obj.inner, pc_out, std::slice::from_raw_parts(use_bc.cast(), use_len));
            }
            let w = wrap_child(pc_out, ChildKind::State, this);
            if !is_std_d3d11() {
                let c = &mut *(w as *mut D3D11ChildObj);
                c.cs_uav_mask = parse_dxbc_cs_uav_mask_raw(bc, len);
                if let Some(sizes) = parse_dxbc_cb_sizes(bc, len) {
                    c.has_cb_sizes = 1;
                    c.cb_sizes = sizes;
                }
            }
            w
        } else {
            ptr::null_mut()
        };
    }
    if hr < 0 {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!("d3d11x: dev_create_cs failed hr={:#x}", hr as u32);
        }
    }
    hr
}

macro_rules! dev_create_state_wrap {
    ($name:ident, $pc_slot:expr) => {
        unsafe extern "system" fn $name(
            this: *mut c_void,
            desc: *const c_void,
            out: *mut *mut c_void,
        ) -> HRESULT {
            let obj = &*(this as *mut D3D11DeviceXObj);
            let f: unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(pc_slot(obj.inner, $pc_slot));
            let mut pc_out: *mut c_void = ptr::null_mut();
            let hr = f(obj.inner, desc, if out.is_null() { ptr::null_mut() } else { &mut pc_out });
            if !out.is_null() {
                *out = if hr >= 0 && !pc_out.is_null() { wrap_child(pc_out, ChildKind::State, this) } else { ptr::null_mut() };
            }
            if hr < 0 {
                static N: AtomicU32 = AtomicU32::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!("d3d11x: {} failed hr={:#x}", stringify!($name), hr as u32);
                }
            }
            hr
        }
    };
}

dev_create_state_wrap!(dev_create_blend, 20);
dev_create_state_wrap!(dev_create_dss, 21);
dev_create_state_wrap!(dev_create_rs, 22);
dev_create_state_wrap!(dev_create_query, 24);
dev_create_state_wrap!(dev_create_predicate, 25);
dev_create_state_wrap!(dev_create_counter, 26);

#[repr(C)]
#[derive(Clone, Copy)]
struct D3D11SamplerDescRaw {
    filter: u32,
    addr_u: u32,
    addr_v: u32,
    addr_w: u32,
    mip_lod_bias: f32,
    max_aniso: u32,
    cmp_func: u32,
    border_color: [f32; 4],
    min_lod: f32,
    max_lod: f32,
}

unsafe extern "system" fn dev_create_sampler(
    this: *mut c_void,
    desc: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    let f: unsafe extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 23));
    let mut pc_out: *mut c_void = ptr::null_mut();
    let mut hr = f(obj.inner, desc, if out.is_null() { ptr::null_mut() } else { &mut pc_out });
    if hr < 0 && !desc.is_null() {
        let orig = *(desc as *const D3D11SamplerDescRaw);
        let mut s = orig;
        let fix_addr = |a: u32| -> u32 {
            match a {
                1..=5 => a,
                0 => 1, // WRAP
                _ => 3, // CLAMP (e.g. Xbox MIRROR_ONCE_BORDER = 6)
            }
        };
        s.addr_u = fix_addr(s.addr_u);
        s.addr_v = fix_addr(s.addr_v);
        s.addr_w = fix_addr(s.addr_w);
        s.max_aniso = s.max_aniso.clamp(1, 16);
        if s.cmp_func == 0 || s.cmp_func > 8 {
            s.cmp_func = 1; // D3D11_COMPARISON_NEVER
        }
        // Strip Xbox-only high bits from Filter; sanitize non-finite floats; if still invalid, retry with MIN_MAG_MIP_LINEAR (0x15)
        s.filter &= 0x1FF;
        if !s.mip_lod_bias.is_finite() {
            s.mip_lod_bias = 0.0;
        } else {
            s.mip_lod_bias = s.mip_lod_bias.clamp(-16.0, 15.99);
        }
        for c in &mut s.border_color {
            if !c.is_finite() {
                *c = 0.0;
            }
        }
        if !s.min_lod.is_finite() {
            s.min_lod = 0.0;
        }
        if !s.max_lod.is_finite() {
            s.max_lod = f32::MAX;
        }
        if s.min_lod > s.max_lod {
            s.max_lod = s.min_lod;
        }
        pc_out = ptr::null_mut();
        hr = f(obj.inner, &s as *const _ as *const c_void, if out.is_null() { ptr::null_mut() } else { &mut pc_out });
        if hr < 0 {
            s.filter = 0x15; // D3D11_FILTER_MIN_MAG_MIP_LINEAR
            pc_out = ptr::null_mut();
            hr = f(obj.inner, &s as *const _ as *const c_void, if out.is_null() { ptr::null_mut() } else { &mut pc_out });
        }
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_info!(
                "d3d11x: CreateSamplerState sanitized (orig filter={:#x} addr=({},{},{}) aniso={} cmp={}) -> hr={:#x}",
                orig.filter, orig.addr_u, orig.addr_v, orig.addr_w, orig.max_aniso, orig.cmp_func, hr as u32
            );
        }
    }
    if !out.is_null() {
        *out = if hr >= 0 && !pc_out.is_null() {
            let wrapped = wrap_child(pc_out, ChildKind::State, this);
            if !is_std_d3d11() {
                let child = &mut *(wrapped as *mut D3D11ChildObj);
                child.xbox_data[0] = DESC_SMP_MAGIC;
                child.xbox_data[1] = pc_out as usize as u64;
            }
            wrapped
        } else {
            ptr::null_mut()
        };
    }
    hr
}

unsafe extern "system" fn dev_create_deferred_ctx(
    this: *mut c_void,
    _flags: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    let f: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 27));
    let mut pc_ctx: *mut c_void = ptr::null_mut();
    let hr = f(obj.inner, 0, if out.is_null() { ptr::null_mut() } else { &mut pc_ctx });
    if !out.is_null() {
        *out = if hr >= 0 && !pc_ctx.is_null() {
            wrap_context_x_mode(pc_ctx, this, true)
        } else {
            ptr::null_mut()
        };
    }
    crate::xlog_info!("d3d11x: CreateDeferredContext(X) -> hr={:#x} ctx={:#x}", hr as u32, if out.is_null() { 0 } else { *out as usize });
    hr
}

unsafe extern "system" fn dev_get_immediate_ctx(this: *mut c_void, out: *mut *mut c_void) {
    if !out.is_null() {
        let obj = &*(this as *mut D3D11DeviceXObj);
        ctx_add_ref(obj.ctx_wrapper);
        *out = obj.ctx_wrapper;
    }
}

unsafe extern "system" fn dev_set_private_data_gfx(_: *mut c_void, _: *const Guid, _: *const c_void) -> HRESULT {
    S_OK
}
unsafe extern "system" fn dev_is_fence_pending(_: *mut c_void, fence: u64) -> i32 {
    memexport::flush_for_fence(fence)
}
unsafe extern "system" fn dev_is_res_pending(_: *mut c_void, _: *mut c_void) -> i32 {
    memexport::before_cpu_read_all();
    0
}

/// On console D3D11.X unified memory, a `DEFAULT` placement buffer created with
/// `D3D11_BIND_SHADER_RESOURCE` (`0x8`) may also be bound through a UAV (for example,
/// a typed `R8_UINT` buffer UAV). PC D3D11 rejects `CreateUnorderedAccessView` with
/// `E_INVALIDARG` unless `D3D11_BIND_UNORDERED_ACCESS` (`0x80`) is present at buffer
/// creation time.
fn normalize_placement_buffer_bind_flags(bind_flags: u32, pc_misc_flags: u32, is_std: bool) -> u32 {
    const D3D11_BIND_CONSTANT_BUFFER: u32 = 0x04;
    const D3D11_BIND_SHADER_RESOURCE: u32 = 0x08;
    const D3D11_BIND_STREAM_OUTPUT: u32 = 0x10;
    const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
    const D3D11_BIND_DEPTH_STENCIL: u32 = 0x40;
    const D3D11_BIND_UNORDERED_ACCESS: u32 = 0x80;
    const SAFE_UAV_MISC_MASK: u32 = 0x10 | 0x20 | 0x40; // DRAWINDIRECT_ARGS | ALLOW_RAW_VIEWS | STRUCTURED

    if !is_std
        && (bind_flags & D3D11_BIND_SHADER_RESOURCE) != 0
        && (bind_flags
            & (D3D11_BIND_CONSTANT_BUFFER
                | D3D11_BIND_STREAM_OUTPUT
                | D3D11_BIND_RENDER_TARGET
                | D3D11_BIND_DEPTH_STENCIL))
            == 0
        && (pc_misc_flags & !SAFE_UAV_MISC_MASK) == 0
    {
        bind_flags | D3D11_BIND_UNORDERED_ACCESS
    } else {
        bind_flags
    }
}

unsafe extern "system" fn dev_create_placement_buffer(
    this: *mut c_void,
    desc: *const D3D11_BUFFER_DESC,
    va: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let mut d = *desc;
    let orig_bytes = d.ByteWidth;
    let orig_bind = d.BindFlags;
    // Placement buffers are CPU-written directly via unified memory on Xbox One; use DEFAULT
    // usage on PC so `UpdateSubresource` can sync them cleanly on bind.
    d.Usage = D3D11_USAGE_DEFAULT;
    d.CPUAccessFlags = 0;
    d.BindFlags = normalize_placement_buffer_bind_flags(
        orig_bind,
        convert_misc_flags(d.MiscFlags),
        is_std_d3d11(),
    );
    // What shaders write is read back as a texture (see `placement_uavs`).
    let title_bind = d.BindFlags;
    let shader_output = orig_bind & 0x80 != 0 && !va.is_null() && !is_std_d3d11();
    if shader_output { d.BindFlags |= 8; }
    // On Xbox One, titles may create zero-cost placeholder placement
    // buffers with `va = NULL` and `ByteWidth = entire GPU heap` (e.g. 384 MiB) for CB/VB/IB.
    // Cap CBs to D3D11's 64 KiB HLSL maximum and `va = NULL` VB/IB placeholders to 16 MiB so
    // PC VRAM is not exhausted by multi-GB placeholder allocations.
    if (d.BindFlags & 4) != 0 && d.ByteWidth > 65536 {
        d.ByteWidth = 65536;
    } else if va.is_null() && d.ByteWidth > 16 * 1024 * 1024 {
        d.ByteWidth = 16 * 1024 * 1024;
    }
    let init = D3D11_SUBRESOURCE_DATA { pSysMem: va, SysMemPitch: 0, SysMemSlicePitch: 0 };
    if !va.is_null() {
        memexport::before_cpu_read(va as usize, d.ByteWidth as usize);
    }
    let has_readable = !va.is_null() && readable_cpu_bytes(va) >= d.ByteWidth as usize;
    let init_ptr = if has_readable { &init as *const _ as *const c_void } else { ptr::null() };
    let hr = dev_create_buffer(this, &d, init_ptr, out);
    if hr >= 0 && !out.is_null() && !(*out).is_null() && !is_std_d3d11() {
        let child = &mut *(*out as *mut D3D11ChildObj);
        child.placement_va = va;
        child.placement_size = d.ByteWidth;
        child.placement_bind = orig_bind;
        if shader_output {
            placement_uavs::created(unwrap_pc_device(this), child.inner, va as usize, title_bind);
        }
        child.placement_fast_ok = u8::from(has_readable);
        if d.BindFlags == 1 && va.is_null() && (256 * 1024..=4 * 1024 * 1024).contains(&d.ByteWidth) {
            child.vertex_upload = Some(Box::default());
        }
        // A newly created COM resource may reuse a previous buffer's address.
        if d.BindFlags == 4 && is_abi_v2() {
            placement_cache::invalidate(child.inner);
            let ctx = (*this.cast::<D3D11DeviceXObj>()).ctx_wrapper;
            if !ctx.is_null() { child.placement_context = ctx_inner(ctx); }
        }
    }
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_info!(
            "d3d11x: CreatePlacementBuffer(bytes={}->{}, bind={:#x}, va={:#x}, readable={has_readable}) -> hr={:#x}",
            orig_bytes, d.ByteWidth, d.BindFlags, va as usize, hr as u32
        );
    }
    hr
}

unsafe extern "system" fn dev_create_placement_tex1d(
    this: *mut c_void,
    desc: *const D3D11_TEXTURE1D_DESC,
    tile_mode: u32,
    pitch: u32,
    va: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let mut d = *desc;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.CPUAccessFlags = 0;
    let hr = dev_create_tex1d(this, &d, ptr::null(), out);
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_info!(
            "d3d11x: CreatePlacementTexture1D({}, mips={}, arr={}, fmt={:?}, bind={:#x}, tile={tile_mode}, pitch={pitch}, va={:#x}) -> hr={:#x}",
            d.Width, d.MipLevels, d.ArraySize, d.Format, d.BindFlags, va as usize, hr as u32
        );
    }
    hr
}

struct StreamedTexture {
    va: usize,
    // Smallest mip index uploaded so far. Zero means the chain is complete.
    first: AtomicU32,
    layout: Vec<Gcn2dMipLayout>,
    bpe: usize,
    // Preserve a title-supplied minimum when temporarily raising the clamp.
    saved_lod: AtomicU32,
}

impl StreamedTexture {
    fn new(d: &D3D11_TEXTURE2D_DESC, va: usize) -> Self {
        let mips = if d.MipLevels == 0 { d.Width.max(d.Height).ilog2() + 1 } else { d.MipLevels };
        let bpe = 1 << crate::hle::xg::element(d.Format.0 as u32).unwrap().0;
        // RESOURCE_CLAMP permits streaming only a suffix of the mip chain.
        let layout = if d.MiscFlags & 0x80 != 0 && d.ArraySize == 1 && mips > 1 {
            gcn_thin_mip_chain(d.Width, d.Height, mips as usize, 1, 4, bpe, Some(&gcn_2d_params(bpe))).0
        } else {
            Vec::new()
        };
        Self { va, first: AtomicU32::new(mips), layout, bpe, saved_lod: AtomicU32::new(u32::MAX) }
    }
}

// A title can reserve placement memory, create the texture and its SRVs, then
// map the lower-resolution levels before the top mip. Never form a slice
// across an uncommitted part of the allocation.
unsafe fn sync_streamed_texture(
    inner: *mut c_void, pending: &StreamedTexture, resource: impl FnOnce() -> *mut c_void,
) {
    let prev = pending.first.load(Ordering::Acquire) as usize;
    if prev == 0 {
        return;
    }
    // Probe the next mip before GetResource and GetDesc. A title can commit
    // it between two binds in the same frame, so retry on every bind.
    if let Some(mip) = pending.layout.get(prev - 1) {
        // The last page of a large missing level often borders the resident
        // tail. Querying there avoids walking the entire reserved region.
        // Only a reserved page rules out the full read. Never cache the result.
        let head = pending.va + mip.offset;
        let size = mip.pitch_elems * mip.height_elems * pending.bpe;
        if prev < pending.layout.len() && size >= 64 * 1024 {
            use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_RESERVE};
            let mut end: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            if let Some(last) = head.checked_add(size - 1) {
                if VirtualQuery(last as *const c_void, &mut end, std::mem::size_of_val(&end)) != 0
                    && end.State == MEM_RESERVE
                {
                    return;
                }
            }
        }
        if readable_cpu_bytes(head as *const c_void) == 0 {
            return;
        }
    }
    let res = resource();
    if res.is_null() {
        return;
    }
    let mut d = D3D11_TEXTURE2D_DESC::default();
    let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE2D_DESC) =
        std::mem::transmute(pc_slot(res, 10));
    get_desc(res, &mut d);
    let update: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D11BoxRaw, *const c_void, u32, u32) =
        std::mem::transmute(pc_slot(inner, 48));
    if pending.layout.is_empty() {
        let Some((bufs, subs)) = build_detiled_subresources(&d, 14, pending.va as *const c_void) else { return };
        if bufs[0].iter().all(|&x| x == 0) {
            return;
        }
        for (i, sub) in subs.iter().enumerate() {
            update(inner, res, i as u32, ptr::null(), sub.pSysMem, sub.SysMemPitch, sub.SysMemSlicePitch);
        }
        pending.first.store(0, Ordering::Release);
        return;
    }

    let bpe = pending.bpe;
    let mut first = prev;
    for (m, &mip) in pending.layout[..prev].iter().enumerate().rev() {
        let src = (pending.va + mip.offset) as *const c_void;
        let size = mip.pitch_elems * mip.height_elems * bpe;
        memexport::before_cpu_read(src as usize, size);
        if m + 1 < prev && readable_cpu_bytes(src) == 0 { break; }
        // Physical pages can be mapped as separate adjacent regions, or
        // change while streaming. Copy a complete level before detiling.
        use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
        let mut bytes = vec![0u8; size];
        let mut read = 0;
        if ReadProcessMemory(GetCurrentProcess(), src, bytes.as_mut_ptr().cast(), size, &mut read) == 0 || read != size {
            break;
        }
        if bytes.iter().all(|&b| b == 0) { break; }
        let bw = ((d.Width >> m) as usize).div_ceil(4).max(1);
        let bh = ((d.Height >> m) as usize).div_ceil(4).max(1);
        let mut linear = vec![0; bw * bh * bpe];
        detile_thin_mip(&mut linear, &bytes, 0, mip, bw, bh, bpe, &gcn_2d_params(bpe), 0);
        if linear.iter().all(|&b| b == 0) { break; }
        update(inner, res, m as u32, ptr::null(), linear.as_ptr().cast(), (bw * bpe) as u32, linear.len() as u32);
        first = m;
    }
    if first < prev {
        let get: unsafe extern "system" fn(*mut c_void, *mut c_void) -> f32 = std::mem::transmute(pc_slot(inner, 56));
        let set: unsafe extern "system" fn(*mut c_void, *mut c_void, f32) = std::mem::transmute(pc_slot(inner, 55));
        let lod = get(inner, res);
        let saved = pending.saved_lod.load(Ordering::Relaxed);
        let requested = if saved != u32::MAX && lod == prev as f32 { f32::from_bits(saved) } else { lod };
        let clamped = requested.max(first as f32);
        if clamped != lod {
            set(inner, res, clamped);
        }
        let restore = if clamped > requested { requested.to_bits() } else { u32::MAX };
        pending.saved_lod.store(restore, Ordering::Relaxed);
        pending.first.store(first as u32, Ordering::Release);
    }
}

unsafe extern "system" fn dev_create_placement_tex2d(
    this: *mut c_void,
    desc: *const D3D11_TEXTURE2D_DESC,
    tile_mode: u32,
    pitch: u32,
    va: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let mut d = *desc;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.CPUAccessFlags = 0;
    let try_detile = d.SampleDesc.Count <= 1 && (d.BindFlags & (0x20 | 0x40)) == 0 && !va.is_null();
    let detiled = if try_detile { build_detiled_subresources(&d, tile_mode, va) } else { None };
    let init_ptr = detiled
        .as_ref()
        .map(|(_, s)| s.as_ptr() as *const c_void)
        .unwrap_or(ptr::null());
    let mut hr = dev_create_tex2d(this, &d, init_ptr, out);
    if hr < 0 && !init_ptr.is_null() {
        hr = dev_create_tex2d(this, &d, ptr::null(), out);
    }
    if hr >= 0 && !out.is_null() && !(*out).is_null() && try_detile && tile_mode == 14 && d.BindFlags == 0x8
        && matches!(crate::hle::xg::element(d.Format.0 as u32), Some((_, 4)))
        && detiled.as_ref().is_none_or(|(bufs, _)| bufs[0].iter().all(|&x| x == 0))
    {
        let child = &mut *(*out as *mut D3D11ChildObj);
        child.pending_texture = Some(std::sync::Arc::new(StreamedTexture::new(&d, va as usize)));
    }
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_info!(
            "d3d11x: CreatePlacementTexture2D({}x{}, mips={}, arr={}, fmt={:?}, ms={}, bind={:#x}, tile={tile_mode}, pitch={pitch}, va={:#x}, detiled={}) -> hr={:#x}",
            d.Width, d.Height, d.MipLevels, d.ArraySize, d.Format, d.SampleDesc.Count, d.BindFlags, va as usize, detiled.is_some(), hr as u32
        );
    }
    hr
}

unsafe extern "system" fn dev_create_placement_tex3d(
    this: *mut c_void,
    desc: *const D3D11_TEXTURE3D_DESC,
    tile_mode: u32,
    pitch: u32,
    va: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let mut d = *desc;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.CPUAccessFlags = 0;
    let hr = dev_create_tex3d(this, &d, ptr::null(), out);
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_info!(
            "d3d11x: CreatePlacementTexture3D({}x{}x{}, mips={}, fmt={:?}, bind={:#x}, tile={tile_mode}, pitch={pitch}, va={:#x}) -> hr={:#x}",
            d.Width, d.Height, d.Depth, d.MipLevels, d.Format, d.BindFlags, va as usize, hr as u32
        );
    }
    hr
}

unsafe extern "system" fn dev_create_placement_rt_tex2d(
    this: *mut c_void,
    desc: *const D3D11_TEXTURE2D_DESC,
    tile_mode: u32,
    pitch: u32,
    addrs: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let hr = dev_create_tex2d(this, desc, ptr::null(), out);
    if d3d11_diag_enabled() && !desc.is_null() {
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            let d = &*desc;
            let a = if readable_cpu_bytes(addrs) >= std::mem::size_of::<[u64; 4]>() {
                ptr::read_unaligned(addrs.cast::<[u64; 4]>())
            } else {
                [0; 4]
            };
            let pc = if hr >= 0 && !out.is_null() { unwrap_pc_child(*out) as usize } else { 0 };
            crate::xlog_info!(
                "d3d11x: DIAG device[71] CreatePlacementRT2D({}x{}, fmt={}, ms={}, bind={:#x}, tile={tile_mode}, pitch={pitch}, addrs=[{:#x},{:#x},{:#x},{:#x}]) -> pc={pc:#x} hr={:#x} (no placement aliasing)",
                d.Width, d.Height, d.Format.0, d.SampleDesc.Count, d.BindFlags, a[0], a[1], a[2], a[3], hr as u32
            );
        });
    }
    hr
}

unsafe extern "system" fn dev_create_dsv_state_x(
    this: *mut c_void,
    desc: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    dev_create_dss(this, desc, out)
}

/// Decodes a 16-byte GCN `SQ_IMG_SAMP_WORD0..3` hardware sampler descriptor
/// passed to `ID3D11DeviceX::vtable[67]` (ABI v2+) into a PC `D3D11_SAMPLER_DESC`.
fn decode_gcn_sampler_desc(w: [u32; 4]) -> D3D11SamplerDescRaw {
    let clamp_to_d3d = |c: u32| -> u32 {
        match c & 7 {
            0 => 1, // WRAP
            1 => 2, // MIRROR
            2 => 3, // CLAMP_LAST_TEXEL -> CLAMP
            3 | 5 | 7 => 5, // MIRROR_ONCE_* -> MIRROR_ONCE
            4 | 6 => 4, // CLAMP_*_BORDER -> BORDER
            _ => 3,
        }
    };
    let addr_u = clamp_to_d3d(w[0]);
    let addr_v = clamp_to_d3d(w[0] >> 3);
    let addr_w = clamp_to_d3d(w[0] >> 6);
    let max_aniso = (1u32 << ((w[0] >> 9) & 7).min(4)).clamp(1, 16);
    let depth_cmp = (w[0] >> 12) & 7;
    let cmp_func = depth_cmp + 1; // D3D11_COMPARISON_NEVER (1) .. ALWAYS (8)

    let xy_mag = (w[2] >> 20) & 3;
    let xy_min = (w[2] >> 22) & 3;
    let mip = (w[2] >> 26) & 3;
    let use_aniso = (xy_mag >= 2 || xy_min >= 2) && max_aniso > 1;
    let base_filter = if use_aniso {
        0x55 // D3D11_FILTER_ANISOTROPIC
    } else {
        let min_lin = u32::from(xy_min == 1 || xy_min == 3);
        let mag_lin = u32::from(xy_mag == 1 || xy_mag == 3);
        let mip_lin = u32::from(mip == 2);
        (min_lin << 4) | (mag_lin << 2) | mip_lin
    };
    let filter = if depth_cmp != 0 { 0x80 | base_filter } else { base_filter };

    let min_lod = (w[1] & 0xFFF) as f32 / 256.0;
    let max_lod = if mip == 0 {
        min_lod
    } else {
        (((w[1] >> 12) & 0xFFF) as f32 / 256.0).max(min_lod)
    };
    let lod_bias_raw = ((w[2] & 0x3FFF) as i32) << 18 >> 18;
    let mip_lod_bias = (lod_bias_raw as f32 / 256.0).clamp(-16.0, 15.99);
    let border_color = match (w[3] >> 30) & 3 {
        1 => [0.0, 0.0, 0.0, 1.0],
        2 => [1.0, 1.0, 1.0, 1.0],
        _ => [0.0, 0.0, 0.0, 0.0],
    };

    D3D11SamplerDescRaw {
        filter,
        addr_u,
        addr_v,
        addr_w,
        mip_lod_bias,
        max_aniso,
        cmp_func,
        border_color,
        min_lod,
        max_lod,
    }
}

unsafe extern "system" fn dev_create_sampler_x(
    this: *mut c_void,
    desc: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    if obj.abi_v2 == 1 && !desc.is_null() {
        let words = ptr::read_unaligned(desc as *const [u32; 4]);
        let decoded = decode_gcn_sampler_desc(words);
        return dev_create_sampler(this, &decoded as *const _ as *const c_void, out);
    }
    dev_create_sampler(this, desc, out)
}

macro_rules! dev_fwd {
    ($name:ident, $pc_slot:expr) => {
        unsafe extern "system" fn $name(
            this: *mut c_void,
            a1: usize,
            a2: usize,
            a3: usize,
            a4: usize,
            a5: usize,
            a6: usize,
            a7: usize,
            a8: usize,
            a9: usize,
        ) -> usize {
            let obj = &*(this as *mut D3D11DeviceXObj);
            let f: unsafe extern "system" fn(*mut c_void, usize, usize, usize, usize, usize, usize, usize, usize, usize) -> usize =
                std::mem::transmute(pc_slot(obj.inner, $pc_slot));
            f(obj.inner, a1, a2, a3, a4, a5, a6, a7, a8, a9)
        }
    };
}

dev_fwd!(dev_s04, 4); dev_fwd!(dev_s06, 6); dev_fwd!(dev_s07, 7); dev_fwd!(dev_s08, 8);
dev_fwd!(dev_s09, 9); dev_fwd!(dev_s10, 10); dev_fwd!(dev_s11, 11); dev_fwd!(dev_s12, 12);
dev_fwd!(dev_s13, 13); dev_fwd!(dev_s14, 14); dev_fwd!(dev_s15, 15); dev_fwd!(dev_s16, 16);
dev_fwd!(dev_s17, 17); dev_fwd!(dev_s18, 18); dev_fwd!(dev_s19, 19); dev_fwd!(dev_s20, 20);
dev_fwd!(dev_s21, 21); dev_fwd!(dev_s22, 22); dev_fwd!(dev_s23, 23); dev_fwd!(dev_s24, 24);
dev_fwd!(dev_s25, 25); dev_fwd!(dev_s26, 26); dev_fwd!(dev_s27, 27); dev_fwd!(dev_s28, 28);
dev_fwd!(dev_s29, 29); dev_fwd!(dev_s30, 30); dev_fwd!(dev_s31, 31); dev_fwd!(dev_s32, 32);
dev_fwd!(dev_s33, 33); dev_fwd!(dev_s34, 34); dev_fwd!(dev_s35, 35); dev_fwd!(dev_s36, 36);
dev_fwd!(dev_s38, 37); dev_fwd!(dev_s39, 38); dev_fwd!(dev_s40, 39);
dev_fwd!(dev_s42, 41); dev_fwd!(dev_s43, 42);

macro_rules! dev_x_log {
    ($name:ident, $slot:expr) => {
        unsafe extern "system" fn $name(_this: *mut c_void, a1: usize, a2: usize, a3: usize) -> HRESULT {
            static N: AtomicU32 = AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::xlog_warn!("d3d11x: ID3D11DeviceX::vtable[{}]({:#x}, {:#x}, {:#x}) stubbed -> S_OK", $slot, a1, a2, a3);
            }
            S_OK
        }
    };
}

#[repr(C)]
struct DmaEngineContextObj {
    vtbl: *const [usize; 64],
    refs: AtomicU32,
    _pad: u32,
    dev_wrapper: *mut c_void,
}

unsafe extern "system" fn dma_qi(this: *mut c_void, _: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    dma_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn dma_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut DmaEngineContextObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn dma_release(this: *mut c_void) -> u32 {
    let obj = this as *mut DmaEngineContextObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        if !(*obj).dev_wrapper.is_null() {
            dev_release((*obj).dev_wrapper);
        }
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn dma_get_device(this: *mut c_void, out: *mut *mut c_void) {
    if !out.is_null() {
        let dev = (*(this as *const DmaEngineContextObj)).dev_wrapper;
        if !dev.is_null() {
            dev_add_ref(dev);
        }
        *out = dev;
    }
}
// A console view can carry a data/number format and channel selectors before the
// dimension at +0x2c. A desktop SRV always has a nonzero dimension at +4.
// Only translate layouts whose channel mapping is implicit in the PC format.
unsafe fn composed_srv_desc(view: *const c_void) -> [u32; 6] {
    let head = ptr::read_unaligned(view.cast::<[u32; 6]>());
    if !matches!(head, [0, 0, 0, 0, 2, 4] | [0, 0, 0, 0, 0, 7])
        || readable_cpu_bytes(view) < 0x3c
    {
        return head;
    }
    let tail = ptr::read_unaligned(view.cast::<u32>().add(6).cast::<[u32; 9]>());
    match (head[4], tail) {
        // 16-bit UINT (R,0,0,1), Texture1D.
        (2, [4, 0, 0, 1, 0, 2, mip, levels, _]) => [57, 2, mip, levels, 0, 0],
        // Structured buffer (X,Y,Z,W). DXGI_FORMAT_UNKNOWN uses the resource stride.
        (0, [4, 5, 6, 7, 0, 1, 0, first, count]) => [0, 1, first, count, 0, 0],
        _ => head,
    }
}

// The last key field distinguishes addressable console placeholders from
// ordinary views even when they have identical PC descriptors.
type ComposedSrvCache = Mutex<std::collections::HashMap<(usize, [u32; 6], bool), RetainedPc>>;
static CUSTOM_SRVS: OnceLock<ComposedSrvCache> = OnceLock::new();

unsafe fn custom_pc_srv(
    cache: &ComposedSrvCache, device: *mut c_void, resource: *mut c_void, desc: [u32; 6], addressable: bool,
) -> Result<*mut c_void, HRESULT> {
    let key = (resource as usize, desc, addressable);
    if let Some(existing) = cache.lock().unwrap().get(&key) {
        return Ok(existing.as_ptr());
    }
    // Drop the lookup guard before calling the driver or publishing the view.
    let create: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(device, 7));
    let mut created = ptr::null_mut();
    let hr = create(device, resource, desc.as_ptr().cast(), &mut created);
    if hr < 0 || created.is_null() {
        return Err(hr);
    }
    let view = RetainedPc(created);
    let mut views = cache.lock().unwrap();
    if let Some(existing) = views.get(&key) {
        return Ok(existing.as_ptr()); // another thread won, release our reference after unlocking
    }
    views.insert(key, view);
    Ok(created)
}

// A copied placeholder can have its base address patched into the descriptor.
// The remaining bits alone cannot identify an SRV. Require the exact retained
// view and use only its cached resource, never an address from the auxiliary slot.
fn addressed_srv_with_desc(
    cache: &ComposedSrvCache,
    header: u64,
    pc: *mut c_void,
) -> Option<(*mut c_void, usize, u32, [u32; 6])> {
    const BUFFER_ADDRESS: u64 = (1 << 40) - 1;
    let changed = (header ^ DESC_SRV_MAGIC) & !SRV_MUTABLE_FLAGS;
    if pc.is_null() || changed & !BUFFER_ADDRESS != 0 {
        return None;
    }
    let views = cache.lock().unwrap();
    let (&(resource, desc, _), _) = views.iter().find(|((_, _, addressable), view)| {
        *addressable && view.as_ptr() == pc
    })?;
    let (va, elements) = match desc {
        [57, 2, 0, 1, 0, 0] if changed <= u32::MAX as u64 => ((header as u32 as usize) << 8, 0),
        [0, 1, 0, count, 0, 0] if count != 0 => ((header & BUFFER_ADDRESS) as usize, count),
        _ => return None,
    };
    Some((resource as *mut c_void, va, elements, desc))
}

#[cfg(test)]
fn addressed_srv(cache: &ComposedSrvCache, header: u64, pc: *mut c_void) -> Option<(*mut c_void, usize, u32)> {
    addressed_srv_with_desc(cache, header, pc).map(|(r, va, e, _)| (r, va, e))
}

/// Buckets shader stages so geometry stages (VS/HS/DS/GS) share one addressed-SRV
/// backing instance while PS and CS each get an isolated instance. This prevents PS
/// constant-table/pool binds from clobbering VS binds cloned from the same template.
#[inline(always)]
fn addressed_srv_stage_bucket(stage: u32) -> u32 {
    match stage {
        4 => 1, // PS
        5 => 2, // CS
        _ => 0, // VS / HS / DS / GS
    }
}

type StageAddressedSrvCache = Mutex<HashMap<(usize, u32), (RetainedPc, RetainedPc)>>;
static STAGE_ADDRESSED_SRVS: OnceLock<StageAddressedSrvCache> = OnceLock::new();

unsafe fn stage_addressed_srv_pair(
    this: *mut c_void,
    template_res: *mut c_void,
    desc: [u32; 6],
    template_pc_srv: *mut c_void,
    stage: u32,
) -> (*mut c_void, *mut c_void) {
    let bucket = addressed_srv_stage_bucket(stage);
    if bucket == 0 {
        return (template_res, template_pc_srv);
    }
    let key = (template_pc_srv as usize, bucket);
    let cache = STAGE_ADDRESSED_SRVS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some((res, srv)) = cache.lock().unwrap().get(&key) {
        return (res.as_ptr(), srv.as_ptr());
    }
    let dev_wrapper = (*(this as *const D3D11ContextXObj)).dev_wrapper;
    let pc_dev = if !dev_wrapper.is_null() {
        unwrap_pc_device(dev_wrapper)
    } else {
        ptr::null_mut()
    };
    if pc_dev.is_null() {
        return (template_res, template_pc_srv);
    }
    let mut new_res: *mut c_void = ptr::null_mut();
    let hr_res = if desc[1] == 1 {
        let mut bd = D3D11_BUFFER_DESC::default();
        let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
            std::mem::transmute(pc_slot(template_res, 10));
        get_desc(template_res, &mut bd);
        let create_buf: unsafe extern "system" fn(
            *mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 3));
        create_buf(pc_dev, &bd, ptr::null(), &mut new_res)
    } else if desc[1] == 2 {
        let mut td = D3D11_TEXTURE1D_DESC::default();
        let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE1D_DESC) =
            std::mem::transmute(pc_slot(template_res, 10));
        get_desc(template_res, &mut td);
        let create_t1d: unsafe extern "system" fn(
            *mut c_void, *const D3D11_TEXTURE1D_DESC, *const c_void, *mut *mut c_void,
        ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 4));
        create_t1d(pc_dev, &td, ptr::null(), &mut new_res)
    } else {
        E_INVALIDARG
    };
    if hr_res < 0 || new_res.is_null() {
        return (template_res, template_pc_srv);
    }
    let create_srv: unsafe extern "system" fn(
        *mut c_void, *mut c_void, *const c_void, *mut *mut c_void,
    ) -> HRESULT = std::mem::transmute(pc_slot(pc_dev, 7));
    let mut new_srv: *mut c_void = ptr::null_mut();
    let hr_srv = create_srv(pc_dev, new_res, desc.as_ptr().cast(), &mut new_srv);
    if hr_srv < 0 || new_srv.is_null() {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(new_res, 2));
        rel(new_res);
        return (template_res, template_pc_srv);
    }
    register_pc_srv(new_srv);
    let mut g = cache.lock().unwrap();
    let entry = g.entry(key).or_insert_with(|| (RetainedPc(new_res), RetainedPc(new_srv)));
    let res_ptr = entry.0.as_ptr();
    let srv_ptr = entry.1.as_ptr();
    if res_ptr != new_res {
        let rel_s: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(new_srv, 2));
        let rel_r: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(new_res, 2));
        rel_s(new_srv);
        rel_r(new_res);
    }
    (res_ptr, srv_ptr)
}

unsafe fn sync_addressed_srv_for_stage(
    this: *mut c_void,
    inner: *mut c_void,
    header: u64,
    pc: *mut c_void,
    stage: u32,
    slot: u32,
) -> Option<*mut c_void> {
    let (template_res, address, elements, desc) =
        CUSTOM_SRVS.get().and_then(|c| addressed_srv_with_desc(c, header, pc))?;
    let (target_res, target_srv) = stage_addressed_srv_pair(this, template_res, desc, pc, stage);
    let endian_swap = if elements != 0 {
        ((header >> 46) & 3) as u32
    } else {
        0
    };
    if constant_ring::bind(this, (target_res, target_srv), address, elements, endian_swap, stage, slot) {
        return Some(target_srv);
    }
    if upload_addressed_srv_with_endian(
        this,
        inner,
        target_res,
        address as *const c_void,
        elements,
        endian_swap,
    ) {
        Some(target_srv)
    } else {
        None
    }
}

#[cfg(test)]
unsafe fn upload_addressed_srv(
    this: *mut c_void, inner: *mut c_void, resource: *mut c_void, va: *const c_void, elements: u32,
) -> bool {
    upload_addressed_srv_with_endian(this, inner, resource, va, elements, 0)
}

unsafe fn upload_addressed_srv_with_endian(
    this: *mut c_void,
    inner: *mut c_void,
    resource: *mut c_void,
    va: *const c_void,
    elements: u32,
    endian_swap: u32,
) -> bool {
    let available = readable_cpu_bytes(va);
    if elements != 0 {
        let mut desc = D3D11_BUFFER_DESC::default();
        let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
            std::mem::transmute(pc_slot(resource, 10));
        get_desc(resource, &mut desc);
        let stride = desc.StructureByteStride as usize;
        if stride == 0 || available < stride || desc.Usage != D3D11_USAGE_DEFAULT {
            return false;
        }
        let bytes = (available / stride).min(elements as usize) * stride;
        memexport::before_cpu_read(va as usize, bytes);
        if d3d11_dump_enabled() {
            static DUMP_T65_N: AtomicU32 = AtomicU32::new(0);
            let dn = DUMP_T65_N.fetch_add(1, Ordering::Relaxed);
            if dn < 4 && bytes >= 64 {
                let raw_u32 = std::slice::from_raw_parts(va as *const u32, 16);
                let raw_f: Vec<f32> = raw_u32.iter().take(8).map(|&w| f32::from_bits(w)).collect();
                let swap_f: Vec<f32> = raw_u32.iter().take(8).map(|&w| f32::from_bits(w.swap_bytes())).collect();
                crate::xlog_info!(
                    "d3d11x: DUMP t65(#{dn}, va={:#x}, bytes={bytes}, endian={endian_swap}) raw={raw_f:.4?} swap={swap_f:.4?}",
                    va as usize
                );
            }
        }
        if endian_swap != 0 {
            thread_local! {
                static ADDR_SWAP_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            ADDR_SWAP_SCRATCH.with(|cell| {
                let mut buf = cell.borrow_mut();
                buf.resize(bytes, 0);
                ptr::copy_nonoverlapping(va.cast::<u8>(), buf.as_mut_ptr(), bytes);
                apply_gcn_endian_swap(&mut buf, endian_swap);
                if let Some(rec) = ctx_recorder(this) {
                    ctx_record_sync_buf_range(rec, resource, buf.as_ptr().cast(), 0, bytes);
                } else {
                    sync_pc_buffer_range(inner, resource, buf.as_ptr().cast(), 0, bytes);
                }
            });
            return true;
        }
        if let Some(rec) = ctx_recorder(this) {
            ctx_record_sync_buf_range(rec, resource, va, 0, bytes);
        } else {
            sync_pc_buffer_range(inner, resource, va, 0, bytes);
        }
        return true;
    }
    // The accepted 1D view covers mip zero of a single-channel 16-bit texture.
    let mut desc = D3D11_TEXTURE1D_DESC::default();
    let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE1D_DESC) =
        std::mem::transmute(pc_slot(resource, 10));
    get_desc(resource, &mut desc);
    let bytes = desc.Width as usize * 2;
    if desc.Usage != D3D11_USAGE_DEFAULT || bytes == 0 || available < bytes {
        return false;
    }
    memexport::before_cpu_read(va as usize, bytes);
    if d3d11_dump_enabled() {
        static DUMP_T64_N: AtomicU32 = AtomicU32::new(0);
        let dn = DUMP_T64_N.fetch_add(1, Ordering::Relaxed);
        if dn < 4 && bytes >= 16 {
            let idxs = std::slice::from_raw_parts(va as *const u16, 8);
            crate::xlog_info!("d3d11x: DUMP t64(#{dn}, va={:#x}, bytes={bytes}) idxs[0..8]={idxs:?}", va as usize);
        }
    }
    if let Some(rec) = ctx_recorder(this) {
        rec.cmds.push(RecCmd::UpdateSubresource {
            wrap: RetainedChild(ptr::null_mut()), dst: RetainedPc::from_raw(resource), dst_sub: 0,
            has_box: false, dst_box: [0; 6], data: std::slice::from_raw_parts(va.cast(), bytes).to_vec(),
            row_pitch: bytes as u32, depth_pitch: 0,
        });
    } else {
        let update: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D11BoxRaw, *const c_void, u32, u32) =
            std::mem::transmute(pc_slot(inner, 48));
        constant_ring::overwritten(resource as usize);
        update(inner, resource, 0, ptr::null(), va, bytes as u32, 0);
    }
    true
}

unsafe extern "system" fn dev_compose_srv(
    this: *mut c_void,
    p_desc_res: *const u8,
    p_view_desc: *const c_void,
    p_desc_srv: *mut u8,
) -> HRESULT {
    // Guard in case another ABI invokes GetDescriptorSize(enum) at slot 74
    if (p_desc_res as usize) < 0x1000 && p_desc_srv.is_null() {
        return 32;
    }
    if p_desc_res.is_null() || p_desc_srv.is_null() {
        return E_POINTER;
    }
    let magic = ptr::read_unaligned(p_desc_res as *const u64);
    if magic != DESC_RES_MAGIC {
        ptr::write_bytes(p_desc_srv, 0, 32);
        return S_OK;
    }
    let res_ptr = ptr::read_unaligned(p_desc_res.add(8) as *const u64) as *mut c_void;
    if child_kind_of(res_ptr) != Some(ChildKind::Resource) {
        ptr::write_bytes(p_desc_srv, 0, 32);
        return S_OK;
    }
    let res_child = &*(res_ptr as *const D3D11ChildObj);
    let dev = &*(this as *const D3D11DeviceXObj);
    let (pc_srv, clear_endian_bits) = if placement_uavs::added_srv_access(res_child.inner) {
        (ptr::null_mut(), false)
    } else if p_view_desc.is_null() {
        let mut cached = res_child.default_pc_srv.load(Ordering::Acquire) as *mut c_void;
        if cached.is_null() {
            let create_srv: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(pc_slot(dev.inner, 7));
            let mut created: *mut c_void = ptr::null_mut();
            let hr = create_srv(dev.inner, res_child.inner, ptr::null(), &mut created);
            if hr >= 0 && !created.is_null() {
                match res_child.default_pc_srv.compare_exchange(
                    0,
                    created as usize,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => cached = created,
                    Err(existing) => {
                        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                            std::mem::transmute(pc_slot(created, 2));
                        rel(created);
                        cached = existing as *mut c_void;
                    }
                }
            } else {
                static ERR_N: AtomicU32 = AtomicU32::new(0);
                if ERR_N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!(
                        "d3d11x: ComposeShaderResourceView(NULL desc, res={:#x}) -> hr={:#x}",
                        res_ptr as usize, hr as u32
                    );
                }
            }
        }
        (cached, false)
    } else {
        let desc = composed_srv_desc(p_view_desc);
        let addressable = res_child.placement_va.is_null() && res_child.pending_texture.is_none()
            && ptr::read_unaligned(p_view_desc.cast::<u32>().add(1)) == 0;
        let view = match custom_pc_srv(CUSTOM_SRVS.get_or_init(Default::default), dev.inner, res_child.inner, desc, addressable) {
            Ok(view) => view,
            Err(hr) => {
                static ERR_C: AtomicU32 = AtomicU32::new(0);
                if ERR_C.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!(
                        "d3d11x: ComposeShaderResourceView(custom desc={desc:?}, res={:#x}) -> hr={:#x}",
                        res_ptr as usize, hr as u32
                    );
                }
                ptr::null_mut()
            }
        };
        (view, addressable && desc[1] == 1)
    };
    register_pc_srv(pc_srv);
    let header_magic = if clear_endian_bits {
        DESC_SRV_MAGIC & !SRV_MUTABLE_FLAGS
    } else {
        DESC_SRV_MAGIC
    };
    ptr::write_unaligned(p_desc_srv as *mut u64, header_magic);
    ptr::write_unaligned(p_desc_srv.add(8) as *mut u64, pc_srv as usize as u64);
    // Custom views keep the PC resource alive. A placeholder without backing
    // needs no upload and the caller can release its wrapper immediately.
    let aux = if !p_view_desc.is_null() && res_child.placement_va.is_null() && res_child.pending_texture.is_none() {
        ptr::null_mut()
    } else {
        res_ptr
    };
    ptr::write_unaligned(p_desc_srv.add(16) as *mut u64, aux as usize as u64);
    ptr::write_unaligned(p_desc_srv.add(24) as *mut u64, 0);
    static N: AtomicU32 = AtomicU32::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed);
    if k < 6 {
        crate::xlog_info!(
            "d3d11x: ComposeShaderResourceView(#{k}, res={:#x}, view_desc={:#x}) -> pc_srv={:#x}",
            res_ptr as usize, p_view_desc as usize, pc_srv as usize
        );
    }
    S_OK
}

unsafe fn dma_imm_pc_ctx(this: *mut c_void) -> *mut c_void {
    let dma = &*(this as *const DmaEngineContextObj);
    if dma.dev_wrapper.is_null() {
        return ptr::null_mut();
    }
    let dev = &*(dma.dev_wrapper as *const D3D11DeviceXObj);
    if dev.ctx_wrapper.is_null() {
        return ptr::null_mut();
    }
    ctx_inner(dev.ctx_wrapper)
}

// Drain the outstanding CPU range before the first DMA read or write. Once
// another queue uses a ring, keep it eager. The next immediate draw must not
// replay its old CPU bytes over the DMA result or size a VB from a stale IB.
unsafe fn dma_prepare_geometry(inner: *mut c_void, resource: *mut c_void) {
    if child_kind_of(resource) != Some(ChildKind::Resource) {
        return;
    }
    let child = &*resource.cast::<D3D11ChildObj>();
    if let Some(upload) = &child.vertex_upload {
        let mut pending = upload.lock().unwrap();
        if pending.lo < pending.hi {
            let src = pending.address.saturating_add(pending.lo) as *const c_void;
            sync_pc_buffer_range(inner, child.inner, src, pending.lo, pending.hi - pending.lo);
        }
        *pending = VertexUpload::default();
        child.dma_written.store(true, Ordering::Release);
    } else if child.placement_bind == 2 {
        child.dma_written.store(true, Ordering::Release);
    }
}

unsafe extern "system" fn dma_copy_resource(
    this: *mut c_void,
    dst: *mut c_void,
    src: *mut c_void,
    _flags: u32,
) {
    let pc_ctx = dma_imm_pc_ctx(this);
    let pc_dst = unwrap_pc_child(dst);
    let pc_src = unwrap_pc_child(src);
    if !pc_ctx.is_null() && !pc_dst.is_null() && !pc_src.is_null() {
        dma_prepare_geometry(pc_ctx, src);
        dma_prepare_geometry(pc_ctx, dst);
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
            std::mem::transmute(pc_slot(pc_ctx, 47));
        // A draw can repopulate the shadow between invalidation and
        // the driver's serialized DMA copy. Discard that snapshot too.
        memexport::overwritten(pc_dst);
        placement_cache::invalidate(pc_dst);
        f(pc_ctx, pc_dst, pc_src);
        memexport::overwritten(pc_dst);
        placement_cache::invalidate(pc_dst);
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 6 {
            crate::xlog_info!("d3d11x: DMA::CopyResource(dst={:#x}, src={:#x})", dst as usize, src as usize);
        }
    }
}

unsafe extern "system" fn dma_copy_subresource_region(
    this: *mut c_void,
    dst: *mut c_void,
    dst_sub: u32,
    dx: u32,
    dy: u32,
    dz: u32,
    src: *mut c_void,
    src_sub: u32,
    src_box: *const c_void,
    _flags: u32,
) {
    let pc_ctx = dma_imm_pc_ctx(this);
    let pc_dst = unwrap_pc_child(dst);
    let pc_src = unwrap_pc_child(src);
    if !pc_ctx.is_null() && !pc_dst.is_null() && !pc_src.is_null() {
        dma_prepare_geometry(pc_ctx, src);
        dma_prepare_geometry(pc_ctx, dst);
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, *mut c_void, u32, *const c_void) =
            std::mem::transmute(pc_slot(pc_ctx, 46));
        // A draw can repopulate the shadow between invalidation and
        // the driver's serialized DMA copy. Discard that snapshot too.
        memexport::overwritten(pc_dst);
        placement_cache::invalidate(pc_dst);
        f(pc_ctx, pc_dst, dst_sub, dx, dy, dz, pc_src, src_sub, src_box);
        memexport::overwritten(pc_dst);
        placement_cache::invalidate(pc_dst);
    }
}

unsafe extern "system" fn dma_noop(_: *mut c_void, _: usize, _: usize, _: usize, _: usize) -> HRESULT { S_OK }
unsafe extern "system" fn dma_insert_fence(_: *mut c_void, _: u32) -> u64 {
    let fence = FENCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    memexport::note_fence_all(fence);
    fence
}

fn dma_engine_ctx_vtbl_v1() -> &'static [usize; 64] {
    static V: std::sync::OnceLock<[usize; 64]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [dma_noop as usize; 64];
        s[0] = dma_qi as usize;
        s[1] = dma_add_ref as usize;
        s[2] = dma_release as usize;
        s[3] = dma_get_device as usize;
        s[9] = dma_copy_resource as usize;
        s[10] = dma_copy_subresource_region as usize;
        s[16] = dma_insert_fence as usize;
        s[21] = ctx_copy_mem_to_mem as usize;
        s[22] = ctx_fill_mem_u32 as usize;
        s
    })
}

fn dma_engine_ctx_vtbl_v2() -> &'static [usize; 64] {
    static V: std::sync::OnceLock<[usize; 64]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [dma_noop as usize; 64];
        s[0] = dma_qi as usize;
        s[1] = dma_add_ref as usize;
        s[2] = dma_release as usize;
        s[3] = dma_get_device as usize;
        // ABI v2 adds SetName @ slot 8 (+1 shift on DMA engine methods)
        s[10] = dma_copy_resource as usize;
        s[11] = dma_copy_subresource_region as usize;
        s[17] = dma_insert_fence as usize;
        s[22] = ctx_copy_mem_to_mem as usize;
        s[23] = ctx_fill_mem_u32 as usize;
        s
    })
}

unsafe extern "system" fn dev_create_dma_engine_ctx(
    this: *mut c_void,
    _desc: *const c_void,
    pp_out: *mut *mut c_void,
) -> HRESULT {
    if !pp_out.is_null() {
        dev_add_ref(this);
        let dma = Box::into_raw(Box::new(DmaEngineContextObj {
            vtbl: if is_abi_v2() { dma_engine_ctx_vtbl_v2() } else { dma_engine_ctx_vtbl_v1() },
            refs: AtomicU32::new(1),
            _pad: 0,
            dev_wrapper: this,
        })) as *mut c_void;
        *pp_out = dma;
        crate::xlog_info!("d3d11x: CreateDmaEngineContext -> S_OK dma={:#x}", dma as usize);
    }
    S_OK
}

dev_x_log!(dev_x45, 45); dev_x_log!(dev_x46, 46); dev_x_log!(dev_x47, 47); dev_x_log!(dev_x48, 48);
dev_x_log!(dev_x49, 49); dev_x_log!(dev_x50, 50); dev_x_log!(dev_x52, 52); dev_x_log!(dev_x53, 53);
dev_x_log!(dev_x54, 54); dev_x_log!(dev_x56, 56); dev_x_log!(dev_x57, 57); dev_x_log!(dev_x58, 58);
dev_x_log!(dev_x66, 66);
dev_x_log!(dev_x68, 68); dev_x_log!(dev_x69, 69); dev_x_log!(dev_x72, 72);
dev_x_log!(dev_x73, 73); dev_x_log!(dev_x75, 75); dev_x_log!(dev_x76, 76);
dev_x_log!(dev_x77, 77); dev_x_log!(dev_x78, 78); dev_x_log!(dev_x79, 79);
dev_x_log!(dev_x80, 80); dev_x_log!(dev_x81, 81); dev_x_log!(dev_x82, 82);

// V2 slot 76 composes a 16-byte CB descriptor. The caller can release the
// buffer before submitting the batch. Keep the placement address and size,
// then read the guest-owned bytes at bind time, never a borrowed COM pointer.
unsafe extern "system" fn dev_compose_cb(
    this: *mut c_void, res: *const u8, view: *const u8, out: *mut u8,
) -> HRESULT {
    if (*this.cast::<D3D11DeviceXObj>()).abi_v2 != 1 {
        return dev_x76(this, res as usize, view as usize, out as usize);
    }
    if out.is_null() {
        return E_POINTER;
    }
    if res.is_null() || view.is_null() {
        ptr::write_bytes(out, 0, 16);
        return E_POINTER;
    }
    let [magic, address] = ptr::read_unaligned(res.cast::<[u64; 2]>());
    let wrap = address as *mut c_void;
    if magic != DESC_RES_MAGIC || child_kind_of(wrap) != Some(ChildKind::Resource) {
        ptr::write_bytes(out, 0, 16);
        return E_INVALIDARG;
    }
    let child = &*wrap.cast::<D3D11ChildObj>();
    let bytes = child.placement_size;
    // The 80-byte input uses the structured-buffer layout, with 16-byte
    // constants. Only the four output dwords belong to this descriptor.
    // Only the whole-buffer case is confirmed.
    let [0, 1, 0, count, 0, 0] = composed_srv_desc(view.cast()) else {
        ptr::write_bytes(out, 0, 16);
        return E_INVALIDARG;
    };
    if child.dev_wrapper != this || child.placement_bind != 4 || child.placement_va.is_null()
        || !(16..=65536).contains(&bytes) || count.checked_mul(16) != Some(bytes)
    {
        ptr::write_bytes(out, 0, 16);
        return E_INVALIDARG;
    }
    let header = DESC_PLACEMENT_CB as u64 | ((bytes as u64) << 32);
    ptr::write_unaligned(out.cast::<[u64; 2]>(), [header, child.placement_va as u64]);
    S_OK
}

fn device_x_vtbl() -> &'static [usize; 90] {
    static V: std::sync::OnceLock<[usize; 90]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [dev_x82 as usize; 90];
        s[0] = dev_qi as usize;
        s[1] = dev_add_ref as usize;
        s[2] = dev_release as usize;
        s[3] = dev_create_buffer as usize;
        s[4] = dev_create_tex1d as usize;
        s[5] = dev_create_tex2d as usize;
        s[6] = dev_create_tex3d as usize; s[7] = dev_create_srv as usize; s[8] = dev_create_uav as usize; s[9] = dev_create_rtv as usize;
        s[10] = dev_create_dsv as usize; s[11] = dev_create_input_layout as usize; s[12] = dev_create_vs as usize; s[13] = dev_create_gs as usize;
        s[14] = dev_s14 as usize; s[15] = dev_create_ps as usize; s[16] = dev_create_hs as usize; s[17] = dev_create_ds as usize;
        s[18] = dev_create_cs as usize; s[19] = dev_s19 as usize; s[20] = dev_create_blend as usize; s[21] = dev_create_dss as usize;
        s[22] = dev_create_rs as usize; s[23] = dev_create_sampler as usize; s[24] = dev_create_query as usize; s[25] = dev_create_predicate as usize;
        s[26] = dev_create_counter as usize; s[27] = dev_create_deferred_ctx as usize; s[28] = dev_s28 as usize; s[29] = dev_s29 as usize;
        s[30] = dev_s30 as usize; s[31] = dev_s31 as usize; s[32] = dev_s32 as usize; s[33] = dev_s33 as usize;
        s[34] = dev_s34 as usize; s[35] = dev_s35 as usize; s[36] = dev_s36 as usize;
        s[37] = dev_set_private_data_gfx as usize;
        s[38] = dev_s38 as usize; s[39] = dev_s39 as usize; s[40] = dev_s40 as usize;
        s[41] = dev_get_immediate_ctx as usize;
        s[42] = dev_s42 as usize; s[43] = dev_s43 as usize;
        // ID3D11Device1 (44..50)
        s[44] = dev_get_immediate_ctx as usize;
        s[45] = dev_create_deferred_ctx as usize; s[46] = dev_x46 as usize; s[47] = dev_x47 as usize;
        s[48] = dev_x48 as usize; s[49] = dev_x49 as usize; s[50] = dev_x50 as usize;
        // ID3D11Device2 (51..54)
        s[51] = dev_get_immediate_ctx as usize;
        s[52] = dev_create_deferred_ctx as usize; s[53] = dev_x53 as usize; s[54] = dev_x54 as usize;
        // ID3D11DeviceX (55+, ABI 6.2.11064+)
        s[55] = dev_get_immediate_ctx as usize; // GetImmediateContextX
        s[56] = dev_x56 as usize; s[57] = dev_x57 as usize; s[58] = dev_x58 as usize; s[59] = dev_create_dma_engine_ctx as usize;
        s[60] = dev_is_fence_pending as usize;
        s[61] = dev_is_res_pending as usize;
        s[62] = dev_create_placement_buffer as usize;
        s[63] = dev_create_placement_tex1d as usize;
        s[64] = dev_create_placement_tex2d as usize;
        s[65] = dev_create_placement_tex3d as usize;
        s[66] = queries::device_timestamp as usize;
        s[67] = dev_create_sampler_x as usize;
        s[68] = dev_create_deferred_ctx as usize; // CreateDeferredContextX
        s[69] = dev_x69 as usize;
        s[70] = dev_create_dsv_state_x as usize;
        s[71] = dev_create_placement_rt_tex2d as usize;
        s[72] = dev_x72 as usize;
        s[73] = dev_x73 as usize;
        s[74] = dev_compose_srv as usize; // ComposeShaderResourceView
        s[75] = dev_x75 as usize;
        s[76] = dev_compose_cb as usize;
        s[77] = dev_x77 as usize;
        s[78] = dev_x78 as usize;
        s[79] = dev_x79 as usize;
        s[80] = dev_x80 as usize;
        s[81] = dev_x81 as usize;
        s
    })
}

unsafe fn create_pc_d3d11_device(
    out_feature_level: *mut D3D_FEATURE_LEVEL,
) -> Result<(ID3D11Device, ID3D11DeviceContext), HRESULT> {
    let levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
    let mut dev: Option<ID3D11Device> = None;
    let mut ctx: Option<ID3D11DeviceContext> = None;
    let mut fl = D3D_FEATURE_LEVEL_11_0;
    let use_warp = std::env::var("UCL_D3D11_WARP").ok().as_deref() == Some("1");
    let use_debug = std::env::var("UCL_D3D11_DEBUG").ok().as_deref() == Some("1");
    // Disable Intel/IHV internal UMD worker-thread batching by default (avoids Present deadlock
    // on Intel Arc igd10umt64xe.DLL with multi-device / cross-thread D3D11X titles).
    let no_threading = std::env::var("UCL_D3D11_NO_THREADING").ok().as_deref() != Some("0");
    let mut flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    if no_threading {
        flags |= D3D11_CREATE_DEVICE_PREVENT_INTERNAL_THREADING_OPTIMIZATIONS;
    }
    if use_debug {
        flags |= D3D11_CREATE_DEVICE_DEBUG;
    }
    let driver = if use_warp { D3D_DRIVER_TYPE_WARP } else { D3D_DRIVER_TYPE_HARDWARE };
    let try_create = |drv, flg: D3D11_CREATE_DEVICE_FLAG, d: &mut Option<ID3D11Device>, f: &mut D3D_FEATURE_LEVEL, c: &mut Option<ID3D11DeviceContext>| {
        D3D11CreateDevice(
            None,
            drv,
            windows::Win32::Foundation::HMODULE::default(),
            flg,
            Some(&levels),
            D3D11_SDK_VERSION,
            Some(d),
            Some(f),
            Some(c),
        )
    };
    let mut res = try_create(driver, flags, &mut dev, &mut fl, &mut ctx);
    if res.is_err() && use_debug {
        flags &= !D3D11_CREATE_DEVICE_DEBUG;
        res = try_create(driver, flags, &mut dev, &mut fl, &mut ctx);
    }
    let (dev, ctx) = match res {
        Ok(()) => (dev.unwrap(), ctx.unwrap()),
        Err(_) => {
            try_create(D3D_DRIVER_TYPE_WARP, flags, &mut dev, &mut fl, &mut ctx)
                .map_err(|e| e.code().0)?;
            (dev.unwrap(), ctx.unwrap())
        }
    };
    crate::xlog_info!(
        "d3d11x: PC D3D11CreateDevice ok (driver={}, flags={:#x}, fl={:#x})",
        if use_warp { "WARP" } else { "HARDWARE" }, flags.0, fl.0
    );
    if !out_feature_level.is_null() {
        *out_feature_level = fl;
    }
    if let Ok(mt) = dev.cast::<ID3D11Multithread>() {
        let _ = mt.SetMultithreadProtected(true);
        memexport::set_multithread_protected(true);
    }
    Ok((dev, ctx))
}

unsafe fn make_wrapped_device_and_context(
    dev: ID3D11Device,
    ctx: ID3D11DeviceContext,
) -> (*mut c_void, *mut c_void) {
    let raw_dev = dev.into_raw();
    let raw_ctx = ctx.into_raw();
    let dev_box = Box::into_raw(Box::new(D3D11DeviceXObj {
        vtbl: device_x_vtbl(),
        refs: AtomicU32::new(2), // 1 for caller, 1 pinned for ctx/children safety
        abi_v2: is_abi_v2() as u32,
        magic: DEVICE_WRAPPER_MAGIC,
        inner: raw_dev,
        ctx_wrapper: ptr::null_mut(),
    }));
    let ctx_wrap = wrap_context_x(raw_ctx, dev_box as *mut c_void);
    ctx_add_ref(ctx_wrap); // 1 held by dev_box.ctx_wrapper, 1 returned to caller
    (*dev_box).ctx_wrapper = ctx_wrap;
    let _ = LAST_DEV_WRAPPER.compare_exchange(0, dev_box as usize, Ordering::AcqRel, Ordering::Acquire);
    (dev_box as *mut c_void, ctx_wrap)
}

unsafe extern "system" fn ctx_std_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    let g = *riid;
    if g == IID_IUNKNOWN
        || g == IID_IGRAPHICS_UNKNOWN
        || g == IID_ID3D11_DEVICE_CHILD
        || g == IID_ID3D11_CONTEXT
        || g == IID_ID3D11_CONTEXT1
        || g == IID_ID3D11_CONTEXT2
        || is_context_x_iid(g)
    {
        ctx_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    let inner = (*(this as *const D3D11ContextStdObj)).inner;
    let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 0));
    let hr = qi(inner, riid, ppv);
    if hr < 0 {
        crate::xlog_info!("d3d11x: std ID3D11DeviceContext::QI unknown {g} -> {hr:#x}");
    }
    hr
}

macro_rules! ctx_std_fwd {
    ($name:ident, $slot:expr) => {
        unsafe extern "system" fn $name(
            this: *mut c_void,
            a1: usize,
            a2: usize,
            a3: usize,
            a4: usize,
            a5: usize,
            a6: usize,
            a7: usize,
            a8: usize,
            a9: usize,
        ) -> usize {
            let inner = (*(this as *const D3D11ContextStdObj)).inner;
            let f: unsafe extern "system" fn(*mut c_void, usize, usize, usize, usize, usize, usize, usize, usize, usize) -> usize =
                std::mem::transmute(pc_slot(inner, $slot));
            f(inner, a1, a2, a3, a4, a5, a6, a7, a8, a9)
        }
    };
}

macro_rules! ctx_std_x_stub {
    ($name:ident, $slot:expr) => {
        unsafe extern "system" fn $name(_this: *mut c_void, a1: usize, a2: usize, a3: usize) -> HRESULT {
            static N: AtomicU32 = AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("d3d11x: std ID3D11DeviceContextX::slot[{}]({:#x}, {:#x}, {:#x}) stubbed", $slot, a1, a2, a3);
            }
            S_OK
        }
    };
}

ctx_std_fwd!(cs_004, 4); ctx_std_fwd!(cs_005, 5); ctx_std_fwd!(cs_006, 6); ctx_std_fwd!(cs_007, 7);
ctx_std_fwd!(cs_008, 8); ctx_std_fwd!(cs_009, 9); ctx_std_fwd!(cs_010, 10); ctx_std_fwd!(cs_011, 11);
ctx_std_fwd!(cs_012, 12); ctx_std_fwd!(cs_013, 13); ctx_std_fwd!(cs_014, 14); ctx_std_fwd!(cs_015, 15);
ctx_std_fwd!(cs_016, 16); ctx_std_fwd!(cs_017, 17); ctx_std_fwd!(cs_018, 18); ctx_std_fwd!(cs_019, 19);
ctx_std_fwd!(cs_020, 20); ctx_std_fwd!(cs_021, 21); ctx_std_fwd!(cs_022, 22); ctx_std_fwd!(cs_023, 23);
ctx_std_fwd!(cs_024, 24); ctx_std_fwd!(cs_025, 25); ctx_std_fwd!(cs_026, 26); ctx_std_fwd!(cs_027, 27);
ctx_std_fwd!(cs_028, 28); ctx_std_fwd!(cs_029, 29); ctx_std_fwd!(cs_030, 30); ctx_std_fwd!(cs_031, 31);
ctx_std_fwd!(cs_032, 32); ctx_std_fwd!(cs_033, 33); ctx_std_fwd!(cs_034, 34); ctx_std_fwd!(cs_035, 35);
ctx_std_fwd!(cs_036, 36); ctx_std_fwd!(cs_037, 37); ctx_std_fwd!(cs_038, 38); ctx_std_fwd!(cs_039, 39);
ctx_std_fwd!(cs_040, 40); ctx_std_fwd!(cs_041, 41); ctx_std_fwd!(cs_042, 42); ctx_std_fwd!(cs_043, 43);
ctx_std_fwd!(cs_044, 44); ctx_std_fwd!(cs_045, 45); ctx_std_fwd!(cs_046, 46); ctx_std_fwd!(cs_047, 47);
ctx_std_fwd!(cs_048, 48); ctx_std_fwd!(cs_049, 49); ctx_std_fwd!(cs_050, 50); ctx_std_fwd!(cs_051, 51);
ctx_std_fwd!(cs_052, 52); ctx_std_fwd!(cs_054, 54); ctx_std_fwd!(cs_057, 57); ctx_std_fwd!(cs_058, 58);
ctx_std_fwd!(cs_059, 59); ctx_std_fwd!(cs_060, 60); ctx_std_fwd!(cs_061, 61); ctx_std_fwd!(cs_062, 62);
ctx_std_fwd!(cs_063, 63); ctx_std_fwd!(cs_064, 64); ctx_std_fwd!(cs_065, 65); ctx_std_fwd!(cs_066, 66);
ctx_std_fwd!(cs_067, 67); ctx_std_fwd!(cs_068, 68); ctx_std_fwd!(cs_069, 69); ctx_std_fwd!(cs_070, 70);
ctx_std_fwd!(cs_071, 71); ctx_std_fwd!(cs_072, 72); ctx_std_fwd!(cs_073, 73); ctx_std_fwd!(cs_074, 74);
ctx_std_fwd!(cs_075, 75); ctx_std_fwd!(cs_076, 76); ctx_std_fwd!(cs_077, 77); ctx_std_fwd!(cs_078, 78);
ctx_std_fwd!(cs_079, 79); ctx_std_fwd!(cs_080, 80); ctx_std_fwd!(cs_081, 81); ctx_std_fwd!(cs_082, 82);
ctx_std_fwd!(cs_083, 83); ctx_std_fwd!(cs_084, 84); ctx_std_fwd!(cs_085, 85); ctx_std_fwd!(cs_086, 86);
ctx_std_fwd!(cs_087, 87); ctx_std_fwd!(cs_088, 88); ctx_std_fwd!(cs_089, 89); ctx_std_fwd!(cs_090, 90);
ctx_std_fwd!(cs_091, 91); ctx_std_fwd!(cs_092, 92); ctx_std_fwd!(cs_093, 93); ctx_std_fwd!(cs_094, 94);
ctx_std_fwd!(cs_095, 95); ctx_std_fwd!(cs_096, 96); ctx_std_fwd!(cs_097, 97); ctx_std_fwd!(cs_098, 98);
ctx_std_fwd!(cs_099, 99); ctx_std_fwd!(cs_100, 100); ctx_std_fwd!(cs_101, 101); ctx_std_fwd!(cs_102, 102);
ctx_std_fwd!(cs_103, 103); ctx_std_fwd!(cs_104, 104); ctx_std_fwd!(cs_105, 105); ctx_std_fwd!(cs_106, 106);
ctx_std_fwd!(cs_107, 107); ctx_std_fwd!(cs_108, 108); ctx_std_fwd!(cs_109, 109); ctx_std_fwd!(cs_110, 110);
ctx_std_fwd!(cs_111, 111); ctx_std_fwd!(cs_112, 112); ctx_std_fwd!(cs_113, 113); ctx_std_fwd!(cs_114, 114);
ctx_std_fwd!(cs_115, 115); ctx_std_fwd!(cs_116, 116); ctx_std_fwd!(cs_117, 117); ctx_std_fwd!(cs_118, 118);
ctx_std_fwd!(cs_119, 119); ctx_std_fwd!(cs_120, 120); ctx_std_fwd!(cs_121, 121); ctx_std_fwd!(cs_122, 122);
ctx_std_fwd!(cs_123, 123); ctx_std_fwd!(cs_124, 124); ctx_std_fwd!(cs_125, 125); ctx_std_fwd!(cs_126, 126);
ctx_std_fwd!(cs_127, 127); ctx_std_fwd!(cs_128, 128); ctx_std_fwd!(cs_129, 129); ctx_std_fwd!(cs_130, 130);
ctx_std_fwd!(cs_131, 131); ctx_std_fwd!(cs_132, 132); ctx_std_fwd!(cs_133, 133);

ctx_std_x_stub!(cs_x134, 134); ctx_std_x_stub!(cs_x135, 135); ctx_std_x_stub!(cs_x136, 136);
ctx_std_x_stub!(cs_x137, 137); ctx_std_x_stub!(cs_x138, 138); ctx_std_x_stub!(cs_x139, 139);
ctx_std_x_stub!(cs_x140, 140); ctx_std_x_stub!(cs_x141, 141); ctx_std_x_stub!(cs_x142, 142);
ctx_std_x_stub!(cs_x143, 143); ctx_std_x_stub!(cs_x144, 144); ctx_std_x_stub!(cs_x145, 145);
ctx_std_x_stub!(cs_x146, 146); ctx_std_x_stub!(cs_x147, 147); ctx_std_x_stub!(cs_x148, 148);
ctx_std_x_stub!(cs_x149, 149); ctx_std_x_stub!(cs_x150, 150);

fn context_std_vtbl() -> &'static [usize; CTX_STD_VTBL_LEN] {
    static V: std::sync::OnceLock<[usize; CTX_STD_VTBL_LEN]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [cs_x150 as usize; CTX_STD_VTBL_LEN];
        s[0] = ctx_std_qi as usize;
        s[1] = ctx_add_ref as usize;
        s[2] = ctx_release as usize;
        s[3] = ctx_get_device as usize;
        s[4] = cs_004 as usize; s[5] = cs_005 as usize; s[6] = cs_006 as usize; s[7] = cs_007 as usize;
        s[8] = cs_008 as usize; s[9] = cs_009 as usize; s[10] = cs_010 as usize; s[11] = cs_011 as usize;
        s[12] = cs_012 as usize; s[13] = cs_013 as usize; s[14] = cs_014 as usize; s[15] = cs_015 as usize;
        s[16] = cs_016 as usize; s[17] = cs_017 as usize; s[18] = cs_018 as usize; s[19] = cs_019 as usize;
        s[20] = cs_020 as usize; s[21] = cs_021 as usize; s[22] = cs_022 as usize; s[23] = cs_023 as usize;
        s[24] = cs_024 as usize; s[25] = cs_025 as usize; s[26] = cs_026 as usize; s[27] = cs_027 as usize;
        s[28] = cs_028 as usize; s[29] = cs_029 as usize; s[30] = cs_030 as usize; s[31] = cs_031 as usize;
        s[32] = cs_032 as usize; s[33] = cs_033 as usize; s[34] = cs_034 as usize; s[35] = cs_035 as usize;
        s[36] = cs_036 as usize; s[37] = cs_037 as usize; s[38] = cs_038 as usize; s[39] = cs_039 as usize;
        s[40] = cs_040 as usize; s[41] = cs_041 as usize; s[42] = cs_042 as usize; s[43] = cs_043 as usize;
        s[44] = cs_044 as usize; s[45] = cs_045 as usize; s[46] = cs_046 as usize; s[47] = cs_047 as usize;
        s[48] = cs_048 as usize; s[49] = cs_049 as usize; s[50] = cs_050 as usize; s[51] = cs_051 as usize;
        s[52] = cs_052 as usize;
        s[53] = ctx_clear_dsv as usize;    // float depth in XMM3!
        s[54] = cs_054 as usize;
        s[55] = ctx_set_min_lod as usize;  // float min_lod in XMM2!
        s[56] = ctx_get_min_lod as usize;  // float return in XMM0!
        s[57] = cs_057 as usize; s[58] = cs_058 as usize; s[59] = cs_059 as usize; s[60] = cs_060 as usize;
        s[61] = cs_061 as usize; s[62] = cs_062 as usize; s[63] = cs_063 as usize; s[64] = cs_064 as usize;
        s[65] = cs_065 as usize; s[66] = cs_066 as usize; s[67] = cs_067 as usize; s[68] = cs_068 as usize;
        s[69] = cs_069 as usize; s[70] = cs_070 as usize; s[71] = cs_071 as usize; s[72] = cs_072 as usize;
        s[73] = cs_073 as usize; s[74] = cs_074 as usize; s[75] = cs_075 as usize; s[76] = cs_076 as usize;
        s[77] = cs_077 as usize; s[78] = cs_078 as usize; s[79] = cs_079 as usize; s[80] = cs_080 as usize;
        s[81] = cs_081 as usize; s[82] = cs_082 as usize; s[83] = cs_083 as usize; s[84] = cs_084 as usize;
        s[85] = cs_085 as usize; s[86] = cs_086 as usize; s[87] = cs_087 as usize; s[88] = cs_088 as usize;
        s[89] = cs_089 as usize; s[90] = cs_090 as usize; s[91] = cs_091 as usize; s[92] = cs_092 as usize;
        s[93] = cs_093 as usize; s[94] = cs_094 as usize; s[95] = cs_095 as usize; s[96] = cs_096 as usize;
        s[97] = cs_097 as usize; s[98] = cs_098 as usize; s[99] = cs_099 as usize; s[100] = cs_100 as usize;
        s[101] = cs_101 as usize; s[102] = cs_102 as usize; s[103] = cs_103 as usize; s[104] = cs_104 as usize;
        s[105] = cs_105 as usize; s[106] = cs_106 as usize; s[107] = cs_107 as usize; s[108] = cs_108 as usize;
        s[109] = cs_109 as usize; s[110] = cs_110 as usize; s[111] = cs_111 as usize; s[112] = cs_112 as usize;
        s[113] = cs_113 as usize; s[114] = cs_114 as usize;
        s[115] = cs_115 as usize; s[116] = cs_116 as usize; s[117] = cs_117 as usize; s[118] = cs_118 as usize;
        s[119] = cs_119 as usize; s[120] = cs_120 as usize; s[121] = cs_121 as usize; s[122] = cs_122 as usize;
        s[123] = cs_123 as usize; s[124] = cs_124 as usize; s[125] = cs_125 as usize; s[126] = cs_126 as usize;
        s[127] = cs_127 as usize; s[128] = cs_128 as usize; s[129] = cs_129 as usize; s[130] = cs_130 as usize;
        s[131] = cs_131 as usize; s[132] = cs_132 as usize; s[133] = cs_133 as usize;
        s[134] = cs_x134 as usize; s[135] = cs_x135 as usize; s[136] = cs_x136 as usize;
        s[137] = cs_x137 as usize; s[138] = cs_x138 as usize; s[139] = cs_x139 as usize;
        s[140] = cs_x140 as usize; s[141] = cs_x141 as usize; s[142] = cs_x142 as usize;
        s[143] = cs_x143 as usize; s[144] = cs_x144 as usize; s[145] = cs_x145 as usize;
        s[146] = cs_x146 as usize; s[147] = cs_x147 as usize; s[148] = cs_x148 as usize;
        s[149] = cs_x149 as usize;
        s
    })
}

unsafe fn wrap_context_std(raw_ctx: *mut c_void, dev_wrapper: *mut c_void) -> *mut c_void {
    // Upgrade to ID3D11DeviceContext1 so slots 115..133 are valid on the underlying PC vtable.
    let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(raw_ctx, 0));
    let mut ctx1: *mut c_void = ptr::null_mut();
    let inner = if qi(raw_ctx, &IID_ID3D11_CONTEXT1, &mut ctx1) >= 0 && !ctx1.is_null() {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(pc_slot(raw_ctx, 2));
        rel(raw_ctx);
        ctx1
    } else {
        raw_ctx
    };
    Box::into_raw(Box::new(D3D11ContextStdObj {
        vtbl: context_std_vtbl(),
        refs: AtomicU32::new(1),
        abi_v2: 2,
        dev_wrapper,
        inner,
    })) as *mut c_void
}

unsafe extern "system" fn dev_create_deferred_ctx_std(
    this: *mut c_void,
    _flags: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *mut D3D11DeviceXObj);
    let f: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(obj.inner, 27));
    let mut pc_ctx: *mut c_void = ptr::null_mut();
    let hr = f(obj.inner, 0, if out.is_null() { ptr::null_mut() } else { &mut pc_ctx });
    if !out.is_null() {
        *out = if hr >= 0 && !pc_ctx.is_null() { wrap_context_std(pc_ctx, this) } else { ptr::null_mut() };
    }
    hr
}

// ---------------------------------------------------------------------------------------
// Early Xbox One ERA `d3d11.dll` `ID3D11DeviceX` (88671610-712e-4f1e-84ab-01b5948bd373):
// inherits directly from `IUnknown`, with `CreatePlacementTexture2D` at slot 11 (`+0x58`).
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct D3D11DeviceXEarlyObj {
    vtbl: *const [usize; 32],
    refs: AtomicU32,
    _pad: u32,
    dev_wrapper: *mut c_void,
}

unsafe extern "system" fn devx_early_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IGRAPHICS_UNKNOWN || g == IID_ID3D11_PERF_DEVICEX {
        devx_early_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    let obj = &*(this as *const D3D11DeviceXEarlyObj);
    dev_qi(obj.dev_wrapper, riid, ppv)
}

unsafe extern "system" fn devx_early_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut D3D11DeviceXEarlyObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn devx_early_release(this: *mut c_void) -> u32 {
    let obj = this as *mut D3D11DeviceXEarlyObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        dev_release((*obj).dev_wrapper);
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn devx_early_get_imm_ctx(this: *mut c_void, out: *mut *mut c_void) {
    let obj = &*(this as *const D3D11DeviceXEarlyObj);
    dev_get_immediate_ctx(obj.dev_wrapper, out);
}

unsafe extern "system" fn devx_early_create_def_ctx(this: *mut c_void, flags: u32, out: *mut *mut c_void) -> HRESULT {
    let obj = &*(this as *const D3D11DeviceXEarlyObj);
    dev_create_deferred_ctx_std(obj.dev_wrapper, flags, out)
}

unsafe extern "system" fn devx_early_create_placement_buf(
    this: *mut c_void,
    desc: *const D3D11_BUFFER_DESC,
    va: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *const D3D11DeviceXEarlyObj);
    dev_create_placement_buffer(obj.dev_wrapper, desc, va, out)
}

#[derive(Clone, Copy)]
struct Gcn2dParams {
    num_pipes: usize,
    pipe_bits: usize,
    banks: usize,
    bank_bits: usize,
    bank_w: usize,
    bank_h: usize,
    macro_w: usize,
    macro_h: usize,
}

#[inline(always)]
fn gcn_2d_params(bpe: usize) -> Gcn2dParams {
    // Xbox One (AMD Sea Islands / GFX7) 4-pipe P4_16x16, 8-bank macro-tile configuration.
    let (bank_w, bank_h, aspect): (usize, usize, usize) = match bpe {
        1 => (1, 4, 4),
        2 => (1, 2, 4),
        _ => (1, 1, 2),
    };
    let num_pipes = 4usize;
    let pipe_bits = 2usize;
    let banks = 8usize;
    let bank_bits = 3usize;
    let macro_w = (8 * bank_w * num_pipes) * aspect;
    let macro_h = (8 * bank_h * banks) / aspect;
    Gcn2dParams {
        num_pipes,
        pipe_bits,
        banks,
        bank_bits,
        bank_w,
        bank_h,
        macro_w,
        macro_h,
    }
}

/// Exact AMD CIK (Sea Islands / GFX7) `EgBasedLib::ComputeSurfaceAddrFromCoordMacroTiled`
/// for `XG_TILE_MODE_2D_THIN_1` (14, non-displayable 8×8 Morton micro-tile, `P4_16x16`, 8 banks).
#[inline(always)]
fn gcn_2d_thin1_offset(x: usize, y: usize, pitch_elems: usize, bpe: usize, p: &Gcn2dParams) -> usize {
    // Non-displayable 8×8 micro-tile Morton index (x0, y0, x1, y1, x2, y2)
    let elem_idx = (x & 1)
        | ((y & 1) << 1)
        | (((x >> 1) & 1) << 2)
        | (((y >> 1) & 1) << 3)
        | (((x >> 2) & 1) << 4)
        | (((y >> 2) & 1) << 5);
    let elem_off = elem_idx * bpe;
    let micro_bytes = 64 * bpe;

    // ADDR_PIPECFG_P4_16x16
    let p0 = ((x >> 3) ^ (y >> 3) ^ (x >> 4)) & 1;
    let p1 = ((x >> 4) ^ (y >> 4)) & 1;
    let pipe = p0 | (p1 << 1);

    let tx = (x >> 3) / (p.bank_w * p.num_pipes);
    let ty = (y >> 3) / p.bank_h;
    let b0 = (tx & 1) ^ ((ty >> 2) & 1);
    let b1 = ((tx >> 1) & 1) ^ ((ty >> 1) & 1) ^ ((ty >> 2) & 1);
    let b2 = ((tx >> 2) & 1) ^ (ty & 1);
    let bank = b0 | (b1 << 1) | (b2 << 2);

    let macro_tile_bytes = (micro_bytes * (p.macro_w >> 3) * (p.macro_h >> 3)) / (p.num_pipes * p.banks);
    let macros_per_row = pitch_elems / p.macro_w;
    let mx = x / p.macro_w;
    let my = y / p.macro_h;
    let macro_tile_off = (my * macros_per_row + mx) * macro_tile_bytes;

    let tile_row = (y >> 3) % p.bank_h;
    let tile_col = ((x >> 3) / p.num_pipes) % p.bank_w;
    let tile_off = (tile_row * p.bank_w + tile_col) * micro_bytes;

    let total_off = macro_tile_off + elem_off + tile_off;
    let pi_off = total_off & 0xFF;
    let hi_off = total_off >> 8;
    pi_off | (pipe << 8) | (bank << (8 + p.pipe_bits)) | (hi_off << (8 + p.pipe_bits + p.bank_bits))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gcn2dMipLayout {
    offset: usize,
    pitch_elems: usize,
    height_elems: usize,
    is_2d: bool,
}

/// Computes per-mip offsets, element pitches, element heights, and 2D/1D tiling mode for an
/// Xbox One GCN thin texture surface. Pass no macro-tile parameters for a chain
/// that starts in 1D mode.
///
/// On AMD Sea Islands (GFX7 / CIK), mip 0 is always 2D-macro-tiled with its width padded to a
/// multiple of `macro_w` (`pitch0`). Smaller mip levels (`m >= 1`) transition to `1D_THIN` once
/// `mw < macro_w || mh < macro_h`, and their element pitch inherits `pitch0 >> m` (clamped to
/// `max(mw, 8)` and aligned to 8 elements) rather than shrinking directly to `align8(mw)`.
fn gcn_thin_mip_chain(
    width: u32,
    height: u32,
    mips: usize,
    array_sz: usize,
    blk_dim: usize,
    bpe: usize,
    p2d: Option<&Gcn2dParams>,
) -> (Vec<Gcn2dMipLayout>, usize) {
    let (macro_w, macro_h) = p2d.map_or((8, 8), |p| (p.macro_w, p.macro_h));
    let bw0 = (width.max(1) as usize + blk_dim - 1) / blk_dim;
    let pitch0 = (bw0 + macro_w - 1) & !(macro_w - 1);
    let macro_align = (macro_w * macro_h * bpe).max(256);
    let mut out = Vec::with_capacity(mips);
    let mut cur = 0usize;
    for m in 0..mips {
        let mw = ((width >> m).max(1) as usize + blk_dim - 1) / blk_dim;
        let mh = ((height >> m).max(1) as usize + blk_dim - 1) / blk_dim;
        let is_2d = p2d.is_some() && (m == 0 || (mw >= macro_w && mh >= macro_h));
        let align = if is_2d { macro_align } else { 256 };
        cur = (cur + align - 1) & !(align - 1);
        let offset = cur;
        let (pw, ph) = if is_2d {
            (
                (mw + macro_w - 1) & !(macro_w - 1),
                (mh + macro_h - 1) & !(macro_h - 1),
            )
        } else {
            let pw_base = (pitch0 >> m).max(mw);
            (((pw_base + 7) & !7).max(8), ((mh + 7) & !7).max(8))
        };
        out.push(Gcn2dMipLayout {
            offset,
            pitch_elems: pw,
            height_elems: ph,
            is_2d,
        });
        cur += pw * ph * bpe * array_sz;
    }
    (out, cur)
}

// A 4x4 Morton square occupies at most one 256-byte pipe interleave
// with 8- or 16-byte elements. Each row has two contiguous pairs.
// Compute the pipe, bank and face rotation just once per square.
fn detile_2d_squares<const BPE: usize>(
    dst: &mut [u8], src: &[u8], pitch: usize, bw: usize, bh: usize, p: &Gcn2dParams, rotation: usize,
) {
    for y in (0..bh).step_by(4) {
        for x in (0..bw).step_by(4) {
            let offset = gcn_2d_thin1_offset(x, y, pitch, BPE, p) ^ rotation;
            let block = &src[offset..offset + 16 * BPE];
            for (row, first) in [0, 2, 8, 10].into_iter().enumerate() {
                let d = ((y + row) * bw + x) * BPE;
                let line = &mut dst[d..d + 4 * BPE];
                line[..2 * BPE].copy_from_slice(&block[first * BPE..(first + 2) * BPE]);
                line[2 * BPE..].copy_from_slice(&block[(first + 4) * BPE..(first + 6) * BPE]);
            }
        }
    }
}

fn detile_thin_mip(
    out_buf: &mut [u8], src: &[u8], slice_base: usize, mip: Gcn2dMipLayout,
    bw: usize, bh: usize, bpe: usize, p2d: &Gcn2dParams, face: usize,
) {
    let row_pitch = bw * bpe;
    if mip.is_2d {
        // The bank rotation advances by (numBanks / 2 - 1) per face.
        let bank = (face * (p2d.banks / 2 - 1)) & (p2d.banks - 1);
        let rotation = bank << (8 + p2d.pipe_bits);
        if bw % 4 == 0 && bh % 4 == 0 && matches!(bpe, 8 | 16) {
            let size = mip.pitch_elems * mip.height_elems * bpe;
            if let Some(data) = src.get(slice_base..).and_then(|s| s.get(..size)) {
                if bpe == 8 {
                    detile_2d_squares::<8>(out_buf, data, mip.pitch_elems, bw, bh, p2d, rotation);
                } else {
                    detile_2d_squares::<16>(out_buf, data, mip.pitch_elems, bw, bh, p2d, rotation);
                }
                return;
            }
        }
        for y in 0..bh {
            for x in 0..bw {
                let s_off =
                    slice_base + (gcn_2d_thin1_offset(x, y, mip.pitch_elems, bpe, p2d) ^ rotation);
                if s_off + bpe <= src.len() {
                    let d_off = y * row_pitch + x * bpe;
                    out_buf[d_off..d_off + bpe]
                        .copy_from_slice(&src[s_off..s_off + bpe]);
                }
            }
        }
    } else {
        let tiles_per_row = mip.pitch_elems >> 3;
        for y in 0..bh {
            for x in 0..bw {
                let micro_idx = (x & 1)
                    | ((y & 1) << 1)
                    | (((x >> 1) & 1) << 2)
                    | (((y >> 1) & 1) << 3)
                    | (((x >> 2) & 1) << 4)
                    | (((y >> 2) & 1) << 5);
                let tile_idx = (y >> 3) * tiles_per_row + (x >> 3);
                let s_off = slice_base + (tile_idx * 64 + micro_idx) * bpe;
                if s_off + bpe <= src.len() {
                    let d_off = y * row_pitch + x * bpe;
                    out_buf[d_off..d_off + bpe]
                        .copy_from_slice(&src[s_off..s_off + bpe]);
                }
            }
        }
    }
}

/// Detiles an Xbox One GCN placement 2D texture (LINEAR=8, 1D_THIN=13, 2D_THIN_1=14) into
/// linear `D3D11_SUBRESOURCE_DATA` buffers for PC `ID3D11Device::CreateTexture2D`.
unsafe fn build_detiled_subresources(
    d: &D3D11_TEXTURE2D_DESC,
    tile_mode: u32,
    va: *const c_void,
) -> Option<(Vec<Vec<u8>>, Vec<D3D11_SUBRESOURCE_DATA>)> {
    if va.is_null() {
        return None;
    }
    let avail = readable_cpu_bytes(va);
    if avail == 0 {
        return None;
    }
    let (elem_log2, blk_dim) = crate::hle::xg::element(d.Format.0 as u32)?;
    let bpe = 1usize << elem_log2;
    let blk_dim = blk_dim as usize;
    let array_sz = d.ArraySize.max(1) as usize;
    let max_mips = ((d.Width.max(d.Height).max(1) as f64).log2().floor() as u32) + 1;
    let mips = if d.MipLevels == 0 { max_mips } else { d.MipLevels.min(max_mips) } as usize;
    // GCN stores a compressed cube mip-major, with two padding slices after
    // the six faces. Only the six actual faces are D3D11 subresources.
    let cube = d.MiscFlags & 0x4 != 0 && array_sz == 6 && blk_dim == 4;
    let row_bytes = (d.Width as usize)
        .next_multiple_of(32)
        .saturating_mul(bpe)
        .next_multiple_of(256);
    let array_slots = if cube { 8 } else { array_sz };
    let span = row_bytes
        .saturating_mul((d.Height as usize).next_multiple_of(32))
        .saturating_mul(array_slots)
        .saturating_mul(2);
    memexport::before_cpu_read(va as usize, span.min(avail));
    let src = std::slice::from_raw_parts(va as *const u8, avail);

    let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(array_sz * mips);
    let mut subs: Vec<D3D11_SUBRESOURCE_DATA> = Vec::with_capacity(array_sz * mips);

    let thin = tile_mode == 14 || (tile_mode == 13 && cube);
    let xg_tex = if tile_mode != 8 && !thin {
        let mut d12 = [0u8; 0x38];
        d12[0x00..0x04].copy_from_slice(&3u32.to_le_bytes()); // TEXTURE2D
        d12[0x10..0x18].copy_from_slice(&(d.Width.max(1) as u64).to_le_bytes());
        d12[0x18..0x1C].copy_from_slice(&d.Height.max(1).to_le_bytes());
        d12[0x1C..0x1E].copy_from_slice(&(array_sz as u16).to_le_bytes());
        d12[0x1E..0x20].copy_from_slice(&(mips as u16).to_le_bytes());
        d12[0x20..0x24].copy_from_slice(&(d.Format.0 as u32).to_le_bytes());
        d12[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        if tile_mode == 13 {
            d12[0x2C..0x30].copy_from_slice(&0x10Du32.to_le_bytes());
        }
        crate::hle::xg::Texture::new(&d12).ok()
    } else {
        None
    };

    let p2d = gcn_2d_params(bpe);
    let thin_mips = if thin {
        let slices = if cube { 8 } else { array_sz };
        gcn_thin_mip_chain(d.Width, d.Height, mips, slices, blk_dim, bpe, (tile_mode == 14).then_some(&p2d)).0
    } else {
        Vec::new()
    };

    let mut linear_off = 0usize;
    for slice in 0..array_sz {
        for m in 0..mips {
            let w_px = (d.Width >> m).max(1) as usize;
            let h_px = (d.Height >> m).max(1) as usize;
            let bw = (w_px + blk_dim - 1) / blk_dim;
            let bh = (h_px + blk_dim - 1) / blk_dim;
            let row_pitch = bw * bpe;
            let slice_bytes = row_pitch * bh;
            let mut out_buf = vec![0u8; slice_bytes];

            if tile_mode == 8 {
                let src_pitch = (row_pitch + 255) & !255;
                for y in 0..bh {
                    let s_off = linear_off + y * src_pitch;
                    if s_off + row_pitch <= src.len() {
                        out_buf[y * row_pitch..(y + 1) * row_pitch]
                            .copy_from_slice(&src[s_off..s_off + row_pitch]);
                    }
                }
                linear_off += src_pitch * bh;
            } else if thin {
                let mip = thin_mips[m];
                let slice_base = mip.offset + slice * mip.pitch_elems * mip.height_elems * bpe;
                let face = if cube { slice } else { 0 };
                detile_thin_mip(&mut out_buf, src, slice_base, mip, bw, bh, bpe, &p2d, face);
            } else if let Some(ref tex) = xg_tex {
                for y in 0..bh {
                    for x in 0..bw {
                        let s_off = tex.element_offset(m, x, y, slice) as usize;
                        if s_off + bpe <= src.len() {
                            let d_off = y * row_pitch + x * bpe;
                            out_buf[d_off..d_off + bpe].copy_from_slice(&src[s_off..s_off + bpe]);
                        }
                    }
                }
            }

            subs.push(D3D11_SUBRESOURCE_DATA {
                pSysMem: out_buf.as_ptr() as *const c_void,
                SysMemPitch: row_pitch as u32,
                SysMemSlicePitch: slice_bytes as u32,
            });
            bufs.push(out_buf);
        }
    }
    Some((bufs, subs))
}

unsafe extern "system" fn devx_early_create_placement_tex2d(
    this: *mut c_void,
    desc: *const D3D11_TEXTURE2D_DESC,
    tile_mode: u32,
    pitch: u32,
    va: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *const D3D11DeviceXEarlyObj);
    let mut d = *desc;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.CPUAccessFlags = 0;
    let detiled = build_detiled_subresources(&d, tile_mode, va);
    let init_ptr = detiled
        .as_ref()
        .map(|(_, s)| s.as_ptr() as *const c_void)
        .unwrap_or(ptr::null());
    let mut hr = dev_create_tex2d(obj.dev_wrapper, &d, init_ptr, out);
    if hr < 0 && !init_ptr.is_null() {
        hr = dev_create_tex2d(obj.dev_wrapper, &d, ptr::null(), out);
    }
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_info!(
            "d3d11x: EarlyDeviceX::CreatePlacementTexture2D({}x{}, mips={}, arr={}, fmt={:?}, tile={tile_mode}, pitch={pitch}, va={:#x}, detiled={}) -> hr={:#x}",
            d.Width, d.Height, d.MipLevels, d.ArraySize, d.Format, va as usize, detiled.is_some(), hr as u32
        );
    }
    hr
}

unsafe extern "system" fn devx_early_create_placement_tex1d(
    this: *mut c_void,
    desc: *const D3D11_TEXTURE1D_DESC,
    _tile_mode: u32,
    _pitch: u32,
    _va: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *const D3D11DeviceXEarlyObj);
    dev_create_tex1d(obj.dev_wrapper, desc, ptr::null(), out)
}

unsafe extern "system" fn devx_early_create_placement_tex3d(
    this: *mut c_void,
    desc: *const D3D11_TEXTURE3D_DESC,
    _tile_mode: u32,
    _pitch: u32,
    _va: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *const D3D11DeviceXEarlyObj);
    dev_create_tex3d(obj.dev_wrapper, desc, ptr::null(), out)
}

macro_rules! devx_early_stub {
    ($name:ident, $slot:expr) => {
        unsafe extern "system" fn $name(_this: *mut c_void, a1: usize, a2: usize, a3: usize) -> HRESULT {
            static N: AtomicU32 = AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("d3d11x: EarlyDeviceX::slot[{}]({:#x}, {:#x}, {:#x}) stubbed", $slot, a1, a2, a3);
            }
            S_OK
        }
    };
}

devx_early_stub!(de_s05, 5); devx_early_stub!(de_s06, 6); devx_early_stub!(de_s07, 7); devx_early_stub!(de_s08, 8);
devx_early_stub!(de_s13, 13); devx_early_stub!(de_s14, 14); devx_early_stub!(de_s15, 15); devx_early_stub!(de_s16, 16);
devx_early_stub!(de_s17, 17); devx_early_stub!(de_s18, 18); devx_early_stub!(de_s19, 19); devx_early_stub!(de_s20, 20);

fn device_x_early_vtbl() -> &'static [usize; 32] {
    static V: std::sync::OnceLock<[usize; 32]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [de_s20 as usize; 32];
        s[0] = devx_early_qi as usize;
        s[1] = devx_early_add_ref as usize;
        s[2] = devx_early_release as usize;
        s[3] = devx_early_get_imm_ctx as usize;
        s[4] = devx_early_create_def_ctx as usize;
        s[5] = de_s05 as usize; s[6] = de_s06 as usize; s[7] = de_s07 as usize; s[8] = de_s08 as usize;
        s[9] = devx_early_create_placement_buf as usize;
        s[10] = devx_early_create_placement_tex1d as usize;
        s[11] = devx_early_create_placement_tex2d as usize;
        s[12] = devx_early_create_placement_tex3d as usize;
        s[13] = de_s13 as usize; s[14] = de_s14 as usize; s[15] = de_s15 as usize; s[16] = de_s16 as usize;
        s[17] = de_s17 as usize; s[18] = de_s18 as usize; s[19] = de_s19 as usize;
        s
    })
}

fn device_std_vtbl() -> &'static [usize; 90] {
    static V: std::sync::OnceLock<[usize; 90]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [dev_x82 as usize; 90];
        s[0] = dev_qi as usize;
        s[1] = dev_add_ref as usize;
        s[2] = dev_release as usize;
        s[3] = dev_create_buffer as usize;
        s[4] = dev_create_tex1d as usize;
        s[5] = dev_create_tex2d as usize;
        s[6] = dev_create_tex3d as usize;
        s[7] = dev_create_srv as usize;
        s[8] = dev_create_uav as usize;
        s[9] = dev_create_rtv as usize;
        s[10] = dev_create_dsv as usize;
        s[11] = dev_create_input_layout as usize;
        s[12] = dev_create_vs as usize;
        s[13] = dev_create_gs as usize;
        s[14] = dev_s14 as usize;
        s[15] = dev_create_ps as usize;
        s[16] = dev_create_hs as usize;
        s[17] = dev_create_ds as usize;
        s[18] = dev_create_cs as usize;
        s[19] = dev_s19 as usize;
        s[20] = dev_create_blend as usize;
        s[21] = dev_create_dss as usize;
        s[22] = dev_create_rs as usize;
        s[23] = dev_create_sampler as usize;
        s[24] = dev_create_query as usize;
        s[25] = dev_create_predicate as usize;
        s[26] = dev_create_counter as usize;
        s[27] = dev_create_deferred_ctx_std as usize;
        s[28] = dev_s28 as usize; s[29] = dev_s29 as usize; s[30] = dev_s30 as usize;
        s[31] = dev_s31 as usize; s[32] = dev_s32 as usize; s[33] = dev_s33 as usize;
        s[34] = dev_s34 as usize; s[35] = dev_s35 as usize; s[36] = dev_s36 as usize;
        // Standard PC ID3D11Device (no SetPrivateDataInterfaceGraphics):
        // 37=GetFeatureLevel, 38=GetCreationFlags, 39=GetDeviceRemovedReason,
        // 40=GetImmediateContext, 41=SetExceptionMode, 42=GetExceptionMode
        s[37] = dev_s38 as usize;
        s[38] = dev_s39 as usize;
        s[39] = dev_s40 as usize;
        s[40] = dev_get_immediate_ctx as usize;
        s[41] = dev_s42 as usize;
        s[42] = dev_s43 as usize;
        // ID3D11Device1 (43..49)
        s[43] = dev_get_immediate_ctx as usize;
        s[44] = dev_create_deferred_ctx_std as usize;
        s[45] = dev_x46 as usize;
        s[46] = dev_x47 as usize;
        s[47] = dev_x48 as usize;
        s[48] = dev_x49 as usize;
        s[49] = dev_x50 as usize;
        s
    })
}

unsafe fn make_wrapped_std_device_and_context(
    dev: ID3D11Device,
    ctx: ID3D11DeviceContext,
) -> (*mut c_void, *mut c_void) {
    let raw_dev = dev.into_raw();
    let raw_ctx = ctx.into_raw();
    let dev_box = Box::into_raw(Box::new(D3D11DeviceXObj {
        vtbl: device_std_vtbl(),
        refs: AtomicU32::new(2),
        abi_v2: 0,
        magic: DEVICE_WRAPPER_MAGIC,
        inner: raw_dev,
        ctx_wrapper: ptr::null_mut(),
    }));
    let ctx_wrap = wrap_context_std(raw_ctx, dev_box as *mut c_void);
    ctx_add_ref(ctx_wrap);
    (*dev_box).ctx_wrapper = ctx_wrap;
    let _ = LAST_DEV_WRAPPER.compare_exchange(0, dev_box as usize, Ordering::AcqRel, Ordering::Acquire);
    (dev_box as *mut c_void, ctx_wrap)
}

pub unsafe extern "system" fn D3D11XCreateDeviceX(
    pParameters: *const D3D11X_CREATE_DEVICE_PARAMETERS,
    ppDevice: *mut *mut c_void,
    ppImmediateContext: *mut *mut c_void,
) -> HRESULT {
    let ver = if pParameters.is_null() { 0 } else { (*pParameters).Version };
    let flags = if pParameters.is_null() { 0 } else { (*pParameters).Flags };
    let v2 = ver >= 0x20000;
    D3D11_STD_ABI.store(false, Ordering::Release);
    D3D11X_ABI_V2.store(v2, Ordering::Release);
    crate::xlog_info!(
        "d3d11x: D3D11XCreateDeviceX(version={ver:#x}, flags={flags:#x}) -> ABI {}",
        if v2 { "v2+ (6.2.13346+, m_Function @ +0x3D0)" } else { "v1 (6.2.11064..11294, m_Function @ +0x1A8)" }
    );
    let _ = crate::hle::era_winrt::ensure_era_window();
    match create_pc_d3d11_device(ptr::null_mut()) {
        Ok((dev, ctx)) => {
            let (dev_wrap, ctx_wrap) = make_wrapped_device_and_context(dev, ctx);
            if !ppDevice.is_null() {
                *ppDevice = dev_wrap;
            }
            if !ppImmediateContext.is_null() {
                *ppImmediateContext = ctx_wrap;
            }
            crate::xlog_info!(
                "d3d11x: created ID3D11DeviceX={:#x}, ID3D11DeviceContextX={:#x} (m_Function @ +{})",
                dev_wrap as usize, ctx_wrap as usize,
                if v2 { "0x3D0" } else { "0x1A8" }
            );
            S_OK
        }
        Err(hr) => {
            crate::xlog_error!("d3d11x: D3D11CreateDevice failed: {hr:#x}");
            hr
        }
    }
}

pub unsafe extern "system" fn D3D11CreateDevice_era(
    _adapter: *mut c_void,
    _driver_type: u32,
    _software: *mut c_void,
    flags: u32,
    _levels: *const u32,
    _num_levels: u32,
    sdk_version: u32,
    ppDevice: *mut *mut c_void,
    pFeatureLevel: *mut D3D_FEATURE_LEVEL,
    ppImmediateContext: *mut *mut c_void,
) -> HRESULT {
    // Xbox One XDK `d3d11_x.h` defines `D3D11_SDK_VERSION` as `0x1xxxx` (ABI v1) or `0x2xxxx`
    // (ABI v2+, `m_Function` @ `+0x3D0`), whereas standard PC / early-ERA `d3d11.h` passes `7`.
    if sdk_version >= 0x10000 {
        let v2 = sdk_version >= 0x20000;
        D3D11_STD_ABI.store(false, Ordering::Release);
        D3D11X_ABI_V2.store(v2, Ordering::Release);
        crate::xlog_info!(
            "d3d11x: D3D11CreateDevice(flags={flags:#x}, sdk={sdk_version:#x}) -> XDK ABI {}",
            if v2 { "v2+ (m_Function @ +0x3D0)" } else { "v1 (m_Function @ +0x1A8)" }
        );
        let _ = crate::hle::era_winrt::ensure_era_window();
        return match create_pc_d3d11_device(pFeatureLevel) {
            Ok((dev, ctx)) => {
                let (dev_wrap, ctx_wrap) = make_wrapped_device_and_context(dev, ctx);
                if !ppDevice.is_null() {
                    *ppDevice = dev_wrap;
                }
                if !ppImmediateContext.is_null() {
                    *ppImmediateContext = ctx_wrap;
                }
                crate::xlog_info!(
                    "d3d11x: created ID3D11DeviceX={:#x}, ID3D11DeviceContextX={:#x} (m_Function @ +{})",
                    dev_wrap as usize,
                    ctx_wrap as usize,
                    if v2 { "0x3D0" } else { "0x1A8" }
                );
                S_OK
            }
            Err(hr) => hr,
        };
    }
    D3D11_STD_ABI.store(true, Ordering::Release);
    D3D11X_ABI_V2.store(false, Ordering::Release);
    crate::xlog_info!("d3d11x: D3D11CreateDevice(flags={flags:#x}, sdk={sdk_version}) -> std 0-shift PC D3D11/DXGI ABI");
    let _ = crate::hle::era_winrt::ensure_era_window();
    match create_pc_d3d11_device(pFeatureLevel) {
        Ok((dev, ctx)) => {
            let (dev_wrap, ctx_wrap) = make_wrapped_std_device_and_context(dev, ctx);
            if !ppDevice.is_null() {
                *ppDevice = dev_wrap;
            }
            if !ppImmediateContext.is_null() {
                *ppImmediateContext = ctx_wrap;
            }
            crate::xlog_info!(
                "d3d11x: created std ID3D11Device={:#x}, ID3D11DeviceContext={:#x}",
                dev_wrap as usize, ctx_wrap as usize
            );
            S_OK
        }
        Err(hr) => hr,
    }
}

pub unsafe extern "system" fn DXGIXPresentArray(
    sync_interval: u32,
    _present_immediate_threshold: u32,
    flags: u32,
    num_swap_chains: u32,
    pp_swap_chains: *const *mut c_void,
    p_present_params: *const c_void,
) -> HRESULT {
    tex_watch::on_frame();
    crate::hle::era_winrt::pump_era_messages();
    if pp_swap_chains.is_null() || num_swap_chains == 0 {
        return S_OK;
    }
    // A blocked blit or Present still owns this frame, even when no more
    // software lists arrive. Count concurrent callers across swap chains.
    // If another caller acquires a sequence number as we enter, leave
    // notification delivery to the ticker.
    let prior = PRESENT_SEQUENCE.load(Ordering::Relaxed);
    let first = PRESENTS_IN_FLIGHT.fetch_add(1, Ordering::Relaxed) == 0;
    let c = PRESENT_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    if c < 5 {
        crate::xlog_info!(
            "d3d11x: DXGIXPresentArray(#{c}, n={num_swap_chains}, sync={sync_interval}, flags={flags:#x}) ENTER [draw={}, drawIdx={}, drawIdxInst={}, fastCB={}, omRT={}, clearRTV={}, map={}/{}, unmap={}]",
            STAT_DRAW.load(Ordering::Relaxed),
            STAT_DRAW_IDX.load(Ordering::Relaxed),
            STAT_DRAW_IDX_INST.load(Ordering::Relaxed),
            STAT_FAST_CB.load(Ordering::Relaxed),
            STAT_OM_RT.load(Ordering::Relaxed),
            STAT_CLEAR_RTV.load(Ordering::Relaxed),
            STAT_MAP_OK.load(Ordering::Relaxed),
            STAT_MAP_ERR.load(Ordering::Relaxed),
            STAT_UNMAP.load(Ordering::Relaxed),
        );
    }
    let mut presented = false;
    let mut result = S_OK;
    for i in 0..num_swap_chains as usize {
        let sc_wrap = *pp_swap_chains.add(i);
        if i == 0 && d3d11_diag_enabled() {
            maybe_dump_proxy_bmp(sc_wrap, c);
            if DIAG_TRACE_ACTIVE.swap(false, Ordering::Relaxed) {
                diag_flush_pass("present");
                crate::xlog_info!(
                    "d3d11x: DIAG frame#{} END slots: s154={} s156={} s158={} s159={}/{} s160={}/{} s199={} s200={} sup1x1={}",
                    c,
                    DIAG_S154.load(Ordering::Relaxed),
                    DIAG_S156.load(Ordering::Relaxed),
                    DIAG_S158.load(Ordering::Relaxed),
                    DIAG_S159.load(Ordering::Relaxed),
                    DIAG_S159_NONNULL.load(Ordering::Relaxed),
                    DIAG_S160.load(Ordering::Relaxed),
                    DIAG_S160_NONNULL.load(Ordering::Relaxed),
                    DIAG_S199.load(Ordering::Relaxed),
                    DIAG_S200.load(Ordering::Relaxed),
                    DIAG_SUPPRESSED_1X1.load(Ordering::Relaxed),
                );
            }
            if c % 600 == 599 || c == 1049 {
                DIAG_PASS_IDX.store(0, Ordering::Relaxed);
                DIAG_PASS_DRAWS.store(0, Ordering::Relaxed);
                DIAG_PASS_DISPATCH.store(0, Ordering::Relaxed);
                DIAG_DUMP_COUNT.store(0, Ordering::Relaxed);
                DIAG_VIDEO_DUMP_COUNT.store(0, Ordering::Relaxed);
                DIAG_1920_OM_ACTIVE.store(false, Ordering::Relaxed);
                DIAG_VIDEO_OM_ACTIVE.store(false, Ordering::Relaxed);
                crate::xlog_info!("d3d11x: DIAG frame#{} BEGIN", c + 1);
                DIAG_TRACE_ACTIVE.store(true, Ordering::Relaxed);
            }
        }
        let sc = if let Some(obj) = swap_chain_wrapper(sc_wrap) {
            if i == 0 && (c < 10 || c % 60 == 0) {
                drain_info_queue(obj.host.device.as_ptr(), 64);
            }
            match obj.host.get() {
                Ok(sc) => {
                    let params = if !p_present_params.is_null() {
                        let entry = (p_present_params as *const DxgixPresentArrayParams).add(i);
                        if readable_cpu_bytes(entry.cast()) >= std::mem::size_of::<DxgixPresentArrayParams>() {
                            Some(&*entry)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    sc_blit_proxy_to_backbuffer(obj, sc, params);
                    sc
                }
                Err(hr) => {
                    result = hr;
                    break;
                }
            }
        } else {
            sc_wrap
        };
        if !sc.is_null() {
            let present: unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT =
                std::mem::transmute(pc_slot(sc, 8));
            // Never pass Xbox-only DXGIX_PRESENTARRAY flags or out-of-range sync intervals to PC DXGI.
            let hr = present(sc, sync_interval.min(1), 0);
            presented |= hr == S_OK;
            if hr as u32 == 0x887A_0005 {
                let pc_dev = if let Some(obj) = swap_chain_wrapper(sc_wrap) {
                    obj.host.device.as_ptr()
                } else {
                    let dev_wrap = LAST_DEV_WRAPPER.load(Ordering::Acquire) as *mut c_void;
                    unwrap_pc_device(dev_wrap)
                };
                log_device_removed_reason(pc_dev, "DXGIXPresentArray");
            }
            static LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);
            static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let now_ms = ORIGIN.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
            let prev_ms = LAST_LOG_MS.load(Ordering::Relaxed);
            let time_due = now_ms.saturating_sub(prev_ms) >= 5000;
            if c < 5 || c == 60 || c % 300 == 0 || time_due {
                LAST_LOG_MS.store(now_ms, Ordering::Relaxed);
                let dev_wrap = LAST_DEV_WRAPPER.load(Ordering::Acquire) as *mut c_void;
                drain_info_queue(unwrap_pc_device(dev_wrap), 10);
                crate::xlog_info!(
                    "d3d11x: DXGIXPresentArray(#{c}, n={num_swap_chains}, sync={sync_interval}) -> {hr:#x} [draw={}, drawIdx={}, drawIdxInst={}, fastCB={}, fastVB={}, sync={}({}MB), batch={}, cl={}/{}, buf={}, tex={}, shd={}, map={}/{}, presented_before={}]",
                    STAT_DRAW.load(Ordering::Relaxed),
                    STAT_DRAW_IDX.load(Ordering::Relaxed),
                    STAT_DRAW_IDX_INST.load(Ordering::Relaxed),
                    STAT_FAST_CB.load(Ordering::Relaxed),
                    STAT_FAST_VB.load(Ordering::Relaxed),
                    STAT_SYNC_CALLS.load(Ordering::Relaxed),
                    STAT_SYNC_BYTES.load(Ordering::Relaxed) >> 20,
                    STAT_BATCH.load(Ordering::Relaxed),
                    STAT_FINISH_CL.load(Ordering::Relaxed),
                    STAT_EXEC_CL.load(Ordering::Relaxed),
                    STAT_CREATE_BUF.load(Ordering::Relaxed),
                    STAT_CREATE_TEX2D.load(Ordering::Relaxed),
                    STAT_CREATE_SHD.load(Ordering::Relaxed),
                    STAT_MAP_OK.load(Ordering::Relaxed),
                    STAT_MAP_ERR.load(Ordering::Relaxed),
                    super::era_winrt::presented(),
                );
            }
        }
    }
    // A single frame can update multiple swap chains.
    if presented {
        super::era_winrt::note_present();
    }
    let last = PRESENTS_IN_FLIGHT.fetch_sub(1, Ordering::Relaxed) == 1;
    if first && last && presented && prior == c && num_swap_chains == 1 && sync_interval == 1 && is_abi_v2()
        && VLINE_THREAD_STARTED.load(Ordering::Acquire)
    {
        signal_deferred_vline(c);
    }
    result
}

pub unsafe extern "system" fn DXGIXGetFrameStatistics(
    _num_frames: u32,
    p_stats: *mut u8,
) -> HRESULT {
    if !p_stats.is_null() {
        ptr::write_bytes(p_stats, 0, 112);
    }
    S_OK
}

static PRESENTS_IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
static VLINE_SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
static PRESENT_SEQUENCE: AtomicU32 = AtomicU32::new(0);
static VLINE_EVENTS: std::sync::Mutex<Vec<VLineEvent>> = std::sync::Mutex::new(Vec::new());
static VLINE_THREAD_STARTED: AtomicBool = AtomicBool::new(false);

const VLINE_PERIOD: std::time::Duration = std::time::Duration::from_nanos(16_666_667);

#[derive(Clone, Copy, Default)]
struct VLineClock {
    frame: Option<u32>,
    work: u64,
    idle: u8,
    skipped: u8,
    last_signal: Option<std::time::Instant>,
    signalled_on_present: bool,
}

impl VLineClock {
    fn tick(&mut self, frame: u32, work: u64, presenting: bool, now: std::time::Instant) -> bool {
        // A delayed wake can be close to the next tick. Still account for
        // new work on the same frame, but don't consume a new frame's wake.
        let early = self.signalled_on_present
            && self.last_signal.is_some_and(|last| now.duration_since(last) < VLINE_PERIOD);
        if early && self.frame != Some(frame) {
            return false;
        }
        if !self.due(frame, work, presenting) || early {
            return false;
        }
        self.signalled_on_present = false;
        self.last_signal = Some(now);
        true
    }

    fn complete(&mut self, previous: u32, work: u64, now: std::time::Instant) -> bool {
        // Only release a tick withheld during the just-finished frame.
        // Waiting for the next periodic tick adds up to a refresh of latency.
        if self.skipped == 0 || self.frame != Some(previous)
            || !self.last_signal.is_some_and(|last| now.duration_since(last) >= VLINE_PERIOD)
        {
            return false;
        }
        if !self.due(previous.wrapping_add(1), work, false) {
            return false;
        }
        self.signalled_on_present = true;
        self.last_signal = Some(now);
        true
    }

    // At the primary frame boundary a second wake during the same software
    // submission can advance the producer past an unfinished particle list.
    // Coalesce during submission and presentation. If the title waits for
    // an event before presenting, two quiet refreshes restore the idle clock.
    fn due(&mut self, frame: u32, work: u64, presenting: bool) -> bool {
        let new_frame = self.frame != Some(frame);
        self.frame = Some(frame);
        self.idle = if new_frame {
            2
        } else if presenting || self.work != work {
            0
        } else {
            self.idle.saturating_add(1)
        };
        self.work = work;
        // A producer can also keep submitting work while another thread
        // waits for a refresh. Always let a waiter through within eight ticks.
        if frame == 0 || new_frame || self.idle >= 2 || self.skipped >= 7 {
            self.skipped = 0;
            return true;
        }
        self.skipped += 1;
        false
    }
}

struct VLineEvent {
    counter: u32,
    line: u32,
    handle: usize,
    clock: VLineClock,
}

impl VLineEvent {
    fn signal_if(&mut self, due: impl FnOnce(&mut VLineClock) -> bool) -> bool {
        use windows_sys::Win32::Foundation::{GetLastError, ERROR_INVALID_HANDLE};
        use windows_sys::Win32::System::Threading::SetEvent;
        let before = self.clock;
        if !due(&mut self.clock) {
            return true;
        }
        // An unsuccessful SetEvent must not consume a pending notification.
        if unsafe { SetEvent(self.handle as *mut c_void) } == 0 {
            self.clock = before;
            return unsafe { GetLastError() != ERROR_INVALID_HANDLE };
        }
        self.clock.last_signal = Some(std::time::Instant::now());
        true
    }
}

fn signal_deferred_vline(previous: u32) {
    let mut events = VLINE_EVENTS.lock().unwrap();
    if PRESENTS_IN_FLIGHT.load(Ordering::Relaxed) != 0
        || PRESENT_SEQUENCE.load(Ordering::Relaxed) != previous.wrapping_add(1)
    {
        return;
    }
    let work = VLINE_SUBMISSIONS.load(Ordering::Relaxed);
    events.retain_mut(|e| {
        e.counter != 0 || e.line != 0
            || e.signal_if(|clock| clock.complete(previous, work, std::time::Instant::now()))
    });
}

fn ensure_vline_ticker_started() {
    if VLINE_THREAD_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let started = std::thread::Builder::new()
        .name("ucl-d3d11x-vline".into())
        .spawn(|| {
            use std::time::Instant;
            let period = VLINE_PERIOD;
            let mut next = Instant::now() + period;
            loop {
                std::thread::sleep(next.saturating_duration_since(Instant::now()));
                next += period;
                let now = Instant::now();
                if next <= now { next = now + period; }

                // Read the sequence under the same lock as completion and
                // unregister so a late tick cannot replay an older frame.
                let mut events = VLINE_EVENTS.lock().unwrap();
                let frame = PRESENT_SEQUENCE.load(Ordering::Relaxed);
                let work = VLINE_SUBMISSIONS.load(Ordering::Relaxed);
                let presenting = PRESENTS_IN_FLIGHT.load(Ordering::Relaxed) != 0;
                events.retain_mut(|e| {
                    let primary = is_abi_v2() && e.counter == 0 && e.line == 0;
                    e.signal_if(|clock| !primary || clock.tick(frame, work, presenting, Instant::now()))
                });
            }
        });
    if started.is_err() { VLINE_THREAD_STARTED.store(false, Ordering::Release); }
}

pub unsafe extern "system" fn DXGIXSetVLineNotification(
    counter: u32,
    line: u32,
    event: *mut c_void,
) -> HRESULT {
    let ev = event as usize;
    {
        let mut g = VLINE_EVENTS.lock().unwrap();
        g.retain(|e| e.counter != counter);
        if ev != 0 {
            g.push(VLineEvent { counter, line, handle: ev, clock: VLineClock::default() });
        }
    }
    if ev != 0 {
        ensure_vline_ticker_started();
    }
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_info!(
            "d3d11x: DXGIXSetVLineNotification(counter={counter}, line={line}, event={ev:#x}) -> S_OK"
        );
    }
    S_OK
}

pub unsafe extern "system" fn D3DAllocateGraphicsMemory(
    size_in_bytes: usize,
    _alignment_bytes: u64,
    desired_gpu_va: u64,
    _flags: u32,
    pp_address: *mut *mut c_void,
) -> HRESULT {
    if pp_address.is_null() || size_in_bytes == 0 {
        return E_INVALIDARG;
    }
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
    let p = VirtualAlloc(
        desired_gpu_va as *const c_void,
        size_in_bytes,
        MEM_COMMIT | MEM_RESERVE,
        PAGE_READWRITE,
    );
    if p.is_null() {
        return E_OUTOFMEMORY;
    }
    *pp_address = p;
    S_OK
}

pub unsafe extern "system" fn D3DFreeGraphicsMemory(p_address: *mut c_void) -> HRESULT {
    if !p_address.is_null() {
        use windows_sys::Win32::System::Memory::MEM_RELEASE;
        let _ = crate::hle::kernelx::VirtualFree(p_address, 0, MEM_RELEASE);
    }
    S_OK
}

pub unsafe extern "system" fn D3DMapEsramMemory(
    flags: u32,
    va: *mut c_void,
    num_pages: u32,
    page_list: *const u32,
) -> HRESULT {
    if d3d11_diag_enabled() {
        slot_diag::esram(flags, va, num_pages, page_list);
    }
    esram::map(flags, va, num_pages, page_list)
}

pub fn exports() -> Vec<(&'static str, usize)> {
    vec![
        ("D3D11XCreateDeviceX", D3D11XCreateDeviceX as usize),
        ("D3D11CreateDevice", D3D11CreateDevice_era as usize),
        ("DXGIXPresentArray", DXGIXPresentArray as usize),
        ("DXGIXGetFrameStatistics", DXGIXGetFrameStatistics as usize),
        ("DXGIXSetVLineNotification", DXGIXSetVLineNotification as usize),
        ("D3DAllocateGraphicsMemory", D3DAllocateGraphicsMemory as usize),
        ("D3DFreeGraphicsMemory", D3DFreeGraphicsMemory as usize),
        ("D3DMapEsramMemory", D3DMapEsramMemory as usize),
    ]
}

#[cfg(test)]
impl D3D11ContextXV2Obj {
    unsafe fn test_context() -> Self {
        // A byte-zeroed OnceLock or Vec can violate validity invariants.
        let mut ctx = std::mem::MaybeUninit::<Self>::zeroed();
        ptr::addr_of_mut!((*ctx.as_mut_ptr()).mem_export).write(memexport::State::default());
        ptr::addr_of_mut!((*ctx.as_mut_ptr()).export_skip).write(export_skip::State::default());
        ptr::addr_of_mut!((*ctx.as_mut_ptr()).ce_uav_seeds)
            .write(std::array::from_fn(|_| Vec::new()));
        ptr::addr_of_mut!((*ctx.as_mut_ptr()).trident_registers).write(OnceLock::new());
        ptr::addr_of_mut!((*ctx.as_mut_ptr()).index_copy).write(primitives::IndexCopy::default());
        ptr::addr_of_mut!((*ctx.as_mut_ptr()).trident_ib_ring).write(Mutex::new(trident::IbRing::default()));
        ptr::addr_of_mut!((*ctx.as_mut_ptr()).inline_vbs).write(vb_cache::VbCache::default());
        ctx.assume_init()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retired_cache_views_leave_in_order_after_the_cap() {
        let mut views = RetiredViews(VecDeque::new());
        for v in 1..=RETIRED_VIEWS_CAP {
            assert_eq!(views.push(v), None);
        }
        assert_eq!(views.push(1000), Some(1));
        assert_eq!(views.push(1001), Some(2));
        assert_eq!(views.0.len(), RETIRED_VIEWS_CAP);
    }

    #[test]
    fn cached_views_do_not_push_guest_views_out_of_the_quarantine() {
        #[repr(C)]
        struct View { vtbl: *const usize, released: usize }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            (*(this as *mut View)).released += 1;
            0
        }
        unsafe {
            // Both pools are global and may release a view after this test, so all of it is leaked.
            let vtbl = Box::leak(Box::new([0usize, 0, release as usize])).as_ptr();
            let new = || Box::into_raw(Box::new(View { vtbl, released: 0 }));
            let (guest, cached) = (new(), new());
            defer_release_pc_srv(guest.cast());
            for _ in 0..=SRV_QUARANTINE_CAP {
                retire_cached_pc_srv(cached.cast());
            }
            assert!(is_live_pc_srv(guest.cast()));
            assert_eq!((*guest).released, 0);
            assert!((*cached).released >= SRV_QUARANTINE_CAP - RETIRED_VIEWS_CAP);
        }
    }

    #[test]
    fn guest_bytes_hash_sees_every_single_byte_change() {
        // 8 whole words and a tail of 5 bytes.
        let mut bytes: Vec<u8> = (0..69u8).collect();
        let first = guest_bytes_hash(&bytes);
        assert_eq!(guest_bytes_hash(&bytes), first);
        let mut seen = std::collections::HashSet::from([first]);
        for i in 0..bytes.len() {
            for bit in 0..8 {
                bytes[i] ^= 1 << bit;
                assert!(seen.insert(guest_bytes_hash(&bytes)), "byte {i} bit {bit}");
                bytes[i] ^= 1 << bit;
            }
        }
        assert_ne!(guest_bytes_hash(&bytes[..64]), guest_bytes_hash(&bytes[..63]));
        assert_ne!(guest_bytes_hash(&[0; 8]), guest_bytes_hash(&[0; 16]));
    }

    /// `n` words that all differ, with small values as in index and vertex data.
    fn hash_test_words(n: usize) -> Vec<u8> {
        (0..n as u64).flat_map(|i| (i + 1).to_le_bytes()).collect()
    }

    #[test]
    fn guest_bytes_hash_sees_single_byte_changes_in_every_lane_and_the_tail() {
        // 5 blocks of 64 bytes, then one word and 5 bytes.
        let mut bytes = hash_test_words(42);
        bytes.truncate(5 * 64 + 13);
        let mut seen = std::collections::HashSet::from([guest_bytes_hash(&bytes)]);
        for i in 0..bytes.len() {
            for bit in 0..8 {
                bytes[i] ^= 1 << bit;
                assert!(seen.insert(guest_bytes_hash(&bytes)), "byte {i} bit {bit}");
                bytes[i] ^= 1 << bit;
            }
        }
        // The largest size that is still read in full.
        let mut bytes = hash_test_words(262_144 / 8);
        let first = guest_bytes_hash(&bytes);
        for i in [0, 1, 63, 64, 131_071, 131_073, 262_080, 262_143] {
            bytes[i] ^= 1;
            assert_ne!(guest_bytes_hash(&bytes), first, "byte {i}");
            bytes[i] ^= 1;
        }
    }

    #[test]
    fn guest_bytes_hash_sees_swapped_blocks_and_lanes() {
        // Words, blocks of 64 bytes and rows of 256 bytes trade places.
        let bytes = hash_test_words(128);
        let mut seen = std::collections::HashSet::from([guest_bytes_hash(&bytes)]);
        for size in [8, 64, 256] {
            for a in 0..bytes.len() / size {
                for b in 0..a {
                    let mut swapped = bytes.clone();
                    swapped[a * size..][..size].copy_from_slice(&bytes[b * size..][..size]);
                    swapped[b * size..][..size].copy_from_slice(&bytes[a * size..][..size]);
                    assert!(seen.insert(guest_bytes_hash(&swapped)), "size {size}: {a} and {b}");
                }
            }
        }
        // All words of one lane trade places with all words of another.
        for a in 0..8 {
            for b in 0..a {
                let mut swapped = bytes.clone();
                for block in swapped.chunks_exact_mut(64) {
                    for i in 0..8 {
                        block.swap(a * 8 + i, b * 8 + i);
                    }
                }
                assert!(seen.insert(guest_bytes_hash(&swapped)), "lanes {a} and {b}");
            }
        }
    }

    #[test]
    fn guest_bytes_hash_tells_lengths_apart_and_ignores_alignment() {
        // Covers no data, sizes around the start of the lanes and every size of the tail.
        let zeros = vec![0u8; 262_144];
        let mut seen = std::collections::HashSet::new();
        for len in (0..=1024).chain([4096, 65_536, 262_144]) {
            assert!(seen.insert(guest_bytes_hash(&zeros[..len])), "{len} zero bytes");
        }
        let bytes = hash_test_words(64);
        for len in [0, 7, 255, 256, 257, 333, 512] {
            for offset in 1..8 {
                let mut moved = vec![0xAAu8; offset];
                moved.extend_from_slice(&bytes[..len]);
                assert_eq!(guest_bytes_hash(&moved[offset..]), guest_bytes_hash(&bytes[..len]), "{len} bytes at {offset}");
            }
        }
    }

    #[test]
    fn guest_bytes_hash_samples_large_data() {
        let mut bytes = vec![7u8; 262_144 + 8];
        let first = guest_bytes_hash(&bytes);
        bytes[4] ^= 1; // the step is 4 bytes here
        assert_ne!(guest_bytes_hash(&bytes), first);
        bytes[4] ^= 1;
        bytes[5] ^= 1;
        assert_eq!(guest_bytes_hash(&bytes), first);
    }

    #[test]
    fn watch_arm_schedule_backs_off_by_powers_of_two() {
        assert!(!should_arm_watch(0) && !should_arm_watch(1));
        assert!(should_arm_watch(2) && !should_arm_watch(3));
        assert!(should_arm_watch(4) && !should_arm_watch(5) && should_arm_watch(8));
    }

    #[test]
    fn srv_header_ignores_only_the_two_mutable_flags() {
        for flags in 0..4u64 {
            let header = (DESC_SRV_MAGIC & !SRV_MUTABLE_FLAGS) | (flags << 46);
            assert!(is_srv_magic(header));
            for bit in (0..46).chain(48..64) {
                assert!(!is_srv_magic(header ^ (1u64 << bit)));
            }
        }
        for header in [0, DESC_CB_MAGIC, DESC_RES_MAGIC, DESC_SMP_MAGIC, DESC_UAV_MAGIC] {
            assert!(!is_srv_magic(header));
        }
    }

    #[test]
    fn patched_srv_address_requires_the_matching_cached_placeholder() {
        unsafe extern "system" fn release(_: *mut c_void) -> u32 { 0 }
        let slots = [0usize, 0, release as usize];
        let mut table = slots.as_ptr();
        let view = ptr::addr_of_mut!(table).cast();
        let cache = ComposedSrvCache::default();
        let mut token = 0usize;
        let res = ptr::addr_of_mut!(token).cast::<c_void>();
        let texture = (res as usize, [57, 2, 0, 1, 0, 0], true);
        let addr = 0x02_3456_7800u64;
        let tex = (DESC_SRV_MAGIC & !0xffff_ffff) | (addr >> 8);
        let buf = ((DESC_SRV_MAGIC ^ SRV_MUTABLE_FLAGS) & !0xff_ffff_ffff) | addr;
        cache.lock().unwrap().insert(texture, RetainedPc(view));
        assert_eq!(addressed_srv(&cache, tex, view), Some((res, addr as usize, 0)));
        assert!(addressed_srv(&cache, tex ^ (1 << 32), view).is_none());
        assert!(addressed_srv(&cache, tex, res).is_none());
        cache.lock().unwrap().clear();
        let desc = [0, 1, 0, 32, 0, 0];
        cache.lock().unwrap().insert((res as usize, desc, false), RetainedPc(view));
        assert!(addressed_srv(&cache, buf, view).is_none());
        cache.lock().unwrap().insert((res as usize, desc, true), RetainedPc(view));
        assert_eq!(addressed_srv(&cache, buf, view), Some((res, addr as usize, 32)));
        assert!(addressed_srv(&cache, buf ^ (1 << 40), view).is_none());
    }

    #[test]
    fn addressed_views_snapshot_only_their_ranges_before_the_guest_reuses_them() {
        unsafe extern "system" fn refs(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn desc(_: *mut c_void, out: *mut D3D11_TEXTURE1D_DESC) {
            (*out).Width = 64;
            (*out).Usage = D3D11_USAGE_DEFAULT;
        }
        unsafe extern "system" fn buffer_type(_: *mut c_void, out: *mut u32) { *out = 1; }
        unsafe extern "system" fn buffer(_: *mut c_void, out: *mut D3D11_BUFFER_DESC) {
            (*out).ByteWidth = 256;
            (*out).StructureByteStride = 16;
            (*out).Usage = D3D11_USAGE_DEFAULT;
            (*out).BindFlags = 8;
        }
        unsafe {
            let mut slots = [0usize; 11];
            slots[1] = refs as usize;
            slots[2] = refs as usize;
            slots[10] = desc as usize;
            let mut table = slots.as_ptr();
            let resource = ptr::addr_of_mut!(table).cast();
            let mut buf_slots = slots;
            buf_slots[7] = buffer_type as usize;
            buf_slots[10] = buffer as usize;
            let mut buf_table = buf_slots.as_ptr();
            let buf = ptr::addr_of_mut!(buf_table).cast();
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            let mut rec = DeferredRecorder::new();
            ctx.recorder = &mut rec;
            let this = ptr::addr_of_mut!(ctx).cast();
            let mut bytes = [7u8; 256];
            assert!(!upload_addressed_srv(this, ptr::null_mut(), resource, ptr::null(), 0));
            assert!(upload_addressed_srv(this, ptr::null_mut(), resource, bytes.as_ptr().cast(), 0));
            assert!(upload_addressed_srv(this, ptr::null_mut(), buf, bytes.as_ptr().cast(), 3));
            bytes.fill(9);
            let [
                RecCmd::UpdateSubresource { dst, data, row_pitch, .. },
                RecCmd::UpdateSubresource { dst: dst_buf, data: buf_data, has_box: true, dst_box, .. },
            ] = rec.cmds.as_slice() else { panic!() };
            assert_eq!(dst.as_ptr(), resource);
            assert_eq!(*row_pitch, 128);
            assert_eq!(data.as_slice(), &[7; 128]);
            assert_eq!(dst_buf.as_ptr(), buf);
            assert_eq!(*dst_box, [0, 0, 0, 48, 1, 1]);
            assert_eq!(buf_data.as_slice(), &[7; 48]);
        }
    }

    #[test]
    fn composed_texture_and_structured_buffer_views_preserve_their_ranges() {
        let decode = |words: &[u32]| unsafe { composed_srv_desc(words.as_ptr().cast()) };
        let mut view = [0u32; 20];
        view[4..14].copy_from_slice(&[2, 4, 4, 0, 0, 1, 0, 2, 0, 1]);
        assert_eq!(decode(&view), [57, 2, 0, 1, 0, 0]);
        view[12] = 3;
        assert_eq!(decode(&view), [57, 2, 3, 1, 0, 0]);
        view[4..15].copy_from_slice(&[0, 7, 4, 5, 6, 7, 0, 1, 0, 0, 262144]);
        assert_eq!(decode(&view), [0, 1, 0, 262144, 0, 0]);
        view[13] = 16;
        view[14] = 32;
        assert_eq!(decode(&view), [0, 1, 16, 32, 0, 0]);
        view[11] = 4;
        assert_eq!(decode(&view), [0, 0, 0, 0, 0, 7]);
        let pc = [0, 1, 16, 32, 0, 0];
        assert_eq!(decode(&pc), pc);
    }

    #[test]
    fn custom_srv_cache_retries_failures_and_keeps_distinct_ranges() {
        #[repr(C)]
        struct Device {
            table: *const usize,
            calls: u32,
            releases: u32,
            desc: [u32; 6],
        }
        unsafe extern "system" fn create(
            this: *mut c_void, _: *mut c_void, desc: *const c_void, out: *mut *mut c_void,
        ) -> HRESULT {
            let dev = &mut *this.cast::<Device>();
            dev.calls += 1;
            dev.desc = *desc.cast();
            if dev.calls == 1 { return E_INVALIDARG; }
            *out = this;
            S_OK
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            (*this.cast::<Device>()).releases += 1;
            0
        }
        let mut slots = [0usize; 8];
        slots[2] = release as usize;
        slots[7] = create as usize;
        let mut dev = Device { table: slots.as_ptr(), calls: 0, releases: 0, desc: [0; 6] };
        let p = ptr::addr_of_mut!(dev).cast();
        let cache = ComposedSrvCache::default();
        let get = |first| unsafe { custom_pc_srv(&cache, p, p, [0, 1, first, 32, 0, 0], false) };
        assert_eq!(get(0), Err(E_INVALIDARG));
        assert_eq!(get(0), Ok(p));
        assert_eq!(get(0), Ok(p));
        assert_eq!(get(16), Ok(p));
        assert_eq!(dev.calls, 3);
        assert_eq!(dev.desc, [0, 1, 16, 32, 0, 0]);
        drop(cache);
        assert_eq!(dev.releases, 2);
    }

    #[test]
    fn zero_shift_adapter_forwards_output_and_never_succeeds_with_null() {
        use windows::Win32::Graphics::Dxgi::DXGI_ERROR_NOT_FOUND;
        type Enum = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT;
        unsafe extern "system" fn enumerate(this: *mut c_void, index: u32, out: *mut *mut c_void) -> HRESULT {
            if index == 1 { *out = this; }
            if index > 1 { E_INVALIDARG } else { S_OK }
        }
        unsafe {
            let mut slots = [0usize; 8];
            slots[7] = enumerate as usize;
            let mut table = slots.as_ptr();
            let inner = ptr::addr_of_mut!(table).cast();
            let mut adapter = DxgiAdapterObj { vtbl: dxgi_adapter_vtbl_v2(), refs: AtomicU32::new(1), inner };
            let p = ptr::addr_of_mut!(adapter).cast();
            let call: Enum = std::mem::transmute(pc_slot(p, 7));
            let mut output = ptr::null_mut();
            assert_eq!(call(p, 1, &mut output), S_OK);
            assert_eq!(output, inner);
            assert_eq!(call(p, 0, &mut output), DXGI_ERROR_NOT_FOUND.0);
            assert!(output.is_null());
            assert_eq!(call(p, 2, &mut output), E_INVALIDARG);
            assert!(output.is_null());
            assert_eq!(call(p, 1, ptr::null_mut()), E_POINTER);
        }
    }

    #[test]
    fn zero_shift_adapter_provides_virtual_output_when_host_has_none() {
        use windows::Win32::Graphics::Dxgi::DXGI_ERROR_NOT_FOUND;
        type Enum = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT;
        unsafe extern "system" fn no_outputs(_: *mut c_void, _: u32, out: *mut *mut c_void) -> HRESULT {
            *out = ptr::null_mut();
            DXGI_ERROR_NOT_FOUND.0
        }
        unsafe {
            let mut slots = [0usize; 8];
            slots[7] = no_outputs as usize;
            let mut table = slots.as_ptr();
            let inner = ptr::addr_of_mut!(table).cast();
            let mut adapter = DxgiAdapterObj { vtbl: dxgi_adapter_vtbl_v2(), refs: AtomicU32::new(1), inner };
            let p = ptr::addr_of_mut!(adapter).cast();
            let call: Enum = std::mem::transmute(pc_slot(p, 7));

            let mut output = ptr::null_mut();
            assert_eq!(call(p, 0, &mut output), S_OK);
            assert!(!output.is_null());

            let get_caps: unsafe extern "system" fn(*mut c_void, *mut DxgiGammaControlCapabilitiesRaw) -> HRESULT =
                std::mem::transmute(pc_slot(output, 13));
            let mut caps = std::mem::zeroed::<DxgiGammaControlCapabilitiesRaw>();
            assert_eq!(get_caps(output, &mut caps), S_OK);
            assert_eq!(caps.scale_and_offset_supported, 1);
            assert_eq!(caps.num_gamma_control_points, 1024);

            let set_gamma: unsafe extern "system" fn(*mut c_void, *const c_void) -> HRESULT =
                std::mem::transmute(pc_slot(output, 14));
            assert_eq!(set_gamma(output, ptr::null()), S_OK);

            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(pc_slot(output, 2));
            assert_eq!(release(output), 0);

            let mut second = ptr::null_mut();
            assert_eq!(call(p, 1, &mut second), DXGI_ERROR_NOT_FOUND.0);
            assert!(second.is_null());
        }
    }

    #[test]
    fn overlapping_swap_chains_select_blt_until_the_last_wrapper_drops() {
        let windows = Mutex::new(Vec::new());
        let first = register_swap_window(&windows, 1, None).unwrap();
        let other = register_swap_window(&windows, 2, None).unwrap();
        assert!(first.blt.get().is_none());
        assert!(register_swap_window(&windows, 1, Some(false)).is_none());
        let second = register_swap_window(&windows, 1, None).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(first.blt.get(), Some(&true));
        assert!(other.blt.get().is_none());
        drop(first);
        let third = register_swap_window(&windows, 1, None).unwrap();
        assert!(third.use_blt());
        drop((second, third));
        let fresh = register_swap_window(&windows, 1, None).unwrap();
        assert!(!fresh.use_blt());
    }

    #[test]
    fn a_late_swap_chain_cannot_switch_an_active_window_to_blt() {
        let windows = Mutex::new(Vec::new());
        let first = register_swap_window(&windows, 1, None).unwrap();
        assert!(!first.use_blt());
        assert!(register_swap_window(&windows, 1, None).is_none());
        assert!(!first.use_blt());
        let forced = register_swap_window(&windows, 2, Some(true)).unwrap();
        assert_eq!(forced.blt.get(), Some(&true));
        assert!(register_swap_window(&windows, 2, Some(false)).is_none());
    }

    #[test]
    fn blt_uses_discard_from_the_first_windowed_swap_chain() {
        for (src, dst) in [(10, 10), (24, 24), (28, 28), (29, 28), (91, 87), (93, 88)] {
            let mut guest = DXGI_SWAP_CHAIN_DESC1 {
                Format: DXGI_FORMAT(src),
                BufferCount: 2,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
                Flags: 1,
                ..Default::default()
            };
            guest.BufferUsage.0 = 0x420;
            let pc = pc_swap_chain_desc(guest, true);
            assert_eq!(pc.SwapEffect, DXGI_SWAP_EFFECT_DISCARD);
            assert_eq!(pc.AlphaMode, DXGI_ALPHA_MODE_UNSPECIFIED);
            assert_eq!(pc.BufferCount, 1);
            assert_eq!(pc.Format, DXGI_FORMAT(dst));
            assert_eq!(pc.BufferUsage.0, 0x20);
            assert_eq!(pc.Flags, 0);
            assert_eq!(pc.SampleDesc.Count, 1);
        }
    }

    #[test]
    fn default_and_stereo_swap_chains_keep_flip_presentation() {
        let mut guest = DXGI_SWAP_CHAIN_DESC1 {
            BufferCount: 1,
            SwapEffect: DXGI_SWAP_EFFECT_DISCARD,
            ..Default::default()
        };
        let pc = pc_swap_chain_desc(guest, false);
        assert_eq!(pc.SwapEffect, DXGI_SWAP_EFFECT_FLIP_DISCARD);
        assert_eq!(pc.BufferCount, 2);
        assert_eq!(pc.AlphaMode, DXGI_ALPHA_MODE_IGNORE);
        guest.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
        guest.BufferCount = 3;
        assert_eq!(pc_swap_chain_desc(guest, false).SwapEffect, DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL);
        guest.Stereo = true.into();
        let stereo = pc_swap_chain_desc(guest, true);
        assert_eq!(stereo.SwapEffect, DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL);
        assert_eq!(stereo.BufferCount, 3);
        assert_eq!(stereo.AlphaMode, DXGI_ALPHA_MODE_IGNORE);
    }

    #[test]
    fn gcn_2d_thin1_mip_chain_matches_console_surface_sizes() {
        // (width, height, mips, blk_dim, bpe, expected_total_bytes)
        let cases: &[(u32, u32, usize, usize, usize, usize)] = &[
            // BC1 (bpe=8, blk=4)
            (64, 64, 7, 4, 8, 21504),
            (64, 256, 9, 4, 8, 46080),
            (128, 32, 8, 4, 8, 22016),
            (128, 64, 8, 4, 8, 22016),
            (128, 128, 8, 4, 8, 24064),
            (128, 256, 9, 4, 8, 46080),
            (512, 128, 10, 4, 8, 47104),
            (512, 512, 10, 4, 8, 177152),
            // BC2/BC3 (bpe=16, blk=4)
            (64, 32, 7, 4, 16, 43008),
            (64, 64, 7, 4, 16, 43008),
            (64, 128, 8, 4, 16, 48128),
            (64, 256, 9, 4, 16, 92160),
            (64, 512, 10, 4, 16, 180224),
            (128, 32, 8, 4, 16, 44032),
            (128, 64, 8, 4, 16, 44032),
            (128, 128, 8, 4, 16, 48128),
            (128, 256, 9, 4, 16, 92160),
            (128, 512, 10, 4, 16, 180224),
            (128, 1024, 11, 4, 16, 356352),
            (256, 256, 9, 4, 16, 92160),
            // B8G8R8A8 (bpe=4, blk=1)
            (256, 256, 1, 1, 4, 262144),
            (256, 256, 9, 1, 4, 350208),
            (512, 256, 10, 1, 4, 699904),
            (512, 512, 10, 1, 4, 1398784),
            (1024, 1024, 11, 1, 4, 5593088),
            (2048, 2048, 12, 1, 4, 22370304),
        ];

        for &(w, h, mips, blk, bpe, expected) in cases {
            let p2d = gcn_2d_params(bpe);
            let (_, total) = gcn_thin_mip_chain(w, h, mips, 1, blk, bpe, Some(&p2d));
            assert_eq!(
                total, expected,
                "size mismatch for {w}x{h} mips={mips} blk={blk} bpe={bpe}"
            );
        }

        // Verify 128x128 BC2/BC3 mip 1 inherits pitch0 >> 1 = 32 elements (not 16)
        // so mip 2 starts at offset 40960 (32768 + 32*16*16), not 36864.
        let p2d = gcn_2d_params(16);
        let (levels, _) = gcn_thin_mip_chain(128, 128, 8, 1, 4, 16, Some(&p2d));
        assert_eq!(levels[0], Gcn2dMipLayout { offset: 0, pitch_elems: 64, height_elems: 32, is_2d: true });
        assert_eq!(levels[1], Gcn2dMipLayout { offset: 32768, pitch_elems: 32, height_elems: 16, is_2d: false });
        assert_eq!(levels[2], Gcn2dMipLayout { offset: 40960, pitch_elems: 16, height_elems: 8, is_2d: false });
        assert_eq!(levels[3], Gcn2dMipLayout { offset: 43008, pitch_elems: 8, height_elems: 8, is_2d: false });
    }

    #[test]
    fn gcn_cube_mips_skip_padding_without_exposing_extra_faces() {
        let mut d = D3D11_TEXTURE2D_DESC::default();
        d.Width = 512;
        d.Height = 512;
        d.MipLevels = 10;
        d.ArraySize = 6;
        d.Format = DXGI_FORMAT(95); // BC6H_UF16
        d.MiscFlags = 0x4; // D3D11_RESOURCE_MISC_TEXTURECUBE
        // The two unused slices after each level stay zero. Mark the first
        // block of every face on both sides of the 2D-to-1D transition.
        let mut src = vec![0u8; 2_834_432];
        for (face, bank) in [0, 3, 6, 1, 4, 7].into_iter().enumerate() {
            src[face * 262_144 + bank * 1024] = 10 + face as u8;
            src[2_097_152 + face * 65_536 + bank * 1024] = 20 + face as u8;
            src[2_621_440 + face * 16_384] = 30 + face as u8;
        }
        let (bytes, subs) = unsafe { build_detiled_subresources(&d, 14, src.as_ptr().cast()) }.unwrap();
        assert_eq!(subs.len(), 60);
        for face in 0..6 {
            for mip in 0..3 {
                assert_eq!(bytes[face * 10 + mip][0], ((mip + 1) * 10 + face) as u8);
            }
        }
    }

    #[test]
    fn gcn_1d_cube_stores_faces_together_within_each_mip() {
        let mut d = D3D11_TEXTURE2D_DESC::default();
        d.Width = 32;
        d.Height = 32;
        d.MipLevels = 6;
        d.ArraySize = 6;
        d.Format = DXGI_FORMAT(95);
        d.MiscFlags = 0x4;
        // Even the last BC6H level occupies one 8x8 microtile per face.
        let mut src = vec![0u8; 49_152];
        for mip in 0..6 {
            for face in 0..6 {
                src[mip * 8192 + face * 1024] = (mip * 8 + face + 1) as u8;
            }
        }
        let (bytes, subs) = unsafe { build_detiled_subresources(&d, 13, src.as_ptr().cast()) }.unwrap();
        assert_eq!(subs.len(), 36);
        for face in 0..6 {
            for mip in 0..6 {
                assert_eq!(bytes[face * 6 + mip][0], (mip * 8 + face + 1) as u8);
            }
        }
    }

    #[test]
    fn detile_2d_squares_match_scalar_offsets_for_full_and_truncated_slices() {
        let base = 13;
        for bpe in [8, 16] {
            let p = gcn_2d_params(bpe);
            for (bw, bh) in [(128, 64), (72, 40), (60, 44), (4, 4), (69, 35)] {
                let (levels, bytes) = gcn_thin_mip_chain((bw * 4) as u32, (bh * 4) as u32, 1, 1, 4, bpe, Some(&p));
                let mip = levels[0];
                assert!(mip.is_2d);
                let src: Vec<_> = (0..base + bytes).map(|i| (i % 251) as u8).collect();
                for face in 0..6 {
                    let rotation = ((face * 3) & 7) << 10;
                    // Cut before the slice, inside the second block of a pair, and mid-surface.
                    for end in [base - 1, base + rotation + 2 * bpe - 1, base + bytes / 2 - 1, src.len()] {
                        let mut actual = vec![0xA5; bw * bh * bpe + 8];
                        let mut expected = actual.clone();
                        for (i, dst) in expected[..bw * bh * bpe].chunks_exact_mut(bpe).enumerate() {
                            let off = gcn_2d_thin1_offset(i % bw, i / bw, mip.pitch_elems, bpe, &p);
                            let s = base + (off ^ rotation);
                            if s + bpe <= end {
                                dst.copy_from_slice(&src[s..s + bpe]);
                            }
                        }
                        detile_thin_mip(&mut actual, &src[..end], base, mip, bw, bh, bpe, &p, face);
                        assert!(actual == expected, "{bw}x{bh} bpe={bpe} face={face} end={end}");
                    }
                }
            }
        }
    }

    #[test]
    fn gcn_2d_thin1_offset_is_bijective_within_macro_surface() {
        // Every (x, y) element in a 128x128 surface must map to a unique element slot inside
        // the tiled surface footprint (no collisions or out-of-bounds writes).
        for bpe in [4usize, 8, 16] {
            let p2d = gcn_2d_params(bpe);
            let (levels, total) = gcn_thin_mip_chain(128, 128, 1, 1, 1, bpe, Some(&p2d));
            let lv = levels[0];
            assert!(lv.is_2d);
            let pitch = lv.pitch_elems;
            let mut seen = vec![false; total / bpe];
            for y in 0..128 {
                for x in 0..128 {
                    let byte_off = gcn_2d_thin1_offset(x, y, pitch, bpe, &p2d);
                    assert_eq!(byte_off % bpe, 0);
                    let slot = byte_off / bpe;
                    assert!(slot < seen.len(), "OOB slot {slot} >= {} for bpe={bpe} ({x},{y})", seen.len());
                    assert!(!seen[slot], "collision at slot {slot} for bpe={bpe} ({x},{y})");
                    seen[slot] = true;
                }
            }
            assert_eq!(seen.iter().filter(|&&v| v).count(), 128 * 128);
        }
    }

    #[test]
    fn deferred_om_get_returns_saved_guest_views_until_reset() {
        #[repr(C)]
        struct MockView {
            vtbl: *const usize,
            refs: AtomicU32,
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*(this as *mut MockView)).refs.fetch_add(1, Ordering::Relaxed) + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            (*(this as *mut MockView)).refs.fetch_sub(1, Ordering::Relaxed) - 1
        }
        unsafe extern "system" fn set_rt(_: *mut c_void, _: u32, _: *const *mut c_void, _: *mut c_void) {}
        unsafe extern "system" fn set_uav(
            _: *mut c_void, _: u32, _: *const *mut c_void, _: *mut c_void,
            _: u32, _: u32, _: *const *mut c_void, _: *const u32,
        ) {}
        unsafe extern "system" fn get_empty(
            _: *mut c_void, num: u32, rtvs: *mut *mut c_void, dsv: *mut *mut c_void,
        ) {
            if !rtvs.is_null() {
                ptr::write_bytes(rtvs, 0, num as usize);
            }
            if !dsv.is_null() {
                *dsv = ptr::null_mut();
            }
        }
        unsafe extern "system" fn clear(_: *mut c_void) {}
        unsafe extern "system" fn finish(_: *mut c_void, _: i32, _: *mut *mut c_void) -> HRESULT { S_OK }

        unsafe {
            let vtbl = [0, add_ref as usize, release as usize];
            let mut color = MockView { vtbl: vtbl.as_ptr(), refs: AtomicU32::new(1) };
            let mut depth = MockView { vtbl: vtbl.as_ptr(), refs: AtomicU32::new(1) };
            let rtv = ptr::addr_of_mut!(color).cast();
            let dsv = ptr::addr_of_mut!(depth).cast();
            let mut slots = [0usize; 115];
            slots[33] = set_rt as usize;
            slots[34] = set_uav as usize;
            slots[89] = get_empty as usize;
            slots[110] = clear as usize;
            slots[114] = finish as usize;
            let mut pc = slots.as_ptr();
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            ctx.inner = ptr::addr_of_mut!(pc).cast();
            let this = ptr::addr_of_mut!(ctx).cast();
            let mut saved = [rtv; 2];
            let mut saved_depth = dsv;

            // Immediate contexts still query the PC context.
            ctx_om_set_render_targets(this, 1, &rtv, dsv);
            ctx_om_get_render_targets(this, 2, saved.as_mut_ptr(), &mut saved_depth);
            assert_eq!(saved, [ptr::null_mut(); 2]);
            assert!(saved_depth.is_null());

            ctx.deferred_targets = Some(DeferredTargets::default());
            ctx_om_set_render_targets(this, 1, &rtv, dsv);
            ctx_om_set_rt_uav(this, u32::MAX, ptr::null(), ptr::null_mut(), 1, 0, ptr::null(), ptr::null());
            saved[1] = rtv;
            ctx_om_get_render_targets(this, 2, saved.as_mut_ptr(), &mut saved_depth);
            assert_eq!(saved, [rtv, ptr::null_mut()]);
            assert_eq!(saved_depth, dsv);
            ctx_om_set_render_targets(this, 0, ptr::null(), ptr::null_mut());
            assert_eq!(color.refs.load(Ordering::Relaxed), 2);
            assert_eq!(depth.refs.load(Ordering::Relaxed), 2);

            // Restore the saved target, then drop the caller's references.
            ctx_om_set_rt_uav(this, 1, saved.as_ptr(), saved_depth, 1, 0, ptr::null(), ptr::null());
            release(saved[0]);
            release(saved_depth);
            ctx_finish_command_list(this, 1, ptr::null_mut());
            assert_eq!(color.refs.load(Ordering::Relaxed), 2);
            ctx_finish_command_list(this, 0, ptr::null_mut());
            assert_eq!(color.refs.load(Ordering::Relaxed), 1);
            assert_eq!(depth.refs.load(Ordering::Relaxed), 1);
            ctx_om_set_render_targets(this, 1, &rtv, ptr::null_mut());
            ctx_clear_state(this);
            ctx_om_get_render_targets(this, 1, saved.as_mut_ptr(), ptr::null_mut());
            assert!(saved[0].is_null());
            assert_eq!(color.refs.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn d3d11x_abi_v1_vs_v2_layouts_iids_and_topology() {
        // Inline context struct ABI offsets
        assert_eq!(std::mem::offset_of!(D3D11ContextXObj, out_of_line_flags), 0x168);
        assert_eq!(std::mem::offset_of!(D3D11ContextXObj, m_function), 0x1A8);
        assert_eq!(std::mem::offset_of!(D3D11ContextXV2Obj, udm_topology), 0x170);
        assert_eq!(std::mem::offset_of!(D3D11ContextXV2Obj, out_of_line_flags), 0x390);
        assert_eq!(std::mem::offset_of!(D3D11ContextXV2Obj, m_function), 0x3D0);

        // Vtable slot alignment between ABI v1 (8 DeviceChild slots) and ABI v2+ (9 DeviceChild slots + inlined topology)
        let v1 = context_x_vtbl();
        let v2 = context_x_vtbl_v2();
        assert_eq!(v1[0], v2[0]); // QueryInterface
        assert_eq!(v1[8], v2[9]); // pre-topology +1 shift: VSSetConstantBuffers
        assert_eq!(v1[13], v2[14]); // pre-topology +1 shift: DrawIndexed
        assert_eq!(v1[34], v2[34]); // post-topology 0 shift: OMSetRenderTargets (+0x3D0 + 34*8 = +0x4E0)
        assert_eq!(v1[54], v2[54]); // post-topology 0 shift: ClearDepthStencilView (+0x3D0 + 54*8 = +0x580)
        assert_eq!(v1[155], v2[157]); // ContextX +2 shift: InsertFence
        assert_eq!(v1[161], v2[163]); // ContextX +2 shift: PSSetFastConstantBuffer
        assert_ne!(v1[10], v2[10]); // v2 uses packed CE-RAM PSSetShaderResources at slot 10

        // ContextX IID matching across XDK revisions + early ERA IID
        assert!(is_context_x_iid(IID_ID3D11_CONTEXTX));
        assert!(is_context_x_iid(IID_ID3D11_CONTEXTX_EARLY));
        assert!(is_context_x_iid(Guid::new(
            0x48800095,
            0x7134,
            0x4BE7,
            [0x91, 0x86, 0xB8, 0x6B, 0xEC, 0xB2, 0x64, 0x77],
        )));
        assert!(!is_context_x_iid(IID_ID3D11_DEVICE));
        assert!(!is_context_x_iid(IID_ID3D11_CONTEXT));

        // Topology register decoding & console misc flag scrubbing
        assert_eq!(decode_xbox_v2_topology(0), None);
        assert_eq!(decode_xbox_v2_topology(4), Some(4)); // direct TRIANGLELIST
        assert_eq!(decode_xbox_v2_topology(4u64 << 41), Some(4)); // DI_PT_TRILIST
        assert_eq!(decode_xbox_v2_topology(5u64 << 41), Some(4)); // DI_PT_TRIFAN -> TRIANGLELIST
        assert_eq!(decode_xbox_v2_topology(6u64 << 41), Some(5)); // DI_PT_TRISTRIP -> TRIANGLESTRIP
        assert_eq!(decode_xbox_v2_topology(17u64 << 41), Some(4)); // DI_PT_RECTLIST -> TRIANGLELIST
        assert_eq!(decode_xbox_v2_topology(19u64 << 41), Some(4)); // DI_PT_QUADLIST -> TRIANGLELIST
        assert_eq!(decode_xbox_v2_topology((9u64 << 41) | (3u64 << 52)), Some(35)); // 3-cp patchlist
        assert_eq!(build_trifan_indices(3), vec![0, 1, 2, 0, 2, 3, 0, 3, 4]);
        assert_eq!(convert_misc_flags(D3D11X_MISC_FLAGS_MASK | 0x4), 0x4);
    }

    #[test]
    fn resource_batch_replays_cb_srv_and_sampler_inline_descriptors() {
        use std::sync::Mutex;
        static CALLS: Mutex<Vec<(usize, u32, usize)>> = Mutex::new(Vec::new());

        macro_rules! rec_fn {
            ($name:ident, $slot_id:expr) => {
                unsafe extern "system" fn $name(_this: *mut c_void, start: u32, num: u32, arr: *const *mut c_void) {
                    if num == 1 && !arr.is_null() {
                        CALLS.lock().unwrap().push(($slot_id, start, (*arr) as usize));
                    }
                }
            };
        }
        rec_fn!(rec_ps_srv, 8);
        rec_fn!(rec_vs_smp, 26);
        rec_fn!(rec_cs_cb, 71);

        unsafe {
            assert_eq!(std::mem::align_of::<D3D11ChildObj>(), 16);
            assert_eq!(std::mem::offset_of!(D3D11ChildObj, xbox_data), 0x20);
            assert_eq!(std::mem::offset_of!(D3D11ChildObj, xbox_data) + 16, 0x30);

            // Mock PC context vtable
            let mut pc_vtbl = [0usize; 80];
            pc_vtbl[8] = rec_ps_srv as usize;
            pc_vtbl[26] = rec_vs_smp as usize;
            pc_vtbl[71] = rec_cs_cb as usize;
            #[repr(C)]
            struct MockPcCtx {
                vtbl: *const usize,
            }
            let mut mock_pc = MockPcCtx { vtbl: pc_vtbl.as_ptr() };

            D3D11_STD_ABI.store(false, Ordering::Release);
            D3D11X_ABI_V2.store(true, Ordering::Release);
            let ctx = wrap_context_x(&mut mock_pc as *mut _ as *mut c_void, ptr::null_mut());

            // Build fake wrapped CB, SRV, and Sampler matching dev_create_* inline layouts
            unsafe extern "system" fn mock_add_ref(_: *mut c_void) -> u32 { 2 }
            unsafe extern "system" fn mock_release(_: *mut c_void) -> u32 { 1 }
            #[repr(C)]
            struct MockObj { vtbl: *const usize }
            let mut obj_vtbl = [0usize; 8];
            obj_vtbl[1] = mock_add_ref as usize;
            obj_vtbl[2] = mock_release as usize;
            let mut mock_cb = MockObj { vtbl: obj_vtbl.as_ptr() };
            let mut mock_srv = MockObj { vtbl: obj_vtbl.as_ptr() };
            let mut mock_smp = MockObj { vtbl: obj_vtbl.as_ptr() };
            let pc_cb_sentinel = &mut mock_cb as *mut MockObj as *mut c_void;
            let pc_srv_sentinel = &mut mock_srv as *mut MockObj as *mut c_void;
            let pc_smp_sentinel = &mut mock_smp as *mut MockObj as *mut c_void;

            let cb_wrap = wrap_child(pc_cb_sentinel, ChildKind::Resource, ptr::null_mut());
            (*(cb_wrap as *mut D3D11ChildObj)).xbox_data[0] = DESC_CB_MAGIC;
            (*(cb_wrap as *mut D3D11ChildObj)).xbox_data[1] = cb_wrap as usize as u64;

            let srv_wrap = wrap_child(pc_srv_sentinel, ChildKind::View, ptr::null_mut());
            (*(srv_wrap as *mut D3D11ChildObj)).xbox_data[2] = DESC_SRV_MAGIC;
            (*(srv_wrap as *mut D3D11ChildObj)).xbox_data[3] = pc_srv_sentinel as usize as u64;
            (*(srv_wrap as *mut D3D11ChildObj)).xbox_data[4] = srv_wrap as usize as u64;

            let smp_wrap = wrap_child(pc_smp_sentinel, ChildKind::State, ptr::null_mut());
            (*(smp_wrap as *mut D3D11ChildObj)).xbox_data[0] = DESC_SMP_MAGIC;
            (*(smp_wrap as *mut D3D11ChildObj)).xbox_data[1] = pc_smp_sentinel as usize as u64;

            // Construct a CE-RAM resource batch copying directly from the console inline offsets:
            // 1) CS CB slot 2 (ce_off = 0x0020, 4 dwords) from [cb_wrap + 0x20]
            // 2) PS SRV slot 1 (ce_off = 0x6A00 + 0x0140 + 0x20 = 0x6B60, 8 dwords) from [srv_wrap + 0x30]
            // 3) VS Sampler slot 1 (ce_off = 0x1C40 + 0x1140 + 0x10 = 0x2D90, 4 dwords) from [smp_wrap + 0x20]
            let mut batch: Vec<u8> = Vec::new();
            batch.extend_from_slice(&(0x0003_0020u32).to_le_bytes());
            batch.extend_from_slice(std::slice::from_raw_parts((cb_wrap as *const u8).add(0x20), 16));
            batch.extend_from_slice(&(0x0007_6B60u32).to_le_bytes());
            batch.extend_from_slice(std::slice::from_raw_parts((srv_wrap as *const u8).add(0x30), 32));
            batch.extend_from_slice(&(0x0003_2D90u32).to_le_bytes());
            batch.extend_from_slice(std::slice::from_raw_parts((smp_wrap as *const u8).add(0x20), 16));

            CALLS.lock().unwrap().clear();
            ctx_set_fast_resources_from_batch_debug(ctx, batch.as_ptr(), batch.len() as u32);
            let got = CALLS.lock().unwrap().clone();
            assert_eq!(
                got,
                vec![
                    (71, 2, pc_cb_sentinel as usize),
                    (8, 1, pc_srv_sentinel as usize),
                    (26, 1, pc_smp_sentinel as usize),
                ]
            );

            // Rewrite the second dword, then copy the entire SRV into a new CE packet.
            let mut srv = [0u32; 8];
            ptr::copy_nonoverlapping((srv_wrap as *const u8).add(0x30), srv.as_mut_ptr().cast(), 32);
            srv[1] = (srv[1] & !(1 << 14)) | (1 << 15);
            let mut packet = [0x0007_6B60u32; 9];
            packet[1..].copy_from_slice(&srv);
            CALLS.lock().unwrap().clear();
            ctx_set_fast_resources_from_batch_debug(ctx, packet.as_ptr().cast(), 36);
            packet[2] ^= 1 << 16;
            ctx_set_fast_resources_from_batch_debug(ctx, packet.as_ptr().cast(), 36);
            assert_eq!(CALLS.lock().unwrap().as_slice(), &[(8, 1, pc_srv_sentinel as usize)]);

            // The wrapper is gone, and another view with guest memory has its address now.
            static ASKED: AtomicU32 = AtomicU32::new(0);
            static RESOURCE: AtomicUsize = AtomicUsize::new(0);
            unsafe extern "system" fn other_get_resource(_: *mut c_void, out: *mut *mut c_void) {
                ASKED.fetch_add(1, Ordering::Relaxed);
                *out = RESOURCE.load(Ordering::Relaxed) as *mut c_void;
            }
            let mut other_vtbl = obj_vtbl;
            other_vtbl[7] = other_get_resource as usize;
            let mut mock_other = MockObj { vtbl: other_vtbl.as_ptr() };
            let other = wrap_child(&mut mock_other as *mut _ as *mut c_void, ChildKind::View, ptr::null_mut());
            let guest = [0u8; 64];
            (*(other as *mut D3D11ChildObj)).placement_va = guest.as_ptr() as _;
            (*(other as *mut D3D11ChildObj)).placement_size = 64;
            ptr::copy_nonoverlapping((srv_wrap as *const u8).add(0x30), srv.as_mut_ptr().cast(), 32);
            packet[1..].copy_from_slice(&srv);
            ptr::write_unaligned(packet.as_mut_ptr().add(5).cast(), other as usize as u64);
            CALLS.lock().unwrap().clear();
            ctx_set_fast_resources_from_batch_debug(ctx, packet.as_ptr().cast(), 36);
            assert_eq!(CALLS.lock().unwrap().as_slice(), &[(8, 1, pc_srv_sentinel as usize)]);
            assert_eq!(ASKED.load(Ordering::Relaxed), 0, "the memory of the other view was uploaded");
            // A resource owns the views made from it.
            let pc_other = &mut mock_other as *mut _ as *mut c_void;
            let resource = &*(cb_wrap as *const D3D11ChildObj);
            assert_eq!(view_owner(srv_wrap, pc_srv_sentinel), srv_wrap);
            assert!(view_owner(cb_wrap, pc_other).is_null());
            RESOURCE.store(pc_cb_sentinel as usize, Ordering::Relaxed);
            assert_eq!(view_owner(cb_wrap, pc_other), cb_wrap);
            RESOURCE.store(0, Ordering::Relaxed);
            resource.default_pc_srv.store(pc_other as usize, Ordering::Relaxed);
            assert_eq!(view_owner(cb_wrap, pc_other), cb_wrap);
            resource.default_pc_srv.store(0, Ordering::Relaxed);
            child_release(other);
            assert!(view_owner(other, pc_other).is_null());

            // An image descriptor that can't become a texture (no device here) empties the slot.
            packet[1..].copy_from_slice(&[0x0039_2bb0, 0x0250_0000, 0x4017_c05e, 0x9080_0fac, 0, 0, 0, 0]);
            CALLS.lock().unwrap().clear();
            ctx_set_fast_resources_from_batch_debug(ctx, packet.as_ptr().cast(), 36);
            assert_eq!(CALLS.lock().unwrap().as_slice(), &[(8, 1, 0)]);

            // Clean up context shadows first (releasing RetainedChild refs) before dropping mock wrappers.
            let v2 = ctx as *mut D3D11ContextXV2Obj;
            if !(*v2).srv_shadow.is_null() {
                drop(Box::from_raw((*v2).srv_shadow));
                (*v2).srv_shadow = ptr::null_mut();
            }
            if !(*v2).cb_shadow.is_null() {
                drop(Box::from_raw((*v2).cb_shadow));
                (*v2).cb_shadow = ptr::null_mut();
            }
            release_ce_inline_vbs(v2);
            for vb in &mut (*v2).ce_gpu_vbs {
                if !vb.buf.is_null() {
                    let rel_b: unsafe extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute(pc_slot(vb.buf, 2));
                    rel_b(vb.buf);
                }
                *vb = CeGpuVb::EMPTY;
            }
            for uav in &mut (*v2).ce_inline_uavs {
                for p in [uav.pc_uav, uav.staging_buf, uav.gpu_buf] {
                    if !p.is_null() {
                        let rel_p: unsafe extern "system" fn(*mut c_void) -> u32 =
                            std::mem::transmute(pc_slot(p, 2));
                        rel_p(p);
                    }
                }
                *uav = CeInlineUav::EMPTY;
            }
            if !(*v2).ce_ring_base.is_null() {
                drop(Box::from_raw((*v2).ce_ring_base as *mut [u32; CE_RING_DWORDS]));
                (*v2).ce_ring_base = ptr::null_mut();
                (*v2).ce_current = ptr::null_mut();
                (*v2).ce_end = ptr::null_mut();
            }
            drop(Box::from_raw(v2));
            drop(Box::from_raw(cb_wrap as *mut D3D11ChildObj));
            drop(Box::from_raw(srv_wrap as *mut D3D11ChildObj));
            drop(Box::from_raw(smp_wrap as *mut D3D11ChildObj));
        }
    }

    #[test]
    fn remap_shadows_retain_only_changed_wrappers_and_pc_objects() {
        #[repr(C)]
        struct MockPc {
            vtbl: *const usize,
            adds: u32,
            releases: u32,
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            let obj = &mut *this.cast::<MockPc>();
            obj.adds += 1;
            1 + obj.adds - obj.releases
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            let obj = &mut *this.cast::<MockPc>();
            obj.releases += 1;
            1 + obj.adds - obj.releases
        }

        unsafe {
            let vtbl = [0, add_ref as usize, release as usize];
            let mut a = MockPc { vtbl: vtbl.as_ptr(), adds: 0, releases: 0 };
            let mut b = MockPc { vtbl: vtbl.as_ptr(), adds: 0, releases: 0 };
            let pa = ptr::addr_of_mut!(a).cast();
            let pb = ptr::addr_of_mut!(b).cast();
            // Local fixtures keep their initial references and avoid changing the global ABI.
            let wrapper = || {
                let mut obj: D3D11ChildObj = std::mem::zeroed();
                obj.vtbl = child_res_vtbl_v2();
                obj.refs = AtomicU32::new(1);
                obj.inner = pa;
                obj
            };
            let mut first = wrapper();
            let mut second = wrapper();
            let w1 = ptr::addr_of_mut!(first).cast();
            let w2 = ptr::addr_of_mut!(second).cast();
            let mut cbs = std::array::from_fn(|_| std::array::from_fn(|_| {
                (RetainedChild(ptr::null_mut()), RetainedPc(ptr::null_mut()))
            }));
            let mut srvs = std::array::from_fn(|_| std::array::from_fn(|_| RetainedPc(ptr::null_mut())));
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            ctx.cb_shadow = &mut cbs;
            ctx.srv_shadow = &mut srvs;
            let imm = ptr::addr_of_mut!(ctx).cast();

            v2_shadow_cb_one(imm, 16, 3, w1, pa);
            v2_shadow_cb_one(imm, 16, 3, w1, pa);
            v2_shadow_cb_arr(imm, 16, 3, &[w1], &[pa]);
            assert_eq!(first.refs.load(Ordering::Relaxed), 2);
            v2_shadow_cb_arr(imm, 16, 3, &[w2], &[pa]);
            assert_eq!(first.refs.load(Ordering::Relaxed), 1);
            assert_eq!(second.refs.load(Ordering::Relaxed), 2);
            assert_eq!((a.adds, a.releases), (1, 0));
            v2_shadow_cb_one(imm, 16, 3, ptr::null_mut(), pb);
            assert_eq!(second.refs.load(Ordering::Relaxed), 1);
            v2_shadow_cb_arr(imm, 16, 3, &[], &[pa]);
            assert_eq!((b.adds, b.releases), (1, 1));
            v2_clear_cb_shadow(imm);
            assert_eq!((a.adds, a.releases), (2, 2));

            v2_shadow_srv_one(imm, 8, 1, pa);
            v2_shadow_srv_arr(imm, 8, 1, &[pa, pb]);
            v2_shadow_srv_one(imm, 8, 2, pb);
            assert_eq!((a.adds, a.releases), (3, 2));
            assert_eq!((b.adds, b.releases), (2, 1));
            v2_shadow_srv_arr(imm, 8, 1, &[pb, ptr::null_mut()]);
            assert_eq!((a.adds, a.releases), (3, 3));
            v2_clear_srv_shadow(imm);
            assert_eq!((b.adds, b.releases), (3, 3));
        }
    }

    #[test]
    fn replay_groups_adjacent_srv_slots_and_preserves_remap_sources() {
        type Ptr = *mut c_void;
        #[repr(C)]
        struct View { vtbl: *const usize, refs: u32 }
        #[repr(C)]
        struct Context { vtbl: *const usize, calls: Vec<(usize, u32, Vec<Ptr>)> }

        unsafe extern "system" fn add(this: Ptr) -> u32 {
            let view = &mut *this.cast::<View>();
            view.refs += 1;
            view.refs
        }
        unsafe extern "system" fn release(this: Ptr) -> u32 {
            let view = &mut *this.cast::<View>();
            view.refs -= 1;
            view.refs
        }
        unsafe extern "system" fn set<const S: usize>(this: Ptr, start: u32, n: u32, views: *const Ptr) {
            let values = std::slice::from_raw_parts(views, n as usize).to_vec();
            (*this.cast::<Context>()).calls.push((S, start, values));
        }
        unsafe extern "system" fn upload(
            this: Ptr, dst: Ptr, _: u32, _: *const D3D11BoxRaw, src: *const c_void, _: u32, _: u32,
        ) {
            (*this.cast::<Context>()).calls.push((48, *src.cast::<u8>() as u32, vec![dst]));
        }

        unsafe {
            let vtbl = [0, add as usize, release as usize];
            let mut first = View { vtbl: vtbl.as_ptr(), refs: 1 };
            let mut second = View { vtbl: vtbl.as_ptr(), refs: 1 };
            let a = ptr::addr_of_mut!(first).cast();
            let b = ptr::addr_of_mut!(second).cast();
            let nil = ptr::null_mut();
            let mut slots = [0usize; 68];
            slots[8] = set::<8> as usize;
            slots[10] = set::<10> as usize;
            slots[48] = upload as usize;
            slots[67] = set::<67> as usize;
            let mut pc = Context { vtbl: slots.as_ptr(), calls: Vec::new() };
            let mut shadow = std::array::from_fn(|_| std::array::from_fn(|_| RetainedPc(ptr::null_mut())));
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            ctx.srv_shadow = &mut shadow;
            ctx.inner = ptr::addr_of_mut!(pc).cast();
            let imm = ptr::addr_of_mut!(ctx).cast();
            let play = |cmds: &[RecCmd]| replay_recorded_cmds(imm, cmds, 0, false);
            let bind = |pc_slot, slot, view, wrap| RecCmd::BindSrvSingle {
                pc_slot, slot, pc: RetainedPc::from_raw(view), wrap: RetainedChild::from_raw(wrap),
            };

            // Composed SRVs retain the resource for placement sync, even inside a run.
            let mut bytes = [11u8, 22];
            let mut buffers = [0u32; 2];
            let [ra, rb] = buffers.each_mut().map(|p| ptr::from_mut(p).cast::<c_void>());
            let mut resources = [ra, rb].map(|inner| {
                let mut obj: D3D11ChildObj = std::mem::zeroed();
                obj.vtbl = child_res_vtbl_v2();
                obj.refs = AtomicU32::new(1);
                obj.inner = inner;
                obj.placement_size = 1;
                obj.placement_fast_ok = 1;
                obj
            });
            for (obj, byte) in resources.iter_mut().zip(&mut bytes) {
                obj.placement_va = ptr::from_mut(byte).cast();
            }
            v2_shadow_srv_one(imm, 8, 126, a);
            play(&[
                bind(8, 125, a, ptr::addr_of_mut!(resources[0]).cast()), bind(8, 126, nil, nil),
                bind(8, 127, b, ptr::addr_of_mut!(resources[1]).cast()), bind(8, 128, nil, nil),
            ]);
            assert_eq!(pc.calls, [
                (48, 11, vec![ra]), (48, 22, vec![rb]), (8, 125, vec![a, nil, b]), (8, 128, vec![nil]),
            ]);
            assert!(resources.iter().all(|obj| obj.refs.load(Ordering::Relaxed) == 1));
            assert_eq!((first.refs, second.refs), (2, 2));

            // Swapping the ends of the run must not change later remap sources.
            pc.calls.clear();
            let remap = |dst_stage, dst_slot, src_slot| RecCmd::RemapSrv {
                dst_stage, dst_slot, src_stage: 4, src_slot,
            };
            play(&[
                remap(4, 125, 127), remap(4, 126, 126), remap(4, 127, 125), remap(4, 128, 125),
                remap(4, 0, 125), remap(4, 2, 127), remap(5, 3, 125), remap(5, 3, 126), remap(5, 4, 128),
            ]);
            let mut expected = if d3d11_diag_enabled() {
                vec![(8, 125, vec![b]), (8, 126, vec![nil]), (8, 127, vec![a])]
            } else {
                vec![(8, 125, vec![b, nil, a])]
            };
            expected.extend([(8, 0, vec![a]), (8, 2, vec![b]), (67, 3, vec![a]), (67, 3, vec![nil])]);
            assert_eq!(pc.calls, expected);

            pc.calls.clear();
            play(&[
                bind(8, 2, a, nil), bind(8, 4, b, nil), bind(67, 5, a, nil),
                bind(10, 0, a, nil), bind(10, 1, b, nil), bind(67, 6, b, nil),
                RecCmd::ExecuteCommandList {
                    cmds: std::sync::Arc::new(vec![bind(67, 7, a, nil)]), restore: false,
                },
                bind(67, 8, b, nil), remap(5, 9, 125),
            ]);
            assert_eq!(pc.calls, [
                (8, 2, vec![a]), (8, 4, vec![b]), (67, 5, vec![a]), (10, 0, vec![a]),
                (10, 1, vec![b]), (67, 6, vec![b]), (67, 7, vec![a]), (67, 8, vec![b]), (67, 9, vec![a]),
            ]);
            v2_clear_srv_shadow(imm);
            assert_eq!((first.refs, second.refs), (1, 1));
        }
    }

    #[test]
    fn srv_remap_binds_cross_stage_and_restores_original_slot() {
        use std::sync::Mutex;
        static CALLS: Mutex<Vec<(usize, u32, usize)>> = Mutex::new(Vec::new());

        unsafe extern "system" fn mock_add_ref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn mock_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn mock_ps_srv(_: *mut c_void, start: u32, num: u32, pp: *const *mut c_void) {
            if num == 1 && !pp.is_null() {
                CALLS.lock().unwrap().push((8, start, (*pp) as usize));
            }
        }
        unsafe extern "system" fn mock_cs_srv(_: *mut c_void, start: u32, num: u32, pp: *const *mut c_void) {
            if num == 1 && !pp.is_null() {
                CALLS.lock().unwrap().push((67, start, (*pp) as usize));
            }
        }

        #[repr(C)]
        struct MockCom {
            vtbl: *const usize,
        }

        unsafe {
            let mut ctx_vtbl = [0usize; 120];
            ctx_vtbl[1] = mock_add_ref as usize;
            ctx_vtbl[2] = mock_release as usize;
            ctx_vtbl[8] = mock_ps_srv as usize;
            ctx_vtbl[67] = mock_cs_srv as usize;

            let mut obj_vtbl = [0usize; 8];
            obj_vtbl[1] = mock_add_ref as usize;
            obj_vtbl[2] = mock_release as usize;

            let mut pc_imm = MockCom { vtbl: ctx_vtbl.as_ptr() };
            let mut pc_def = MockCom { vtbl: ctx_vtbl.as_ptr() };
            let mut srv_a = MockCom { vtbl: obj_vtbl.as_ptr() };
            let mut srv_b = MockCom { vtbl: obj_vtbl.as_ptr() };
            let mut srv_c = MockCom { vtbl: obj_vtbl.as_ptr() };

            let p_a = &mut srv_a as *mut MockCom as *mut c_void;
            let p_b = &mut srv_b as *mut MockCom as *mut c_void;
            let p_c = &mut srv_c as *mut MockCom as *mut c_void;

            let w_a = wrap_child(p_a, ChildKind::View, ptr::null_mut());
            let w_b = wrap_child(p_b, ChildKind::View, ptr::null_mut());
            let w_c = wrap_child(p_c, ChildKind::View, ptr::null_mut());

            D3D11_STD_ABI.store(false, Ordering::Release);
            D3D11X_ABI_V2.store(true, Ordering::Release);
            let imm = wrap_context_x(&mut pc_imm as *mut MockCom as *mut c_void, ptr::null_mut());
            let def = wrap_context_x_mode(&mut pc_def as *mut MockCom as *mut c_void, ptr::null_mut(), true);

            CALLS.lock().unwrap().clear();
            // Bind CS[5] = A, PS[76] = B, PS[80] = C on immediate context.
            ctx_cs_fast_srv(imm, 5, w_a);
            ctx_ps_fast_srv(imm, 76, w_b);
            ctx_ps_fast_srv(imm, 80, w_c);
            CALLS.lock().unwrap().clear();

            // Record cross-stage remap + override + identity restore on a deferred context.
            ctx_remap_srv_v2(def, 4, 16, 5, 5);   // PS[16] <= CS[5] (A)
            ctx_remap_srv_v2(def, 4, 76, 4, 80);  // PS[76] <= PS[80] (C)
            ctx_remap_srv_v2(def, 4, 76, 4, 76);  // PS[76] <= PS[76] (restore original B!)

            let mut cl: *mut c_void = ptr::null_mut();
            assert_eq!(ctx_finish_command_list(def, 0, &mut cl), S_OK);
            ctx_exec_command_list(imm, cl, 0);

            let got = CALLS.lock().unwrap().clone();
            assert_eq!(
                got,
                vec![
                    (8, 16, p_a as usize),
                    (8, 76, p_c as usize),
                    (8, 76, p_b as usize),
                ]
            );

            cmdlist_release(cl);
            drop(Box::from_raw(w_a as *mut D3D11ChildObj));
            drop(Box::from_raw(w_b as *mut D3D11ChildObj));
            drop(Box::from_raw(w_c as *mut D3D11ChildObj));
            ctx_release(def);
            ctx_release(imm);
        }
    }

    mod srv_replay {
        use super::*;
        type Ptr = *mut c_void;

        #[repr(C)]
        struct View { vtbl: *const usize, adds: u32, releases: u32 }
        #[repr(C)]
        struct Context { vtbl: *const usize, calls: Vec<(usize, u32, Ptr)> }

        unsafe extern "system" fn add(this: Ptr) -> u32 {
            let v = &mut *this.cast::<View>();
            v.adds += 1;
            1 + v.adds - v.releases
        }
        unsafe extern "system" fn release(this: Ptr) -> u32 {
            let v = &mut *this.cast::<View>();
            v.releases += 1;
            1 + v.adds - v.releases
        }
        unsafe extern "system" fn bind<const S: usize>(this: Ptr, start: u32, n: u32, views: *const Ptr) {
            for i in 0..n {
                (*this.cast::<Context>()).calls.push((S, start + i, *views.add(i as usize)));
            }
        }

        fn with_context(check: impl FnOnce(Ptr, *mut Context, [Ptr; 3])) {
            unsafe {
                let vtbl = [0, add as usize, release as usize];
                let mut views = [(); 3].map(|_| View { vtbl: vtbl.as_ptr(), adds: 0, releases: 0 });
                let mut slots = [0usize; 68];
                slots[8] = bind::<8> as usize;
                slots[67] = bind::<67> as usize;
                let mut pc = Context { vtbl: slots.as_ptr(), calls: Vec::new() };
                let mut shadow = std::array::from_fn(|_| std::array::from_fn(|_| RetainedPc(ptr::null_mut())));
                let mut ctx = D3D11ContextXV2Obj::test_context();
                ctx.abi_v2 = 1;
                ctx.srv_shadow = &mut shadow;
                ctx.inner = ptr::addr_of_mut!(pc).cast();
                let imm = ptr::addr_of_mut!(ctx).cast();
                check(imm, ptr::addr_of_mut!(pc), views.each_mut().map(|view| ptr::from_mut(view).cast()));
                v2_clear_srv_shadow(imm);
                assert!(views.iter().all(|v| v.adds == v.releases));
            }
        }

        unsafe fn ps(slot: u32, view: Ptr) -> RecCmd {
            RecCmd::BindSrvSingle {
                pc_slot: 8, slot, wrap: RetainedChild(ptr::null_mut()), pc: RetainedPc::from_raw(view),
            }
        }

        fn remap(dst_slot: u8, src_slot: u8) -> RecCmd {
            RecCmd::RemapSrv { dst_stage: 5, dst_slot, src_stage: 4, src_slot }
        }

        #[test]
        fn nested_lists_share_sources_and_only_retain_final_changes() {
            with_context(|imm, pc, [a, b, c]| unsafe {
                let nil = ptr::null_mut();
                v2_shadow_srv_one(imm, 8, 125, a);
                v2_shadow_srv_one(imm, 8, 127, c);
                let cmds = [
                    ps(125, b), ps(126, a),
                    RecCmd::ExecuteCommandList {
                        cmds: std::sync::Arc::new(vec![
                            remap(0, 125), remap(1, 126), remap(2, 127),
                            RecCmd::RemapSrv { dst_stage: 4, dst_slot: 125, src_stage: 4, src_slot: 126 },
                            RecCmd::RemapSrv { dst_stage: 4, dst_slot: 125, src_stage: 4, src_slot: 125 },
                            ps(125, nil), ps(127, b),
                        ]),
                        restore: false,
                    },
                    remap(2, 125), remap(3, 127), ps(125, a), ps(126, nil),
                ];
                let counts = |p: Ptr| ((*p.cast::<View>()).adds, (*p.cast::<View>()).releases);
                let (old_a, old_b, old_c) = (counts(a), counts(b), counts(c));
                replay_recorded_cmds(imm, &cmds, 0, false);
                // Only PS127 changes permanently, replacing C with B from the nested list.
                assert_eq!(counts(a), old_a);
                assert_eq!(counts(b), (old_b.0 + 1, old_b.1));
                assert_eq!(counts(c), (old_c.0, old_c.1 + 1));
                drop(cmds);
                let held = |p| { let (adds, releases) = counts(p); adds - releases };
                assert_eq!([a, b, c].map(held), [1, 1, 0]);
                replay_recorded_cmds(imm, &[remap(4, 125), remap(5, 126), remap(6, 127)], 0, false);
                assert_eq!((*pc).calls, [
                    (8, 125, b), (8, 126, a), (67, 0, b), (67, 1, a), (67, 2, c), (8, 125, a), (8, 125, b),
                    (8, 125, nil), (8, 127, b), (67, 2, nil), (67, 3, b), (8, 125, a), (8, 126, nil),
                    (67, 4, a), (67, 5, nil), (67, 6, b),
                ]);
            });
        }

        #[test]
        fn array_and_raw_binds_replace_only_their_source_slots() {
            with_context(|imm, pc, [a, b, c]| unsafe {
                let nil = ptr::null_mut();
                v2_shadow_srv_one(imm, 8, 3, a);
                let read = || [remap(0, 1), remap(1, 2), remap(2, 3), remap(3, 4), remap(4, 5)];
                let mut cmds = vec![
                    ps(1, a), ps(2, b), ps(3, c), ps(4, b), ps(5, c),
                    RecCmd::BindSrvArray {
                        pc_slot: 8, start: 2, wraps: vec![], pcs: vec![RetainedPc::from_raw(c), RetainedPc(nil)],
                    },
                    RecCmd::BindRawSingle { pc_slot: 8, slot: 4, obj: RetainedPc(nil) },
                    RecCmd::BindSlotArray { pc_slot: 8, start: 5, objs: vec![RetainedPc::from_raw(a)] },
                ];
                cmds.extend(read());
                replay_recorded_cmds(imm, &cmds, 0, false);
                drop(cmds);
                replay_recorded_cmds(imm, &read(), 0, false);
                let cs: Vec<_> = (&*pc).calls.iter().filter(|v| v.0 == 67).map(|v| v.2).collect();
                assert_eq!(cs, [a, c, nil, nil, a, a, c, nil, nil, a]);
            });
        }
    }

    mod cb_replay {
        use super::*;
        type Ptr = *mut c_void;

        #[repr(C)]
        struct Buffer { vtbl: *const usize, adds: u32, releases: u32 }
        #[repr(C)]
        struct Context { vtbl: *const usize, calls: Vec<(usize, u32, Ptr)>, maps: u32, data: [u8; 16] }

        unsafe extern "system" fn add(this: Ptr) -> u32 {
            let b = &mut *this.cast::<Buffer>();
            b.adds += 1;
            1 + b.adds - b.releases
        }
        unsafe extern "system" fn release(this: Ptr) -> u32 {
            let b = &mut *this.cast::<Buffer>();
            b.releases += 1;
            1 + b.adds - b.releases
        }
        unsafe extern "system" fn bind<const S: usize>(this: Ptr, start: u32, n: u32, bufs: *const Ptr) {
            for i in 0..n {
                (*this.cast::<Context>()).calls.push((S, start + i, *bufs.add(i as usize)));
            }
        }
        unsafe extern "system" fn map(
            this: Ptr, _: Ptr, _: u32, _: u32, _: u32, out: *mut D3D11MappedSubresourceRaw,
        ) -> HRESULT {
            let pc = &mut *this.cast::<Context>();
            pc.maps += 1;
            if pc.maps == 1 { return -1; }
            (*out).p_data = pc.data.as_mut_ptr();
            S_OK
        }
        unsafe extern "system" fn unmap(_: Ptr, _: Ptr, _: u32) {}

        fn with_context(check: impl FnOnce(Ptr, *mut Context, [Ptr; 2], [Ptr; 2])) {
            unsafe {
                let vtbl = [0, add as usize, release as usize];
                let mut buffers = [(); 2].map(|_| Buffer { vtbl: vtbl.as_ptr(), adds: 0, releases: 0 });
                let [a, b] = buffers.each_mut().map(|buf| ptr::from_mut(buf).cast());
                let mut wrappers = [(); 2].map(|_| {
                    let mut w: D3D11ChildObj = std::mem::zeroed();
                    w.vtbl = child_res_vtbl_v2();
                    w.refs = AtomicU32::new(1);
                    w.inner = a;
                    w
                });
                let mut slots = [0usize; 17];
                slots[7] = bind::<7> as usize;
                slots[14] = map as usize;
                slots[15] = unmap as usize;
                slots[16] = bind::<16> as usize;
                let mut pc = Context { vtbl: slots.as_ptr(), calls: Vec::new(), maps: 0, data: [0; 16] };
                let mut shadow = std::array::from_fn(|_| std::array::from_fn(|_| {
                    (RetainedChild(ptr::null_mut()), RetainedPc(ptr::null_mut()))
                }));
                let mut dev: D3D11DeviceXObj = std::mem::zeroed();
                dev.magic = DEVICE_WRAPPER_MAGIC;
                dev.inner = ptr::addr_of_mut!(pc).cast();
                let mut ctx = D3D11ContextXV2Obj::test_context();
                ctx.abi_v2 = 1;
                ctx.inner = dev.inner;
                ctx.dev_wrapper = ptr::addr_of_mut!(dev).cast();
                ctx.cb_buckets[4][3][0] = b;
                ctx.cb_shadow = &mut shadow;
                let imm = ptr::addr_of_mut!(ctx).cast();
                check(imm, ptr::addr_of_mut!(pc), [a, b], wrappers.each_mut().map(|w| ptr::from_mut(w).cast()));
                v2_clear_cb_shadow(imm);
                assert!(buffers.iter().all(|buf| buf.adds == buf.releases));
                assert!(wrappers.iter().all(|w| w.refs.load(Ordering::Relaxed) == 1));
            }
        }

        unsafe fn ps(slot: u32, wrap: Ptr, pc: Ptr) -> RecCmd {
            RecCmd::BindCbSingle {
                pc_slot: 16, stage: 4, slot, wrap: RetainedChild::from_raw(wrap), pc: RetainedPc::from_raw(pc),
            }
        }

        fn remap(src_slot: u8) -> RecCmd {
            RecCmd::RemapCb { dst_stage: 0, dst_slot: 13, src_stage: 4, src_slot }
        }

        #[test]
        fn composed_placement_cb_survives_release_and_snapshots_on_record() {
            with_context(|imm, pc, [a, b], _| unsafe {
                let ctx = imm.cast::<D3D11ContextXV2Obj>();
                let dev = (*ctx).dev_wrapper;
                (*dev.cast::<D3D11DeviceXObj>()).abi_v2 = 1;
                let mut bytes = [1u8; 16];
                let mut cb = Box::new(std::mem::zeroed::<D3D11ChildObj>());
                cb.vtbl = child_res_vtbl_v2();
                cb.refs = AtomicU32::new(1);
                cb.dev_wrapper = dev;
                add(a);
                cb.inner = a;
                cb.placement_va = bytes.as_mut_ptr().cast();
                cb.placement_size = 16;
                cb.placement_bind = 4;
                let wrap = Box::into_raw(cb).cast();
                let mut res = [0u8; 32];
                res_get_descriptor(wrap, res.as_mut_ptr());
                let mut view = [0u32; 20];
                view[5..12].copy_from_slice(&[7, 4, 5, 6, 7, 0, 1]);
                // A second live field immediately follows the four CB dwords.
                let mut batch = [u32::MAX; 9];
                batch[0] = (3 << 16) | 0x6A30; // PS CB3, 4 dwords
                let out = batch.as_mut_ptr().add(1).cast();
                assert_eq!(device_x_vtbl()[76], dev_compose_cb as usize);
                view[14] = 2;
                assert_eq!(dev_compose_cb(dev, res.as_ptr(), view.as_ptr().cast(), out), E_INVALIDARG);
                assert_eq!(&batch[1..5], &[0; 4]);
                assert_eq!(&batch[5..], &[u32::MAX; 4]);
                view[14] = 1;
                (*wrap.cast::<D3D11ChildObj>()).placement_bind = 0x88;
                assert_eq!(dev_compose_cb(dev, res.as_ptr(), view.as_ptr().cast(), out), E_INVALIDARG);
                assert_eq!(&batch[5..], &[u32::MAX; 4]);
                (*wrap.cast::<D3D11ChildObj>()).placement_bind = 4;
                assert_eq!(dev_compose_cb(dev, res.as_ptr(), view.as_ptr().cast(), out), S_OK);
                assert_eq!(&batch[5..], &[u32::MAX; 4]);
                assert_eq!(child_release(wrap), 0);

                (*pc).maps = 1; // skip the mock's first-map failure
                bytes.fill(2);
                ctx_set_fast_resources_from_batch_debug(imm, batch.as_ptr().cast(), 20);
                assert_eq!((*pc).data, [2; 16]);
                assert_eq!((*pc).calls, [(16, 3, b)]);
                let mut rec = DeferredRecorder::new();
                (*ctx).recorder = &mut rec;
                bytes.fill(3);
                ctx_set_fast_resources_from_batch_debug(imm, batch.as_ptr().cast(), 20);
                (*ctx).recorder = ptr::null_mut();
                bytes.fill(4);
                rec.cmds.push(remap(3));
                replay_recorded_cmds(imm, &rec.cmds, 0, false);
                assert_eq!((*pc).data, [3; 16]);
                assert_eq!((*pc).calls, [(16, 3, b), (16, 3, b), (7, 13, b)]);
            });
        }

        #[test]
        fn nested_lists_share_sources_and_only_retain_final_changes() {
            with_context(|imm, pc, [a, b], [w1, w2]| unsafe {
                let nil = ptr::null_mut();
                v2_shadow_cb_one(imm, 16, 2, w1, a);
                let cmds = [
                    ps(2, nil, b),
                    RecCmd::ExecuteCommandList {
                        cmds: std::sync::Arc::new(vec![remap(2), ps(2, nil, nil), ps(4, nil, b)]),
                        restore: false,
                    },
                    remap(2), ps(2, w1, a), ps(2, w2, a),
                    RecCmd::RemapCb { dst_stage: 4, dst_slot: 2, src_stage: 4, src_slot: 4 },
                    RecCmd::RemapCb { dst_stage: 4, dst_slot: 2, src_stage: 4, src_slot: 2 },
                ];
                let counts = |p: Ptr| ((*p.cast::<Buffer>()).adds, (*p.cast::<Buffer>()).releases);
                let (before_a, before_b) = (counts(a), counts(b));
                replay_recorded_cmds(imm, &cmds, 0, false);
                // PS2 returns to A through a different wrapper. Only PS4 needs another PC reference.
                assert_eq!(counts(a), before_a);
                assert_eq!(counts(b), (before_b.0 + 1, before_b.1));
                drop(cmds);
                assert_eq!((*w1.cast::<D3D11ChildObj>()).refs.load(Ordering::Relaxed), 1);
                assert_eq!((*w2.cast::<D3D11ChildObj>()).refs.load(Ordering::Relaxed), 2);
                replay_recorded_cmds(imm, &[remap(2), remap(4)], 0, false);
                assert_eq!((*pc).calls, [
                    (16, 2, b), (7, 13, b), (16, 2, nil), (16, 4, b), (7, 13, nil),
                    (16, 2, a), (16, 2, b), (16, 2, a), (7, 13, a), (7, 13, b),
                ]);
            });
        }

        #[test]
        fn constants_are_padded_and_swapped_and_left_out_if_pages_are_gone() {
            use windows_sys::Win32::System::Memory::{
                VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE,
            };
            let _watch = tex_watch::tests::lock();
            seen_pages::forget();
            with_context(|imm, _, _, _| unsafe {
                let base = VirtualAlloc(ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
                let va = base + 4096 - 12;
                assert!(base != 0 && va >> 44 == 0);
                let bytes: Vec<u8> = (1..=24).collect();
                ptr::copy_nonoverlapping(bytes.as_ptr(), va as *mut u8, bytes.len());
                let ctx = imm.cast::<D3D11ContextXV2Obj>();
                let mut rec = DeferredRecorder::new();
                (*ctx).recorder = &mut rec;
                // What a descriptor for VS CB2 uploads
                let send = |desc: [u32; 4]| {
                    let mut batch = [(3u32 << 16) | 0x1C60; 5];
                    batch[1..].copy_from_slice(&desc);
                    ctx_set_fast_resources_from_batch_debug(imm, batch.as_ptr().cast(), 20);
                    match ctx_recorder(imm).unwrap().cmds.pop() {
                        Some(RecCmd::UploadAndBindDynamicCb { stage: 0, slot: 2, data }) => Some(data),
                        Some(_) => panic!("another command"),
                        None => None,
                    }
                };
                let (low, high) = (va as u32, (va >> 32) as u32);
                let raw = |len, endian: u32| [low, high | endian << 14, len, 0];
                let placed = |len| [DESC_PLACEMENT_CB, len, low, high];

                assert_eq!(send(raw(5, 2)).unwrap(), [4, 3, 2, 1, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
                for len in [24u32, 3, 16, 21] {
                    for endian in 0..4 {
                        let mut want = vec![0u8; (len as usize).next_multiple_of(16)];
                        want[..len as usize].copy_from_slice(&bytes[..len as usize]);
                        apply_gcn_endian_swap(&mut want[..len as usize], endian);
                        assert_eq!(send(raw(len, endian)).unwrap(), want, "{len} {endian}");
                    }
                }
                assert_eq!(send(placed(16)).unwrap(), bytes[..16]);
                assert_eq!((send(placed(12)), send(placed(0))), (None, None));

                // Nobody reports this change.
                let protect = |protection| {
                    let mut old = 0;
                    assert_ne!(VirtualProtect((base + 4096) as *const c_void, 4096, protection, &mut old), 0);
                };
                protect(PAGE_NOACCESS);
                assert_eq!((send(raw(24, 0)), send(raw(13, 2)), send(placed(16))), (None, None, None));
                assert_eq!(send(raw(12, 0)).unwrap()[..12], bytes[..12]);
                protect(PAGE_READWRITE);
                assert_eq!(send(raw(24, 0)).unwrap()[..24], bytes[..]);
                assert_eq!(send(placed(16)).unwrap(), bytes[..16]);
                (*ctx).recorder = ptr::null_mut();
                assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
            });
        }

        #[test]
        fn only_successful_overwrites_replace_pending_sources() {
            with_context(|imm, pc, [a, b], _| unsafe {
                let nil = ptr::null_mut();
                let upload = |data| RecCmd::UploadAndBindDynamicCb { stage: 4, slot: 3, data };
                v2_shadow_cb_one(imm, 16, 4, nil, b);
                replay_recorded_cmds(imm, &[
                    ps(0, nil, a), ps(1, nil, a), ps(2, nil, a), ps(3, nil, a), ps(4, nil, nil),
                    RecCmd::BindRawSingle { pc_slot: 16, slot: 0, obj: RetainedPc(nil) },
                    RecCmd::BindSlotArray { pc_slot: 16, start: 1, objs: vec![RetainedPc::from_raw(b)] },
                    RecCmd::BindCbArray {
                        pc_slot: 16, stage: 4, start: 2, wraps: vec![], pcs: vec![RetainedPc(nil)],
                    },
                    RecCmd::BindSlotArray { pc_slot: 16, start: 3, objs: vec![] },
                    upload(vec![]), upload(vec![1; 16]), remap(3), remap(4),
                    upload(vec![2; 16]), remap(3),
                ], 0, false);
                assert_eq!((*pc).maps, 2);
                assert_eq!((*pc).data, [2; 16]);
                replay_recorded_cmds(imm, &[remap(0), remap(1), remap(2), remap(3), remap(4)], 0, false);
                let vs: Vec<_> = (&*pc).calls.iter().filter(|c| c.0 == 7).map(|c| c.2).collect();
                assert_eq!(vs, [a, nil, b, nil, b, nil, b, nil]);
            });
        }
    }

    #[test]
    fn cb_remap_binds_cross_stage_and_restores_original_slot() {
        use std::sync::Mutex;
        static CALLS: Mutex<Vec<(usize, u32, usize)>> = Mutex::new(Vec::new());

        unsafe extern "system" fn mock_add_ref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn mock_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn mock_vs_cb(_: *mut c_void, start: u32, num: u32, arr: *const *mut c_void) {
            for i in 0..num as usize {
                CALLS.lock().unwrap().push((7, start + i as u32, *arr.add(i) as usize));
            }
        }
        unsafe extern "system" fn mock_ps_cb(_: *mut c_void, start: u32, num: u32, arr: *const *mut c_void) {
            for i in 0..num as usize {
                CALLS.lock().unwrap().push((16, start + i as u32, *arr.add(i) as usize));
            }
        }
        unsafe extern "system" fn mock_cs_cb(_: *mut c_void, start: u32, num: u32, arr: *const *mut c_void) {
            for i in 0..num as usize {
                CALLS.lock().unwrap().push((71, start + i as u32, *arr.add(i) as usize));
            }
        }

        #[repr(C)]
        struct MockCom {
            vtbl: *const usize,
        }

        unsafe {
            let mut ctx_vtbl = [0usize; 120];
            ctx_vtbl[1] = mock_add_ref as usize;
            ctx_vtbl[2] = mock_release as usize;
            ctx_vtbl[7] = mock_vs_cb as usize;
            ctx_vtbl[16] = mock_ps_cb as usize;
            ctx_vtbl[71] = mock_cs_cb as usize;

            let mut obj_vtbl = [0usize; 8];
            obj_vtbl[1] = mock_add_ref as usize;
            obj_vtbl[2] = mock_release as usize;

            let mut pc_imm = MockCom { vtbl: ctx_vtbl.as_ptr() };
            let mut pc_def = MockCom { vtbl: ctx_vtbl.as_ptr() };
            let mut cb_a = MockCom { vtbl: obj_vtbl.as_ptr() };
            let mut cb_b = MockCom { vtbl: obj_vtbl.as_ptr() };
            let mut cb_c = MockCom { vtbl: obj_vtbl.as_ptr() };

            let p_a = &mut cb_a as *mut MockCom as *mut c_void;
            let p_b = &mut cb_b as *mut MockCom as *mut c_void;
            let p_c = &mut cb_c as *mut MockCom as *mut c_void;

            let w_a = wrap_child(p_a, ChildKind::Resource, ptr::null_mut());
            let w_b = wrap_child(p_b, ChildKind::Resource, ptr::null_mut());
            let w_c = wrap_child(p_c, ChildKind::Resource, ptr::null_mut());

            D3D11_STD_ABI.store(false, Ordering::Release);
            D3D11X_ABI_V2.store(true, Ordering::Release);
            let imm = wrap_context_x(&mut pc_imm as *mut MockCom as *mut c_void, ptr::null_mut());
            let def = wrap_context_x_mode(&mut pc_def as *mut MockCom as *mut c_void, ptr::null_mut(), true);

            CALLS.lock().unwrap().clear();
            // Stage CBs on CS[1]=A, PS[0]=B, CS[4]=C on immediate context.
            ctx_cs_fast_cb(imm, 1, w_a);
            ctx_ps_fast_cb(imm, 0, w_b);
            ctx_cs_fast_cb(imm, 4, w_c);
            CALLS.lock().unwrap().clear();

            // Record cross-stage remap + override + identity restore on a deferred context.
            ctx_remap_cb_v2(def, 0, 5, 5, 1); // VS[5] <= CS[1] (A)
            ctx_remap_cb_v2(def, 4, 0, 5, 4); // PS[0] <= CS[4] (C)
            ctx_remap_cb_v2(def, 4, 0, 4, 0); // PS[0] <= PS[0] (restore original B!)

            let mut cl: *mut c_void = ptr::null_mut();
            assert_eq!(ctx_finish_command_list(def, 0, &mut cl), S_OK);
            ctx_exec_command_list(imm, cl, 0);

            let got = CALLS.lock().unwrap().clone();
            assert_eq!(
                got,
                vec![
                    (7, 5, p_a as usize),
                    (16, 0, p_c as usize),
                    (16, 0, p_b as usize),
                ]
            );

            // The first bind is unknown at each top-level entry. A nested
            // remap may overwrite it without changing the source shadow.
            CALLS.lock().unwrap().clear();
            ctx_ps_fast_cb(def, 0, w_b);
            ctx_ps_fast_cb(def, 0, w_b);
            // Enter with C bound. The nested list restores B, so the second
            // remap to C must reach the driver even though the source is unchanged.
            ctx_remap_cb_v2(def, 4, 0, 5, 4);
            ctx_exec_command_list(def, cl, 0);
            ctx_remap_cb_v2(def, 4, 0, 5, 4);
            ctx_ps_fast_cb(def, 0, w_b);
            ctx_ps_fast_cb(def, 0, ptr::null_mut());
            ctx_ps_fast_cb(def, 0, ptr::null_mut());
            let mut outer = ptr::null_mut();
            assert_eq!(ctx_finish_command_list(def, 0, &mut outer), S_OK);
            ctx_exec_command_list(imm, outer, 0);
            assert_eq!(
                *CALLS.lock().unwrap(),
                vec![
                    (16, 0, p_b as usize),
                    (16, 0, p_c as usize),
                    (7, 5, p_a as usize),
                    (16, 0, p_b as usize),
                    (16, 0, p_c as usize),
                    (16, 0, p_b as usize),
                    (16, 0, 0),
                ]
            );
            cmdlist_release(outer);
            cmdlist_release(cl);
            ctx_release(def);
            ctx_release(imm);
            child_release(w_a);
            child_release(w_b);
            child_release(w_c);
        }
    }

    #[test]
    fn streamed_texture_uploads_resident_mip_tail_before_the_base() {
        check_streamed_texture_lod(None);
        check_streamed_texture_lod(Some(0.25));
        check_streamed_texture_lod(Some(1.0));
    }

    fn check_streamed_texture_lod(request: Option<f32>) {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        struct Reservation(*mut c_void);
        impl Drop for Reservation {
            fn drop(&mut self) {
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE); }
            }
        }

        #[repr(C)]
        struct MockView {
            vtbl: *const usize,
            texture: *mut c_void,
            queries: u32,
        }
        #[repr(C)]
        struct MockContext {
            vtbl: *const usize,
            uploads: Vec<(*mut c_void, u32, u8, u32)>,
            queried: *mut c_void,
            clamps: Vec<(*mut c_void, f32)>,
        }
        unsafe extern "system" fn release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn resource(this: *mut c_void, out: *mut *mut c_void) {
            let view = &mut *this.cast::<MockView>();
            view.queries += 1;
            *out = view.texture;
        }
        unsafe extern "system" fn desc(_: *mut c_void, out: *mut D3D11_TEXTURE2D_DESC) {
            let d = &mut *out;
            d.Width = 512;
            d.Height = 512;
            d.MipLevels = 3;
            d.ArraySize = 1;
            d.Format = DXGI_FORMAT(99); // BC7_UNORM_SRGB
            d.SampleDesc.Count = 1;
            d.BindFlags = 8;
            d.MiscFlags = 128; // D3D11_RESOURCE_MISC_RESOURCE_CLAMP
        }
        unsafe extern "system" fn update(
            this: *mut c_void, tex: *mut c_void, sub: u32, _: *const D3D11BoxRaw,
            src: *const c_void, pitch: u32, _: u32,
        ) {
            (*this.cast::<MockContext>()).uploads.push((tex, sub, *src.cast::<u8>(), pitch));
        }
        unsafe extern "system" fn get_lod(this: *mut c_void, tex: *mut c_void) -> f32 {
            let pc = &mut *this.cast::<MockContext>();
            pc.queried = tex;
            pc.clamps.last().map_or(0.0, |&(_, lod)| lod)
        }
        unsafe extern "system" fn set_lod(this: *mut c_void, tex: *mut c_void, lod: f32) {
            (*this.cast::<MockContext>()).clamps.push((tex, lod));
        }

        unsafe {
            // Mips 0, 1, 2 occupy 256, 64, 16 KiB respectively. VirtualQuery at
            // the start must fail the readability check even with a resident tail.
            let reservation = Reservation(VirtualAlloc(ptr::null(), 0x54000, MEM_RESERVE, PAGE_READWRITE));
            let backing = reservation.0.cast::<u8>();
            assert!(!backing.is_null());
            let tail = backing.add(0x40000);
            assert_eq!(VirtualAlloc(tail.cast(), 0x14000, MEM_COMMIT, PAGE_READWRITE), tail.cast());
            ptr::write_bytes(tail, 0x22, 0x10000);
            ptr::write_bytes(backing.add(0x50000), 0x44, 0x4000);
            assert_eq!(readable_cpu_bytes(backing.cast()), 0);

            let mut slots = [0usize; 57];
            slots[2] = release as usize;
            slots[7] = resource as usize;
            slots[10] = desc as usize;
            slots[48] = update as usize;
            slots[55] = set_lod as usize;
            slots[56] = get_lod as usize;
            let mut pc = MockContext {
                vtbl: slots.as_ptr(), uploads: Vec::new(), queried: ptr::null_mut(), clamps: Vec::new(),
            };
            let ctx = ptr::addr_of_mut!(pc).cast();
            let mut vt = slots.as_ptr();
            let tex = ptr::addr_of_mut!(vt).cast();
            let mut srv = MockView { vtbl: slots.as_ptr(), texture: tex, queries: 0 };
            let res = wrap_child(tex, ChildKind::Resource, ptr::null_mut());
            let view = wrap_child(ptr::addr_of_mut!(srv).cast(), ChildKind::View, ptr::null_mut());
            let mut d = D3D11_TEXTURE2D_DESC::default();
            desc(tex, &mut d);
            let pending = std::sync::Arc::new(StreamedTexture::new(&d, backing as usize));
            (*res.cast::<D3D11ChildObj>()).pending_texture = Some(pending.clone());
            (*view.cast::<D3D11ChildObj>()).pending_texture = Some(pending);

            sync_child_if_placement(ctx, res, ptr::null());
            pc.uploads.sort_unstable_by_key(|u| u.1);
            assert_eq!(pc.uploads, [(tex, 1, 0x22, 1024), (tex, 2, 0x44, 512)]);
            assert_eq!(pc.queried, tex);
            assert_eq!(pc.clamps, [(tex, 1.0)]);
            sync_child_if_placement(ctx, view, ptr::null());
            assert_eq!(srv.queries, 0);
            assert_eq!(pc.uploads.len(), 2);
            if let Some(lod) = request {
                let mut wrapper = D3D11ContextStdObj {
                    vtbl: ptr::null(), refs: AtomicU32::new(1), abi_v2: 2,
                    dev_wrapper: ptr::null_mut(), inner: ctx,
                };
                let this = ptr::addr_of_mut!(wrapper).cast();
                assert!(ctx_recorder(this).is_none());
                assert_eq!(ctx_inner(this), ctx);
                ctx_set_min_lod(this, res, lod);
                assert_eq!(pc.clamps.last(), Some(&(tex, 1.0)));
                assert_eq!(ctx_get_min_lod(this, res), lod);
            }

            // The first page alone cannot supply the level. Retry through the
            // same view after committing the rest, without a present in between.
            assert_eq!(VirtualAlloc(backing.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), backing.cast());
            *backing = 0x11;
            sync_child_if_placement(ctx, view, ptr::null());
            assert_eq!(srv.queries, 0);
            assert_eq!(pc.uploads.len(), 2);

            assert_eq!(VirtualAlloc(backing.cast(), 0x40000, MEM_COMMIT, PAGE_READWRITE), backing.cast());
            ptr::write_bytes(backing, 0x11, 0x40000);
            sync_child_if_placement(ctx, view, ptr::null());
            if request.is_none() {
                assert_eq!(pc.clamps, [(tex, 1.0), (tex, 0.0)]);
            }
            assert_eq!(pc.clamps.last(), Some(&(tex, request.unwrap_or(0.0))));
            sync_child_if_placement(ctx, res, ptr::null());
            sync_child_if_placement(ctx, view, ptr::null());
            assert_eq!(srv.queries, 1);
            assert_eq!(pc.uploads, [(tex, 1, 0x22, 1024), (tex, 2, 0x44, 512), (tex, 0, 0x11, 2048)]);
            child_release(view);
            child_release(res);
        }
    }

    #[test]
    fn streamed_texture_retries_empty_memory_and_uploads_once_across_views() {
        static UPLOADS: std::sync::Mutex<Vec<(u32, u8, u32)>> = std::sync::Mutex::new(Vec::new());
        unsafe extern "system" fn release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn resource(this: *mut c_void, out: *mut *mut c_void) { *out = this; }
        unsafe extern "system" fn desc(_: *mut c_void, out: *mut D3D11_TEXTURE2D_DESC) {
            (*out).Width = 256;
            (*out).Height = 128;
            (*out).MipLevels = 2;
            (*out).ArraySize = 1;
            (*out).Format = DXGI_FORMAT(99); // BC7_UNORM_SRGB
        }
        unsafe extern "system" fn update(
            _: *mut c_void, _: *mut c_void, sub: u32, _: *const D3D11BoxRaw,
            src: *const c_void, pitch: u32, _: u32,
        ) {
            UPLOADS.lock().unwrap().push((sub, *src.cast::<u8>(), pitch));
        }

        unsafe {
            let mut table = [0usize; 49];
            table[2] = release as usize;
            table[7] = resource as usize;
            table[10] = desc as usize;
            table[48] = update as usize;
            let mut vt = table.as_ptr();
            let pc = ptr::addr_of_mut!(vt).cast::<c_void>();
            let mut backing = vec![0u8; 32_768 + 8192];
            let mut d = D3D11_TEXTURE2D_DESC::default();
            desc(pc, &mut d);
            let pending = std::sync::Arc::new(StreamedTexture::new(&d, backing.as_ptr() as usize));
            let a = wrap_child(pc, ChildKind::View, ptr::null_mut());
            let b = wrap_child(pc, ChildKind::View, ptr::null_mut());
            (*a.cast::<D3D11ChildObj>()).pending_texture = Some(pending.clone());
            (*b.cast::<D3D11ChildObj>()).pending_texture = Some(pending);
            sync_child_if_placement(pc, a, ptr::null());
            assert!(UPLOADS.lock().unwrap().is_empty());
            backing[0] = 17;
            backing[32_768] = 42;
            sync_child_if_placement(pc, b, ptr::null());
            sync_child_if_placement(pc, a, ptr::null());
            assert_eq!(*UPLOADS.lock().unwrap(), [(0, 17, 1024), (1, 42, 512)]);
            child_release(a);
            child_release(b);
        }
    }

    #[test]
    fn only_buffers_with_srv_access_are_uploaded_for_an_srv() {
        #[repr(C)]
        struct MockBuffer { vtbl: *const usize, dim: u32, bind: u32, refs: i32 }
        #[repr(C)]
        struct MockView { vtbl: *const usize, buffer: *mut MockBuffer, queries: u32 }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 { (*this.cast::<MockBuffer>()).refs += 1; 1 }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 { (*this.cast::<MockBuffer>()).refs -= 1; 1 }
        unsafe extern "system" fn release_view(_: *mut c_void) -> u32 { 0 }
        unsafe extern "system" fn get_type(this: *mut c_void, out: *mut u32) { *out = (*this.cast::<MockBuffer>()).dim; }
        unsafe extern "system" fn get_desc(this: *mut c_void, out: *mut D3D11_BUFFER_DESC) {
            (*out).BindFlags = (*this.cast::<MockBuffer>()).bind;
        }
        unsafe extern "system" fn get_resource(this: *mut c_void, out: *mut *mut c_void) {
            let v = &mut *this.cast::<MockView>();
            v.queries += 1;
            add_ref(v.buffer.cast());
            *out = v.buffer.cast();
        }
        unsafe {
            let mut buf_vt = [0usize; 11];
            (buf_vt[1], buf_vt[2], buf_vt[7], buf_vt[10]) =
                (add_ref as usize, release as usize, get_type as usize, get_desc as usize);
            let mut view_vt = [0usize; 11];
            (view_vt[2], view_vt[7]) = (release_view as usize, get_resource as usize);
            for (dim, bind, expected) in [(1, 0x80, false), (1, 0x88, true), (1, 8, true), (3, 0x80, true)] {
                let mut buffer = MockBuffer { vtbl: buf_vt.as_ptr(), dim, bind, refs: 1 };
                let mut host_view = MockView { vtbl: view_vt.as_ptr(), buffer: &mut buffer, queries: 0 };
                let res = wrap_child(ptr::addr_of_mut!(buffer).cast(), ChildKind::Resource, ptr::null_mut());
                let view = wrap_child(ptr::addr_of_mut!(host_view).cast(), ChildKind::View, ptr::null_mut());
                assert!(can_back_srv(res) && can_back_srv(view));
                assert_eq!(host_view.queries, 0); // no address, nothing to ask
                for w in [res, view] { (*w.cast::<D3D11ChildObj>()).placement_va = 0x10000 as *mut _; }
                assert_eq!((can_back_srv(res), can_back_srv(view)), (expected, expected));
                assert_eq!((host_view.queries, buffer.refs), (1, 1)); // the reference was returned
                for w in [res, view] { (*w.cast::<D3D11ChildObj>()).placement_va = ptr::null_mut(); }
                child_release(view);
                child_release(res);
            }
        }
    }

    #[test]
    fn bounded_checks_agree_with_the_full_query() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        };
        unsafe {
            let p = VirtualAlloc(ptr::null(), 3 * 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!p.is_null());
            // Pages that nobody touched are not resident, so the full query answers.
            assert!(readable_cpu_prefix(p, 5000) >= 5000 && writable_cpu_prefix(p, 5000) >= 5000);
            let second = p.cast::<u8>().add(4096).cast::<c_void>();
            let mut old = 0;
            // A read-only page in the middle, such as a watched one, does not end the range.
            assert_ne!(VirtualProtect(second, 4096, PAGE_READONLY, &mut old), 0);
            assert!(readable_cpu_prefix(p, 3 * 4096) >= 3 * 4096);
            assert_ne!(VirtualProtect(second, 4096, PAGE_READWRITE, &mut old), 0);
            ptr::write_bytes(p.cast::<u8>(), 1, 3 * 4096);
            for (protect, readable) in [
                (PAGE_READWRITE, true), (PAGE_READONLY, true), (PAGE_NOACCESS, false), (PAGE_READWRITE | PAGE_GUARD, false),
            ] {
                assert_ne!(VirtualProtect(second, 4096, protect, &mut old), 0);
                assert_eq!(readable_cpu_prefix(second, 4096) >= 4096, readable);
                assert_eq!(writable_cpu_prefix(second, 4096) >= 4096, protect == PAGE_READWRITE);
                assert!(readable_cpu_prefix(p, 4096) >= 4096);
                // A range may cross into the second page only if both checks allow it.
                if !readable { assert_eq!(readable_cpu_prefix(p, 4097), 4096); }
                assert_eq!(resident_pages(p, 4097, 0x04), protect == PAGE_READWRITE && !crate::util::under_wine());
                assert_ne!(VirtualProtect(second, 4096, PAGE_READWRITE, &mut old), 0);
            }
            assert_eq!(readable_cpu_prefix(ptr::null(), 16), 0);
            VirtualFree(p, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn placement_update_respects_source_length_and_page_protection() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        };
        struct Pages(*mut c_void);
        impl Drop for Pages {
            fn drop(&mut self) {
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE); }
            }
        }

        unsafe {
            let pages = Pages(VirtualAlloc(ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
            assert!(!pages.0.is_null());
            let second = pages.0.cast::<u8>().add(4096);
            let dst = second.sub(4);
            ptr::write_bytes(dst, 0x11, 8);
            let mut obj: D3D11ChildObj = std::mem::zeroed();
            obj.vtbl = child_res_vtbl_v2();
            obj.kind = ChildKind::Resource as u32;
            obj.placement_va = dst.cast();
            obj.placement_size = 8;
            let wrap = ptr::addr_of_mut!(obj).cast();
            assert!(!resident_rw_page(dst.cast(), 5));

            mirror_update_into_placement_buf(wrap, 0, Some((1, 4)), UpdateSource::Recorded(&[2, 3]));
            assert_eq!(ptr::read_unaligned(dst.cast::<[u8; 4]>()), [0x11, 2, 3, 0x11]);
            mirror_update_into_placement_buf(wrap, 0, Some((1, 4)), UpdateSource::Immediate(dst.cast()));
            assert_eq!(ptr::read_unaligned(dst.cast::<[u8; 4]>()), [0x11, 0x11, 2, 3]);

            let mut old = 0;
            for protect in [PAGE_READONLY, PAGE_NOACCESS, PAGE_READWRITE | PAGE_GUARD] {
                assert_ne!(VirtualProtect(second.cast(), 4096, protect, &mut old), 0);
                assert!(!resident_rw_page(second.cast(), 1));
                mirror_update_into_placement_buf(wrap, 0, None, UpdateSource::Recorded(&[9; 8]));
                mirror_update_into_placement_buf(wrap, 0, Some((4, 8)), UpdateSource::Recorded(&[5; 4]));
                assert_eq!(ptr::read_unaligned(dst.cast::<[u8; 4]>()), [9; 4]);
                if protect == PAGE_READONLY {
                    mirror_update_into_placement_buf(wrap, 0, Some((0, 4)), UpdateSource::Immediate(second.cast()));
                    assert_eq!(ptr::read_unaligned(dst.cast::<[u8; 4]>()), [0x11; 4]);
                }
                // The raw source crosses into the next region. Only its first two bytes are in range.
                ptr::write_unaligned(dst.cast::<[u8; 4]>(), [1, 2, 3, 4]);
                mirror_update_into_placement_buf(wrap, 0, Some((0, 4)), UpdateSource::Immediate(dst.add(2).cast()));
                assert_eq!(ptr::read_unaligned(dst.cast::<[u8; 4]>()), [3, 4, 3, 4]);
                assert_ne!(VirtualProtect(second.cast(), 4096, PAGE_READWRITE, &mut old), 0);
                assert_eq!(old, protect);
                assert_eq!(ptr::read_unaligned(second.cast::<[u8; 4]>()), [0x11; 4]);
            }
            mirror_update_into_placement_buf(wrap, 0, None, UpdateSource::Recorded(&[7; 8]));
            assert_eq!(ptr::read_unaligned(dst.cast::<[u8; 8]>()), [7; 8]);
        }
    }

    #[test]
    fn gpu_writes_reach_watched_guest_memory() {
        use tex_watch::tests as watch;
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        unsafe extern "system" fn noop() -> u32 { 0 }
        unsafe extern "system" fn create(this: *mut c_void, _: usize, _: usize, out: *mut *mut c_void) -> HRESULT {
            *out = this;
            S_OK
        }
        let _watch = watch::lock();
        unsafe {
            let p = VirtualAlloc(ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!p.is_null());
            let words = p.cast::<u32>();
            // Makes the page read-only until somebody writes to it.
            let watch_page = || {
                watch::rest();
                watch::watch_pages(&[p as usize]);
            };

            watch_page();
            assert!(gpu_fill::fill(words, 16, 7));
            assert_eq!(words.read(), 7);

            watch_page();
            assert_eq!(queries::Command::Timestamp(p as usize + 8).execute(), S_OK);
            assert_ne!(words.add(2).cast::<u64>().read(), 0x7_0000_0007);

            let mut obj: D3D11ChildObj = std::mem::zeroed();
            obj.vtbl = child_res_vtbl_v2();
            obj.kind = ChildKind::Resource as u32;
            obj.placement_va = p;
            obj.placement_size = 4096;
            watch_page();
            mirror_update_into_placement_buf(ptr::addr_of_mut!(obj).cast(), 0, Some((0, 4)), UpdateSource::Recorded(&[9; 4]));
            assert_eq!(words.read(), 0x0909_0909);

            // The output of a dispatch goes back to guest memory only if it can be written.
            let mut vtbl = [noop as usize; 128];
            vtbl[3] = create as usize;
            vtbl[8] = create as usize;
            let mut host = vtbl.as_ptr();
            let host: *mut c_void = ptr::addr_of_mut!(host).cast();
            let mut dev = D3D11DeviceXObj {
                vtbl: ptr::null(),
                refs: AtomicU32::new(1),
                abi_v2: 1,
                magic: DEVICE_WRAPPER_MAGIC,
                inner: host,
                ctx_wrapper: ptr::null_mut(),
            };
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            ctx.dev_wrapper = ptr::addr_of_mut!(dev).cast();
            watch_page();
            assert!(bind_ce_inline_uav(ptr::addr_of_mut!(ctx).cast(), host, 0, p as usize, 16, 4));
            assert!(ctx.ce_inline_uavs[0].active && !ctx.ce_inline_uavs[0].resident);

            tex_watch::unprotect_all();
            assert_ne!(VirtualFree(p, 0, MEM_RELEASE), 0);
        }
    }

    mod raw_views {
        use super::*;
        use tex_watch::tests as watch;
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_NOACCESS, PAGE_READWRITE,
        };
        type Ptr = *mut c_void;

        /// A host resource, or a view of one.
        #[repr(C)]
        struct Object { vtbl: *const usize, refs: u32, resource: Ptr, bytes: Vec<u8> }
        /// The host device and its context. A bind is a method, a slot, a view and its references.
        #[repr(C)]
        struct Host { vtbl: *const usize, binds: Vec<(usize, u32, Ptr, u32)> }

        unsafe extern "system" fn noop() -> u32 { 0 }
        unsafe extern "system" fn add(this: Ptr) -> u32 {
            let o = &mut *this.cast::<Object>();
            o.refs += 1;
            o.refs
        }
        unsafe extern "system" fn release(this: Ptr) -> u32 {
            let o = &mut *this.cast::<Object>();
            o.refs -= 1;
            o.refs
        }
        /// Never freed, as the caches of the descriptors are global.
        fn object(resource: Ptr, bytes: Vec<u8>) -> Ptr {
            Box::into_raw(Box::new(Object { vtbl: vtbl(), refs: 1, resource, bytes })).cast()
        }
        unsafe extern "system" fn create_buffer(
            _: Ptr, desc: *const D3D11_BUFFER_DESC, init: *const D3D11_SUBRESOURCE_DATA, out: *mut Ptr,
        ) -> HRESULT {
            let src = std::slice::from_raw_parts((*init).pSysMem.cast::<u8>(), (*desc).ByteWidth as usize);
            *out = object(ptr::null_mut(), src.to_vec());
            S_OK
        }
        unsafe extern "system" fn create_texture(
            _: Ptr, _: *const D3D11_TEXTURE2D_DESC, init: *const D3D11_SUBRESOURCE_DATA, out: *mut Ptr,
        ) -> HRESULT {
            let src = std::slice::from_raw_parts((*init).pSysMem.cast::<u8>(), (*init).SysMemSlicePitch as usize);
            *out = object(ptr::null_mut(), src.to_vec());
            S_OK
        }
        unsafe extern "system" fn create_view(_: Ptr, resource: Ptr, _: *const c_void, out: *mut Ptr) -> HRESULT {
            *out = object(resource, Vec::new());
            S_OK
        }
        unsafe extern "system" fn update(
            _: Ptr, resource: Ptr, _: u32, _: *const c_void, src: *const c_void, _: u32, _: u32,
        ) {
            let bytes = &mut (*resource.cast::<Object>()).bytes;
            ptr::copy_nonoverlapping(src.cast::<u8>(), bytes.as_mut_ptr(), bytes.len());
        }
        unsafe extern "system" fn bind<const S: usize>(this: Ptr, start: u32, n: u32, views: *const Ptr) {
            let host = &mut *this.cast::<Host>();
            for i in 0..n {
                let view = *views.add(i as usize);
                host.binds.push((S, start + i, view, if view.is_null() { 0 } else { refs(view) }));
            }
        }

        fn vtbl() -> *const usize {
            static V: OnceLock<[usize; 128]> = OnceLock::new();
            V.get_or_init(|| {
                let mut v = [noop as usize; 128];
                v[1] = add as usize;
                v[2] = release as usize;
                v[3] = create_buffer as usize;
                v[5] = create_texture as usize;
                v[7] = create_view as usize;
                v[8] = bind::<8> as usize;
                v[25] = bind::<25> as usize;
                v[48] = update as usize;
                v[67] = bind::<67> as usize;
                v
            }).as_ptr()
        }

        unsafe fn refs(view: Ptr) -> u32 { (*view.cast::<Object>()).refs }

        /// The dword at `at` of the resource behind a view.
        unsafe fn shown(view: Ptr, at: usize) -> u32 {
            let bytes = &(*(*view.cast::<Object>()).resource.cast::<Object>()).bytes;
            u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
        }

        /// The CE-RAM offsets of the first view of three stages.
        const VS: u32 = 0x1C40 + 0x140;
        const PS: u32 = 0x6A00 + 0x140;
        const CS: u32 = 0x140;

        fn srv(stage: u32, slot: u32, words: [u32; 8]) -> Vec<u32> {
            [&[7 << 16 | (stage + slot * 0x20)][..], &words].concat()
        }

        /// A context with two pages of guest memory.
        struct Title {
            ctx: Box<D3D11ContextXV2Obj>,
            _dev: Box<D3D11DeviceXObj>,
            host: *mut Host,
            va: usize,
            _watch: std::sync::MutexGuard<'static, ()>,
        }

        impl Title {
            unsafe fn new() -> Self {
                let _watch = watch::lock();
                let va = VirtualAlloc(ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
                assert_ne!(va, 0);
                // The caches know the device by its address, so no other one may get it later.
                let host = Box::into_raw(Box::new(Host { vtbl: vtbl(), binds: Vec::new() }));
                let mut dev = Box::new(D3D11DeviceXObj {
                    vtbl: ptr::null(),
                    refs: AtomicU32::new(1),
                    abi_v2: 1,
                    magic: DEVICE_WRAPPER_MAGIC,
                    inner: host.cast(),
                    ctx_wrapper: ptr::null_mut(),
                });
                let mut ctx = Box::new(D3D11ContextXV2Obj::test_context());
                ctx.abi_v2 = 1;
                ctx.dev_wrapper = ptr::addr_of_mut!(*dev).cast();
                ctx.inner = host.cast();
                Self { ctx, _dev: dev, host, va, _watch }
            }

            fn this(&mut self) -> Ptr { ptr::addr_of_mut!(*self.ctx).cast() }

            unsafe fn write(&self, at: usize, v: u32) { ((self.va + at) as *mut u32).write_volatile(v); }

            /// R32_UINT
            fn buffer(&self, at: usize, records: u32) -> [u32; 8] {
                let va = self.va + at;
                [va as u32, (va >> 32) as u32 & 0xFFF | 4 << 16, records, 4 << 15 | 4 << 12, 0, 0, 0, 0]
            }

            /// Linear R8G8B8A8 with 32 x 16 texels
            fn image(&self, at: usize) -> [u32; 8] {
                let va = self.va + at;
                [(va >> 8) as u32, (va >> 40) as u32 & 0xFF | 10 << 20, 31 | 15 << 14, 0xFAC | 8 << 20 | 9 << 28,
                    31 << 13, 0, 0, 0]
            }

            /// Returns how often pages were asked, which each lookup here does once, and the binds.
            unsafe fn replay(&mut self, packets: &[Vec<u32>]) -> (u32, Vec<(usize, u32, Ptr, u32)>) {
                let batch = packets.concat();
                PAGE_CHECKS.with(|n| n.set(0));
                ctx_set_fast_resources_from_batch_debug(self.this(), batch.as_ptr().cast(), batch.len() as u32 * 4);
                (PAGE_CHECKS.with(|n| n.get()), std::mem::take(&mut (*self.host).binds))
            }
        }

        impl Drop for Title {
            fn drop(&mut self) {
                tex_watch::unprotect_all();
                unsafe { VirtualFree(self.va as *mut c_void, 0, MEM_RELEASE); }
            }
        }

        // Each case has its own descriptors, so none is used often enough to be watched.
        #[test]
        fn a_replay_looks_up_each_descriptor_once() {
            unsafe {
                let mut t = Title::new();
                for (n, words) in [t.buffer(2048, 16), t.image(0)].into_iter().enumerate() {
                    t.write([2048, 0][n], 5);
                    let (asked, binds) = t.replay(&[srv(VS, 1, words), srv(PS, 2, words), srv(CS, 3, words)]);
                    let view = binds[0].2;
                    // One reference is the cache's, one is the replay's.
                    assert_eq!(binds, [(25, 1, view, 2), (8, 2, view, 2), (67, 3, view, 2)]);
                    assert_eq!((asked, refs(view), shown(view, 0)), (1, 1, 5));
                }

                let (a, b) = (t.buffer(2048, 14), t.buffer(2048, 15));
                let (asked, binds) = t.replay(&[srv(PS, 0, a), srv(PS, 1, b), srv(PS, 2, a), srv(PS, 3, b)]);
                assert_eq!(asked, 2);
                assert!(binds[0].2 == binds[2].2 && binds[1].2 == binds[3].2 && binds[0].2 != binds[1].2);

                // The ninth one takes the place of the first.
                let mut packets: Vec<_> = (0..9).map(|i| srv(PS, i, t.buffer(2048, 20 + i))).collect();
                packets.extend([srv(PS, 9, t.buffer(2048, 28)), srv(PS, 10, t.buffer(2048, 20))]);
                assert_eq!(t.replay(&packets).0, 10);
            }
        }

        #[test]
        fn a_lookup_is_repeated_where_its_answer_can_change() {
            unsafe {
                let mut t = Title::new();
                // An empty compute output in between
                let words = t.buffer(0, 16);
                let uav = vec![3 << 16 | 0x1370, 0, 0, 0, 0];
                assert_eq!(t.replay(&[srv(CS, 0, words), uav, srv(CS, 1, words)]).0, 2);

                // The next replay
                for (at, words) in [(0, t.buffer(0, 17)), (2048, t.image(2048))] {
                    for v in [7, 8] {
                        t.write(at, v);
                        let (asked, binds) = t.replay(&[srv(PS, 0, words), srv(VS, 0, words)]);
                        assert_eq!((asked, shown(binds[1].2, 0)), (1, v));
                    }
                }

                // A command list
                let words = t.buffer(0, 18);
                let mut rec = DeferredRecorder::new();
                t.ctx.recorder = &mut rec;
                let (asked, binds) = t.replay(&[srv(PS, 0, words), srv(PS, 1, words)]);
                t.ctx.recorder = ptr::null_mut();
                assert_eq!((asked, binds.len(), rec.cmds.len()), (2, 0, 2));

                // No view. Only an image empties the slot then.
                let mut old = 0;
                assert_ne!(VirtualProtect((t.va + 4096) as *const c_void, 4096, PAGE_NOACCESS, &mut old), 0);
                let (buffer, image) = (t.buffer(4096, 16), t.image(4096));
                assert_eq!(t.replay(&[srv(PS, 0, buffer), srv(PS, 1, buffer)]), (2, vec![]));
                let nil = ptr::null_mut();
                assert_eq!(t.replay(&[srv(PS, 0, image), srv(PS, 1, image)]), (2, vec![(8, 0, nil, 0), (8, 1, nil, 0)]));
            }
        }

        #[test]
        fn a_seen_view_outlives_its_place_in_the_cache() {
            unsafe {
                let view = object(ptr::null_mut(), Vec::new());
                let mut seen = SeenViews::<4>::new(true);
                assert_eq!(seen.find([1; 4], || view), view);
                release(view);
                assert_eq!(seen.find([1; 4], || panic!("looked up again")), view);
                assert_eq!(refs(view), 1);
                seen.forget();
                assert_eq!(refs(view), 0);
            }
        }

        #[test]
        fn pages_of_a_watched_buffer_are_not_asked() {
            unsafe {
                let mut t = Title::new();
                watch::watch_plain_pages();
                let w = t.buffer(0, 2048);
                let mut value = 0;
                // Another test can end a watch at any moment.
                for _ in 0..200 {
                    watch::rest();
                    let cache = Mutex::new(RawBufCache::default());
                    let mut look = || {
                        PAGE_CHECKS.with(|n| n.set(0));
                        let view = get_or_create_raw_gcn_buf_srv_in(t.this(), t.host.cast(), [w[0], w[1], w[2], w[3]], &cache);
                        assert!(!view.is_null());
                        (PAGE_CHECKS.with(|n| n.get()), view)
                    };
                    let second = (w[0] as usize | (w[1] as usize & 0xFFF) << 32) + 4096;
                    let mut write = || {
                        value += 1;
                        (second as *mut u32).write_volatile(value);
                        value
                    };
                    let mut watched = true;
                    for _ in 0..3 {
                        for _ in 0..3 { look(); }
                        let (asked, view) = look();
                        watched &= asked == 0;
                        let v = write();
                        assert_eq!(look(), (1, view));
                        assert_eq!(shown(view, 4096), v);
                    }
                    // The second page is written so often that only its bytes are compared now.
                    for _ in 0..3 { look(); }
                    let read_only = |page: usize| resident_pages(page as *const c_void, 4096, 0x02);
                    if watched && read_only(second - 4096) && !read_only(second) {
                        assert_eq!(look().0, 1);
                        let v = write();
                        assert_eq!(shown(look().1, 4096), v);
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                panic!("the watch never lasted");
            }
        }
    }

    #[test]
    fn indexed_vertex_ring_keeps_the_tail_and_revisits_flushed_bytes() {
        #[repr(C)]
        struct Buffer {
            vtbl: *const usize,
            bind: u32,
            bytes: Vec<u8>,
        }
        unsafe extern "system" fn dimension(_: *mut c_void, out: *mut u32) { *out = 1; }
        unsafe extern "system" fn desc(p: *mut c_void, out: *mut D3D11_BUFFER_DESC) {
            let b = &*p.cast::<Buffer>();
            *out = D3D11_BUFFER_DESC {
                ByteWidth: b.bytes.len() as u32, BindFlags: b.bind, Usage: D3D11_USAGE_DEFAULT,
                ..Default::default()
            };
        }
        unsafe extern "system" fn update(
            _: *mut c_void, p: *mut c_void, _: u32, region: *const D3D11BoxRaw,
            src: *const c_void, _: u32, _: u32,
        ) {
            let bytes = &mut (*p.cast::<Buffer>()).bytes;
            let range = region.as_ref().map_or(0..bytes.len(), |r| r.left as usize..r.right as usize);
            let dst = &mut bytes[range];
            ptr::copy_nonoverlapping(src.cast::<u8>(), dst.as_mut_ptr(), dst.len());
        }
        unsafe extern "system" fn bind_vb(
            _: *mut c_void, _: u32, _: u32, _: *const *mut c_void, _: *const u32, _: *const u32,
        ) {}
        unsafe extern "system" fn bind_ib(_: *mut c_void, _: *mut c_void, _: u32, _: u32) {}
        unsafe {
            let mut slots = [0usize; 49];
            slots[18] = bind_vb as usize;
            slots[19] = bind_ib as usize;
            slots[48] = update as usize;
            let mut pc = slots.as_ptr();
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            ctx.inner = ptr::addr_of_mut!(pc).cast();
            let this = ptr::addr_of_mut!(ctx).cast();

            let mut buf_slots = [0usize; 11];
            buf_slots[7] = dimension as usize;
            buf_slots[10] = desc as usize;
            let size = 4 * 1024 * 1024;
            let mut gpu = Buffer { vtbl: buf_slots.as_ptr(), bind: 1, bytes: vec![0; size] };
            let mut indices = Buffer { vtbl: buf_slots.as_ptr(), bind: 2, bytes: vec![0; 8] };
            let mut vb: D3D11ChildObj = std::mem::zeroed();
            vb.vtbl = child_res_vtbl_v2();
            vb.refs = AtomicU32::new(1);
            vb.placement_size = size as u32;
            vb.placement_bind = 1;
            vb.vertex_upload = Some(Box::default());
            vb.inner = ptr::addr_of_mut!(gpu).cast();
            assert!(!vertex_ring(&vb, 0, 24, true));
            assert!(!vertex_ring(&vb, 16, 24, false));
            assert!(!vertex_ring(&vb, 0, 0, false));
            let mut ib: D3D11ChildObj = std::mem::zeroed();
            ib.vtbl = child_res_vtbl_v2();
            ib.refs = AtomicU32::new(1);
            ib.placement_size = 8;
            ib.placement_bind = 2;
            ib.inner = ptr::addr_of_mut!(indices).cast();
            let ip = ptr::addr_of_mut!(ib).cast();
            let mut cpu = vec![0x5Au8; size];
            let base = cpu.as_mut_ptr();
            let addr = base as u64 | (24u64 << 48);
            let res = ptr::addr_of_mut!(vb) as u64;
            let words = [0x9106_0001, res as u32, (res >> 32) as u32, addr as u32, (addr >> 32) as u32];
            let bind = || ctx_set_fast_resources_debug(this, words.as_ptr(), words.as_ptr().add(5));
            bind();
            assert_eq!(gpu.bytes[0], 0);
            let mut idx = [u16::MAX, 1, 3, 500];
            ctx_ia_place_ib(this, 0, ip, idx.as_mut_ptr().cast());
            let end = ctx_sync_pending_indexed(this, 2, 1, 4, 0);
            assert_eq!(end, Some(8));
            flush_dirty_ranges(this, end);
            assert_eq!(gpu.bytes[7 * 24 + 23], 0x5A);
            assert_eq!(gpu.bytes[500 * 24], 0);
            *base.add(24) = 0x27;
            ctx_flush_gpu_cache_range(this, 0, base.add(24).cast(), 1);
            let end = ctx_sync_pending_indexed(this, 3, 1, 0, 0);
            assert_eq!(end, Some(501));
            flush_dirty_ranges(this, end);
            assert_eq!(gpu.bytes[24], 0x27);
            assert_eq!(gpu.bytes[500 * 24 + 23], 0x5A);
            assert_eq!(gpu.bytes[size - 1], 0);

            assert_eq!(ctx_sync_pending_indexed(this, 1, 0, 0, 0), None); // possible strip cut
            assert_eq!(ctx_sync_pending_indexed(this, 4, 1, 0, 0), None); // past IB end
            assert_eq!(ctx_sync_pending_indexed(this, 1, 1, -1, 0), None);
            let mut wide = [600u32, 2];
            ctx_ia_place_ib(this, 1, ip, wide.as_mut_ptr().cast());
            assert_eq!(ctx_sync_pending_indexed(this, 2, 0, 1, 702), Some(702));
            ctx_ia_place_ib(this, 0, ptr::null_mut(), ptr::null_mut());
            let end = ctx_sync_pending_indexed(this, 2, 0, 0, 0);
            assert_eq!(end, None);
            flush_dirty_ranges(this, end);
            assert_eq!(gpu.bytes, cpu);
            *base.add(size - 1) = 0x7C;
            bind();
            finish_vertex_ranges(this, None); // inherited command list or copy
            assert_eq!(gpu.bytes, cpu);
            bind();
            let mut other = words;
            other[0] |= 1 << 8;
            ctx_set_fast_resources_debug(this, other.as_ptr(), other.as_ptr().add(5));
            assert!(!ctx.bound_vbs[0].draw_range && !ctx.bound_vbs[1].draw_range);
            ctx_reset_v2_tracked_state(this);
            *base.add(size - 1) = 0x11;
            bind();
            dma_prepare_geometry(ctx.inner, res as *mut c_void);
            assert_eq!(gpu.bytes, cpu);
            gpu.bytes[size - 1] = 0x22;
            flush_dirty_ranges(this, None);
            assert_eq!(gpu.bytes[size - 1], 0x22, "a later draw must preserve the DMA write");
            ctx_reset_v2_tracked_state(this);
            assert_eq!(vb.refs.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn update_subresource_mirrors_into_placement_buffer_va() {
        use std::sync::Mutex;
        static LAST_UPLOAD: Mutex<Vec<u8>> = Mutex::new(Vec::new());

        unsafe extern "system" fn mock_add_ref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn mock_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn mock_get_type(_: *mut c_void, out: *mut u32) { *out = 1; }
        unsafe extern "system" fn mock_get_desc(_: *mut c_void, out: *mut D3D11_BUFFER_DESC) {
            *out = D3D11_BUFFER_DESC {
                ByteWidth: 64,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: 4,
                CPUAccessFlags: 0,
                MiscFlags: 0,
                StructureByteStride: 0,
            };
        }
        unsafe extern "system" fn mock_update_sub(
            _: *mut c_void,
            _: *mut c_void,
            _: u32,
            _: *const D3D11BoxRaw,
            src: *const c_void,
            _: u32,
            _: u32,
        ) {
            let bytes = std::slice::from_raw_parts(src as *const u8, 64).to_vec();
            *LAST_UPLOAD.lock().unwrap() = bytes;
        }
        unsafe extern "system" fn mock_vs_cb(_: *mut c_void, _: u32, _: u32, _: *const *mut c_void) {}

        #[repr(C)]
        struct MockCom {
            vtbl: *const usize,
        }

        unsafe {
            let mut ctx_vtbl = [0usize; 120];
            ctx_vtbl[1] = mock_add_ref as usize;
            ctx_vtbl[2] = mock_release as usize;
            ctx_vtbl[7] = mock_vs_cb as usize;
            ctx_vtbl[48] = mock_update_sub as usize;

            let mut buf_vtbl = [0usize; 12];
            buf_vtbl[1] = mock_add_ref as usize;
            buf_vtbl[2] = mock_release as usize;
            buf_vtbl[7] = mock_get_type as usize;
            buf_vtbl[10] = mock_get_desc as usize;

            let mut pc_imm = MockCom { vtbl: ctx_vtbl.as_ptr() };
            let mut pc_cb = MockCom { vtbl: buf_vtbl.as_ptr() };

            let mut backing = vec![0u8; 64];
            let w_cb = wrap_child(&mut pc_cb as *mut _ as *mut c_void, ChildKind::Resource, ptr::null_mut());
            {
                let child = &mut *(w_cb as *mut D3D11ChildObj);
                child.placement_va = backing.as_mut_ptr() as *mut c_void;
                child.placement_size = 64;
                child.placement_bind = 4;
                child.placement_fast_ok = 1;
                child.placement_context = (&mut pc_imm as *mut MockCom).cast();
            }

            D3D11_STD_ABI.store(false, Ordering::Release);
            D3D11X_ABI_V2.store(true, Ordering::Release);
            let imm = wrap_context_x(&mut pc_imm as *mut _ as *mut c_void, ptr::null_mut());

            let fresh = vec![0x5Au8; 64];
            ctx_update_subresource(imm, w_cb, 0, ptr::null(), fresh.as_ptr() as *const c_void, 0, 0);
            assert_eq!(backing, fresh, "UpdateSubresource must mirror bytes into placement_va");

            // Subsequent bind triggers sync_placement_buffer: must upload the fresh bytes, not zeros!
            LAST_UPLOAD.lock().unwrap().clear();
            let arr = [w_cb];
            ctx_p07(imm, 2, 1, arr.as_ptr(), 0, 0);
            assert_eq!(*LAST_UPLOAD.lock().unwrap(), fresh);

            // A second bind with identical bytes can reuse the previous upload.
            LAST_UPLOAD.lock().unwrap().clear();
            ctx_p07(imm, 2, 1, arr.as_ptr(), 0, 0);
            assert!(LAST_UPLOAD.lock().unwrap().is_empty());
            backing[33] ^= 0x80;
            ctx_p07(imm, 2, 1, arr.as_ptr(), 0, 0);
            assert_eq!(*LAST_UPLOAD.lock().unwrap(), backing);

            // An intervening write to the PC destination invalidates its shadow.
            ctx_update_subresource(imm, w_cb, 0, ptr::null(), fresh.as_ptr().cast(), 0, 0);
            LAST_UPLOAD.lock().unwrap().clear();
            backing[33] ^= 0x80;
            ctx_p07(imm, 2, 1, arr.as_ptr(), 0, 0);
            assert_eq!(*LAST_UPLOAD.lock().unwrap(), backing);

            // The resource path must use an explicit address for this bind only.
            let alternate = [0xA5u8; 64];
            sync_child_if_placement(ctx_inner(imm), w_cb, alternate.as_ptr().cast());
            assert_eq!(*LAST_UPLOAD.lock().unwrap(), alternate);
            sync_child_if_placement(ctx_inner(imm), w_cb, ptr::null());
            assert_eq!(*LAST_UPLOAD.lock().unwrap(), backing);
            backing[63] ^= 0x40;
            sync_child_if_placement(ctx_inner(imm), w_cb, ptr::null());
            assert_eq!(*LAST_UPLOAD.lock().unwrap(), backing);

            ctx_release(imm);
            child_release(w_cb);
        }
    }

    #[test]
    fn deferred_rasterizer_state_does_not_leak_between_lists() {
        #[repr(C)]
        struct MockContext {
            vtbl: *const usize,
            rs: *mut c_void,
            draws: Vec<*mut c_void>,
        }
        #[repr(C)]
        struct MockState {
            vtbl: *const usize,
            refs: u32,
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            let state = &mut *(this as *mut MockState);
            state.refs += 1;
            state.refs
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            let state = &mut *(this as *mut MockState);
            state.refs -= 1;
            state.refs
        }
        unsafe extern "system" fn set_rs(this: *mut c_void, state: *mut c_void) {
            (*(this as *mut MockContext)).rs = state;
        }
        unsafe extern "system" fn get_rs(this: *mut c_void, out: *mut *mut c_void) {
            *out = (*(this as *mut MockContext)).rs;
            if !(*out).is_null() {
                add_ref(*out);
            }
        }
        unsafe extern "system" fn topology(_: *mut c_void, _: u32) {}
        unsafe extern "system" fn draw(this: *mut c_void, _: u32, _: u32) {
            let pc = &mut *(this as *mut MockContext);
            pc.draws.push(pc.rs);
        }
        // OMGetRenderTargetsAndUnorderedAccessViews, which other tests can make necessary
        unsafe extern "system" fn no_targets(_: *mut c_void) {}

        unsafe {
            let state_vtbl = [0, add_ref as usize, release as usize];
            let mut initial = MockState { vtbl: state_vtbl.as_ptr(), refs: 1 };
            let mut overlay = MockState { vtbl: state_vtbl.as_ptr(), refs: 1 };
            let caller_rs = ptr::addr_of_mut!(initial).cast();
            let overlay_rs = ptr::addr_of_mut!(overlay).cast();
            let mut slots = [0usize; 95];
            slots[13] = draw as usize;
            slots[24] = topology as usize;
            slots[43] = set_rs as usize;
            slots[90] = no_targets as usize;
            slots[94] = get_rs as usize;
            let mut pc = MockContext { vtbl: slots.as_ptr(), rs: caller_rs, draws: Vec::new() };
            let mut imm = D3D11ContextXV2Obj::test_context();
            imm.abi_v2 = 1;
            imm.inner = ptr::addr_of_mut!(pc).cast();
            let this = ptr::addr_of_mut!(imm).cast();
            let mut def = D3D11ContextXV2Obj::test_context();
            let mut rec = DeferredRecorder::new();
            def.abi_v2 = 1;
            def.recorder = ptr::addr_of_mut!(rec);
            let deferred = ptr::addr_of_mut!(def).cast();

            let mut overlay_cl = ptr::null_mut();
            ctx_rs_set_state(deferred, overlay_rs);
            ctx_draw(deferred, 3, 0);
            assert_eq!(ctx_finish_command_list(deferred, 0, &mut overlay_cl), S_OK);
            let mut world_cl = ptr::null_mut();
            ctx_draw(deferred, 3, 0);
            assert_eq!(ctx_finish_command_list(deferred, 0, &mut world_cl), S_OK);

            // A list without its own RS inherits the caller's binding.
            // A separate overlay must not change the following nested draw.
            ctx_exec_command_list(deferred, world_cl, 0);
            let mut scene = ptr::null_mut();
            assert_eq!(ctx_finish_command_list(deferred, 0, &mut scene), S_OK);
            ctx_exec_command_list(this, world_cl, 0);
            ctx_exec_command_list(this, overlay_cl, 0);
            ctx_exec_command_list(this, scene, 0);
            assert_eq!(pc.draws, [caller_rs, overlay_rs, ptr::null_mut()]);

            // A nested list with restore enabled returns to the parent's RS.
            pc.draws.clear();
            ctx_rs_set_state(deferred, caller_rs);
            ctx_exec_command_list(deferred, overlay_cl, 1);
            ctx_exec_command_list(deferred, world_cl, 0);
            let mut outer = ptr::null_mut();
            assert_eq!(ctx_finish_command_list(deferred, 0, &mut outer), S_OK);
            ctx_exec_command_list(this, outer, 1);
            assert_eq!(pc.draws, [overlay_rs, caller_rs]);
            assert!(pc.rs.is_null());

            cmdlist_release(outer);
            cmdlist_release(scene);
            cmdlist_release(world_cl);
            cmdlist_release(overlay_cl);
            assert_eq!(initial.refs, 1);
            assert_eq!(overlay.refs, 1);
        }
    }

    #[test]
    fn deferred_command_lists_inherit_immediate_state_and_support_nesting() {
        use std::sync::Mutex;
        static LOG: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

        unsafe extern "system" fn mock_add_ref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn mock_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn mock_vs(_: *mut c_void, _: *mut c_void, _: *const *mut c_void, _: u32) {
            LOG.lock().unwrap().push("VSSetShader");
        }
        unsafe extern "system" fn mock_draw_idx(_: *mut c_void, count: u32, _: u32, _: i32) {
            if count == 36 {
                LOG.lock().unwrap().push("DrawIndexed(36)");
            }
        }
        unsafe extern "system" fn mock_topo(_: *mut c_void, topo: u32) {
            if topo == 4 {
                LOG.lock().unwrap().push("Topo(4)");
            }
        }
        unsafe extern "system" fn mock_om_rt(_: *mut c_void, _: u32, _: *const *mut c_void, _: *mut c_void) {
            LOG.lock().unwrap().push("OMSetRenderTargets");
        }
        unsafe extern "system" fn mock_clear_state(_: *mut c_void) {
            LOG.lock().unwrap().push("ClearState");
        }
        // OMGetRenderTargetsAndUnorderedAccessViews, which other tests can make necessary
        unsafe extern "system" fn mock_no_targets(_: *mut c_void) {}

        #[repr(C)]
        struct MockCom {
            vtbl: *const usize,
        }

        unsafe {
            let mut ctx_vtbl = [0usize; 120];
            ctx_vtbl[1] = mock_add_ref as usize;
            ctx_vtbl[2] = mock_release as usize;
            ctx_vtbl[11] = mock_vs as usize;
            ctx_vtbl[12] = mock_draw_idx as usize;
            ctx_vtbl[24] = mock_topo as usize;
            ctx_vtbl[33] = mock_om_rt as usize;
            ctx_vtbl[90] = mock_no_targets as usize;
            ctx_vtbl[110] = mock_clear_state as usize;

            let mut obj_vtbl = [0usize; 16];
            obj_vtbl[1] = mock_add_ref as usize;
            obj_vtbl[2] = mock_release as usize;

            let mut pc_imm = MockCom { vtbl: ctx_vtbl.as_ptr() };
            let mut pc_def1 = MockCom { vtbl: ctx_vtbl.as_ptr() };
            let mut pc_def2 = MockCom { vtbl: ctx_vtbl.as_ptr() };
            let mut pc_vs = MockCom { vtbl: obj_vtbl.as_ptr() };
            let mut pc_rtv = MockCom { vtbl: obj_vtbl.as_ptr() };

            D3D11_STD_ABI.store(false, Ordering::Release);
            D3D11X_ABI_V2.store(true, Ordering::Release);

            let imm = wrap_context_x_mode(&mut pc_imm as *mut _ as *mut c_void, ptr::null_mut(), false);
            let def1 = wrap_context_x_mode(&mut pc_def1 as *mut _ as *mut c_void, ptr::null_mut(), true);
            let def2 = wrap_context_x_mode(&mut pc_def2 as *mut _ as *mut c_void, ptr::null_mut(), true);

            // Inner deferred CL records ClearState (must NOT clear immediate state!), VSSetShader, DrawIndexed
            LOG.lock().unwrap().clear();
            ctx_clear_state(def1);
            (*(def1 as *mut D3D11ContextXV2Obj)).udm_topology = 4;
            ctx_vs_set_shader(def1, &mut pc_vs as *mut _ as *mut c_void);
            ctx_draw_indexed(def1, 36u64 << 32, 0);
            let mut inner_cl: *mut c_void = ptr::null_mut();
            assert_eq!(ctx_finish_command_list(def1, 0, &mut inner_cl), S_OK);
            assert!(!inner_cl.is_null());

            // Outer deferred CL nests ExecuteCommandList(inner_cl, FALSE)
            ctx_exec_command_list(def2, inner_cl, 0);
            let mut outer_cl: *mut c_void = ptr::null_mut();
            assert_eq!(ctx_finish_command_list(def2, 0, &mut outer_cl), S_OK);
            assert!(!outer_cl.is_null());

            // Nothing should have executed on PC context yet during recording!
            assert!(LOG.lock().unwrap().is_empty());

            // Immediate context binds RT, then executes outer_cl — RT must stay intact (no ClearState!)
            let rtv_ptr = &mut pc_rtv as *mut _ as *mut c_void;
            ctx_om_set_render_targets(imm, 1, &rtv_ptr, ptr::null_mut());
            ctx_exec_command_list(imm, outer_cl, 0);

            let got = LOG.lock().unwrap().clone();
            assert_eq!(got, vec!["OMSetRenderTargets", "VSSetShader", "Topo(4)", "DrawIndexed(36)"]);

            cmdlist_release(outer_cl);
            cmdlist_release(inner_cl);
            ctx_release(def2);
            ctx_release(def1);
            ctx_release(imm);
        }
    }

    #[test]
    fn deferred_1x1_placeholder_suppressed_while_readable_1x1_preserved() {
        use std::sync::Mutex;
        static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());

        unsafe extern "system" fn mock_add_ref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn mock_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn mock_om_set_rt(
            _: *mut c_void,
            num: u32,
            pp_rtvs: *const *mut c_void,
            dsv: *mut c_void,
        ) {
            let r0 = if num > 0 && !pp_rtvs.is_null() { *pp_rtvs as usize } else { 0 };
            LOG.lock().unwrap().push(format!("OM(n={num},r0={r0:#x},dsv={:#x})", dsv as usize));
        }
        unsafe extern "system" fn mock_rs_vp(_: *mut c_void, num: u32, vps: *const [f32; 6]) {
            let wh = if num > 0 && !vps.is_null() { ((*vps)[2] as u32, (*vps)[3] as u32) } else { (0, 0) };
            LOG.lock().unwrap().push(format!("VP({}x{})", wh.0, wh.1));
        }
        unsafe extern "system" fn mock_rs_sc(_: *mut c_void, num: u32, rects: *const [i32; 4]) {
            let wh = if num > 0 && !rects.is_null() { ((*rects)[2] - (*rects)[0], (*rects)[3] - (*rects)[1]) } else { (0, 0) };
            LOG.lock().unwrap().push(format!("SC({}x{})", wh.0, wh.1));
        }

        #[repr(C)]
        struct MockObj { vtbl: *const [usize; 120] }

        let mut ctx_vtbl = [0usize; 120];
        ctx_vtbl[1] = mock_add_ref as usize;
        ctx_vtbl[2] = mock_release as usize;
        ctx_vtbl[33] = mock_om_set_rt as usize;
        ctx_vtbl[44] = mock_rs_vp as usize;
        ctx_vtbl[45] = mock_rs_sc as usize;

        let mut obj_vtbl = [0usize; 120];
        obj_vtbl[1] = mock_add_ref as usize;
        obj_vtbl[2] = mock_release as usize;

        let mut pc_imm = MockObj { vtbl: &ctx_vtbl };
        let mut pc_def = MockObj { vtbl: &ctx_vtbl };
        let mut pc_ph_rtv = MockObj { vtbl: &obj_vtbl };
        let mut pc_ph_dsv = MockObj { vtbl: &obj_vtbl };
        let mut pc_wo_rtv = MockObj { vtbl: &obj_vtbl };
        let mut pc_hdr_rtv = MockObj { vtbl: &obj_vtbl };
        let mut pc_real_rtv = MockObj { vtbl: &obj_vtbl };

        unsafe {
            D3D11_STD_ABI.store(false, Ordering::Release);
            D3D11X_ABI_V2.store(true, Ordering::Release);

            let imm = wrap_context_x_mode(&mut pc_imm as *mut _ as *mut c_void, ptr::null_mut(), false);
            let def = wrap_context_x_mode(&mut pc_def as *mut _ as *mut c_void, ptr::null_mut(), true);

            let make_view = |pc: *mut MockObj, w: u32, h: u32, bind: u32| -> *mut c_void {
                let v = wrap_child(pc as *mut c_void, ChildKind::View, ptr::null_mut());
                let c = &mut *(v as *mut D3D11ChildObj);
                c.view_w = w;
                c.view_h = h;
                c.view_ms = 1;
                c.view_bind = bind;
                v
            };

            // 1) 1x1 RTV + 1x1 DSV placeholder (even with SRV bit set) -> must be suppressed
            let ph_rtv = make_view(&mut pc_ph_rtv, 1, 1, 0x28);
            let ph_dsv = make_view(&mut pc_ph_dsv, 1, 1, 0x40);
            // 2) 1x1 write-only RTV (bind=0x20, RTV only, no SRV/UAV) -> must be suppressed
            let wo_rtv = make_view(&mut pc_wo_rtv, 1, 1, 0x20);
            // 3) 1x1 shader-readable HDR luminance target (bind=0xA8 = SRV|RTV|UAV, dsv=NULL) -> must be PRESERVED
            let hdr_rtv = make_view(&mut pc_hdr_rtv, 1, 1, 0xA8);
            // 4) Real 1920x1080 RTV -> must be PRESERVED
            let real_rtv = make_view(&mut pc_real_rtv, 1920, 1080, 0x28);

            let vp_1x1 = [0.0f32, 0.0, 1.0, 1.0, 0.0, 1.0];
            let sc_1x1 = [0i32, 0, 1, 1];
            let vp_full = [0.0f32, 0.0, 1920.0, 1080.0, 0.0, 1.0];
            let sc_full = [0i32, 0, 1920, 1080];

            LOG.lock().unwrap().clear();

            // Record placeholder RTV+DSV + 1x1 VP/SC (suppressed) + real 1920x1080 VP (preserved)
            ctx_om_set_render_targets(def, 1, &ph_rtv, ph_dsv);
            ctx_rs_set_viewports(def, 1, &vp_1x1);
            ctx_rs_set_scissor_rects(def, 1, &sc_1x1);
            ctx_rs_set_viewports(def, 1, &vp_full);

            // Record write-only 1x1 RTV + 1x1 VP (suppressed)
            ctx_om_set_render_targets(def, 1, &wo_rtv, ptr::null_mut());
            ctx_rs_set_viewports(def, 1, &vp_1x1);

            // Record genuine shader-readable 1x1 HDR target + 1x1 VP/SC (preserved!)
            ctx_om_set_render_targets(def, 1, &hdr_rtv, ptr::null_mut());
            ctx_rs_set_viewports(def, 1, &vp_1x1);
            ctx_rs_set_scissor_rects(def, 1, &sc_1x1);

            // Record real 1920x1080 target + scissor (preserved!)
            ctx_om_set_render_targets(def, 1, &real_rtv, ptr::null_mut());
            ctx_rs_set_scissor_rects(def, 1, &sc_full);

            let mut cl: *mut c_void = ptr::null_mut();
            assert_eq!(ctx_finish_command_list(def, 0, &mut cl), S_OK);
            ctx_exec_command_list(imm, cl, 0);

            let got = LOG.lock().unwrap().clone();
            let hdr_pc = &mut pc_hdr_rtv as *mut MockObj as usize;
            let real_pc = &mut pc_real_rtv as *mut MockObj as usize;
            assert_eq!(
                got,
                vec![
                    "VP(1920x1080)".to_string(),
                    format!("OM(n=1,r0={hdr_pc:#x},dsv=0x0)"),
                    "VP(1x1)".to_string(),
                    "SC(1x1)".to_string(),
                    format!("OM(n=1,r0={real_pc:#x},dsv=0x0)"),
                    "SC(1920x1080)".to_string(),
                ]
            );

            cmdlist_release(cl);
            ctx_release(def);
            ctx_release(imm);
            child_release(ph_rtv);
            child_release(ph_dsv);
            child_release(wo_rtv);
            child_release(hdr_rtv);
            child_release(real_rtv);
        }
    }

    #[test]
    fn primary_vline_completes_only_a_withheld_tick_once_per_refresh() {
        let start = std::time::Instant::now();
        let boundary = start + VLINE_PERIOD;
        let early = boundary - std::time::Duration::from_nanos(1);
        let mut clock = VLineClock::default();
        assert!(clock.tick(9, 0, false, start));
        assert!(!clock.complete(9, 0, boundary)); // nothing was withheld
        assert!(!clock.tick(9, 1, false, early));
        assert!(!clock.complete(9, 1, early));
        assert!(!clock.complete(10, 1, boundary)); // not the frame that missed the tick
        assert!(clock.complete(9, 1, boundary));
        assert!(!clock.complete(9, 1, boundary));
        assert!(!clock.tick(10, 1, false, boundary));
        assert!(!clock.tick(11, 1, false, boundary + VLINE_PERIOD / 2));
        assert!(clock.tick(11, 1, false, boundary + VLINE_PERIOD));
    }

    #[test]
    fn primary_vline_tick_during_present_supersedes_completion() {
        let mut clock = VLineClock::default();
        let start = std::time::Instant::now();
        assert!(clock.tick(7, 0, false, start));
        assert!(!clock.tick(7, 1, false, start + VLINE_PERIOD));
        assert!(clock.tick(8, 1, true, start + VLINE_PERIOD * 2));
        assert!(!clock.complete(7, 1, start + VLINE_PERIOD * 3));
        assert!(!clock.tick(8, 2, false, start + VLINE_PERIOD * 3));
        assert!(clock.complete(8, 2, start + VLINE_PERIOD * 3));
        // Work after the delayed wake can itself miss the next tick.
        assert!(!clock.tick(9, 3, false, start + VLINE_PERIOD * 3 + VLINE_PERIOD / 2));
        assert!(clock.complete(9, 3, start + VLINE_PERIOD * 4));
        for n in 1..=7 {
            assert!(!clock.tick(10, 3, true, start + VLINE_PERIOD * (4 + n)));
        }
        assert!(clock.tick(10, 3, true, start + VLINE_PERIOD * 12));
        assert!(!clock.tick(10, 3, false, start + VLINE_PERIOD * 13));
        assert!(clock.tick(10, 3, false, start + VLINE_PERIOD * 14));
    }

    #[test]
    fn primary_vline_coalesces_busy_frames_but_releases_idle_waiters() {
        let mut clock = VLineClock::default();
        assert!(clock.due(0, 0, false));
        assert!(clock.due(0, 0, false));
        assert!(clock.due(1, 0, false));
        for n in 1..=7 { assert!(!clock.due(1, n, false)); }
        assert!(clock.due(1, 8, false)); // no starvation, even with continuous work
        assert!(clock.due(2, 9, false));
        assert!(clock.due(2, 9, false)); // no lists submitted since present
        assert!(!clock.due(2, 10, false));
        assert!(!clock.due(2, 10, false));
        assert!(clock.due(2, 10, false));
        assert!(clock.due(3, 11, false));
    }

    #[test]
    fn primary_vline_bounds_wakes_while_present_blocks_without_submissions() {
        let mut clock = VLineClock::default();
        for tick in 0..15 {
            assert_eq!(clock.due(1, 0, true), tick == 0 || tick == 8);
        }
        assert!(clock.due(2, 0, true));
        assert!(clock.due(2, 0, false)); // idle clock resumes without new work
    }

    #[test]
    fn dxgix_set_vline_notification_signals_and_unregisters_event() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        unsafe {
            let ev = CreateEventW(ptr::null(), 0, 0, ptr::null());
            assert!(!ev.is_null());
            assert_eq!(DXGIXSetVLineNotification(99, 0, ev), S_OK);
            let w = WaitForSingleObject(ev, 250);
            assert_eq!(w, WAIT_OBJECT_0, "VLine ticker must signal registered event within 250 ms");
            assert_eq!(DXGIXSetVLineNotification(99, 0, ptr::null_mut()), S_OK);
            CloseHandle(ev);
        }
    }

    #[test]
    fn gcn_hardware_sampler_descriptor_decodes_to_valid_d3d11_desc() {
        // CLAMP_X=2, CLAMP_Y=2, CLAMP_Z=0, XY_MIN=LINEAR(1), XY_MAG=POINT(0), MIP=LINEAR(2).
        let d = decode_gcn_sampler_desc([0x12, 0, 0x7A4F_8000, 0]);
        assert_eq!((d.addr_u, d.addr_v, d.addr_w), (3, 3, 1));
        assert_eq!(d.filter, 0x11); // MIN_LINEAR_MAG_POINT_MIP_LINEAR
        assert_eq!(d.max_aniso, 1);
        assert_eq!(d.cmp_func, 1);
        assert_eq!((d.min_lod, d.max_lod), (0.0, 0.0));
        assert!(d.mip_lod_bias.is_finite());

        // Anisotropic + comparison + opaque white border + LOD range [1.0, 8.0].
        let w0 = 0 | (1 << 3) | (6 << 6) | (3 << 9) | (3 << 12); // WRAP, MIRROR, BORDER, aniso=8, LESS_EQUAL
        let w1 = 256 | (2048 << 12);
        let w2 = (3 << 20) | (3 << 22) | (2 << 26); // ANISO_LINEAR + MIP_LINEAR
        let w3 = 2 << 30; // OPAQUE_WHITE
        let a = decode_gcn_sampler_desc([w0, w1, w2, w3]);
        assert_eq!((a.addr_u, a.addr_v, a.addr_w), (1, 2, 4));
        assert_eq!(a.filter, 0xD5); // COMPARISON_ANISOTROPIC
        assert_eq!(a.max_aniso, 8);
        assert_eq!(a.cmp_func, 4); // LESS_EQUAL
        assert_eq!((a.min_lod, a.max_lod), (1.0, 8.0));
        assert_eq!(a.border_color, [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn retail_inline_ce_ring_and_udm_state_replay_on_draw_and_make_ce_space() {
        use std::sync::Mutex;
        static EVENTS: Mutex<Vec<(usize, u32, usize, u32, u32)>> = Mutex::new(Vec::new());

        unsafe extern "system" fn rec_vs_cb(_this: *mut c_void, start: u32, num: u32, arr: *const *mut c_void) {
            if num == 1 && !arr.is_null() {
                EVENTS.lock().unwrap().push((7, start, (*arr) as usize, 0, 0));
            }
        }
        unsafe extern "system" fn rec_ps_shader(_this: *mut c_void, sh: *mut c_void, _cls: *const *mut c_void, _n: u32) {
            EVENTS.lock().unwrap().push((9, 0, sh as usize, 0, 0));
        }
        unsafe extern "system" fn rec_ps_smp(_this: *mut c_void, start: u32, num: u32, arr: *const *mut c_void) {
            if num == 1 && !arr.is_null() {
                EVENTS.lock().unwrap().push((10, start, (*arr) as usize, 0, 0));
            }
        }
        unsafe extern "system" fn rec_vs_shader(_this: *mut c_void, sh: *mut c_void, _cls: *const *mut c_void, _n: u32) {
            EVENTS.lock().unwrap().push((11, 0, sh as usize, 0, 0));
        }
        unsafe extern "system" fn rec_il(_this: *mut c_void, il: *mut c_void) {
            EVENTS.lock().unwrap().push((17, 0, il as usize, 0, 0));
        }
        unsafe extern "system" fn rec_ia_topo(_this: *mut c_void, _topo: u32) {}
        unsafe extern "system" fn rec_ia_vb(
            _this: *mut c_void,
            start: u32,
            num: u32,
            arr: *const *mut c_void,
            strides: *const u32,
            offsets: *const u32,
        ) {
            if num == 1 && !arr.is_null() && !strides.is_null() && !offsets.is_null() {
                EVENTS.lock().unwrap().push((18, start, (*arr) as usize, *strides, *offsets));
            }
        }

        unsafe {
            assert_eq!(std::mem::offset_of!(D3D11ContextXV2Obj, ce_current), 0x50);
            assert_eq!(std::mem::offset_of!(D3D11ContextXV2Obj, ce_end), 0x58);
            assert_eq!(std::mem::offset_of!(D3D11ContextXV2Obj, udm_dirty_flags), 0x168);
            assert_eq!(std::mem::offset_of!(D3D11ContextXV2Obj, udm_input_layout), 0x178);
            assert_eq!(std::mem::offset_of!(D3D11ContextXV2Obj, udm_vs), 0x180);
            assert_eq!(std::mem::offset_of!(D3D11ContextXV2Obj, udm_ps), 0x188);

            let mut pc_vtbl = [0usize; 80];
            pc_vtbl[7] = rec_vs_cb as usize;
            pc_vtbl[9] = rec_ps_shader as usize;
            pc_vtbl[10] = rec_ps_smp as usize;
            pc_vtbl[11] = rec_vs_shader as usize;
            pc_vtbl[17] = rec_il as usize;
            pc_vtbl[18] = rec_ia_vb as usize;
            pc_vtbl[24] = rec_ia_topo as usize;

            #[repr(C)]
            struct MockPcCtx { vtbl: *const usize }
            let mut mock_pc = MockPcCtx { vtbl: pc_vtbl.as_ptr() };

            D3D11_STD_ABI.store(false, Ordering::Release);
            D3D11X_ABI_V2.store(true, Ordering::Release);
            let ctx = wrap_context_x(&mut mock_pc as *mut _ as *mut c_void, ptr::null_mut());
            let v2 = ctx as *mut D3D11ContextXV2Obj;
            assert!(!(*v2).ce_ring_base.is_null());
            assert_eq!((*v2).ce_current, (*v2).ce_ring_base);
            assert!((*v2).ce_end > (*v2).ce_current);

            unsafe extern "system" fn mock_add_ref(_: *mut c_void) -> u32 { 2 }
            unsafe extern "system" fn mock_release(_: *mut c_void) -> u32 { 1 }
            #[repr(C)]
            struct MockObj { vtbl: *const usize }
            let mut obj_vtbl = [0usize; 8];
            obj_vtbl[1] = mock_add_ref as usize;
            obj_vtbl[2] = mock_release as usize;

            let mut m_il = MockObj { vtbl: obj_vtbl.as_ptr() };
            let mut m_vs = MockObj { vtbl: obj_vtbl.as_ptr() };
            let mut m_ps = MockObj { vtbl: obj_vtbl.as_ptr() };
            let mut m_vb = MockObj { vtbl: obj_vtbl.as_ptr() };
            let mut m_cb = MockObj { vtbl: obj_vtbl.as_ptr() };
            let mut m_smp = MockObj { vtbl: obj_vtbl.as_ptr() };

            let pc_il = &mut m_il as *mut MockObj as *mut c_void;
            let pc_vs = &mut m_vs as *mut MockObj as *mut c_void;
            let pc_ps = &mut m_ps as *mut MockObj as *mut c_void;
            let pc_vb = &mut m_vb as *mut MockObj as *mut c_void;
            let pc_cb = &mut m_cb as *mut MockObj as *mut c_void;
            let pc_smp = &mut m_smp as *mut MockObj as *mut c_void;

            let il_wrap = wrap_child(pc_il, ChildKind::State, ptr::null_mut());
            let vs_wrap = wrap_child(pc_vs, ChildKind::State, ptr::null_mut());
            let ps_wrap = wrap_child(pc_ps, ChildKind::State, ptr::null_mut());
            let vb_wrap = wrap_child(pc_vb, ChildKind::Resource, ptr::null_mut());
            let cb_wrap = wrap_child(pc_cb, ChildKind::Resource, ptr::null_mut());
            let smp_wrap = wrap_child(pc_smp, ChildKind::State, ptr::null_mut());
            (*(cb_wrap as *mut D3D11ChildObj)).xbox_data[0] = DESC_CB_MAGIC;
            (*(cb_wrap as *mut D3D11ChildObj)).xbox_data[1] = cb_wrap as usize as u64;
            (*(smp_wrap as *mut D3D11ChildObj)).xbox_data[0] = DESC_SMP_MAGIC;
            (*(smp_wrap as *mut D3D11ChildObj)).xbox_data[1] = pc_smp as usize as u64;

            // 1. Simulate retail inline UDM writes to IL (+0x178), VS (+0x180), PS (+0x188)
            //    plus inline CE ring packets for VS CB slot 2 (0x1C60) and Stage 6 IA VB slot 1 (0x7D80)
            //    with stride=32 packed in bits 48..61 and byte_off=16 in low 32 bits.
            (*v2).udm_input_layout = il_wrap;
            (*v2).udm_vs = vs_wrap;
            (*v2).udm_ps = ps_wrap;
            (*v2).udm_dirty_flags = 0x89 | 0x91 | 0x121;

            let mut cur = (*v2).ce_current;
            // VS CB slot 2: ce_off = 0x1C40 + 2*0x10 = 0x1C60, 4 dwords
            *cur = (3u32 << 16) | 0x1C60;
            ptr::copy_nonoverlapping((cb_wrap as *const u8).add(0x20), cur.add(1).cast(), 16);
            cur = cur.add(5);
            // IA VB slot 1: ce_off = 0x7D70 + 1*0x10 = 0x7D80, 4 dwords
            *cur = (3u32 << 16) | 0x7D80;
            let vb_q0 = DESC_CB_MAGIC.wrapping_add((32u64 << 48) | 16u64);
            let vb_q1 = vb_wrap as usize as u64;
            ptr::copy_nonoverlapping(&vb_q0 as *const u64 as *const u8, cur.add(1).cast(), 8);
            ptr::copy_nonoverlapping(&vb_q1 as *const u64 as *const u8, cur.add(3).cast(), 8);
            cur = cur.add(5);
            (*v2).ce_current = cur;

            EVENTS.lock().unwrap().clear();
            ctx_sync_v2_topology(ctx);
            assert_eq!((*v2).ce_current, (*v2).ce_ring_base);
            assert_eq!((*v2).udm_dirty_flags & (0x08 | 0x10 | 0x20), 0);
            assert_eq!(
                EVENTS.lock().unwrap().clone(),
                vec![
                    (7, 2, pc_cb as usize, 0, 0),
                    (18, 1, pc_vb as usize, 32, 16),
                    (17, 0, pc_il as usize, 0, 0),
                    (11, 0, pc_vs as usize, 0, 0),
                    (9, 0, pc_ps as usize, 0, 0),
                ]
            );

            // 2. Write a PS Sampler packet (0x6A00 + 0x1140 + 0x30 = 0x7B70) and a raw GCN
            //    SQ_BUF_RSRC Stage 6 IA VB packet with non-pointer q1 (must never dereference q1),
            //    then drain via ctx_make_ce_space.
            let mut cur2 = (*v2).ce_current;
            *cur2 = (3u32 << 16) | 0x7B70;
            ptr::copy_nonoverlapping((smp_wrap as *const u8).add(0x20), cur2.add(1).cast(), 16);
            cur2 = cur2.add(5);
            *cur2 = (3u32 << 16) | 0x7D70;
            let raw_vb_q0: u64 = 0x0008_8000_0000_0000;
            let raw_vb_q1: u64 = 0x0002_0000_0000_0004;
            ptr::copy_nonoverlapping(&raw_vb_q0 as *const u64 as *const u8, cur2.add(1).cast(), 8);
            ptr::copy_nonoverlapping(&raw_vb_q1 as *const u64 as *const u8, cur2.add(3).cast(), 8);
            cur2 = cur2.add(5);
            (*v2).ce_current = cur2;

            EVENTS.lock().unwrap().clear();
            let space = ctx_make_ce_space(ctx);
            assert_eq!(space, (*v2).ce_ring_base);
            assert_eq!((*v2).ce_current, (*v2).ce_ring_base);
            assert_eq!(
                EVENTS.lock().unwrap().clone(),
                vec![(10, 3, pc_smp as usize, 0, 0)]
            );

            // Cleanup
            if !(*v2).srv_shadow.is_null() {
                drop(Box::from_raw((*v2).srv_shadow));
                (*v2).srv_shadow = ptr::null_mut();
            }
            if !(*v2).cb_shadow.is_null() {
                drop(Box::from_raw((*v2).cb_shadow));
                (*v2).cb_shadow = ptr::null_mut();
            }
            for uav in &mut (*v2).ce_inline_uavs {
                for p in [uav.pc_uav, uav.staging_buf, uav.gpu_buf] {
                    if !p.is_null() {
                        let rel_p: unsafe extern "system" fn(*mut c_void) -> u32 =
                            std::mem::transmute(pc_slot(p, 2));
                        rel_p(p);
                    }
                }
                *uav = CeInlineUav::EMPTY;
            }
            if !(*v2).ce_ring_base.is_null() {
                drop(Box::from_raw((*v2).ce_ring_base as *mut [u32; CE_RING_DWORDS]));
                (*v2).ce_ring_base = ptr::null_mut();
            }
            drop(Box::from_raw(v2));
            for w in [il_wrap, vs_wrap, ps_wrap, vb_wrap, cb_wrap, smp_wrap] {
                unregister_live_child(w);
                drop(Box::from_raw(w as *mut D3D11ChildObj));
            }
        }
    }

    #[test]
    fn present_crop_validates_scaled_subrects() {
        let base = DxgixPresentArrayParams {
            disable: 0,
            use_previous_buffer: 0,
            src_left: 0,
            src_top: 0,
            src_right: 1280,
            src_bottom: 720,
            dst_x: 0,
            dst_y: 0,
            scale_vert: 1.5,
            scale_horz: 1.5,
            cookie: 0,
            flags: 0,
            _pad: 0,
        };
        assert_eq!(present_crop(&base, 1920, 1080), Some((0, 0, 1280, 720)));
        assert_eq!(present_crop(&DxgixPresentArrayParams { src_right: 1920, src_bottom: 1080, scale_vert: 1.0, scale_horz: 1.0, ..base }, 1920, 1080), None);
        assert_eq!(present_crop(&DxgixPresentArrayParams { disable: 1, ..base }, 1920, 1080), None);
        assert_eq!(present_crop(&DxgixPresentArrayParams { use_previous_buffer: 1, ..base }, 1920, 1080), None);
        assert_eq!(present_crop(&DxgixPresentArrayParams { dst_x: 10, ..base }, 1920, 1080), None);
        assert_eq!(present_crop(&DxgixPresentArrayParams { src_right: 2000, ..base }, 1920, 1080), None);
        assert_eq!(present_crop(&DxgixPresentArrayParams { scale_horz: f32::NAN, ..base }, 1920, 1080), None);
        assert_eq!(present_crop(&DxgixPresentArrayParams { scale_horz: 1.0, ..base }, 1920, 1080), None);
    }

    #[test]
    fn lazy_shader_compiles_once_on_first_unwrap_and_releases_safely() {
        static CALLS: AtomicU32 = AtomicU32::new(0);
        static RELS: AtomicU32 = AtomicU32::new(0);
        #[repr(C)]
        struct FakeObj { vtbl: *const usize }
        unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 {
            RELS.fetch_add(1, Ordering::Relaxed);
            0
        }
        unsafe extern "system" fn fake_create(
            _: *mut c_void, bc: *const c_void, len: usize, _: *mut c_void, out: *mut *mut c_void,
        ) -> HRESULT {
            static OBJ_VTBL: OnceLock<[usize; 4]> = OnceLock::new();
            static FAKE_SHD: OnceLock<usize> = OnceLock::new();
            CALLS.fetch_add(1, Ordering::Relaxed);
            assert!(!bc.is_null() && len == 4);
            let vtbl = OBJ_VTBL.get_or_init(|| [0, 0, fake_release as usize, 0]);
            let obj = *FAKE_SHD.get_or_init(|| {
                Box::into_raw(Box::new(FakeObj { vtbl: vtbl.as_ptr() })) as usize
            });
            *out = obj as *mut c_void;
            S_OK
        }
        unsafe {
            let mut dev_vtbl = [0usize; 20];
            dev_vtbl[18] = fake_create as usize;
            let mut fake_dev = FakeObj { vtbl: dev_vtbl.as_ptr() };
            let dev_ptr = ptr::addr_of_mut!(fake_dev).cast::<c_void>();

            // Unused deferred shader releases cleanly without invoking host Release.
            let unused = wrap_lazy_shader(dev_ptr, 18, Box::new([1, 2, 3, 4]), ptr::null_mut());
            assert_eq!(CALLS.load(Ordering::Relaxed), 0);
            child_release(unused);
            assert_eq!(CALLS.load(Ordering::Relaxed), 0);
            assert_eq!(RELS.load(Ordering::Relaxed), 0);

            // Used deferred shader compiles exactly once on unwrap and releases once.
            let used = wrap_lazy_shader(dev_ptr, 18, Box::new([5, 6, 7, 8]), ptr::null_mut());
            let pc1 = unwrap_pc_child(used);
            let pc2 = unwrap_pc_child(used);
            assert!(!pc1.is_null() && pc1 == pc2);
            assert_eq!(CALLS.load(Ordering::Relaxed), 1);
            child_release(used);
            assert_eq!(RELS.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn depth_srv_format_remap_matches_typeless_depth_resources() {
        assert_eq!(remap_depth_srv_format(44, 40), Some(46));
        assert_eq!(remap_depth_srv_format(44, 45), Some(46));
        assert_eq!(remap_depth_srv_format(44, 22), Some(47));
        assert_eq!(remap_depth_srv_format(39, 40), Some(41));
        assert_eq!(remap_depth_srv_format(53, 55), Some(56));
        assert_eq!(remap_depth_srv_format(19, 20), Some(21));
        assert_eq!(remap_depth_srv_format(19, 47), Some(22));
        assert_eq!(remap_depth_srv_format(28, 40), None);
        assert_eq!(remap_depth_srv_format(44, 28), None);
    }

    #[test]
    fn placement_buffer_bind_flags_enable_uav_for_console_srv_buffers() {
        // Console SRV-only placement buffers allow UAV views; PC D3D11 requires UAV (0x80).
        assert_eq!(normalize_placement_buffer_bind_flags(0x08, 0, false), 0x88);
        assert_eq!(normalize_placement_buffer_bind_flags(0x08, 0x20, false), 0x88);
        assert_eq!(normalize_placement_buffer_bind_flags(0x08, 0x40, false), 0x88);
        assert_eq!(normalize_placement_buffer_bind_flags(0x09, 0, false), 0x89);
        assert_eq!(normalize_placement_buffer_bind_flags(0x88, 0, false), 0x88);
        // Standard D3D11, constant/RT/DS/SO buffers, and incompatible misc flags stay unchanged.
        assert_eq!(normalize_placement_buffer_bind_flags(0x08, 0, true), 0x08);
        assert_eq!(normalize_placement_buffer_bind_flags(0x04, 0, false), 0x04);
        assert_eq!(normalize_placement_buffer_bind_flags(0x0C, 0, false), 0x0C);
        assert_eq!(normalize_placement_buffer_bind_flags(0x28, 0, false), 0x28);
        assert_eq!(normalize_placement_buffer_bind_flags(0x08, 0x02, false), 0x08);
        assert_eq!(normalize_placement_buffer_bind_flags(0x01, 0, false), 0x01);
        assert_eq!(normalize_placement_buffer_bind_flags(0x02, 0, false), 0x02);
    }

    #[test]
    fn uav_buffer_desc_converts_typed_and_raw_descriptors_for_srv_slots() {
        let make = |fmt: u32, dim: u32, first: u32, count: u32, flags: u32| {
            let mut d = [0u8; 20];
            d[0..4].copy_from_slice(&fmt.to_le_bytes());
            d[4..8].copy_from_slice(&dim.to_le_bytes());
            d[8..12].copy_from_slice(&first.to_le_bytes());
            d[12..16].copy_from_slice(&count.to_le_bytes());
            d[16..20].copy_from_slice(&flags.to_le_bytes());
            d
        };
        let typed = uav_buffer_desc_to_srv_desc(make(62, 1, 0, 256, 0)).unwrap();
        assert_eq!(u32::from_le_bytes(typed[0..4].try_into().unwrap()), 62);
        assert_eq!(u32::from_le_bytes(typed[4..8].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(typed[8..12].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(typed[12..16].try_into().unwrap()), 256);
        assert_eq!(u32::from_le_bytes(typed[16..20].try_into().unwrap()), 0);

        let raw = uav_buffer_desc_to_srv_desc(make(39, 1, 4, 64, 1)).unwrap();
        assert_eq!(u32::from_le_bytes(raw[0..4].try_into().unwrap()), 39);
        assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()), 11);
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(raw[12..16].try_into().unwrap()), 64);
        assert_eq!(u32::from_le_bytes(raw[16..20].try_into().unwrap()), 1);

        assert_eq!(uav_buffer_desc_to_srv_desc(make(62, 4, 0, 1, 0)), None);
        assert_eq!(uav_buffer_desc_to_srv_desc(make(62, 1, 0, 0, 0)), None);
    }

    #[test]
    fn view_resource_field_populates_and_releases_parent_resource_ref() {
        unsafe {
            let res_ptr = new_child(ptr::null_mut(), ChildKind::Resource, ptr::null_mut(), None);
            assert_eq!(child_add_ref(res_ptr), 2);

            let view_ptr = new_child(ptr::null_mut(), ChildKind::View, ptr::null_mut(), None);
            populate_view_resource_field(view_ptr, res_ptr);
            let view = &*(view_ptr as *const D3D11ChildObj);
            assert_eq!(view.xbox_data[0], res_ptr as usize as u64);
            assert_eq!(view.view_owns_res_ref, 1);
            let res = &*(res_ptr as *const D3D11ChildObj);
            assert_eq!(res.refs.load(Ordering::Acquire), 3);

            assert_eq!(child_release(view_ptr), 0);
            assert_eq!(res.refs.load(Ordering::Acquire), 2);
            assert_eq!(child_release(res_ptr), 1);
            assert_eq!(child_release(res_ptr), 0);
        }
    }

    #[test]
    fn resident_uav_generation_changes_after_reallocation_at_the_same_address() {
        let entry = |buf| {
            let initial = next_resident_uav_gen();
            GpuResidentUavEntry {
                pc_dev: 1,
                pc_buf: buf,
                pc_uav: 0,
                pc_srv: 0,
                staging_buf: 0,
                va: 0x10000,
                stride: 4,
                num_records: 16,
                byte_len: 64,
                write_gen: initial,
                readback_gen: initial,
                title: false,
            }
        };
        let mut store = GpuResidentUavStore { entries: VecDeque::new() };
        store.entries.push_back(entry(10));
        mark_resident_uav_written(&mut store, 1, 10, 0x10000, 4, 16);
        let old = store.entries.pop_front().unwrap().write_gen;
        store.entries.push_back(entry(20));
        mark_resident_uav_written(&mut store, 1, 20, 0x10000, 4, 16);
        let replacement = store.entries[0].write_gen;
        assert_ne!(old, replacement);
        assert!(replacement > store.entries[0].readback_gen);
        mark_resident_uav_written(&mut store, 1, 10, 0x10000, 4, 16);
        assert_eq!(store.entries[0].write_gen, replacement);
    }

    #[test]
    fn raw_gcn_inline_uav_desc_decodes_buffer_dimensions_and_rejects_images() {
        // 3840x2880 linear 32bpp buffer V#: va=0x12522dc000, stride=4, records=3840*2880.
        let q0 = 0x0004_0012_522d_c000u64;
        let q1 = 0x0002_4fac_00a8_c000u64;
        let d = decode_ce_inline_uav_desc(
            q0 as u32,
            (q0 >> 32) as u32,
            q1 as u32,
            (q1 >> 32) as u32,
        )
        .unwrap();
        assert_eq!(d.va, 0x12_522d_c000);
        assert_eq!(d.stride, 4);
        assert_eq!(d.num_records, 3840 * 2880);
        assert_eq!(d.byte_len, 3840 * 2880 * 4);

        // Zero stride falls back to 4-byte records.
        let z = decode_ce_inline_uav_desc(0x20000, 0x0000_0001, 1024, 0).unwrap();
        assert_eq!(z.va, 0x1_0002_0000);
        assert_eq!(z.stride, 4);
        assert_eq!(z.num_records, 256);
        assert_eq!(z.byte_len, 1024);

        // Rejects image descriptors (TYPE >= 8), low addresses, zero size, and >64 MiB buffers.
        assert_eq!(decode_ce_inline_uav_desc(0x20000, 0x0004_0001, 16, 0x9000_0000), None);
        assert_eq!(decode_ce_inline_uav_desc(0x1000, 0x0004_0000, 16, 0), None);
        assert_eq!(decode_ce_inline_uav_desc(0x20000, 0x0004_0001, 0, 0), None);
        assert_eq!(decode_ce_inline_uav_desc(0x20000, 0x0004_0001, 17 * 1024 * 1024, 0), None);
    }

    #[test]
    fn ce_uav_shadow_retains_subranges_and_removes_stale_entries() {
        let base = 0x7000_1234_0000usize;
        ce_uav_shadow_store_write(base, &[10, 20, 30, 40, 50, 60, 70, 80]);
        assert_eq!(with_ce_uav_shadow(base, 8, |s| s.to_vec()), Some(vec![10, 20, 30, 40, 50, 60, 70, 80]));
        assert_eq!(with_ce_uav_shadow(base + 2, 4, |s| s.to_vec()), Some(vec![30, 40, 50, 60]));
        assert_eq!(with_ce_uav_shadow(base + 6, 4, |s| s.to_vec()), None);
        ce_uav_shadow_remove(base);
        assert_eq!(with_ce_uav_shadow(base, 8, |s| s.to_vec()), None);
    }

    #[test]
    fn raw_uav_gpu_copy_mode_accepts_linear_and_legacy_tiled_32bpp_surfaces() {
        assert_eq!(raw_uav_gpu_copy_mode(8, false, 0, 28, 3840, 2880, 3840, 4, 3840 * 2880 * 4), Some((0, 3840)));
        assert_eq!(raw_uav_gpu_copy_mode(8, false, 0, 87, 3840, 2880, 3840, 4, 3840 * 2880 * 4), Some((1, 3840)));
        assert_eq!(raw_uav_gpu_copy_mode(8, false, 0, 88, 3840, 2880, 3840, 4, 3840 * 2880 * 4), Some((2, 3840)));
        assert_eq!(raw_uav_gpu_copy_mode(0, false, 0, 88, 1280, 720, 0, 4, 1280 * 720 * 4), Some((2, 1280)));
        // Legacy 32x32 macro-tiled 2D (compat_tile=4) sets bit 2 and aligns pitch to 32 texels.
        assert_eq!(raw_uav_gpu_copy_mode(8, true, 0, 88, 3840, 2880, 3840, 4, 3840 * 2880 * 4), Some((6, 3840)));
        assert_eq!(raw_uav_gpu_copy_mode(8, true, 0, 87, 64, 48, 64, 4, 64 * 64 * 4), Some((5, 64)));
        assert_eq!(raw_uav_gpu_copy_mode(8, true, 0, 28, 50, 40, 50, 4, 64 * 64 * 4), Some((4, 64)));
        // Two texels of 16 bits in a dword.
        assert_eq!(raw_uav_gpu_copy_mode(8, true, 0, 85, 3840, 2880, 3840, 4, 3840 * 2880 * 2), Some((20, 3840)));
        assert_eq!(raw_uav_gpu_copy_mode(8, true, 0, 56, 50, 40, 50, 4, 64 * 64 * 2), Some((21, 64)));
        assert_eq!(raw_uav_gpu_copy_mode(8, false, 0, 85, 64, 48, 64, 4, 64 * 48 * 2 - 4), None);
        // Rejects non-linear tile modes, endian swap, padded linear pitch, other texel sizes, and short buffers.
        assert_eq!(raw_uav_gpu_copy_mode(8, true, 0, 88, 64, 48, 64, 4, 64 * 48 * 4), None);
        assert_eq!(raw_uav_gpu_copy_mode(13, false, 0, 88, 3840, 2880, 3840, 4, 3840 * 2880 * 4), None);
        assert_eq!(raw_uav_gpu_copy_mode(8, false, 2, 88, 3840, 2880, 3840, 4, 3840 * 2880 * 4), None);
        assert_eq!(raw_uav_gpu_copy_mode(8, false, 0, 88, 3840, 2880, 4096, 4, 4096 * 2880 * 4), None);
        assert_eq!(raw_uav_gpu_copy_mode(8, false, 0, 61, 3840, 2880, 3840, 4, 3840 * 2880 * 4), None);
        assert_eq!(raw_uav_gpu_copy_mode(8, false, 0, 88, 3840, 2880, 3840, 8, 3840 * 2880 * 8), None);
        assert_eq!(raw_uav_gpu_copy_mode(8, false, 0, 88, 3840, 2880, 3840, 4, 3840 * 2880 * 4 - 4), None);
    }

    #[test]
    fn gpu_legacy_tiled_2d_idx_matches_cpu_detiler_for_32bpp() {
        for (bw, bh) in [(64usize, 48usize), (128usize, 96usize), (3840usize, 2880usize)] {
            let aligned_pitch = bw.next_multiple_of(32);
            let step_x = if bw > 256 { 37 } else { 1 };
            let step_y = if bh > 256 { 41 } else { 1 };
            for y in (0..bh).step_by(step_y) {
                for x in (0..bw).step_by(step_x) {
                    assert_eq!(
                        legacy_tiled_2d_u32_idx(x as u32, y as u32, aligned_pitch as u32) as usize,
                        legacy_tiled_2d_element_offset(x, y, aligned_pitch, 2),
                        "mismatch at ({x}, {y}) for {bw}x{bh}"
                    );
                }
            }
        }
    }

    #[test]
    fn gcn_image_format_decoder_maps_common_xbox_formats() {
        assert_eq!(decode_gcn_img_dxgi_format(10, 0, (6, 5, 4, 7)), Some(87)); // B8G8R8A8_UNORM
        assert_eq!(decode_gcn_img_dxgi_format(10, 9, (6, 5, 4, 7)), Some(91)); // B8G8R8A8_UNORM_SRGB
        assert_eq!(decode_gcn_img_dxgi_format(10, 0, (4, 5, 6, 7)), Some(28)); // R8G8B8A8_UNORM
        assert_eq!(decode_gcn_img_dxgi_format(1, 0, (0, 0, 0, 4)), Some(65));  // A8_UNORM
        assert_eq!(decode_gcn_img_dxgi_format(1, 0, (4, 0, 0, 1)), Some(61));  // R8_UNORM
        assert_eq!(decode_gcn_img_dxgi_format(35, 0, (4, 5, 6, 7)), Some(71)); // BC1_UNORM
        assert_eq!(decode_gcn_img_dxgi_format(37, 9, (4, 5, 6, 7)), Some(78)); // BC3_UNORM_SRGB
    }

    #[test]
    fn packed_422_images_expand_with_shared_chroma_and_component_selection() {
        let identity = (4, 5, 6, 7);
        let bg_rg = gcn_packed_422(33).unwrap();
        let gb_gr = gcn_packed_422(32).unwrap();
        assert_eq!(gcn_packed_422(10), None);
        // G0 R G1 B, and the same two texels as R G0 B G1.
        let expected = [20, 10, 30, 0xFF, 20, 11, 30, 0xFF];
        assert_eq!(expand_packed_422(&[10, 20, 11, 30], 2, 1, bg_rg, identity), expected);
        assert_eq!(expand_packed_422(&[20, 10, 30, 11], 2, 1, gb_gr, identity), expected);
        // Selectors: green, blue, red, one; and constant zero.
        assert_eq!(
            expand_packed_422(&[10, 20, 11, 30], 2, 1, bg_rg, (5, 6, 4, 1)),
            [10, 30, 20, 0xFF, 11, 30, 20, 0xFF]
        );
        assert_eq!(expand_packed_422(&[10, 20, 11, 30], 1, 1, bg_rg, (0, 0, 0, 0)), [0; 4]);
        // An odd width still takes a whole pair per row.
        let rows = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18];
        let out = expand_packed_422(&rows, 3, 2, bg_rg, identity);
        assert_eq!(out.len(), 3 * 2 * 4);
        assert_eq!(out[8..12], [6, 5, 8, 0xFF]);
        assert_eq!(out[12..16], [12, 11, 14, 0xFF]);
        assert_eq!(out[20..24], [16, 15, 18, 0xFF]);
    }

    #[test]
    fn gcn_endian_swap_modes_match_hardware_layouts() {
        let mut b0 = [0x44, 0xA0, 0x00, 0x00];
        apply_gcn_endian_swap(&mut b0, 0);
        assert_eq!(b0, [0x44, 0xA0, 0x00, 0x00]);

        let mut b1 = [0x01, 0x02, 0x03, 0x04];
        apply_gcn_endian_swap(&mut b1, 1);
        assert_eq!(b1, [0x02, 0x01, 0x04, 0x03]);

        // Big-endian 1280.0f (0x44A00000) -> little-endian 1280.0f
        let mut b2 = [0x44, 0xA0, 0x00, 0x00];
        apply_gcn_endian_swap(&mut b2, 2);
        assert_eq!(f32::from_le_bytes(b2), 1280.0f32);

        let mut b3 = [0x01, 0x02, 0x03, 0x04];
        apply_gcn_endian_swap(&mut b3, 3);
        assert_eq!(b3, [0x03, 0x04, 0x01, 0x02]);
    }

    #[test]
    fn legacy_32x32_tiled_2d_addressing_is_bijective_and_detiles_roundtrip() {
        for log2_bpe in 0u32..=4 {
            let (w, h) = (64usize, 64usize);
            let mut seen = vec![false; w * h];
            for y in 0..h {
                for x in 0..w {
                    let off = legacy_tiled_2d_element_offset(x, y, w, log2_bpe);
                    assert!(off < w * h, "offset out of bounds for log2_bpe={log2_bpe}");
                    assert!(!seen[off], "duplicate offset {off} for log2_bpe={log2_bpe}");
                    seen[off] = true;
                }
            }
        }
        // Round-trip 32bpp 64x48 surface (aligned height 64)
        let (bw, bh, ap, ah) = (64usize, 48usize, 64usize, 64usize);
        let mut tiled = vec![0u8; ap * ah * 4];
        for y in 0..bh {
            for x in 0..bw {
                let off = legacy_tiled_2d_element_offset(x, y, ap, 2) * 4;
                let tag = ((y as u32) << 16) | (x as u32);
                tiled[off..off + 4].copy_from_slice(&tag.to_le_bytes());
            }
        }
        let linear = detile_legacy_2d_mip0(&tiled, bw, bh, ap, 2);
        for y in 0..bh {
            for x in 0..bw {
                let d = (y * bw + x) * 4;
                let got = u32::from_le_bytes(linear[d..d + 4].try_into().unwrap());
                assert_eq!(got, ((y as u32) << 16) | (x as u32));
            }
        }
    }

    #[test]
    fn pc_bc_texture_alloc_layout_preserves_exact_non_multiple_of_4_sizes() {
        // Non-BC and already 4x-aligned BC keep mip 0 directly.
        assert_eq!(pc_bc_texture_alloc_layout(95, 96, 1), (95, 96, 1, 0));
        assert_eq!(pc_bc_texture_alloc_layout(128, 64, 4), (128, 64, 1, 0));
        // Even non-4x BC uses 2x parent mip (target mip 1 has exact logical dimensions).
        assert_eq!(pc_bc_texture_alloc_layout(286, 354, 4), (572, 708, 2, 1));
        assert_eq!(pc_bc_texture_alloc_layout(692, 158, 4), (1384, 316, 2, 1));
        // Odd non-4x BC uses 4x parent mip chain (target mip 2 has exact logical dimensions).
        assert_eq!(pc_bc_texture_alloc_layout(95, 96, 4), (380, 384, 3, 2));
        assert_eq!(pc_bc_texture_alloc_layout(1, 1, 4), (4, 4, 3, 2));
        // Oversized non-4x BC falls back to rounding up to a multiple of 4.
        assert_eq!(pc_bc_texture_alloc_layout(4097, 100, 4), (4100, 100, 1, 0));
        assert_eq!(pc_bc_texture_alloc_layout(8194, 100, 4), (8196, 100, 1, 0));

        let desc = tex2d_mip_srv_desc(77, 2);
        assert_eq!(u32::from_le_bytes(desc[0..4].try_into().unwrap()), 77);
        assert_eq!(u32::from_le_bytes(desc[4..8].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(desc[8..12].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(desc[12..16].try_into().unwrap()), 1);
    }

    #[test]
    fn parse_dxbc_cs_uav_mask_decodes_sm50_and_rejects_sm51_or_extended() {
        let make_dxbc = |ver: u32, tokens: &[u32]| -> Vec<u8> {
            let chunk_off = 36u32;
            let mut body = vec![ver, (tokens.len() + 2) as u32];
            body.extend_from_slice(tokens);
            let mut blob = Vec::new();
            blob.extend_from_slice(b"DXBC");
            blob.extend_from_slice(&[0u8; 16]); // hash
            blob.extend_from_slice(&1u32.to_le_bytes()); // version
            let total_size = chunk_off + 8 + (body.len() as u32) * 4;
            blob.extend_from_slice(&total_size.to_le_bytes());
            blob.extend_from_slice(&1u32.to_le_bytes()); // chunk count
            blob.extend_from_slice(&chunk_off.to_le_bytes());
            blob.extend_from_slice(b"SHEX");
            blob.extend_from_slice(&((body.len() as u32) * 4).to_le_bytes());
            for w in body {
                blob.extend_from_slice(&w.to_le_bytes());
            }
            blob
        };

        // SM5.0 CS with no UAV declarations -> valid empty mask (0x100).
        let no_uav = make_dxbc(0x0005_0050, &[0x0100_003e]); // ret (len=1)
        assert_eq!(parse_dxbc_cs_uav_mask(&no_uav), Some(0x100));

        // SM5.0 CS with dcl_uav_raw (0x9d, len=3) on u0 and dcl_uav_structured (0x9e, len=4) on u3.
        let with_uavs = make_dxbc(
            0x0005_0050,
            &[
                (3u32 << 24) | 0x9d, 0x0010_0000, 0,
                (4u32 << 24) | 0x9e, 0x0010_0000, 3, 16,
                (1u32 << 24) | 0x3e,
            ],
        );
        assert_eq!(parse_dxbc_cs_uav_mask(&with_uavs), Some(0x100 | (1 << 0) | (1 << 3)));

        // SM5.1 -> unknown (None).
        let sm51 = make_dxbc(0x0005_0051, &[(1u32 << 24) | 0x3e]);
        assert_eq!(parse_dxbc_cs_uav_mask(&sm51), None);

        // Extended operand token bit -> unknown (None).
        let ext = make_dxbc(0x0005_0050, &[(3u32 << 24) | 0x9d, 0x8010_0000, 0]);
        assert_eq!(parse_dxbc_cs_uav_mask(&ext), None);

        // Malformed header -> None.
        assert_eq!(parse_dxbc_cs_uav_mask(b"NOPE"), None);
    }

    #[test]
    fn merge_ce_uav_diff_writes_only_changed_dwords_and_updates_seed() {
        let mut seed = vec![0x11u8; 16];
        let mut gpu = seed.clone();
        let mut writes: Vec<(usize, [u8; 4])> = Vec::new();
        assert_eq!(
            merge_ce_uav_diff(&mut seed, &gpu, |off, b| writes.push((off, b.try_into().unwrap()))),
            0
        );
        assert!(writes.is_empty());

        gpu[4..8].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        gpu[12..16].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);
        let changed = merge_ce_uav_diff(&mut seed, &gpu, |off, b| {
            writes.push((off, b.try_into().unwrap()));
        });
        assert_eq!(changed, 2);
        assert_eq!(writes, vec![(4, [0xAA, 0xBB, 0xCC, 0xDD]), (12, [0x01, 0x02, 0x03, 0x04])]);
        assert_eq!(seed, gpu);

        // Re-running with identical GPU output writes nothing.
        writes.clear();
        assert_eq!(
            merge_ce_uav_diff(&mut seed, &gpu, |off, b| writes.push((off, b.try_into().unwrap()))),
            0
        );
        assert!(writes.is_empty());
    }

    #[test]
    fn raw_export_tex_plan_covers_bc1_to_bc5_and_32_bit_and_refuses_unsupported() {
        for fmt in [71u32, 72, 80, 81] {
            let p = raw_export_tex_plan(8, 4, fmt, 64, 64, 64).unwrap();
            assert_eq!((p.log2_bpe, p.copy_mode, p.bw, p.bh, p.src_pitch, p.need_bytes), (3, 4, 16, 16, 32, 32 * 32 * 8));
            let p0 = raw_export_tex_plan(0, 0, fmt, 66, 66, 0).unwrap();
            assert_eq!((p0.copy_mode, p0.bw, p0.bh, p0.src_pitch, p0.need_bytes), (0, 17, 17, 17, 17 * 17 * 8));
            let p2 = raw_export_tex_plan(8, 2, fmt, 100, 68, 128).unwrap();
            assert_eq!((p2.copy_mode, p2.bw, p2.bh, p2.src_pitch, p2.need_bytes), (0, 25, 17, 32, (16 * 32 + 25) * 8));
        }
        for fmt in [74u32, 75, 77, 78, 83, 84] {
            let p = raw_export_tex_plan(8, 4, fmt, 95, 96, 128).unwrap();
            assert_eq!((p.log2_bpe, p.copy_mode, p.bw, p.bh, p.src_pitch, p.need_bytes), (4, 4, 24, 24, 32, 32 * 32 * 16));
            let pl = raw_export_tex_plan(0, 2, fmt, 95, 96, 64).unwrap();
            assert_eq!((pl.copy_mode, pl.src_pitch, pl.need_bytes), (0, 24, 24 * 24 * 16));
        }
        for (fmt, temp) in [(28u32, 27u32), (29, 27), (87, 90), (91, 90), (88, 92), (93, 92), (41, 39), (42, 39), (43, 39)] {
            let p = raw_export_tex_plan(8, 4, fmt, 100, 33, 130).unwrap();
            assert_eq!((p.log2_bpe, p.temp_fmt, p.copy_mode, p.bw, p.bh, p.src_pitch, p.need_bytes), (2, temp, 4, 100, 33, 160, 160 * 64 * 4));
            let pl = raw_export_tex_plan(0, 0, fmt, 100, 33, 130).unwrap();
            assert_eq!((pl.copy_mode, pl.src_pitch, pl.need_bytes), (0, 130, (32 * 130 + 100) * 4));
            // A pitch below the width isn't used.
            assert_eq!(raw_export_tex_plan(8, 2, fmt, 100, 33, 64).unwrap().src_pitch, 100);
            assert!(raw_export_tex_plan(8, 2, fmt, 8192, 1024, 8192).is_some());
            assert_eq!(raw_export_tex_plan(8, 2, fmt, 8192, 1025, 8192), None); // above 32 MiB
        }
        for bad in [0u32, 24, 26, 30, 31, 34, 61, 98] {
            assert_eq!(raw_export_tex_plan(8, 4, bad, 64, 64, 64), None);
        }
        for (tm, ct, w, h) in [(8, 4, 0, 64), (8, 4, 64, 0), (8, 4, 8193, 64), (8, 4, 64, 8193), (10, 4, 64, 64), (8, 3, 64, 64), (8, 5, 64, 64)] {
            assert_eq!(raw_export_tex_plan(tm, ct, 71, w, h, 64), None);
            assert_eq!(raw_export_tex_plan(tm, ct, 28, w, h, 64), None);
        }
    }

    #[test]
    fn gpu_export_blit_matches_cpu_for_all_formats_tiled_linear_mips_and_refusals() {
        use windows::Win32::Graphics::Direct3D11::{
            ID3D11Buffer, ID3D11Texture2D, D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_QUERY_DESC, D3D11_QUERY_OCCLUSION_PREDICATE,
        };
        const NAME: &str = "gpu_export_blit_matches_cpu_for_all_formats_tiled_linear_mips_and_refusals";

        let (mut dev, mut ctx) = (None, None);
        if unsafe { D3D11CreateDevice(None, D3D_DRIVER_TYPE_WARP, Default::default(), D3D11_CREATE_DEVICE_FLAG(0), None, D3D11_SDK_VERSION, Some(&mut dev), None, Some(&mut ctx)) }.is_err() {
            println!("SKIPPED {NAME}: no D3D11 WARP device");
            return;
        }
        if crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic("[numthreads(1,1,1)] void main(){}", "cs_5_0").is_none() {
            println!("SKIPPED {NAME}: FXC unavailable");
            return;
        }
        let (dev, ctx) = (dev.unwrap(), ctx.unwrap());
        let (pc_dev, imm) = (dev.as_raw(), ctx.as_raw());
        let cases = [
            // (label, compat, dxgi_fmt, width, height, pitch_texels, swap, src_off, exp_mip)
            ("bc1_unorm_tiled_64_sw0", 4u32, 71u32, 64u32, 64u32, 64u32, 0u32, 0u32, 0u32),
            ("bc1_srgb_tiled_64_sw1", 4, 72, 64, 64, 64, 1, 0, 0),
            ("bc4_unorm_tiled_64_sw2", 4, 80, 64, 64, 64, 2, 0, 0),
            ("bc4_snorm_tiled_64_sw3", 4, 81, 64, 64, 64, 3, 0, 0),
            ("bc2_unorm_tiled_64_sw0", 4, 74, 64, 64, 64, 0, 0, 0),
            ("bc2_srgb_tiled_64_sw1", 4, 75, 64, 64, 64, 1, 0, 0),
            ("bc3_unorm_tiled_64_sw2", 4, 77, 64, 64, 64, 2, 0, 0),
            ("bc3_srgb_tiled_64_sw3", 4, 78, 64, 64, 64, 3, 0, 0),
            ("bc5_unorm_tiled_64_sw2", 4, 83, 64, 64, 64, 2, 0, 0),
            ("bc5_snorm_tiled_64_sw1", 4, 84, 64, 64, 64, 1, 0, 0),
            ("bc1_macro_260x132_p384_sw2", 4, 71, 260, 132, 384, 2, 0, 0),
            ("bc3_macro_260x132_p384_sw1", 4, 77, 260, 132, 384, 1, 0, 0),
            ("bc1_lin_pad_off256_sw2", 2, 71, 100, 68, 128, 2, 256, 0),
            ("bc3_lin_pad_off256_sw0", 2, 77, 100, 68, 128, 0, 256, 0),
            ("bc1_mip1_66x66_tiled_sw2", 4, 71, 66, 66, 66, 2, 0, 1),
            ("bc3_mip2_95x96_tiled_sw0", 4, 77, 95, 96, 128, 0, 0, 2),
            ("rgba8_tiled_64_sw0", 4, 28, 64, 64, 64, 0, 0, 0),
            ("rgba8_srgb_tiled_100x70_p160_sw1", 4, 29, 100, 70, 160, 1, 0, 0),
            ("bgra8_tiled_100x70_p130_off256_sw2", 4, 87, 100, 70, 130, 2, 256, 0),
            ("bgra8_srgb_tiled_33x17_sw3", 4, 91, 33, 17, 33, 3, 0, 0),
            ("bgrx8_tiled_64_sw2", 4, 88, 64, 64, 64, 2, 0, 0),
            ("r32_float_tiled_260x132_p384_sw2", 4, 41, 260, 132, 384, 2, 4, 0),
            ("rgba8_lin_pad_off256_sw2", 2, 28, 100, 68, 128, 2, 256, 0),
            ("bgra8_lin_pad_off4_sw0", 2, 87, 101, 67, 128, 0, 4, 0),
            ("bgrx8_srgb_lin_sw1", 0, 93, 64, 64, 64, 1, 0, 0),
            ("r32_uint_lin_pad_sw3", 2, 42, 100, 68, 128, 3, 0, 0),
            ("r32_sint_lin_1x1_sw2", 2, 43, 1, 1, 1, 2, 0, 0),
        ];
        unsafe {
            for (label, compat, dxgi_fmt, width, height, pitch_texels, swap, src_off, exp_mip) in cases {
                let plan = raw_export_tex_plan(8, compat, dxgi_fmt, width, height, pitch_texels).unwrap();
                let (bpe, bw, bh) = (1usize << plan.log2_bpe, plan.bw as usize, plan.bh as usize);
                let (dst_row_pitch, src_pitch_bytes) = (bw * bpe, plan.src_pitch as usize * bpe);
                let payload: Vec<u8> = (0..plan.need_bytes)
                    .map(|i| ((i.wrapping_mul(37)) ^ (i >> 5) ^ (dxgi_fmt as usize) ^ 0x5A) as u8)
                    .collect();
                let mut cpu = if compat == 4 {
                    detile_legacy_2d_mip0(&payload, bw, bh, plan.src_pitch as usize, plan.log2_bpe)
                } else {
                    let mut out = vec![0u8; bh * dst_row_pitch];
                    for r in 0..bh {
                        out[r * dst_row_pitch..(r + 1) * dst_row_pitch]
                            .copy_from_slice(&payload[r * src_pitch_bytes..r * src_pitch_bytes + dst_row_pitch]);
                    }
                    out
                };
                if swap != 0 { apply_gcn_endian_swap(&mut cpu, swap); }
                let mut full_src = vec![0xCCu8; src_off as usize];
                full_src.extend_from_slice(&payload);
                let buf_desc = D3D11_BUFFER_DESC { ByteWidth: full_src.len() as u32, Usage: D3D11_USAGE_DEFAULT, BindFlags: 0x08, CPUAccessFlags: 0, MiscFlags: 0, StructureByteStride: 0 };
                let init = D3D11_SUBRESOURCE_DATA { pSysMem: full_src.as_ptr().cast(), SysMemPitch: 0, SysMemSlicePitch: 0 };
                let mut src_buf: Option<ID3D11Buffer> = None;
                dev.CreateBuffer(&buf_desc, Some(&init), Some(&mut src_buf)).expect(label);
                let src_buf = src_buf.unwrap();

                let (alloc_w, alloc_h, mip_levels, target_mip) = pc_bc_texture_alloc_layout(width, height, plan.block_dim as usize);
                assert_eq!(target_mip, exp_mip, "{label}: target_mip");
                let tex_desc = D3D11_TEXTURE2D_DESC {
                    Width: alloc_w, Height: alloc_h, MipLevels: mip_levels, ArraySize: 1,
                    Format: DXGI_FORMAT(dxgi_fmt as i32), SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Usage: D3D11_USAGE_DEFAULT, BindFlags: 0x08, CPUAccessFlags: 0, MiscFlags: 0,
                };
                let stg_desc = D3D11_TEXTURE2D_DESC { Usage: D3D11_USAGE_STAGING, BindFlags: 0, CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32, ..tex_desc };
                let (mut dst_tex, mut stg_tex): (Option<ID3D11Texture2D>, Option<ID3D11Texture2D>) = (None, None);
                dev.CreateTexture2D(&tex_desc, None, Some(&mut dst_tex)).expect(label);
                dev.CreateTexture2D(&stg_desc, None, Some(&mut stg_tex)).expect(label);
                let (dst_tex, stg_tex) = (dst_tex.unwrap(), stg_tex.unwrap());
                let (src_raw, dst_raw, len) = (src_buf.as_raw(), dst_tex.as_raw(), payload.len() as u32);
                assert!(gpu_uav_blit::copy_export_buf_to_tex(
                    pc_dev, imm, src_raw, src_off, len, dst_raw, target_mip,
                    plan.bw, plan.bh, plan.copy_mode | (swap << 3), plan.src_pitch, plan.temp_fmt,
                ), "{label}: copy_export_buf_to_tex failed");
                ctx.CopySubresourceRegion(&*stg_tex, target_mip, 0, 0, 0, &*dst_tex, target_mip, None);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                ctx.Map(&*stg_tex, target_mip, D3D11_MAP_READ, 0, Some(&mut mapped)).expect(label);
                for row in 0..bh {
                    let got = std::slice::from_raw_parts((mapped.pData as *const u8).add(row * mapped.RowPitch as usize), dst_row_pitch);
                    assert_eq!(got, &cpu[row * dst_row_pitch..(row + 1) * dst_row_pitch], "{label}: row {row}");
                }
                ctx.Unmap(&*stg_tex, target_mip);
                if label == "bc1_unorm_tiled_64_sw0" {
                    let bad: [( *mut c_void, u32, u32, *mut c_void, u32, u32, u32, u32, u32 ); 16] = [
                        (src_raw, 0, len, dst_raw, 16, 16, 4, 32, 28), (src_raw, 0, len, dst_raw, 16, 16, 4, 32, 0),
                        (src_raw, 0, len, dst_raw, 0, 16, 4, 32, 17),  (src_raw, 0, len, dst_raw, 16, 0, 4, 32, 17),
                        (src_raw, 0, len, dst_raw, 2049, 16, 4, 2080, 17), (src_raw, 0, 0, dst_raw, 16, 16, 4, 32, 17),
                        (src_raw, 0, 6, dst_raw, 16, 16, 4, 32, 17),   (src_raw, 2, len, dst_raw, 16, 16, 4, 32, 17),
                        (src_raw, u32::MAX - 3, len, dst_raw, 16, 16, 4, 32, 17), (src_raw, 0, len, dst_raw, 16, 16, 0, 8, 17),
                        (src_raw, 0, len, dst_raw, 16, 16, 4, 30, 17), (src_raw, 0, len, dst_raw, 16, 16, 0x20, 32, 17),
                        (src_raw, 0, len, dst_raw, 16, 16, 0x01, 32, 17), (ptr::null_mut(), 0, len, dst_raw, 16, 16, 4, 32, 17),
                        (src_raw, 0, len, ptr::null_mut(), 16, 16, 4, 32, 17), (src_raw, 0, len, dst_raw, 8193, 16, 4, 8224, 27),
                    ];
                    for (sb, off, bl, db, x, y, m, p, fmt) in bad {
                        assert!(!gpu_uav_blit::copy_export_buf_to_tex(pc_dev, imm, sb, off, bl, db, 0, x, y, m, p, fmt));
                    }
                    // A predicate may skip the copy, so it has to be refused although it is valid.
                    let mut predicate = None;
                    let desc = D3D11_QUERY_DESC { Query: D3D11_QUERY_OCCLUSION_PREDICATE, MiscFlags: 0 };
                    dev.CreatePredicate(&desc, Some(&mut predicate)).expect(label);
                    ctx.SetPredication(predicate.as_ref(), false);
                    assert!(!gpu_uav_blit::copy_export_buf_to_tex(
                        pc_dev, imm, src_raw, src_off, len, dst_raw, target_mip,
                        plan.bw, plan.bh, plan.copy_mode, plan.src_pitch, plan.temp_fmt,
                    ));
                    ctx.SetPredication(None, false);
                }
            }
        }
    }

    unsafe fn dispatch_with_count(va: usize, len: usize) -> ((usize, usize), usize) {
        let q = std::cell::Cell::new(0usize);
        let got = dispatch_prefixes_with(
            va,
            len,
            |p| {
                q.set(q.get() + 1);
                unsafe { writable_cpu_bytes(p) }
            },
            |p| {
                q.set(q.get() + 1);
                unsafe { readable_cpu_bytes(p) }
            },
        );
        (got, q.get())
    }

    /// Calls `dispatch_with_count` until an entry is kept and the follow-up call hits it
    /// (retrying if another test thread advances a global epoch in between).
    unsafe fn prime_and_assert_hit(va: usize, len: usize, expected: (usize, usize)) {
        for _ in 0..8 {
            let (first, _) = dispatch_with_count(va, len);
            assert_eq!(first, expected);
            let (second, q2) = dispatch_with_count(va, len);
            assert_eq!(second, expected);
            if q2 == 0 {
                return;
            }
        }
        panic!("expected cached dispatch_prefixes hit for {va:#x} len={len}");
    }

    /// The kept answer ends with `free`, and the next one says that nothing is there. Another
    /// test thread can get the freed address right away, then it is tried with new memory.
    unsafe fn assert_free_ends_answer(free: impl Fn(*mut c_void)) {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
        for _ in 0..8 {
            let p = VirtualAlloc(ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!p.is_null());
            prime_and_assert_hit(p as usize, 8192, (8192, 8192));
            free(p);
            let (got, queries) = dispatch_with_count(p as usize, 8192);
            assert!(queries > 0);
            if got == (0, 0) { return; }
        }
        panic!("the freed memory still counts as readable or writable");
    }

    #[test]
    fn kept_dispatch_answers_follow_watches_and_protections() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE,
        };
        let _wl = tex_watch::tests::lock();
        unsafe {
            let p = VirtualAlloc(ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!p.is_null());
            let va = p as usize;
            prime_and_assert_hit(va, 8192, (8192, 8192));

            let _tok = tex_watch::arm_for_test(va + 4096, 64).expect("arm");
            assert_eq!(dispatch_with_count(va, 8192), ((4096, 4096), 2));
            assert_eq!(dispatch_with_count(va, 8192), ((4096, 4096), 2));

            tex_watch::before_kernel_write(va + 4096, 1);
            prime_and_assert_hit(va, 8192, (8192, 8192));

            let mut old = 0u32;
            assert_ne!(crate::hle::kernelx::VirtualProtect(p, 8192, PAGE_READONLY, &mut old), 0);
            prime_and_assert_hit(va, 8192, (0, 8192));

            assert_ne!(crate::hle::kernelx::VirtualProtect(p, 8192, PAGE_READWRITE, &mut old), 0);
            prime_and_assert_hit(va, 8192, (8192, 8192));

            assert_ne!(crate::hle::kernelx::VirtualProtect(p, 8192, PAGE_READONLY, &mut old), 0);
            prime_and_assert_hit(va, 8192, (0, 8192));

            // Raw VirtualAlloc has reserved_from(va) == 0 in VirtualFree; residency epoch still invalidates.
            assert_ne!(crate::hle::kernelx::VirtualFree(p, 0, MEM_RELEASE), 0);
            assert!(dispatch_with_count(va, 8192).1 > 0);
            assert_free_ends_answer(|p| assert_ne!(crate::hle::kernelx::VirtualFree(p, 0, MEM_RELEASE), 0));
        }
    }

    #[test]
    fn kept_dispatch_answers_end_on_noaccess_decommit_recommit_d3d_free_and_memory_change() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        };
        let _wl = tex_watch::tests::lock();
        unsafe {
            let p = VirtualAlloc(ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!p.is_null());
            let va = p as usize;
            prime_and_assert_hit(va, 8192, (8192, 8192));

            let mut old = 0u32;
            assert_ne!(crate::hle::kernelx::VirtualProtect(p, 8192, PAGE_NOACCESS, &mut old), 0);
            let (after_na, q_na) = dispatch_with_count(va, 8192);
            assert_eq!(after_na, (0, 0));
            assert!(q_na > 0);

            assert_ne!(crate::hle::kernelx::VirtualProtect(p, 8192, PAGE_READONLY, &mut old), 0);
            prime_and_assert_hit(va, 8192, (0, 8192));

            assert_eq!(crate::hle::kernelx::VirtualAlloc(p, 8192, MEM_COMMIT, PAGE_READWRITE), p);
            prime_and_assert_hit(va, 8192, (8192, 8192));

            assert_ne!(crate::hle::kernelx::VirtualFree(p, 8192, MEM_DECOMMIT), 0);
            let (after_dec, q_dec) = dispatch_with_count(va, 8192);
            assert_eq!(after_dec, (0, 0));
            assert!(q_dec > 0);
            assert_ne!(crate::hle::kernelx::VirtualFree(p, 0, MEM_RELEASE), 0);

            assert_free_ends_answer(|p| assert_eq!(D3DFreeGraphicsMemory(p), S_OK));

            let p3 = VirtualAlloc(ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!p3.is_null());
            let va3 = p3 as usize;
            prime_and_assert_hit(va3, 8192, (8192, 8192));
            crate::hle::kernelx::note_memory_change_for_test(va3, va3 + 8192);
            let (after_mc, q_mc) = dispatch_with_count(va3, 8192);
            assert_eq!(after_mc, (8192, 8192));
            assert!(q_mc > 0);
            assert_ne!(crate::hle::kernelx::VirtualFree(p3, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn replay_ce_packets_advances_past_dead_or_null_cs_uav() {
        #[repr(C)]
        struct MockCtx {
            vtbl: *const usize,
            uavs: Vec<(u32, usize, u32)>,
        }
        unsafe extern "system" fn set_uav(
            this: *mut c_void,
            start: u32,
            num: u32,
            pp: *const *mut c_void,
            counts: *const u32,
        ) {
            let m = &mut *(this as *mut MockCtx);
            for i in 0..num as usize {
                m.uavs.push((start + i as u32, *pp.add(i) as usize, *counts.add(i)));
            }
        }
        static CVT: OnceLock<[usize; 69]> = OnceLock::new();
        let vtbl = CVT.get_or_init(|| {
            let mut v = [0usize; 69];
            v[68] = set_uav as usize;
            v
        });
        let mut mctx = Box::new(MockCtx { vtbl: vtbl.as_ptr(), uavs: Vec::new() });
        let mut ctx = unsafe { Box::new(D3D11ContextXV2Obj::test_context()) };
        ctx.abi_v2 = 1;
        ctx.inner = ptr::addr_of_mut!(*mctx).cast();

        let mut pkt = Vec::new();
        // Packet 1: CS UAV slot 0 (ce_off=0x1370, 4 dwords) with null view (!is_live_pc_srv).
        pkt.extend_from_slice(&0x0003_1370u32.to_le_bytes());
        pkt.extend_from_slice(&DESC_UAV_MAGIC.to_le_bytes());
        pkt.extend_from_slice(&0u64.to_le_bytes());
        // Packet 2: CS UAV slot 1 (ce_off=0x1390, 4 dwords) unbind (zero descriptor).
        pkt.extend_from_slice(&0x0003_1390u32.to_le_bytes());
        pkt.extend_from_slice(&0u64.to_le_bytes());
        pkt.extend_from_slice(&0u64.to_le_bytes());
        pkt.extend_from_slice(&0u32.to_le_bytes());

        let this_addr = ptr::addr_of_mut!(*ctx) as usize;
        let (tx, rx) = std::sync::mpsc::channel();
        let jh = std::thread::spawn(move || {
            unsafe {
                replay_ce_packets(this_addr as *mut c_void, pkt.as_ptr(), pkt.len() as u32, false);
            }
            let _ = tx.send(());
        });
        if rx.recv_timeout(std::time::Duration::from_secs(2)).is_err() {
            // Keep allocations alive so the stuck worker cannot UAF on panic unwind.
            std::mem::forget(ctx);
            std::mem::forget(mctx);
            panic!("replay_ce_packets looped on dead/null CS UAV descriptor");
        }
        jh.join().unwrap();
        assert_eq!(mctx.uavs, vec![(1, 0, 0xFFFF_FFFF)]);
    }

    #[test]
    fn ce_vb_small_class_boundaries() {
        assert_eq!(ce_vb_small_class(0), None);
        assert_eq!(ce_vb_small_class(1), Some((0, 4096)));
        assert_eq!(ce_vb_small_class(4096), Some((0, 4096)));
        assert_eq!(ce_vb_small_class(4097), Some((1, 16384)));
        assert_eq!(ce_vb_small_class(16384), Some((1, 16384)));
        assert_eq!(ce_vb_small_class(16385), Some((2, 65536)));
        assert_eq!(ce_vb_small_class(65536), Some((2, 65536)));
        assert_eq!(ce_vb_small_class(65537), Some((3, 131072)));
        assert_eq!(ce_vb_small_class(131072), Some((3, 131072)));
        assert_eq!(ce_vb_small_class(131073), None);
    }

    #[test]
    fn ce_inline_vb_size_classes_lazy_fallback_isolation_replay_and_release() {
        #[repr(C)]
        struct MockBuf {
            vtbl: *const [usize; 3],
            cap: u32,
            released: *mut usize,
            data: Vec<u8>,
        }
        #[repr(C)]
        struct MockDev {
            vtbl: *const [usize; 4],
            fail_create: bool,
            created_caps: Vec<u32>,
            released: usize,
        }
        #[repr(C)]
        struct MockCtx {
            vtbl: *const [usize; 20],
            fail_map: bool,
            binds: Vec<(u32, usize, u32, u32)>,
        }
        #[repr(C)]
        struct MockChildInner {
            vtbl: *const [usize; 3],
            released: *mut usize,
        }

        unsafe extern "system" fn buf_release(this: *mut c_void) -> u32 {
            let b = Box::from_raw(this as *mut MockBuf);
            *b.released += 1;
            0
        }
        unsafe extern "system" fn child_inner_release(this: *mut c_void) -> u32 {
            let b = Box::from_raw(this as *mut MockChildInner);
            *b.released += 1;
            0
        }
        unsafe extern "system" fn dev_create_buf(
            this: *mut c_void,
            desc: *const D3D11_BUFFER_DESC,
            _init: *const c_void,
            out: *mut *mut c_void,
        ) -> HRESULT {
            let d = &mut *(this as *mut MockDev);
            if d.fail_create {
                *out = ptr::null_mut();
                return -1;
            }
            let cap = (*desc).ByteWidth;
            d.created_caps.push(cap);
            let bv = BUF_VT.get_or_init(|| [0usize, 0, buf_release as usize]);
            let buf = Box::into_raw(Box::new(MockBuf {
                vtbl: bv,
                cap,
                released: ptr::addr_of_mut!(d.released),
                data: vec![0u8; cap as usize],
            }));
            *out = buf.cast();
            S_OK
        }
        unsafe extern "system" fn ctx_map(
            this: *mut c_void,
            res: *mut c_void,
            _sub: u32,
            map_type: u32,
            _flags: u32,
            mapped: *mut D3D11_MAPPED_SUBRESOURCE,
        ) -> HRESULT {
            let c = &mut *(this as *mut MockCtx);
            assert_eq!(map_type, D3D11_MAP_WRITE_DISCARD.0 as u32);
            if c.fail_map {
                (*mapped).pData = ptr::null_mut();
                return -1;
            }
            let b = &mut *(res as *mut MockBuf);
            (*mapped).pData = b.data.as_mut_ptr().cast();
            (*mapped).RowPitch = b.cap;
            (*mapped).DepthPitch = b.cap;
            S_OK
        }
        unsafe extern "system" fn ctx_unmap(_this: *mut c_void, _res: *mut c_void, _sub: u32) {}
        unsafe extern "system" fn ctx_set_vb(
            this: *mut c_void,
            start: u32,
            num: u32,
            pp: *const *mut c_void,
            strides: *const u32,
            offsets: *const u32,
        ) {
            let c = &mut *(this as *mut MockCtx);
            assert_eq!(num, 1);
            c.binds.push((start, *pp as usize, *strides, *offsets));
        }

        static BUF_VT: OnceLock<[usize; 3]> = OnceLock::new();
        static CHILD_VT: OnceLock<[usize; 3]> = OnceLock::new();
        static DEV_VT: OnceLock<[usize; 4]> = OnceLock::new();
        static CTX_VT: OnceLock<[usize; 20]> = OnceLock::new();
        let dev_vt = DEV_VT.get_or_init(|| [0usize, 0, 0, dev_create_buf as usize]);
        let ctx_vt = CTX_VT.get_or_init(|| {
            let mut v = [0usize; 20];
            v[14] = ctx_map as usize;
            v[15] = ctx_unmap as usize;
            v[18] = ctx_set_vb as usize;
            v
        });
        let child_vt = CHILD_VT.get_or_init(|| [0usize, 0, child_inner_release as usize]);

        let make_child = |counter: *mut usize| -> *mut c_void {
            unsafe {
                let child_inner = Box::into_raw(Box::new(MockChildInner {
                    vtbl: child_vt,
                    released: counter,
                }));
                Box::into_raw(Box::new(D3D11ChildObj {
                    vtbl: ptr::null(),
                    refs: AtomicU32::new(1),
                    kind: 0,
                    dev_wrapper: ptr::null_mut(),
                    inner: child_inner.cast(),
                    xbox_data: [0; 12],
                    placement_va: ptr::null_mut(),
                    placement_size: 0,
                    placement_bind: 0,
                    sc_owner: ptr::null_mut(),
                    default_pc_srv: AtomicUsize::new(0),
                    view_w: 0,
                    view_h: 0,
                    view_ms: 0,
                    has_cb_sizes: 0,
                    placement_fast_ok: 0,
                    view_owns_res_ref: 0,
                    mem_export: 0,
                    cb_sizes: [0; 14],
                    view_bind: 0,
                    pending_texture: None,
                    placement_context: ptr::null_mut(),
                    vertex_upload: None,
                    dma_written: AtomicBool::new(false),
                    trident_data: Mutex::new(trident::ResourceData::default()),
                    inline_tail: [0; 0x28],
                    lazy: None,
                    cs_uav_mask: 0,
                    views: None,
                    table_shader: RetainedPc(ptr::null_mut()),
                })).cast()
            }
        };

        unsafe {
            let mut mdev = Box::new(MockDev {
                vtbl: dev_vt,
                fail_create: false,
                created_caps: Vec::new(),
                released: 0,
            });
            let mut dev_wrap = Box::new(D3D11DeviceXObj {
                vtbl: ptr::null(),
                refs: AtomicU32::new(1),
                abi_v2: 1,
                magic: DEVICE_WRAPPER_MAGIC,
                inner: ptr::addr_of_mut!(*mdev).cast(),
                ctx_wrapper: ptr::null_mut(),
            });
            let mut mctx = Box::new(MockCtx {
                vtbl: ctx_vt,
                fail_map: false,
                binds: Vec::new(),
            });
            let mut ctx = Box::new(D3D11ContextXV2Obj::test_context());
            ctx.abi_v2 = 1;
            ctx.dev_wrapper = ptr::addr_of_mut!(*dev_wrap).cast();
            ctx.inner = ptr::addr_of_mut!(*mctx).cast();
            let this_ptr = ptr::addr_of_mut!(*ctx).cast::<c_void>();
            let inner_ptr = ptr::addr_of_mut!(*mctx).cast::<c_void>();

            // (a) Cold CreateBuffer failure on slot 0 preserves bound_vbs[0].
            let mut rel0 = 0usize;
            let child0 = make_child(ptr::addr_of_mut!(rel0));
            ctx.bound_vbs[0] = BoundPlacementBuf { child: child0, ..BoundPlacementBuf::EMPTY };
            mdev.fail_create = true;
            assert!(!upload_and_bind_ce_inline_vb_imm(this_ptr, inner_ptr, 0, &[1u8; 64], 16));
            assert_eq!(ctx.bound_vbs[0].child, child0);
            assert_eq!(rel0, 0);
            assert!(ctx.ce_inline_vbs_small[0][0].is_null());
            assert!(mctx.binds.is_empty());

            // (b) Map failure after lazy CreateBuffer(4096) caches 4K buffer and preserves bound_vbs[0].
            mdev.fail_create = false;
            mctx.fail_map = true;
            assert!(!upload_and_bind_ce_inline_vb_imm(this_ptr, inner_ptr, 0, &[2u8; 64], 16));
            assert_eq!(mdev.created_caps, vec![4096]);
            assert_eq!(ctx.bound_vbs[0].child, child0);
            assert_eq!(rel0, 0);
            assert!(!ctx.ce_inline_vbs_small[0][0].is_null());
            assert!(mctx.binds.is_empty());

            // (c) Success reuses 4K buffer, releases bound_vbs[0], binds offset 0 with copied bytes.
            mctx.fail_map = false;
            assert!(upload_and_bind_ce_inline_vb_imm(this_ptr, inner_ptr, 0, &[0xABu8; 64], 16));
            assert_eq!(mdev.created_caps, vec![4096]);
            assert!(ctx.bound_vbs[0].child.is_null());
            assert_eq!(rel0, 1);
            let b0_4k = ctx.ce_inline_vbs_small[0][0];
            assert_eq!(mctx.binds.last().copied(), Some((0, b0_4k as usize, 16, 0)));
            assert_eq!(&(&(*(b0_4k as *const MockBuf)).data)[..64], &[0xABu8; 64]);

            // Lazy 16K upload on slot 0 allocates alongside 4K without releasing 4K.
            assert!(upload_and_bind_ce_inline_vb_imm(this_ptr, inner_ptr, 0, &[0xCDu8; 5000], 20));
            assert_eq!(mdev.created_caps, vec![4096, 16384]);
            assert_eq!(mdev.released, 0);
            assert_eq!(ctx.ce_inline_vbs_small[0][0], b0_4k);
            assert!(!ctx.ce_inline_vbs_small[0][1].is_null());

            // (d1) Large -> small same-slot CreateBuffer failure falls back to existing growable buffer.
            assert!(upload_and_bind_ce_inline_vb_imm(this_ptr, inner_ptr, 2, &[0xEFu8; 131073], 32));
            let b2_grow = ctx.ce_inline_vbs[2].0;
            assert_eq!(ctx.ce_inline_vbs[2].1, 262144);
            assert_eq!(mdev.created_caps, vec![4096, 16384, 262144]);
            let mut rel2 = 0usize;
            let child2 = make_child(ptr::addr_of_mut!(rel2));
            ctx.bound_vbs[2] = BoundPlacementBuf { child: child2, ..BoundPlacementBuf::EMPTY };
            mdev.fail_create = true;
            assert!(upload_and_bind_ce_inline_vb_imm(this_ptr, inner_ptr, 2, &[0x33u8; 64], 16));
            assert_eq!(mdev.created_caps.len(), 3);
            assert!(ctx.ce_inline_vbs_small[2][0].is_null());
            assert!(ctx.bound_vbs[2].child.is_null());
            assert_eq!(rel2, 1);
            assert_eq!(mctx.binds.last().copied(), Some((2, b2_grow as usize, 16, 0)));
            assert_eq!(&(&(*(b2_grow as *const MockBuf)).data)[..64], &[0x33u8; 64]);

            // Map failure on fallback preserves a newly installed bound_vbs[2].
            let mut rel2_fail = 0usize;
            let child2_fail = make_child(ptr::addr_of_mut!(rel2_fail));
            ctx.bound_vbs[2] = BoundPlacementBuf { child: child2_fail, ..BoundPlacementBuf::EMPTY };
            mctx.fail_map = true;
            assert!(!upload_and_bind_ce_inline_vb_imm(this_ptr, inner_ptr, 2, &[0x77u8; 64], 16));
            assert_eq!(ctx.bound_vbs[2].child, child2_fail);
            assert_eq!(rel2_fail, 0);
            child_release(child2_fail);
            ctx.bound_vbs[2] = BoundPlacementBuf::EMPTY;
            assert_eq!(rel2_fail, 1);

            // (d2) Larger-small -> smaller-small same-slot fallback (64K reused for 64 B).
            mdev.fail_create = false;
            mctx.fail_map = false;
            assert!(upload_and_bind_ce_inline_vb_imm(this_ptr, inner_ptr, 3, &[0x11u8; 20000], 24));
            let b3_64k = ctx.ce_inline_vbs_small[3][2];
            assert!(!b3_64k.is_null());
            assert_eq!(mdev.created_caps, vec![4096, 16384, 262144, 65536]);
            mdev.fail_create = true;
            assert!(upload_and_bind_ce_inline_vb_imm(this_ptr, inner_ptr, 3, &[0x44u8; 64], 8));
            assert_eq!(mdev.created_caps.len(), 4);
            assert!(ctx.ce_inline_vbs_small[3][0].is_null());
            assert_eq!(mctx.binds.last().copied(), Some((3, b3_64k as usize, 8, 0)));
            assert_eq!(&(&(*(b3_64k as *const MockBuf)).data)[..64], &[0x44u8; 64]);

            // (e) Cross-slot isolation: slot 4 never borrows from slots 0, 2, or 3.
            let mut rel4 = 0usize;
            let child4 = make_child(ptr::addr_of_mut!(rel4));
            ctx.bound_vbs[4] = BoundPlacementBuf { child: child4, ..BoundPlacementBuf::EMPTY };
            assert!(!upload_and_bind_ce_inline_vb_imm(this_ptr, inner_ptr, 4, &[0x99u8; 64], 16));
            assert_eq!(ctx.bound_vbs[4].child, child4);
            assert_eq!(rel4, 0);
            mdev.fail_create = false;
            assert!(upload_and_bind_ce_inline_vb_imm(this_ptr, inner_ptr, 4, &[0x88u8; 64], 16));
            let b4_4k = ctx.ce_inline_vbs_small[4][0];
            assert_ne!(b4_4k, b0_4k);
            assert!(ctx.bound_vbs[4].child.is_null());
            assert_eq!(rel4, 1);
            assert_eq!(&(&(*(b4_4k as *const MockBuf)).data)[..64], &[0x88u8; 64]);
            assert_eq!(&(&(*(b0_4k as *const MockBuf)).data)[..64], &[0xABu8; 64]);

            // (f) Replay path uses small size classes (always on) and writes expected bytes.
            let cmds = [RecCmd::UploadAndBindDynamicVb {
                slot: 5,
                stride: 12,
                data: vec![0x5Au8; 32],
            }];
            replay_recorded_cmds(this_ptr, &cmds, 0, false);
            let b5_4k = ctx.ce_inline_vbs_small[5][0];
            assert!(!b5_4k.is_null());
            assert!(ctx.ce_inline_vbs[5].0.is_null());
            assert_eq!(mdev.created_caps, vec![4096, 16384, 262144, 65536, 4096, 4096]);
            assert_eq!(mctx.binds.last().copied(), Some((5, b5_4k as usize, 12, 0)));
            assert_eq!(&(&(*(b5_4k as *const MockBuf)).data)[..32], &[0x5Au8; 32]);

            // (g) release_ce_inline_vbs frees every buffer in both arrays with zero leaks.
            release_ce_inline_vbs(ptr::addr_of_mut!(*ctx));
            assert_eq!(mdev.released, mdev.created_caps.len());
            assert!(ctx.ce_inline_vbs.iter().all(|&(p, c)| p.is_null() && c == 0));
            assert!(ctx.ce_inline_vbs_small.iter().flatten().all(|&p| p.is_null()));
        }
    }
}

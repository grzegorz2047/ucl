//! Per-64 KiB-tile HDR target NaN / Inf / extreme-value scanner (`UCL_HDR_TARGET_SCAN`).
//!
//! Default-OFF, non-title-specific diagnostic that identifies the **first** HDR render target
//! or compute UAV texture around world entry (or trigger file / uptime) that produces NaN, Inf,
//! or extreme finite values (`|x| > UCL_HDR_TARGET_SCAN_EXTREME`, default `65000.0`).
//!
//! Memory-safe design for PS5/RADV:
//! - Instead of staging raw full-resolution readbacks per pass (hundreds of MiB), copies
//!   subresource 0 into a single reusable `18 MiB` `DEFAULT` scratch buffer and immediately runs
//!   pure-Rust SM 6.6 compute shaders (`builtin_shaders::hdr_tile_zero_cs` and
//!   `builtin_shaders::hdr_tile_scan_cs`) that reduce every pixel into `16 B` per 64 KiB tile
//!   (`[nan_count, inf_count, ext_count, max_abs_finite_bits]`) inside a compact `2 MiB`
//!   (default) `DEFAULT` UAV stats buffer.
//! - Uses a `groupshared` 4-dword accumulator per 8x8 threadgroup so global UAV atomics execute
//!   at most once per 64 pixels (and zero times for NaN/Inf/extreme on clean groups).
//! - Copies the compact `stats` buffer to a temporary `READBACK` buffer once at session end,
//!   logs one line per scanned target in GPU submit order (plus `FIRST BAD TARGET`), and frees
//!   all temporary GPU buffers immediately.
//!
//! Switches (all default OFF):
//! - `UCL_HDR_TARGET_SCAN`: unset/`0`/`off`/`false` = OFF; `1`/`on`/`true`/`file`/`req` = arm on
//!   `<UCL_DATA_ROOT>/hdr_scan.req` or `<logs_dir>/hdr_scan.req`; `<seconds>` = auto-arm after
//!   uptime seconds; `luma` / `luma:<N>` = auto-arm `N` presents (default 2) after
//!   `targets::luma_passed_once()`.
//! - `UCL_HDR_TARGET_SCAN_FRAMES=<N>` (default `3`, clamped `1..=16`).
//! - `UCL_HDR_TARGET_SCAN_EXTREME=<F>` (default `65000.0`).
//! - `UCL_HDR_TARGET_SCAN_MAX_SCANS=<N>` (default `512`, clamped `16..=4096`).
//! - `UCL_HDR_TARGET_SCAN_ALL_SIZES=1` (default OFF: scans `1920x1080`, `1280x720`,
//!   `1280x736`, `960x540`, `640x360`, `640x368`).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::console_list::{Layout, Param};

/// Reusable `DEFAULT` staging buffer capacity (`1920x1080 RGBA16F` = 15.82 MiB + row alignment).
const SCRATCH_BYTES: u64 = 18 << 20;
/// 16 bytes per 64 KiB tile: `[nan_count, inf_count, ext_count, max_abs_finite_bits]`.
const TILE_STAT_BYTES: u64 = 16;
/// Per-scan header slots preceding tile stats: 4 channels (R, G, B, A) × 4 u32 (`zero, nan, inf, ext`) = 64 B.
const CHANNEL_HEADER_SLOTS: u32 = 4;
/// Average tile budget per scan slot used to size the compact `stats` UAV buffer.
const TILES_PER_SCAN_BUDGET: u64 = 256 + CHANNEL_HEADER_SLOTS as u64;
/// Default number of presented frames captured per session.
const DEFAULT_FRAMES: u64 = 3;
/// Default extreme finite value threshold (strictly below max finite f16 `65504.0` and f11 `65024.0`).
const DEFAULT_EXTREME: f32 = 65_000.0;
/// Default max scan count (at 256 tiles * 16 B = 4 KiB/scan -> 2 MiB stats buffer).
const DEFAULT_MAX_SCANS: usize = 512;
/// Consecutive slots scanned from the base of each `Param::Table`.
const TABLE_CONSECUTIVE_SLOTS: usize = 16;

const STATE_WAITING: u8 = 0;
const STATE_RECORDING: u8 = 1;
const STATE_DONE: u8 = 2;

const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION_RAW: u32 = 0;
const D3D12_RESOURCE_BARRIER_FLAG_NONE_RAW: u32 = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArmMode {
    Off,
    FileOnly,
    AfterSeconds(u64),
    AfterLumaPresents(u64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Config {
    arm: ArmMode,
    frames: u64,
    extreme: f32,
    max_scans: usize,
    all_sizes: bool,
}

fn parse_arm_mode(raw: Option<&str>) -> ArmMode {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return ArmMode::Off;
    };
    if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") {
        return ArmMode::Off;
    }
    if s.eq_ignore_ascii_case("luma") {
        return ArmMode::AfterLumaPresents(2);
    }
    if let Some(rest) = s.strip_prefix("luma:").or_else(|| s.strip_prefix("LUMA:")) {
        if let Ok(n) = rest.trim().parse::<u64>() {
            return ArmMode::AfterLumaPresents(n);
        }
    }
    if s == "1"
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("true")
        || s.eq_ignore_ascii_case("file")
        || s.eq_ignore_ascii_case("req")
    {
        return ArmMode::FileOnly;
    }
    if let Ok(secs) = s.parse::<u64>() {
        return ArmMode::AfterSeconds(secs);
    }
    ArmMode::FileOnly
}

fn parse_frames(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(DEFAULT_FRAMES, |n| n.clamp(1, 16))
}

fn parse_extreme(raw: Option<&str>) -> f32 {
    raw.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_EXTREME)
}

fn parse_max_scans(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map_or(DEFAULT_MAX_SCANS, |n| n.clamp(16, 4096))
}

fn parse_bool(raw: Option<&str>) -> bool {
    raw.is_some_and(|s| {
        let t = s.trim();
        t == "1" || t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("true")
    })
}

fn parse_config(
    mode: Option<&str>,
    frames: Option<&str>,
    extreme: Option<&str>,
    max_scans: Option<&str>,
    all_sizes: Option<&str>,
) -> Config {
    Config {
        arm: parse_arm_mode(mode),
        frames: parse_frames(frames),
        extreme: parse_extreme(extreme),
        max_scans: parse_max_scans(max_scans),
        all_sizes: parse_bool(all_sizes),
    }
}

fn config() -> Config {
    static CFG: OnceLock<Config> = OnceLock::new();
    *CFG.get_or_init(|| {
        parse_config(
            std::env::var("UCL_HDR_TARGET_SCAN").ok().as_deref(),
            std::env::var("UCL_HDR_TARGET_SCAN_FRAMES").ok().as_deref(),
            std::env::var("UCL_HDR_TARGET_SCAN_EXTREME").ok().as_deref(),
            std::env::var("UCL_HDR_TARGET_SCAN_MAX_SCANS").ok().as_deref(),
            std::env::var("UCL_HDR_TARGET_SCAN_ALL_SIZES").ok().as_deref(),
        )
    })
}

static STATE: AtomicU8 = AtomicU8::new(STATE_WAITING);

/// True only when `UCL_HDR_TARGET_SCAN` is explicitly enabled.
#[inline]
pub(in crate::hle::d3d12x) fn enabled() -> bool {
    config().arm != ArmMode::Off
}

/// Fast-path gate for recording hooks: single Acquire load when armed.
#[inline]
pub(in crate::hle::d3d12x) fn recording() -> bool {
    enabled() && STATE.load(Ordering::Acquire) == STATE_RECORDING
}

/// Supported HDR floating-point formats and their bit-exact shader `fmt_kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HdrFmt {
    Rgba16F,
    R11G11B10F,
    R16G16F,
    R32F,
}

impl HdrFmt {
    fn from_dxgi(fmt: u32) -> Option<Self> {
        match fmt {
            10 => Some(Self::Rgba16F),    // DXGI_FORMAT_R16G16B16A16_FLOAT
            26 => Some(Self::R11G11B10F), // DXGI_FORMAT_R11G11B10_FLOAT
            34 => Some(Self::R16G16F),    // DXGI_FORMAT_R16G16_FLOAT
            41 => Some(Self::R32F),       // DXGI_FORMAT_R32_FLOAT
            _ => None,
        }
    }

    fn resolve(res_fmt: u32, view_fmt: Option<u32>) -> Option<Self> {
        if let Some(f) = Self::from_dxgi(res_fmt) {
            return Some(f);
        }
        // Handle typeless resources when the view names one of the supported HDR formats.
        match (res_fmt, view_fmt) {
            (9, Some(10)) => Some(Self::Rgba16F), // R16G16B16A16_TYPELESS -> RGBA16F
            (33, Some(34)) => Some(Self::R16G16F), // R16G16_TYPELESS -> R16G16F
            (39, Some(41)) => Some(Self::R32F),   // R32_TYPELESS -> R32F
            _ => None,
        }
    }

    fn kind(self) -> u32 {
        match self {
            Self::Rgba16F => 0,
            Self::R11G11B10F => 1,
            Self::R16G16F => 2,
            Self::R32F => 3,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Rgba16F => "RGBA16F",
            Self::R11G11B10F => "R11G11B10F",
            Self::R16G16F => "R16G16F",
            Self::R32F => "R32F",
        }
    }

    fn tile_dims(self) -> (u32, u32) {
        match self {
            Self::Rgba16F => (128, 64), // 8 Bpp * 128 * 64 = 64 KiB
            Self::R11G11B10F | Self::R16G16F | Self::R32F => (128, 128), // 4 Bpp * 128 * 128 = 64 KiB
        }
    }

    fn dxgi_format(self) -> DXGI_FORMAT {
        match self {
            Self::Rgba16F => DXGI_FORMAT_R16G16B16A16_FLOAT,
            Self::R11G11B10F => DXGI_FORMAT_R11G11B10_FLOAT,
            Self::R16G16F => DXGI_FORMAT_R16G16_FLOAT,
            Self::R32F => DXGI_FORMAT_R32_FLOAT,
        }
    }

    fn pack_threshold(self, extreme: f32) -> u32 {
        match self {
            Self::Rgba16F | Self::R16G16F => f32_to_f16_threshold_bits(extreme) as u32,
            Self::R11G11B10F => {
                let t11 = f32_to_f11_threshold_bits(extreme) as u32;
                let t10 = f32_to_f10_threshold_bits(extreme) as u32;
                t11 | (t10 << 16)
            }
            Self::R32F => extreme.abs().to_bits().min(0x7F7F_FFFF),
        }
    }

    fn channel_count(self) -> usize {
        match self {
            Self::Rgba16F => 4,
            Self::R11G11B10F => 3,
            Self::R16G16F => 2,
            Self::R32F => 1,
        }
    }

    fn decode_max_abs(self, raw_bits: u32) -> f32 {
        match self {
            Self::Rgba16F | Self::R16G16F => f16_bits_to_f32(raw_bits as u16),
            // Shader shifts 10-bit blue up by 1 to share 11-bit scale.
            Self::R11G11B10F => f11_bits_to_f32(raw_bits as u16),
            Self::R32F => f32::from_bits(raw_bits & 0x7FFF_FFFF),
        }
    }
}

fn size_matches(width: u32, height: u32, all_sizes: bool) -> bool {
    if all_sizes {
        return width > 0 && height > 0;
    }
    matches!(
        (width, height),
        (1920, 1080) | (1280, 720) | (1280, 736) | (960, 540) | (640, 360) | (640, 368)
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TileGeom {
    tile_w: u32,
    tile_h: u32,
    tiles_x: u32,
    tiles_y: u32,
    tile_count: u32,
}

fn tile_geometry(fmt: HdrFmt, width: u32, height: u32) -> TileGeom {
    let (tile_w, tile_h) = fmt.tile_dims();
    let tiles_x = width.max(1).div_ceil(tile_w);
    let tiles_y = height.max(1).div_ceil(tile_h);
    TileGeom { tile_w, tile_h, tiles_x, tiles_y, tile_count: tiles_x.saturating_mul(tiles_y) }
}

fn tile_px_rect(tile_idx: u32, g: TileGeom, width: u32, height: u32) -> (u32, u32, u32, u32, u32, u32) {
    let tx = tile_idx % g.tiles_x.max(1);
    let ty = tile_idx / g.tiles_x.max(1);
    let x0 = tx * g.tile_w;
    let y0 = ty * g.tile_h;
    let x1 = (x0 + g.tile_w).min(width);
    let y1 = (y0 + g.tile_h).min(height);
    (tx, ty, x0, x1, y0, y1)
}

/// Encode a positive finite `f32` threshold to unsigned 15-bit IEEE 754 half magnitude
/// (truncated down so any strictly larger finite half value triggers `abs > thresh`).
fn f32_to_f16_threshold_bits(v: f32) -> u16 {
    let v = v.abs();
    if !v.is_finite() || v >= 65_504.0 {
        return 0x7BFF;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    if exp > 15 {
        return 0x7BFF;
    }
    if exp >= -14 {
        let he = (exp + 15) as u16;
        let hm = (mant >> 13) as u16;
        (he << 10) | hm
    } else if exp >= -24 {
        let shift = (-14 - exp) as u32;
        let full = mant | 0x80_0000;
        (full >> (shift + 13)) as u16
    } else {
        0
    }
}

/// Encode a positive finite `f32` threshold to unsigned 11-bit float (5-bit exp, 6-bit mant).
fn f32_to_f11_threshold_bits(v: f32) -> u16 {
    let v = v.abs();
    if !v.is_finite() || v >= 65_024.0 {
        return 0x7BF;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    if exp > 15 {
        return 0x7BF;
    }
    if exp >= -14 {
        let he = (exp + 15) as u16;
        let hm = (mant >> 17) as u16;
        (he << 6) | hm
    } else if exp >= -20 {
        let shift = (-14 - exp) as u32;
        let full = mant | 0x80_0000;
        (full >> (shift + 17)) as u16
    } else {
        0
    }
}

/// Encode a positive finite `f32` threshold to unsigned 10-bit float (5-bit exp, 5-bit mant).
fn f32_to_f10_threshold_bits(v: f32) -> u16 {
    let v = v.abs();
    if !v.is_finite() || v >= 64_512.0 {
        return 0x3DF;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    if exp > 15 {
        return 0x3DF;
    }
    if exp >= -14 {
        let he = (exp + 15) as u16;
        let hm = (mant >> 18) as u16;
        (he << 5) | hm
    } else if exp >= -19 {
        let shift = (-14 - exp) as u32;
        let full = mant | 0x80_0000;
        (full >> (shift + 18)) as u16
    } else {
        0
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x3FF;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant as u32;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | ((mant as u32) << 13)
    } else {
        sign | (((exp as i32 - 15 + 127) as u32) << 23) | ((mant as u32) << 13)
    };
    f32::from_bits(bits)
}

fn f11_bits_to_f32(h: u16) -> f32 {
    let exp = (h >> 6) & 0x1F;
    let mant = h & 0x3F;
    let bits = if exp == 0 {
        if mant == 0 {
            0
        } else {
            let mut m = mant as u32;
            let mut e = -14i32;
            while (m & 0x40) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3F;
            (((e + 127) as u32) << 23) | (m << 17)
        }
    } else if exp == 0x1F {
        0x7F80_0000 | ((mant as u32) << 17)
    } else {
        (((exp as i32 - 15 + 127) as u32) << 23) | ((mant as u32) << 17)
    };
    f32::from_bits(bits)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BeforeStatus {
    Unseen,
    CleanBefore,
    AllBadBefore,
    Mixed,
}

impl BeforeStatus {
    fn label(self) -> &'static str {
        match self {
            Self::Unseen => "unseen",
            Self::CleanBefore => "clean-before",
            Self::AllBadBefore => "all-bad-before",
            Self::Mixed => "mixed",
        }
    }
}

fn classify_before_status(prev_bad: Option<&HashSet<u32>>, curr_bad: &HashSet<u32>) -> BeforeStatus {
    let Some(prev) = prev_bad else {
        return BeforeStatus::Unseen;
    };
    if curr_bad.is_empty() {
        return if prev.is_empty() { BeforeStatus::CleanBefore } else { BeforeStatus::Mixed };
    }
    let mut saw_bad = false;
    let mut saw_clean = false;
    for tile in curr_bad {
        if prev.contains(tile) {
            saw_bad = true;
        } else {
            saw_clean = true;
        }
    }
    match (saw_bad, saw_clean) {
        (false, true) => BeforeStatus::CleanBefore,
        (true, false) => BeforeStatus::AllBadBefore,
        _ => BeforeStatus::Mixed,
    }
}

#[derive(Clone)]
struct SendResource(ID3D12Resource);
unsafe impl Send for SendResource {}
unsafe impl Sync for SendResource {}

#[derive(Clone)]
struct SendQueue(ID3D12CommandQueue);
unsafe impl Send for SendQueue {}
unsafe impl Sync for SendQueue {}

struct Pipelines {
    dev_raw: usize,
    rs: ID3D12RootSignature,
    zero_pso: ID3D12PipelineState,
    scan_pso: ID3D12PipelineState,
}
unsafe impl Send for Pipelines {}
unsafe impl Sync for Pipelines {}

static PIPELINES: Mutex<Option<Arc<Pipelines>>> = Mutex::new(None);
static PIPELINES_FAILED: AtomicU8 = AtomicU8::new(0);

unsafe fn create_root_sig_and_psos(dev: &ID3D12Device) -> Result<Pipelines, String> {
    if !super::builtin_shaders::device_supports_sm66(dev) {
        return Err("device does not support SM 6.6".into());
    }
    let zero_cs = super::builtin_shaders::hdr_tile_zero_cs()?;
    let scan_cs = super::builtin_shaders::hdr_tile_scan_cs()?;

    let root = |ty, anonymous| D3D12_ROOT_PARAMETER {
        ParameterType: ty,
        Anonymous: anonymous,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        root(
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 8,
                },
            },
        ),
        root(
            D3D12_ROOT_PARAMETER_TYPE_SRV,
            D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
            },
        ),
        root(
            D3D12_ROOT_PARAMETER_TYPE_UAV,
            D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
            },
        ),
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut blob: Option<ID3DBlob> = None;
    D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
        .map_err(|e| format!("D3D12SerializeRootSignature: {e}"))?;
    let blob = blob.ok_or("serialized root signature blob missing")?;
    let rs_bytes =
        std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize());
    let rs: ID3D12RootSignature =
        dev.CreateRootSignature(0, rs_bytes).map_err(|e| format!("CreateRootSignature: {e}"))?;

    let make_pso = |cs: &[u8], label: &str| -> Result<ID3D12PipelineState, String> {
        let mut pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(rs.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const c_void, BytecodeLength: cs.len() },
            ..Default::default()
        };
        let res = dev.CreateComputePipelineState(&pso_desc);
        ManuallyDrop::drop(&mut pso_desc.pRootSignature);
        res.map_err(|e| format!("CreateComputePipelineState({label}): {e}"))
    };

    let zero_pso = make_pso(&zero_cs, "hdr_tile_zero_cs")?;
    let scan_pso = make_pso(&scan_cs, "hdr_tile_scan_cs")?;
    Ok(Pipelines { dev_raw: dev.as_raw() as usize, rs, zero_pso, scan_pso })
}

unsafe fn pipelines_for(dev: &ID3D12Device) -> Option<Arc<Pipelines>> {
    if PIPELINES_FAILED.load(Ordering::Relaxed) != 0 {
        return None;
    }
    let dev_raw = dev.as_raw() as usize;
    let mut g = PIPELINES.lock().unwrap();
    if let Some(p) = g.as_ref().filter(|p| p.dev_raw == dev_raw) {
        return Some(p.clone());
    }
    match super::title_textures::own_work(|| create_root_sig_and_psos(dev)) {
        Ok(p) => {
            let p = Arc::new(p);
            *g = Some(p.clone());
            Some(p)
        }
        Err(e) => {
            PIPELINES_FAILED.store(1, Ordering::Relaxed);
            crate::xlog_warn!("D3D12.X: UCL_HDR_TARGET_SCAN: failed to create helper pipelines ({e})");
            None
        }
    }
}

unsafe fn create_buffer(
    dev: &ID3D12Device,
    bytes: u64,
    heap_ty: D3D12_HEAP_TYPE,
    init_state: D3D12_RESOURCE_STATES,
    uav: bool,
) -> Result<ID3D12Resource, String> {
    let heap = D3D12_HEAP_PROPERTIES { Type: heap_ty, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    super::title_textures::own_work(|| {
        dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, init_state, None, &mut r)
    })
    .map_err(|e| format!("CreateCommittedResource({bytes} B): {e}"))?;
    r.ok_or_else(|| "CreateCommittedResource returned null".into())
}

/// Raw transition barrier descriptor matching `D3D12_RESOURCE_BARRIER` layout (`[u32; 8]`).
#[inline]
fn raw_trans(res: usize, sub: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> [u32; 8] {
    [
        D3D12_RESOURCE_BARRIER_TYPE_TRANSITION_RAW,
        D3D12_RESOURCE_BARRIER_FLAG_NONE_RAW,
        res as u32,
        (res as u64 >> 32) as u32,
        sub,
        before.0 as u32,
        after.0 as u32,
        0,
    ]
}

#[inline]
fn raw_uav(res: usize) -> [u32; 8] {
    [2, 0, res as u32, (res as u64 >> 32) as u32, 0, 0, 0, 0]
}

unsafe fn emit_raw_barriers(list_raw: *mut c_void, barriers: &[[u32; 8]]) {
    let f: unsafe extern "system" fn(*mut c_void, u32, *const [u32; 8]) =
        std::mem::transmute(super::real::native_fn(list_raw, 26));
    f(list_raw, barriers.len() as u32, barriers.as_ptr());
}

unsafe fn emit_raw_copy_tex_region(
    list_raw: *mut c_void,
    dst: &D3D12_TEXTURE_COPY_LOCATION,
    src: &D3D12_TEXTURE_COPY_LOCATION,
) {
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3D12_TEXTURE_COPY_LOCATION,
        u32,
        u32,
        u32,
        *const D3D12_TEXTURE_COPY_LOCATION,
        *const D3D12_BOX,
    ) = std::mem::transmute(super::real::native_fn(list_raw, 16));
    f(list_raw, dst, 0, 0, 0, src, std::ptr::null());
}

#[derive(Clone, Debug)]
struct UavTexInfo {
    res: usize,
    view_fmt: u32,
    subresource: u32,
    mips: u32,
    width: u32,
    height: u32,
}

static UAV_TEX_BY_SLOT: Mutex<Option<HashMap<u32, UavTexInfo>>> = Mutex::new(None);
static UAV_RES_STATES: Mutex<Option<HashMap<usize, HashMap<u32, bool>>>> = Mutex::new(None);
static RTV_VIEW_FMT: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);

/// Track a 2D HDR texture UAV registered via `CreateUnorderedAccessView`.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) fn note_uav_texture(
    slot_idx: u32,
    pc_res: usize,
    format: u32,
    mip: u32,
    first_slice: u32,
    mips: u32,
    w: u32,
    h: u32,
    _d: u32,
    is_3d: bool,
) {
    if !enabled() || is_3d || pc_res == 0 {
        return;
    }
    let Some(_) = HdrFmt::from_dxgi(format) else {
        return;
    };
    let subresource = mip.saturating_add(first_slice.saturating_mul(mips.max(1)));
    let info = UavTexInfo { res: pc_res, view_fmt: format, subresource, mips: mips.max(1), width: w, height: h };
    UAV_TEX_BY_SLOT.lock().unwrap().get_or_insert_with(HashMap::new).insert(slot_idx, info);
}

/// Optional helper to remember a view format for typeless RTVs.
#[allow(dead_code)]
pub(in crate::hle::d3d12x) fn note_rtv_format(res: usize, format: u32) {
    if !enabled() || res == 0 || HdrFmt::from_dxgi(format).is_none() {
        return;
    }
    RTV_VIEW_FMT.lock().unwrap().get_or_insert_with(HashMap::new).insert(res, format);
}

/// Track `UNORDERED_ACCESS` state transitions for registered HDR UAV textures.
pub(in crate::hle::d3d12x) fn note_transitions(_list: usize, transitions: &[(usize, u32, D3D12_RESOURCE_STATES)]) {
    if !enabled() || transitions.is_empty() {
        return;
    }
    let has_any = {
        let g = UAV_TEX_BY_SLOT.lock().unwrap();
        g.as_ref().is_some_and(|m| !m.is_empty())
    };
    if !has_any {
        return;
    }
    let tracked_res: HashSet<usize> = {
        let g = UAV_TEX_BY_SLOT.lock().unwrap();
        g.as_ref().map(|m| m.values().map(|v| v.res).collect()).unwrap_or_default()
    };
    let mut states = UAV_RES_STATES.lock().unwrap();
    let map = states.get_or_insert_with(HashMap::new);
    for &(res, sub, after) in transitions {
        if !tracked_res.contains(&res) {
            continue;
        }
        let in_uav = (after.0 as u32 & D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32) != 0;
        let entry = map.entry(res).or_default();
        if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
            entry.clear();
            entry.insert(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, in_uav);
        } else {
            entry.insert(sub, in_uav);
        }
    }
}

fn is_uav_in_state(res: usize, sub: u32) -> bool {
    let g = UAV_RES_STATES.lock().unwrap();
    let Some(m) = g.as_ref().and_then(|m| m.get(&res)) else {
        return false;
    };
    m.get(&sub)
        .or_else(|| m.get(&D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES))
        .copied()
        .unwrap_or(false)
}

/// Remove stale state when a resource is destroyed.
pub(in crate::hle::d3d12x) fn forget_resource(res: usize) {
    if !enabled() {
        return;
    }
    if let Some(m) = UAV_RES_STATES.lock().unwrap().as_mut() {
        m.remove(&res);
    }
    if let Some(m) = RTV_VIEW_FMT.lock().unwrap().as_mut() {
        m.remove(&res);
    }
    if let Some(m) = UAV_TEX_BY_SLOT.lock().unwrap().as_mut() {
        m.retain(|_, v| v.res != res);
    }
}

#[derive(Clone, Debug)]
struct PendingRt {
    res: usize,
    subresource: u32,
    fmt: HdrFmt,
    width: u32,
    height: u32,
    mips: u32,
    pass_key: String,
    draws: u32,
}

#[derive(Clone, Debug)]
struct ScanRecord {
    kind: &'static str,
    res: usize,
    subresource: u32,
    fmt: HdrFmt,
    width: u32,
    height: u32,
    mips: u32,
    pass_key: String,
    geom: TileGeom,
    tile_base: u32,
}

struct SubmittedBatch {
    queue_type: i32,
    records: Vec<ScanRecord>,
}

struct ActiveSession {
    armed_frame: u64,
    trigger_reason: &'static str,
    extreme: f32,
    all_sizes: bool,
    pipelines: Arc<Pipelines>,
    scratch_direct: SendResource,
    scratch_compute: Mutex<Option<SendResource>>,
    stats: SendResource,
    stats_tile_cap: u32,
    next_tile: AtomicU64,
    scans_recorded: AtomicU64,
    skipped_size: AtomicU64,
    skipped_scratch: AtomicU64,
    skipped_full: AtomicU64,
    pending_rt_by_list: Mutex<HashMap<usize, Vec<PendingRt>>>,
    by_list: Mutex<HashMap<usize, Vec<ScanRecord>>>,
    submitted: Mutex<Vec<SubmittedBatch>>,
    queues: Mutex<HashMap<usize, SendQueue>>,
    retained_res: Mutex<Vec<SendResource>>,
}

static SESSION: Mutex<Option<Arc<ActiveSession>>> = Mutex::new(None);
static RETIRED: Mutex<Vec<SendResource>> = Mutex::new(Vec::new());

unsafe fn scratch_for_list(
    dev: &ID3D12Device,
    session: &ActiveSession,
    list_ty: D3D12_COMMAND_LIST_TYPE,
) -> Option<ID3D12Resource> {
    if list_ty == D3D12_COMMAND_LIST_TYPE_COMPUTE {
        let mut g = session.scratch_compute.lock().unwrap();
        if let Some(s) = g.as_ref() {
            return Some(s.0.clone());
        }
        match create_buffer(dev, SCRATCH_BYTES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false) {
            Ok(buf) => {
                *g = Some(SendResource(buf.clone()));
                Some(buf)
            }
            Err(e) => {
                crate::xlog_warn!("D3D12.X: UCL_HDR_TARGET_SCAN: compute scratch alloc failed ({e})");
                None
            }
        }
    } else {
        Some(session.scratch_direct.0.clone())
    }
}

fn alloc_tile_slice(session: &ActiveSession, tile_count: u32) -> Option<u32> {
    let n = tile_count as u64;
    if n == 0 || n > session.stats_tile_cap as u64 {
        return None;
    }
    let mut cur = session.next_tile.load(Ordering::Relaxed);
    loop {
        let end = cur.checked_add(n)?;
        if end > session.stats_tile_cap as u64 {
            return None;
        }
        match session.next_tile.compare_exchange_weak(cur, end, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(cur as u32),
            Err(next) => cur = next,
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn record_scan_pass(
    list_raw: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    dev: &ID3D12Device,
    session: &ActiveSession,
    tex: &ID3D12Resource,
    res_raw: usize,
    subresource: u32,
    before_state: D3D12_RESOURCE_STATES,
    kind: &'static str,
    fmt: HdrFmt,
    width: u32,
    height: u32,
    mips: u32,
    pass_key: String,
    is_uav_src: bool,
) {
    if super::vram::is_deferred(res_raw) {
        return;
    }
    let rd = tex.GetDesc();
    if rd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || rd.SampleDesc.Count > 1 {
        return;
    }
    if (rd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0 {
        return;
    }
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    let mut row_bytes = 0u64;
    let mut total = 0u64;
    dev.GetCopyableFootprints(&rd, subresource, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
    if total == 0 || rows == 0 || row_bytes == 0 || fp.Footprint.RowPitch == 0 {
        return;
    }
    if total > SCRATCH_BYTES {
        session.skipped_scratch.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let geom = tile_geometry(fmt, width, height);
    let total_slots = geom.tile_count + CHANNEL_HEADER_SLOTS;
    let Some(tile_base) = alloc_tile_slice(session, total_slots) else {
        session.skipped_full.fetch_add(1, Ordering::Relaxed);
        return;
    };
    let list_ty = list.GetType();
    let Some(scratch) = scratch_for_list(dev, session, list_ty) else {
        return;
    };
    let scratch_raw = scratch.as_raw() as usize;
    let stats_raw = session.stats.0.as_raw() as usize;

    // 1. Copy subresource 0 into the reusable DEFAULT scratch buffer.
    let need_tex_trans = before_state != D3D12_RESOURCE_STATE_COPY_SOURCE;
    let mut pre = Vec::with_capacity(3);
    if is_uav_src {
        pre.push(raw_uav(res_raw));
    }
    if need_tex_trans {
        pre.push(raw_trans(res_raw, subresource, before_state, D3D12_RESOURCE_STATE_COPY_SOURCE));
    }
    pre.push(raw_trans(scratch_raw, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST));
    emit_raw_barriers(list_raw, &pre);

    fp.Offset = 0;
    let mut dst_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(scratch.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
    };
    let mut src_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(tex.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
    };
    emit_raw_copy_tex_region(list_raw, &dst_loc, &src_loc);
    ManuallyDrop::drop(&mut dst_loc.pResource);
    ManuallyDrop::drop(&mut src_loc.pResource);

    let mut mid = Vec::with_capacity(3);
    if need_tex_trans {
        mid.push(raw_trans(res_raw, subresource, D3D12_RESOURCE_STATE_COPY_SOURCE, before_state));
    }
    mid.push(raw_trans(scratch_raw, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
    mid.push(raw_trans(stats_raw, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    emit_raw_barriers(list_raw, &mid);

    // 2. Zero this scan's header + tile slice and run the per-64 KiB-tile scanner.
    let out_base_offset = (tile_base as u64 * TILE_STAT_BYTES) as u32;
    let zero_constants: [u32; 8] = [
        fp.Footprint.RowPitch,
        width,
        height,
        geom.tile_w | (geom.tile_h << 16),
        geom.tiles_x | (fmt.kind() << 16),
        fmt.pack_threshold(session.extreme),
        out_base_offset,
        total_slots,
    ];
    let scan_constants: [u32; 8] = [
        zero_constants[0],
        zero_constants[1],
        zero_constants[2],
        zero_constants[3],
        zero_constants[4],
        zero_constants[5],
        out_base_offset,
        geom.tile_count,
    ];
    super::real::native_set_compute_root_signature(list_raw, session.pipelines.rs.as_raw() as usize);
    super::bind::invalidate_pc_root_cache(list_raw, false);
    super::list_x::set_compute_pipeline(list_raw, session.pipelines.zero_pso.as_raw());
    super::real::native_set_compute_root_32bit_constants(
        list_raw,
        0,
        zero_constants.len() as u32,
        zero_constants.as_ptr() as *const c_void,
        0,
    );
    super::real::native_set_compute_root_srv(list_raw, 1, scratch.GetGPUVirtualAddress());
    super::real::native_set_compute_root_uav(list_raw, 2, session.stats.0.GetGPUVirtualAddress());
    super::real::native_dispatch(list_raw, total_slots.div_ceil(64), 1, 1);

    emit_raw_barriers(list_raw, &[raw_uav(stats_raw)]);

    super::list_x::set_compute_pipeline(list_raw, session.pipelines.scan_pso.as_raw());
    super::real::native_set_compute_root_32bit_constants(
        list_raw,
        0,
        scan_constants.len() as u32,
        scan_constants.as_ptr() as *const c_void,
        0,
    );
    super::real::native_dispatch(list_raw, width.div_ceil(8), height.div_ceil(8), 1);

    // 3. Return temporary buffers to COMMON so cross-list state stays clean.
    let post = [
        raw_trans(scratch_raw, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON),
        raw_trans(stats_raw, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
    ];
    emit_raw_barriers(list_raw, &post);
    super::bind::mark_uav_dirty(list_raw);

    session.retained_res.lock().unwrap().push(SendResource(tex.clone()));
    session.scans_recorded.fetch_add(1, Ordering::Relaxed);
    session.by_list.lock().unwrap().entry(list_raw as usize).or_default().push(ScanRecord {
        kind,
        res: res_raw,
        subresource,
        fmt,
        width,
        height,
        mips,
        pass_key,
        geom,
        tile_base,
    });
}

fn format_gfx_pass_key(bound_pso: usize, resolved_pso: usize, draws: u32) -> String {
    let (vs, ps) = super::real::pso_shaders(bound_pso)
        .or_else(|| super::real::pso_shaders(resolved_pso))
        .unwrap_or((0, 0));
    if vs != 0 || ps != 0 {
        format!("gfx(vs={vs:016x},ps={ps:016x},draws={draws})")
    } else {
        format!("gfx(pso={bound_pso:#x},draws={draws})")
    }
}

/// Record currently bound HDR render targets after a draw so they are scanned once when the pass ends.
pub(in crate::hle::d3d12x) unsafe fn after_graphics_draw(
    list_raw: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    bound_pso: usize,
    resolved_pso: usize,
) {
    if !recording() {
        return;
    }
    if list.GetType() != D3D12_COMMAND_LIST_TYPE_DIRECT {
        return;
    }
    let Some(session) = SESSION.lock().unwrap().clone() else {
        return;
    };
    let rtv_handles = super::list_x::bound_render_targets(list_raw);
    if rtv_handles.is_empty() {
        return;
    }
    let mut pending = session.pending_rt_by_list.lock().unwrap();
    let entry = pending.entry(list_raw as usize).or_default();
    for h in rtv_handles {
        let Some(res_raw) = super::present::rtv_resource(h) else { continue };
        if res_raw == 0 {
            continue;
        }
        if let Some(existing) = entry.iter_mut().find(|p| p.res == res_raw) {
            existing.draws += 1;
            existing.pass_key = format_gfx_pass_key(bound_pso, resolved_pso, existing.draws);
            continue;
        }
        let ptr = res_raw as *mut c_void;
        let Some(tex) = ID3D12Resource::from_raw_borrowed(&ptr) else { continue };
        let rd = tex.GetDesc();
        if rd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || rd.SampleDesc.Count > 1 {
            continue;
        }
        if (rd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0 {
            continue;
        }
        let view_fmt = RTV_VIEW_FMT.lock().unwrap().as_ref().and_then(|m| m.get(&res_raw).copied());
        let Some(fmt) = HdrFmt::resolve(rd.Format.0 as u32, view_fmt) else {
            continue;
        };
        let (w, h) = (rd.Width as u32, rd.Height);
        if !size_matches(w, h, session.all_sizes) {
            session.skipped_size.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        entry.push(PendingRt {
            res: res_raw,
            subresource: 0,
            fmt,
            width: w,
            height: h,
            mips: (rd.MipLevels as u32).max(1),
            pass_key: format_gfx_pass_key(bound_pso, resolved_pso, 1),
            draws: 1,
        });
    }
}

unsafe fn flush_pending_rts(list_raw: *mut c_void, items: Vec<PendingRt>) {
    if items.is_empty() {
        return;
    }
    let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw) else { return };
    let mut dev_opt: Option<ID3D12Device> = None;
    let _ = list.GetDevice(&mut dev_opt);
    let Some(dev) = dev_opt else { return };
    let Some(session) = SESSION.lock().unwrap().clone() else { return };
    for p in items {
        let ptr = p.res as *mut c_void;
        let Some(tex) = ID3D12Resource::from_raw_borrowed(&ptr) else { continue };
        record_scan_pass(
            list_raw,
            list,
            &dev,
            &session,
            tex,
            p.res,
            p.subresource,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            "RT",
            p.fmt,
            p.width,
            p.height,
            p.mips,
            p.pass_key,
            false,
        );
    }
}

/// Flush pending HDR render targets that are NOT kept by the upcoming `OMSetRenderTargets`.
pub(in crate::hle::d3d12x) unsafe fn before_om_set_render_targets(
    list_raw: *mut c_void,
    n: u32,
    rtvs: *const usize,
    single: i32,
) {
    if !recording() {
        return;
    }
    let to_flush = {
        let Some(session) = SESSION.lock().unwrap().clone() else { return };
        let mut keep = HashSet::new();
        if n > 0 && !rtvs.is_null() {
            let count = n.min(D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT) as usize;
            let inc = if single != 0 {
                let mut dev_opt: Option<ID3D12Device> = None;
                if let Some(l) = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw) {
                    let _ = l.GetDevice(&mut dev_opt);
                }
                dev_opt.map_or(0, |d| d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize)
            } else {
                0
            };
            for k in 0..count {
                let h = if single != 0 { (*rtvs).wrapping_add(k * inc) } else { *rtvs.add(k) };
                if let Some(r) = super::present::rtv_resource(h) {
                    keep.insert(r);
                }
            }
        }
        let mut pending = session.pending_rt_by_list.lock().unwrap();
        let Some(list_items) = pending.get_mut(&(list_raw as usize)) else { return };
        let (stay, leave): (Vec<_>, Vec<_>) =
            std::mem::take(list_items).into_iter().partition(|p| keep.contains(&p.res));
        if stay.is_empty() {
            pending.remove(&(list_raw as usize));
        } else {
            *list_items = stay;
        }
        leave
    };
    flush_pending_rts(list_raw, to_flush);
}

/// Flush pending HDR render targets that are about to transition out of `RENDER_TARGET`.
/// Must run BEFORE the native `ResourceBarrier` call executes.
pub(in crate::hle::d3d12x) unsafe fn before_transitions(list_raw: *mut c_void, barriers: &[[u32; 8]]) {
    if !recording() || barriers.is_empty() {
        return;
    }
    let rt_bit = D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32;
    let mut leaving = HashSet::new();
    for b in barriers {
        if b[0] != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION_RAW || b[1] != D3D12_RESOURCE_BARRIER_FLAG_NONE_RAW {
            continue;
        }
        let res = (b[2] as u64 | ((b[3] as u64) << 32)) as usize;
        let sub = b[4];
        let before = b[5];
        let after = b[6];
        if (sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES || sub == 0)
            && (before & rt_bit) != 0
            && (after & rt_bit) == 0
            && res != 0
        {
            leaving.insert(res);
        }
    }
    if leaving.is_empty() {
        return;
    }
    let to_flush = {
        let Some(session) = SESSION.lock().unwrap().clone() else { return };
        let mut pending = session.pending_rt_by_list.lock().unwrap();
        let Some(list_items) = pending.get_mut(&(list_raw as usize)) else { return };
        let (flush, stay): (Vec<_>, Vec<_>) =
            std::mem::take(list_items).into_iter().partition(|p| leaving.contains(&p.res));
        if stay.is_empty() {
            pending.remove(&(list_raw as usize));
        } else {
            *list_items = stay;
        }
        flush
    };
    flush_pending_rts(list_raw, to_flush);
}

/// Flush all remaining pending HDR render targets before a command list closes.
pub(in crate::hle::d3d12x) unsafe fn before_close(list_raw: *mut c_void) {
    if !recording() {
        return;
    }
    let to_flush = {
        let Some(session) = SESSION.lock().unwrap().clone() else { return };
        let items = session.pending_rt_by_list.lock().unwrap().remove(&(list_raw as usize)).unwrap_or_default();
        items
    };
    flush_pending_rts(list_raw, to_flush);
}

fn collect_slot_vas(uma_base: usize, tables: &[u32], view_heap: u32, indices: &[u32]) -> Vec<usize> {
    let mut slots = Vec::with_capacity(
        tables.len().saturating_mul(TABLE_CONSECUTIVE_SLOTS + indices.len())
            + if view_heap != 0 { indices.len() } else { 0 },
    );
    for &t in tables {
        let base = uma_base.wrapping_add(t as usize);
        for k in 0..TABLE_CONSECUTIVE_SLOTS {
            slots.push(base.wrapping_add(32 * k));
        }
        for &idx in indices {
            slots.push(base.wrapping_add(32 * idx as usize));
        }
    }
    if view_heap != 0 {
        let base = uma_base.wrapping_add(view_heap as usize);
        for &idx in indices {
            slots.push(base.wrapping_add(32 * idx as usize));
        }
    }
    slots.sort_unstable();
    slots.dedup();
    slots
}

/// Scan registered HDR texture UAVs referenced by a compute dispatch while in `UNORDERED_ACCESS`.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn after_compute_dispatch(
    list_raw: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    pso: usize,
    mode_label: &'static str,
    groups: [u32; 3],
    layout: Option<&Arc<Layout>>,
    args: &[u8],
    view_heap: u32,
) {
    if !recording() {
        return;
    }
    let ty = list.GetType();
    if ty != D3D12_COMMAND_LIST_TYPE_DIRECT && ty != D3D12_COMMAND_LIST_TYPE_COMPUTE {
        return;
    }
    let Some(layout) = layout else { return };
    let Some(u) = crate::gpu::uma::get() else { return };
    let Some(session) = SESSION.lock().unwrap().clone() else { return };
    let has_uavs = {
        let g = UAV_TEX_BY_SLOT.lock().unwrap();
        g.as_ref().is_some_and(|m| !m.is_empty())
    };
    if !has_uavs {
        return;
    }
    let mut dev_opt: Option<ID3D12Device> = None;
    let _ = list.GetDevice(&mut dev_opt);
    let Some(dev) = dev_opt else { return };

    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut tables = Vec::new();
    let mut indices = Vec::new();
    for p in &layout.params {
        match *p {
            Param::Constants { at, count } => {
                for k in 0..count as usize {
                    if let Some(w) = word(at as usize + 4 * k) {
                        if w < (1 << 20) {
                            indices.push(w);
                        }
                    }
                }
            }
            Param::Descriptor { at } => {
                let lo = word(at as usize).unwrap_or(0) as u64;
                let hi = word(at as usize + 4).unwrap_or(0) as u64;
                let va = lo | (hi << 32);
                if va != 0 && crate::gpu::shader::readable(va as usize, 4 * 64) {
                    for k in 0..64usize {
                        let w = ((va as usize + 4 * k) as *const u32).read_unaligned();
                        if w < (1 << 20) {
                            indices.push(w);
                        }
                    }
                }
            }
            Param::Table { at } => {
                if let Some(v) = word(at as usize) {
                    if v != 0 {
                        tables.push(v);
                    }
                }
            }
        }
    }
    indices.sort_unstable();
    indices.dedup();
    tables.sort_unstable();
    tables.dedup();

    let cs_hash = super::real::pso_shaders(pso).map_or(0, |(h, _)| h);
    let pass_key = format!("cs({cs_hash:016x},{mode_label},g={}x{}x{})", groups[0], groups[1], groups[2]);
    let mut seen = HashSet::new();
    for slot_va in collect_slot_vas(u.base(), &tables, view_heap, &indices) {
        if !crate::gpu::shader::readable(slot_va, 32) {
            continue;
        }
        let w0 = (slot_va as *const u32).read_unaligned();
        let w3 = ((slot_va + 12) as *const u32).read_unaligned();
        if (w3 >> 28) < 8 {
            continue;
        }
        let info = UAV_TEX_BY_SLOT.lock().unwrap().as_ref().and_then(|m| m.get(&w0).cloned());
        let Some(info) = info else { continue };
        if !seen.insert((info.res, info.subresource)) {
            continue;
        }
        if !is_uav_in_state(info.res, info.subresource) {
            continue;
        }
        if !size_matches(info.width, info.height, session.all_sizes) {
            session.skipped_size.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let Some(fmt) = HdrFmt::from_dxgi(info.view_fmt) else { continue };
        let ptr = info.res as *mut c_void;
        let Some(tex) = ID3D12Resource::from_raw_borrowed(&ptr) else { continue };
        record_scan_pass(
            list_raw,
            list,
            &dev,
            &session,
            tex,
            info.res,
            info.subresource,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "UAV",
            fmt,
            info.width,
            info.height,
            info.mips,
            pass_key.clone(),
            true,
        );
    }
}

/// Drop unsubmitted records when a command list is reset.
pub(in crate::hle::d3d12x) fn list_reset(list_raw: usize) {
    if !recording() {
        return;
    }
    if let Some(session) = SESSION.lock().unwrap().as_ref() {
        session.pending_rt_by_list.lock().unwrap().remove(&list_raw);
        session.by_list.lock().unwrap().remove(&list_raw);
    }
}

/// Capture exact GPU submit order right after `ExecuteCommandLists`.
pub(in crate::hle::d3d12x) unsafe fn executed(queue: *mut c_void, lists: &[*mut c_void]) {
    if !recording() || queue.is_null() || lists.is_empty() {
        return;
    }
    let Some(session) = SESSION.lock().unwrap().clone() else {
        return;
    };
    let mut records = Vec::new();
    {
        let mut by_list = session.by_list.lock().unwrap();
        for &l in lists {
            if let Some(recs) = by_list.remove(&(l as usize)) {
                records.extend(recs);
            }
        }
    }
    if records.is_empty() {
        return;
    }
    let q_type = if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) {
        session.queues.lock().unwrap().entry(queue as usize).or_insert_with(|| SendQueue(q.clone()));
        q.GetDesc().Type.0
    } else {
        -1
    };
    session.submitted.lock().unwrap().push(SubmittedBatch { queue_type: q_type, records });
}

fn trigger_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(root) = std::env::var("UCL_DATA_ROOT") {
        out.push(PathBuf::from(root.trim()).join("hdr_scan.req"));
    }
    if let Some(logs) = crate::state::boot().map(|b| b.logs_dir()) {
        out.push(logs.join("hdr_scan.req"));
    }
    out
}

fn consume_trigger_file() -> Option<PathBuf> {
    for p in trigger_paths() {
        if p.is_file() {
            let _ = std::fs::remove_file(&p);
            return Some(p);
        }
    }
    None
}

/// Called once per `PresentX`: arms when triggered, finalizes & logs after `frames` presents.
pub(in crate::hle::d3d12x) unsafe fn present(frame: u64) {
    if !enabled() {
        return;
    }
    let state = STATE.load(Ordering::Acquire);
    if state == STATE_DONE {
        return;
    }
    let cfg = config();
    static T0: OnceLock<Instant> = OnceLock::new();
    let t0 = *T0.get_or_init(Instant::now);
    static FIRST_LUMA_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

    if state == STATE_WAITING {
        let reason = match cfg.arm {
            ArmMode::AfterLumaPresents(delay) => {
                if super::targets::luma_passed_once() {
                    let first = match FIRST_LUMA_FRAME.compare_exchange(u64::MAX, frame, Ordering::AcqRel, Ordering::Acquire) {
                        Ok(_) => frame,
                        Err(prev) => prev,
                    };
                    (frame.saturating_sub(first) >= delay).then_some("luma gate + present delay")
                } else {
                    None
                }
            }
            ArmMode::AfterSeconds(secs) => {
                if consume_trigger_file().is_some() {
                    Some("trigger file hdr_scan.req")
                } else if t0.elapsed() >= Duration::from_secs(secs) {
                    Some("elapsed seconds timer")
                } else {
                    None
                }
            }
            ArmMode::FileOnly => consume_trigger_file().map(|_| "trigger file hdr_scan.req"),
            ArmMode::Off => None,
        };
        let Some(reason) = reason else { return };
        let raw_dev = super::real::device_raw();
        let Some(dev) = ID3D12Device::from_raw_borrowed(&raw_dev) else { return };
        let Some(pipelines) = pipelines_for(dev) else {
            STATE.store(STATE_DONE, Ordering::Release);
            return;
        };
        let stats_tile_cap = (cfg.max_scans as u64).saturating_mul(TILES_PER_SCAN_BUDGET) as u32;
        let stats_bytes = (stats_tile_cap as u64).saturating_mul(TILE_STAT_BYTES);
        let scratch_direct = match create_buffer(dev, SCRATCH_BYTES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false) {
            Ok(b) => b,
            Err(e) => {
                crate::xlog_warn!("D3D12.X: UCL_HDR_TARGET_SCAN: scratch alloc failed ({e})");
                return;
            }
        };
        let stats = match create_buffer(dev, stats_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true) {
            Ok(b) => b,
            Err(e) => {
                crate::xlog_warn!("D3D12.X: UCL_HDR_TARGET_SCAN: stats alloc failed ({e})");
                return;
            }
        };
        let session = Arc::new(ActiveSession {
            armed_frame: frame,
            trigger_reason: reason,
            extreme: cfg.extreme,
            all_sizes: cfg.all_sizes,
            pipelines,
            scratch_direct: SendResource(scratch_direct),
            scratch_compute: Mutex::new(None),
            stats: SendResource(stats),
            stats_tile_cap,
            next_tile: AtomicU64::new(0),
            scans_recorded: AtomicU64::new(0),
            skipped_size: AtomicU64::new(0),
            skipped_scratch: AtomicU64::new(0),
            skipped_full: AtomicU64::new(0),
            pending_rt_by_list: Mutex::new(HashMap::new()),
            by_list: Mutex::new(HashMap::new()),
            submitted: Mutex::new(Vec::new()),
            queues: Mutex::new(HashMap::new()),
            retained_res: Mutex::new(Vec::new()),
        });
        *SESSION.lock().unwrap() = Some(session);
        STATE.store(STATE_RECORDING, Ordering::Release);
        crate::xlog_info!(
            "D3D12.X: UCL_HDR_TARGET_SCAN: armed on present {frame} for {} frame(s) ({reason}; extreme={}, max_scans={}, all_sizes={}, scratch={} MiB, stats={} KiB)",
            cfg.frames,
            cfg.extreme,
            cfg.max_scans,
            cfg.all_sizes,
            SCRATCH_BYTES >> 20,
            stats_bytes >> 10
        );
        return;
    }

    let ready = {
        let g = SESSION.lock().unwrap();
        g.as_ref().is_none_or(|s| frame.saturating_sub(s.armed_frame) >= cfg.frames)
    };
    if !ready {
        return;
    }
    let next_state = match cfg.arm {
        ArmMode::FileOnly => STATE_WAITING,
        _ => STATE_DONE,
    };
    STATE.store(next_state, Ordering::Release);
    let Some(session) = SESSION.lock().unwrap().take() else { return };
    finalize_session(session, frame);
}

unsafe fn wait_all_queues(dev: &ID3D12Device, queues: &[ID3D12CommandQueue]) -> bool {
    for q in queues {
        let Ok(fence) = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else {
            return false;
        };
        if super::real::native_queue_signal(q, &fence, 1).is_err() {
            return false;
        }
        if crate::gpu::fence::wait(&fence, 1, dev, None, 5000).is_err() {
            crate::xlog_warn!("D3D12.X: UCL_HDR_TARGET_SCAN: GPU wait timed out (5 s)");
            return false;
        }
    }
    true
}

unsafe fn copy_stats_to_readback(dev: &ID3D12Device, stats: &ID3D12Resource, used_bytes: u64) -> Result<ID3D12Resource, String> {
    let rb = create_buffer(dev, used_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;
    let queue: ID3D12CommandQueue = super::title_textures::own_work(|| {
        dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
    })
    .map_err(|e| format!("CreateCommandQueue: {e}"))?;
    let alloc: ID3D12CommandAllocator = super::title_textures::own_work(|| {
        dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
    })
    .map_err(|e| format!("CreateCommandAllocator: {e}"))?;
    let list: ID3D12GraphicsCommandList = super::title_textures::own_work(|| {
        dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
    })
    .map_err(|e| format!("CreateCommandList: {e}"))?;

    let mut to_src = [D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(stats.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: D3D12_RESOURCE_STATE_COMMON,
                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
            }),
        },
    }];
    list.ResourceBarrier(&to_src);
    ManuallyDrop::drop(&mut (*to_src[0].Anonymous.Transition).pResource);

    list.CopyBufferRegion(&rb, 0, stats, 0, used_bytes);
    list.Close().map_err(|e| format!("Close: {e}"))?;

    let raw_list = [Some(list.cast::<ID3D12CommandList>().map_err(|e| format!("cast: {e}"))?)];
    queue.ExecuteCommandLists(&raw_list);
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("CreateFence: {e}"))?;
    queue.Signal(&fence, 1).map_err(|e| format!("Signal: {e}"))?;
    crate::gpu::fence::wait(&fence, 1, dev, None, 5000).map_err(|e| format!("wait: {e}"))?;
    Ok(rb)
}

unsafe fn finalize_session(session: Arc<ActiveSession>, end_frame: u64) {
    let batches = std::mem::take(&mut *session.submitted.lock().unwrap());
    let pending_unsubmitted = session.by_list.lock().unwrap().len();
    let used_tiles = session.next_tile.load(Ordering::Acquire);
    let scans_total = session.scans_recorded.load(Ordering::Acquire);
    let skipped_size = session.skipped_size.load(Ordering::Acquire);
    let skipped_scratch = session.skipped_scratch.load(Ordering::Acquire);
    let skipped_full = session.skipped_full.load(Ordering::Acquire);

    let queues: Vec<ID3D12CommandQueue> =
        session.queues.lock().unwrap().values().map(|q| q.0.clone()).collect();
    let raw_dev = super::real::device_raw();
    let Some(dev) = ID3D12Device::from_raw_borrowed(&raw_dev) else {
        return;
    };

    let waited = if queues.is_empty() { true } else { wait_all_queues(dev, &queues) };
    if pending_unsubmitted > 0 {
        let mut ret = RETIRED.lock().unwrap();
        ret.push(session.scratch_direct.clone());
        if let Some(sc) = session.scratch_compute.lock().unwrap().take() {
            ret.push(sc);
        }
        ret.push(session.stats.clone());
        ret.extend(session.retained_res.lock().unwrap().drain(..));
    }
    if !waited || used_tiles == 0 || batches.is_empty() {
        crate::xlog_info!(
            "D3D12.X: HDR-SCAN summary (frames {}..{end_frame}, {}): scans={scans_total} submitted=0 skipped_size={skipped_size} skipped_scratch={skipped_scratch} skipped_full={skipped_full} waited={waited}",
            session.armed_frame,
            session.trigger_reason
        );
        return;
    }

    let used_bytes = used_tiles * TILE_STAT_BYTES;
    let rb = match copy_stats_to_readback(dev, &session.stats.0, used_bytes) {
        Ok(b) => b,
        Err(e) => {
            crate::xlog_warn!("D3D12.X: UCL_HDR_TARGET_SCAN: readback copy failed ({e})");
            return;
        }
    };
    let mut ptr: *mut c_void = std::ptr::null_mut();
    if rb.Map(0, None, Some(&mut ptr)).is_err() || ptr.is_null() {
        crate::xlog_warn!("D3D12.X: UCL_HDR_TARGET_SCAN: readback Map failed");
        return;
    }
    let words = std::slice::from_raw_parts(ptr as *const u32, (used_tiles * 4) as usize);

    let mut prev_bad_by_res: HashMap<(usize, u32), HashSet<u32>> = HashMap::new();
    let mut idx = 0usize;
    let mut bad_scans = 0usize;
    let mut first_bad: Option<String> = None;
    let mut first_newly_bad: Option<String> = None;

    for (submit_idx, batch) in batches.iter().enumerate() {
        for rec in &batch.records {
            let hdr_base = (rec.tile_base as usize) * 4;
            let tile_base_w = hdr_base + (CHANNEL_HEADER_SLOTS as usize) * 4;
            let n = rec.geom.tile_count as usize;
            let total_px = (rec.width as f64) * (rec.height as f64);
            let ch_names = ["R", "G", "B", "A"];
            let mut ch_parts = Vec::with_capacity(rec.fmt.channel_count());
            for ch in 0..rec.fmt.channel_count() {
                let z = words[hdr_base + ch * 4] as f64 * 100.0 / total_px.max(1.0);
                let na = words[hdr_base + ch * 4 + 1] as f64 * 100.0 / total_px.max(1.0);
                let inf = words[hdr_base + ch * 4 + 2] as f64 * 100.0 / total_px.max(1.0);
                let ext = words[hdr_base + ch * 4 + 3] as f64 * 100.0 / total_px.max(1.0);
                ch_parts.push(format!("{}:z={z:.1}%/n={na:.2}%/i={inf:.2}%/e={ext:.2}%", ch_names[ch]));
            }
            let ch_summary = ch_parts.join(" ");
            let mut bad_tiles = HashSet::new();
            let mut first_tile: Option<u32> = None;
            let mut nan_sum = 0u64;
            let mut inf_sum = 0u64;
            let mut ext_sum = 0u64;
            let mut max_bits = 0u32;
            for t in 0..n {
                let nan = words[tile_base_w + t * 4];
                let inf = words[tile_base_w + t * 4 + 1];
                let ext = words[tile_base_w + t * 4 + 2];
                let mx = words[tile_base_w + t * 4 + 3];
                if mx > max_bits {
                    max_bits = mx;
                }
                if nan != 0 || inf != 0 || ext != 0 {
                    nan_sum += nan as u64;
                    inf_sum += inf as u64;
                    ext_sum += ext as u64;
                    bad_tiles.insert(t as u32);
                    if first_tile.is_none() {
                        first_tile = Some(t as u32);
                    }
                }
            }
            let before = classify_before_status(
                prev_bad_by_res.get(&(rec.res, rec.subresource)),
                &bad_tiles,
            );
            let max_f = rec.fmt.decode_max_abs(max_bits);
            let pct = if n > 0 { (bad_tiles.len() as f64) * 100.0 / (n as f64) } else { 0.0 };
            let (tx, ty, x0, x1, y0, y1) = match first_tile {
                Some(ft) => tile_px_rect(ft, rec.geom, rec.width, rec.height),
                None => (0, 0, 0, 0, 0, 0),
            };
            let line = format!(
                "[#{idx} sub={submit_idx} q={}] {} res={:#x} fmt={} {}x{} mips={} sub={} pass={} bad_tiles={}/{} ({pct:.1}%) first_tile=({tx},{ty}) px=({x0}..{x1},{y0}..{y1}) nan={nan_sum} inf={inf_sum} ext={ext_sum} max={max_f:.3e} ch=[{ch_summary}] before={}",
                batch.queue_type,
                rec.kind,
                rec.res,
                rec.fmt.name(),
                rec.width,
                rec.height,
                rec.mips,
                rec.subresource,
                rec.pass_key,
                bad_tiles.len(),
                n,
                before.label()
            );
            crate::xlog_info!("D3D12.X: HDR-SCAN {line}");
            if !bad_tiles.is_empty() {
                bad_scans += 1;
                if first_bad.is_none() {
                    first_bad = Some(line.clone());
                }
                if first_newly_bad.is_none() && before != BeforeStatus::AllBadBefore {
                    first_newly_bad = Some(line);
                }
            }
            prev_bad_by_res.insert((rec.res, rec.subresource), bad_tiles);
            idx += 1;
        }
    }
    rb.Unmap(0, None);

    if let Some(fb) = &first_bad {
        crate::xlog_info!("D3D12.X: HDR-SCAN FIRST BAD TARGET: {fb}");
    }
    if let Some(fnb) = &first_newly_bad {
        if first_bad.as_deref() != Some(fnb.as_str()) {
            crate::xlog_info!("D3D12.X: HDR-SCAN FIRST NEWLY-BAD TARGET: {fnb}");
        }
    }
    crate::xlog_info!(
        "D3D12.X: HDR-SCAN summary (frames {}..{end_frame}, {}): scans={idx} bad={bad_scans} stats_bytes={used_bytes} skipped_size={skipped_size} skipped_scratch={skipped_scratch} skipped_full={skipped_full} unsubmitted={pending_unsubmitted}",
        session.armed_frame,
        session.trigger_reason
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_parsing_defaults_off_and_clamps() {
        let d = parse_config(None, None, None, None, None);
        assert_eq!(d.arm, ArmMode::Off);
        assert_eq!(d.frames, DEFAULT_FRAMES);
        assert_eq!(d.extreme, DEFAULT_EXTREME);
        assert_eq!(d.max_scans, DEFAULT_MAX_SCANS);
        assert!(!d.all_sizes);

        assert_eq!(parse_arm_mode(Some("0")), ArmMode::Off);
        assert_eq!(parse_arm_mode(Some("off")), ArmMode::Off);
        assert_eq!(parse_arm_mode(Some("1")), ArmMode::FileOnly);
        assert_eq!(parse_arm_mode(Some("req")), ArmMode::FileOnly);
        assert_eq!(parse_arm_mode(Some("45")), ArmMode::AfterSeconds(45));
        assert_eq!(parse_arm_mode(Some("luma")), ArmMode::AfterLumaPresents(2));
        assert_eq!(parse_arm_mode(Some("luma:5")), ArmMode::AfterLumaPresents(5));

        assert_eq!(parse_frames(Some("0")), 1);
        assert_eq!(parse_frames(Some("99")), 16);
        assert_eq!(parse_extreme(Some("1234.5")), 1234.5);
        assert_eq!(parse_extreme(Some("-5")), DEFAULT_EXTREME);
        assert_eq!(parse_extreme(Some("nan")), DEFAULT_EXTREME);
        assert_eq!(parse_max_scans(Some("1")), 16);
        assert_eq!(parse_max_scans(Some("99999")), 4096);
        assert!(parse_bool(Some("1")));
        assert!(!parse_bool(Some("0")));
    }

    #[test]
    fn format_size_and_tile_geometry() {
        assert_eq!(HdrFmt::from_dxgi(10), Some(HdrFmt::Rgba16F));
        assert_eq!(HdrFmt::from_dxgi(26), Some(HdrFmt::R11G11B10F));
        assert_eq!(HdrFmt::from_dxgi(34), Some(HdrFmt::R16G16F));
        assert_eq!(HdrFmt::from_dxgi(41), Some(HdrFmt::R32F));
        assert_eq!(HdrFmt::resolve(39, Some(41)), Some(HdrFmt::R32F));
        assert_eq!(HdrFmt::from_dxgi(28), None);

        assert!(size_matches(1920, 1080, false));
        assert!(size_matches(1280, 736, false));
        assert!(size_matches(960, 540, false));
        assert!(size_matches(640, 368, false));
        assert!(!size_matches(256, 256, false));
        assert!(size_matches(256, 256, true));

        let g_1080_16f = tile_geometry(HdrFmt::Rgba16F, 1920, 1080);
        assert_eq!((g_1080_16f.tile_w, g_1080_16f.tile_h, g_1080_16f.tiles_x, g_1080_16f.tiles_y, g_1080_16f.tile_count), (128, 64, 15, 17, 255));
        let g_720_4bpp = tile_geometry(HdrFmt::R11G11B10F, 1280, 720);
        assert_eq!((g_720_4bpp.tile_w, g_720_4bpp.tile_h, g_720_4bpp.tiles_x, g_720_4bpp.tiles_y, g_720_4bpp.tile_count), (128, 128, 10, 6, 60));
        assert_eq!(tile_px_rect(11, g_720_4bpp, 1280, 720), (1, 1, 128, 256, 128, 256));
    }

    #[test]
    fn threshold_encoders_and_decoders() {
        let h = f32_to_f16_threshold_bits(65_000.0);
        assert!(h < 0x7BFF);
        assert!(f16_bits_to_f32(h) <= 65_000.0);
        assert!(f16_bits_to_f32(0x7BFF) > f16_bits_to_f32(h));
        let h_max = f32_to_f16_threshold_bits(100_000.0);
        assert_eq!(h_max, 0x7BFF);

        let t11 = f32_to_f11_threshold_bits(65_000.0);
        let t10 = f32_to_f10_threshold_bits(64_000.0);
        assert!(t11 < 0x7C0);
        assert!(t10 < 0x3E0);
        assert!(f11_bits_to_f32(t11) <= 65_000.0);
        assert!((f11_bits_to_f32(0x3C0) - 1.0).abs() < 1e-6); // 1.0 in f11 (exp=15, mant=0)
    }

    #[test]
    fn before_status_classification() {
        let empty = HashSet::new();
        let t1: HashSet<u32> = [1].into_iter().collect();
        let t12: HashSet<u32> = [1, 2].into_iter().collect();
        let t2: HashSet<u32> = [2].into_iter().collect();

        assert_eq!(classify_before_status(None, &t1), BeforeStatus::Unseen);
        assert_eq!(classify_before_status(Some(&empty), &t1), BeforeStatus::CleanBefore);
        assert_eq!(classify_before_status(Some(&t12), &t1), BeforeStatus::AllBadBefore);
        assert_eq!(classify_before_status(Some(&t1), &t12), BeforeStatus::Mixed);
        assert_eq!(classify_before_status(Some(&t1), &t2), BeforeStatus::CleanBefore);
        assert_eq!(classify_before_status(Some(&empty), &empty), BeforeStatus::CleanBefore);
    }

    fn encode_f32_to_f16(v: f32) -> u16 {
        if v.is_nan() {
            return 0x7E00;
        }
        if v.is_infinite() {
            return if v.is_sign_negative() { 0xFC00 } else { 0x7C00 };
        }
        if v == 0.0 {
            return 0;
        }
        let b = v.to_bits();
        let sign = ((b >> 31) as u16) << 15;
        let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = ((b >> 13) & 0x3FF) as u16;
        if exp >= 31 { sign | 0x7C00 } else if exp <= 0 { sign } else { sign | ((exp as u16) << 10) | mant }
    }

    #[test]
    fn gpu_warp_scans_all_four_hdr_formats() {
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory4, IDXGIAdapter1};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;

        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))
                .expect("CreateDXGIFactory2");
            let warp: IDXGIAdapter1 = factory.EnumWarpAdapter().expect("EnumWarpAdapter");
            let mut dev_opt: Option<ID3D12Device> = None;
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_12_0, &mut dev_opt)
                .expect("D3D12CreateDevice(WARP)");
            let dev = dev_opt.expect("WARP device");
            assert!(
                super::super::builtin_shaders::device_supports_sm66(&dev),
                "WARP adapter must support SM 6.6 for hdr_target_scan GPU test"
            );

            let pipes = create_root_sig_and_psos(&dev).expect("create HDR scan PSOs");
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("CreateCommandQueue");

            let scratch = create_buffer(&dev, 4 << 20, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false).unwrap();
            let stats = create_buffer(&dev, 4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true).unwrap();
            let rb = create_buffer(&dev, 4096, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false).unwrap();

            let extreme = 65_000.0f32;
            let cases: [(HdrFmt, u32, u32, u32, u32, u32, u32, u32); 4] = [
                // (fmt, w, h, expected_tiles, expected_nan, expected_inf, expected_ext, expected_first_tile)
                (HdrFmt::Rgba16F, 256, 128, 4, 1, 1, 1, 1),    // tiles 2x2 (128x64 each)
                (HdrFmt::R11G11B10F, 256, 256, 4, 1, 1, 1, 2), // tiles 2x2 (128x128 each)
                (HdrFmt::R16G16F, 256, 256, 4, 1, 1, 1, 1),    // tiles 2x2 (128x128 each)
                (HdrFmt::R32F, 256, 256, 4, 1, 1, 1, 3),       // tiles 2x2 (128x128 each)
            ];

            for (fmt, w, h, exp_tiles, exp_nan, exp_inf, exp_ext, exp_first) in cases {
                let geom = tile_geometry(fmt, w, h);
                assert_eq!(geom.tile_count, exp_tiles, "{}", fmt.name());

                let tdesc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: w as u64,
                    Height: h,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: fmt.dxgi_format(),
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                let mut tex_opt: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &tdesc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut tex_opt,
                )
                .expect("CreateCommittedResource(tex)");
                let tex = tex_opt.unwrap();

                let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                let mut rows = 0u32;
                let mut row_bytes = 0u64;
                let mut total = 0u64;
                dev.GetCopyableFootprints(&tdesc, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
                let pitch = fp.Footprint.RowPitch as usize;

                let upload = create_buffer(&dev, total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false).unwrap();
                let mut map_p: *mut c_void = std::ptr::null_mut();
                upload.Map(0, None, Some(&mut map_p)).unwrap();
                let bytes = std::slice::from_raw_parts_mut(map_p as *mut u8, total as usize);
                bytes.fill(0);

                let set_u32 = |buf: &mut [u8], x: u32, y: u32, v: u32| {
                    let off = y as usize * pitch + x as usize * 4;
                    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                };
                match fmt {
                    HdrFmt::Rgba16F => {
                        let set_h4 = |buf: &mut [u8], x: u32, y: u32, vals: [u16; 4]| {
                            let off = y as usize * pitch + x as usize * 8;
                            for c in 0..4 {
                                buf[off + c * 2..off + c * 2 + 2].copy_from_slice(&vals[c].to_le_bytes());
                            }
                        };
                        set_h4(bytes, 130, 10, [0x7E00, 0, 0, 0]);       // tile 1: NaN
                        set_h4(bytes, 140, 20, [0, 0xFC00, 0, 0]);       // tile 1: -Inf
                        set_h4(bytes, 10, 70, [0, 0, 0x7BFF, 0]);        // tile 2: 65504.0 (> 65000)
                        set_h4(bytes, 1, 1, [encode_f32_to_f16(2.0), 0, 0, 0]); // tile 0: clean
                    }
                    HdrFmt::R11G11B10F => {
                        set_u32(bytes, 10, 140, 0x7C1);                  // tile 2: R NaN
                        set_u32(bytes, 140, 140, 0x7C0 << 11);           // tile 3: G Inf
                        set_u32(bytes, 150, 150, 0x3DF << 22);           // tile 3: B max finite 64512 (< 65000)
                        set_u32(bytes, 160, 160, 0x7BF);                 // tile 3: R max finite 65024 (> 65000)
                    }
                    HdrFmt::R16G16F => {
                        set_u32(bytes, 130, 10, 0x7E00);                 // tile 1: NaN
                        set_u32(bytes, 135, 10, 0x7C00 << 16);           // tile 1: Inf
                        set_u32(bytes, 10, 140, 0x7BFF);                 // tile 2: 65504.0 (> 65000)
                    }
                    HdrFmt::R32F => {
                        set_u32(bytes, 140, 140, f32::NAN.to_bits());    // tile 3: NaN
                        set_u32(bytes, 141, 140, f32::NEG_INFINITY.to_bits()); // tile 3: -Inf
                        set_u32(bytes, 142, 140, 70_000.0f32.to_bits()); // tile 3: extreme
                        set_u32(bytes, 5, 5, 42.0f32.to_bits());         // tile 0: clean
                    }
                }
                upload.Unmap(0, None);

                let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                let list_raw = list.as_raw();

                let mut dst_tex = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(tex.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let mut src_up = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(upload.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
                };
                list.CopyTextureRegion(&dst_tex, 0, 0, 0, &src_up, None);
                ManuallyDrop::drop(&mut dst_tex.pResource);
                ManuallyDrop::drop(&mut src_up.pResource);

                let test_trans = |res: &ID3D12Resource, sub: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| {
                    let mut b = [D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: ManuallyDrop::new(Some(res.clone())),
                                Subresource: sub,
                                StateBefore: before,
                                StateAfter: after,
                            }),
                        },
                    }];
                    list.ResourceBarrier(&b);
                    ManuallyDrop::drop(&mut (*b[0].Anonymous.Transition).pResource);
                };
                let test_uav = |res: &ID3D12Resource| {
                    let mut b = [D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: ManuallyDrop::new(Some(res.clone())),
                            }),
                        },
                    }];
                    list.ResourceBarrier(&b);
                    ManuallyDrop::drop(&mut (*b[0].Anonymous.UAV).pResource);
                };
                let _ = list_raw;

                test_trans(&tex, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
                test_trans(&scratch, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);

                let mut s_dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(scratch.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
                };
                let mut t_src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: ManuallyDrop::new(Some(tex.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&s_dst, 0, 0, 0, &t_src, None);
                ManuallyDrop::drop(&mut s_dst.pResource);
                ManuallyDrop::drop(&mut t_src.pResource);

                test_trans(&scratch, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                test_trans(&stats, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

                let total_slots = geom.tile_count + CHANNEL_HEADER_SLOTS;
                let zero_constants: [u32; 8] = [
                    fp.Footprint.RowPitch,
                    w,
                    h,
                    geom.tile_w | (geom.tile_h << 16),
                    geom.tiles_x | (fmt.kind() << 16),
                    fmt.pack_threshold(extreme),
                    0,
                    total_slots,
                ];
                let scan_constants: [u32; 8] = [
                    zero_constants[0],
                    zero_constants[1],
                    zero_constants[2],
                    zero_constants[3],
                    zero_constants[4],
                    zero_constants[5],
                    0,
                    geom.tile_count,
                ];
                list.SetComputeRootSignature(&pipes.rs);
                list.SetPipelineState(&pipes.zero_pso);
                list.SetComputeRoot32BitConstants(0, 8, zero_constants.as_ptr() as *const c_void, 0);
                list.SetComputeRootShaderResourceView(1, scratch.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(2, stats.GetGPUVirtualAddress());
                list.Dispatch(total_slots.div_ceil(64), 1, 1);

                test_uav(&stats);
                list.SetPipelineState(&pipes.scan_pso);
                list.SetComputeRoot32BitConstants(0, 8, scan_constants.as_ptr() as *const c_void, 0);
                list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);

                test_trans(&scratch, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
                test_trans(&stats, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                list.CopyBufferRegion(&rb, 0, &stats, 0, (total_slots as u64) * TILE_STAT_BYTES);
                test_trans(&stats, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                list.Close().unwrap();

                let raw_list = [Some(list.cast::<ID3D12CommandList>().unwrap())];
                queue.ExecuteCommandLists(&raw_list);
                let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                queue.Signal(&fence, 1).unwrap();
                crate::gpu::fence::wait(&fence, 1, &dev, None, 5000).unwrap();

                let mut rb_p: *mut c_void = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut rb_p)).unwrap();
                let out = std::slice::from_raw_parts(rb_p as *const u32, (total_slots * 4) as usize);
                let ch_base = 0usize;
                let tile_base_w = (CHANNEL_HEADER_SLOTS as usize) * 4;

                let (mut nan_sum, mut inf_sum, mut ext_sum) = (0u32, 0u32, 0u32);
                let mut first_bad = None;
                let mut bad_set = HashSet::new();
                for t in 0..geom.tile_count as usize {
                    let (n, i, e, mx) = (out[tile_base_w + t * 4], out[tile_base_w + t * 4 + 1], out[tile_base_w + t * 4 + 2], out[tile_base_w + t * 4 + 3]);
                    nan_sum += n;
                    inf_sum += i;
                    ext_sum += e;
                    if n != 0 || i != 0 || e != 0 {
                        bad_set.insert(t as u32);
                        first_bad.get_or_insert(t as u32);
                    }
                    if fmt == HdrFmt::R32F && t == 0 {
                        assert_eq!(f32::from_bits(mx), 42.0, "R32F tile 0 finite max");
                    }
                }
                let ch_stats: [[u32; 4]; 4] = std::array::from_fn(|ch| {
                    [
                        out[ch_base + ch * 4],
                        out[ch_base + ch * 4 + 1],
                        out[ch_base + ch * 4 + 2],
                        out[ch_base + ch * 4 + 3],
                    ]
                });
                rb.Unmap(0, None);

                assert_eq!(nan_sum, exp_nan, "{}: nan count", fmt.name());
                assert_eq!(inf_sum, exp_inf, "{}: inf count", fmt.name());
                assert_eq!(ext_sum, exp_ext, "{}: ext count", fmt.name());
                assert_eq!(first_bad, Some(exp_first), "{}: first bad tile", fmt.name());

                let total_px = w * h;
                match fmt {
                    HdrFmt::Rgba16F => {
                        assert_eq!(ch_stats[0], [total_px - 2, 1, 0, 0], "RGBA16F R"); // 1 NaN, 1 value 2.0
                        assert_eq!(ch_stats[1], [total_px - 1, 0, 1, 0], "RGBA16F G"); // 1 -Inf
                        assert_eq!(ch_stats[2], [total_px - 1, 0, 0, 1], "RGBA16F B"); // 1 ext 65504
                        assert_eq!(ch_stats[3], [total_px, 0, 0, 0], "RGBA16F A");
                    }
                    HdrFmt::R11G11B10F => {
                        assert_eq!(ch_stats[0], [total_px - 2, 1, 0, 1], "R11G11B10F R"); // 1 NaN, 1 ext 65024
                        assert_eq!(ch_stats[1], [total_px - 1, 0, 1, 0], "R11G11B10F G"); // 1 Inf
                        assert_eq!(ch_stats[2], [total_px - 1, 0, 0, 0], "R11G11B10F B"); // 64512 < 65000
                        assert_eq!(ch_stats[3], [0, 0, 0, 0], "R11G11B10F unused A");
                    }
                    HdrFmt::R16G16F => {
                        assert_eq!(ch_stats[0], [total_px - 2, 1, 0, 1], "R16G16F R"); // 1 NaN, 1 ext
                        assert_eq!(ch_stats[1], [total_px - 1, 0, 1, 0], "R16G16F G"); // 1 Inf
                        assert_eq!(ch_stats[2], [0, 0, 0, 0], "R16G16F unused B");
                        assert_eq!(ch_stats[3], [0, 0, 0, 0], "R16G16F unused A");
                    }
                    HdrFmt::R32F => {
                        assert_eq!(ch_stats[0], [total_px - 4, 1, 1, 1], "R32F R"); // NaN, -Inf, ext, 42.0
                        assert_eq!(ch_stats[1], [0, 0, 0, 0], "R32F unused G");
                        assert_eq!(ch_stats[2], [0, 0, 0, 0], "R32F unused B");
                        assert_eq!(ch_stats[3], [0, 0, 0, 0], "R32F unused A");
                    }
                }

                let clean = HashSet::new();
                assert_eq!(classify_before_status(Some(&clean), &bad_set), BeforeStatus::CleanBefore);
                assert_eq!(classify_before_status(Some(&bad_set), &bad_set), BeforeStatus::AllBadBefore);
                println!("hdr_target_scan WARP ok: fmt={} nan={nan_sum} inf={inf_sum} ext={ext_sum} first_tile={first_bad:?} ch={ch_stats:?}", fmt.name());
            }
        }
    }
}

//! On-demand post-dispatch tiny-UAV readback probe (`UCL_PROBE_TINY_UAV`).
//!
//! Off by default (`UCL_PROBE_TINY_UAV` unset or `0`/`off`/`false`): zero registry traffic,
//! zero allocations, single atomic load on hot paths.
//!
//! Activation modes:
//! - `UCL_PROBE_TINY_UAV=1` / `file` / `req`: arms on the next `PresentX` whenever
//!   `<UCL_DATA_ROOT>/probe_tiny_uav.req` or `<logs_dir>/probe_tiny_uav.req` exists
//!   (deleting the trigger file as it arms; reusable across multiple triggers).
//! - `UCL_PROBE_TINY_UAV=<seconds>`: arms automatically once elapsed uptime reaches
//!   `<seconds>` (and also honors `probe_tiny_uav.req`).
//!
//! During the single armed frame, after every translated compute `Dispatch` and
//! `ExecuteIndirect` on a `DIRECT` or `COMPUTE` command list, inspects the dispatch's
//! console root arguments (`Param::Constants`, `Param::Descriptor`, `Param::Table`) for:
//! - Small texture UAVs (`<= 16x16`, 1 slice, registered at `CreateUnorderedAccessView`)
//!   currently tracked in `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`, and
//! - Small buffer UAVs (`1..=1024` bytes, excluding CBVs `stride=16, fmt=77`, registered
//!   at `CreateUnorderedAccessView` or `<= 64 B` in UMA).
//!
//! Records post-dispatch GPU copies into a temporary `READBACK` buffer (freed as soon as
//! the frame ends), waits on the queues that submitted recorded lists at frame end, and
//! analyzes every output in exact GPU submit order:
//! - Logs the **first** dispatch in submit order whose output contains `NaN` or `Inf`,
//!   along with its `cs` hash, execution mode (`plain` / `split` / `whole`), raw bytes,
//!   decoded floats (`f32` and `f16` when applicable), and the `cs` hashes of earlier
//!   dispatches that last wrote its referenced small inputs.
//! - Also logs up to 16 distinct `NaN`/`Inf` writers, up to 16 distinct all-zero writers,
//!   and a compact summary of up to 48 distinct tiny-UAV writers so `0.0` or clamped/wild
//!   exposure values are immediately visible too.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::console_list::{Layout, Param};

/// Maximum buffer UAV byte length probed (covers <= 16 B exposure structs and <= 1 KiB histograms).
const MAX_BUF_BYTES: u64 = 1024;
/// Maximum byte length for an unregistered UMA buffer V# (non-CBV) to be probed opportunistically.
const MAX_UNREGISTERED_BUF_BYTES: u64 = 64;
/// Maximum texture UAV width/height probed in full (covers 1x1 exposure and small luminance mips).
const MAX_TEX_DIM: u32 = 16;
/// Maximum 2D LUT texture UAV width/height probed via a small box sample (covers 32–256 px sky/atmosphere LUTs).
const MAX_LUT2D_DIM: u32 = 256;
/// Maximum 3D texture UAV width/height/depth probed via a small middle-slice box sample (covers GI/sky volumes).
const MAX_TEX3D_DIM: u32 = 128;
/// Box width/height sampled for 2D LUT and 3D texture UAVs (keeps readback compact inside `READBACK_BYTES`).
const LUT_SAMPLE_BOX: u32 = 8;
/// Number of consecutive `PresentX` intervals to keep a probe session armed.
/// At low FPS with 1-frame CPU/GPU pipelining, frame N+1 may be recorded before present N+1 and
/// submitted only between present N+1 and present N+2; spanning 2 presents catches a full
/// recorded-and-submitted frame cleanly.
const CAPTURE_PRESENTS: u64 = 2;
/// Consecutive slots scanned from the base of each `Param::Table` (matching `bind::table_resources`).
const TABLE_CONSECUTIVE_SLOTS: usize = 16;
/// Maximum bytes copied per buffer capture into the readback buffer.
const MAX_BUF_COPY: usize = 256;
/// Readback buffer capacity allocated ONLY for the single active probe frame (freed immediately after).
const READBACK_BYTES: u64 = 8 << 20;
/// Larger temporary readback buffer when `UCL_PROBE_FOLLOW` is active (covers full depth plane copies).
const FOLLOW_READBACK_BYTES: u64 = 48 << 20;
/// Maximum individual UAV captures recorded during one armed frame.
const MAX_CAPTURES_PER_FRAME: usize = 2048;
/// Maximum captures when `UCL_PROBE_FOLLOW` is active.
const FOLLOW_MAX_CAPTURES_PER_FRAME: usize = 4096;
/// Maximum distinct UAV captures per single dispatch.
const MAX_CAPTURES_PER_DISPATCH: usize = 8;
/// Consecutive slots scanned from the base of each `Param::Table` for follow-root shaders (`24 * 32 = 0x300` bytes).
const FOLLOW_TABLE_CONSECUTIVE_SLOTS: usize = 24;
/// Box width/height sampled at texture center for follow-root non-depth textures.
const FOLLOW_SAMPLE_BOX: u32 = 8;
/// Maximum full-plane depth copies per session (covers twin #315 + post-to_plane plane 0 + lighting DSV).
const MAX_DEPTH_COPIES_PER_SESSION: usize = 8;
/// Maximum direct post-`to_plane` plane-0 copies captured per follow session.
const MAX_D24_TO_PLANE_COPIES: u32 = 2;
/// Maximum depth copy footprint allowed (12 MiB).
const MAX_DEPTH_COPY_BYTES: u64 = 12 << 20;
/// Maximum root hits sampled per configured CS hash.
const MAX_CS_ROOT_HITS: usize = 2;
/// Maximum root hits sampled per configured VS/PS hash.
const MAX_GFX_ROOT_HITS: usize = 4;
/// Maximum distinct texture samples taken per root shader hit.
const MAX_SAMPLES_PER_ROOT_HIT: usize = 16;
/// Maximum backward hops walked by `walk_zero_producers`.
const MAX_FOLLOW_CHAIN_DEPTH: usize = 5;

const STATE_WAITING: u8 = 0;
const STATE_RECORDING: u8 = 1;
const STATE_DONE: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Config {
    Off,
    FileOnly,
    AfterSeconds(u64),
    AfterLumaPresents(u64),
}

fn parse_config(raw: Option<&str>) -> Config {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Config::Off;
    };
    if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") {
        return Config::Off;
    }
    if s.eq_ignore_ascii_case("luma") {
        return Config::AfterLumaPresents(2);
    }
    if let Some(rest) = s.strip_prefix("luma:").or_else(|| s.strip_prefix("LUMA:")) {
        if let Ok(n) = rest.trim().parse::<u64>() {
            return Config::AfterLumaPresents(n);
        }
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
    *CFG.get_or_init(|| parse_config(std::env::var("UCL_PROBE_TINY_UAV").ok().as_deref()))
}

/// True only when `UCL_PROBE_TINY_UAV` is explicitly enabled.
#[inline]
pub(in crate::hle::d3d12x) fn enabled() -> bool {
    config() != Config::Off
}

static STATE: AtomicU8 = AtomicU8::new(STATE_WAITING);

/// Fast-path gate for per-dispatch recording: single Acquire load.
#[inline]
pub(in crate::hle::d3d12x) fn recording() -> bool {
    enabled() && STATE.load(Ordering::Acquire) == STATE_RECORDING
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct FollowConfig {
    active: bool,
    cs_roots: Vec<u64>,
    vs_roots: Vec<u64>,
    ps_roots: Vec<u64>,
    res_roots: Vec<usize>,
}

fn parse_hex_u64(raw: &str) -> Option<u64> {
    let s = raw.trim().strip_prefix("0x").or_else(|| raw.trim().strip_prefix("0X")).unwrap_or(raw.trim());
    if s.is_empty() {
        return None;
    }
    u64::from_str_radix(s, 16).ok()
}

fn parse_follow_config(raw: Option<&str>) -> FollowConfig {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return FollowConfig::default();
    };
    if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") {
        return FollowConfig::default();
    }
    let mut cfg = FollowConfig::default();
    for tok in s.split([',', ';']).map(str::trim).filter(|t| !t.is_empty()) {
        if tok == "1" || tok.eq_ignore_ascii_case("on") || tok.eq_ignore_ascii_case("true") || tok.eq_ignore_ascii_case("auto") {
            cfg.active = true;
            continue;
        }
        if let Some((k, v)) = tok.split_once('=') {
            let k = k.trim();
            if k.eq_ignore_ascii_case("cs") {
                if let Some(h) = parse_hex_u64(v) {
                    if !cfg.cs_roots.contains(&h) {
                        cfg.cs_roots.push(h);
                    }
                    cfg.active = true;
                }
            } else if k.eq_ignore_ascii_case("vs") {
                if let Some(h) = parse_hex_u64(v) {
                    if !cfg.vs_roots.contains(&h) {
                        cfg.vs_roots.push(h);
                    }
                    cfg.active = true;
                }
            } else if k.eq_ignore_ascii_case("ps") {
                if let Some(h) = parse_hex_u64(v) {
                    if !cfg.ps_roots.contains(&h) {
                        cfg.ps_roots.push(h);
                    }
                    cfg.active = true;
                }
            } else if k.eq_ignore_ascii_case("res") {
                if let Some(r) = parse_hex_u64(v) {
                    let r = r as usize;
                    if r != 0 && !cfg.res_roots.contains(&r) {
                        cfg.res_roots.push(r);
                    }
                    cfg.active = true;
                }
            }
        }
    }
    cfg
}

fn follow_config() -> &'static FollowConfig {
    static CFG: OnceLock<FollowConfig> = OnceLock::new();
    CFG.get_or_init(|| parse_follow_config(std::env::var("UCL_PROBE_FOLLOW").ok().as_deref()))
}

/// True only when both `UCL_PROBE_TINY_UAV` and `UCL_PROBE_FOLLOW` are enabled.
#[inline]
pub(in crate::hle::d3d12x) fn follow_enabled() -> bool {
    enabled() && follow_config().active
}

/// Fast-path gate for graphics/follow recording during an armed session.
#[inline]
pub(in crate::hle::d3d12x) fn follow_recording() -> bool {
    follow_enabled() && STATE.load(Ordering::Acquire) == STATE_RECORDING
}

/// Compute dispatch execution mode for attribution (`split` vs `whole` vs `plain`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum DispatchMode {
    DirectPlain,
    DirectSplit,
    DirectWhole,
    IndirectPlain,
    IndirectSplit,
    IndirectWhole,
}

impl DispatchMode {
    fn label(self) -> &'static str {
        match self {
            Self::DirectPlain => "direct-plain",
            Self::DirectSplit => "direct-split",
            Self::DirectWhole => "direct-whole",
            Self::IndirectPlain => "indirect-plain",
            Self::IndirectSplit => "indirect-split",
            Self::IndirectWhole => "indirect-whole",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum TargetKey {
    Buf { va: u64, bytes: u32 },
    Tex { res: usize, subresource: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TexKind {
    Tiny2d,
    Lut2d,
    Tex3d,
}

impl TargetKey {
    fn describe(&self, fmt: u32, w: u32, h: u32, depth: u32, tex_kind: Option<TexKind>) -> String {
        match *self {
            Self::Buf { va, bytes } => format!("buf {va:#x} ({bytes} B, fmt={fmt})"),
            Self::Tex { res, subresource } => match tex_kind {
                Some(TexKind::Tex3d) => format!("tex3d {res:#x} sub={subresource} ({w}x{h}x{depth}, dxgi={fmt})"),
                Some(TexKind::Lut2d) => format!("lut2d {res:#x} sub={subresource} ({w}x{h}, dxgi={fmt})"),
                _ => format!("tex {res:#x} sub={subresource} ({w}x{h}, dxgi={fmt})"),
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TinyTexUav {
    res: usize,
    format: DXGI_FORMAT,
    subresource: u32,
    width: u32,
    height: u32,
    depth: u32,
    kind: TexKind,
}

#[derive(Clone, Copy, Debug)]
struct TinyBufUav {
    bytes: u32,
    format: u32,
    is_float: bool,
    is_f16: bool,
}

#[derive(Clone, Copy, Debug)]
struct AnyTexView {
    res: usize,
    va: u64,
    format: DXGI_FORMAT,
    subresource: u32,
    width: u32,
    height: u32,
    depth: u32,
    is_3d: bool,
    is_uav: bool,
}

#[derive(Clone, Copy, Debug)]
struct TexMeta {
    va: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    is_3d: bool,
}

/// Registered tiny texture UAVs keyed by global PC descriptor heap index (`T# word 0`).
/// Survives raw CPU descriptor copies (`CopyDescriptorsSimple` / `memcpy`).
static TINY_TEX_BY_SLOT: Mutex<Option<HashMap<u32, TinyTexUav>>> = Mutex::new(None);
/// Set of live resource raw pointers registered in `TINY_TEX_BY_SLOT` (fast filter in `ResourceBarrier`).
static TINY_TEX_RES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
/// Registered tiny buffer UAVs keyed by console VA.
static TINY_BUF_BY_VA: Mutex<Option<HashMap<u64, TinyBufUav>>> = Mutex::new(None);
/// Tracks `(res, subresource_or_all)` currently in `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`.
/// Keyed by `res -> HashMap<u32, bool>` (`D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES` = uniform state).
static TEX_UAV_STATE: Mutex<Option<HashMap<usize, HashMap<u32, bool>>>> = Mutex::new(None);

/// Follow-mode registries (populated ONLY when `follow_enabled()`):
/// All texture SRVs and UAVs keyed by global PC descriptor heap index (`T# word 0`).
static ALL_TEX_BY_SLOT: Mutex<Option<HashMap<u32, AnyTexView>>> = Mutex::new(None);
/// Metadata per texture resource for readable producer-chain logging.
static ALL_TEX_META: Mutex<Option<HashMap<usize, TexMeta>>> = Mutex::new(None);
/// Last committed PC `D3D12_RESOURCE_STATES` per `(res, subresource_or_all)`.
static ALL_TEX_STATES: Mutex<Option<HashMap<usize, HashMap<u32, D3D12_RESOURCE_STATES>>>> = Mutex::new(None);
/// Per-command-list recorded PC `D3D12_RESOURCE_STATES` transitions (`list -> res -> sub -> state`).
static LIST_TEX_STATES: Mutex<Option<HashMap<usize, HashMap<usize, HashMap<u32, D3D12_RESOURCE_STATES>>>>> = Mutex::new(None);

/// Record a texture SRV for follow-mode producer/root tracking (only when `follow_enabled()`).
pub(in crate::hle::d3d12x) fn note_srv_texture(
    srv_heap_index: u32,
    res: usize,
    va: u64,
    rdesc: &D3D12_RESOURCE_DESC,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
) {
    if !follow_enabled() || res == 0 || rdesc.Width == 0 || rdesc.Height == 0 {
        return;
    }
    let is_3d = rdesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let (format, mip, first_slice) = match desc {
        Some(v) => {
            let fmt = if v.Format == DXGI_FORMAT_UNKNOWN { rdesc.Format } else { v.Format };
            let (mip, first) = unsafe {
                let a = &v.Anonymous;
                match v.ViewDimension.0 {
                    2 => (a.Texture1D.MostDetailedMip, 0),
                    3 => (a.Texture1DArray.MostDetailedMip, a.Texture1DArray.FirstArraySlice),
                    4 => (a.Texture2D.MostDetailedMip, 0),
                    5 => (a.Texture2DArray.MostDetailedMip, a.Texture2DArray.FirstArraySlice),
                    8 => (a.Texture3D.MostDetailedMip, 0),
                    9 => (a.TextureCube.MostDetailedMip, 0),
                    10 => (a.TextureCubeArray.MostDetailedMip, a.TextureCubeArray.First2DArrayFace),
                    _ => (0, 0),
                }
            };
            (fmt, mip, first)
        }
        None => (rdesc.Format, 0, 0),
    };
    let mip_levels = (rdesc.MipLevels as u32).max(1);
    let subresource = if is_3d {
        mip
    } else {
        mip.saturating_add(first_slice.saturating_mul(mip_levels))
    };
    let w = ((rdesc.Width as u32) >> mip.min(31)).max(1);
    let h = (rdesc.Height >> mip.min(31)).max(1);
    let d = if is_3d {
        ((rdesc.DepthOrArraySize as u32) >> mip.min(31)).max(1)
    } else {
        (rdesc.DepthOrArraySize as u32).max(1)
    };
    let view = AnyTexView { res, va, format, subresource, width: w, height: h, depth: d, is_3d, is_uav: false };
    ALL_TEX_BY_SLOT.lock().unwrap().get_or_insert_with(HashMap::new).insert(srv_heap_index, view);
    ALL_TEX_META.lock().unwrap().get_or_insert_with(HashMap::new).entry(res).or_insert(TexMeta {
        va,
        format: format.0 as u32,
        width: rdesc.Width as u32,
        height: rdesc.Height,
        depth: rdesc.DepthOrArraySize as u32,
        is_3d,
    });
}

/// Record a small 2D texture, 2D LUT (`<= 256x256`), or 3D texture (`<= 128^3`) UAV at
/// `CreateUnorderedAccessView` (only when `enabled()`). Also records any texture UAV into
/// `ALL_TEX_BY_SLOT` when `follow_enabled()`.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) fn note_uav_texture(
    srv_heap_index: u32,
    res: usize,
    va: u64,
    format: DXGI_FORMAT,
    mip: u32,
    first_slice: u32,
    mip_levels: u32,
    width: u32,
    height: u32,
    depth: u32,
    is_3d: bool,
) {
    if !enabled() || res == 0 || width == 0 || height == 0 || depth == 0 {
        return;
    }
    let subresource = if is_3d {
        mip
    } else {
        mip.saturating_add(first_slice.saturating_mul(mip_levels.max(1)))
    };
    if follow_enabled() {
        let view = AnyTexView { res, va, format, subresource, width, height, depth, is_3d, is_uav: true };
        ALL_TEX_BY_SLOT.lock().unwrap().get_or_insert_with(HashMap::new).insert(srv_heap_index, view);
        ALL_TEX_META.lock().unwrap().get_or_insert_with(HashMap::new).entry(res).or_insert(TexMeta {
            va,
            format: format.0 as u32,
            width,
            height,
            depth,
            is_3d,
        });
    }
    let kind = if is_3d {
        if width > MAX_TEX3D_DIM || height > MAX_TEX3D_DIM || depth > MAX_TEX3D_DIM {
            return;
        }
        TexKind::Tex3d
    } else if depth == 1 && width <= MAX_TEX_DIM && height <= MAX_TEX_DIM {
        TexKind::Tiny2d
    } else if depth == 1 && width <= MAX_LUT2D_DIM && height <= MAX_LUT2D_DIM {
        TexKind::Lut2d
    } else {
        return;
    };
    let info = TinyTexUav { res, format, subresource, width, height, depth, kind };
    TINY_TEX_BY_SLOT.lock().unwrap().get_or_insert_with(HashMap::new).insert(srv_heap_index, info);
    TINY_TEX_RES.lock().unwrap().get_or_insert_with(HashSet::new).insert(res);
}

/// Record a small buffer UAV at `CreateUnorderedAccessView` / `CreateUnorderedAccessViewAt`.
pub(in crate::hle::d3d12x) fn note_uav_buffer(
    va: u64,
    bytes: u64,
    _stride: u32,
    format: u32,
    dxgi_format: DXGI_FORMAT,
) {
    if !enabled() || va == 0 || bytes == 0 || bytes > MAX_BUF_BYTES {
        return;
    }
    let is_float = dxgi_is_float(dxgi_format.0 as u32);
    let is_f16 = dxgi_is_f16(dxgi_format.0 as u32);
    TINY_BUF_BY_VA.lock().unwrap().get_or_insert_with(HashMap::new).insert(
        va,
        TinyBufUav { bytes: bytes as u32, format, is_float, is_f16 },
    );
}

/// Drop tracking metadata for a released resource (only when `enabled()`).
pub(in crate::hle::d3d12x) fn forget_resource(res: usize) {
    if !enabled() || res == 0 {
        return;
    }
    if follow_enabled() {
        if let Some(m) = ALL_TEX_BY_SLOT.lock().unwrap().as_mut() {
            m.retain(|_, v| v.res != res);
        }
        if let Some(m) = ALL_TEX_META.lock().unwrap().as_mut() {
            m.remove(&res);
        }
        if let Some(m) = ALL_TEX_STATES.lock().unwrap().as_mut() {
            m.remove(&res);
        }
        if let Some(lists) = LIST_TEX_STATES.lock().unwrap().as_mut() {
            for m in lists.values_mut() {
                m.remove(&res);
            }
        }
    }
    let was = TINY_TEX_RES.lock().unwrap().as_mut().is_some_and(|s| s.remove(&res));
    if !was {
        return;
    }
    if let Some(m) = TINY_TEX_BY_SLOT.lock().unwrap().as_mut() {
        m.retain(|_, v| v.res != res);
    }
    if let Some(m) = TEX_UAV_STATE.lock().unwrap().as_mut() {
        m.remove(&res);
    }
}

/// Track `UNORDERED_ACCESS` transitions for registered tiny texture UAVs, plus exact PC states
/// for all textures when `follow_enabled()`.
pub(in crate::hle::d3d12x) fn note_transitions(list: usize, transitions: &[(usize, u32, D3D12_RESOURCE_STATES)]) {
    if !enabled() || transitions.is_empty() {
        return;
    }
    if follow_enabled() {
        let mut lists = LIST_TEX_STATES.lock().unwrap();
        let lmap = lists.get_or_insert_with(HashMap::new).entry(list).or_default();
        let mut global = ALL_TEX_STATES.lock().unwrap();
        let gmap = global.get_or_insert_with(HashMap::new);
        for &(res, sub, after) in transitions {
            if res == 0 {
                continue;
            }
            for entry in [lmap.entry(res).or_default(), gmap.entry(res).or_default()] {
                if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
                    entry.clear();
                    entry.insert(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, after);
                } else {
                    entry.insert(sub, after);
                }
            }
        }
    }
    let has_any = {
        let g = TINY_TEX_RES.lock().unwrap();
        g.as_ref().is_some_and(|s| transitions.iter().any(|(r, _, _)| s.contains(r)))
    };
    if !has_any {
        return;
    }
    let tracked = TINY_TEX_RES.lock().unwrap();
    let Some(tracked) = tracked.as_ref() else { return };
    let mut states = TEX_UAV_STATE.lock().unwrap();
    let map = states.get_or_insert_with(HashMap::new);
    for &(res, sub, after) in transitions {
        if !tracked.contains(&res) {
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

fn current_tex_state(list: usize, res: usize, sub: u32) -> Option<D3D12_RESOURCE_STATES> {
    if let Some(st) = LIST_TEX_STATES
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|lists| lists.get(&list))
        .and_then(|m| m.get(&res))
        .and_then(|s| s.get(&sub).or_else(|| s.get(&D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)).copied())
    {
        return Some(st);
    }
    if let Some(st) = ALL_TEX_STATES
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|m| m.get(&res))
        .and_then(|s| s.get(&sub).or_else(|| s.get(&D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)).copied())
    {
        return Some(st);
    }
    super::depth_uav::twin_state(res)
}

fn is_tex_in_uav(res: usize, sub: u32) -> bool {
    let g = TEX_UAV_STATE.lock().unwrap();
    let Some(m) = g.as_ref().and_then(|m| m.get(&res)) else {
        return false;
    };
    m.get(&sub)
        .or_else(|| m.get(&D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES))
        .copied()
        .unwrap_or(false)
}

#[derive(Clone, Debug)]
struct CaptureSlot {
    target: TargetKey,
    readback_off: u64,
    copy_bytes: u32,
    row_pitch: u32,
    row_bytes: u32,
    rows: u32,
    width: u32,
    height: u32,
    depth: u32,
    tex_kind: Option<TexKind>,
    format: u32,
    is_float: bool,
    is_f16: bool,
    registered_uav: bool,
}

#[derive(Clone, Debug)]
struct DispatchRecord {
    cs_hash: u64,
    mode: DispatchMode,
    groups: [u32; 3],
    captures: Vec<CaptureSlot>,
    inputs: Vec<TargetKey>,
}

struct SendResource(ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded COM interfaces.
unsafe impl Send for SendResource {}
unsafe impl Sync for SendResource {}

struct SendQueue(ID3D12CommandQueue);
// SAFETY: D3D12 command queues are free-threaded COM interfaces.
unsafe impl Send for SendQueue {}
unsafe impl Sync for SendQueue {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotOrigin {
    TableOff { table_idx: u8, byte_off: u32 },
    ViewHeapIdx(u32),
    D24Plane0,
    OmDsv,
}

impl SlotOrigin {
    fn label(self) -> String {
        match self {
            Self::TableOff { table_idx, byte_off } => format!("t{table_idx}+{byte_off:#x}"),
            Self::ViewHeapIdx(idx) => format!("heap[{idx}]"),
            Self::D24Plane0 => "d24_plane0".to_string(),
            Self::OmDsv => "om_dsv".to_string(),
        }
    }
}

#[derive(Clone, Debug)]
struct FollowRootSample {
    stage: &'static str,
    shader_hash: u64,
    origin: SlotOrigin,
    view: AnyTexView,
    state: u32,
    is_write: bool,
    full_depth: bool,
    bpp: u32,
    capture: Result<CaptureSlot, &'static str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum FollowEvent {
    Compute {
        cs_hash: u64,
        groups: [u32; 3],
        reads: Vec<usize>,
        writes: Vec<usize>,
    },
    Draw {
        vs_hash: u64,
        ps_hash: u64,
        reads: Vec<usize>,
        rtvs: Vec<usize>,
        dsv: Option<usize>,
    },
    D24ToPlane {
        depth: usize,
        twin: usize,
        sub: u32,
        width: u32,
        height: u32,
        r16: bool,
    },
}

#[derive(Clone, Debug)]
struct FollowListRecord {
    event: FollowEvent,
    samples: Vec<FollowRootSample>,
}

struct SubmittedFollowBatch {
    queue_type: i32,
    records: Vec<FollowListRecord>,
}

struct ActiveSession {
    armed_frame: u64,
    trigger_reason: &'static str,
    readback: SendResource,
    readback_cap: u64,
    max_captures: usize,
    next_off: AtomicU64,
    capture_count: AtomicU32,
    dispatches_seen: AtomicU64,
    draws_seen: AtomicU64,
    submits_seen: AtomicU64,
    by_list: Mutex<HashMap<usize, Vec<DispatchRecord>>>,
    submitted: Mutex<Vec<SubmittedBatch>>,
    follow_by_list: Mutex<HashMap<usize, Vec<FollowListRecord>>>,
    follow_submitted: Mutex<Vec<SubmittedFollowBatch>>,
    root_hits: Mutex<HashMap<(&'static str, u64), usize>>,
    depth_copies_seen: Mutex<HashSet<(usize, u32)>>,
    d24_to_plane_copies: AtomicU32,
    queues: Mutex<HashMap<usize, SendQueue>>,
    /// Keep copied source textures alive until the end-of-frame GPU wait completes.
    retained_res: Mutex<Vec<SendResource>>,
}

struct SubmittedBatch {
    queue_type: i32,
    records: Vec<DispatchRecord>,
}

static SESSION: Mutex<Option<Arc<ActiveSession>>> = Mutex::new(None);
/// Readback buffers (system RAM, `HEAP_TYPE_READBACK`) and source textures retained when a probe
/// session finalizes while recorded-but-unsubmitted command lists still reference `session.readback`.
/// Dropping `session.readback` while unsubmitted lists hold `Copy*` commands targeting its GPU VA
/// causes a DRED page fault (`0x887A0006`) when those lists submit on a later frame.
static RETIRED_RESOURCES: Mutex<Vec<SendResource>> = Mutex::new(Vec::new());

fn should_retire_probe_readback(pending_unsubmitted: usize, pending_follow_unsubmitted: usize) -> bool {
    pending_unsubmitted > 0 || pending_follow_unsubmitted > 0
}

fn should_walk_root_chain(is_write: bool, all_zero_opt: Option<bool>) -> bool {
    !is_write && all_zero_opt == Some(true)
}

fn retire_session_resources_if_unsubmitted(
    session: &ActiveSession,
    pending_unsubmitted: usize,
    pending_follow_unsubmitted: usize,
) {
    if !should_retire_probe_readback(pending_unsubmitted, pending_follow_unsubmitted) {
        return;
    }
    let mut retired = RETIRED_RESOURCES.lock().unwrap();
    retired.push(SendResource(session.readback.0.clone()));
    let mut extra = session.retained_res.lock().unwrap();
    let extra_n = extra.len();
    retired.extend(extra.drain(..));
    crate::xlog_info!(
        "D3D12.X: UCL_PROBE_TINY_UAV: retained readback buffer (+{extra_n} source refs) for {pending_unsubmitted} unsubmitted tiny records and {pending_follow_unsubmitted} unsubmitted follow records"
    );
}

/// Decoded buffer V# fields from `gpu::desc::buffer_words`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DecodedVSharp {
    va: u64,
    stride: u32,
    num_records: u32,
    format: u32,
    byte_len: u64,
    is_cbv: bool,
}

fn decode_vsharp(w: &[u32; 4]) -> Option<DecodedVSharp> {
    // Matches `gpu::desc::buffer_words`: bits [11:0] == 0xFAC, bit 24 == 1.
    if (w[3] & 0xFFF) != 0xFAC || ((w[3] >> 24) & 1) == 0 {
        return None;
    }
    let va = (w[0] as u64) | (((w[1] & 0xFFFF) as u64) << 32);
    if va == 0 {
        return None;
    }
    let stride = (w[1] >> 16) & 0x3FFF;
    let num_records = w[2];
    let format = (w[3] >> 12) & 0x7F;
    let byte_len = if stride == 0 {
        num_records as u64
    } else {
        (stride as u64).saturating_mul(num_records as u64)
    };
    if byte_len == 0 {
        return None;
    }
    let is_cbv = stride == 16 && format == 77;
    Some(DecodedVSharp { va, stride, num_records, format, byte_len, is_cbv })
}

fn is_tsharp(w: &[u32; 8]) -> bool {
    (w[3] >> 28) >= 8
}

fn dxgi_is_float(fmt: u32) -> bool {
    // R32G32B32A32_FLOAT=2, R32G32B32_FLOAT=6, R16G16B16A16_FLOAT=10, R32G32_FLOAT=16,
    // R11G11B10_FLOAT=26, R16G16_FLOAT=34, R32_FLOAT=41, R16_FLOAT=54
    matches!(fmt, 2 | 6 | 10 | 16 | 26 | 34 | 41 | 54)
}

fn dxgi_is_f16(fmt: u32) -> bool {
    // R16G16B16A16_FLOAT=10, R16G16_FLOAT=34, R16_FLOAT=54
    matches!(fmt, 10 | 34 | 54)
}

fn dxgi_is_depth(fmt: u32) -> bool {
    // R32G8X24_TYPELESS=19, D32_FLOAT_S8X24_UINT=20, R32_FLOAT_X8X24_TYPELESS=21,
    // R32_TYPELESS=39, D32_FLOAT=40, R24G8_TYPELESS=44, D24_UNORM_S8_UINT=45,
    // R24_UNORM_X8_TYPELESS=46, R16_TYPELESS=53, D16_UNORM=55
    matches!(fmt, 19 | 20 | 21 | 39 | 40 | 44 | 45 | 46 | 53 | 55)
}

fn dxgi_is_bc(fmt: u32) -> bool {
    // BC1..BC5 (70..=84), BC6H/BC7 (94..=99)
    matches!(fmt, 70..=84 | 94..=99)
}

fn state_allows_copy(list_type: D3D12_COMMAND_LIST_TYPE, state: D3D12_RESOURCE_STATES) -> Result<(), &'static str> {
    let s = state.0 as u32;
    let unsafe_bits = D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32
        | D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32
        | D3D12_RESOURCE_STATE_STREAM_OUT.0 as u32
        | D3D12_RESOURCE_STATE_COPY_DEST.0 as u32
        | D3D12_RESOURCE_STATE_RESOLVE_DEST.0 as u32
        | D3D12_RESOURCE_STATE_RESOLVE_SOURCE.0 as u32
        | D3D12_RESOURCE_STATE_PREDICATION.0 as u32;
    if (s & unsafe_bits) != 0 {
        return Err("unsafe_state");
    }
    if list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE {
        let direct_only = D3D12_RESOURCE_STATE_DEPTH_READ.0 as u32
            | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32
            | D3D12_RESOURCE_STATE_INDEX_BUFFER.0 as u32
            | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0 as u32;
        if (s & direct_only) != 0 {
            return Err("compute_queue_direct_state");
        }
    }
    Ok(())
}

fn gfx10_is_f16(fmt: u32) -> bool {
    // GFX10 `BUF_FORMATS`: 13=16_FLOAT, 29=16_16_FLOAT, 71=16_16_16_16_FLOAT.
    matches!(fmt, 13 | 29 | 71)
}

/// Only treat an unregistered inline V# buffer as floating-point when it is a typed float view
/// (`stride == format_bytes(fmt)`), never raw (`stride == 0`) or structured buffers (which default
/// to `fmt = 22` in `buffer_words_at_checked` and commonly carry integer bit patterns).
fn gfx10_unregistered_is_float(stride: u32, fmt: u32) -> bool {
    let is_float_fmt = matches!(fmt, 13 | 22 | 29 | 64 | 71 | 74 | 77);
    is_float_fmt && stride > 0 && stride == crate::gpu::desc::format_bytes(fmt)
}

fn should_finalize_on_present(armed_frame: u64, present_frame: u64) -> bool {
    present_frame.saturating_sub(armed_frame) >= CAPTURE_PRESENTS
}

/// Collect candidate 32-byte console descriptor slot virtual addresses to inspect for a compute
/// dispatch:
/// 1. First `TABLE_CONSECUTIVE_SLOTS` entries of every `Param::Table` (direct table bindings).
/// 2. Indexed entries (`table + 32 * idx`) of every `Param::Table`.
/// 3. Indexed entries (`view_heap + 32 * idx`) of the currently bound console CBV/SRV/UAV heap
///    (`s.heaps[0]`, SM 6.6 `ResourceDescriptorHeap[idx]` bindless indexing).
fn collect_descriptor_slot_vas(uma_base: usize, tables: &[u32], view_heap: u32, indices: &[u32]) -> Vec<usize> {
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

/// Collect descriptor slot VAs paired with their origin (`t<n>+0x<off>` or `heap[<idx>]`) for
/// follow-mode root sampling and producer graph extraction.
fn collect_slot_entries_with_origin(
    uma_base: usize,
    tables: &[u32],
    view_heap: u32,
    indices: &[u32],
    consecutive: usize,
) -> Vec<(usize, SlotOrigin)> {
    let mut out = Vec::with_capacity(
        tables.len().saturating_mul(consecutive + indices.len())
            + if view_heap != 0 { indices.len() } else { 0 },
    );
    let mut seen = HashSet::new();
    for (ti, &t) in tables.iter().enumerate() {
        let base = uma_base.wrapping_add(t as usize);
        let tidx = ti.min(u8::MAX as usize) as u8;
        for k in 0..consecutive {
            let va = base.wrapping_add(32 * k);
            if seen.insert(va) {
                out.push((va, SlotOrigin::TableOff { table_idx: tidx, byte_off: (32 * k) as u32 }));
            }
        }
        for &idx in indices {
            let va = base.wrapping_add(32 * idx as usize);
            if seen.insert(va) {
                out.push((va, SlotOrigin::TableOff { table_idx: tidx, byte_off: idx.saturating_mul(32) }));
            }
        }
    }
    if view_heap != 0 {
        let base = uma_base.wrapping_add(view_heap as usize);
        for &idx in indices {
            let va = base.wrapping_add(32 * idx as usize);
            if seen.insert(va) {
                out.push((va, SlotOrigin::ViewHeapIdx(idx)));
            }
        }
    }
    out
}

/// Convert IEEE-754 binary16 bits to f32 (exact for normal, subnormal, zero, Inf, NaN).
pub(super) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half -> normal f32
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf or NaN
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

#[derive(Clone, Debug, PartialEq)]
struct ValueSummary {
    has_nan: bool,
    has_inf: bool,
    all_zero: bool,
    sample_floats: Vec<f32>,
    sample_hex: String,
}

fn analyze_bytes(bytes: &[u8], is_float: bool, is_f16: bool) -> ValueSummary {
    let all_zero = bytes.iter().all(|&b| b == 0);
    let mut has_nan = false;
    let mut has_inf = false;
    let mut sample_floats = Vec::new();
    if is_float {
        if is_f16 {
            for chunk in bytes.chunks_exact(2) {
                let v = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                if v.is_nan() {
                    has_nan = true;
                } else if v.is_infinite() {
                    has_inf = true;
                }
                if sample_floats.len() < 8 {
                    sample_floats.push(v);
                }
            }
        } else {
            for chunk in bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if v.is_nan() {
                    has_nan = true;
                } else if v.is_infinite() {
                    has_inf = true;
                }
                if sample_floats.len() < 8 {
                    sample_floats.push(v);
                }
            }
        }
    }
    let hex_len = bytes.len().min(32);
    let mut sample_hex = String::with_capacity(hex_len * 2);
    for &b in &bytes[..hex_len] {
        use std::fmt::Write;
        let _ = write!(&mut sample_hex, "{b:02x}");
    }
    ValueSummary { has_nan, has_inf, all_zero, sample_floats, sample_hex }
}

fn trigger_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(root) = std::env::var("UCL_DATA_ROOT") {
        let p = PathBuf::from(root.trim()).join("probe_tiny_uav.req");
        out.push(p);
    }
    if let Some(logs) = crate::state::boot().map(|b| b.logs_dir()) {
        out.push(logs.join("probe_tiny_uav.req"));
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

unsafe fn alloc_readback(dev: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource, String> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut rb: Option<ID3D12Resource> = None;
    super::title_textures::own_work(|| {
        dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb)
    })
    .map_err(|e| format!("CreateCommittedResource(READBACK): {e}"))?;
    rb.ok_or_else(|| "CreateCommittedResource returned null".into())
}

fn alloc_slot(session: &ActiveSession, bytes: u64, align: u64) -> Option<u64> {
    let idx = session.capture_count.fetch_add(1, Ordering::Relaxed) as usize;
    if idx >= session.max_captures {
        return None;
    }
    let align = align.max(4);
    let mut cur = session.next_off.load(Ordering::Relaxed);
    loop {
        let aligned = (cur + align - 1) & !(align - 1);
        let end = aligned.checked_add(bytes)?;
        if end > session.readback_cap {
            return None;
        }
        match session.next_off.compare_exchange_weak(cur, end, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return Some(aligned),
            Err(next) => cur = next,
        }
    }
}

unsafe fn emit_uav_and_transition_res(
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    subresource: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let uav = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    };
    let trans = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Subresource: subresource,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    let mut barriers = [uav, trans];
    list.ResourceBarrier(&barriers);
    std::mem::ManuallyDrop::drop(&mut barriers[0].Anonymous.UAV);
    std::mem::ManuallyDrop::drop(&mut barriers[1].Anonymous.Transition);
}

unsafe fn emit_transition_res(
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    subresource: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let mut b = [D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Subresource: subresource,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }];
    list.ResourceBarrier(&b);
    std::mem::ManuallyDrop::drop(&mut b[0].Anonymous.Transition);
}

unsafe fn emit_uav_only(list: &ID3D12GraphicsCommandList) {
    let mut b = [D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    }];
    list.ResourceBarrier(&b);
    std::mem::ManuallyDrop::drop(&mut b[0].Anonymous.UAV);
}

/// Record post-dispatch readback copies for any tiny/LUT/3D UAV targets referenced by this
/// compute dispatch. Fast-path no-op (1 atomic load) whenever `!recording()`.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn after_compute_dispatch(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    pso: usize,
    mode: DispatchMode,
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
    let Some(session) = SESSION.lock().unwrap().clone() else {
        return;
    };
    session.dispatches_seen.fetch_add(1, Ordering::Relaxed);
    let Some(layout) = layout else { return };
    let Some(u) = crate::gpu::uma::get() else { return };
    let mut dev_opt: Option<ID3D12Device> = None;
    let _ = list.GetDevice(&mut dev_opt);
    let Some(dev) = dev_opt else { return };

    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut tables: Vec<u32> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut direct_buf_vas: Vec<u64> = Vec::new();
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
                if va != 0 {
                    direct_buf_vas.push(va);
                    if crate::gpu::shader::readable(va as usize, 4 * 64) {
                        for k in 0..64usize {
                            let w = ((va as usize + 4 * k) as *const u32).read_unaligned();
                            if w < (1 << 20) {
                                indices.push(w);
                            }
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

    let mut seen_targets: HashSet<TargetKey> = HashSet::new();
    let mut captures: Vec<CaptureSlot> = Vec::new();
    let mut inputs: Vec<TargetKey> = Vec::new();

    // 1. Direct root UAV buffers registered as tiny buffers.
    for va in direct_buf_vas {
        let reg = TINY_BUF_BY_VA.lock().unwrap().as_ref().and_then(|m| m.get(&va).copied());
        if let Some(info) = reg {
            let key = TargetKey::Buf { va, bytes: info.bytes };
            if seen_targets.insert(key) && captures.len() < MAX_CAPTURES_PER_DISPATCH {
                if let Some(slot) = copy_uma_buf(list, &session, u, va, info.bytes, info.format, info.is_float, info.is_f16, true) {
                    captures.push(slot);
                }
            }
        }
    }

    // 2. Descriptor table entries (first 16 consecutive + indexed) and bound view-heap bindless
    //    entries (both tiny/LUT/3D T# texture UAVs and tiny V# buffer UAVs).
    let slot_vas = collect_descriptor_slot_vas(u.base(), &tables, view_heap, &indices);
    for slot_va in slot_vas {
        if !crate::gpu::shader::readable(slot_va, 32) {
            continue;
        }
        let mut w = [0u32; 8];
        for k in 0..8 {
            w[k] = ((slot_va + 4 * k) as *const u32).read_unaligned();
        }
        if is_tsharp(&w) {
            let srv_idx = w[0];
            let tex_info = TINY_TEX_BY_SLOT.lock().unwrap().as_ref().and_then(|m| m.get(&srv_idx).copied());
            let Some(ti) = tex_info else { continue };
            let key = TargetKey::Tex { res: ti.res, subresource: ti.subresource };
            if !seen_targets.insert(key) {
                continue;
            }
            if is_tex_in_uav(ti.res, ti.subresource) {
                if captures.len() < MAX_CAPTURES_PER_DISPATCH {
                    if let Some(slot) = copy_tiny_tex(&dev, list, &session, ti) {
                        captures.push(slot);
                    }
                }
            } else {
                inputs.push(key);
            }
        } else {
            let Some(v) = decode_vsharp(&[w[0], w[1], w[2], w[3]]) else { continue };
            if v.is_cbv || v.byte_len > MAX_BUF_BYTES {
                continue;
            }
            let reg = TINY_BUF_BY_VA.lock().unwrap().as_ref().and_then(|m| m.get(&v.va).copied());
            let registered_uav = reg.is_some();
            if !registered_uav && v.byte_len > MAX_UNREGISTERED_BUF_BYTES {
                continue;
            }
            let bytes = v.byte_len.min(MAX_BUF_BYTES) as u32;
            let key = TargetKey::Buf { va: v.va, bytes };
            if !seen_targets.insert(key) {
                continue;
            }
            if let Some(info) = reg {
                if captures.len() < MAX_CAPTURES_PER_DISPATCH {
                    if let Some(slot) = copy_uma_buf(list, &session, u, v.va, bytes, v.format, info.is_float, info.is_f16, true) {
                        captures.push(slot);
                    }
                }
            } else {
                // Unregistered small non-CBV V# in UMA: probe if <= 64 B (might be an
                // inline-created raw UAV descriptor!), and also note as potential input.
                let is_float = gfx10_unregistered_is_float(v.stride, v.format);
                let is_f16 = is_float && gfx10_is_f16(v.format);
                inputs.push(key);
                if captures.len() < MAX_CAPTURES_PER_DISPATCH {
                    if let Some(slot) = copy_uma_buf(list, &session, u, v.va, bytes, v.format, is_float, is_f16, false) {
                        captures.push(slot);
                    }
                }
            }
        }
    }

    let cs_hash = super::real::pso_shaders(pso).map_or(0, |(h, _)| h);

    if follow_enabled() {
        record_follow_compute(this, list, ty, &dev, &session, u, cs_hash, groups, &tables, view_heap, &indices);
    }

    if captures.is_empty() && inputs.is_empty() {
        return;
    }
    let rec = DispatchRecord { cs_hash, mode, groups, captures, inputs };
    session.by_list.lock().unwrap().entry(this as usize).or_default().push(rec);
}

#[allow(clippy::too_many_arguments)]
unsafe fn record_follow_compute(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    list_type: D3D12_COMMAND_LIST_TYPE,
    dev: &ID3D12Device,
    session: &ActiveSession,
    u: &crate::gpu::uma::Uma,
    cs_hash: u64,
    groups: [u32; 3],
    tables: &[u32],
    view_heap: u32,
    indices: &[u32],
) {
    let fcfg = follow_config();
    let is_cs_root = cs_hash != 0 && fcfg.cs_roots.contains(&cs_hash);
    let sample_this_hit = if is_cs_root {
        let mut hits = session.root_hits.lock().unwrap();
        let c = hits.entry(("cs", cs_hash)).or_insert(0);
        if *c < MAX_CS_ROOT_HITS {
            *c += 1;
            true
        } else {
            false
        }
    } else {
        false
    };
    let consec = if sample_this_hit { FOLLOW_TABLE_CONSECUTIVE_SLOTS } else { TABLE_CONSECUTIVE_SLOTS };
    let entries = collect_slot_entries_with_origin(u.base(), tables, view_heap, indices, consec);

    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut seen_res = HashSet::new();
    let mut samples = Vec::new();
    for (slot_va, origin) in entries {
        if !crate::gpu::shader::readable(slot_va, 32) {
            continue;
        }
        let mut w = [0u32; 8];
        for k in 0..8 {
            w[k] = ((slot_va + 4 * k) as *const u32).read_unaligned();
        }
        if !is_tsharp(&w) {
            continue;
        }
        let srv_idx = w[0];
        let view = ALL_TEX_BY_SLOT.lock().unwrap().as_ref().and_then(|m| m.get(&srv_idx).copied());
        let Some(view) = view else { continue };
        let st_opt = current_tex_state(this as usize, view.res, view.subresource);
        let in_uav = st_opt.is_some_and(|st| (st.0 as u32 & D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32) != 0);
        if seen_res.insert(view.res) {
            if in_uav {
                writes.push(view.res);
            } else {
                reads.push(view.res);
            }
        }
        let want_res = !fcfg.res_roots.is_empty() && fcfg.res_roots.contains(&view.res);
        if (sample_this_hit || want_res) && samples.len() < MAX_SAMPLES_PER_ROOT_HIT {
            if !samples.iter().any(|s: &FollowRootSample| s.view.res == view.res && s.view.subresource == view.subresource && s.origin == origin) {
                let sample = sample_any_tex(dev, list, list_type, session, "cs", cs_hash, origin, view, st_opt, in_uav);
                samples.push(sample);
            }
        }
    }
    if reads.is_empty() && writes.is_empty() && samples.is_empty() {
        return;
    }
    let event = FollowEvent::Compute { cs_hash, groups, reads, writes };
    session.follow_by_list.lock().unwrap().entry(this as usize).or_default().push(FollowListRecord { event, samples });
}

/// Record a translated graphics draw into the follow-mode producer graph and GPU-sample bound
/// SRVs/UAVs when the VS/PS hash (or a bound resource) matches `UCL_PROBE_FOLLOW`.
/// Fast-path no-op whenever `!follow_recording()`.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn after_graphics_draw(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    bound_pso: usize,
    real_pso: usize,
    layout: Option<&Arc<Layout>>,
    args: &[u8],
    view_heap: u32,
) {
    if !follow_recording() {
        return;
    }
    let ty = list.GetType();
    if ty != D3D12_COMMAND_LIST_TYPE_DIRECT {
        return;
    }
    let Some(session) = SESSION.lock().unwrap().clone() else {
        return;
    };
    session.draws_seen.fetch_add(1, Ordering::Relaxed);
    let (vs_hash, ps_hash) = super::real::pso_shaders(bound_pso)
        .or_else(|| super::real::pso_shaders(real_pso))
        .unwrap_or((0, 0));

    let mut rtvs: Vec<usize> = super::list_x::bound_render_targets(this)
        .into_iter()
        .filter_map(super::present::rtv_resource)
        .filter(|&r| r != 0)
        .collect();
    rtvs.sort_unstable();
    rtvs.dedup();
    let dsv = super::list_x::bound_dsv(this).and_then(super::present::rtv_resource).filter(|&r| r != 0);

    // Populate metadata lazily for RTVs/DSV if not yet seen via SRV/UAV creation.
    for r in rtvs.iter().copied().chain(dsv) {
        let missing = ALL_TEX_META.lock().unwrap().as_ref().is_none_or(|m| !m.contains_key(&r));
        if missing {
            if let Some(res_obj) = ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)) {
                let rd = res_obj.GetDesc();
                let va = super::title_textures::address(r)
                    .or_else(|| super::vram::target_va_bytes(r).map(|(p, _)| p))
                    .unwrap_or(0) as u64;
                ALL_TEX_META.lock().unwrap().get_or_insert_with(HashMap::new).insert(
                    r,
                    TexMeta {
                        va,
                        format: rd.Format.0 as u32,
                        width: rd.Width as u32,
                        height: rd.Height,
                        depth: rd.DepthOrArraySize as u32,
                        is_3d: rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    },
                );
            }
        }
    }

    let fcfg = follow_config();
    let is_vs_root = vs_hash != 0 && fcfg.vs_roots.contains(&vs_hash);
    let is_ps_root = ps_hash != 0 && fcfg.ps_roots.contains(&ps_hash);
    let (sample_this_hit, stage_tag, root_hash) = if is_vs_root {
        let mut hits = session.root_hits.lock().unwrap();
        let c = hits.entry(("vs", vs_hash)).or_insert(0);
        if *c < MAX_GFX_ROOT_HITS {
            *c += 1;
            (true, "vs", vs_hash)
        } else {
            (false, "vs", vs_hash)
        }
    } else if is_ps_root {
        let mut hits = session.root_hits.lock().unwrap();
        let c = hits.entry(("ps", ps_hash)).or_insert(0);
        if *c < MAX_GFX_ROOT_HITS {
            *c += 1;
            (true, "ps", ps_hash)
        } else {
            (false, "ps", ps_hash)
        }
    } else {
        (false, "vs", vs_hash)
    };

    // Fast dedup for repeated non-root draws with the exact same pipeline and output targets.
    if !sample_this_hit && fcfg.res_roots.is_empty() {
        let fbl = session.follow_by_list.lock().unwrap();
        if let Some(FollowListRecord { event: FollowEvent::Draw { vs_hash: prev_vs, ps_hash: prev_ps, rtvs: prev_rtvs, dsv: prev_dsv, .. }, .. }) =
            fbl.get(&(this as usize)).and_then(|v| v.last())
        {
            if *prev_vs == vs_hash && *prev_ps == ps_hash && *prev_rtvs == rtvs && *prev_dsv == dsv {
                return;
            }
        }
    }

    let mut reads = Vec::new();
    let mut samples = Vec::new();
    if let (Some(layout), Some(u)) = (layout, crate::gpu::uma::get()) {
        let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        let mut tables: Vec<u32> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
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

        let consec = if sample_this_hit { FOLLOW_TABLE_CONSECUTIVE_SLOTS } else { TABLE_CONSECUTIVE_SLOTS };
        let entries = collect_slot_entries_with_origin(u.base(), &tables, view_heap, &indices, consec);
        let mut dev_opt: Option<ID3D12Device> = None;
        if sample_this_hit || !fcfg.res_roots.is_empty() {
            let _ = list.GetDevice(&mut dev_opt);
        }
        let mut seen_res = HashSet::new();
        for (slot_va, origin) in entries {
            if !crate::gpu::shader::readable(slot_va, 32) {
                continue;
            }
            let mut w = [0u32; 8];
            for k in 0..8 {
                w[k] = ((slot_va + 4 * k) as *const u32).read_unaligned();
            }
            if !is_tsharp(&w) {
                continue;
            }
            let srv_idx = w[0];
            let view = ALL_TEX_BY_SLOT.lock().unwrap().as_ref().and_then(|m| m.get(&srv_idx).copied());
            let Some(view) = view else { continue };
            if seen_res.insert(view.res) {
                reads.push(view.res);
            }
            let want_res = !fcfg.res_roots.is_empty() && fcfg.res_roots.contains(&view.res);
            if (sample_this_hit || want_res) && samples.len() < MAX_SAMPLES_PER_ROOT_HIT {
                if let Some(dev) = dev_opt.as_ref() {
                    if !samples.iter().any(|s: &FollowRootSample| s.view.res == view.res && s.view.subresource == view.subresource && s.origin == origin) {
                        let st_opt = current_tex_state(this as usize, view.res, view.subresource);
                        let is_uav_state = st_opt.is_some_and(|st| (st.0 as u32 & D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32) != 0);
                        let sample = sample_any_tex(dev, list, ty, &session, stage_tag, root_hash, origin, view, st_opt, is_uav_state);
                        samples.push(sample);
                    }
                }
            }
        }
    }
    if sample_this_hit && samples.len() < MAX_SAMPLES_PER_ROOT_HIT {
        if let Some(dsv_res) = dsv {
            if !samples.iter().any(|s: &FollowRootSample| s.view.res == dsv_res && s.view.subresource == 0) {
                let mut dev_opt: Option<ID3D12Device> = None;
                let _ = list.GetDevice(&mut dev_opt);
                if let (Some(dev), Some(res_obj)) = (dev_opt.as_ref(), ID3D12Resource::from_raw_borrowed(&(dsv_res as *mut c_void))) {
                    let rd = res_obj.GetDesc();
                    let va = ALL_TEX_META.lock().unwrap().as_ref().and_then(|m| m.get(&dsv_res).map(|x| x.va)).unwrap_or(0);
                    let view = AnyTexView {
                        res: dsv_res,
                        va,
                        format: rd.Format,
                        subresource: 0,
                        width: rd.Width as u32,
                        height: rd.Height,
                        depth: 1,
                        is_3d: false,
                        is_uav: false,
                    };
                    let st_opt = current_tex_state(this as usize, dsv_res, 0);
                    let sample = sample_any_tex(dev, list, ty, &session, stage_tag, root_hash, SlotOrigin::OmDsv, view, st_opt, false);
                    samples.push(sample);
                }
            }
        }
    }

    if rtvs.is_empty() && dsv.is_none() && samples.is_empty() {
        return;
    }
    let event = FollowEvent::Draw { vs_hash, ps_hash, reads, rtvs, dsv };
    session.follow_by_list.lock().unwrap().entry(this as usize).or_default().push(FollowListRecord { event, samples });
}

#[allow(clippy::too_many_arguments)]
unsafe fn sample_any_tex(
    dev: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    list_type: D3D12_COMMAND_LIST_TYPE,
    session: &ActiveSession,
    stage: &'static str,
    shader_hash: u64,
    origin: SlotOrigin,
    view: AnyTexView,
    state_opt: Option<D3D12_RESOURCE_STATES>,
    is_write: bool,
) -> FollowRootSample {
    let state_u32 = state_opt.map_or(u32::MAX, |s| s.0 as u32);
    let mut full_depth = false;
    let mut bpp = 4u32;
    let capture = match state_opt {
        None => Err("untracked_state"),
        Some(before) => match state_allows_copy(list_type, before) {
            Err(why) => Err(why),
            Ok(()) => copy_any_tex_sample(dev, list, session, view, before, &mut full_depth, &mut bpp),
        },
    };
    FollowRootSample { stage, shader_hash, origin, view, state: state_u32, is_write, full_depth, bpp, capture }
}

unsafe fn copy_any_tex_sample(
    dev: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    session: &ActiveSession,
    view: AnyTexView,
    before: D3D12_RESOURCE_STATES,
    full_depth_out: &mut bool,
    bpp_out: &mut u32,
) -> Result<CaptureSlot, &'static str> {
    if super::vram::is_deferred(view.res) {
        return Err("deferred_vram");
    }
    let ptr = view.res as *mut c_void;
    let Some(tex) = ID3D12Resource::from_raw_borrowed(&ptr) else {
        return Err("null_res");
    };
    let rd = tex.GetDesc();
    if rd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D && rd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        return Err("unsupported_dim");
    }
    if rd.SampleDesc.Count > 1 {
        return Err("msaa");
    }
    let rd_fmt = rd.Format.0 as u32;
    if dxgi_is_bc(rd_fmt) {
        return Err("bc_format");
    }
    let total_subs = if rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        (rd.MipLevels as u32).max(1)
    } else {
        (rd.MipLevels as u32).max(1).saturating_mul(rd.DepthOrArraySize as u32)
    };
    if view.subresource >= total_subs {
        return Err("sub_oob");
    }
    let is_depth = (rd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0 || dxgi_is_depth(rd_fmt);
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    let mut row_bytes = 0u64;
    let mut total = 0u64;
    let src_box = if is_depth {
        {
            let mut seen = session.depth_copies_seen.lock().unwrap();
            if seen.contains(&(view.res, view.subresource)) {
                return Err("depth_already_copied");
            }
            if seen.len() >= MAX_DEPTH_COPIES_PER_SESSION {
                return Err("depth_copy_cap");
            }
            seen.insert((view.res, view.subresource));
        }
        dev.GetCopyableFootprints(&rd, view.subresource, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
        if total == 0 || total > MAX_DEPTH_COPY_BYTES || rows == 0 || row_bytes == 0 {
            return Err("depth_footprint_oob");
        }
        *full_depth_out = true;
        *bpp_out = if view.width > 0 { (row_bytes / view.width as u64).max(1) as u32 } else { 4 };
        None
    } else {
        let w = view.width.max(1);
        let h = view.height.max(1);
        let sw = w.min(FOLLOW_SAMPLE_BOX);
        let sh = h.min(FOLLOW_SAMPLE_BOX);
        let left = w.saturating_sub(sw) / 2;
        let top = h.saturating_sub(sh) / 2;
        let z = if view.is_3d { view.depth / 2 } else { 0 };
        let box_desc = D3D12_RESOURCE_DESC {
            Dimension: rd.Dimension,
            Width: sw as u64,
            Height: sh,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: rd.Format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        dev.GetCopyableFootprints(&box_desc, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
        if total == 0 || total > 65_536 || rows == 0 || row_bytes == 0 {
            return Err("box_footprint_oob");
        }
        *full_depth_out = false;
        *bpp_out = if sw > 0 { (row_bytes / sw as u64).max(1) as u32 } else { 4 };
        Some(D3D12_BOX {
            left,
            top,
            front: z,
            right: left + sw,
            bottom: top + sh,
            back: z + 1,
        })
    };
    let Some(dst_off) = alloc_slot(session, total, 512) else {
        return Err("readback_full");
    };
    fp.Offset = dst_off;
    let need_trans = before != D3D12_RESOURCE_STATE_COPY_SOURCE;
    let is_uav = (before.0 as u32 & D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32) != 0;
    if need_trans {
        if is_uav {
            emit_uav_and_transition_res(list, tex, view.subresource, before, D3D12_RESOURCE_STATE_COPY_SOURCE);
        } else {
            emit_transition_res(list, tex, view.subresource, before, D3D12_RESOURCE_STATE_COPY_SOURCE);
        }
    }
    let dst = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(session.readback.0.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
    };
    let src = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: view.subresource },
    };
    super::vram::check_pc_resource_not_placeholder("tiny_uav_probe::srv", list.GetType().0, "src", tex.as_raw() as usize);
    list.CopyTextureRegion(&dst, 0, 0, 0, &src, src_box.as_ref().map(|b| b as *const D3D12_BOX));
    let mut dst = dst;
    let mut src = src;
    std::mem::ManuallyDrop::drop(&mut dst.pResource);
    std::mem::ManuallyDrop::drop(&mut src.pResource);
    if need_trans {
        emit_transition_res(list, tex, view.subresource, D3D12_RESOURCE_STATE_COPY_SOURCE, before);
    }
    session.retained_res.lock().unwrap().push(SendResource(tex.clone()));
    let fmt_u32 = view.format.0 as u32;
    Ok(CaptureSlot {
        target: TargetKey::Tex { res: view.res, subresource: view.subresource },
        readback_off: dst_off,
        copy_bytes: total as u32,
        row_pitch: fp.Footprint.RowPitch,
        row_bytes: row_bytes as u32,
        rows,
        width: view.width,
        height: view.height,
        depth: view.depth,
        tex_kind: None,
        format: fmt_u32,
        is_float: dxgi_is_float(fmt_u32),
        is_f16: dxgi_is_f16(fmt_u32),
        registered_uav: view.is_uav,
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn copy_uma_buf(
    list: &ID3D12GraphicsCommandList,
    session: &ActiveSession,
    u: &crate::gpu::uma::Uma,
    va: u64,
    bytes: u32,
    format: u32,
    is_float: bool,
    is_f16: bool,
    registered_uav: bool,
) -> Option<CaptureSlot> {
    let copy_bytes = (bytes as usize).min(MAX_BUF_COPY) as u32;
    if copy_bytes == 0 {
        return None;
    }
    let win_idx = u.window_of(va as usize)?;
    let (buf_raw, buf_off) = super::real::uma_window_buffer_gpu(va as usize, copy_bytes as usize)?;
    let src_ptr = buf_raw as *mut c_void;
    let src = ID3D12Resource::from_raw_borrowed(&src_ptr)?;
    let dst_off = alloc_slot(session, copy_bytes as u64, 16)?;
    // Windows 0..4 are bound as root UAVs on every translated compute dispatch (`abi_binds`),
    // so they are already promoted to `UNORDERED_ACCESS` on `list`. Windows >= 4 may be in
    // `COMMON` or `UNORDERED_ACCESS`; a global UAV barrier flushes L2 writes before copy.
    if win_idx < 4 {
        emit_uav_and_transition_res(
            list,
            src,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        list.CopyBufferRegion(&session.readback.0, dst_off, src, buf_off, copy_bytes as u64);
        emit_transition_res(
            list,
            src,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
    } else {
        emit_uav_only(list);
        list.CopyBufferRegion(&session.readback.0, dst_off, src, buf_off, copy_bytes as u64);
    }
    Some(CaptureSlot {
        target: TargetKey::Buf { va, bytes },
        readback_off: dst_off,
        copy_bytes,
        row_pitch: copy_bytes,
        row_bytes: copy_bytes,
        rows: 1,
        width: bytes,
        height: 1,
        depth: 1,
        tex_kind: None,
        format,
        is_float,
        is_f16,
        registered_uav,
    })
}

unsafe fn copy_tiny_tex(
    dev: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    session: &ActiveSession,
    ti: TinyTexUav,
) -> Option<CaptureSlot> {
    let ptr = ti.res as *mut c_void;
    let tex = ID3D12Resource::from_raw_borrowed(&ptr)?;
    let rd = tex.GetDesc();
    let total_subs = if rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        (rd.MipLevels as u32).max(1)
    } else {
        (rd.MipLevels as u32).max(1).saturating_mul(rd.DepthOrArraySize as u32)
    };
    if ti.subresource >= total_subs {
        return None;
    }
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    let mut row_bytes = 0u64;
    let mut total = 0u64;
    let src_box = match ti.kind {
        TexKind::Tiny2d => {
            dev.GetCopyableFootprints(&rd, ti.subresource, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
            None
        }
        TexKind::Lut2d | TexKind::Tex3d => {
            let sw = ti.width.min(LUT_SAMPLE_BOX);
            let sh = ti.height.min(LUT_SAMPLE_BOX);
            let z = if ti.kind == TexKind::Tex3d { ti.depth / 2 } else { 0 };
            let box_desc = D3D12_RESOURCE_DESC {
                Dimension: rd.Dimension,
                Width: sw as u64,
                Height: sh,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: rd.Format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            dev.GetCopyableFootprints(&box_desc, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
            Some(D3D12_BOX {
                left: 0,
                top: 0,
                front: z,
                right: sw,
                bottom: sh,
                back: z + 1,
            })
        }
    };
    if total == 0 || total > 65_536 || rows == 0 || row_bytes == 0 {
        return None;
    }
    let dst_off = alloc_slot(session, total, 512)?;
    fp.Offset = dst_off;
    emit_uav_and_transition_res(
        list,
        tex,
        ti.subresource,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let dst = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(session.readback.0.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
    };
    let src = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: ti.subresource },
    };
    super::vram::check_pc_resource_not_placeholder("tiny_uav_probe::uav", list.GetType().0, "src", tex.as_raw() as usize);
    list.CopyTextureRegion(&dst, 0, 0, 0, &src, src_box.as_ref().map(|b| b as *const D3D12_BOX));
    let mut dst = dst;
    let mut src = src;
    std::mem::ManuallyDrop::drop(&mut dst.pResource);
    std::mem::ManuallyDrop::drop(&mut src.pResource);
    emit_transition_res(
        list,
        tex,
        ti.subresource,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    session.retained_res.lock().unwrap().push(SendResource(tex.clone()));
    let fmt_u32 = ti.format.0 as u32;
    Some(CaptureSlot {
        target: TargetKey::Tex { res: ti.res, subresource: ti.subresource },
        readback_off: dst_off,
        copy_bytes: total as u32,
        row_pitch: fp.Footprint.RowPitch,
        row_bytes: row_bytes as u32,
        rows,
        width: ti.width,
        height: ti.height,
        depth: ti.depth,
        tex_kind: Some(ti.kind),
        format: fmt_u32,
        is_float: dxgi_is_float(fmt_u32),
        is_f16: dxgi_is_f16(fmt_u32),
        registered_uav: true,
    })
}

/// Direct post-`to_plane` plane-0 readback capture (`UCL_PROBE_FOLLOW`): called right after
/// `plane_copies_on` finishes its fullscreen `SV_Depth` draw into `depth_res` (currently in
/// `DEPTH_WRITE` on a `DIRECT` command list). Copies plane 0 (`R32_TYPELESS` placed footprint)
/// using unhooked native command-list calls (never re-entering `resource_barrier_x`) for the
/// first `MAX_D24_TO_PLANE_COPIES` draws per armed session.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn after_d24_to_plane(
    list_raw: *mut c_void,
    depth_res: usize,
    twin_res: usize,
    sub: u32,
    width: u32,
    height: u32,
    r16: bool,
) {
    if !follow_recording() || list_raw.is_null() || depth_res == 0 {
        return;
    }
    let Some(session) = SESSION.lock().unwrap().clone() else {
        return;
    };
    let prev = session.d24_to_plane_copies.fetch_add(1, Ordering::Relaxed);
    if prev >= MAX_D24_TO_PLANE_COPIES {
        return;
    }
    let ptr = depth_res as *mut c_void;
    let Some(depth_tex) = ID3D12Resource::from_raw_borrowed(&ptr) else {
        return;
    };
    let (plane_pitch, _, _, _) = super::depth_uav::d24_staging_layout(width, height, r16);
    let total = (plane_pitch as u64).saturating_mul(height.max(1) as u64);
    if total == 0 || total > MAX_DEPTH_COPY_BYTES {
        return;
    }
    let Some(dst_off) = alloc_slot(&session, total, 512) else {
        return;
    };
    let barriers: unsafe extern "system" fn(*mut c_void, u32, *const [u32; 8]) =
        std::mem::transmute(super::real::native_fn(list_raw, 26));
    let copy_tex: unsafe extern "system" fn(
        *mut c_void,
        *const D3D12_TEXTURE_COPY_LOCATION,
        u32,
        u32,
        u32,
        *const D3D12_TEXTURE_COPY_LOCATION,
        *const D3D12_BOX,
    ) = std::mem::transmute(super::real::native_fn(list_raw, 16));
    let tr = |res: usize, s: u32, before: u32, after: u32| {
        [0u32, 0, res as u32, (res as u64 >> 32) as u32, s, before, after, 0]
    };
    let depth_write = D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32;
    let copy_src = D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32;
    let to_src = [tr(depth_res, sub, depth_write, copy_src)];
    barriers(list_raw, 1, to_src.as_ptr());

    let mut dst = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(session.readback.0.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: dst_off,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    Width: width.max(1),
                    Height: height.max(1),
                    Depth: 1,
                    RowPitch: plane_pitch,
                },
            },
        },
    };
    let mut src = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(depth_tex.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
    };
    copy_tex(list_raw, &dst, 0, 0, 0, &src, std::ptr::null());
    std::mem::ManuallyDrop::drop(&mut dst.pResource);
    std::mem::ManuallyDrop::drop(&mut src.pResource);

    let to_dw = [tr(depth_res, sub, copy_src, depth_write)];
    barriers(list_raw, 1, to_dw.as_ptr());
    session.retained_res.lock().unwrap().push(SendResource(depth_tex.clone()));

    let slot = CaptureSlot {
        target: TargetKey::Tex { res: depth_res, subresource: sub },
        readback_off: dst_off,
        copy_bytes: total as u32,
        row_pitch: plane_pitch,
        row_bytes: (width.max(1) as u32).saturating_mul(4),
        rows: height.max(1),
        width: width.max(1),
        height: height.max(1),
        depth: 1,
        tex_kind: None,
        format: DXGI_FORMAT_R24G8_TYPELESS.0 as u32,
        is_float: false,
        is_f16: false,
        registered_uav: false,
    };
    let sample = FollowRootSample {
        stage: "d24_to_plane",
        shader_hash: twin_res as u64,
        origin: SlotOrigin::D24Plane0,
        view: AnyTexView {
            res: depth_res,
            va: 0,
            format: DXGI_FORMAT_R24G8_TYPELESS,
            subresource: sub,
            width: width.max(1),
            height: height.max(1),
            depth: 1,
            is_3d: false,
            is_uav: false,
        },
        state: depth_write,
        is_write: true,
        full_depth: true,
        bpp: 4,
        capture: Ok(slot),
    };
    let event = FollowEvent::D24ToPlane { depth: depth_res, twin: twin_res, sub, width, height, r16 };
    session
        .follow_by_list
        .lock()
        .unwrap()
        .entry(list_raw as usize)
        .or_default()
        .push(FollowListRecord { event, samples: vec![sample] });
}

/// Clear unsubmitted records when a command list is reset.
pub(in crate::hle::d3d12x) fn list_reset(list: usize) {
    if follow_enabled() {
        if let Some(lists) = LIST_TEX_STATES.lock().unwrap().as_mut() {
            lists.remove(&list);
        }
    }
    if !recording() {
        return;
    }
    if let Some(session) = SESSION.lock().unwrap().as_ref() {
        session.by_list.lock().unwrap().remove(&list);
        session.follow_by_list.lock().unwrap().remove(&list);
    }
}

/// Hooked from `ExecuteCommandLists` right after submission: records exact GPU submit order.
pub(in crate::hle::d3d12x) unsafe fn executed(queue: *mut c_void, lists: &[*mut c_void]) {
    if !recording() || queue.is_null() || lists.is_empty() {
        return;
    }
    let Some(session) = SESSION.lock().unwrap().clone() else {
        return;
    };
    session.submits_seen.fetch_add(1, Ordering::Relaxed);
    let mut records = Vec::new();
    {
        let mut by_list = session.by_list.lock().unwrap();
        for &l in lists {
            if let Some(recs) = by_list.remove(&(l as usize)) {
                records.extend(recs);
            }
        }
    }
    let mut follow_records = Vec::new();
    if follow_enabled() {
        let mut fby_list = session.follow_by_list.lock().unwrap();
        for &l in lists {
            if let Some(recs) = fby_list.remove(&(l as usize)) {
                follow_records.extend(recs);
            }
        }
    }
    if records.is_empty() && follow_records.is_empty() {
        return;
    }
    let q_type = if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) {
        session.queues.lock().unwrap().entry(queue as usize).or_insert_with(|| SendQueue(q.clone()));
        q.GetDesc().Type.0
    } else {
        -1
    };
    if !records.is_empty() {
        session.submitted.lock().unwrap().push(SubmittedBatch { queue_type: q_type, records });
    }
    if !follow_records.is_empty() {
        session.follow_submitted.lock().unwrap().push(SubmittedFollowBatch { queue_type: q_type, records: follow_records });
    }
}

/// Hooked once per `PresentX`: checks trigger conditions to arm, or finalizes & dumps an armed frame.
pub(in crate::hle::d3d12x) unsafe fn present(frame: u64) {
    if !enabled() {
        return;
    }
    let state = STATE.load(Ordering::Acquire);
    if state == STATE_DONE {
        return;
    }
    static T0: OnceLock<Instant> = OnceLock::new();
    let t0 = *T0.get_or_init(Instant::now);
    static FIRST_LUMA_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    if state == STATE_WAITING {
        let trigger_reason = match config() {
            Config::AfterLumaPresents(delay) => {
                if super::targets::luma_passed_once() {
                    let first = match FIRST_LUMA_FRAME.compare_exchange(
                        u64::MAX,
                        frame,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => frame,
                        Err(prev) => prev,
                    };
                    if frame.saturating_sub(first) >= delay {
                        Some("luma gate passed + present delay")
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            Config::AfterSeconds(secs) => {
                if consume_trigger_file().is_some() {
                    Some("trigger file probe_tiny_uav.req")
                } else if t0.elapsed() >= Duration::from_secs(secs) {
                    Some("elapsed seconds timer")
                } else {
                    None
                }
            }
            Config::FileOnly => {
                if consume_trigger_file().is_some() {
                    Some("trigger file probe_tiny_uav.req")
                } else {
                    None
                }
            }
            Config::Off => None,
        };
        let Some(reason) = trigger_reason else { return };
        let raw_dev = super::real::device_raw();
        let Some(dev) = ID3D12Device::from_raw_borrowed(&raw_dev) else { return };
        let rb_cap = if follow_enabled() { FOLLOW_READBACK_BYTES } else { READBACK_BYTES };
        let max_caps = if follow_enabled() { FOLLOW_MAX_CAPTURES_PER_FRAME } else { MAX_CAPTURES_PER_FRAME };
        match alloc_readback(dev, rb_cap) {
            Ok(rb) => {
                let session = Arc::new(ActiveSession {
                    armed_frame: frame,
                    trigger_reason: reason,
                    readback: SendResource(rb),
                    readback_cap: rb_cap,
                    max_captures: max_caps,
                    next_off: AtomicU64::new(0),
                    capture_count: AtomicU32::new(0),
                    dispatches_seen: AtomicU64::new(0),
                    draws_seen: AtomicU64::new(0),
                    submits_seen: AtomicU64::new(0),
                    by_list: Mutex::new(HashMap::new()),
                    submitted: Mutex::new(Vec::new()),
                    follow_by_list: Mutex::new(HashMap::new()),
                    follow_submitted: Mutex::new(Vec::new()),
                    root_hits: Mutex::new(HashMap::new()),
                    depth_copies_seen: Mutex::new(HashSet::new()),
                    d24_to_plane_copies: AtomicU32::new(0),
                    queues: Mutex::new(HashMap::new()),
                    retained_res: Mutex::new(Vec::new()),
                });
                *SESSION.lock().unwrap() = Some(session);
                STATE.store(STATE_RECORDING, Ordering::Release);
                let (ntiny, nlut, n3d, nbuf, nall) = {
                    let g = TINY_TEX_BY_SLOT.lock().unwrap();
                    let (mut tiny, mut lut, mut d3) = (0usize, 0usize, 0usize);
                    if let Some(m) = g.as_ref() {
                        for ti in m.values() {
                            match ti.kind {
                                TexKind::Tiny2d => tiny += 1,
                                TexKind::Lut2d => lut += 1,
                                TexKind::Tex3d => d3 += 1,
                            }
                        }
                    }
                    let nb = TINY_BUF_BY_VA.lock().unwrap().as_ref().map_or(0, HashMap::len);
                    let na = ALL_TEX_BY_SLOT.lock().unwrap().as_ref().map_or(0, HashMap::len);
                    (tiny, lut, d3, nb, na)
                };
                let fcfg = follow_config();
                crate::xlog_info!(
                    "D3D12.X: UCL_PROBE_TINY_UAV: armed on present {frame} for {CAPTURE_PRESENTS} presents ({reason}; registered UAVs: {ntiny} tiny2d, {nlut} lut2d, {n3d} tex3d, {nbuf} buf; follow={} [all_tex={nall}, cs={}, vs={}, ps={}, res={}])",
                    fcfg.active,
                    fcfg.cs_roots.len(),
                    fcfg.vs_roots.len(),
                    fcfg.ps_roots.len(),
                    fcfg.res_roots.len(),
                );
            }
            Err(e) => {
                crate::xlog_warn!("D3D12.X: UCL_PROBE_TINY_UAV: failed to allocate readback buffer ({e})");
            }
        }
        return;
    }

    // STATE_RECORDING -> keep recording until `CAPTURE_PRESENTS` presents have elapsed so
    // pipelined lists recorded before present N+1 and submitted before present N+2 are captured.
    let ready_to_finalize = {
        let g = SESSION.lock().unwrap();
        g.as_ref().is_none_or(|s| should_finalize_on_present(s.armed_frame, frame))
    };
    if !ready_to_finalize {
        return;
    }
    let next_state = match config() {
        Config::FileOnly => STATE_WAITING,
        Config::AfterSeconds(_) | Config::AfterLumaPresents(_) | Config::Off => STATE_DONE,
    };
    STATE.store(next_state, Ordering::Release);
    let Some(session) = SESSION.lock().unwrap().take() else {
        return;
    };
    finalize_session(session, frame);
}

unsafe fn wait_all_queues(session: &ActiveSession) -> bool {
    let raw_dev = super::real::device_raw();
    let Some(dev) = ID3D12Device::from_raw_borrowed(&raw_dev) else {
        return false;
    };
    let queues: Vec<ID3D12CommandQueue> = session.queues.lock().unwrap().values().map(|q| q.0.clone()).collect();
    for q in queues {
        let Ok(fence) = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else {
            return false;
        };
        if super::real::native_queue_signal(&q, &fence, 1).is_err() {
            return false;
        }
        if crate::gpu::fence::wait(&fence, 1, dev, None, 5000).is_err() {
            crate::xlog_warn!("D3D12.X: UCL_PROBE_TINY_UAV: GPU wait timed out (5 s); skipping readback map");
            return false;
        }
    }
    true
}

#[derive(Clone, Debug)]
struct EvaluatedCapture {
    submit_idx: usize,
    dispatch_idx: usize,
    queue_type: i32,
    cs_hash: u64,
    mode: DispatchMode,
    groups: [u32; 3],
    target: TargetKey,
    target_desc: String,
    tex_kind: Option<TexKind>,
    is_float: bool,
    registered_uav: bool,
    summary: ValueSummary,
    input_writers: Vec<(TargetKey, Option<u64>)>,
}

fn evaluate_batches(batches: &[SubmittedBatch], read_slot: impl Fn(&CaptureSlot) -> Vec<u8>) -> Vec<EvaluatedCapture> {
    let mut last_writer: HashMap<TargetKey, u64> = HashMap::new();
    let mut out = Vec::new();
    for (submit_idx, batch) in batches.iter().enumerate() {
        for (dispatch_idx, rec) in batch.records.iter().enumerate() {
            let input_writers: Vec<(TargetKey, Option<u64>)> = rec
                .inputs
                .iter()
                .map(|k| (*k, last_writer.get(k).copied()))
                .collect();
            for cap in &rec.captures {
                let raw = read_slot(cap);
                let summary = analyze_bytes(&raw, cap.is_float, cap.is_f16);
                let target_desc = cap.target.describe(cap.format, cap.width, cap.height, cap.depth, cap.tex_kind);
                out.push(EvaluatedCapture {
                    submit_idx,
                    dispatch_idx,
                    queue_type: batch.queue_type,
                    cs_hash: rec.cs_hash,
                    mode: rec.mode,
                    groups: rec.groups,
                    target: cap.target,
                    target_desc,
                    tex_kind: cap.tex_kind,
                    is_float: cap.is_float,
                    registered_uav: cap.registered_uav,
                    summary,
                    input_writers: input_writers.clone(),
                });
                last_writer.insert(cap.target, rec.cs_hash);
            }
        }
    }
    out
}

fn format_floats(vals: &[f32]) -> String {
    let parts: Vec<String> = vals
        .iter()
        .map(|v| {
            if v.is_nan() {
                "NaN".to_string()
            } else if v.is_infinite() {
                if v.is_sign_positive() { "+Inf".to_string() } else { "-Inf".to_string() }
            } else {
                format!("{v:.4e}")
            }
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

fn format_input_writers(writers: &[(TargetKey, Option<u64>)]) -> String {
    if writers.is_empty() {
        return "none".into();
    }
    let parts: Vec<String> = writers
        .iter()
        .take(6)
        .map(|(k, cs)| match cs {
            Some(h) => format!("{k:?}<-cs {h:016x}"),
            None => format!("{k:?}<-prior"),
        })
        .collect();
    parts.join(", ")
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ProducerHop {
    depth: usize,
    res: usize,
    writer_event_idx: Option<usize>,
    writer_label: String,
    inputs: Vec<usize>,
    is_first_zero_candidate: bool,
}

fn event_writes_res(ev: &FollowEvent, res: usize) -> bool {
    match ev {
        FollowEvent::Compute { writes, .. } => writes.contains(&res),
        FollowEvent::Draw { rtvs, dsv, .. } => rtvs.contains(&res) || *dsv == Some(res),
        FollowEvent::D24ToPlane { depth, .. } => *depth == res,
    }
}

fn event_reads(ev: &FollowEvent) -> &[usize] {
    match ev {
        FollowEvent::Compute { reads, .. } | FollowEvent::Draw { reads, .. } => reads,
        FollowEvent::D24ToPlane { .. } => &[],
    }
}

fn event_label(ev: &FollowEvent) -> String {
    match ev {
        FollowEvent::Compute { cs_hash, groups, .. } => format!("cs={cs_hash:016x} groups={groups:?}"),
        FollowEvent::Draw { vs_hash, ps_hash, rtvs, dsv, .. } => {
            format!("draw vs={vs_hash:016x} ps={ps_hash:016x} rtvs={} dsv={}", rtvs.len(), dsv.is_some())
        }
        FollowEvent::D24ToPlane { depth, twin, sub, width, height, r16 } => {
            format!("d24_to_plane depth={depth:#x} twin={twin:#x} sub={sub} ({width}x{height} r16={r16})")
        }
    }
}

/// Pure backward producer chain walk across compute dispatches and graphics draws with cycle guard.
/// Stops walking into inputs already known to be non-zero and flags leaf / boundary writers as
/// `is_first_zero_candidate`.
fn walk_zero_producers(
    events: &[FollowEvent],
    root_res: usize,
    up_to_event: usize,
    max_depth: usize,
    known_nonzero: &HashSet<usize>,
) -> Vec<ProducerHop> {
    let mut hops = Vec::new();
    let mut visited = HashSet::new();
    let mut frontier: Vec<(usize, usize, usize)> = vec![(root_res, up_to_event.min(events.len()), 0)];
    while let Some((res, limit, depth)) = frontier.pop() {
        if depth > max_depth || !visited.insert(res) {
            continue;
        }
        let writer_idx = events[..limit].iter().rposition(|ev| event_writes_res(ev, res));
        let Some(widx) = writer_idx else {
            hops.push(ProducerHop {
                depth,
                res,
                writer_event_idx: None,
                writer_label: "none-in-window".into(),
                inputs: Vec::new(),
                is_first_zero_candidate: true,
            });
            continue;
        };
        let ev = &events[widx];
        let inputs: Vec<usize> = event_reads(ev).iter().copied().filter(|&r| r != res).collect();
        let next_unknown: Vec<usize> = inputs
            .iter()
            .copied()
            .filter(|r| !known_nonzero.contains(r) && !visited.contains(r))
            .take(6)
            .collect();
        let has_earlier_writer = next_unknown
            .iter()
            .any(|&inp| events[..widx].iter().any(|e| event_writes_res(e, inp)));
        let is_first_zero_candidate = next_unknown.is_empty() || !has_earlier_writer;
        hops.push(ProducerHop {
            depth,
            res,
            writer_event_idx: Some(widx),
            writer_label: event_label(ev),
            inputs: inputs.clone(),
            is_first_zero_candidate,
        });
        if depth < max_depth {
            for &inp in next_unknown.iter().rev() {
                frontier.push((inp, widx, depth + 1));
            }
        }
    }
    hops
}

fn describe_res_meta(res: usize) -> String {
    if let Some(m) = ALL_TEX_META.lock().unwrap().as_ref().and_then(|m| m.get(&res).copied()) {
        if m.is_3d {
            format!("{res:#x}(va={:#x} {}x{}x{} dxgi={})", m.va, m.width, m.height, m.depth, m.format)
        } else {
            format!("{res:#x}(va={:#x} {}x{} dxgi={})", m.va, m.width, m.height, m.format)
        }
    } else {
        format!("{res:#x}")
    }
}

struct DepthGridSummary {
    all_zero: bool,
    status: &'static str,
    detail: String,
}

unsafe fn analyze_depth_grid(base: *const u8, cap: &CaptureSlot, bpp: u32) -> DepthGridSummary {
    let w = cap.width.max(1) as usize;
    let h = cap.height.max(1) as usize;
    let pitch = cap.row_pitch as usize;
    let bpp = bpp.max(2) as usize;
    let grid = 16usize;
    let mut nonzero = 0u32;
    let mut exact_zero = 0u32;
    let mut exact_one = 0u32;
    let mut nan_inf = 0u32;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut center_vals = Vec::with_capacity(4);
    let mut center_hex = String::new();
    let decode = |ptr: *const u8| -> (f32, u32, bool) {
        if bpp >= 4 {
            let bits = u32::from_le_bytes(*ptr.cast::<[u8; 4]>());
            if matches!(cap.format, 44 | 45 | 46) {
                let d24 = bits & 0x00FF_FFFF;
                ((d24 as f32) / 16_777_215.0, bits, d24 == 0x00FF_FFFF)
            } else {
                let f = f32::from_bits(bits);
                (f, bits, bits == 0x3F80_0000)
            }
        } else {
            let bits = u16::from_le_bytes(*ptr.cast::<[u8; 2]>());
            ((bits as f32) / 65535.0, bits as u32, bits == 0xFFFF)
        }
    };
    let read_px = |x: usize, y: usize| -> Option<(f32, u32, bool)> {
        let off = y.checked_mul(pitch)?.checked_add(x.checked_mul(bpp)?)?;
        if off + bpp > cap.copy_bytes as usize {
            return None;
        }
        Some(decode(base.add(cap.readback_off as usize + off)))
    };
    let mut total = 0u32;
    let is_d24 = bpp >= 4 && matches!(cap.format, 44 | 45 | 46);
    let mut hist: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    for gy in 0..grid {
        let y = ((gy * h) / grid).min(h - 1);
        for gx in 0..grid {
            let x = ((gx * w) / grid).min(w - 1);
            if let Some((f, bits, is_one)) = read_px(x, y) {
                total += 1;
                let key = if is_d24 { bits & 0x00FF_FFFF } else { bits };
                *hist.entry(key).or_insert(0) += 1;
                if key == 0 {
                    exact_zero += 1;
                } else {
                    nonzero += 1;
                }
                if is_one {
                    exact_one += 1;
                }
                if f.is_nan() || f.is_infinite() {
                    nan_inf += 1;
                } else {
                    min_v = min_v.min(f);
                    max_v = max_v.max(f);
                }
            }
        }
    }
    let distinct = hist.len();
    let mut top: Vec<(u32, u32)> = hist.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    top.truncate(6);
    let top_text = top
        .iter()
        .map(|&(k, cnt)| {
            if is_d24 {
                let u16_approx = ((k as u64 * 65535 + 8_388_607) / 16_777_215) as u32;
                format!("{k:#08x}(~{u16_approx})x{cnt}")
            } else if bpp == 2 {
                format!("{k}x{cnt}")
            } else {
                format!("{:.4e}x{cnt}", f32::from_bits(k))
            }
        })
        .collect::<Vec<_>>()
        .join(",");
    let cx = w / 2;
    let cy = h / 2;
    for dx in 0..4usize {
        if let Some((f, bits, _)) = read_px((cx + dx).min(w - 1), cy) {
            center_vals.push(f);
            use std::fmt::Write;
            let _ = write!(&mut center_hex, "{bits:08x}");
        }
    }
    let all_zero = total > 0 && nonzero == 0;
    let status = if nan_inf > 0 {
        "NaN/Inf"
    } else if all_zero {
        "zero"
    } else if exact_one == total && total > 0 {
        "all-one"
    } else {
        "nonzero"
    };
    let detail = format!(
        "grid({nonzero}/{total} nz, zero={exact_zero}, one={exact_one}, distinct={distinct}, min={min_v:.4e}, max={max_v:.4e}, top=[{top_text}]) center={} hex={center_hex}",
        format_floats(&center_vals)
    );
    DepthGridSummary { all_zero, status, detail }
}

unsafe fn finalize_session(session: Arc<ActiveSession>, end_frame: u64) {
    let batches = std::mem::take(&mut *session.submitted.lock().unwrap());
    let follow_batches = std::mem::take(&mut *session.follow_submitted.lock().unwrap());
    let pending_unsubmitted: usize = session.by_list.lock().unwrap().values().map(Vec::len).sum();
    let pending_follow_unsubmitted: usize = session
        .follow_by_list
        .lock()
        .unwrap()
        .values()
        .flat_map(|recs| recs.iter())
        .flat_map(|r| r.samples.iter())
        .filter(|s| s.capture.is_ok())
        .count();
    let dispatches_seen = session.dispatches_seen.load(Ordering::Relaxed);
    let draws_seen = session.draws_seen.load(Ordering::Relaxed);
    let submits_seen = session.submits_seen.load(Ordering::Relaxed);
    let total_dispatches: usize = batches.iter().map(|b| b.records.len()).sum();
    let total_captures: usize = batches.iter().flat_map(|b| &b.records).map(|r| r.captures.len()).sum();
    let total_follow_events: usize = follow_batches.iter().map(|b| b.records.len()).sum();
    let total_follow_samples: usize = follow_batches.iter().flat_map(|b| &b.records).map(|r| r.samples.len()).sum();
    let total_follow_gpu_copies: usize = follow_batches
        .iter()
        .flat_map(|b| &b.records)
        .flat_map(|r| &r.samples)
        .filter(|s| s.capture.is_ok())
        .count();
    if total_captures == 0 && total_follow_samples == 0 && total_follow_events == 0 {
        retire_session_resources_if_unsubmitted(&session, pending_unsubmitted, pending_follow_unsubmitted);
        crate::xlog_info!(
            "D3D12.X: UCL_PROBE_TINY_UAV: frame {}..{} ({}) finished: {} submits ({} ExecuteCommandLists seen), {} dispatches with tiny refs ({} compute dispatches seen, {} draws seen, {} unsubmitted), 0 GPU captures",
            session.armed_frame,
            end_frame,
            session.trigger_reason,
            batches.len(),
            submits_seen,
            total_dispatches,
            dispatches_seen,
            draws_seen,
            pending_unsubmitted,
        );
        return;
    }
    if (total_captures > 0 || total_follow_gpu_copies > 0) && !wait_all_queues(&session) {
        // GPU may still be reading/writing the readback buffer: leak the session rather than UAF.
        std::mem::forget(session);
        return;
    }
    let mut mapped: *mut c_void = std::ptr::null_mut();
    let need_map = total_captures > 0 || total_follow_gpu_copies > 0;
    if need_map {
        if let Err(e) = session.readback.0.Map(0, None, Some(&mut mapped)) {
            retire_session_resources_if_unsubmitted(&session, pending_unsubmitted, pending_follow_unsubmitted);
            crate::xlog_warn!("D3D12.X: UCL_PROBE_TINY_UAV: Map(readback) failed ({e})");
            return;
        }
    }
    let base = mapped as *const u8;
    let read_capture_bytes = |cap: &CaptureSlot| -> Vec<u8> {
        if cap.rows <= 1 {
            let n = cap.copy_bytes as usize;
            std::slice::from_raw_parts(base.add(cap.readback_off as usize), n).to_vec()
        } else {
            let mut packed = Vec::with_capacity((cap.rows as usize) * (cap.row_bytes as usize));
            for y in 0..cap.rows as usize {
                let row_ptr = base.add(cap.readback_off as usize + y * cap.row_pitch as usize);
                packed.extend_from_slice(std::slice::from_raw_parts(row_ptr, cap.row_bytes as usize));
            }
            packed
        }
    };
    let evaluated = if total_captures > 0 {
        evaluate_batches(&batches, &read_capture_bytes)
    } else {
        Vec::new()
    };

    // Flatten chronological follow event stream and evaluate all follow-root samples while mapped.
    let mut follow_events: Vec<FollowEvent> = Vec::with_capacity(total_follow_events);
    let mut evaluated_roots: Vec<(usize, i32, &FollowRootSample, Option<bool>, String)> = Vec::new();
    let mut known_nonzero_res: HashSet<usize> = HashSet::new();
    for e in &evaluated {
        if !e.summary.all_zero {
            if let TargetKey::Tex { res, .. } = e.target {
                known_nonzero_res.insert(res);
            }
        }
    }
    for fb in &follow_batches {
        for rec in &fb.records {
            let ev_idx = follow_events.len();
            follow_events.push(rec.event.clone());
            for s in &rec.samples {
                let (all_zero_opt, detail) = match &s.capture {
                    Err(why) => (None, format!("skip={why}")),
                    Ok(cap) if s.full_depth => {
                        let dg = analyze_depth_grid(base, cap, s.bpp);
                        if !dg.all_zero {
                            known_nonzero_res.insert(s.view.res);
                        }
                        (Some(dg.all_zero), format!("[{}] {}", dg.status, dg.detail))
                    }
                    Ok(cap) => {
                        let raw = read_capture_bytes(cap);
                        let sum = analyze_bytes(&raw, cap.is_float, cap.is_f16);
                        let status = if sum.has_nan || sum.has_inf {
                            "NaN/Inf"
                        } else if sum.all_zero {
                            "zero"
                        } else {
                            known_nonzero_res.insert(s.view.res);
                            "nonzero"
                        };
                        (
                            Some(sum.all_zero),
                            format!("[{status} float={}] vals={} hex={}", cap.is_float, format_floats(&sum.sample_floats), sum.sample_hex),
                        )
                    }
                };
                evaluated_roots.push((ev_idx, fb.queue_type, s, all_zero_opt, detail));
            }
        }
    }
    if need_map {
        session.readback.0.Unmap(0, None);
    }

    let nan_inf: Vec<&EvaluatedCapture> = evaluated.iter().filter(|e| e.summary.has_nan || e.summary.has_inf).collect();
    let zeros: Vec<&EvaluatedCapture> = evaluated.iter().filter(|e| e.summary.all_zero).collect();
    let lut_3d: Vec<&EvaluatedCapture> = evaluated
        .iter()
        .filter(|e| matches!(e.tex_kind, Some(TexKind::Lut2d | TexKind::Tex3d)))
        .collect();
    crate::xlog_info!(
        "D3D12.X: UCL_PROBE_TINY_UAV: frame {}..{} ({}): {} submits ({} ECL seen), {} dispatches ({} seen, {} unsubmitted), {} captures ({} lut/3d) -> {} float NaN/Inf, {} all-zero, {} nonzero",
        session.armed_frame,
        end_frame,
        session.trigger_reason,
        batches.len(),
        submits_seen,
        total_dispatches,
        dispatches_seen,
        pending_unsubmitted,
        evaluated.len(),
        lut_3d.len(),
        nan_inf.len(),
        zeros.len(),
        evaluated.len().saturating_sub(nan_inf.len() + zeros.len()),
    );

    if let Some(first) = nan_inf.first() {
        crate::xlog_warn!(
            "D3D12.X: UCL_PROBE_TINY_UAV FIRST NaN/Inf: submit=#{} disp=#{} q={} cs={:016x} mode={} groups={:?} {} [uav={}] vals={} hex={} inputs=[{}]",
            first.submit_idx,
            first.dispatch_idx,
            first.queue_type,
            first.cs_hash,
            first.mode.label(),
            first.groups,
            first.target_desc,
            first.registered_uav,
            format_floats(&first.summary.sample_floats),
            first.summary.sample_hex,
            format_input_writers(&first.input_writers),
        );
    }

    let mut seen_bad: BTreeSet<(u64, &'static str)> = BTreeSet::new();
    for e in &nan_inf {
        if seen_bad.insert((e.cs_hash, e.mode.label())) && seen_bad.len() <= 16 {
            crate::xlog_warn!(
                "D3D12.X: UCL_PROBE_TINY_UAV NaN/Inf #{}: submit=#{} disp=#{} cs={:016x} mode={} groups={:?} {} [uav={}] vals={} hex={} inputs=[{}]",
                seen_bad.len(),
                e.submit_idx,
                e.dispatch_idx,
                e.cs_hash,
                e.mode.label(),
                e.groups,
                e.target_desc,
                e.registered_uav,
                format_floats(&e.summary.sample_floats),
                e.summary.sample_hex,
                format_input_writers(&e.input_writers),
            );
        }
    }

    let mut seen_zero: BTreeSet<(u64, &'static str)> = BTreeSet::new();
    for e in &zeros {
        if seen_zero.insert((e.cs_hash, e.mode.label())) && seen_zero.len() <= 16 {
            crate::xlog_info!(
                "D3D12.X: UCL_PROBE_TINY_UAV zero #{}: submit=#{} disp=#{} cs={:016x} mode={} groups={:?} {} [uav={}] inputs=[{}]",
                seen_zero.len(),
                e.submit_idx,
                e.dispatch_idx,
                e.cs_hash,
                e.mode.label(),
                e.groups,
                e.target_desc,
                e.registered_uav,
                format_input_writers(&e.input_writers),
            );
        }
    }

    let mut seen_lut3d: BTreeSet<(u64, TargetKey)> = BTreeSet::new();
    for e in &lut_3d {
        if seen_lut3d.insert((e.cs_hash, e.target)) && seen_lut3d.len() <= 32 {
            let status = if e.summary.has_nan || e.summary.has_inf {
                "NaN/Inf"
            } else if e.summary.all_zero {
                "zero"
            } else {
                "nonzero"
            };
            crate::xlog_info!(
                "D3D12.X: UCL_PROBE_TINY_UAV lut/3d #{}: submit=#{} disp=#{} cs={:016x} mode={} groups={:?} {} [{} float={}] vals={} hex={}",
                seen_lut3d.len(),
                e.submit_idx,
                e.dispatch_idx,
                e.cs_hash,
                e.mode.label(),
                e.groups,
                e.target_desc,
                status,
                e.is_float,
                format_floats(&e.summary.sample_floats),
                e.summary.sample_hex,
            );
        }
    }

    let mut seen_all: BTreeSet<(u64, TargetKey)> = BTreeSet::new();
    for e in &evaluated {
        if seen_all.insert((e.cs_hash, e.target)) && seen_all.len() <= 48 {
            crate::xlog_info!(
                "D3D12.X: UCL_PROBE_TINY_UAV sample #{}: submit=#{} disp=#{} cs={:016x} mode={} groups={:?} {} [uav={} float={}] vals={} hex={}",
                seen_all.len(),
                e.submit_idx,
                e.dispatch_idx,
                e.cs_hash,
                e.mode.label(),
                e.groups,
                e.target_desc,
                e.registered_uav,
                e.is_float,
                format_floats(&e.summary.sample_floats),
                e.summary.sample_hex,
            );
        }
    }

    // Follow-zero root sample dump and multi-hop backward producer chains.
    if follow_enabled() {
        crate::xlog_info!(
            "D3D12.X: UCL_PROBE_FOLLOW: {} follow events ({} dispatches, {} draws seen), {} root samples ({} GPU copies)",
            follow_events.len(),
            dispatches_seen,
            draws_seen,
            evaluated_roots.len(),
            total_follow_gpu_copies,
        );
        let mut chain_targets: Vec<(usize, usize, String)> = Vec::new();
        let mut seen_chain_res: HashSet<usize> = HashSet::new();
        for (idx, (ev_idx, q_type, s, all_zero_opt, detail)) in evaluated_roots.iter().enumerate() {
            let last_writer = follow_events[..*ev_idx]
                .iter()
                .rposition(|ev| event_writes_res(ev, s.view.res))
                .map_or_else(|| "none-in-window".to_string(), |w| format!("ev#{w} {}", event_label(&follow_events[w])));
            crate::xlog_info!(
                "D3D12.X: UCL_PROBE_FOLLOW ROOT #{}: ev#{} q={} {}={:016x} slot={} {} res={:#x} va={:#x} sub={} ({}x{}x{}, dxgi={}, state={:#x}, rw={}) {} | last_writer=[{}]",
                idx + 1,
                ev_idx,
                q_type,
                s.stage,
                s.shader_hash,
                s.origin.label(),
                if s.is_write { "WRITE" } else { "READ" },
                s.view.res,
                s.view.va,
                s.view.subresource,
                s.view.width,
                s.view.height,
                s.view.depth,
                s.view.format.0,
                s.state,
                if s.view.is_uav { "uav" } else { "srv" },
                detail,
                last_writer,
            );
            let want_chain = should_walk_root_chain(s.is_write, *all_zero_opt);
            if want_chain && seen_chain_res.insert(s.view.res) && chain_targets.len() < 16 {
                chain_targets.push((
                    s.view.res,
                    *ev_idx,
                    format!("root {}={:016x} {}", s.stage, s.shader_hash, s.origin.label()),
                ));
            }
        }
        for e in &zeros {
            if let TargetKey::Tex { res, .. } = e.target {
                if seen_chain_res.insert(res) && chain_targets.len() < 24 {
                    chain_targets.push((res, follow_events.len(), format!("tiny/lut zero cs={:016x}", e.cs_hash)));
                }
            }
        }
        for (cidx, (root_res, up_to, reason)) in chain_targets.iter().enumerate() {
            let hops = walk_zero_producers(&follow_events, *root_res, *up_to, MAX_FOLLOW_CHAIN_DEPTH, &known_nonzero_res);
            crate::xlog_info!(
                "D3D12.X: UCL_PROBE_FOLLOW CHAIN #{}: root={} ({reason}, {} hops)",
                cidx + 1,
                describe_res_meta(*root_res),
                hops.len(),
            );
            for hop in &hops {
                let inputs_desc: Vec<String> = hop.inputs.iter().take(6).map(|&r| describe_res_meta(r)).collect();
                let flag = if hop.is_first_zero_candidate { " << FIRST ZERO PRODUCER" } else { "" };
                crate::xlog_info!(
                    "D3D12.X: UCL_PROBE_FOLLOW   hop={} res={} <- ev#{:?} {} inputs=[{}]{}",
                    hop.depth,
                    describe_res_meta(hop.res),
                    hop.writer_event_idx,
                    hop.writer_label,
                    inputs_desc.join(", "),
                    flag,
                );
            }
        }
    }
    retire_session_resources_if_unsubmitted(&session, pending_unsubmitted, pending_follow_unsubmitted);
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-misc")]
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
        assert_eq!(parse_config(Some("240")), Config::AfterSeconds(240));
        assert_eq!(parse_config(Some("luma")), Config::AfterLumaPresents(2));
        assert_eq!(parse_config(Some("luma:5")), Config::AfterLumaPresents(5));
        assert_eq!(parse_config(Some("LUMA:0")), Config::AfterLumaPresents(0));
    }

    #[test]
    fn vsharp_decode_distinguishes_raw_structured_and_cbv() {
        let raw = crate::gpu::desc::buffer_words(0x1_2345_6780, 0, 16, 22);
        let dec = decode_vsharp(&raw).expect("raw buffer V#");
        assert_eq!(dec.va, 0x1_2345_6780);
        assert_eq!(dec.stride, 0);
        assert_eq!(dec.byte_len, 16);
        assert!(!dec.is_cbv);

        let structured = crate::gpu::desc::buffer_words(0x2_0000_1000, 16, 4, 0);
        let dec2 = decode_vsharp(&structured).expect("structured buffer V#");
        assert_eq!(dec2.byte_len, 64);
        assert!(!dec2.is_cbv);

        let cbv = crate::gpu::desc::cbv_words(0x2_0000_2000, 64);
        let dec3 = decode_vsharp(&cbv).expect("CBV V#");
        assert!(dec3.is_cbv);

        let tsharp = crate::gpu::desc::ucl_image_for_view(42, 10, crate::gpu::desc::ImageType::D2, 1, 1, 1, 1);
        assert!(is_tsharp(&tsharp));
        assert!(decode_vsharp(&[tsharp[0], tsharp[1], tsharp[2], tsharp[3]]).is_none());
    }

    #[test]
    fn f16_and_f32_nan_inf_zero_detection() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());
        assert!(f16_to_f32(0x7E00).is_nan());

        let s_nan = analyze_bytes(&f32::NAN.to_le_bytes(), true, false);
        assert!(s_nan.has_nan && !s_nan.has_inf && !s_nan.all_zero);

        let s_inf = analyze_bytes(&f32::INFINITY.to_le_bytes(), true, false);
        assert!(!s_inf.has_nan && s_inf.has_inf && !s_inf.all_zero);

        let s_zero = analyze_bytes(&[0u8; 16], true, false);
        assert!(!s_zero.has_nan && !s_zero.has_inf && s_zero.all_zero);

        let s_f16_nan = analyze_bytes(&0x7E00u16.to_le_bytes(), true, true);
        assert!(s_f16_nan.has_nan);

        // Non-float integer payloads (e.g. 0xFFFF0001 / 0xFFFFFFFF) must never be flagged as NaN/Inf.
        let int_payload = [0x01u8, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
        let s_int = analyze_bytes(&int_payload, false, false);
        assert!(!s_int.has_nan && !s_int.has_inf && !s_int.all_zero);
        assert!(s_int.sample_floats.is_empty());
        assert_eq!(s_int.sample_hex, "0100ffffffffffff");
        assert!(!dxgi_is_float(0)); // DXGI_FORMAT_UNKNOWN (structured)
        assert!(!dxgi_is_float(39)); // DXGI_FORMAT_R32_TYPELESS (raw)
        assert!(!dxgi_is_float(42)); // DXGI_FORMAT_R32_UINT
        assert!(dxgi_is_float(41)); // DXGI_FORMAT_R32_FLOAT
        assert!(dxgi_is_float(10)); // DXGI_FORMAT_R16G16B16A16_FLOAT
        assert!(!gfx10_unregistered_is_float(0, 22)); // raw buffer
        assert!(!gfx10_unregistered_is_float(32, 22)); // structured buffer
        assert!(gfx10_unregistered_is_float(4, 22)); // typed R32_FLOAT
    }

    #[test]
    fn two_present_window_spans_pipelined_record_and_submit() {
        assert!(!should_finalize_on_present(100, 100));
        assert!(!should_finalize_on_present(100, 101));
        assert!(should_finalize_on_present(100, 102));
        assert!(should_finalize_on_present(100, 105));
    }

    #[test]
    fn collect_descriptor_slot_vas_covers_consecutive_table_and_bindless_view_heap() {
        let base = 0x1_0000_0000usize;
        let slots = collect_descriptor_slot_vas(base, &[0x2000], 0x8000, &[42, 7]);
        // Consecutive 0..16 in table 0x2000
        assert!(slots.contains(&(base + 0x2000)));
        assert!(slots.contains(&(base + 0x2000 + 32 * 15)));
        // Indexed in table 0x2000
        assert!(slots.contains(&(base + 0x2000 + 32 * 42)));
        // Bindless SM 6.6 view_heap 0x8000
        assert!(slots.contains(&(base + 0x8000 + 32 * 7)));
        assert!(slots.contains(&(base + 0x8000 + 32 * 42)));
        // No duplicates even when index 7 overlaps consecutive 0..16
        let mut uniq = slots.clone();
        uniq.dedup();
        assert_eq!(slots.len(), uniq.len());
    }

    #[test]
    fn evaluate_batches_attributes_first_nan_and_input_writer_in_submit_order() {
        let hist_key = TargetKey::Buf { va: 0x1000, bytes: 16 };
        let exp_key = TargetKey::Tex { res: 0x2000, subresource: 0 };
        let batches = vec![
            SubmittedBatch {
                queue_type: 2,
                records: vec![DispatchRecord {
                    cs_hash: 0xAAAA,
                    mode: DispatchMode::IndirectWhole,
                    groups: [1, 1, 1],
                    captures: vec![CaptureSlot {
                        target: hist_key,
                        readback_off: 0,
                        copy_bytes: 4,
                        row_pitch: 4,
                        row_bytes: 4,
                        rows: 1,
                        width: 4,
                        height: 1,
                        depth: 1,
                        tex_kind: None,
                        format: 22,
                        is_float: true,
                        is_f16: false,
                        registered_uav: true,
                    }],
                    inputs: vec![],
                }],
            },
            SubmittedBatch {
                queue_type: 0,
                records: vec![DispatchRecord {
                    cs_hash: 0xBBBB,
                    mode: DispatchMode::DirectSplit,
                    groups: [1, 1, 1],
                    captures: vec![CaptureSlot {
                        target: exp_key,
                        readback_off: 16,
                        copy_bytes: 2,
                        row_pitch: 256,
                        row_bytes: 2,
                        rows: 1,
                        width: 1,
                        height: 1,
                        depth: 1,
                        tex_kind: Some(TexKind::Tiny2d),
                        format: 54,
                        is_float: true,
                        is_f16: true,
                        registered_uav: true,
                    }],
                    inputs: vec![hist_key],
                }],
            },
        ];
        let evaluated = evaluate_batches(&batches, |cap| {
            if cap.readback_off == 0 {
                1.0f32.to_le_bytes().to_vec()
            } else {
                0x7E00u16.to_le_bytes().to_vec()
            }
        });
        assert_eq!(evaluated.len(), 2);
        assert!(!evaluated[0].summary.has_nan);
        assert!(evaluated[1].summary.has_nan);
        assert_eq!(evaluated[1].cs_hash, 0xBBBB);
        assert_eq!(evaluated[1].input_writers, vec![(hist_key, Some(0xAAAA))]);
    }

    #[test]
    fn follow_config_parsing_handles_cs_vs_ps_res_and_auto() {
        assert_eq!(parse_follow_config(None), FollowConfig::default());
        assert_eq!(parse_follow_config(Some("0")), FollowConfig::default());
        assert_eq!(parse_follow_config(Some("off")), FollowConfig::default());

        let auto = parse_follow_config(Some("auto"));
        assert!(auto.active && auto.cs_roots.is_empty() && auto.vs_roots.is_empty());

        let parsed = parse_follow_config(Some(
            "cs=1774fe5e7d687e96,cs=0x365f9bba87f60e44,vs=f0c0ace007140c85,ps=deadbeef,res=0x6a1bc5b40",
        ));
        assert!(parsed.active);
        assert_eq!(parsed.cs_roots, vec![0x1774fe5e7d687e96, 0x365f9bba87f60e44]);
        assert_eq!(parsed.vs_roots, vec![0xf0c0ace007140c85]);
        assert_eq!(parsed.ps_roots, vec![0xdeadbeef]);
        assert_eq!(parsed.res_roots, vec![0x6a1bc5b40]);
    }

    #[test]
    fn state_copy_safety_rejects_write_and_direct_only_on_compute_queue() {
        assert!(state_allows_copy(D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE).is_ok());
        assert!(state_allows_copy(D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_STATE_DEPTH_READ).is_ok());
        assert!(state_allows_copy(D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE).is_ok());
        assert!(state_allows_copy(D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS).is_ok());
        assert!(state_allows_copy(D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_STATE_DEPTH_WRITE).is_err());
        assert!(state_allows_copy(D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_STATE_RENDER_TARGET).is_err());

        assert!(state_allows_copy(D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE).is_ok());
        assert!(state_allows_copy(D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS).is_ok());
        assert!(state_allows_copy(D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_RESOURCE_STATE_DEPTH_READ).is_err());
        assert!(state_allows_copy(D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE).is_err());
        assert!(state_allows_copy(D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_RESOURCE_STATE_GENERIC_READ).is_err());
    }

    #[test]
    fn walk_zero_producers_traces_compute_and_draw_chain_with_cycle_guard() {
        // Chain:
        // ev0: Draw (vs=1, ps=2) writes RTV=0x100 (from non-zero input 0x99) -> FIRST ZERO PRODUCER
        // ev1: Compute (cs=0xA) reads 0x100, writes 0x200
        // ev2: Compute (cs=0xB) reads 0x200 & 0x300 (cycle), writes 0x300
        // ev3: Compute (cs=0xC) reads 0x300, writes 0x200 (ping-pong back to 0x200)
        // ev4: Draw (vs=0xF0C0, ps=3) reads 0x200, writes RTV=0x400
        let events = vec![
            FollowEvent::Draw { vs_hash: 1, ps_hash: 2, reads: vec![0x99], rtvs: vec![0x100], dsv: None },
            FollowEvent::Compute { cs_hash: 0xA, groups: [8, 8, 1], reads: vec![0x100], writes: vec![0x200] },
            FollowEvent::Compute { cs_hash: 0xB, groups: [8, 8, 1], reads: vec![0x200, 0x300], writes: vec![0x300] },
            FollowEvent::Compute { cs_hash: 0xC, groups: [8, 8, 1], reads: vec![0x300], writes: vec![0x200] },
            FollowEvent::Draw { vs_hash: 0xF0C0, ps_hash: 3, reads: vec![0x200], rtvs: vec![0x400], dsv: None },
        ];
        let mut known_nz = HashSet::new();
        known_nz.insert(0x99);

        let hops = walk_zero_producers(&events, 0x200, 4, 5, &known_nz);
        assert_eq!(hops.len(), 2, "expected 0x200 -> 0x300 without infinite ping-pong loop: {hops:?}");
        // hop 0: 0x200 written by ev3 (cs=0xC), reading 0x300
        assert_eq!(hops[0].depth, 0);
        assert_eq!(hops[0].res, 0x200);
        assert_eq!(hops[0].writer_event_idx, Some(3));
        assert!(!hops[0].is_first_zero_candidate);
        // hop 1: 0x300 written by ev2 (cs=0xB), reading 0x200 (already visited -> stopped by cycle guard!)
        // Wait: 0x200 is already visited, so ev2 has no unvisited unknown inputs -> flagged as boundary!
        assert_eq!(hops[1].depth, 1);
        assert_eq!(hops[1].res, 0x300);
        assert_eq!(hops[1].writer_event_idx, Some(2));

        // Now test a clean acyclic 3-hop chain ending at Draw ev0 (whose only input 0x99 is known non-zero):
        let acyclic = vec![
            FollowEvent::Draw { vs_hash: 1, ps_hash: 2, reads: vec![0x99], rtvs: vec![0x100], dsv: None },
            FollowEvent::Compute { cs_hash: 0xA, groups: [8, 8, 1], reads: vec![0x100], writes: vec![0x200] },
            FollowEvent::Compute { cs_hash: 0xB, groups: [8, 8, 1], reads: vec![0x200], writes: vec![0x300] },
        ];
        let hops2 = walk_zero_producers(&acyclic, 0x300, 3, 5, &known_nz);
        assert_eq!(hops2.len(), 3);
        assert_eq!(hops2[0].writer_event_idx, Some(2));
        assert!(!hops2[0].is_first_zero_candidate);
        assert_eq!(hops2[1].writer_event_idx, Some(1));
        assert!(!hops2[1].is_first_zero_candidate);
        assert_eq!(hops2[2].res, 0x100);
        assert_eq!(hops2[2].writer_event_idx, Some(0));
        assert!(hops2[2].is_first_zero_candidate, "Draw ev0 reading only known-nonzero 0x99 must be flagged FIRST ZERO PRODUCER");
    }

    #[test]
    fn follow_walk_only_runs_for_confirmed_zero_reads_and_retires_readback_when_unsubmitted() {
        // Skipped / untracked roots (`None`) and confirmed non-zero roots (`Some(false)`) must
        // NEVER trigger a zero-producer walk; only confirmed zero reads (`Some(true)`) do.
        assert!(!should_walk_root_chain(false, None));
        assert!(!should_walk_root_chain(false, Some(false)));
        assert!(should_walk_root_chain(false, Some(true)));
        assert!(!should_walk_root_chain(true, Some(true)));
        assert!(!should_walk_root_chain(true, None));

        // Any unsubmitted tiny or follow copy referencing `session.readback` must keep the
        // readback buffer alive past `finalize_session`.
        assert!(!should_retire_probe_readback(0, 0));
        assert!(should_retire_probe_readback(1, 0));
        assert!(should_retire_probe_readback(0, 1));
        assert!(should_retire_probe_readback(1184, 3));
    }
}

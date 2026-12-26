//! Single-resource relaxed-format-casting aliases (`ID3D12Device10` `Create*Resource2/3`).
//!
//! On the console, a title writes a GPU-owned texture in one format (e.g. `R32_UINT` UAV or
//! `RT|UAV`) and places an SRV alias of another same-BPP format (e.g. `R9G9B9E5_SHAREDEXP` or
//! `R11G11B10_FLOAT`) at the exact same virtual address. On NVIDIA D3D12, creating two separate
//! PC resources over the same tiles/heap scrambles ~99% of pixels because the driver chooses
//! different swizzle/compression layouts for different formats or `ALLOW_UNORDERED_ACCESS` /
//! `ALLOW_RENDER_TARGET` flags.
//!
//! When the adapter reports `D3D12_OPTIONS12::RelaxedFormatCastingSupported`, we create eligible
//! GPU-owned textures via `ID3D12Device10::Create{Reserved,Placed}Resource2` /
//! `CreateCommittedResource3` with a same-BPP castable format list. Subsequent matching same-VA
//! aliases receive a zero-VRAM 4x4 placeholder handle registered in `DEFERRED` with
//! `materialized = Some(primary)` and `is_castable_alias = true`, so `GetDesc` reports the alias
//! format/geometry while every PC view, barrier, copy, and clear operates on the single primary
//! resource with 100% layout identity and zero extra VRAM.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::*;

/// `UCL_CASTABLE_ALIAS=0` disables single-resource castable aliasing (enabled by default).
pub(in crate::hle::d3d12x) fn castable_alias_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("UCL_CASTABLE_ALIAS").map_or(true, |v| v.trim() != "0");
        if !on {
            crate::xlog_info!("D3D12.X: UCL_CASTABLE_ALIAS=0 - single-resource castable aliasing disabled");
        }
        on
    })
}

const CASTABLE_16: &[DXGI_FORMAT] = &[
    DXGI_FORMAT_R16_FLOAT,
    DXGI_FORMAT_R16_UNORM,
    DXGI_FORMAT_R16_UINT,
    DXGI_FORMAT_R16_SNORM,
    DXGI_FORMAT_R16_SINT,
    DXGI_FORMAT_R8G8_UNORM,
    DXGI_FORMAT_R8G8_UINT,
    DXGI_FORMAT_R8G8_SNORM,
    DXGI_FORMAT_R8G8_SINT,
];

const CASTABLE_32: &[DXGI_FORMAT] = &[
    DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R32_SINT,
    DXGI_FORMAT_R32_FLOAT,
    DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
    DXGI_FORMAT_R11G11B10_FLOAT,
    DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    DXGI_FORMAT_R8G8B8A8_UINT,
    DXGI_FORMAT_R8G8B8A8_SNORM,
    DXGI_FORMAT_R8G8B8A8_SINT,
    DXGI_FORMAT_B8G8R8A8_UNORM,
    DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
    DXGI_FORMAT_R16G16_FLOAT,
    DXGI_FORMAT_R16G16_UNORM,
    DXGI_FORMAT_R16G16_UINT,
    DXGI_FORMAT_R16G16_SNORM,
    DXGI_FORMAT_R16G16_SINT,
    DXGI_FORMAT_R10G10B10A2_UNORM,
    DXGI_FORMAT_R10G10B10A2_UINT,
];

const CASTABLE_64: &[DXGI_FORMAT] = &[
    DXGI_FORMAT_R16G16B16A16_FLOAT,
    DXGI_FORMAT_R16G16B16A16_UNORM,
    DXGI_FORMAT_R16G16B16A16_UINT,
    DXGI_FORMAT_R16G16B16A16_SNORM,
    DXGI_FORMAT_R16G16B16A16_SINT,
    DXGI_FORMAT_R32G32_FLOAT,
    DXGI_FORMAT_R32G32_UINT,
    DXGI_FORMAT_R32G32_SINT,
];

const CASTABLE_128: &[DXGI_FORMAT] = &[
    DXGI_FORMAT_R32G32B32A32_FLOAT,
    DXGI_FORMAT_R32G32B32A32_UINT,
    DXGI_FORMAT_R32G32B32A32_SINT,
];

/// Same-BPP non-depth, non-compressed castable format family and byte width for `fmt`.
fn castable_family_for_format(fmt: DXGI_FORMAT) -> Option<(u8, &'static [DXGI_FORMAT])> {
    if CASTABLE_32.contains(&fmt)
        || matches!(
            fmt,
            DXGI_FORMAT_R32_TYPELESS
                | DXGI_FORMAT_R8G8B8A8_TYPELESS
                | DXGI_FORMAT_B8G8R8A8_TYPELESS
                | DXGI_FORMAT_R16G16_TYPELESS
                | DXGI_FORMAT_R10G10B10A2_TYPELESS
        )
    {
        return Some((4, CASTABLE_32));
    }
    if CASTABLE_16.contains(&fmt)
        || matches!(fmt, DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R8G8_TYPELESS)
    {
        return Some((2, CASTABLE_16));
    }
    if CASTABLE_64.contains(&fmt)
        || matches!(fmt, DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R32G32_TYPELESS)
    {
        return Some((8, CASTABLE_64));
    }
    if CASTABLE_128.contains(&fmt) || fmt == DXGI_FORMAT_R32G32B32A32_TYPELESS {
        return Some((16, CASTABLE_128));
    }
    None
}

/// Maximum subresource count (`mips * array_slices`) supported for single-resource castable
/// aliasing. Covers standard mip chains, cubemaps, and texture arrays while bounding per-primary
/// state storage and fitting subresource indices cleanly into the unused upper 16 bits of 64-bit
/// Windows user-mode pointers (`list_sub_key`).
pub(super) const MAX_CASTABLE_SUBRESOURCES: u32 = 256;

fn subresource_shape(desc: &D3D12_RESOURCE_DESC) -> Option<(u16, u16, u32)> {
    let mips = if desc.MipLevels == 0 {
        full_mip_count(desc.Dimension, desc.Width, desc.Height, desc.DepthOrArraySize)
    } else {
        desc.MipLevels
    };
    let array_slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1u16
    } else {
        desc.DepthOrArraySize.max(1)
    };
    let total = (mips as u32).checked_mul(array_slices as u32)?;
    if total == 0 || total > MAX_CASTABLE_SUBRESOURCES {
        return None;
    }
    Some((mips, array_slices, total))
}

/// Castable format list for an eligible single-sample 2D/3D GPU-owned non-depth texture.
pub(in crate::hle::d3d12x) fn castable_formats_for(
    desc: &D3D12_RESOURCE_DESC,
) -> Option<&'static [DXGI_FORMAT]> {
    if !castable_alias_enabled() {
        return None;
    }
    if !matches!(
        desc.Dimension,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D | D3D12_RESOURCE_DIMENSION_TEXTURE3D
    ) {
        return None;
    }
    if desc.SampleDesc.Count > 1 {
        return None;
    }
    let flags = desc.Flags.0 as u32;
    // Exclude depth-stencil and non-GPU-owned textures; require RT or UAV.
    if (flags & (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32)) != 0 {
        return None;
    }
    if (flags & ((D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) as u32)) == 0 {
        return None;
    }
    subresource_shape(desc)?;
    castable_family_for_format(desc.Format).map(|(_, list)| list)
}

/// Map a legacy `D3D12_RESOURCE_STATES` initial state to a `D3D12_BARRIER_LAYOUT` for
/// `ID3D12Device10::Create{Reserved,Placed}Resource2` / `CreateCommittedResource3`.
/// Returns `None` for any state without a clean 1:1 barrier layout so callers fall back to legacy creation.
pub(in crate::hle::d3d12x) fn legacy_state_to_barrier_layout(
    state: u32,
) -> Option<D3D12_BARRIER_LAYOUT> {
    match state {
        0 => Some(D3D12_BARRIER_LAYOUT_COMMON),
        0x4 => Some(D3D12_BARRIER_LAYOUT_RENDER_TARGET),
        0x8 => Some(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS),
        0x40 | 0x80 | 0xC0 => Some(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
        0x400 => Some(D3D12_BARRIER_LAYOUT_COPY_DEST),
        0x800 => Some(D3D12_BARRIER_LAYOUT_COPY_SOURCE),
        0x1000 => Some(D3D12_BARRIER_LAYOUT_RESOLVE_DEST),
        0x2000 => Some(D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE),
        0x8C0 | 0xAC3 => Some(D3D12_BARRIER_LAYOUT_GENERIC_READ),
        _ => None,
    }
}

/// Map a legacy `D3D12_RESOURCE_STATES` initial state to a compute-legal `(pc_state, layout, overridden_to_common)`
/// tuple for `ID3D12Device10::Create{Reserved,Placed}Resource2` / `CreateCommittedResource3`.
/// Any non-compute-legal initial state (e.g. `RENDER_TARGET` or `PIXEL_SHADER_RESOURCE`) is
/// promoted to `COMMON (0)` so the primary starts in a compute-legal state by induction; its first
/// direct-list transition then reconciles cleanly from `COMMON`.
pub(in crate::hle::d3d12x) fn castable_initial_state_and_layout(
    state: u32,
    flags: u32,
) -> Option<(u32, D3D12_BARRIER_LAYOUT, bool)> {
    let layout = legacy_state_to_barrier_layout(state)?;
    if is_strictly_legal(state, flags, false) {
        Some((state, layout, false))
    } else {
        Some((0, D3D12_BARRIER_LAYOUT_COMMON, true))
    }
}
static RELAXED_CASTING_SUPPORT: Mutex<Option<HashMap<(u32, i32), bool>>> = Mutex::new(None);

pub(in crate::hle::d3d12x) unsafe fn relaxed_format_casting_supported(dev: &ID3D12Device) -> bool {
    if !castable_alias_enabled() {
        return false;
    }
    let luid = dev.GetAdapterLuid();
    let key = (luid.LowPart, luid.HighPart);
    if let Some(&cached) = RELAXED_CASTING_SUPPORT
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|m| m.get(&key))
    {
        return cached;
    }
    let mut opt12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    let ok = dev
        .CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS12,
            &mut opt12 as *mut _ as *mut c_void,
            std::mem::size_of_val(&opt12) as u32,
        )
        .is_ok()
        && opt12.RelaxedFormatCastingSupported.as_bool()
        && dev.cast::<ID3D12Device10>().is_ok();
    RELAXED_CASTING_SUPPORT
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(key, ok);
    crate::xlog_info!(
        "D3D12.X: relaxed format casting (OPTIONS12 + ID3D12Device10): {}",
        if ok { "supported (single-resource castable aliasing active)" } else { "unsupported" }
    );
    ok
}

/// Cached per-(LUID, format, dim) SRV format support check for castable alias admission.
static SRV_FORMAT_SUPPORT: Mutex<Option<HashMap<((u32, i32), i32, i32), bool>>> = Mutex::new(None);

unsafe fn format_supports_srv(dev: &ID3D12Device, fmt: DXGI_FORMAT, dim: D3D12_RESOURCE_DIMENSION) -> bool {
    let luid = dev.GetAdapterLuid();
    let key = ((luid.LowPart, luid.HighPart), fmt.0, dim.0);
    if let Some(&cached) = SRV_FORMAT_SUPPORT
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|m| m.get(&key))
    {
        return cached;
    }
    let mut fs = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: fmt, ..Default::default() };
    let supported = if dev
        .CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            &mut fs as *mut _ as *mut c_void,
            std::mem::size_of_val(&fs) as u32,
        )
        .is_ok()
    {
        let dim_bit = match dim {
            D3D12_RESOURCE_DIMENSION_TEXTURE3D => D3D12_FORMAT_SUPPORT1_TEXTURE3D.0,
            _ => D3D12_FORMAT_SUPPORT1_TEXTURE2D.0,
        };
        (fs.Support1.0 & dim_bit) != 0
            && (fs.Support1.0 & (D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0 | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0)) != 0
    } else {
        true
    };
    SRV_FORMAT_SUPPORT
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(key, supported);
    supported
}

/// Strict 1:1 subresource geometry key: aliases must match dimension, extents, mips, array/depth,
/// sample count, and BPP so every subresource index maps 1:1 to the primary.
/// Full mip-chain length when `D3D12_RESOURCE_DESC::MipLevels == 0`.
fn full_mip_count(dim: D3D12_RESOURCE_DIMENSION, w: u64, h: u32, d: u16) -> u16 {
    let max_dim = match dim {
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => w.max(h as u64).max(d as u64),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => w.max(h as u64),
        _ => w,
    }
    .max(1);
    (64 - max_dim.leading_zeros()) as u16
}

fn log_castable_multisub_skipped_once(va: usize, desc: &D3D12_RESOURCE_DESC, mips: u16, array: u16) {
    static SEEN: Mutex<Option<HashSet<(usize, i32, u64, u32, u16, u16, i32)>>> = Mutex::new(None);
    let key = (va, desc.Dimension.0, desc.Width, desc.Height, mips, array, desc.Format.0);
    if SEEN
        .lock()
        .unwrap()
        .get_or_insert_with(HashSet::new)
        .insert(key)
    {
        crate::xlog_info!(
            "D3D12.X: castable alias skipped for texture exceeding {MAX_CASTABLE_SUBRESOURCES} subresources at {va:#x}: dim={} {}x{}x{} mips={mips} array={array} fmt {} flags {:#x}",
            desc.Dimension.0,
            desc.Width,
            desc.Height,
            desc.DepthOrArraySize,
            desc.Format.0,
            desc.Flags.0,
        );
    }
}

/// Exact matching key for a castable primary resource and its same-VA format aliases.
/// Supports both single-subresource and multi-subresource textures (mip chains, cubemaps, arrays)
/// up to [`MAX_CASTABLE_SUBRESOURCES`] subresources so every subresource index maps 1:1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CastablePrimaryKey {
    dev_key: usize,
    va: usize,
    dim: i32,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mips: u16,
    samples: u32,
    bpp: u8,
}

impl CastablePrimaryKey {
    fn from_desc(dev_key: usize, va: usize, desc: &D3D12_RESOURCE_DESC) -> Option<Self> {
        if (desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0 {
            return None;
        }
        let (bpp, _) = castable_family_for_format(desc.Format)?;
        let mips = if desc.MipLevels == 0 {
            full_mip_count(desc.Dimension, desc.Width, desc.Height, desc.DepthOrArraySize)
        } else {
            desc.MipLevels
        };
        let array_slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1u16
        } else {
            desc.DepthOrArraySize.max(1)
        };
        let total = (mips as u32).saturating_mul(array_slices as u32);
        if total == 0 || total > MAX_CASTABLE_SUBRESOURCES {
            log_castable_multisub_skipped_once(va, desc, mips, array_slices);
            return None;
        }
        Some(Self {
            dev_key,
            va,
            dim: desc.Dimension.0,
            width: desc.Width,
            height: desc.Height,
            depth_or_array: desc.DepthOrArraySize,
            mips,
            samples: desc.SampleDesc.Count.max(1),
            bpp,
        })
    }

    fn total_subresources(&self) -> u32 {
        let array_slices = if self.dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 {
            1u32
        } else {
            self.depth_or_array.max(1) as u32
        };
        (self.mips as u32).saturating_mul(array_slices).max(1)
    }
}

/// Whether `desc` on `dev` can register as a single-resource castable primary (used by
/// `vram/placement.rs` so non-castable misaligned textures still fall back to arena sharing).
pub(in crate::hle::d3d12x) unsafe fn castable_primary_eligible(
    dev: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
) -> bool {
    castable_alias_enabled()
        && relaxed_format_casting_supported(dev)
        && castable_formats_for(desc).is_some()
}

/// Metadata for a live castable primary. Holds ONLY the raw pointer (`primary_raw`) with ZERO
/// COM AddRef so unaliased primaries release normally when the title drops its last reference
/// (`res_release` sees `last == true` and removes the entry before destruction). Strong COM
/// references live exclusively on active alias handles (`DeferredEntry::materialized`,
/// `CastableAliasInfo::primary_res`) and recording command lists (`CastableListTransition`).
pub(in crate::hle::d3d12x) struct CastablePrimary {
    pub(in crate::hle::d3d12x) primary_raw: usize,
    key: CastablePrimaryKey,
    pub(in crate::hle::d3d12x) format: DXGI_FORMAT,
    pub(in crate::hle::d3d12x) flags: u32,
    castable_formats: &'static [DXGI_FORMAT],
    pub(in crate::hle::d3d12x) initial_state: u32,
    /// Number of subresources (`mips * array_slices`, `1..=MAX_CASTABLE_SUBRESOURCES`).
    pub(in crate::hle::d3d12x) total_subresources: u32,
    /// Set true once at least one castable alias redirects to this primary.
    pub(in crate::hle::d3d12x) has_alias: AtomicBool,
    /// Monotonically latched into `CASTABLE_TRACKED_COUNT` so primary/alias gate release is symmetric.
    tracked_counted: AtomicBool,
    /// True when creation promoted a non-compute-legal initial state (e.g. `RENDER_TARGET`) to
    /// `COMMON (0)` so the primary starts compute-legal by induction; forces barrier reconciliation
    /// even before the first alias attaches so legacy transitions from the title's state match PC.
    override_initial_common: bool,
    /// Last recorded resource state for subresource 0 (scalar fast path for single-subresource
    /// primaries; mirrors subresource 0 for multi-subresource primaries).
    pub(in crate::hle::d3d12x) record_state: AtomicU32,
    /// Last GPU-submitted resource state for subresource 0 (authoritative at `ExecuteCommandLists`).
    pub(in crate::hle::d3d12x) exec_state: AtomicU32,
    /// Per-subresource last recorded states when `total_subresources > 1` (`None` when `== 1`).
    record_sub_states: Option<Box<[AtomicU32]>>,
    /// Per-subresource last GPU-submitted states when `total_subresources > 1` (`None` when `== 1`).
    exec_sub_states: Option<Box<[AtomicU32]>>,
    generation: u64,
}

impl CastablePrimary {
    #[inline]
    fn is_multi_sub(&self) -> bool {
        self.total_subresources > 1
    }

    #[inline]
    pub(in crate::hle::d3d12x) fn load_record_state(&self, sub: u32) -> u32 {
        match &self.record_sub_states {
            Some(arr) => arr
                .get(sub as usize)
                .map_or(self.initial_state, |a| a.load(Ordering::Acquire)),
            None => self.record_state.load(Ordering::Acquire),
        }
    }

    #[inline]
    pub(in crate::hle::d3d12x) fn store_record_state(&self, sub: u32, state: u32) {
        if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
            self.record_state.store(state, Ordering::Release);
            if let Some(arr) = &self.record_sub_states {
                for a in arr.iter() {
                    a.store(state, Ordering::Release);
                }
            }
        } else {
            if sub == 0 || self.record_sub_states.is_none() {
                self.record_state.store(state, Ordering::Release);
            }
            if let Some(arr) = &self.record_sub_states {
                if let Some(a) = arr.get(sub as usize) {
                    a.store(state, Ordering::Release);
                }
            }
        }
    }

    #[inline]
    pub(in crate::hle::d3d12x) fn load_exec_state(&self, sub: u32) -> u32 {
        match &self.exec_sub_states {
            Some(arr) => arr
                .get(sub as usize)
                .map_or(self.initial_state, |a| a.load(Ordering::Acquire)),
            None => self.exec_state.load(Ordering::Acquire),
        }
    }

    #[inline]
    pub(in crate::hle::d3d12x) fn store_exec_state(&self, sub: u32, state: u32) {
        if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
            self.exec_state.store(state, Ordering::Release);
            if let Some(arr) = &self.exec_sub_states {
                for a in arr.iter() {
                    a.store(state, Ordering::Release);
                }
            }
        } else {
            if sub == 0 || self.exec_sub_states.is_none() {
                self.exec_state.store(state, Ordering::Release);
            }
            if let Some(arr) = &self.exec_sub_states {
                if let Some(a) = arr.get(sub as usize) {
                    a.store(state, Ordering::Release);
                }
            }
        }
    }
}

unsafe impl Send for CastablePrimary {}
unsafe impl Sync for CastablePrimary {}

#[derive(Clone)]
struct CastableAliasInfo {
    primary: Arc<CastablePrimary>,
    primary_res: ID3D12Resource,
    alias_format: DXGI_FORMAT,
}

/// Split-barrier tracking for a castable primary subresource on one recording list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum CastableSplitState {
    Emitted { before: u32, after: u32 },
    /// `ALL_SUBRESOURCES` split `BEGIN_ONLY` was expanded into per-subresource `Emitted` entries
    /// (indexed by `list_sub_key(primary_raw, sub)`) because subresources had heterogeneous states.
    Expanded,
    Skipped,
}

/// Pack `(primary_raw, sub)` into a `usize` key for per-list `list_state` and `pending_splits`.
/// On 64-bit Windows, user-mode pointers occupy at most 47 bits, leaving bits 48..63 clear.
/// Keeping `sub == 0` equal to `primary_raw` preserves exact single-subresource compatibility.
#[inline]
fn list_sub_key(primary_raw: usize, sub: u32) -> usize {
    debug_assert!(sub < MAX_CASTABLE_SUBRESOURCES);
    debug_assert_eq!(primary_raw >> 48, 0);
    primary_raw | ((sub as usize) << 48)
}

/// Dedicated high-bit tag for an `ALL_SUBRESOURCES` split barrier in `pending_splits`, disjoint
/// from individual subresource indices `0..MAX_CASTABLE_SUBRESOURCES`.
const SPLIT_ALL_SUB_TAG: usize = 0xFFFFusize << 48;

#[inline]
fn split_map_key(primary: &CastablePrimary, sub: u32) -> usize {
    if !primary.is_multi_sub() || sub == 0 {
        primary.primary_raw
    } else if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
        primary.primary_raw | SPLIT_ALL_SUB_TAG
    } else {
        list_sub_key(primary.primary_raw, sub)
    }
}

/// Per-subresource `(expected_before, final_after)` summary for a multi-subresource castable
/// primary on a single recording command list.
#[derive(Clone, Debug)]
struct MultiSubListState {
    expected_before: Vec<Option<u32>>,
    final_after: Vec<Option<u32>>,
}

impl MultiSubListState {
    fn new(n: usize) -> Self {
        Self {
            expected_before: vec![None; n],
            final_after: vec![None; n],
        }
    }

    fn record(&mut self, sub: u32, before: u32, after: u32, advance_final: bool) {
        if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
            for i in 0..self.expected_before.len() {
                self.expected_before[i].get_or_insert(before);
                if advance_final {
                    self.final_after[i] = Some(after);
                } else {
                    self.final_after[i].get_or_insert(before);
                }
            }
        } else if let Some(slot) = self.expected_before.get_mut(sub as usize) {
            slot.get_or_insert(before);
            if advance_final {
                self.final_after[sub as usize] = Some(after);
            } else {
                self.final_after[sub as usize].get_or_insert(before);
            }
        }
    }
}

#[derive(Default)]
struct CastableResEntry {
    primary: Option<Arc<CastablePrimary>>,
    alias: Option<CastableAliasInfo>,
}

/// Combined structural castable barrier metadata for a resource pointer (depends only on
/// primary/alias registration and alias attachment, never mutable transition state).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct CastableBarrierInfo {
    /// Canonical primary raw pointer if `res` is a registered alias or primary, else `0`.
    pub(in crate::hle::d3d12x) primary_raw: usize,
    /// True iff `res` is a registered primary without attached aliases or initial override.
    pub(in crate::hle::d3d12x) needs_state_note: bool,
    /// True iff `res` requires per-list barrier target reconciliation.
    pub(in crate::hle::d3d12x) needs_barrier_target: bool,
    /// True iff `res` (or its resolved primary) has `total_subresources > 1`.
    pub(in crate::hle::d3d12x) is_multisub: bool,
}

impl CastableBarrierInfo {
    #[inline]
    pub(in crate::hle::d3d12x) fn canonical_or(self, orig: usize) -> usize {
        if self.primary_raw != 0 { self.primary_raw } else { orig }
    }
}

impl CastableResEntry {
    #[inline]
    fn is_empty(&self) -> bool {
        self.primary.is_none() && self.alias.is_none()
    }

    #[inline]
    fn barrier_info(&self) -> CastableBarrierInfo {
        if let Some(info) = &self.alias {
            let p = &info.primary;
            return CastableBarrierInfo {
                primary_raw: p.primary_raw,
                needs_state_note: false,
                needs_barrier_target: true,
                is_multisub: p.is_multi_sub(),
            };
        }
        if let Some(p) = &self.primary {
            let has_alias = p.has_alias.load(Ordering::Acquire);
            let needs_barrier_target = p.is_multi_sub() || has_alias || p.override_initial_common;
            return CastableBarrierInfo {
                primary_raw: p.primary_raw,
                needs_state_note: !has_alias && !p.override_initial_common,
                needs_barrier_target,
                is_multisub: p.is_multi_sub(),
            };
        }
        CastableBarrierInfo::default()
    }
}

#[derive(Default)]
struct CastableKeyIndex {
    by_key: HashMap<CastablePrimaryKey, Arc<CastablePrimary>>,
    next_gen: u64,
}

impl CastableKeyIndex {
    fn alloc_gen(&mut self) -> u64 {
        if self.next_gen == 0 {
            self.next_gen = 1;
        }
        let g = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        g
    }
}

/// Sharded registry of live castable primaries and aliases indexed by raw resource pointer.
/// Lock order: `CASTABLE_KEYS` -> `CASTABLE_RES` (never lock two `CASTABLE_RES` shards at once).
static CASTABLE_RES: super::super::sharded::Sharded<CastableResEntry> =
    super::super::sharded::Sharded::new();
static CASTABLE_KEYS: Mutex<Option<CastableKeyIndex>> = Mutex::new(None);
/// Per-shard generation bumped strictly under `res`'s `CASTABLE_RES` shard lock on every insert,
/// alias attach, and primary/alias release forget.
static CASTABLE_GEN: [AtomicU64; 64] = [const { AtomicU64::new(1) }; 64];
/// Number of live castable primaries in `CASTABLE_RES`.
static CASTABLE_PRIMARY_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Number of live castable aliases plus tracked primaries requiring castable barrier handling.
static CASTABLE_TRACKED_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Number of live multi-subresource castable primaries plus aliases referencing one.
static CASTABLE_MULTISUB_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Per-device 64 KiB placeholder heap for zero-VRAM alias handles (never touched by the GPU).
static CASTABLE_PLACEHOLDER_HEAPS: Mutex<Option<HashMap<usize, ID3D12Heap>>> = Mutex::new(None);

#[inline]
fn bump_castable_gen(res: usize) -> u64 {
    CASTABLE_GEN[super::super::sharded::part(res, 64)].fetch_add(1, Ordering::AcqRel) + 1
}

/// Current monotonic castable generation for `res`'s shard.
#[inline]
pub(in crate::hle::d3d12x) fn castable_gen(res: usize) -> u64 {
    CASTABLE_GEN[super::super::sharded::part(res, 64)].load(Ordering::Acquire)
}

#[inline]
pub(in crate::hle::d3d12x) fn any_castable_primary() -> bool {
    CASTABLE_PRIMARY_COUNT.load(Ordering::Acquire) > 0
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn any_castable_multisub() -> bool {
    CASTABLE_MULTISUB_COUNT.load(Ordering::Acquire) > 0
}

fn insert_primary_entry(primary: Arc<CastablePrimary>) {
    let raw = primary.primary_raw;
    let new_tracked =
        primary.is_multi_sub() || primary.override_initial_common || primary.has_alias.load(Ordering::Acquire);
    primary.tracked_counted.store(new_tracked, Ordering::Release);
    let new_multi = primary.is_multi_sub();
    let mut prev = None;
    CASTABLE_RES.with(raw, |e| {
        prev = e.primary.replace(primary);
        let old_tracked = prev.as_ref().is_some_and(|p| p.tracked_counted.load(Ordering::Acquire));
        let old_multi = prev.as_ref().is_some_and(|p| p.is_multi_sub());
        if prev.is_none() {
            CASTABLE_PRIMARY_COUNT.fetch_add(1, Ordering::Release);
        }
        match (old_tracked, new_tracked) {
            (false, true) => { CASTABLE_TRACKED_COUNT.fetch_add(1, Ordering::Release); }
            (true, false) => { CASTABLE_TRACKED_COUNT.fetch_sub(1, Ordering::Release); }
            _ => {}
        }
        match (old_multi, new_multi) {
            (false, true) => { CASTABLE_MULTISUB_COUNT.fetch_add(1, Ordering::Release); }
            (true, false) => { CASTABLE_MULTISUB_COUNT.fetch_sub(1, Ordering::Release); }
            _ => {}
        }
        bump_castable_gen(raw);
    });
    drop(prev);
}

fn insert_alias_entry(alias_raw: usize, info: CastableAliasInfo) {
    let new_multi = info.primary.is_multi_sub();
    let mut prev = None;
    CASTABLE_RES.with(alias_raw, |e| {
        prev = e.alias.replace(info);
        if prev.is_none() {
            CASTABLE_TRACKED_COUNT.fetch_add(1, Ordering::Release);
        }
        let old_multi = prev.as_ref().is_some_and(|a| a.primary.is_multi_sub());
        match (old_multi, new_multi) {
            (false, true) => { CASTABLE_MULTISUB_COUNT.fetch_add(1, Ordering::Release); }
            (true, false) => { CASTABLE_MULTISUB_COUNT.fetch_sub(1, Ordering::Release); }
            _ => {}
        }
        bump_castable_gen(alias_raw);
    });
    drop(prev);
}

fn mark_primary_has_alias(primary: &Arc<CastablePrimary>) {
    let raw = primary.primary_raw;
    let updated = CASTABLE_RES.modify_if_present(raw, |e| {
        if e.primary.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, primary)) {
            primary.has_alias.store(true, Ordering::Release);
            if !primary.tracked_counted.swap(true, Ordering::AcqRel) {
                CASTABLE_TRACKED_COUNT.fetch_add(1, Ordering::Release);
            }
            bump_castable_gen(raw);
        }
        false
    });
    if !updated {
        primary.has_alias.store(true, Ordering::Release);
        bump_castable_gen(raw);
    }
}

#[derive(Clone)]
pub(in crate::hle::d3d12x) struct CastableListTransition {
    pub(in crate::hle::d3d12x) primary: Arc<CastablePrimary>,
    pub(in crate::hle::d3d12x) primary_res: ID3D12Resource,
    pub(in crate::hle::d3d12x) sub: u32,
    pub(in crate::hle::d3d12x) expected_before: u32,
    pub(in crate::hle::d3d12x) final_after: u32,
    /// Present iff `primary.total_subresources > 1`. Tracks per-subresource `(expected_before,
    /// final_after)` across any mix of per-subresource and `ALL_SUBRESOURCES` barriers on one list.
    multi: Option<MultiSubListState>,
}

/// Register a newly created `ID3D12Device10` castable GPU-owned primary resource, recording whether
/// its creation state was overridden from a non-compute-legal title state to `COMMON (0)`.
/// Overwrites any stale primary at the same `(dev_key, va, shape, bpp)` key so VA reuse never
/// hands out a superseded primary to subsequent aliases.
pub(in crate::hle::d3d12x) unsafe fn register_castable_primary_with_override(
    dev_key: usize,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    initial_state: u32,
    override_initial_common: bool,
    res: &ID3D12Resource,
    castable_formats: &'static [DXGI_FORMAT],
) {
    let va = canonical_va(va);
    let Some(key) = CastablePrimaryKey::from_desc(dev_key, va, desc) else {
        return;
    };
    let primary_raw = res.as_raw() as usize;
    let total_subresources = key.total_subresources();
    let make_sub_states = || -> Option<Box<[AtomicU32]>> {
        (total_subresources > 1).then(|| {
            (0..total_subresources)
                .map(|_| AtomicU32::new(initial_state))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        })
    };
    let entry = {
        let mut g = CASTABLE_KEYS.lock().unwrap();
        let keys = g.get_or_insert_with(CastableKeyIndex::default);
        let generation = keys.alloc_gen();
        let entry = Arc::new(CastablePrimary {
            primary_raw,
            key,
            format: desc.Format,
            flags: desc.Flags.0 as u32,
            castable_formats,
            initial_state,
            total_subresources,
            has_alias: AtomicBool::new(false),
            tracked_counted: AtomicBool::new(false),
            override_initial_common,
            record_state: AtomicU32::new(initial_state),
            exec_state: AtomicU32::new(initial_state),
            record_sub_states: make_sub_states(),
            exec_sub_states: make_sub_states(),
            generation,
        });
        keys.by_key.insert(key, entry.clone());
        insert_primary_entry(entry.clone());
        entry
    };
    // Reverse-order safety: if an unmaterialized deferred sampled placeholder already exists at
    // this exact VA/shape/BPP with a castable format, bind it directly onto this new primary.
    attach_reverse_deferred_aliases(&entry, res);
}

/// Attach any unmaterialized `DEFERRED` placeholders at `primary`'s exact VA/shape/BPP directly
/// onto `primary` as castable aliases so reverse-order creation (sampled before GPU target) also
/// takes the single-resource path with zero layout mismatch.
unsafe fn attach_reverse_deferred_aliases(primary: &Arc<CastablePrimary>, primary_res: &ID3D12Resource) {
    if !any_deferred() {
        return;
    }
    let candidates: Vec<(usize, DXGI_FORMAT)> = {
        let d = lock_deferred();
        match d.as_ref() {
            Some(m) => m
                .iter()
                .filter_map(|(&placeholder_raw, e)| {
                    if e.is_castable_alias || e.materialized.is_some() {
                        return None;
                    }
                    let k = CastablePrimaryKey::from_desc(e.dev_key, e.va, &e.desc)?;
                    if k != primary.key || !primary.castable_formats.contains(&e.desc.Format) {
                        return None;
                    }
                    if (e.desc.Flags.0 as u32 & primary.flags) != (e.desc.Flags.0 as u32) {
                        return None;
                    }
                    Some((placeholder_raw, e.desc.Format))
                })
                .collect(),
            None => Vec::new(),
        }
    };
    if candidates.is_empty() {
        return;
    }
    let mut attached = Vec::new();
    {
        let _write = within(Part::OtherWait, lock_tracked_srv_write);
        {
            let mut d = lock_deferred();
            if let Some(m) = d.as_mut() {
                for (placeholder_raw, alias_fmt) in candidates {
                    let Some(entry) = m.get_mut(&placeholder_raw) else { continue };
                    if entry.is_castable_alias || entry.materialized.is_some() {
                        continue;
                    }
                    // Undo the unmaterialized deferred counter before converting to a castable alias.
                    if entry.prefer_small_tex {
                        DEFERRED_SMALL_TEX_STATS[0].fetch_sub(1, Ordering::Relaxed);
                        DEFERRED_SMALL_TEX_STATS[1].fetch_sub(entry.deferred_bytes, Ordering::Relaxed);
                    } else if entry.prefer_committed {
                        DEFERRED_SMALL_STATS[0].fetch_sub(1, Ordering::Relaxed);
                        DEFERRED_SMALL_STATS[5].fetch_sub(entry.deferred_bytes, Ordering::Relaxed);
                    } else {
                        DEFERRED_STATS[0].fetch_sub(1, Ordering::Relaxed);
                    }
                    record_texel_remove(&entry.texels);
                    entry.texels = None;
                    entry.prefer_committed = false;
                    entry.prefer_small_tex = false;
                    entry.materialized = Some(primary_res.clone());
                    entry.materialized_reserved = false;
                    entry.is_castable_alias = true;
                    entry.whole_upload_due = false;
                    attached.push((placeholder_raw, alias_fmt, entry.desc, false));
                }
            }
        }
        // Check `TRACKED_SRVS` after dropping `DEFERRED` to preserve `DEFERRED`'s leaf-lock rule.
        if !attached.is_empty() {
            let tracked = TRACKED_SRVS.lock().unwrap();
            if let Some(t) = tracked.as_ref() {
                for (placeholder_raw, _, _, has_srvs) in &mut attached {
                    *has_srvs = t.by_slot.values().any(|s| s.resource == *placeholder_raw);
                }
            }
        }
    }
    if attached.is_empty() {
        return;
    }
    for &(placeholder_raw, alias_format, _, _) in &attached {
        insert_alias_entry(
            placeholder_raw,
            CastableAliasInfo {
                primary: primary.clone(),
                primary_res: primary_res.clone(),
                alias_format,
            },
        );
    }
    mark_primary_has_alias(primary);
    for (placeholder_raw, alias_fmt, desc, has_srvs) in attached {
        // Remove the placeholder from `PLACED_TEXTURES` and `placements` so it cannot supersede
        // `primary` on shared pages.
        PLACED_TEXTURES.remove(placeholder_raw);
        super::super::placements::released(placeholder_raw);
        super::super::placements::gone(placeholder_raw);
        if has_srvs {
            PENDING_DEFERRED_REWRITES
                .lock()
                .unwrap()
                .get_or_insert_with(HashMap::new)
                .entry(placeholder_raw)
                .or_insert_with(std::time::Instant::now);
            PENDING_DEFERRED_REWRITES_ANY.store(true, Ordering::Release);
        }
        log_castable_alias_once(
            primary.key.va,
            primary.format,
            alias_fmt,
            &desc,
            primary.primary_raw,
            placeholder_raw,
            "reverse-deferred",
        );
    }
}

/// Forget a released primary from `CASTABLE_RES`/`CASTABLE_KEYS` (generation-safe: never evicts
/// a newer primary created later at the same VA) and bump `CASTABLE_GEN` strictly before native
/// `Release` frees `primary_raw`. Any live aliases keep their own strong `ID3D12Resource` clone.
pub(in crate::hle::d3d12x) fn forget_castable_primary(primary_raw: usize) {
    if primary_raw == 0
        || !any_castable_primary()
        || !CASTABLE_RES.read(primary_raw, |e| e.primary.is_some()).unwrap_or(false)
    {
        return;
    }
    let removed = {
        let mut keys_guard = CASTABLE_KEYS.lock().unwrap();
        let entry = CASTABLE_RES
            .update_if_present(primary_raw, |e| {
                let took = e.primary.take();
                if let Some(ref p) = took {
                    CASTABLE_PRIMARY_COUNT.fetch_sub(1, Ordering::Release);
                    if p.tracked_counted.load(Ordering::Acquire) {
                        CASTABLE_TRACKED_COUNT.fetch_sub(1, Ordering::Release);
                    }
                    if p.is_multi_sub() {
                        CASTABLE_MULTISUB_COUNT.fetch_sub(1, Ordering::Release);
                    }
                    bump_castable_gen(primary_raw);
                }
                (took, e.is_empty())
            })
            .flatten();
        if let (Some(ref entry), Some(keys)) = (&entry, keys_guard.as_mut()) {
            if keys
                .by_key
                .get(&entry.key)
                .is_some_and(|cur| cur.generation == entry.generation)
            {
                keys.by_key.remove(&entry.key);
            }
        }
        entry
    };
    drop(removed);
}

pub(super) fn forget_castable_alias(alias_raw: usize) {
    if alias_raw == 0 || !any_castable_alias() {
        return;
    }
    let removed = CASTABLE_RES
        .update_if_present(alias_raw, |e| {
            let took = e.alias.take();
            if let Some(ref a) = took {
                CASTABLE_TRACKED_COUNT.fetch_sub(1, Ordering::Release);
                if a.primary.is_multi_sub() {
                    CASTABLE_MULTISUB_COUNT.fetch_sub(1, Ordering::Release);
                }
                bump_castable_gen(alias_raw);
            }
            (took, e.is_empty())
        })
        .flatten();
    drop(removed);
}

unsafe fn castable_placeholder_heap(dev: &ID3D12Device, dev_key: usize) -> Option<ID3D12Heap> {
    if let Some(h) = CASTABLE_PLACEHOLDER_HEAPS
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|m| m.get(&dev_key).cloned())
    {
        return Some(h);
    }
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: PAGE as u64,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: PAGE as u64,
        Flags: D3D12_HEAP_FLAG_NONE,
    };
    let mut created: Option<ID3D12Heap> = None;
    let ok = super::super::title_textures::own_work(|| dev.CreateHeap(&desc, &mut created)).is_ok();
    let heap = ok.then_some(created).flatten()?;
    let mut g = CASTABLE_PLACEHOLDER_HEAPS.lock().unwrap();
    let winner = g
        .get_or_insert_with(HashMap::new)
        .entry(dev_key)
        .or_insert(heap)
        .clone();
    Some(winner)
}

/// Live `(bytes, count)` of the device-lifetime castable-alias placeholder heap on `device`.
pub(in crate::hle::d3d12x) fn placeholder_heap_stats_for(device: usize) -> (u64, u64) {
    if device == 0 {
        return (0, 0);
    }
    let present = CASTABLE_PLACEHOLDER_HEAPS
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|m| m.contains_key(&device));
    if present { (PAGE as u64, 1) } else { (0, 0) }
}

fn log_castable_alias_once(
    va: usize,
    primary_fmt: DXGI_FORMAT,
    alias_fmt: DXGI_FORMAT,
    desc: &D3D12_RESOURCE_DESC,
    primary_raw: usize,
    alias_raw: usize,
    kind: &str,
) {
    static SEEN: Mutex<Option<HashSet<(usize, i32, i32, i32, u64, u32, u16)>>> = Mutex::new(None);
    let key = (
        va,
        primary_fmt.0,
        alias_fmt.0,
        desc.Dimension.0,
        desc.Width,
        desc.Height,
        desc.DepthOrArraySize,
    );
    let is_new = SEEN
        .lock()
        .unwrap()
        .get_or_insert_with(HashSet::new)
        .insert(key);
    if is_new {
        crate::xlog_info!(
            "D3D12.X: castable alias ({kind}) at {va:#x}: dim={} {}x{}x{} mips={} fmt {} -> {} flags {:#x} (single primary {primary_raw:#x}, alias {alias_raw:#x})",
            desc.Dimension.0,
            desc.Width,
            desc.Height,
            desc.DepthOrArraySize,
            desc.MipLevels,
            primary_fmt.0,
            alias_fmt.0,
            desc.Flags.0,
        );
    }
}

/// Try to place `desc` at `va` as a zero-VRAM single-resource castable alias over an already-live
/// castable GPU-owned primary at the exact same canonical VA, shape, mips, array/depth, samples,
/// and BPP. Returns `Some(S_OK)` with an adopted placeholder handle in `*ppv` on hit.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn place_as_castable_alias(
    this: *mut c_void,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
    riid: *const windows_sys::core::GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    if !any_castable_primary() {
        return None;
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    let dev_key = dev.as_raw() as usize;
    let va = canonical_va(va);
    let key = CastablePrimaryKey::from_desc(dev_key, va, desc)?;
    let (primary, primary_res) = {
        let g = CASTABLE_KEYS.lock().unwrap();
        let p = g.as_ref()?.by_key.get(&key)?.clone();
        // Acquire a strong COM reference while `CASTABLE_KEYS` guarantees `p.primary_raw` has not
        // yet passed `forget_castable_primary` in `res_release`.
        let raw = p.primary_raw as *mut c_void;
        let res = ID3D12Resource::from_raw_borrowed(&raw)?.clone();
        (p, res)
    };
    let alias_flags = desc.Flags.0 as u32;
    // The primary must support every usage flag requested by the alias (e.g. RT/UAV subset).
    if (alias_flags & primary.flags) != alias_flags {
        return None;
    }
    // Same-format GPU-owned creation at an existing primary's VA must create a fresh primary
    // (new generation in `by_key`), never collapse onto an earlier primary that may only still
    // be alive because a previous alias retains a COM reference to it.
    if gpu_owned(alias_flags) && desc.Format == primary.format {
        return None;
    }
    if !primary.castable_formats.contains(&desc.Format) {
        return None;
    }
    if !format_supports_srv(dev, desc.Format, desc.Dimension) {
        return None;
    }
    let placeholder_heap = castable_placeholder_heap(dev, dev_key)?;
    let dummy_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    const PLACEHOLDER_STATE: usize =
        (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) as usize;
    let hr = within(Part::Driver, || {
        super::super::real::dev_create_placed_resource(
            this,
            placeholder_heap.as_raw() as usize,
            0,
            &dummy_desc as *const _ as usize,
            PLACEHOLDER_STATE,
            0,
            riid,
            ppv,
        )
    });
    if hr < 0 || (*ppv).is_null() {
        return None;
    }
    let placeholder_raw = *ppv as usize;
    insert_alias_entry(
        placeholder_raw,
        CastableAliasInfo {
            primary: primary.clone(),
            primary_res: primary_res.clone(),
            alias_format: desc.Format,
        },
    );
    mark_primary_has_alias(&primary);
    let mut alias_desc = *desc;
    if alias_desc.MipLevels == 0 {
        alias_desc.MipLevels = key.mips;
    }
    lock_deferred()
        .get_or_insert_with(HashMap::new)
        .insert(
            placeholder_raw,
            DeferredEntry {
                dev_key,
                va,
                desc: alias_desc,
                initial_state: state,
                console_bytes: None,
                placeholder_array: 1,
                prefer_committed: false,
                prefer_small_tex: false,
                is_castable_alias: true,
                ever_materialized: false,
                ended_saved_bytes: 0,
                oom_retry_after: None,
                deferred_bytes: 0,
                committed_bytes: 0,
                materialized: Some(primary_res),
                materialized_reserved: false,
                materialized_l0: false,
                texels: None,
                touch_mask: 0,
                min_srv_mip: None,
                whole_upload_due: false,
                fallback_reason: None,
                fallback_uploaded: false,
                fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
            },
        );
    DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);
    log_castable_alias_once(
        va,
        primary.format,
        desc.Format,
        desc,
        primary.primary_raw,
        placeholder_raw,
        "forward",
    );
    Some(hr)
}

#[inline]
pub(in crate::hle::d3d12x) fn any_castable_alias() -> bool {
    CASTABLE_TRACKED_COUNT.load(Ordering::Acquire) > 0
}

/// Non-blocking check whether `resource` is an un-canonicalized castable alias handle (`e.alias`).
/// A canonical `CastablePrimary` shares ONE single PC `ID3D12Resource` with all of its castable
/// aliases, so `has_alias == true` on the primary does not create a second PC resource; callers
/// must still verify backing exclusivity on `resource` separately. Returns `None` on lock
/// contention so callers conservatively fail closed to global sync.
pub(super) fn try_is_castable_alias(resource: usize) -> Option<bool> {
    if resource == 0 || !any_castable_alias() {
        return Some(false);
    }
    let hit = CASTABLE_RES.try_read(resource, |e| e.alias.is_some())?;
    Some(hit.unwrap_or(false))
}

#[cfg(test)]
pub(super) fn is_castable_primary_registered(primary_raw: usize) -> bool {
    CASTABLE_RES
        .read(primary_raw, |e| e.primary.is_some())
        .unwrap_or(false)
}

/// Alias view format for NULL / `DXGI_FORMAT_UNKNOWN` SRV/RTV descriptors on a castable alias.
pub(in crate::hle::d3d12x) fn castable_alias_format(resource: usize) -> Option<u32> {
    if resource == 0 || !any_castable_alias() {
        return None;
    }
    CASTABLE_RES
        .read(resource, |e| e.alias.as_ref().map(|info| info.alias_format.0 as u32))
        .flatten()
}

/// Primary resource format behind a castable alias (for rewriting `CopyTextureRegion` footprints).
pub(in crate::hle::d3d12x) fn castable_alias_primary_format(resource: usize) -> Option<DXGI_FORMAT> {
    if resource == 0 || !any_castable_alias() {
        return None;
    }
    CASTABLE_RES
        .read(resource, |e| e.alias.as_ref().map(|info| info.primary.format))
        .flatten()
}

/// Combined structural castable barrier lookup (`primary_raw`, `needs_state_note`,
/// `needs_barrier_target`, `is_multisub`) together with its exact in-shard `CASTABLE_GEN` token.
pub(in crate::hle::d3d12x) fn castable_barrier_info_and_gen(
    resource: usize,
) -> (CastableBarrierInfo, u64) {
    if resource == 0 || !any_castable_primary() {
        return (CastableBarrierInfo::default(), castable_gen(resource));
    }
    CASTABLE_RES.read_opt(resource, |opt| {
        let info = opt.map_or_else(CastableBarrierInfo::default, CastableResEntry::barrier_info);
        (info, castable_gen(resource))
    })
}

/// Combined castable barrier metadata for `resource` in a single shard lookup.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(in crate::hle::d3d12x) fn castable_barrier_info(resource: usize) -> CastableBarrierInfo {
    castable_barrier_info_and_gen(resource).0
}

/// Resolve a castable alias handle to its primary's raw pointer, or return `resource` unchanged.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(in crate::hle::d3d12x) fn castable_primary_raw_or_self(resource: usize) -> usize {
    if resource == 0 || !any_castable_alias() {
        return resource;
    }
    CASTABLE_RES
        .read(resource, |e| e.alias.as_ref().map(|info| info.primary.primary_raw))
        .flatten()
        .unwrap_or(resource)
}

/// True iff `resource` is a multi-subresource castable alias OR any registered multi-subresource
/// castable primary (`total_subresources > 1`, even before the first alias attaches).
/// Accepts either the alias handle or the resolved primary pointer (`castable_primary_raw_or_self`)
/// so `barrier_groups` always bypasses scalar per-plane `LAST` collapsing on multi-subresource
/// castable primaries.
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::hle::d3d12x) fn is_multisub_castable_alias(resource: usize) -> bool {
    if resource == 0 || !any_castable_multisub() {
        return false;
    }
    CASTABLE_RES
        .read(resource, |e| {
            e.alias
                .as_ref()
                .map_or_else(
                    || e.primary.as_ref().is_some_and(|p| p.is_multi_sub()),
                    |info| info.primary.is_multi_sub(),
                )
        })
        .unwrap_or(false)
}

/// True iff `resource` is any castable alias OR tracked castable primary (multi-subresource,
/// attached alias, or initial-state override).
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::hle::d3d12x) fn is_castable_alias_or_primary(resource: usize) -> bool {
    if resource == 0 || !any_castable_alias() {
        return false;
    }
    CASTABLE_RES
        .read(resource, |e| {
            e.alias.is_some()
                || e.primary.as_ref().is_some_and(|p| {
                    p.is_multi_sub()
                        || p.has_alias.load(Ordering::Acquire)
                        || p.override_initial_common
                })
        })
        .unwrap_or(false)
}

/// Current recorded subresource-0 state of a registered castable primary (used by
/// `barrier_groups` when the first `#146` barrier on the resource starts from `UNDEFINED`).
/// Reads live `load_record_state(0)` (initialized to `initial_state` and kept up to date across
/// legacy transitions) so `#146` never sees a stale creation-time `initial_state` after legacy
/// `#26` transitions.
pub(in crate::hle::d3d12x) fn castable_primary_initial_state(resource: usize) -> Option<u32> {
    if resource == 0 || !any_castable_primary() {
        return None;
    }
    CASTABLE_RES
        .read(resource, |e| {
            if let Some(info) = &e.alias {
                return Some(info.primary.load_record_state(0));
            }
            e.primary.as_ref().map(|p| p.load_record_state(0))
        })
        .flatten()
}

/// Look up whether `resource` is a castable alias OR a tracked primary (multi-subresource,
/// aliased, or promoted to `COMMON` at creation).
/// Returns `Some((primary, primary_res, is_alias))` when barrier reconciliation is required.
pub(in crate::hle::d3d12x) unsafe fn castable_barrier_target(
    resource: usize,
) -> Option<(Arc<CastablePrimary>, ID3D12Resource, bool)> {
    if resource == 0 || !any_castable_alias() {
        return None;
    }
    CASTABLE_RES
        .read(resource, |e| {
            if let Some(info) = &e.alias {
                return Some((info.primary.clone(), info.primary_res.clone(), true));
            }
            let p = e
                .primary
                .as_ref()
                .filter(|p| {
                    p.is_multi_sub()
                        || p.has_alias.load(Ordering::Acquire)
                        || p.override_initial_common
                })?
                .clone();
            let raw = p.primary_raw as *mut c_void;
            let res = ID3D12Resource::from_raw_borrowed(&raw)?.clone();
            Some((p, res, false))
        })
        .flatten()
}

/// Result of reconciling a transition barrier for a castable alias / aliased primary.
pub(in crate::hle::d3d12x) enum CastableBarrierAction {
    /// Not a castable alias or aliased primary: leave barrier unchanged.
    #[cfg_attr(not(test), allow(dead_code))]
    Unchanged,
    /// Transition is a no-op (`before == after`); drop transition barrier (check `need_uav_flush`).
    Skip { need_uav_flush: bool },
    /// Emit rewritten transition on `primary_raw` (`before -> after`); check `need_uav_flush`.
    Emit { primary_raw: usize, before: u32, after: u32, need_uav_flush: bool },
}

/// Expanded transition reconciliation result supporting per-subresource expansion when a
/// multi-subresource `ALL_SUBRESOURCES` barrier encounters heterogeneous subresource states.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum CastableBarrierExpandedAction {
    /// Not a castable alias or aliased primary: leave barrier unchanged.
    #[cfg_attr(not(test), allow(dead_code))]
    Unchanged,
    /// Transition is a no-op (`before == after` on every targeted subresource); drop transition
    /// barrier (check `need_uav_flush`).
    Skip { need_uav_flush: bool },
    /// Emit a single rewritten transition on `primary_raw` (`before -> after`, preserving original
    /// `Subresource`); check `need_uav_flush`.
    Emit { primary_raw: usize, before: u32, after: u32, need_uav_flush: bool },
    /// Emit exact per-subresource transitions `(sub, before, after)` on `primary_raw` when an
    /// `ALL_SUBRESOURCES` barrier sees heterogeneous per-subresource states; check `need_uav_flush`.
    EmitMany { primary_raw: usize, transitions: Vec<(u32, u32, u32)>, need_uav_flush: bool },
}

const UNORDERED_ACCESS: u32 = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
const SPLIT_BEGIN_ONLY: u32 = D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY.0 as u32;
const SPLIT_END_ONLY: u32 = D3D12_RESOURCE_BARRIER_FLAG_END_ONLY.0 as u32;

/// True iff `state` is valid as-is (without stripping bits) on a command list of kind `direct`
/// for a texture with resource flags `flags`.
#[inline]
fn is_strictly_legal(state: u32, flags: u32, direct: bool) -> bool {
    super::super::barrier_groups::legal(state, flags, direct) == Some(state)
}

fn note_nonlegal_record_state(cur: u32, primary_raw: usize, direct: bool, ctx: &str) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        crate::xlog_warn!(
            "D3D12.X: castable alias {ctx}: non-legal record_state {cur:#x} on {} list for primary {primary_raw:#x} ({n} so far)",
            if direct { "direct" } else { "compute/copy" },
        );
    }
}

fn log_compute_induction_violation(actual: u32, expected: u32, primary_raw: usize, sub: u32) {
    static VIOL: AtomicU64 = AtomicU64::new(0);
    let n = VIOL.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        crate::xlog_error!(
            "D3D12.X: castable alias induction violation on compute submit: exec_state={actual:#x}, expected_before={expected:#x} for primary {primary_raw:#x} sub={sub:#x} ({n} so far)",
        );
    }
}

fn record_list_transition(
    list_transitions: &mut Vec<CastableListTransition>,
    primary: Arc<CastablePrimary>,
    primary_res: ID3D12Resource,
    sub: u32,
    before: u32,
    after: u32,
    advance_final: bool,
) {
    let primary_raw = primary.primary_raw;
    if !primary.is_multi_sub() {
        if let Some(existing) = list_transitions
            .iter_mut()
            .find(|t| t.primary.primary_raw == primary_raw)
        {
            if advance_final {
                existing.final_after = after;
            }
        } else {
            list_transitions.push(CastableListTransition {
                primary,
                primary_res,
                sub,
                expected_before: before,
                final_after: if advance_final { after } else { before },
                multi: None,
            });
        }
        return;
    }
    if let Some(existing) = list_transitions
        .iter_mut()
        .find(|t| t.primary.primary_raw == primary_raw)
    {
        if let Some(m) = existing.multi.as_mut() {
            m.record(sub, before, after, advance_final);
        }
        if advance_final && (sub == 0 || sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) {
            existing.final_after = after;
        }
    } else {
        let mut m = MultiSubListState::new(primary.total_subresources as usize);
        m.record(sub, before, after, advance_final);
        list_transitions.push(CastableListTransition {
            primary,
            primary_res,
            sub,
            expected_before: before,
            final_after: if advance_final { after } else { before },
            multi: Some(m),
        });
    }
}

/// Transition any aliased castable primary subresources left in a non-compute-legal state (e.g.
/// `RENDER_TARGET`, `DEPTH_*`, or `PIXEL_SHADER_RESOURCE`) on a DIRECT command list back to
/// `COMMON (0)` before `Close()`, updating `list_state`, `list_transitions`, `primary.record_state`,
/// and `barrier_groups::LAST`. Coalesces into `ALL_SUBRESOURCES` when every subresource shares the
/// same non-compute-legal state, or emits per-subresource barriers when split. Subsequent COMPUTE
/// (`type 2`) lists then always observe strictly compute-legal states without risking
/// `Close -> E_INVALIDARG` or skipped decompression.
pub(in crate::hle::d3d12x) unsafe fn finalize_castable_direct_close(
    list_state: &mut HashMap<usize, u32>,
    pending_splits: &HashMap<usize, CastableSplitState>,
    list_transitions: &mut [CastableListTransition],
) -> Vec<(ID3D12Resource, u32, u32)> {
    let mut out = Vec::new();
    for tr in list_transitions.iter_mut() {
        let primary_raw = tr.primary.primary_raw;
        if !tr.primary.is_multi_sub() {
            if matches!(
                pending_splits.get(&primary_raw),
                Some(CastableSplitState::Emitted { .. })
            ) {
                continue;
            }
            let st = list_state.get(&primary_raw).copied().unwrap_or(tr.final_after);
            if st == 0 || is_strictly_legal(st, tr.primary.flags, false) {
                continue;
            }
            list_state.insert(primary_raw, 0);
            tr.final_after = 0;
            tr.primary.store_record_state(0, 0);
            super::super::barrier_groups::note_legacy_state(primary_raw, tr.sub, 0);
            out.push((tr.primary_res.clone(), tr.sub, st));
            continue;
        }
        if matches!(
            pending_splits.get(&split_map_key(&tr.primary, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)),
            Some(CastableSplitState::Emitted { .. })
        ) {
            continue;
        }
        let Some(multi) = tr.multi.as_mut() else {
            continue;
        };
        let n = tr.primary.total_subresources;
        let mut to_close: Vec<(u32, u32)> = Vec::new();
        for i in 0..n {
            let Some(tracked_final) = multi.final_after[i as usize] else {
                continue;
            };
            let key = list_sub_key(primary_raw, i);
            if matches!(
                pending_splits.get(&key),
                Some(CastableSplitState::Emitted { .. })
            ) {
                continue;
            }
            let st = list_state.get(&key).copied().unwrap_or(tracked_final);
            if st == 0 || is_strictly_legal(st, tr.primary.flags, false) {
                continue;
            }
            to_close.push((i, st));
        }
        if to_close.is_empty() {
            continue;
        }
        let uniform_all = to_close.len() == n as usize
            && to_close.iter().all(|&(_, st)| st == to_close[0].1);
        if uniform_all {
            let st = to_close[0].1;
            for i in 0..n {
                list_state.insert(list_sub_key(primary_raw, i), 0);
                multi.final_after[i as usize] = Some(0);
            }
            tr.final_after = 0;
            tr.primary
                .store_record_state(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0);
            super::super::barrier_groups::note_legacy_state(
                primary_raw,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                0,
            );
            out.push((
                tr.primary_res.clone(),
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                st,
            ));
        } else {
            for (sub_idx, st) in to_close {
                list_state.insert(list_sub_key(primary_raw, sub_idx), 0);
                multi.final_after[sub_idx as usize] = Some(0);
                if sub_idx == 0 {
                    tr.final_after = 0;
                }
                tr.primary.store_record_state(sub_idx, 0);
                super::super::barrier_groups::note_legacy_state(primary_raw, sub_idx, 0);
                out.push((tr.primary_res.clone(), sub_idx, st));
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn reconcile_castable_multisub_all(
    primary: Arc<CastablePrimary>,
    primary_res: ID3D12Resource,
    orig_before: u32,
    orig_after: u32,
    is_begin: bool,
    is_end: bool,
    direct: bool,
    list_state: &mut HashMap<usize, u32>,
    pending_splits: &mut HashMap<usize, CastableSplitState>,
    list_transitions: &mut Vec<CastableListTransition>,
) -> CastableBarrierExpandedAction {
    let primary_raw = primary.primary_raw;
    let n = primary.total_subresources;
    let split_key = split_map_key(&primary, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
    let mut cur_buf = [0u32; MAX_CASTABLE_SUBRESOURCES as usize];
    let cur_states = &mut cur_buf[..n as usize];
    let mut any_uav_cur = false;
    let mut uniform_cur = true;
    for i in 0..n {
        let st = list_state
            .get(&list_sub_key(primary_raw, i))
            .copied()
            .unwrap_or_else(|| primary.load_record_state(i));
        cur_states[i as usize] = st;
        if (st & UNORDERED_ACCESS) != 0 {
            any_uav_cur = true;
        }
        if i > 0 && st != cur_states[0] {
            uniform_cur = false;
        }
    }

    let set_all_states = |list_state: &mut HashMap<usize, u32>, primary: &CastablePrimary, st: u32| {
        for i in 0..primary.total_subresources {
            list_state.insert(list_sub_key(primary.primary_raw, i), st);
        }
        primary.store_record_state(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, st);
    };
    let clear_all_splits = |pending_splits: &mut HashMap<usize, CastableSplitState>, primary: &CastablePrimary| {
        pending_splits.remove(&split_map_key(primary, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES));
        for i in 0..primary.total_subresources {
            pending_splits.remove(&list_sub_key(primary.primary_raw, i));
        }
    };

    if is_end {
        match pending_splits.remove(&split_key) {
            Some(CastableSplitState::Skipped) => {
                let need_uav_flush = any_uav_cur || ((orig_before | orig_after) & UNORDERED_ACCESS != 0);
                return CastableBarrierExpandedAction::Skip { need_uav_flush };
            }
            Some(CastableSplitState::Emitted { before, after }) => {
                let need_uav_flush =
                    any_uav_cur || ((before | orig_before | after) & UNORDERED_ACCESS != 0);
                set_all_states(list_state, &primary, after);
                record_list_transition(
                    list_transitions,
                    primary,
                    primary_res,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    before,
                    after,
                    true,
                );
                return CastableBarrierExpandedAction::Emit {
                    primary_raw,
                    before,
                    after,
                    need_uav_flush,
                };
            }
            Some(CastableSplitState::Expanded) => {
                let mut transitions = Vec::new();
                let mut need_uav_flush =
                    any_uav_cur || ((orig_before | orig_after) & UNORDERED_ACCESS != 0);
                for i in 0..n {
                    let key = list_sub_key(primary_raw, i);
                    if let Some(CastableSplitState::Emitted { before, after }) =
                        pending_splits.remove(&key)
                    {
                        need_uav_flush |= (before | after) & UNORDERED_ACCESS != 0;
                        list_state.insert(key, after);
                        primary.store_record_state(i, after);
                        record_list_transition(
                            list_transitions,
                            primary.clone(),
                            primary_res.clone(),
                            i,
                            before,
                            after,
                            true,
                        );
                        transitions.push((i, before, after));
                    }
                }
                if transitions.is_empty() {
                    return CastableBarrierExpandedAction::Skip { need_uav_flush };
                }
                return CastableBarrierExpandedAction::EmitMany {
                    primary_raw,
                    transitions,
                    need_uav_flush,
                };
            }
            None => {
                let Some(after) = super::super::barrier_groups::legal(orig_after, primary.flags, direct) else {
                    let need_uav_flush =
                        any_uav_cur || ((orig_before | orig_after) & UNORDERED_ACCESS != 0);
                    return CastableBarrierExpandedAction::Skip { need_uav_flush };
                };
                if let Some(&bad) = cur_states
                    .iter()
                    .find(|&&s| !is_strictly_legal(s, primary.flags, direct))
                {
                    note_nonlegal_record_state(
                        bad,
                        primary_raw,
                        direct,
                        "cross-list split END skipped (multi-sub)",
                    );
                    let need_uav_flush =
                        any_uav_cur || ((orig_before | orig_after) & UNORDERED_ACCESS != 0);
                    return CastableBarrierExpandedAction::Skip { need_uav_flush };
                }
                if uniform_cur {
                    let cur0 = cur_states[0];
                    let before = if cur0 != after {
                        cur0
                    } else {
                        super::super::barrier_groups::legal(orig_before, primary.flags, direct)
                            .filter(|&b| b != after)
                            .unwrap_or(cur0)
                    };
                    let need_uav_flush =
                        any_uav_cur || ((before | orig_before | after) & UNORDERED_ACCESS != 0);
                    if before == after || !is_strictly_legal(before, primary.flags, direct) {
                        return CastableBarrierExpandedAction::Skip { need_uav_flush };
                    }
                    set_all_states(list_state, &primary, after);
                    record_list_transition(
                        list_transitions,
                        primary,
                        primary_res,
                        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        before,
                        after,
                        true,
                    );
                    return CastableBarrierExpandedAction::Emit {
                        primary_raw,
                        before,
                        after,
                        need_uav_flush,
                    };
                }
                // Heterogeneous cross-list split END: expand per subresource so every subresource
                // receives its exact `StateBefore -> after`.
                let mut transitions = Vec::new();
                for i in 0..n {
                    let b = cur_states[i as usize];
                    if b != after {
                        transitions.push((i, b, after));
                    }
                }
                let need_uav_flush =
                    any_uav_cur || ((orig_before | after) & UNORDERED_ACCESS != 0);
                if transitions.is_empty() {
                    return CastableBarrierExpandedAction::Skip { need_uav_flush };
                }
                for &(sub_idx, b, a) in &transitions {
                    list_state.insert(list_sub_key(primary_raw, sub_idx), a);
                    primary.store_record_state(sub_idx, a);
                    record_list_transition(
                        list_transitions,
                        primary.clone(),
                        primary_res.clone(),
                        sub_idx,
                        b,
                        a,
                        true,
                    );
                }
                return CastableBarrierExpandedAction::EmitMany {
                    primary_raw,
                    transitions,
                    need_uav_flush,
                };
            }
        }
    }

    let Some(after) = super::super::barrier_groups::legal(orig_after, primary.flags, direct) else {
        if is_begin {
            pending_splits.insert(split_key, CastableSplitState::Skipped);
        }
        let need_uav_flush = any_uav_cur || ((orig_before | orig_after) & UNORDERED_ACCESS != 0);
        return CastableBarrierExpandedAction::Skip { need_uav_flush };
    };

    // Normalize each subresource's `StateBefore` to a strictly legal state for `direct`.
    let mut norm_buf = [0u32; MAX_CASTABLE_SUBRESOURCES as usize];
    let norm = &mut norm_buf[..n as usize];
    let mut logged_nonlegal = false;
    let mut norm_uniform = true;
    let mut any_diff_from_after = false;
    for i in 0..n as usize {
        let s = cur_states[i];
        let ns = if is_strictly_legal(s, primary.flags, direct) {
            s
        } else {
            if !logged_nonlegal {
                note_nonlegal_record_state(s, primary_raw, direct, "expecting COMMON (multi-sub)");
                logged_nonlegal = true;
            }
            0
        };
        norm[i] = ns;
        if i > 0 && ns != norm[0] {
            norm_uniform = false;
        }
        if ns != after {
            any_diff_from_after = true;
        }
    }

    if !any_diff_from_after {
        let need_uav_flush = any_uav_cur || ((orig_before | after) & UNORDERED_ACCESS != 0);
        if is_begin {
            pending_splits.insert(split_key, CastableSplitState::Skipped);
        } else {
            for i in 0..n {
                if cur_states[i as usize] != after {
                    list_state.insert(list_sub_key(primary_raw, i), after);
                }
            }
            record_list_transition(
                list_transitions,
                primary,
                primary_res,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                after,
                after,
                true,
            );
        }
        return CastableBarrierExpandedAction::Skip { need_uav_flush };
    }

    if norm_uniform {
        let before = norm[0];
        let need_uav_flush = any_uav_cur || ((before | orig_before | after) & UNORDERED_ACCESS != 0);
        if is_begin {
            pending_splits.insert(split_key, CastableSplitState::Emitted { before, after });
            record_list_transition(
                list_transitions,
                primary,
                primary_res,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                before,
                after,
                false,
            );
            return CastableBarrierExpandedAction::Emit {
                primary_raw,
                before,
                after,
                need_uav_flush,
            };
        }
        clear_all_splits(pending_splits, &primary);
        set_all_states(list_state, &primary, after);
        record_list_transition(
            list_transitions,
            primary,
            primary_res,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            before,
            after,
            true,
        );
        return CastableBarrierExpandedAction::Emit {
            primary_raw,
            before,
            after,
            need_uav_flush,
        };
    }

    // Heterogeneous per-subresource states: expand into exact per-subresource transitions
    // `(sub i: norm[i] -> after)` for every `i` where `norm[i] != after`, never emitting a single
    // `ALL_SUBRESOURCES` barrier with a contradictory `before` or corrupting untouched `expected_before`.
    let mut transitions = Vec::new();
    for i in 0..n {
        let b = norm[i as usize];
        if b != after {
            transitions.push((i, b, after));
        }
    }
    let need_uav_flush = any_uav_cur || ((orig_before | after) & UNORDERED_ACCESS != 0);
    if is_begin {
        pending_splits.insert(split_key, CastableSplitState::Expanded);
        for &(sub_idx, b, a) in &transitions {
            pending_splits.insert(
                list_sub_key(primary_raw, sub_idx),
                CastableSplitState::Emitted { before: b, after: a },
            );
            record_list_transition(
                list_transitions,
                primary.clone(),
                primary_res.clone(),
                sub_idx,
                b,
                a,
                false,
            );
        }
        return CastableBarrierExpandedAction::EmitMany {
            primary_raw,
            transitions,
            need_uav_flush,
        };
    }

    pending_splits.remove(&split_key);
    for i in 0..n {
        if norm[i as usize] == after && cur_states[i as usize] != after {
            list_state.insert(list_sub_key(primary_raw, i), after);
        }
    }
    for &(sub_idx, b, a) in &transitions {
        pending_splits.remove(&list_sub_key(primary_raw, sub_idx));
        list_state.insert(list_sub_key(primary_raw, sub_idx), a);
        primary.store_record_state(sub_idx, a);
        record_list_transition(
            list_transitions,
            primary.clone(),
            primary_res.clone(),
            sub_idx,
            b,
            a,
            true,
        );
    }
    CastableBarrierExpandedAction::EmitMany {
        primary_raw,
        transitions,
        need_uav_flush,
    }
}

/// Reconcile a single legacy transition barrier (`orig_res`, `sub`, `orig_before -> orig_after`,
/// `flags`) against per-list state and the primary's last recorded state, expanding heterogeneous
/// multi-subresource `ALL_SUBRESOURCES` barriers into exact per-subresource transitions.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn reconcile_castable_transition_expanded(
    orig_res: usize,
    sub: u32,
    orig_before: u32,
    orig_after: u32,
    flags: u32,
    direct: bool,
    list_state: &mut HashMap<usize, u32>,
    pending_splits: &mut HashMap<usize, CastableSplitState>,
    list_transitions: &mut Vec<CastableListTransition>,
) -> CastableBarrierExpandedAction {
    let Some(target) = castable_barrier_target(orig_res) else {
        return CastableBarrierExpandedAction::Unchanged;
    };
    reconcile_castable_transition_expanded_with_target(
        target,
        sub,
        orig_before,
        orig_after,
        flags,
        direct,
        list_state,
        pending_splits,
        list_transitions,
    )
}

/// Reconcile a single legacy transition barrier (`orig_res`, `sub`, `orig_before -> orig_after`,
/// `flags`) against per-list state and the primary's last recorded state.
///
/// Rules:
/// - Single-subresource primaries (`total_subresources == 1`) index `list_state` and
///   `pending_splits` directly by `primary_raw` (zero overhead). Multi-subresource primaries
///   (`2..=MAX_CASTABLE_SUBRESOURCES`) pack the subresource index into the unused upper bits of
///   the key (`list_sub_key`) and track per-subresource states on `CastablePrimary` and
///   `CastableListTransition`.
/// - State lives on the primary only; the alias's `orig_before` is ignored.
/// - Both alias transitions and the aliased primary's own transitions use tracked current state as
///   `before`, because alias transitions can move `primary` behind the title's back.
/// - Heterogeneous multi-subresource `ALL_SUBRESOURCES` transitions expand into exact
///   per-subresource transitions (`EmitMany`), emitting a single `ALL_SUBRESOURCES` barrier only
///   when all subresources genuinely share the same normalized `before` state.
/// - Split barriers (`BEGIN_ONLY` / `END_ONLY`) stay strictly paired: a `BEGIN_ONLY` records a
///   pending split without advancing `list_state`, and its matching `END_ONLY` always closes that
///   exact transition (or skips iff the `BEGIN_ONLY` was skipped). Cross-list `END_ONLY` is never
///   dropped.
/// - Whenever `(cur | orig_before | after) & UNORDERED_ACCESS != 0`, `need_uav_flush` is true even
///   if the transition itself collapses to a no-op.
/// - Records per-subresource `(expected_before, final_after)` in `list_transitions` so
///   `ExecuteCommandLists` can emit submit-time fixup barriers if parallel lists reordered first use.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn reconcile_castable_transition(
    orig_res: usize,
    sub: u32,
    orig_before: u32,
    orig_after: u32,
    flags: u32,
    direct: bool,
    list_state: &mut HashMap<usize, u32>,
    pending_splits: &mut HashMap<usize, CastableSplitState>,
    list_transitions: &mut Vec<CastableListTransition>,
) -> CastableBarrierAction {
    let Some(target) = castable_barrier_target(orig_res) else {
        return CastableBarrierAction::Unchanged;
    };
    reconcile_castable_transition_with_target(
        target,
        sub,
        orig_before,
        orig_after,
        flags,
        direct,
        list_state,
        pending_splits,
        list_transitions,
    )
}

/// Legacy single-barrier wrapper over [`reconcile_castable_transition_expanded_with_target`]
/// preserving exact compatibility with callers matching the 3-variant [`CastableBarrierAction`].
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn reconcile_castable_transition_with_target(
    target: (Arc<CastablePrimary>, ID3D12Resource, bool),
    sub: u32,
    orig_before: u32,
    orig_after: u32,
    flags: u32,
    direct: bool,
    list_state: &mut HashMap<usize, u32>,
    pending_splits: &mut HashMap<usize, CastableSplitState>,
    list_transitions: &mut Vec<CastableListTransition>,
) -> CastableBarrierAction {
    match reconcile_castable_transition_expanded_with_target(
        target,
        sub,
        orig_before,
        orig_after,
        flags,
        direct,
        list_state,
        pending_splits,
        list_transitions,
    ) {
        CastableBarrierExpandedAction::Unchanged => CastableBarrierAction::Unchanged,
        CastableBarrierExpandedAction::Skip { need_uav_flush } => {
            CastableBarrierAction::Skip { need_uav_flush }
        }
        CastableBarrierExpandedAction::Emit { primary_raw, before, after, need_uav_flush } => {
            CastableBarrierAction::Emit { primary_raw, before, after, need_uav_flush }
        }
        CastableBarrierExpandedAction::EmitMany { primary_raw, transitions, need_uav_flush } => {
            if let Some(&(_, before, after)) = transitions.first() {
                CastableBarrierAction::Emit { primary_raw, before, after, need_uav_flush }
            } else {
                CastableBarrierAction::Skip { need_uav_flush }
            }
        }
    }
}

/// Same as `reconcile_castable_transition_expanded` using a pre-resolved [`castable_barrier_target`],
/// allowing `resource_barrier_x_inner` to skip `LISTS.lock()` and `GetType()` when a batch touches
/// no castable alias or tracked primary, and returning [`CastableBarrierExpandedAction::EmitMany`]
/// when a heterogeneous multi-subresource `ALL_SUBRESOURCES` barrier must expand per subresource.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn reconcile_castable_transition_expanded_with_target(
    target: (Arc<CastablePrimary>, ID3D12Resource, bool),
    sub: u32,
    orig_before: u32,
    orig_after: u32,
    flags: u32,
    direct: bool,
    list_state: &mut HashMap<usize, u32>,
    pending_splits: &mut HashMap<usize, CastableSplitState>,
    list_transitions: &mut Vec<CastableListTransition>,
) -> CastableBarrierExpandedAction {
    let (primary, primary_res, _is_alias) = target;
    let is_begin = (flags & SPLIT_BEGIN_ONLY) != 0;
    let is_end = (flags & SPLIT_END_ONLY) != 0;
    let primary_raw = primary.primary_raw;
    let is_all = sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    if !is_all && sub >= primary.total_subresources {
        let need_uav_flush = (orig_before | orig_after) & UNORDERED_ACCESS != 0;
        return CastableBarrierExpandedAction::Skip { need_uav_flush };
    }
    if primary.is_multi_sub() && is_all {
        return reconcile_castable_multisub_all(
            primary,
            primary_res,
            orig_before,
            orig_after,
            is_begin,
            is_end,
            direct,
            list_state,
            pending_splits,
            list_transitions,
        );
    }

    let slot_sub = if primary.is_multi_sub() { sub } else { 0 };
    let state_key = list_sub_key(primary_raw, slot_sub);
    let split_key = split_map_key(&primary, sub);
    let cur = list_state
        .get(&state_key)
        .copied()
        .unwrap_or_else(|| primary.load_record_state(slot_sub));

    if is_end {
        match pending_splits.remove(&split_key) {
            Some(CastableSplitState::Skipped) | Some(CastableSplitState::Expanded) => {
                let need_uav_flush = (cur | orig_before | orig_after) & UNORDERED_ACCESS != 0;
                return CastableBarrierExpandedAction::Skip { need_uav_flush };
            }
            Some(CastableSplitState::Emitted { before, after }) => {
                let need_uav_flush = (before | orig_before | after) & UNORDERED_ACCESS != 0;
                list_state.insert(state_key, after);
                primary.store_record_state(slot_sub, after);
                record_list_transition(
                    list_transitions,
                    primary,
                    primary_res,
                    sub,
                    before,
                    after,
                    true,
                );
                return CastableBarrierExpandedAction::Emit {
                    primary_raw,
                    before,
                    after,
                    need_uav_flush,
                };
            }
            None => {
                // Cross-list split END (matching BEGIN ran on an earlier list): never drop END
                // unless the resolved before/after state is illegal on this list type (e.g., a
                // direct-only state like RENDER_TARGET or PIXEL_SHADER_RESOURCE on a compute list).
                let Some(after) = super::super::barrier_groups::legal(orig_after, primary.flags, direct) else {
                    let need_uav_flush = (cur | orig_before | orig_after) & UNORDERED_ACCESS != 0;
                    return CastableBarrierExpandedAction::Skip { need_uav_flush };
                };
                if !is_strictly_legal(cur, primary.flags, direct) {
                    note_nonlegal_record_state(cur, primary_raw, direct, "cross-list split END skipped");
                    let need_uav_flush = (cur | orig_before | orig_after) & UNORDERED_ACCESS != 0;
                    return CastableBarrierExpandedAction::Skip { need_uav_flush };
                }
                let before = if cur != after {
                    cur
                } else {
                    super::super::barrier_groups::legal(orig_before, primary.flags, direct)
                        .filter(|&b| b != after)
                        .unwrap_or(cur)
                };
                let need_uav_flush = (before | orig_before | after) & UNORDERED_ACCESS != 0;
                if before == after || !is_strictly_legal(before, primary.flags, direct) {
                    return CastableBarrierExpandedAction::Skip { need_uav_flush };
                }
                list_state.insert(state_key, after);
                primary.store_record_state(slot_sub, after);
                record_list_transition(
                    list_transitions,
                    primary,
                    primary_res,
                    sub,
                    before,
                    after,
                    true,
                );
                return CastableBarrierExpandedAction::Emit {
                    primary_raw,
                    before,
                    after,
                    need_uav_flush,
                };
            }
        }
    }

    let Some(after) = super::super::barrier_groups::legal(orig_after, primary.flags, direct) else {
        if is_begin {
            pending_splits.insert(split_key, CastableSplitState::Skipped);
        }
        let need_uav = (orig_before | orig_after) & UNORDERED_ACCESS != 0;
        return CastableBarrierExpandedAction::Skip { need_uav_flush: need_uav };
    };
    let before = if is_strictly_legal(cur, primary.flags, direct) {
        cur
    } else {
        // Direct list recording in parallel has not hit `Close()` yet (where
        // `finalize_castable_direct_close` transitions non-compute-legal states back to COMMON).
        // Never emit a non-compute-legal `StateBefore` on a compute/copy list (`Close -> E_INVALIDARG`):
        // expect COMMON so the transition stays strictly legal and matches post-direct-close exec_state.
        note_nonlegal_record_state(cur, primary_raw, direct, "expecting COMMON");
        0
    };
    let need_uav_flush = (cur | before | orig_before | after) & UNORDERED_ACCESS != 0;
    if before == after {
        if is_begin {
            pending_splits.insert(split_key, CastableSplitState::Skipped);
        } else {
            if before != cur {
                list_state.insert(state_key, after);
            }
            record_list_transition(
                list_transitions,
                primary,
                primary_res,
                sub,
                after,
                after,
                true,
            );
        }
        return CastableBarrierExpandedAction::Skip { need_uav_flush };
    }
    if is_begin {
        pending_splits.insert(split_key, CastableSplitState::Emitted { before, after });
        record_list_transition(
            list_transitions,
            primary,
            primary_res,
            sub,
            before,
            after,
            false,
        );
        return CastableBarrierExpandedAction::Emit {
            primary_raw,
            before,
            after,
            need_uav_flush,
        };
    }

    // Normal full transition.
    pending_splits.remove(&split_key);
    list_state.insert(state_key, after);
    primary.store_record_state(slot_sub, after);
    record_list_transition(
        list_transitions,
        primary,
        primary_res,
        sub,
        before,
        after,
        true,
    );
    CastableBarrierExpandedAction::Emit {
        primary_raw,
        before,
        after,
        need_uav_flush,
    }
}

/// Keep a non-aliased primary's per-subresource state up to date as transitions run on it before
/// any alias is created, so the first alias created later inherits exact per-subresource live
/// states instead of `initial_state`. Ignores `BEGIN_ONLY` split barriers (state does not commit
/// until `END_ONLY`) and out-of-range subresource indices.
pub(in crate::hle::d3d12x) fn note_castable_primary_subresource_state(
    orig_res: usize,
    sub: u32,
    flags: u32,
    after: u32,
) {
    if orig_res == 0
        || (flags & SPLIT_BEGIN_ONLY) != 0
        || !any_castable_primary()
    {
        return;
    }
    CASTABLE_RES.read(orig_res, |e| {
        let Some(p) = e.primary.as_ref() else { return };
        if p.has_alias.load(Ordering::Acquire) || p.override_initial_common {
            return;
        }
        if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
            p.store_record_state(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, after);
            p.store_exec_state(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, after);
        } else if sub < p.total_subresources {
            p.store_record_state(sub, after);
            p.store_exec_state(sub, after);
        }
    });
}

/// Detect same-batch conflict: a single barrier call transitioning the same castable primary to
/// `UNORDERED_ACCESS` and to a shader-resource read state (logs once per primary).
pub(in crate::hle::d3d12x) fn note_same_batch_uav_srv_conflict(primary_raw: usize) {
    static SEEN: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
    if SEEN.lock().unwrap().get_or_insert_with(HashSet::new).insert(primary_raw) {
        crate::xlog_warn!(
            "D3D12.X: castable alias same-batch UAV+SRV barrier conflict detected on primary {primary_raw:#x}"
        );
    }
}

/// Maximum idle `(ID3D12CommandAllocator, ID3D12GraphicsCommandList)` pairs kept per
/// `(device, queue_type)` bucket in [`FIXUP_POOL`].
const FIXUP_POOL_CAP_PER_BUCKET: usize = 8;
const WINE_FIXUP_POOL_CAP_PER_BUCKET: usize = 2;

const fn fixup_pool_cap_for(under_wine: bool) -> usize {
    if under_wine { WINE_FIXUP_POOL_CAP_PER_BUCKET } else { FIXUP_POOL_CAP_PER_BUCKET }
}

struct PooledFixup {
    dev_raw: usize,
    queue_type: D3D12_COMMAND_LIST_TYPE,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
}
unsafe impl Send for PooledFixup {}

struct PendingFixupCommandList {
    dev_raw: usize,
    queue_type: D3D12_COMMAND_LIST_TYPE,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    receipt: super::super::alloc_pool::SubmissionReceipt,
}
unsafe impl Send for PendingFixupCommandList {}

#[derive(Default)]
struct FixupPoolState {
    in_flight: Vec<PendingFixupCommandList>,
    free: Vec<PooledFixup>,
}

impl FixupPoolState {
    /// Move GPU-completed in-flight fixup lists into the bounded per-`(device, queue_type)` free
    /// pool and return any excess pairs so callers drop COM references outside the mutex.
    fn reap_completed(&mut self) -> Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
        let mut overflow = Vec::new();
        let mut i = 0;
        while i < self.in_flight.len() {
            if self.in_flight[i].receipt.is_complete() {
                let done = self.in_flight.swap_remove(i);
                let bucket_count = self
                    .free
                    .iter()
                    .filter(|f| f.dev_raw == done.dev_raw && f.queue_type == done.queue_type)
                    .count();
                if bucket_count < fixup_pool_cap_for(crate::util::under_wine()) {
                    self.free.push(PooledFixup {
                        dev_raw: done.dev_raw,
                        queue_type: done.queue_type,
                        alloc: done.alloc,
                        list: done.list,
                    });
                } else {
                    overflow.push((done.alloc, done.list));
                }
            } else {
                i += 1;
            }
        }
        overflow
    }

    fn take_free(
        &mut self,
        dev_raw: usize,
        queue_type: D3D12_COMMAND_LIST_TYPE,
    ) -> Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
        let pos = self
            .free
            .iter()
            .rposition(|f| f.dev_raw == dev_raw && f.queue_type == queue_type)?;
        let item = self.free.swap_remove(pos);
        Some((item.alloc, item.list))
    }
}

/// Per-`(device, queue_type)` free pool and GPU-retirement queue for castable-alias submit fixup
/// command allocators and lists.
static FIXUP_POOL: Mutex<Option<FixupPoolState>> = Mutex::new(None);

unsafe fn acquire_fixup_list(
    dev: &ID3D12Device,
    queue_type: D3D12_COMMAND_LIST_TYPE,
) -> Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
    let dev_raw = dev.as_raw() as usize;
    let (pooled, overflow) = {
        let mut g = FIXUP_POOL.lock().unwrap();
        if let Some(pool) = g.as_mut() {
            let overflow = pool.reap_completed();
            let pooled = pool.take_free(dev_raw, queue_type);
            (pooled, overflow)
        } else {
            (None, Vec::new())
        }
    };
    drop(overflow);
    if let Some((alloc, list)) = pooled {
        if alloc.Reset().is_ok() && list.Reset(&alloc, None).is_ok() {
            return Some((alloc, list));
        }
        // Reset failed (e.g. device removed or unexpected list state): drop stale pair and create fresh.
        drop((alloc, list));
    }
    super::super::title_textures::own_work(|| {
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(queue_type).ok()?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, queue_type, &alloc, None).ok()?;
        Some((alloc, list))
    })
}

fn retain_fixups(
    dev_raw: usize,
    queue_type: D3D12_COMMAND_LIST_TYPE,
    fixups: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    receipt: super::super::alloc_pool::SubmissionReceipt,
) {
    let overflow = {
        let mut g = FIXUP_POOL.lock().unwrap();
        let pool = g.get_or_insert_with(FixupPoolState::default);
        let overflow = pool.reap_completed();
        for (alloc, list) in fixups {
            pool.in_flight.push(PendingFixupCommandList {
                dev_raw,
                queue_type,
                alloc,
                list,
                receipt: receipt.clone(),
            });
        }
        overflow
    };
    drop(overflow);
}

/// Drop all idle pooled castable fixup command allocators/lists (and any GPU-completed in-flight
/// ones) cleanly outside the pool lock. Called under VRAM pressure and during device/title shutdown.
pub(in crate::hle::d3d12x) fn drain_fixup_pool() -> usize {
    let (dropped_free, dropped_overflow) = {
        let mut g = FIXUP_POOL.lock().unwrap();
        let Some(pool) = g.as_mut() else {
            return 0;
        };
        let overflow = pool.reap_completed();
        let free = std::mem::take(&mut pool.free);
        (free, overflow)
    };
    let n = dropped_free.len() + dropped_overflow.len();
    drop(dropped_free);
    drop(dropped_overflow);
    n
}

/// Drop all idle (and completed in-flight) pooled fixup lists belonging to `dev_raw`.
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::hle::d3d12x) fn drain_fixup_pool_for_device(dev_raw: usize) -> usize {
    let (dropped_free, dropped_overflow) = {
        let mut g = FIXUP_POOL.lock().unwrap();
        let Some(pool) = g.as_mut() else {
            return 0;
        };
        let overflow = pool.reap_completed();
        let mut free = Vec::new();
        let mut i = 0;
        while i < pool.free.len() {
            if pool.free[i].dev_raw == dev_raw {
                free.push(pool.free.swap_remove(i));
            } else {
                i += 1;
            }
        }
        (free, overflow)
    };
    let n = dropped_free.len() + dropped_overflow.len();
    drop(dropped_free);
    drop(dropped_overflow);
    n
}

enum CarriedState {
    Single(u32),
    /// Per-subresource carried GPU state for subresources actually touched by this submit batch
    /// (`None` = untouched in this batch, so `compute_fixups_for_list` reads live `exec_sub_states`
    /// and `commit_and_retire` never clobbers concurrent submits on disjoint subresources).
    Multi(Vec<Option<u32>>),
}

fn commit_carried_states(final_states: Vec<(Arc<CastablePrimary>, CarriedState)>) {
    for (primary, st) in final_states {
        match st {
            CarriedState::Single(s) => primary.exec_state.store(s, Ordering::Release),
            CarriedState::Multi(subs) => {
                for (i, st_opt) in subs.into_iter().enumerate() {
                    if let Some(s) = st_opt {
                        primary.store_exec_state(i as u32, s);
                    }
                }
            }
        }
    }
}

/// Prepared submit-time castable barrier fixup batch. Interleaves any needed fixup command lists
/// immediately before the exact list `k` in `lists` whose `expected_before` disagrees with the
/// carried GPU state (covering both cross-submit and intra-chunk list A -> list B reorderings),
/// and submits everything in ONE native `ExecuteCommandLists` call without re-entering hooks.
pub(in crate::hle::d3d12x) struct CastableSubmitBatch {
    exec_lists: Vec<*mut c_void>,
    fixups: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    fixup_dev_raw: usize,
    fixup_queue_type: D3D12_COMMAND_LIST_TYPE,
    final_states: Vec<(Arc<CastablePrimary>, CarriedState)>,
}

impl CastableSubmitBatch {
    pub(in crate::hle::d3d12x) fn empty() -> Self {
        Self {
            exec_lists: Vec::new(),
            fixups: Vec::new(),
            fixup_dev_raw: 0,
            fixup_queue_type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            final_states: Vec::new(),
        }
    }

    pub(in crate::hle::d3d12x) fn lists_to_execute<'a>(&'a self, orig: &'a [*mut c_void]) -> &'a [*mut c_void] {
        if self.fixups.is_empty() {
            orig
        } else {
            &self.exec_lists
        }
    }

    /// Commit carried `exec_state` updates after the submission executed, and fence-retire all
    /// fixup allocators + command lists on `queue` into [`FIXUP_POOL`] for reuse after GPU
    /// completion (respecting deferred-queue ordering).
    pub(in crate::hle::d3d12x) unsafe fn commit_and_retire(self, queue: *mut c_void) {
        commit_carried_states(self.final_states);
        if self.fixups.is_empty() {
            return;
        }
        if let Some(receipt) = super::super::alloc_pool::try_timing_receipt(queue) {
            retain_fixups(self.fixup_dev_raw, self.fixup_queue_type, self.fixups, receipt);
            return;
        }
        for pair in self.fixups {
            std::mem::forget(pair);
        }
    }
}

fn compute_fixups_for_list(
    trs: &[CastableListTransition],
    carried: &HashMap<usize, (Arc<CastablePrimary>, CarriedState)>,
    direct: bool,
) -> (Vec<(ID3D12Resource, u32, u32, u32)>, bool) {
    let mut out: Vec<(ID3D12Resource, u32, u32, u32)> = Vec::new();
    let mut need_uav = false;
    for tr in trs {
        let raw = tr.primary.primary_raw;
        if let Some(multi) = &tr.multi {
            let n = tr.primary.total_subresources as usize;
            let carried_multi = match carried.get(&raw) {
                Some((_, CarriedState::Multi(v))) => Some(v.as_slice()),
                _ => None,
            };
            let mut mismatches: Vec<(u32, u32, u32)> = Vec::new();
            for i in 0..n {
                let Some(exp) = multi.expected_before[i] else {
                    continue;
                };
                let act = carried_multi
                    .and_then(|v| v.get(i).copied().flatten())
                    .unwrap_or_else(|| tr.primary.load_exec_state(i as u32));
                if act != exp {
                    mismatches.push((i as u32, act, exp));
                }
            }
            let uniform_all = mismatches.len() == n
                && mismatches
                    .iter()
                    .all(|&(_, a, e)| a == mismatches[0].1 && e == mismatches[0].2);
            if uniform_all {
                let (_, actual, expected) = mismatches[0];
                if is_strictly_legal(actual, tr.primary.flags, direct)
                    && is_strictly_legal(expected, tr.primary.flags, direct)
                {
                    need_uav |= (actual | expected) & UNORDERED_ACCESS != 0;
                    out.push((
                        tr.primary_res.clone(),
                        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        actual,
                        expected,
                    ));
                } else if !direct {
                    log_compute_induction_violation(
                        actual,
                        expected,
                        raw,
                        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    );
                }
            } else {
                for (sub_idx, actual, expected) in mismatches {
                    if is_strictly_legal(actual, tr.primary.flags, direct)
                        && is_strictly_legal(expected, tr.primary.flags, direct)
                    {
                        need_uav |= (actual | expected) & UNORDERED_ACCESS != 0;
                        out.push((tr.primary_res.clone(), sub_idx, actual, expected));
                    } else if !direct {
                        log_compute_induction_violation(actual, expected, raw, sub_idx);
                    }
                }
            }
        } else {
            let actual = match carried.get(&raw) {
                Some((_, CarriedState::Single(st))) => *st,
                _ => tr.primary.exec_state.load(Ordering::Acquire),
            };
            if actual != tr.expected_before {
                if is_strictly_legal(actual, tr.primary.flags, direct)
                    && is_strictly_legal(tr.expected_before, tr.primary.flags, direct)
                {
                    need_uav |= (actual | tr.expected_before) & UNORDERED_ACCESS != 0;
                    out.push((tr.primary_res.clone(), tr.sub, actual, tr.expected_before));
                } else if !direct {
                    log_compute_induction_violation(actual, tr.expected_before, raw, tr.sub);
                }
            }
        }
    }
    (out, need_uav)
}

fn apply_carried_after_list(
    trs: &[CastableListTransition],
    carried: &mut HashMap<usize, (Arc<CastablePrimary>, CarriedState)>,
) {
    for tr in trs {
        let raw = tr.primary.primary_raw;
        if let Some(multi) = &tr.multi {
            let n = tr.primary.total_subresources as usize;
            let entry = carried
                .entry(raw)
                .or_insert_with(|| (tr.primary.clone(), CarriedState::Multi(vec![None; n])));
            if let CarriedState::Multi(v) = &mut entry.1 {
                for (i, st_opt) in multi.final_after.iter().enumerate() {
                    if let Some(st) = *st_opt {
                        v[i] = Some(st);
                    }
                }
            }
        } else {
            carried.insert(raw, (tr.primary.clone(), CarriedState::Single(tr.final_after)));
        }
    }
}

/// Walk `lists` in actual submission order carrying each castable primary's GPU state. Whenever
/// list `k` has a transition expecting a different `expected_before` than the carried state,
/// build a tiny fixup list and insert it immediately before list `k` in the native execute slice.
/// Also tracks carried states on COPY queues so `exec_state` never goes stale.
pub(in crate::hle::d3d12x) unsafe fn prepare_castable_submit_batch(
    queue: *mut c_void,
    lists: &[*mut c_void],
    per_list: &[Vec<CastableListTransition>],
) -> CastableSubmitBatch {
    if lists.is_empty()
        || per_list.len() != lists.len()
        || !any_castable_alias()
        || per_list.iter().all(|v| v.is_empty())
    {
        return CastableSubmitBatch::empty();
    }
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else {
        return CastableSubmitBatch::empty();
    };
    let q_desc = q.GetDesc();
    let direct = q_desc.Type == D3D12_COMMAND_LIST_TYPE_DIRECT;
    let can_emit_fixups = direct || q_desc.Type == D3D12_COMMAND_LIST_TYPE_COMPUTE;

    let mut carried: HashMap<usize, (Arc<CastablePrimary>, CarriedState)> = HashMap::new();
    let mut exec_lists: Vec<*mut c_void> = Vec::with_capacity(lists.len() + 2);
    let mut fixups: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> = Vec::new();
    let mut cached_dev: Option<ID3D12Device> = None;

    for (k, &list_ptr) in lists.iter().enumerate() {
        let trs = &per_list[k];
        if !trs.is_empty() && can_emit_fixups {
            let (fixup_specs, need_uav) = compute_fixups_for_list(trs, &carried, direct);
            if !fixup_specs.is_empty() {
                let mut barriers: Vec<D3D12_RESOURCE_BARRIER> =
                    Vec::with_capacity(fixup_specs.len() + usize::from(need_uav));
                for (res, sub, actual, expected) in fixup_specs {
                    barriers.push(D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(Some(res)),
                                Subresource: sub,
                                StateBefore: D3D12_RESOURCE_STATES(actual as i32),
                                StateAfter: D3D12_RESOURCE_STATES(expected as i32),
                            }),
                        },
                    });
                }
                if need_uav {
                    super::super::barrier_stats::note_uav_null(super::super::barrier_stats::UavNullOrigin::CastableFixup);
                    barriers.push(D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    });
                }
                static LOGGED: AtomicU64 = AtomicU64::new(0);
                let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    crate::xlog_info!(
                        "D3D12.X: castable alias submit-time fixup #{n}: {} barrier(s) before list {k}/{} on {:?} queue",
                        barriers.len(),
                        lists.len(),
                        q_desc.Type
                    );
                }
                if cached_dev.is_none() {
                    let _ = q.GetDevice(&mut cached_dev);
                }
                if let Some(dev) = cached_dev.as_ref() {
                    if let Some((alloc, list)) = acquire_fixup_list(dev, q_desc.Type) {
                        let n_trans = barriers.iter().filter(|b| b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION).count() as u64;
                        super::super::barrier_stats::note_pc_barrier_batch(n_trans, 0);
                        list.ResourceBarrier(&barriers);
                        if list.Close().is_ok() {
                            let raw_cmd = list.as_raw();
                            exec_lists.push(raw_cmd);
                            fixups.push((alloc, list));
                        }
                    }
                }
                for b in &mut barriers {
                    if b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                        std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.Transition).pResource);
                    }
                }
            }
        }
        exec_lists.push(list_ptr);
        apply_carried_after_list(trs, &mut carried);
    }

    let fixup_dev_raw = cached_dev.as_ref().map_or(0, |d| d.as_raw() as usize);
    CastableSubmitBatch {
        exec_lists,
        fixups,
        fixup_dev_raw,
        fixup_queue_type: q_desc.Type,
        final_states: carried.into_values().collect(),
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestCastableAliasGuard {
    placeholder_raw: usize,
    primary_raw: usize,
}

#[cfg(test)]
impl Drop for TestCastableAliasGuard {
    fn drop(&mut self) {
        let removed = {
            let mut d = lock_deferred();
            d.as_mut().and_then(|m| m.remove(&self.placeholder_raw))
        };
        if let Some(entry) = removed {
            DEFERRED_LIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
            drop(entry);
        }
        forget_castable_alias(self.placeholder_raw);
        forget_castable_primary(self.primary_raw);
    }
}

/// Register a fake castable alias placeholder redirected to `primary_raw` (`materialized = Some(primary_res)`)
/// with a deliberately `4x4` `dummy_desc` stored in `DEFERRED` so view tests prove `real_res.GetDesc()`
/// (not `res.GetDesc()` or `dummy_desc`) drives NULL-desc view creation and T#/U# emission.
#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn register_test_castable_alias(
    placeholder_raw: usize,
    primary_raw: usize,
    primary_desc: &D3D12_RESOURCE_DESC,
    alias_format: DXGI_FORMAT,
    va: usize,
) -> TestCastableAliasGuard {
    let p_ptr = primary_raw as *mut c_void;
    let primary_res = ID3D12Resource::from_raw_borrowed(&p_ptr).unwrap().clone();
    register_castable_primary_with_override(
        0x7E57_D000,
        va,
        primary_desc,
        0,
        false,
        &primary_res,
        CASTABLE_32,
    );
    let primary = CASTABLE_RES
        .read(primary_raw, |e| e.primary.clone())
        .flatten()
        .unwrap();
    insert_alias_entry(
        placeholder_raw,
        CastableAliasInfo {
            primary: primary.clone(),
            primary_res: primary_res.clone(),
            alias_format,
        },
    );
    mark_primary_has_alias(&primary);
    let dummy_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    lock_deferred()
        .get_or_insert_with(HashMap::new)
        .insert(
            placeholder_raw,
            DeferredEntry {
                dev_key: 0x7E57_D000,
                va,
                desc: dummy_desc,
                initial_state: 0,
                console_bytes: None,
                placeholder_array: 1,
                prefer_committed: false,
                prefer_small_tex: false,
                is_castable_alias: true,
                ever_materialized: false,
                ended_saved_bytes: 0,
                oom_retry_after: None,
                deferred_bytes: 0,
                committed_bytes: 0,
                materialized: Some(primary_res),
                materialized_reserved: false,
                materialized_l0: false,
                texels: None,
                touch_mask: 0,
                min_srv_mip: None,
                whole_upload_due: false,
                fallback_reason: None,
                fallback_uploaded: false,
                fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
            },
        );
    DEFERRED_LIVE_COUNT.fetch_add(1, Ordering::Relaxed);
    TestCastableAliasGuard { placeholder_raw, primary_raw }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[repr(C)]
    struct FakeVtable {
        _qi: usize,
        _add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        _release: unsafe extern "system" fn(*mut c_void) -> u32,
    }

    #[repr(C)]
    struct FakeComRes {
        _vtable: *const FakeVtable,
        refs: AtomicUsize,
    }

    unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
        (*(this as *mut FakeComRes)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }

    unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
        ((*(this as *mut FakeComRes)).refs.fetch_sub(1, Ordering::SeqCst) - 1) as u32
    }

    static FAKE_VT: FakeVtable = FakeVtable {
        _qi: 0,
        _add_ref: fake_add_ref,
        _release: fake_release,
    };

    struct FakePrimaryHarness {
        com: Box<FakeComRes>,
        primary: Arc<CastablePrimary>,
    }

    impl FakePrimaryHarness {
        fn new(desc: &D3D12_RESOURCE_DESC, initial_state: u32) -> Self {
            let com = Box::new(FakeComRes {
                _vtable: &FAKE_VT as *const FakeVtable,
                refs: AtomicUsize::new(1),
            });
            let primary_raw = (&*com as *const FakeComRes) as usize;
            let key = CastablePrimaryKey::from_desc(0x1234, 0x7000_0000, desc)
                .expect("test desc must be eligible");
            let total_subresources = key.total_subresources();
            let make_sub = || {
                (total_subresources > 1).then(|| {
                    (0..total_subresources)
                        .map(|_| AtomicU32::new(initial_state))
                        .collect::<Vec<_>>()
                        .into_boxed_slice()
                })
            };
            let primary = Arc::new(CastablePrimary {
                primary_raw,
                key,
                format: desc.Format,
                flags: desc.Flags.0 as u32,
                castable_formats: CASTABLE_32,
                initial_state,
                total_subresources,
                has_alias: AtomicBool::new(true),
                tracked_counted: AtomicBool::new(false),
                override_initial_common: false,
                record_state: AtomicU32::new(initial_state),
                exec_state: AtomicU32::new(initial_state),
                record_sub_states: make_sub(),
                exec_sub_states: make_sub(),
                generation: 1,
            });
            Self { com, primary }
        }

        unsafe fn target(&self, is_alias: bool) -> (Arc<CastablePrimary>, ID3D12Resource, bool) {
            let raw = self.primary.primary_raw as *mut c_void;
            let res = ID3D12Resource::from_raw_borrowed(&raw).unwrap().clone();
            (self.primary.clone(), res, is_alias)
        }

        fn refs(&self) -> usize {
            self.com.refs.load(Ordering::SeqCst)
        }
    }

    fn tex2d_desc(w: u64, h: u32, array: u16, mips: u16, fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: array,
            MipLevels: mips,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: flags,
            ..Default::default()
        }
    }

    #[test]
    fn castable_key_and_formats_support_multisub_up_to_cap() {
        let va = 0x7400_0000usize;
        // 2048x120x1 mips=4 radiance atlas (R32_UINT UAV <-> R9G9B9E5 SRV)
        let uav_mip4 = tex2d_desc(2048, 120, 1, 4, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let srv_mip4 = tex2d_desc(2048, 120, 1, 4, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, D3D12_RESOURCE_FLAG_NONE);
        let k_u = CastablePrimaryKey::from_desc(1, va, &uav_mip4).expect("4-mip UAV key");
        let k_s = CastablePrimaryKey::from_desc(1, va, &srv_mip4).expect("4-mip SRV key");
        assert_eq!(k_u, k_s);
        assert_eq!(k_u.total_subresources(), 4);
        assert!(castable_formats_for(&uav_mip4).is_some());

        // Mismatched mip count must never collide
        let srv_mip1 = tex2d_desc(2048, 120, 1, 1, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, D3D12_RESOURCE_FLAG_NONE);
        assert_ne!(k_u, CastablePrimaryKey::from_desc(1, va, &srv_mip1).unwrap());

        // 128x128x6 and 64x64x6 cubemaps (both 1-mip and MipLevels==0 full-chain)
        let cube_128_uav = tex2d_desc(128, 128, 6, 1, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let cube_128_srv = tex2d_desc(128, 128, 6, 1, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, D3D12_RESOURCE_FLAG_NONE);
        let kc_u = CastablePrimaryKey::from_desc(1, va, &cube_128_uav).expect("128x128x6 UAV key");
        let kc_s = CastablePrimaryKey::from_desc(1, va, &cube_128_srv).expect("128x128x6 SRV key");
        assert_eq!(kc_u, kc_s);
        assert_eq!(kc_u.total_subresources(), 6);
        assert!(castable_formats_for(&cube_128_uav).is_some());

        let cube_m0 = tex2d_desc(128, 128, 6, 0, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let cube_m8 = tex2d_desc(128, 128, 6, 8, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, D3D12_RESOURCE_FLAG_NONE);
        let km0 = CastablePrimaryKey::from_desc(1, va, &cube_m0).expect("128x128x6 MipLevels==0 key");
        let km8 = CastablePrimaryKey::from_desc(1, va, &cube_m8).expect("128x128x6 mips=8 key");
        assert_eq!(km0, km8, "MipLevels==0 must normalize to exact full mip count (8)");
        assert_eq!(km0.total_subresources(), 48);

        // Over-cap (> MAX_CASTABLE_SUBRESOURCES) must be rejected by both key and formats check
        let huge_array = tex2d_desc(64, 64, 300, 1, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        assert!(CastablePrimaryKey::from_desc(1, va, &huge_array).is_none());
        assert!(castable_formats_for(&huge_array).is_none());
        let huge_mip_array = tex2d_desc(64, 64, 64, 0, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        assert!(CastablePrimaryKey::from_desc(1, va, &huge_mip_array).is_none());
        assert!(castable_formats_for(&huge_mip_array).is_none());
    }

    #[test]
    fn multisub_2048x120_mip4_per_mip_and_all_subresources_transitions() {
        let desc = tex2d_desc(2048, 120, 1, 4, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let h = FakePrimaryHarness::new(&desc, 0);
        let raw = h.primary.primary_raw;
        let (mut st, mut sp, mut tr) = (HashMap::new(), HashMap::new(), Vec::new());

        unsafe {
            // Mip-chain write pattern: each mip transitions 0 -> UAV (8) -> NPSR (0x40) independently.
            for mip in 0..4u32 {
                let a = reconcile_castable_transition_with_target(
                    h.target(false), mip, 0, 8, 0, true, &mut st, &mut sp, &mut tr,
                );
                assert!(matches!(a, CastableBarrierAction::Emit { primary_raw, before: 0, after: 8, need_uav_flush: true } if primary_raw == raw));
                // Sibling untouched mips remain COMMON (0).
                for other in (mip + 1)..4 {
                    assert_eq!(h.primary.load_record_state(other), 0);
                }
                let b = reconcile_castable_transition_with_target(
                    h.target(false), mip, 8, 0x40, 0, true, &mut st, &mut sp, &mut tr,
                );
                assert!(matches!(b, CastableBarrierAction::Emit { primary_raw, before: 8, after: 0x40, need_uav_flush: true } if primary_raw == raw));
                assert_eq!(h.primary.load_record_state(mip), 0x40);
            }

            // Now all 4 mips are uniformly 0x40: alias ALL_SUBRESOURCES 0 -> 0x40 collapses to Skip.
            let skip_alias = reconcile_castable_transition_with_target(
                h.target(true), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x40, 0, true, &mut st, &mut sp, &mut tr,
            );
            assert!(matches!(skip_alias, CastableBarrierAction::Skip { need_uav_flush: false }));

            // Next pass: ALL_SUBRESOURCES 0x40 -> UAV (8) transitions all 4 mips in one barrier.
            let to_uav = reconcile_castable_transition_with_target(
                h.target(false), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x40, 8, 0, true, &mut st, &mut sp, &mut tr,
            );
            assert!(matches!(to_uav, CastableBarrierAction::Emit { primary_raw, before: 0x40, after: 8, need_uav_flush: true } if primary_raw == raw));
            for mip in 0..4u32 {
                assert_eq!(h.primary.load_record_state(mip), 8);
            }

            // Split barrier on mip 2 only: BEGIN does not advance mip 2, END advances mip 2 only.
            let sb = reconcile_castable_transition_with_target(
                h.target(false), 2, 8, 0x40, SPLIT_BEGIN_ONLY, true, &mut st, &mut sp, &mut tr,
            );
            assert!(matches!(sb, CastableBarrierAction::Emit { before: 8, after: 0x40, need_uav_flush: true, .. }));
            assert_eq!(h.primary.load_record_state(2), 8);
            let se = reconcile_castable_transition_with_target(
                h.target(false), 2, 8, 0x40, SPLIT_END_ONLY, true, &mut st, &mut sp, &mut tr,
            );
            assert!(matches!(se, CastableBarrierAction::Emit { before: 8, after: 0x40, need_uav_flush: true, .. }));
            assert_eq!(
                (0..4).map(|m| h.primary.load_record_state(m)).collect::<Vec<_>>(),
                vec![8, 8, 0x40, 8]
            );

            // Out-of-range subresource skips safely without mutating state.
            let oob = reconcile_castable_transition_with_target(
                h.target(false), 4, 0, 8, 0, true, &mut st, &mut sp, &mut tr,
            );
            assert!(matches!(oob, CastableBarrierAction::Skip { need_uav_flush: true }));

            // First expected_before across the list must still be 0 for every mip.
            let multi = tr[0].multi.as_ref().expect("multi-sub list state");
            assert_eq!(multi.expected_before, vec![Some(0), Some(0), Some(0), Some(0)]);
            assert_eq!(multi.final_after, vec![Some(8), Some(8), Some(0x40), Some(8)]);
        }

        drop(tr);
        assert_eq!(h.refs(), 1, "no COM ref leaks after dropping list transitions");
    }

    #[test]
    fn multisub_cubemap_128x128x6_direct_close_compute_legality_and_fixups() {
        let rt_uav = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let desc = tex2d_desc(128, 128, 6, 1, DXGI_FORMAT_R32_UINT, rt_uav);
        let h = FakePrimaryHarness::new(&desc, 0);

        unsafe {
            // 1. Uniform Direct close: ALL_SUBRESOURCES 0 -> RT (0x4) coalesces into ONE ALL_SUBRESOURCES -> COMMON barrier.
            let (mut st_u, mut sp_u, mut tr_u) = (HashMap::new(), HashMap::new(), Vec::new());
            let act_u = reconcile_castable_transition_with_target(
                h.target(false), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x4, 0, true, &mut st_u, &mut sp_u, &mut tr_u,
            );
            assert!(matches!(act_u, CastableBarrierAction::Emit { before: 0, after: 0x4, .. }));
            let close_u = finalize_castable_direct_close(&mut st_u, &sp_u, &mut tr_u);
            assert_eq!(close_u.len(), 1, "uniform non-compute-legal cubemap must coalesce to 1 ALL_SUBRESOURCES close barrier");
            assert_eq!(close_u[0].1, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
            assert_eq!(close_u[0].2, 0x4);
            for face in 0..6u32 {
                assert_eq!(h.primary.load_record_state(face), 0);
            }
            drop(close_u);
            drop(tr_u);

            // 2. Split Direct close:
            //    face 0 -> RT (0x4, non-compute-legal)
            //    face 1 -> PSR|NPSR (0xC0, non-compute-legal)
            //    face 2 -> UAV (0x8, compute-legal -> untouched by Close)
            //    face 3 -> BEGIN_ONLY RT (open split -> untouched by Close)
            //    faces 4, 5 -> untouched COMMON (0)
            let (mut st_d, mut sp_d, mut tr_d) = (HashMap::new(), HashMap::new(), Vec::new());
            let _ = reconcile_castable_transition_with_target(h.target(false), 0, 0, 0x4, 0, true, &mut st_d, &mut sp_d, &mut tr_d);
            let _ = reconcile_castable_transition_with_target(h.target(true), 1, 0, 0xC0, 0, true, &mut st_d, &mut sp_d, &mut tr_d);
            let _ = reconcile_castable_transition_with_target(h.target(false), 2, 0, 0x8, 0, true, &mut st_d, &mut sp_d, &mut tr_d);
            let _ = reconcile_castable_transition_with_target(h.target(false), 3, 0, 0x4, SPLIT_BEGIN_ONLY, true, &mut st_d, &mut sp_d, &mut tr_d);

            let close_d = finalize_castable_direct_close(&mut st_d, &sp_d, &mut tr_d);
            let closed_pairs: Vec<(u32, u32)> = close_d.iter().map(|(_, sub, before)| (*sub, *before)).collect();
            assert_eq!(closed_pairs, vec![(0, 0x4), (1, 0xC0)], "only closed non-compute-legal faces must transition to COMMON");
            assert_eq!(
                (0..6).map(|f| h.primary.load_record_state(f)).collect::<Vec<_>>(),
                vec![0, 0, 0x8, 0, 0, 0]
            );
            drop(close_d);

            // Commit Direct list's carried exec_state: [0, 0, 8, 0, 0, 0].
            let mut carried = HashMap::new();
            apply_carried_after_list(&tr_d, &mut carried);
            drop(tr_d);

            // 3. Subsequent Compute list (`direct = false`) issues ALL_SUBRESOURCES -> NPSR (0x40).
            //    Faces are heterogeneous ([0, 0, 8, 0, 0, 0]), so it expands into 6 exact
            //    per-face compute-legal transitions (zero contradictory ALL_SUBRESOURCES, zero
            //    fixup needed against `carried`!).
            let (mut st_c, mut sp_c, mut tr_c) = (HashMap::new(), HashMap::new(), Vec::new());
            let act_c = reconcile_castable_transition_expanded_with_target(
                h.target(true), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x8, 0x40, 0, false, &mut st_c, &mut sp_c, &mut tr_c,
            );
            assert_eq!(
                act_c,
                CastableBarrierExpandedAction::EmitMany {
                    primary_raw: h.primary.primary_raw,
                    transitions: vec![
                        (0, 0, 0x40),
                        (1, 0, 0x40),
                        (2, 8, 0x40),
                        (3, 0, 0x40),
                        (4, 0, 0x40),
                        (5, 0, 0x40),
                    ],
                    need_uav_flush: true,
                }
            );
            let (fixups_exact, need_uav_exact) = compute_fixups_for_list(&tr_c, &carried, false);
            assert!(fixups_exact.is_empty() && !need_uav_exact, "expanded per-face barriers match carried state with zero fixups");
            // If a parallel submit drifted face 2 to COMMON before this compute list executed,
            // compute_fixups_for_list emits ONLY the single mismatched face 2 (0 -> 8) + UAV.
            let mut carried_drifted = HashMap::new();
            carried_drifted.insert(
                h.primary.primary_raw,
                (h.primary.clone(), CarriedState::Multi(vec![Some(0), Some(0), Some(0), Some(0), Some(0), Some(0)])),
            );
            let (fixups, need_uav) = compute_fixups_for_list(&tr_c, &carried_drifted, false);
            assert!(need_uav, "fixup transitioning face 2 from COMMON -> UAV must request UAV flush");
            let fixup_tuples: Vec<(u32, u32, u32)> = fixups.iter().map(|(_, s, a, e)| (*s, *a, *e)).collect();
            assert_eq!(fixup_tuples, vec![(2, 0, 0x8)], "only drifted face 2 needs a submit-time fixup");
            drop(fixups);
            drop(carried_drifted);
            apply_carried_after_list(&tr_c, &mut carried);
            drop(tr_c);

            // 4. Parallel-recording Compute list seeing unclosed Direct non-compute-legal states
            //    [0xC0, 0x4, 0x8, 0xC0, 0, 0] must NEVER emit 0xC0 or 0x4 on the compute list:
            //    non-compute-legal faces normalize to COMMON (0), face 2 is already 8 (skipped),
            //    and the other 5 faces expand to exact (face, 0 -> 8) transitions.
            for (face, s) in [(0, 0xC0), (1, 0x4), (2, 0x8), (3, 0xC0), (4, 0), (5, 0)] {
                h.primary.store_record_state(face, s);
            }
            let (mut st_p, mut sp_p, mut tr_p) = (HashMap::new(), HashMap::new(), Vec::new());
            let act_p = reconcile_castable_transition_expanded_with_target(
                h.target(false), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x40, 0x8, 0, false, &mut st_p, &mut sp_p, &mut tr_p,
            );
            assert_eq!(
                act_p,
                CastableBarrierExpandedAction::EmitMany {
                    primary_raw: h.primary.primary_raw,
                    transitions: vec![
                        (0, 0, 0x8),
                        (1, 0, 0x8),
                        (3, 0, 0x8),
                        (4, 0, 0x8),
                        (5, 0, 0x8),
                    ],
                    need_uav_flush: true,
                }
            );
            drop(tr_p);
            drop(carried);
        }

        assert_eq!(h.refs(), 1, "no COM ref leaks after cubemap tests");
    }

    #[test]
    fn multisub_heterogeneous_all_subresources_expands_per_subresource() {
        // Case A: 4-mip atlas where mid-list mip 0 moves 0 -> 8 -> 0x40, then ALL_SUBRESOURCES -> 0x40.
        // Must expand ONLY mips 1..3 (0 -> 0x40), never re-emitting mip 0 or corrupting expected_before.
        let desc_mip4 = tex2d_desc(2048, 120, 1, 4, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let h_mip = FakePrimaryHarness::new(&desc_mip4, 0);
        let raw_mip = h_mip.primary.primary_raw;
        let (mut st_m, mut sp_m, mut tr_m) = (HashMap::new(), HashMap::new(), Vec::new());
        unsafe {
            let _ = reconcile_castable_transition_expanded_with_target(
                h_mip.target(false), 0, 0, 8, 0, true, &mut st_m, &mut sp_m, &mut tr_m,
            );
            let _ = reconcile_castable_transition_expanded_with_target(
                h_mip.target(false), 0, 8, 0x40, 0, true, &mut st_m, &mut sp_m, &mut tr_m,
            );
            let exp_m = reconcile_castable_transition_expanded_with_target(
                h_mip.target(true), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x40, 0, true, &mut st_m, &mut sp_m, &mut tr_m,
            );
            assert_eq!(
                exp_m,
                CastableBarrierExpandedAction::EmitMany {
                    primary_raw: raw_mip,
                    transitions: vec![(1, 0, 0x40), (2, 0, 0x40), (3, 0, 0x40)],
                    need_uav_flush: false,
                }
            );
            let multi_m = tr_m[0].multi.as_ref().unwrap();
            assert_eq!(multi_m.expected_before, vec![Some(0), Some(0), Some(0), Some(0)]);
            assert_eq!(multi_m.final_after, vec![Some(0x40), Some(0x40), Some(0x40), Some(0x40)]);
            // Now uniform (all 0x40): ALL_SUBRESOURCES -> 8 emits a single ALL_SUBRESOURCES barrier.
            let unif_m = reconcile_castable_transition_expanded_with_target(
                h_mip.target(false), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x40, 8, 0, true, &mut st_m, &mut sp_m, &mut tr_m,
            );
            assert_eq!(
                unif_m,
                CastableBarrierExpandedAction::Emit {
                    primary_raw: raw_mip,
                    before: 0x40,
                    after: 8,
                    need_uav_flush: true,
                }
            );
            drop(tr_m);
        }
        assert_eq!(h_mip.refs(), 1);

        // Case B: 6-face cubemap where mid-list face 0 -> RT (0x4), face 1 -> UAV (0x8),
        // faces 2..5 untouched (0), then ALL_SUBRESOURCES -> NPSR (0x40).
        let rt_uav = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let desc_cube = tex2d_desc(128, 128, 6, 1, DXGI_FORMAT_R32_UINT, rt_uav);
        let h_cube = FakePrimaryHarness::new(&desc_cube, 0);
        let raw_cube = h_cube.primary.primary_raw;
        let (mut st_c, mut sp_c, mut tr_c) = (HashMap::new(), HashMap::new(), Vec::new());
        unsafe {
            let _ = reconcile_castable_transition_expanded_with_target(
                h_cube.target(false), 0, 0, 0x4, 0, true, &mut st_c, &mut sp_c, &mut tr_c,
            );
            let _ = reconcile_castable_transition_expanded_with_target(
                h_cube.target(false), 1, 0, 0x8, 0, true, &mut st_c, &mut sp_c, &mut tr_c,
            );
            let exp_c = reconcile_castable_transition_expanded_with_target(
                h_cube.target(true), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x40, 0, true, &mut st_c, &mut sp_c, &mut tr_c,
            );
            assert_eq!(
                exp_c,
                CastableBarrierExpandedAction::EmitMany {
                    primary_raw: raw_cube,
                    transitions: vec![
                        (0, 0x4, 0x40),
                        (1, 0x8, 0x40),
                        (2, 0, 0x40),
                        (3, 0, 0x40),
                        (4, 0, 0x40),
                        (5, 0, 0x40),
                    ],
                    need_uav_flush: true,
                }
            );
            let multi_c = tr_c[0].multi.as_ref().unwrap();
            assert_eq!(multi_c.expected_before, vec![Some(0); 6]);
            assert_eq!(multi_c.final_after, vec![Some(0x40); 6]);

            // Case C: heterogeneous split BEGIN_ONLY -> END_ONLY on ALL_SUBRESOURCES stays paired.
            let _ = reconcile_castable_transition_expanded_with_target(
                h_cube.target(false), 0, 0x40, 0x4, 0, true, &mut st_c, &mut sp_c, &mut tr_c,
            );
            let _ = reconcile_castable_transition_expanded_with_target(
                h_cube.target(false), 1, 0x40, 0x8, 0, true, &mut st_c, &mut sp_c, &mut tr_c,
            );
            let sb = reconcile_castable_transition_expanded_with_target(
                h_cube.target(true), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x40, SPLIT_BEGIN_ONLY, true, &mut st_c, &mut sp_c, &mut tr_c,
            );
            assert_eq!(
                sb,
                CastableBarrierExpandedAction::EmitMany {
                    primary_raw: raw_cube,
                    transitions: vec![(0, 0x4, 0x40), (1, 0x8, 0x40)],
                    need_uav_flush: true,
                }
            );
            assert_eq!(h_cube.primary.load_record_state(0), 0x4);
            assert_eq!(h_cube.primary.load_record_state(1), 0x8);
            let se = reconcile_castable_transition_expanded_with_target(
                h_cube.target(true), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x40, SPLIT_END_ONLY, true, &mut st_c, &mut sp_c, &mut tr_c,
            );
            assert_eq!(
                se,
                CastableBarrierExpandedAction::EmitMany {
                    primary_raw: raw_cube,
                    transitions: vec![(0, 0x4, 0x40), (1, 0x8, 0x40)],
                    need_uav_flush: true,
                }
            );
            for f in 0..6u32 {
                assert_eq!(h_cube.primary.load_record_state(f), 0x40);
            }
            drop(tr_c);
        }
        assert_eq!(h_cube.refs(), 1);
    }

    #[test]
    fn note_primary_subresource_state_preserves_siblings_and_skips_begin_only() {
        let desc = tex2d_desc(2048, 120, 1, 4, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let h = FakePrimaryHarness::new(&desc, 0);
        h.primary.has_alias.store(false, Ordering::Release);
        let raw = h.primary.primary_raw;
        insert_primary_entry(h.primary.clone());

        // Transition mip 0 only before any alias attaches: mips 1..3 must remain COMMON (0).
        note_castable_primary_subresource_state(raw, 0, 0, 8);
        assert_eq!(
            (0..4).map(|m| h.primary.load_record_state(m)).collect::<Vec<_>>(),
            vec![8, 0, 0, 0]
        );
        assert_eq!(
            (0..4).map(|m| h.primary.load_exec_state(m)).collect::<Vec<_>>(),
            vec![8, 0, 0, 0]
        );

        // BEGIN_ONLY on mip 1 must NOT advance committed state yet; END_ONLY commits mip 1 only.
        note_castable_primary_subresource_state(raw, 1, SPLIT_BEGIN_ONLY, 0x40);
        assert_eq!(h.primary.load_record_state(1), 0);
        assert_eq!(h.primary.load_exec_state(1), 0);
        note_castable_primary_subresource_state(raw, 1, SPLIT_END_ONLY, 0x40);
        assert_eq!(
            (0..4).map(|m| h.primary.load_record_state(m)).collect::<Vec<_>>(),
            vec![8, 0x40, 0, 0]
        );
        // Out-of-bounds subresource must be ignored.
        note_castable_primary_subresource_state(raw, 99, 0, 0x80);
        assert_eq!(
            (0..4).map(|m| h.primary.load_record_state(m)).collect::<Vec<_>>(),
            vec![8, 0x40, 0, 0]
        );

        // Once an alias attaches, subsequent note_castable_primary_subresource_state is ignored
        // and the first alias ALL_SUBRESOURCES -> 0x40 expands ONLY mips 0 (8->0x40), 2 (0->0x40), 3 (0->0x40).
        h.primary.has_alias.store(true, Ordering::Release);
        note_castable_primary_subresource_state(raw, 2, 0, 8);
        assert_eq!(h.primary.load_record_state(2), 0);
        let (mut st, mut sp, mut tr) = (HashMap::new(), HashMap::new(), Vec::new());
        unsafe {
            let act = reconcile_castable_transition_expanded_with_target(
                h.target(true), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x40, 0, true, &mut st, &mut sp, &mut tr,
            );
            assert_eq!(
                act,
                CastableBarrierExpandedAction::EmitMany {
                    primary_raw: raw,
                    transitions: vec![(0, 8, 0x40), (2, 0, 0x40), (3, 0, 0x40)],
                    need_uav_flush: true,
                }
            );
            drop(tr);
        }

        forget_castable_primary(raw);
        assert_eq!(h.refs(), 1);
    }

    #[test]
    fn direct_close_ignores_skipped_split_and_normalizes_to_common() {
        let rt_uav = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        // Multi-subresource cubemap: face 0 moves 0 -> RT (0x4), then hits a no-op Skipped BEGIN_ONLY
        // on face 0 AND a Skipped ALL_SUBRESOURCES BEGIN_ONLY -> Direct Close must still emit face 0: 0x4 -> 0!
        let desc_cube = tex2d_desc(128, 128, 6, 1, DXGI_FORMAT_R32_UINT, rt_uav);
        let h_cube = FakePrimaryHarness::new(&desc_cube, 0);
        let (mut st, mut sp, mut tr) = (HashMap::new(), HashMap::new(), Vec::new());
        unsafe {
            let _ = reconcile_castable_transition_expanded_with_target(
                h_cube.target(false), 0, 0, 0x4, 0, true, &mut st, &mut sp, &mut tr,
            );
            let skip_face0 = reconcile_castable_transition_expanded_with_target(
                h_cube.target(false), 0, 0x4, 0x4, SPLIT_BEGIN_ONLY, true, &mut st, &mut sp, &mut tr,
            );
            assert_eq!(skip_face0, CastableBarrierExpandedAction::Skip { need_uav_flush: false });
            assert_eq!(
                sp.get(&list_sub_key(h_cube.primary.primary_raw, 0)),
                Some(&CastableSplitState::Skipped)
            );
            let skip_all = reconcile_castable_transition_expanded_with_target(
                h_cube.target(false), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x10, SPLIT_BEGIN_ONLY, true, &mut st, &mut sp, &mut tr,
            );
            assert_eq!(skip_all, CastableBarrierExpandedAction::Skip { need_uav_flush: false });
            assert_eq!(
                sp.get(&split_map_key(&h_cube.primary, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)),
                Some(&CastableSplitState::Skipped)
            );

            let close = finalize_castable_direct_close(&mut st, &sp, &mut tr);
            let pairs: Vec<(u32, u32)> = close.iter().map(|(_, sub, before)| (*sub, *before)).collect();
            assert_eq!(pairs, vec![(0, 0x4)], "Skipped BEGIN_ONLY must never suppress Direct Close -> COMMON");
            assert_eq!(h_cube.primary.load_record_state(0), 0);
            drop(close);
            drop(tr);
        }
        assert_eq!(h_cube.refs(), 1);

        // Single-subresource primary: 0 -> RT (0x4), then Skipped BEGIN_ONLY -> Direct Close must still emit 0x4 -> 0!
        let desc_1 = tex2d_desc(64, 64, 1, 1, DXGI_FORMAT_R32_UINT, rt_uav);
        let h_1 = FakePrimaryHarness::new(&desc_1, 0);
        let (mut st1, mut sp1, mut tr1) = (HashMap::new(), HashMap::new(), Vec::new());
        unsafe {
            let _ = reconcile_castable_transition_expanded_with_target(
                h_1.target(false), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x4, 0, true, &mut st1, &mut sp1, &mut tr1,
            );
            let skip1 = reconcile_castable_transition_expanded_with_target(
                h_1.target(false), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x4, 0x4, SPLIT_BEGIN_ONLY, true, &mut st1, &mut sp1, &mut tr1,
            );
            assert_eq!(skip1, CastableBarrierExpandedAction::Skip { need_uav_flush: false });
            assert_eq!(sp1.get(&h_1.primary.primary_raw), Some(&CastableSplitState::Skipped));

            let close1 = finalize_castable_direct_close(&mut st1, &sp1, &mut tr1);
            assert_eq!(close1.len(), 1);
            assert_eq!(close1[0].2, 0x4);
            assert_eq!(h_1.primary.load_record_state(0), 0);
            drop(close1);
            drop(tr1);
        }
        assert_eq!(h_1.refs(), 1);
    }

    #[test]
    fn disjoint_subresource_concurrent_commits_do_not_clobber() {
        let desc = tex2d_desc(2048, 120, 1, 4, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let h = FakePrimaryHarness::new(&desc, 0);

        unsafe {
            // Prepare Direct batch touching ONLY sub 0 (0 -> 0x40) and concurrent Compute batch
            // touching ONLY sub 1 (0 -> 0x8) before either commits.
            let (mut st_d, mut sp_d, mut tr_d) = (HashMap::new(), HashMap::new(), Vec::new());
            let (mut st_c, mut sp_c, mut tr_c) = (HashMap::new(), HashMap::new(), Vec::new());
            let _ = reconcile_castable_transition_expanded_with_target(
                h.target(false), 0, 0, 0x40, 0, true, &mut st_d, &mut sp_d, &mut tr_d,
            );
            let _ = reconcile_castable_transition_expanded_with_target(
                h.target(false), 1, 0, 0x8, 0, false, &mut st_c, &mut sp_c, &mut tr_c,
            );

            // Order 1: Direct commits first, then Compute commits.
            let mut carried_d = HashMap::new();
            let mut carried_c = HashMap::new();
            apply_carried_after_list(&tr_d, &mut carried_d);
            apply_carried_after_list(&tr_c, &mut carried_c);
            commit_carried_states(carried_d.into_values().collect());
            commit_carried_states(carried_c.into_values().collect());
            assert_eq!(
                (0..4).map(|m| h.primary.load_exec_state(m)).collect::<Vec<_>>(),
                vec![0x40, 0x8, 0, 0],
                "Compute commit on sub 1 must not clobber Direct commit on sub 0"
            );

            // Order 2: Reset exec_states, Compute commits first, then Direct commits.
            h.primary.store_exec_state(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0);
            let mut carried_d2 = HashMap::new();
            let mut carried_c2 = HashMap::new();
            apply_carried_after_list(&tr_d, &mut carried_d2);
            apply_carried_after_list(&tr_c, &mut carried_c2);
            commit_carried_states(carried_c2.into_values().collect());
            commit_carried_states(carried_d2.into_values().collect());
            assert_eq!(
                (0..4).map(|m| h.primary.load_exec_state(m)).collect::<Vec<_>>(),
                vec![0x40, 0x8, 0, 0],
                "Direct commit on sub 0 must not clobber Compute commit on sub 1"
            );

            drop(tr_d);
            drop(tr_c);
        }

        assert_eq!(h.refs(), 1);
    }

    #[test]
    fn multisub_mixed_all_then_per_sub_preserves_first_expected_before_and_coalesces_uniform_fixup() {
        let desc = tex2d_desc(2048, 120, 1, 4, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let h = FakePrimaryHarness::new(&desc, 0);
        let (mut st, mut sp, mut tr) = (HashMap::new(), HashMap::new(), Vec::new());

        unsafe {
            // List L does ALL_SUBRESOURCES 0 -> 8, then mip 1: 8 -> 0x40, mip 3: 8 -> 0x40.
            let _ = reconcile_castable_transition_with_target(
                h.target(false), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 8, 0, true, &mut st, &mut sp, &mut tr,
            );
            let _ = reconcile_castable_transition_with_target(
                h.target(true), 1, 8, 0x40, 0, true, &mut st, &mut sp, &mut tr,
            );
            let _ = reconcile_castable_transition_with_target(
                h.target(true), 3, 8, 0x40, 0, true, &mut st, &mut sp, &mut tr,
            );

            let multi = tr[0].multi.as_ref().unwrap();
            assert_eq!(multi.expected_before, vec![Some(0), Some(0), Some(0), Some(0)]);
            assert_eq!(multi.final_after, vec![Some(8), Some(0x40), Some(8), Some(0x40)]);

            // If actual GPU exec_state was uniformly 0x40 before list L, submit fixup coalesces into
            // ONE ALL_SUBRESOURCES 0x40 -> 0 barrier!
            h.primary.store_exec_state(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x40);
            let carried = HashMap::new();
            let (fixups, need_uav) = compute_fixups_for_list(&tr, &carried, true);
            assert!(!need_uav);
            assert_eq!(fixups.len(), 1);
            assert_eq!((fixups[0].1, fixups[0].2, fixups[0].3), (D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x40, 0));
            drop(fixups);
            drop(tr);
        }

        assert_eq!(h.refs(), 1);
    }

    #[test]
    fn multisub_castable_primary_bypasses_last_before_first_alias_and_avoids_stale_initial_state() {
        // Fake COM resource whose `GetDesc()` returns `2048x120 mips=4` so `barrier_groups::plan_barriers`
        // can inspect its shape directly.
        #[repr(C)]
        struct FakeDescRes {
            vt: *const usize,
            refs: AtomicUsize,
            desc: D3D12_RESOURCE_DESC,
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*(this as *mut FakeDescRes)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            ((*(this as *mut FakeDescRes)).refs.fetch_sub(1, Ordering::SeqCst) - 1) as u32
        }
        unsafe extern "system" fn get_desc(
            this: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write((*(this as *const FakeDescRes)).desc);
            out
        }
        let mut vt = Box::new([0usize; 16]);
        vt[1] = add_ref as usize;
        vt[2] = release as usize;
        vt[10] = get_desc as usize;

        let desc4 = tex2d_desc(2048, 120, 1, 4, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let obj = Box::new(FakeDescRes {
            vt: vt.as_ptr(),
            refs: AtomicUsize::new(1),
            desc: desc4,
        });
        let raw = &*obj as *const FakeDescRes as usize;
        let ptr = raw as *mut c_void;
        super::super::super::barrier_groups::forget(raw);

        unsafe {
            let res_ref = ID3D12Resource::from_raw_borrowed(&ptr).unwrap();
            register_castable_primary_with_override(0x7E57_C100, 0x7900_0000, &desc4, 0, false, res_ref, CASTABLE_32);

            // Even BEFORE any alias attaches (`has_alias == false`, `override_initial_common == false`),
            // a registered multi-subresource castable primary MUST bypass scalar `#146 LAST[P]` collapsing
            // and resolve through `castable_barrier_target`.
            assert!(is_multisub_castable_alias(raw), "multi-sub primary must bypass LAST even before first alias");
            assert!(is_castable_alias_or_primary(raw));
            assert_eq!(castable_primary_initial_state(raw), Some(0));
            let target0 = castable_barrier_target(raw).expect("multi-sub primary must reconcile before first alias");
            assert!(!target0.0.has_alias.load(Ordering::Acquire));
            drop(target0);

            // Sequentially run `#146` `LayoutBefore=UNDEFINED -> UNORDERED_ACCESS` on mips 0, 1, 2, 3.
            // Mip 0 sets scalar `LAST[P] = Some(UAV)`; mips 1..3 MUST still emit transitions (never dropped!)
            // and reconcile each mip from COMMON (0) -> UAV (8).
            let (mut list_state, mut pending_splits, mut list_tr) = (HashMap::new(), HashMap::new(), Vec::new());
            for mip in 0..4u32 {
                let tb = D3D12_TEXTURE_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC(0x100),
                    SyncAfter: D3D12_BARRIER_SYNC(0x100),
                    AccessBefore: D3D12_BARRIER_ACCESS(0x8000_0000u32 as i32),
                    AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    LayoutBefore: D3D12_BARRIER_LAYOUT(0xFFFF_FFFFu32 as i32), // UNDEFINED
                    LayoutAfter: D3D12_BARRIER_LAYOUT(3),                      // UNORDERED_ACCESS
                    pResource: std::mem::ManuallyDrop::new(Some(ID3D12Resource::from_raw(ptr))),
                    Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                        IndexOrFirstMipLevel: mip,
                        NumMipLevels: 0,
                        ..Default::default()
                    },
                    Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
                };
                let grp = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_TEXTURE,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb },
                };
                let plan = super::super::super::barrier_groups::plan_barriers(
                    1,
                    &grp as *const _ as *const c_void,
                    true,
                );
                assert_eq!(
                    plan.transitions.len(),
                    1,
                    "mip {mip} must NOT be dropped by scalar LAST[P] collapsing before first alias"
                );
                let w = plan.transitions[0];
                assert_eq!(w[4], mip, "emitted transition must target exact mip {mip}");
                let target = castable_barrier_target(raw).expect("castable target");
                let act = reconcile_castable_transition_expanded_with_target(
                    target, w[4], w[5], w[6], w[1], true, &mut list_state, &mut pending_splits, &mut list_tr,
                );
                assert_eq!(
                    act,
                    CastableBarrierExpandedAction::Emit {
                        primary_raw: raw,
                        before: 0,
                        after: 8,
                        need_uav_flush: true,
                    },
                    "mip {mip} must reconcile from its true initial state COMMON (0) -> UAV (8)"
                );
            }
            // After transitioning mip 0 to UAV (8), `castable_primary_initial_state` must report live
            // state 8 rather than stale creation-time `initial_state` 0.
            assert_eq!(castable_primary_initial_state(raw), Some(8));
            drop(list_tr);
        }
        forget_castable_primary(raw);
        super::super::super::barrier_groups::forget(raw);
        assert_eq!(obj.refs.load(Ordering::SeqCst), 1);

        // Single-subresource primary: legacy transition via `note_castable_primary_subresource_state`
        // updates `castable_primary_initial_state` so `#146` never sees stale `initial_state`.
        let desc1 = tex2d_desc(64, 64, 1, 1, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let obj1 = Box::new(FakeDescRes {
            vt: vt.as_ptr(),
            refs: AtomicUsize::new(1),
            desc: desc1,
        });
        let raw1 = &*obj1 as *const FakeDescRes as usize;
        let ptr1 = raw1 as *mut c_void;
        unsafe {
            let res1 = ID3D12Resource::from_raw_borrowed(&ptr1).unwrap();
            register_castable_primary_with_override(0x7E57_C101, 0x7910_0000, &desc1, 0, false, res1, CASTABLE_32);
            assert!(!is_multisub_castable_alias(raw1));
            assert_eq!(castable_primary_initial_state(raw1), Some(0));
            note_castable_primary_subresource_state(raw1, 0, 0, 8);
            assert_eq!(
                castable_primary_initial_state(raw1),
                Some(8),
                "castable_primary_initial_state must return live post-legacy-transition state, not stale initial_state"
            );
        }
        forget_castable_primary(raw1);
        assert_eq!(obj1.refs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn forget_last_alias_keeps_any_castable_alias_true_while_multisub_primary_lives() {
        #[repr(C)]
        struct FakeRes {
            vt: *const usize,
            refs: AtomicUsize,
            desc: D3D12_RESOURCE_DESC,
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*(this as *const FakeRes)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            (*(this as *const FakeRes)).refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1
        }
        unsafe extern "system" fn get_desc(
            this: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write((*(this as *const FakeRes)).desc);
            out
        }

        let mut vt = Box::new([0usize; 16]);
        vt[1] = add_ref as usize;
        vt[2] = release as usize;
        vt[10] = get_desc as usize;

        let multi_desc = tex2d_desc(
            2048,
            120,
            1,
            4,
            DXGI_FORMAT_R32_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let multi_obj = Box::new(FakeRes {
            vt: vt.as_ptr(),
            refs: AtomicUsize::new(1),
            desc: multi_desc,
        });
        let multi_raw = &*multi_obj as *const FakeRes as usize;
        let multi_ptr = multi_raw as *mut c_void;

        let single_desc = tex2d_desc(
            64,
            64,
            1,
            1,
            DXGI_FORMAT_R32_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let single_obj = Box::new(FakeRes {
            vt: vt.as_ptr(),
            refs: AtomicUsize::new(1),
            desc: single_desc,
        });
        let single_raw = &*single_obj as *const FakeRes as usize;
        let single_ptr = single_raw as *mut c_void;

        let override_obj = Box::new(FakeRes {
            vt: vt.as_ptr(),
            refs: AtomicUsize::new(1),
            desc: single_desc,
        });
        let override_raw = &*override_obj as *const FakeRes as usize;
        let override_ptr = override_raw as *mut c_void;

        let alias_raw = 0x7E57_FA11_0001usize;

        unsafe {
            let multi_res = ID3D12Resource::from_raw_borrowed(&multi_ptr).unwrap();
            let single_res = ID3D12Resource::from_raw_borrowed(&single_ptr).unwrap();
            let override_res = ID3D12Resource::from_raw_borrowed(&override_ptr).unwrap();

            register_castable_primary_with_override(
                0x7E57_C200,
                0x7920_0000,
                &multi_desc,
                0,
                false,
                multi_res,
                CASTABLE_32,
            );
            register_castable_primary_with_override(
                0x7E57_C200,
                0x7921_0000,
                &single_desc,
                0,
                false,
                single_res,
                CASTABLE_32,
            );
            register_castable_primary_with_override(
                0x7E57_C200,
                0x7922_0000,
                &single_desc,
                0,
                true,
                override_res,
                CASTABLE_32,
            );

            assert!(any_castable_alias());
            assert!(any_castable_multisub());
            assert!(is_multisub_castable_alias(multi_raw));
            assert!(!is_multisub_castable_alias(single_raw));
            assert!(castable_barrier_target(multi_raw).is_some());
            assert!(castable_barrier_target(override_raw).is_some());

            // Attach an alias on `single_raw`, then release that last alias via `forget_castable_alias`.
            let single_primary = CASTABLE_RES
                .read(single_raw, |e| e.primary.clone())
                .flatten()
                .unwrap();
            insert_alias_entry(
                alias_raw,
                CastableAliasInfo {
                    primary: single_primary.clone(),
                    primary_res: single_res.clone(),
                    alias_format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                },
            );
            mark_primary_has_alias(&single_primary);
            forget_castable_alias(alias_raw);

            // Releasing the last alias MUST keep `any_castable_alias()` true while the
            // multi-subresource (or override_initial_common) primary stays live!
            assert!(
                any_castable_alias(),
                "forget_castable_alias must not clear CASTABLE_TRACKED_COUNT while a multi-sub primary is live"
            );
            assert!(
                any_castable_multisub(),
                "CASTABLE_MULTISUB_COUNT must stay non-zero while a multi-sub primary is live"
            );
            assert!(is_multisub_castable_alias(multi_raw));
            assert!(
                castable_barrier_target(multi_raw).is_some(),
                "multi-sub primary must still resolve via castable_barrier_target after last alias is forgotten"
            );
            assert!(
                castable_barrier_target(override_raw).is_some(),
                "override_initial_common primary must still resolve after last alias is forgotten"
            );

            // Releasing the multi-sub primary cleans up cleanly while leaving `override_raw` tracked.
            forget_castable_primary(multi_raw);
            assert!(!is_multisub_castable_alias(multi_raw));
            assert!(castable_barrier_target(multi_raw).is_none());
            assert!(
                any_castable_alias(),
                "CASTABLE_ANY_ALIAS must remain true while override_initial_common primary is still live"
            );
            assert!(castable_barrier_target(override_raw).is_some());
        }

        forget_castable_primary(single_raw);
        forget_castable_primary(override_raw);
        assert_eq!(multi_obj.refs.load(Ordering::SeqCst), 1);
        assert_eq!(single_obj.refs.load(Ordering::SeqCst), 1);
        assert_eq!(override_obj.refs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn fixup_pool_reuses_completed_lists_enforces_cap_and_drains_cleanly() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

        let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let dev_raw = dev.as_raw() as usize;
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        drain_fixup_pool_for_device(dev_raw);

        unsafe {
            // 1. Acquire a fixup (allocator, list), close it, and retain against an in-flight receipt.
            let (alloc1, list1) = acquire_fixup_list(&dev, ty).expect("acquire first fixup");
            let first_ptrs = (alloc1.as_raw() as usize, list1.as_raw() as usize);
            list1.Close().expect("close list1");
            let (receipt1, done1) = crate::hle::d3d12x::alloc_pool::submission_receipt_for_test(0, 1);
            retain_fixups(dev_raw, ty, vec![(alloc1, list1)], receipt1);

            // While receipt1 is incomplete, acquiring again MUST NOT reuse first_ptrs.
            let (alloc2, list2) = acquire_fixup_list(&dev, ty).expect("acquire second fixup");
            let second_ptrs = (alloc2.as_raw() as usize, list2.as_raw() as usize);
            assert_ne!(second_ptrs, first_ptrs, "in-flight fixup pair must not be reused before GPU completion");
            list2.Close().expect("close list2");
            let (receipt2, done2) = crate::hle::d3d12x::alloc_pool::submission_receipt_for_test(0, 1);
            retain_fixups(dev_raw, ty, vec![(alloc2, list2)], receipt2);

            // 2. Completing receipt1 allows the next acquire to recycle the exact same (alloc1, list1).
            done1.store(1, Ordering::Release);
            let (reused_alloc, reused_list) = acquire_fixup_list(&dev, ty).expect("acquire recycled fixup");
            assert_eq!(
                (reused_alloc.as_raw() as usize, reused_list.as_raw() as usize),
                first_ptrs,
                "completed fixup allocator+list must be recycled from FIXUP_POOL"
            );
            reused_list.Close().expect("close reused list");

            // 3. Enforce per-bucket cap (FIXUP_POOL_CAP_PER_BUCKET): retaining > cap completed
            //    pairs retains at most FIXUP_POOL_CAP_PER_BUCKET entries in `free`.
            done2.store(1, Ordering::Release);
            let (done_r, done_f) = crate::hle::d3d12x::alloc_pool::submission_receipt_for_test(1, 1);
            done_f.store(1, Ordering::Release);
            let mut batch = vec![(reused_alloc, reused_list)];
            for _ in 0..(FIXUP_POOL_CAP_PER_BUCKET + 2) {
                let (a, l) = acquire_fixup_list(&dev, ty).expect("acquire cap test");
                l.Close().expect("close cap test");
                batch.push((a, l));
            }
            retain_fixups(dev_raw, ty, batch, done_r);
            // Trigger reap via drain check: check free count for this bucket never exceeds cap.
            let free_count_before_drain = {
                let mut g = FIXUP_POOL.lock().unwrap();
                let pool = g.as_mut().unwrap();
                let _overflow = pool.reap_completed();
                pool.free.iter().filter(|e| e.dev_raw == dev_raw && e.queue_type == ty).count()
            };
            assert_eq!(free_count_before_drain, FIXUP_POOL_CAP_PER_BUCKET);

            // 4. Device drain drops all idle pooled entries for `dev_raw` cleanly.
            let drained = drain_fixup_pool_for_device(dev_raw);
            assert_eq!(drained, FIXUP_POOL_CAP_PER_BUCKET);
            assert_eq!(drain_fixup_pool_for_device(dev_raw), 0);
        }
    }

    #[test]
    fn sharded_castable_gen_bumps_on_register_attach_note_and_forget() {
        let desc1 = tex2d_desc(64, 64, 1, 1, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let h = FakePrimaryHarness::new(&desc1, 0);
        h.primary.has_alias.store(false, Ordering::Release);
        let raw = h.primary.primary_raw;
        let alias_raw = 0x7E57_CA57_1234usize;

        unsafe {
            let res_ref = ID3D12Resource::from_raw_borrowed(&(raw as *mut c_void)).unwrap().clone();
            let g0 = castable_gen(raw);
            register_castable_primary_with_override(0x7E57_D100, 0x7A00_0000, &desc1, 0, false, &res_ref, CASTABLE_32);
            let (info1, g1) = castable_barrier_info_and_gen(raw);
            assert_eq!(castable_barrier_info(raw), info1);
            assert!(g1 > g0, "register must bump CASTABLE_GEN");
            assert_eq!(info1.primary_raw, raw);
            assert!(info1.needs_state_note);
            assert!(!info1.needs_barrier_target);
            assert!(!info1.is_multisub);
            assert_eq!(castable_primary_initial_state(raw), Some(0));

            // Subresource-0 legacy state note updates live initial state without thrashing CASTABLE_GEN.
            // (the shard's other resources move it too: a test that runs meanwhile can do it once,
            // the note itself would every time)
            let mut g2 = g1;
            let kept = (0..100u32).any(|i| {
                let before = castable_gen(raw);
                let state = if i % 2 == 0 { 8 } else { 0 };
                note_castable_primary_subresource_state(raw, 0, 0, state);
                assert_eq!(castable_primary_initial_state(raw), Some(state));
                let (info2, after) = castable_barrier_info_and_gen(raw);
                assert_eq!(info2, info1);
                g2 = after;
                after == before
            });
            assert!(kept, "a state note must not bump CASTABLE_GEN");

            // Attaching an alias updates both alias shard and primary shard generations.
            let p_arc = CASTABLE_RES.read(raw, |e| e.primary.clone()).flatten().unwrap();
            let ga0 = castable_gen(alias_raw);
            insert_alias_entry(
                alias_raw,
                CastableAliasInfo {
                    primary: p_arc.clone(),
                    primary_res: res_ref,
                    alias_format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                },
            );
            mark_primary_has_alias(&p_arc);
            let (ainfo, ga1) = castable_barrier_info_and_gen(alias_raw);
            let (info3, g3) = castable_barrier_info_and_gen(raw);
            assert!(ga1 > ga0, "alias insert must bump alias shard CASTABLE_GEN");
            assert!(g3 > g2, "alias attachment must bump primary shard CASTABLE_GEN");
            assert_eq!(ainfo.primary_raw, raw);
            assert!(ainfo.needs_barrier_target);
            assert!(!info3.needs_state_note);
            assert!(info3.needs_barrier_target);

            // Forgetting alias & primary bumps their shards and clears CastableBarrierInfo.
            forget_castable_alias(alias_raw);
            let (ainfo2, ga2) = castable_barrier_info_and_gen(alias_raw);
            assert!(ga2 > ga1, "forget_castable_alias must bump alias shard CASTABLE_GEN");
            assert_eq!(ainfo2, CastableBarrierInfo::default());

            forget_castable_primary(raw);
            let (info4, g4) = castable_barrier_info_and_gen(raw);
            assert!(g4 > g3, "forget_castable_primary must bump primary shard CASTABLE_GEN");
            assert_eq!(info4, CastableBarrierInfo::default());
        }
        assert_eq!(h.refs(), 1);
    }

    #[test]
    fn non_begin_skip_records_state_assertion_for_pre_list_fixup_after_direct_close() {
        let rt_uav = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        // 1. Single-subresource primary:
        //    List A moves COMMON (0) -> PIXEL_SHADER_RESOURCE (0x80). Before List A closes, List B
        //    records a non-`is_begin` `Skip` (`0x80 -> 0x80`). List A then closes (normalizing
        //    `0x80 -> COMMON`) and commits `exec_state = COMMON`. List B MUST have recorded a
        //    state-assertion `CastableListTransition` so submit-time fixup transitions `0 -> 0x80`.
        let desc1 = tex2d_desc(128, 128, 1, 1, DXGI_FORMAT_R32_UINT, rt_uav);
        let h1 = FakePrimaryHarness::new(&desc1, 0);
        unsafe {
            let (mut st_a, mut sp_a, mut tr_a) = (HashMap::new(), HashMap::new(), Vec::new());
            let (mut st_b, mut sp_b, mut tr_b) = (HashMap::new(), HashMap::new(), Vec::new());
            let (mut st_s, mut sp_s, mut tr_s) = (HashMap::new(), HashMap::new(), Vec::new());

            let act_a = reconcile_castable_transition_expanded_with_target(
                h1.target(false), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x80, 0, true,
                &mut st_a, &mut sp_a, &mut tr_a,
            );
            assert!(matches!(act_a, CastableBarrierExpandedAction::Emit { before: 0, after: 0x80, .. }));

            // Control: `SPLIT_BEGIN_ONLY` Skip must NOT emit a state-assertion transition.
            let act_split = reconcile_castable_transition_expanded_with_target(
                h1.target(true), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x80, 0x80, SPLIT_BEGIN_ONLY, true,
                &mut st_s, &mut sp_s, &mut tr_s,
            );
            assert_eq!(act_split, CastableBarrierExpandedAction::Skip { need_uav_flush: false });
            assert!(tr_s.is_empty());

            // Non-`is_begin` Skip on List B MUST emit a state-assertion `(0x80 -> 0x80)` entry.
            let act_b = reconcile_castable_transition_expanded_with_target(
                h1.target(true), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x80, 0x80, 0, true,
                &mut st_b, &mut sp_b, &mut tr_b,
            );
            assert_eq!(act_b, CastableBarrierExpandedAction::Skip { need_uav_flush: false });
            assert_eq!(tr_b.len(), 1);
            assert_eq!((tr_b[0].expected_before, tr_b[0].final_after), (0x80, 0x80));

            // List A closes and resets the resource back to COMMON (0).
            let close_a = finalize_castable_direct_close(&mut st_a, &sp_a, &mut tr_a);
            assert_eq!(close_a.len(), 1);
            assert_eq!(close_a[0].2, 0x80);
            let mut carried = HashMap::new();
            apply_carried_after_list(&tr_a, &mut carried);

            // Submit-time fixup for List B sees `actual = COMMON (0) != expected_before = 0x80`.
            let (fixups_b, need_uav_b) = compute_fixups_for_list(&tr_b, &carried, true);
            assert!(!need_uav_b);
            assert_eq!(fixups_b.len(), 1);
            assert_eq!((fixups_b[0].2, fixups_b[0].3), (0, 0x80));

            drop(fixups_b);
            drop(close_a);
            drop(carried);
            drop(tr_a);
            drop(tr_b);
            drop(tr_s);
        }
        assert_eq!(h1.refs(), 1);

        // 2. Multi-subresource `ALL_SUBRESOURCES` non-`is_begin` Skip:
        //    List A transitions all 4 mips `0 -> 0x80`, List B hits `ALL_SUBRESOURCES` Skip `0x80 -> 0x80`,
        //    List A closes back to COMMON (0), and submit-time fixup for List B emits ONE coalesced
        //    `ALL_SUBRESOURCES 0 -> 0x80` pre-list fixup.
        let desc4 = tex2d_desc(256, 256, 1, 4, DXGI_FORMAT_R32_UINT, rt_uav);
        let h4 = FakePrimaryHarness::new(&desc4, 0);
        unsafe {
            let (mut st_a, mut sp_a, mut tr_a) = (HashMap::new(), HashMap::new(), Vec::new());
            let (mut st_b, mut sp_b, mut tr_b) = (HashMap::new(), HashMap::new(), Vec::new());

            let _ = reconcile_castable_transition_expanded_with_target(
                h4.target(false), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x80, 0, true,
                &mut st_a, &mut sp_a, &mut tr_a,
            );
            let act_b = reconcile_castable_transition_expanded_with_target(
                h4.target(true), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0x80, 0x80, 0, true,
                &mut st_b, &mut sp_b, &mut tr_b,
            );
            assert_eq!(act_b, CastableBarrierExpandedAction::Skip { need_uav_flush: false });
            assert_eq!(tr_b.len(), 1);
            let multi = tr_b[0].multi.as_ref().expect("multi-sub state assertion");
            assert_eq!(multi.expected_before, vec![Some(0x80); 4]);
            assert_eq!(multi.final_after, vec![Some(0x80); 4]);

            let close_a = finalize_castable_direct_close(&mut st_a, &sp_a, &mut tr_a);
            assert_eq!(close_a.len(), 1);
            let mut carried = HashMap::new();
            apply_carried_after_list(&tr_a, &mut carried);

            let (fixups_b, need_uav_b) = compute_fixups_for_list(&tr_b, &carried, true);
            assert!(!need_uav_b);
            assert_eq!(fixups_b.len(), 1);
            assert_eq!(
                (fixups_b[0].1, fixups_b[0].2, fixups_b[0].3),
                (D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x80)
            );

            drop(fixups_b);
            drop(close_a);
            drop(carried);
            drop(tr_a);
            drop(tr_b);
        }
        assert_eq!(h4.refs(), 1);
    }

    #[test]
    fn fixup_pool_cap_tightens_under_wine() {
        assert_eq!(fixup_pool_cap_for(false), FIXUP_POOL_CAP_PER_BUCKET);
        assert_eq!(fixup_pool_cap_for(false), 8);
        assert_eq!(fixup_pool_cap_for(true), WINE_FIXUP_POOL_CAP_PER_BUCKET);
        assert_eq!(fixup_pool_cap_for(true), 2);
    }
}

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
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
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
            "D3D12.X: castable alias skipped for multi-subresource texture at {va:#x}: dim={} {}x{}x{} mips={mips} array={array} fmt {} flags {:#x}",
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
/// Currently restricted to single-subresource textures (`mips == 1` and `array_slices == 1`) so
/// scalar state tracking is exact across all barrier transitions.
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
        if mips > 1 || array_slices > 1 {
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
}

/// Whether `desc` on `dev` can register as a single-resource castable primary (used by
/// `vram/placement.rs` so non-castable misaligned textures still fall back to arena sharing).
pub(in crate::hle::d3d12x) unsafe fn castable_primary_eligible(
    dev: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
) -> bool {
    if !castable_alias_enabled() || !relaxed_format_casting_supported(dev) {
        return false;
    }
    if castable_family_for_format(desc.Format).is_none() {
        return false;
    }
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
    mips == 1 && array_slices == 1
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
    /// Set true once at least one castable alias redirects to this primary.
    pub(in crate::hle::d3d12x) has_alias: AtomicBool,
    /// True when creation promoted a non-compute-legal initial state (e.g. `RENDER_TARGET`) to
    /// `COMMON (0)` so the primary starts compute-legal by induction; forces barrier reconciliation
    /// even before the first alias attaches so legacy transitions from the title's state match PC.
    override_initial_common: bool,
    /// Last recorded resource state (best-effort default for a new command list).
    pub(in crate::hle::d3d12x) record_state: AtomicU32,
    /// Last GPU-submitted resource state (authoritative at `ExecuteCommandLists` time).
    pub(in crate::hle::d3d12x) exec_state: AtomicU32,
    generation: u64,
}

unsafe impl Send for CastablePrimary {}
unsafe impl Sync for CastablePrimary {}

#[derive(Clone)]
struct CastableAliasInfo {
    primary: Arc<CastablePrimary>,
    primary_res: ID3D12Resource,
    alias_format: DXGI_FORMAT,
}

/// Split-barrier tracking for a single-subresource castable primary on one recording list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum CastableSplitState {
    Emitted { before: u32, after: u32 },
    Skipped,
}

struct CastableRegistry {
    by_key: HashMap<CastablePrimaryKey, Arc<CastablePrimary>>,
    by_primary_raw: HashMap<usize, Arc<CastablePrimary>>,
    by_alias_raw: HashMap<usize, CastableAliasInfo>,
    next_gen: u64,
}

impl Default for CastableRegistry {
    fn default() -> Self {
        Self {
            by_key: HashMap::new(),
            by_primary_raw: HashMap::new(),
            by_alias_raw: HashMap::new(),
            next_gen: 1,
        }
    }
}

static CASTABLE_REG: Mutex<Option<CastableRegistry>> = Mutex::new(None);
/// O(1) fast-path gate: false until the first castable primary is registered.
static CASTABLE_ANY_PRIMARY: AtomicBool = AtomicBool::new(false);
/// O(1) fast-path gate: false until the first castable alias is created.
static CASTABLE_ANY_ALIAS: AtomicBool = AtomicBool::new(false);
/// Per-device 64 KiB placeholder heap for zero-VRAM alias handles (never touched by the GPU).
static CASTABLE_PLACEHOLDER_HEAPS: Mutex<Option<HashMap<usize, ID3D12Heap>>> = Mutex::new(None);

#[derive(Clone)]
pub(in crate::hle::d3d12x) struct CastableListTransition {
    pub(in crate::hle::d3d12x) primary: Arc<CastablePrimary>,
    pub(in crate::hle::d3d12x) primary_res: ID3D12Resource,
    pub(in crate::hle::d3d12x) sub: u32,
    pub(in crate::hle::d3d12x) expected_before: u32,
    pub(in crate::hle::d3d12x) final_after: u32,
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
    let entry = {
        let mut g = CASTABLE_REG.lock().unwrap();
        let reg = g.get_or_insert_with(CastableRegistry::default);
        let generation = reg.next_gen;
        reg.next_gen = reg.next_gen.wrapping_add(1).max(1);
        let entry = Arc::new(CastablePrimary {
            primary_raw,
            key,
            format: desc.Format,
            flags: desc.Flags.0 as u32,
            castable_formats,
            initial_state,
            has_alias: AtomicBool::new(false),
            override_initial_common,
            record_state: AtomicU32::new(initial_state),
            exec_state: AtomicU32::new(initial_state),
            generation,
        });
        reg.by_key.insert(key, entry.clone());
        reg.by_primary_raw.insert(primary_raw, entry.clone());
        CASTABLE_ANY_PRIMARY.store(true, Ordering::Release);
        if override_initial_common {
            CASTABLE_ANY_ALIAS.store(true, Ordering::Release);
        }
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
                    if entry.prefer_committed {
                        DEFERRED_SMALL_STATS[0].fetch_sub(1, Ordering::Relaxed);
                        DEFERRED_SMALL_STATS[5].fetch_sub(entry.deferred_bytes, Ordering::Relaxed);
                    } else {
                        DEFERRED_STATS[0].fetch_sub(1, Ordering::Relaxed);
                    }
                    record_texel_remove(&entry.texels);
                    entry.texels = None;
                    entry.prefer_committed = false;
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
    primary.has_alias.store(true, Ordering::Release);
    {
        let mut g = CASTABLE_REG.lock().unwrap();
        let reg = g.get_or_insert_with(CastableRegistry::default);
        for &(placeholder_raw, alias_format, _, _) in &attached {
            reg.by_alias_raw.insert(
                placeholder_raw,
                CastableAliasInfo {
                    primary: primary.clone(),
                    primary_res: primary_res.clone(),
                    alias_format,
                },
            );
        }
        CASTABLE_ANY_ALIAS.store(true, Ordering::Release);
    }
    for (placeholder_raw, alias_fmt, desc, has_srvs) in attached {
        // Remove the placeholder from `PLACED_TEXTURES` and `placements` so it cannot supersede
        // `primary` on shared pages.
        if let Some(textures) = PLACED_TEXTURES.lock().unwrap().as_mut() {
            textures.remove(&placeholder_raw);
        }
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

/// Forget a released primary from `CASTABLE_REG` (generation-safe: never evicts a newer primary
/// created later at the same VA). Any live aliases keep their own strong `ID3D12Resource` clone.
pub(in crate::hle::d3d12x) fn forget_castable_primary(primary_raw: usize) {
    if primary_raw == 0 || !CASTABLE_ANY_PRIMARY.load(Ordering::Acquire) {
        return;
    }
    let removed = {
        let mut g = CASTABLE_REG.lock().unwrap();
        let Some(reg) = g.as_mut() else { return };
        let Some(entry) = reg.by_primary_raw.remove(&primary_raw) else { return };
        if reg
            .by_key
            .get(&entry.key)
            .is_some_and(|cur| cur.generation == entry.generation)
        {
            reg.by_key.remove(&entry.key);
        }
        if reg.by_primary_raw.is_empty() && reg.by_key.is_empty() {
            CASTABLE_ANY_PRIMARY.store(false, Ordering::Release);
        }
        entry
    };
    drop(removed);
}

pub(super) fn forget_castable_alias(alias_raw: usize) {
    if alias_raw == 0 || !CASTABLE_ANY_ALIAS.load(Ordering::Acquire) {
        return;
    }
    let removed = {
        let mut g = CASTABLE_REG.lock().unwrap();
        let Some(reg) = g.as_mut() else { return };
        let entry = reg.by_alias_raw.remove(&alias_raw);
        if reg.by_alias_raw.is_empty() {
            CASTABLE_ANY_ALIAS.store(false, Ordering::Release);
        }
        entry
    };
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
    if !CASTABLE_ANY_PRIMARY.load(Ordering::Acquire) {
        return None;
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    let dev_key = dev.as_raw() as usize;
    let va = canonical_va(va);
    let key = CastablePrimaryKey::from_desc(dev_key, va, desc)?;
    let (primary, primary_res) = {
        let g = CASTABLE_REG.lock().unwrap();
        let p = g.as_ref()?.by_key.get(&key)?.clone();
        // Acquire a strong COM reference while `CASTABLE_REG` guarantees `p.primary_raw` has not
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
    primary.has_alias.store(true, Ordering::Release);
    {
        let mut g = CASTABLE_REG.lock().unwrap();
        let reg = g.get_or_insert_with(CastableRegistry::default);
        reg.by_alias_raw.insert(
            placeholder_raw,
            CastableAliasInfo {
                primary: primary.clone(),
                primary_res: primary_res.clone(),
                alias_format: desc.Format,
            },
        );
        CASTABLE_ANY_ALIAS.store(true, Ordering::Release);
    }
    lock_deferred()
        .get_or_insert_with(HashMap::new)
        .insert(
            placeholder_raw,
            DeferredEntry {
                dev_key,
                va,
                desc: *desc,
                initial_state: state,
                console_bytes: None,
                placeholder_array: 1,
                prefer_committed: false,
                is_castable_alias: true,
                deferred_bytes: 0,
                committed_bytes: 0,
                materialized: Some(primary_res),
                materialized_reserved: false,
                materialized_l0: false,
                texels: None,
                touch_mask: 0,
                min_srv_mip: None,
                whole_upload_due: false,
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
    CASTABLE_ANY_ALIAS.load(Ordering::Acquire)
}

/// Non-blocking check whether `resource` is a castable alias or a castable primary with a live alias.
/// Returns `None` on lock contention so callers can conservatively treat the resource as aliased.
pub(super) fn try_is_castable_alias_or_aliased_primary(resource: usize) -> Option<bool> {
    if resource == 0 || !any_castable_alias() {
        return Some(false);
    }
    let g = CASTABLE_REG.try_lock().ok()?;
    let aliased = g.as_ref().is_some_and(|reg| {
        reg.by_alias_raw.contains_key(&resource)
            || reg
                .by_primary_raw
                .get(&resource)
                .is_some_and(|p| p.has_alias.load(Ordering::Acquire))
    });
    Some(aliased)
}

#[cfg(test)]
pub(super) fn is_castable_primary_registered(primary_raw: usize) -> bool {
    CASTABLE_REG
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|r| r.by_primary_raw.contains_key(&primary_raw))
}

/// Alias view format for NULL / `DXGI_FORMAT_UNKNOWN` SRV/RTV descriptors on a castable alias.
pub(in crate::hle::d3d12x) fn castable_alias_format(resource: usize) -> Option<u32> {
    if resource == 0 || !any_castable_alias() {
        return None;
    }
    CASTABLE_REG
        .lock()
        .unwrap()
        .as_ref()?
        .by_alias_raw
        .get(&resource)
        .map(|info| info.alias_format.0 as u32)
}

/// Primary resource format behind a castable alias (for rewriting `CopyTextureRegion` footprints).
pub(in crate::hle::d3d12x) fn castable_alias_primary_format(resource: usize) -> Option<DXGI_FORMAT> {
    if resource == 0 || !any_castable_alias() {
        return None;
    }
    CASTABLE_REG
        .lock()
        .unwrap()
        .as_ref()?
        .by_alias_raw
        .get(&resource)
        .map(|info| info.primary.format)
}

/// Resolve a castable alias handle to its primary's raw pointer, or return `resource` unchanged.
#[inline]
pub(in crate::hle::d3d12x) fn castable_primary_raw_or_self(resource: usize) -> usize {
    if resource == 0 || !any_castable_alias() {
        return resource;
    }
    CASTABLE_REG
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|r| r.by_alias_raw.get(&resource).map(|info| info.primary.primary_raw))
        .unwrap_or(resource)
}

/// Initial state of a castable primary that currently has at least one alias (used by
/// `barrier_groups` when the first barrier on the pair starts from `UNDEFINED`).
pub(in crate::hle::d3d12x) fn castable_primary_initial_state(resource: usize) -> Option<u32> {
    if resource == 0 || !any_castable_alias() {
        return None;
    }
    let g = CASTABLE_REG.lock().unwrap();
    let reg = g.as_ref()?;
    if let Some(info) = reg.by_alias_raw.get(&resource) {
        return Some(info.primary.initial_state);
    }
    reg.by_primary_raw
        .get(&resource)
        .filter(|p| p.has_alias.load(Ordering::Acquire) || p.override_initial_common)
        .map(|p| p.initial_state)
}

/// Look up whether `resource` is a castable alias OR a tracked primary (aliased or promoted to
/// `COMMON` at creation).
/// Returns `Some((primary, primary_res, is_alias))` when barrier reconciliation is required.
pub(in crate::hle::d3d12x) unsafe fn castable_barrier_target(
    resource: usize,
) -> Option<(Arc<CastablePrimary>, ID3D12Resource, bool)> {
    if resource == 0 || !any_castable_alias() {
        return None;
    }
    let g = CASTABLE_REG.lock().unwrap();
    let reg = g.as_ref()?;
    if let Some(info) = reg.by_alias_raw.get(&resource) {
        return Some((info.primary.clone(), info.primary_res.clone(), true));
    }
    let p = reg
        .by_primary_raw
        .get(&resource)
        .filter(|p| p.has_alias.load(Ordering::Acquire) || p.override_initial_common)?
        .clone();
    let raw = p.primary_raw as *mut c_void;
    let res = ID3D12Resource::from_raw_borrowed(&raw)?.clone();
    Some((p, res, false))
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

/// Transition any aliased castable primary left in a non-compute-legal state (e.g.
/// `RENDER_TARGET`, `DEPTH_*`, or `PIXEL_SHADER_RESOURCE`) on a DIRECT command list back to
/// `COMMON (0)` before `Close()`, updating `list_state`, `list_transitions`, `primary.record_state`,
/// and `barrier_groups::LAST`. Subsequent COMPUTE (`type 2`) lists then always observe a
/// compute-legal state without risking `Close -> E_INVALIDARG` or skipped decompression.
pub(in crate::hle::d3d12x) unsafe fn finalize_castable_direct_close(
    list_state: &mut HashMap<usize, u32>,
    pending_splits: &HashMap<usize, CastableSplitState>,
    list_transitions: &mut [CastableListTransition],
) -> Vec<(ID3D12Resource, u32, u32)> {
    let mut out = Vec::new();
    for tr in list_transitions.iter_mut() {
        let primary_raw = tr.primary.primary_raw;
        if pending_splits.contains_key(&primary_raw) {
            continue;
        }
        let st = list_state.get(&primary_raw).copied().unwrap_or(tr.final_after);
        if st == 0 || is_strictly_legal(st, tr.primary.flags, false) {
            continue;
        }
        list_state.insert(primary_raw, 0);
        tr.final_after = 0;
        tr.primary.record_state.store(0, Ordering::Release);
        super::super::barrier_groups::note_legacy_state(primary_raw, tr.sub, 0);
        out.push((tr.primary_res.clone(), tr.sub, st));
    }
    out
}

/// Reconcile a single legacy transition barrier (`orig_res`, `sub`, `orig_before -> orig_after`,
/// `flags`) against per-list state and the primary's last recorded state.
///
/// Rules:
/// - All castable primaries are single-subresource (`mips == 1, array == 1`), so `list_state` and
///   `pending_splits` are indexed strictly by `primary_raw`.
/// - State lives on the primary only; the alias's `orig_before` is ignored.
/// - Both alias transitions and the aliased primary's own transitions use tracked current state as
///   `before`, because alias transitions can move `primary` behind the title's back.
/// - Split barriers (`BEGIN_ONLY` / `END_ONLY`) stay strictly paired: a `BEGIN_ONLY` records a
///   pending split without advancing `list_state`, and its matching `END_ONLY` always closes that
///   exact transition (or skips iff the `BEGIN_ONLY` was skipped). Cross-list `END_ONLY` is never
///   dropped.
/// - Whenever `(cur | orig_before | after) & UNORDERED_ACCESS != 0`, `need_uav_flush` is true even
///   if the transition itself collapses to a no-op.
/// - Records `(expected_before, final_after)` in `list_transitions` so `ExecuteCommandLists` can
///   emit a submit-time fixup barrier if parallel command lists reordered first use.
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

/// Same as `reconcile_castable_transition` using a pre-resolved [`castable_barrier_target`],
/// allowing `resource_barrier_x_inner` to skip `LISTS.lock()` and `GetType()` when a batch touches
/// no castable alias or tracked primary.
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
    let (primary, primary_res, _is_alias) = target;
    let is_begin = (flags & SPLIT_BEGIN_ONLY) != 0;
    let is_end = (flags & SPLIT_END_ONLY) != 0;
    let primary_raw = primary.primary_raw;
    let cur = list_state
        .get(&primary_raw)
        .copied()
        .unwrap_or_else(|| primary.record_state.load(Ordering::Acquire));

    if is_end {
        match pending_splits.remove(&primary_raw) {
            Some(CastableSplitState::Skipped) => {
                let need_uav_flush = (cur | orig_before | orig_after) & UNORDERED_ACCESS != 0;
                return CastableBarrierAction::Skip { need_uav_flush };
            }
            Some(CastableSplitState::Emitted { before, after }) => {
                let need_uav_flush = (before | orig_before | after) & UNORDERED_ACCESS != 0;
                list_state.insert(primary_raw, after);
                primary.record_state.store(after, Ordering::Release);
                if let Some(existing) = list_transitions
                    .iter_mut()
                    .find(|t| t.primary.primary_raw == primary_raw)
                {
                    existing.final_after = after;
                } else {
                    list_transitions.push(CastableListTransition {
                        primary,
                        primary_res,
                        sub,
                        expected_before: before,
                        final_after: after,
                    });
                }
                return CastableBarrierAction::Emit {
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
                    return CastableBarrierAction::Skip { need_uav_flush };
                };
                if !is_strictly_legal(cur, primary.flags, direct) {
                    note_nonlegal_record_state(cur, primary_raw, direct, "cross-list split END skipped");
                    let need_uav_flush = (cur | orig_before | orig_after) & UNORDERED_ACCESS != 0;
                    return CastableBarrierAction::Skip { need_uav_flush };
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
                    return CastableBarrierAction::Skip { need_uav_flush };
                }
                list_state.insert(primary_raw, after);
                primary.record_state.store(after, Ordering::Release);
                if let Some(existing) = list_transitions
                    .iter_mut()
                    .find(|t| t.primary.primary_raw == primary_raw)
                {
                    existing.final_after = after;
                } else {
                    list_transitions.push(CastableListTransition {
                        primary,
                        primary_res,
                        sub,
                        expected_before: before,
                        final_after: after,
                    });
                }
                return CastableBarrierAction::Emit {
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
            pending_splits.insert(primary_raw, CastableSplitState::Skipped);
        }
        let need_uav = (orig_before | orig_after) & UNORDERED_ACCESS != 0;
        return CastableBarrierAction::Skip { need_uav_flush: need_uav };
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
            pending_splits.insert(primary_raw, CastableSplitState::Skipped);
        } else if before != cur {
            list_state.insert(primary_raw, after);
        }
        return CastableBarrierAction::Skip { need_uav_flush };
    }
    if is_begin {
        pending_splits.insert(primary_raw, CastableSplitState::Emitted { before, after });
        if !list_transitions.iter().any(|t| t.primary.primary_raw == primary_raw) {
            // Keep `final_after = before` until the matching `END_ONLY` finishes the transition.
            list_transitions.push(CastableListTransition {
                primary,
                primary_res,
                sub,
                expected_before: before,
                final_after: before,
            });
        }
        return CastableBarrierAction::Emit {
            primary_raw,
            before,
            after,
            need_uav_flush,
        };
    }

    // Normal full transition.
    pending_splits.remove(&primary_raw);
    list_state.insert(primary_raw, after);
    primary.record_state.store(after, Ordering::Release);
    if let Some(existing) = list_transitions
        .iter_mut()
        .find(|t| t.primary.primary_raw == primary_raw)
    {
        existing.final_after = after;
    } else {
        list_transitions.push(CastableListTransition {
            primary,
            primary_res,
            sub,
            expected_before: before,
            final_after: after,
        });
    }
    CastableBarrierAction::Emit {
        primary_raw,
        before,
        after,
        need_uav_flush,
    }
}

/// Keep a non-aliased primary's state up to date as transitions run on it before any alias is
/// created, so the first alias created later inherits its exact live state instead of `initial_state`.
pub(in crate::hle::d3d12x) fn note_castable_primary_state(resource: usize, after: u32) {
    if resource == 0 || !CASTABLE_ANY_PRIMARY.load(Ordering::Acquire) {
        return;
    }
    let g = CASTABLE_REG.lock().unwrap();
    if let Some(p) = g.as_ref().and_then(|r| r.by_primary_raw.get(&resource)) {
        if !p.has_alias.load(Ordering::Acquire) {
            p.record_state.store(after, Ordering::Release);
            p.exec_state.store(after, Ordering::Release);
        }
    }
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

struct PendingFixupCommandList {
    _alloc: ID3D12CommandAllocator,
    _list: ID3D12GraphicsCommandList,
    receipt: super::super::alloc_pool::SubmissionReceipt,
}
unsafe impl Send for PendingFixupCommandList {}

/// Retained fixup command allocators AND command lists waiting for GPU completion on their queue.
static FIXUP_RETIRE: Mutex<Option<Vec<PendingFixupCommandList>>> = Mutex::new(None);

fn retain_fixups(
    fixups: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    receipt: super::super::alloc_pool::SubmissionReceipt,
) {
    let mut g = FIXUP_RETIRE.lock().unwrap();
    let v = g.get_or_insert_with(Vec::new);
    v.retain(|p| !p.receipt.is_complete());
    for (alloc, list) in fixups {
        v.push(PendingFixupCommandList {
            _alloc: alloc,
            _list: list,
            receipt: receipt.clone(),
        });
    }
}

/// Prepared submit-time castable barrier fixup batch. Interleaves any needed fixup command lists
/// immediately before the exact list `k` in `lists` whose `expected_before` disagrees with the
/// carried GPU state (covering both cross-submit and intra-chunk list A -> list B reorderings),
/// and submits everything in ONE native `ExecuteCommandLists` call without re-entering hooks.
pub(in crate::hle::d3d12x) struct CastableSubmitBatch {
    exec_lists: Vec<*mut c_void>,
    fixups: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    final_states: Vec<(Arc<CastablePrimary>, u32)>,
}

impl CastableSubmitBatch {
    pub(in crate::hle::d3d12x) fn empty() -> Self {
        Self {
            exec_lists: Vec::new(),
            fixups: Vec::new(),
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
    /// fixup allocators + command lists on `queue` (respecting deferred-queue ordering).
    pub(in crate::hle::d3d12x) unsafe fn commit_and_retire(self, queue: *mut c_void) {
        for (primary, st) in self.final_states {
            primary.exec_state.store(st, Ordering::Release);
        }
        if self.fixups.is_empty() {
            return;
        }
        if let Some(receipt) = super::super::alloc_pool::try_timing_receipt(queue) {
            retain_fixups(self.fixups, receipt);
            return;
        }
        for pair in self.fixups {
            std::mem::forget(pair);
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

    let mut carried: HashMap<usize, (Arc<CastablePrimary>, u32)> = HashMap::new();
    let mut exec_lists: Vec<*mut c_void> = Vec::with_capacity(lists.len() + 2);
    let mut fixups: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> = Vec::new();
    let mut cached_dev: Option<ID3D12Device> = None;

    for (k, &list_ptr) in lists.iter().enumerate() {
        let trs = &per_list[k];
        if !trs.is_empty() && can_emit_fixups {
            let mut barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
            let mut need_uav = false;
            for tr in trs {
                let raw = tr.primary.primary_raw;
                let actual = carried
                    .get(&raw)
                    .map(|(_, st)| *st)
                    .unwrap_or_else(|| tr.primary.exec_state.load(Ordering::Acquire));
                if actual != tr.expected_before {
                    if is_strictly_legal(actual, tr.primary.flags, direct)
                        && is_strictly_legal(tr.expected_before, tr.primary.flags, direct)
                    {
                        need_uav |= (actual | tr.expected_before) & UNORDERED_ACCESS != 0;
                        barriers.push(D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                    pResource: std::mem::ManuallyDrop::new(Some(tr.primary_res.clone())),
                                    Subresource: tr.sub,
                                    StateBefore: D3D12_RESOURCE_STATES(actual as i32),
                                    StateAfter: D3D12_RESOURCE_STATES(tr.expected_before as i32),
                                }),
                            },
                        });
                    } else if !direct {
                        static VIOL: AtomicU64 = AtomicU64::new(0);
                        let n = VIOL.fetch_add(1, Ordering::Relaxed) + 1;
                        if n <= 8 || n.is_power_of_two() {
                            crate::xlog_error!(
                                "D3D12.X: castable alias induction violation on compute submit: exec_state={actual:#x}, expected_before={:#x} for primary {raw:#x} ({n} so far)",
                                tr.expected_before,
                            );
                        }
                    }
                }
            }
            if !barriers.is_empty() {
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
                    let created: Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> =
                        super::super::title_textures::own_work(|| {
                            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(q_desc.Type).ok()?;
                            let list: ID3D12GraphicsCommandList =
                                dev.CreateCommandList(0, q_desc.Type, &alloc, None).ok()?;
                            Some((alloc, list))
                        });
                    if let Some((alloc, list)) = created {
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
        for tr in trs {
            carried.insert(tr.primary.primary_raw, (tr.primary.clone(), tr.final_after));
        }
    }

    CastableSubmitBatch {
        exec_lists,
        fixups,
        final_states: carried.into_values().collect(),
    }
}

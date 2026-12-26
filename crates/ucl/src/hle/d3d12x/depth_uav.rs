//! Depth buffers that the console also lets shaders write (ALLOW_DEPTH_STENCIL |
//! ALLOW_UNORDERED_ACCESS). The PC refuses the pair: `device_x::pc_resource_desc` keeps the depth
//! buffer and drops ALLOW_UNORDERED_ACCESS, so a UAV of such a buffer is a null view and what a
//! compute program stores through it is lost.
//!
//! This module keeps what UCL knows of these buffers: each object by its address, the objects at
//! one title address and shape together in a `Cell` (on the PC they share texels, `vram`), and the
//! DSVs that name them. A UAV of the stencil plane of such a buffer is made on a twin of the
//! plane: an R8 texture with unordered access, made at the first such UAV (`resolve_uav`). The
//! store, the load (the slot's companion SRV) and the T# of the UAV slot then use the twin.
//!
//! The depth plane of a D32, D16 or D32S8 buffer has a twin too (R32 or R16), kept in step with
//! the plane around the title's transitions (`plan_barriers`): the PC buffer cannot be in
//! UNORDERED_ACCESS, so where the title has it there it rests in `PARK`; the title's transition
//! into UNORDERED_ACCESS is followed by a copy of the plane into the twin (what was drawn reaches
//! the shaders), its transition out of it is preceded by a copy of the twin into the plane (what
//! the shaders wrote reaches the next depth test or sampling). A transition names the state it
//! leaves and the one it enters, so each copy starts and ends in states the title gave.
//!
//! On unless `UCL_DEPTH_UAV_TWIN=0`; with the switch off nothing is registered, a UAV of a depth
//! buffer stays a null view and every hook stops at one atomic load.
//!
//! The depth+UAV twins follow raylitebull's work on registration, DSVs, final release,
//! UAVs and their formats. IvyNotFound tracked the PC state at buffer creation.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::sharded::Sharded;

mod d24_convert;
pub(super) use d24_convert::{d24_staging_layout, D24Convert, UnpackMode as D24UnpackMode};

/// The switch's value when `UCL_DEPTH_UAV_TWIN` is not set.
const DEFAULT_ON: bool = true;

/// Whether depth buffers with unordered access are kept (`UCL_DEPTH_UAV_TWIN`).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on(std::env::var("UCL_DEPTH_UAV_TWIN").ok().as_deref(), DEFAULT_ON))
}

#[cfg(test)]
thread_local! {
    static TEST_LAZY_BACKING: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_ZERO_CLEAR_SKIP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_NATIVE_DEPTH_UAV_ENV: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_NATIVE_DEPTH_UAV_CAP: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestNativeDepthUavGuard {
    prev_env: Option<bool>,
    prev_cap: Option<(bool, bool)>,
}

#[cfg(test)]
impl TestNativeDepthUavGuard {
    pub(super) fn set(env_enabled: bool, uav_of_depth_stencil: bool, d32s8_interleaved: bool) -> Self {
        let prev_env = TEST_NATIVE_DEPTH_UAV_ENV.with(|c| c.replace(Some(env_enabled)));
        let prev_cap =
            TEST_NATIVE_DEPTH_UAV_CAP.with(|c| c.replace(Some((uav_of_depth_stencil, d32s8_interleaved))));
        Self { prev_env, prev_cap }
    }
}

#[cfg(test)]
impl Drop for TestNativeDepthUavGuard {
    fn drop(&mut self) {
        TEST_NATIVE_DEPTH_UAV_ENV.with(|c| c.set(self.prev_env));
        TEST_NATIVE_DEPTH_UAV_CAP.with(|c| c.set(self.prev_cap));
    }
}

/// Whether the opt-in Agility SDK 1.621.0 native depth UAV switch (`UCL_NATIVE_DEPTH_UAV=1`) is
/// requested (default `false` so twin fallback remains the baseline until verified on PC runs).
pub(super) fn native_depth_uav_env_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_NATIVE_DEPTH_UAV_ENV.with(|c| c.get()) {
        return ov;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on(std::env::var("UCL_NATIVE_DEPTH_UAV").ok().as_deref(), false))
}

fn native_depth_uav_caps() -> (bool, bool) {
    #[cfg(test)]
    if let Some(ov) = TEST_NATIVE_DEPTH_UAV_CAP.with(|c| c.get()) {
        return ov;
    }
    super::agility_features::cached_capabilities()
        .map_or((false, false), |c| (c.uav_of_depth_stencil, c.d32s8_interleaved))
}

/// True ONLY when `UCL_NATIVE_DEPTH_UAV=1` AND the primary adapter/runtime advertises
/// `D3D12_FEATURE_UAV_OF_DEPTH_STENCIL::UAVOfDepthStencilSupported`.
pub(super) fn native_depth_uav_active() -> bool {
    native_depth_uav_env_enabled() && native_depth_uav_caps().0
}

/// Whether a PC DXGI resource format is eligible for native Agility SDK 1.621.0
/// `ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS` bypass without shader-layout mismatch:
///
/// - `DXGI_FORMAT_R32_TYPELESS` (`39`, from console `D32_FLOAT` / `R32_TYPELESS`): single-plane
///   32-bit depth; supports `R32_FLOAT`, `R32_UINT`, and `R32_SINT` scalar UAVs (`PlaneSlice = 0`).
/// - `DXGI_FORMAT_R16_TYPELESS` (`53`, from console `D16_UNORM` / `R16_TYPELESS`): single-plane
///   16-bit depth; supports `R16_UNORM`, `R16_UINT`, `R16_FLOAT`, `R16_SNORM`, `R16_SINT` scalar
///   UAVs (`PlaneSlice = 0`).
/// - `DXGI_FORMAT_R32G8X24_TYPELESS` (`19`, `D32S8`): kept on twin fallback! Hardware with
///   `D32S8Interleaved=true` requires a 64-bit interleaved UAV (`R32G32_UINT`) on plane 0, while
///   separate-plane hardware exposes stencil via `X32_TYPELESS_G8X24_UINT` (`.y` channel) and
///   lacks integer depth views (`R32_UINT`), neither of which matches console scalar R32/R8 UAVs.
/// - `DXGI_FORMAT_R24G8_TYPELESS` (`44`, `D24S8` and widened console `D16S8`): unsupported by
///   Agility SDK 1.621.0 `UAV_OF_DEPTH_STENCIL` and kept on the twin + `D24Convert` fallback.
pub(super) const fn native_depth_uav_pc_format_eligible(pc_format: u32) -> bool {
    matches!(pc_format, 39 | 53)
}

/// Pure eligibility predicate for keeping `ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS` on a PC
/// texture description (1D/2D/arrays, single-sample, single-plane `R32_TYPELESS`/`R16_TYPELESS`,
/// no incompatible RT/cross-adapter/simultaneous-access flags).
pub(super) const fn native_depth_uav_eligible_with(
    dim: u32,
    pc_format: u32,
    samples: u32,
    pc_flags: u32,
    env_enabled: bool,
    uav_of_depth_supported: bool,
) -> bool {
    const INCOMPATIBLE: u32 = 0x1 | 0x10 | 0x20; // ALLOW_RENDER_TARGET | ALLOW_CROSS_ADAPTER | ALLOW_SIMULTANEOUS_ACCESS
    env_enabled
        && uav_of_depth_supported
        && matches!(dim, 2 | 3)
        && samples <= 1
        && (pc_flags & 6) == 6
        && (pc_flags & INCOMPATIBLE) == 0
        && native_depth_uav_pc_format_eligible(pc_format)
}

/// Runtime eligibility check combining `UCL_NATIVE_DEPTH_UAV`, cached Agility 1.621.0 capability,
/// `by_address` suppression (never mint a second `COMMON`-stuck native handle inside `view_at`),
/// and [`native_depth_uav_eligible_with`].
pub(super) fn native_depth_uav_eligible(dim: u32, pc_format: u32, samples: u32, pc_flags: u32) -> bool {
    let env = native_depth_uav_env_enabled();
    if !env || in_by_address() {
        return false;
    }
    let (supported, _) = native_depth_uav_caps();
    native_depth_uav_eligible_with(dim, pc_format, samples, pc_flags, env, supported)
}

/// Spec-valid concrete UAV `DXGI_FORMAT` for a single-plane native depth+UAV resource (`39`
/// `R32_TYPELESS` -> `R32_FLOAT` default or `R32_UINT`/`R32_SINT`; `53` `R16_TYPELESS` ->
/// `R16_UNORM` default or `R16_UINT`/`R16_FLOAT`/`R16_SNORM`/`R16_SINT`). Typed depth resource
/// formats (`40` `D32_FLOAT`, `55` `D16_UNORM`) are rejected because D3D12 forbids typed-to-typed
/// UAV casting. Returns `None` for non-eligible formats.
pub(super) const fn native_depth_uav_format(res_format: u32, view_format: u32) -> Option<u32> {
    match res_format {
        39 => Some(match view_format {
            41 | 42 | 43 => view_format,
            _ => 41, // DXGI_FORMAT_R32_FLOAT
        }),
        53 => Some(match view_format {
            54 | 56 | 57 | 58 | 59 => view_format,
            _ => 56, // DXGI_FORMAT_R16_UNORM
        }),
        _ => None,
    }
}

/// Build the spec-valid `D3D12_UNORDERED_ACCESS_VIEW_DESC` (concrete UAV format and
/// `PlaneSlice = 0`) for a native single-plane depth+UAV resource.
fn native_depth_uav_view(
    rd: &D3D12_RESOURCE_DESC,
    view: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    if rd.SampleDesc.Count > 1 {
        return None;
    }
    let fmt = native_depth_uav_format(rd.Format.0 as u32, view.map_or(0, |v| v.Format.0 as u32))?;
    let mut out = match view {
        Some(v) => {
            let valid_dim = match rd.Dimension {
                D3D12_RESOURCE_DIMENSION_TEXTURE1D => matches!(
                    v.ViewDimension,
                    D3D12_UAV_DIMENSION_TEXTURE1D | D3D12_UAV_DIMENSION_TEXTURE1DARRAY
                ),
                D3D12_RESOURCE_DIMENSION_TEXTURE2D => matches!(
                    v.ViewDimension,
                    D3D12_UAV_DIMENSION_TEXTURE2D | D3D12_UAV_DIMENSION_TEXTURE2DARRAY
                ),
                _ => false,
            };
            if !valid_dim {
                return None;
            }
            *v
        }
        None => match rd.Dimension {
            D3D12_RESOURCE_DIMENSION_TEXTURE1D if rd.DepthOrArraySize > 1 => D3D12_UNORDERED_ACCESS_VIEW_DESC {
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture1DArray: D3D12_TEX1D_ARRAY_UAV {
                        MipSlice: 0,
                        FirstArraySlice: 0,
                        ArraySize: rd.DepthOrArraySize as u32,
                    },
                },
                ..Default::default()
            },
            D3D12_RESOURCE_DIMENSION_TEXTURE1D => D3D12_UNORDERED_ACCESS_VIEW_DESC {
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1D,
                ..Default::default()
            },
            D3D12_RESOURCE_DIMENSION_TEXTURE2D if rd.DepthOrArraySize > 1 => D3D12_UNORDERED_ACCESS_VIEW_DESC {
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                        MipSlice: 0,
                        FirstArraySlice: 0,
                        ArraySize: rd.DepthOrArraySize as u32,
                        PlaneSlice: 0,
                    },
                },
                ..Default::default()
            },
            D3D12_RESOURCE_DIMENSION_TEXTURE2D => D3D12_UNORDERED_ACCESS_VIEW_DESC {
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                ..Default::default()
            },
            _ => return None,
        },
    };
    out.Format = DXGI_FORMAT(fmt as i32);
    match out.ViewDimension {
        D3D12_UAV_DIMENSION_TEXTURE2D => out.Anonymous.Texture2D.PlaneSlice = 0,
        D3D12_UAV_DIMENSION_TEXTURE2DARRAY => out.Anonymous.Texture2DArray.PlaneSlice = 0,
        _ => {}
    }
    Some(out)
}

#[cfg(test)]
pub(super) struct TestLazyBackingGuard(Option<bool>);

#[cfg(test)]
impl TestLazyBackingGuard {
    pub(super) fn set(val: bool) -> Self {
        Self(TEST_LAZY_BACKING.with(|c| c.replace(Some(val))))
    }
}

#[cfg(test)]
impl Drop for TestLazyBackingGuard {
    fn drop(&mut self) {
        TEST_LAZY_BACKING.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) struct TestZeroClearSkipGuard(Option<bool>);

#[cfg(test)]
impl TestZeroClearSkipGuard {
    pub(super) fn set(val: bool) -> Self {
        Self(TEST_ZERO_CLEAR_SKIP.with(|c| c.replace(Some(val))))
    }
}

#[cfg(test)]
impl Drop for TestZeroClearSkipGuard {
    fn drop(&mut self) {
        TEST_ZERO_CLEAR_SKIP.with(|c| c.set(self.0));
    }
}

/// Whether bit-zero `ClearUnorderedAccessView*` calls on an `unbacked` lazy reserved twin skip
/// backing the twin with a physical heap (Tier-2 unmapped reserved tiles read as bit-zero, and
/// `map_dedicated_reserved_resource` creates zero-initialized heaps when first backed on real GPU
/// use). Default on; `UCL_DEPTH_UAV_ZERO_CLEAR_SKIP=0` disables.
pub(super) fn zero_clear_skip_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_ZERO_CLEAR_SKIP.with(|c| c.get()) {
        return ov;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let active = on(std::env::var("UCL_DEPTH_UAV_ZERO_CLEAR_SKIP").ok().as_deref(), true);
        if !active {
            crate::xlog_info!("D3D12.X: UCL_DEPTH_UAV_ZERO_CLEAR_SKIP=0 - backing unbacked lazy depth/stencil twins even on bit-zero UAV clears");
        }
        active
    })
}

/// True iff all four raw 32-bit clear words are bit-exact zero (`0u32` / `+0.0f32`; rejects
/// `-0.0f32` = `0x8000_0000`, `1.0f32` = `0x3F80_0000`, and unknown `None`).
pub(super) fn values_all_zero(values: Option<[u32; 4]>) -> bool {
    matches!(values, Some([0, 0, 0, 0]))
}

/// Whether depth/stencil UAV twins are created as 0-byte reserved resources at `CreateUnorderedAccessView`
/// and only backed with physical VRAM (and stencil `through` staging buffers) on first actual GPU use
/// (default on; `UCL_DEPTH_UAV_LAZY_BACKING=0` restores eager backing).
pub(super) fn lazy_backing_enabled() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_LAZY_BACKING.with(|c| c.get()) {
        return ov;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let active = on(std::env::var("UCL_DEPTH_UAV_LAZY_BACKING").ok().as_deref(), true);
        if !active {
            crate::xlog_info!("D3D12.X: UCL_DEPTH_UAV_LAZY_BACKING=0 - backing depth/stencil UAV twins eagerly at view creation");
        }
        active
    })
}

/// Private-data GUID attaching a lazy twin's dedicated `ID3D12Heap` to its reserved `ID3D12Resource`
/// so the heap stays alive at least as long as the last COM reference to `res` (including across
/// `RETIRING_RESOURCES` and `poison_retained`).
const LAZY_TWIN_HEAP_GUID: windows::core::GUID =
    windows::core::GUID::from_u128(0x9b4f_8e31_62d4_4a72_b813_19e0_7c5d_41a2);

static LAZY_BACKING_BYTES: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
static LAZY_CREATED: AtomicU64 = AtomicU64::new(0);
static LAZY_BACKED: AtomicU64 = AtomicU64::new(0);
static ZERO_CLEARS_SKIPPED: AtomicU64 = AtomicU64::new(0);
static NONZERO_UNBACKED_CLEARS: AtomicU64 = AtomicU64::new(0);

fn add_lazy_backing_bytes(dev: usize, bytes: u64) {
    if dev == 0 || bytes == 0 {
        return;
    }
    let mut g = LAZY_BACKING_BYTES.lock().unwrap();
    let e = g.get_or_insert_with(HashMap::new).entry(dev).or_insert(0);
    *e = e.saturating_add(bytes);
}

fn sub_lazy_backing_bytes(dev: usize, bytes: u64) {
    if dev == 0 || bytes == 0 {
        return;
    }
    if let Some(m) = LAZY_BACKING_BYTES.lock().unwrap().as_mut() {
        if let Some(e) = m.get_mut(&dev) {
            *e = e.saturating_sub(bytes);
            if *e == 0 {
                m.remove(&dev);
            }
        }
    }
}

/// Physical VRAM bytes currently backing lazy depth/stencil UAV twins on `device` (for `memory by owner`).
pub(super) fn lazy_backing_bytes_for(device: usize) -> u64 {
    LAZY_BACKING_BYTES
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|m| m.get(&device).copied())
        .unwrap_or(0)
}

/// "0" off, "1" on, anything else (or nothing) `default`.
fn on(v: Option<&str>, default: bool) -> bool {
    match v.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => default,
    }
}

/// What makes objects one buffer: on the PC, objects at one title address share texels.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key {
    /// `D3D12_RESOURCE_DIMENSION` (2 = TEXTURE1D, 3 = TEXTURE2D)
    dim: u32,
    /// `vram::canonical_va` of the title address, or the object's address when it has none
    at: usize,
    /// `at` is a title address
    placed: bool,
    width: u32,
    height: u32,
    array: u16,
    mips: u16,
    /// the PC resource format: 19, 39, 44 or 53
    format: u32,
}

struct Cell {
    key: Key,
    /// its number: what a list notes of it (`plan_barriers`) is not taken for a later Cell at the
    /// same address
    id: u64,
    /// the format of the console's description
    console_format: u32,
    /// a twin was made
    twinned: AtomicBool,
    /// the last transition into UNORDERED_ACCESS recorded put the depth plane's twin in step with
    /// the plane (a copy, or the two known to hold the same): only then is the twin copied back
    /// (`plan_barriers`)
    entered: AtomicBool,
    /// the same for the stencil plane's twin: the last transition into UNORDERED_ACCESS copied
    /// the plane into it, so it holds the plane and what shaders wrote since (`plan_barriers`)
    stencil_entered: AtomicBool,
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    /// registered objects of this buffer
    members: u32,
    /// the PC state of the first object a title's creation call made (not the object of a view
    /// by address, which is made in COMMON: `by_address`)
    made_in: Option<u32>,
    /// [depth, stencil]
    twins: [Option<Twin>; 2],
}

/// A plane's twin: a colour texture of the plane's size with unordered access, resting in
/// UNORDERED_ACCESS.
struct Twin {
    res: ID3D12Resource,
    /// its number in the log (`#n`)
    n: u64,
    /// a stencil plane's twin: the buffer the two are copied through (no colour format shares
    /// a family with a depth-stencil one, but the PC copies between a buffer and one plane);
    /// it rests in COPY_DEST
    through: Option<ID3D12Resource>,
    /// Dedicated backing heap for a lazy reserved twin (`None` until first GPU use, or always
    /// `None` for eager committed twins). Also attached via `SetPrivateDataInterface` onto `res`.
    backing: Option<ID3D12Heap>,
    backing_bytes: u64,
    backing_device: usize,
    /// True while created via `CreateReservedResource` (`UCL_DEPTH_UAV_LAZY_BACKING=1`) with no
    /// physical tiles mapped yet.
    unbacked: bool,
}

impl Twin {
    fn eager(res: ID3D12Resource, n: u64, through: Option<ID3D12Resource>) -> Self {
        Self { res, n, through, backing: None, backing_bytes: 0, backing_device: 0, unbacked: false }
    }

    fn lazy(res: ID3D12Resource, n: u64) -> Self {
        Self { res, n, through: None, backing: None, backing_bytes: 0, backing_device: 0, unbacked: true }
    }
}

// D3D12 resources and heaps are free-threaded
unsafe impl Send for Twin {}
unsafe impl Sync for Twin {}

impl Drop for Twin {
    fn drop(&mut self) {
        TWIN_RES.remove(self.res.as_raw() as usize);
        TWINS.fetch_sub(1, Ordering::Relaxed);
        sub_lazy_backing_bytes(self.backing_device, self.backing_bytes);
    }
}

#[derive(Clone)]
struct Object {
    cell: Arc<Cell>,
    /// the PC state the object was created in
    state: u32,
    /// monotonic registration generation for ABA-safe `forget_gen`
    generation: u64,
}

#[derive(Clone, Copy)]
struct NativeEntry {
    /// Placed `(canonical_va, shape)` key when this native depth+UAV resource lives at a title
    /// address (`None` for committed / heap-placed resources with no title VA).
    key: Option<Key>,
    /// monotonic registration generation for ABA-safe `forget_gen`
    generation: u64,
}

#[derive(Default)]
struct KeyState {
    cells: HashMap<Key, Arc<Cell>>,
    native_by_key: HashMap<Key, Vec<usize>>,
}

#[derive(Clone)]
#[allow(dead_code)] // (read once DSV binds are followed)
struct Dsv {
    res: usize,
    /// D3D12_DSV_FLAGS of the view: 1 read-only depth, 2 read-only stencil
    flags: u32,
    cell: Weak<Cell>,
}

/// Lifetime gate serializing final `Release` of a live native depth+UAV resource against
/// `lease_live_native_at` (`dev_create_uav_at_x`).
///
/// Strict acyclic lock order:
/// `NATIVE_LIFETIME` -> `KEY_STATE` -> `NATIVE_RES` / `OBJECTS` shard -> `cell.inner`.
static NATIVE_LIFETIME: Mutex<()> = Mutex::new(());
/// Every twin `Cell` and placed native depth+UAV handle index by its key: taken at creation,
/// `view_at` native lookup, and release only.
static KEY_STATE: Mutex<Option<KeyState>> = Mutex::new(None);
/// Registered objects by their address.
static OBJECTS: Sharded<Object> = Sharded::new();
/// Live depth+UAV resources created natively with `ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS`
/// under Agility SDK 1.621.0 (`UCL_NATIVE_DEPTH_UAV=1`), bypassing twin allocation and `PARK`.
static NATIVE_RES: Sharded<NativeEntry> = Sharded::new();
/// Monotonic generation assigned to each `OBJECTS` / `NATIVE_RES` registration for ABA-safe
/// `forget_gen` on concurrent double-`Release`.
static ENTRY_GEN: AtomicU64 = AtomicU64::new(1);

pub(in crate::hle::d3d12x) type NativeLifetimeGuard = std::sync::MutexGuard<'static, ()>;
/// Live backed twin resources (`ID3D12Resource::as_raw()`) so diagnostic probes know their
/// D3D12 state (`UNORDERED_ACCESS`, since UCL-owned twins never pass through title barriers).
static TWIN_RES: Sharded<u8> = Sharded::new();
/// DSV handles that name a registered object.
static DSVS: Sharded<Dsv> = Sharded::new();
/// The gates: entries in OBJECTS, NATIVE_RES, and DSVS.
static REGISTERED: AtomicUsize = AtomicUsize::new(0);
static NATIVE_REGISTERED: AtomicUsize = AtomicUsize::new(0);
static DSV_ENTRIES: AtomicUsize = AtomicUsize::new(0);
/// Native depth+UAV counters: resources created natively, UAV views created directly on native
/// depth resources, and transparent creation retries where `ALLOW_UNORDERED_ACCESS` was stripped
/// back to the twin path after driver/runtime rejection.
static NATIVE_DEPTH_UAV_RESOURCES: AtomicU64 = AtomicU64::new(0);
static NATIVE_DEPTH_UAV_VIEWS: AtomicU64 = AtomicU64::new(0);
static NATIVE_DEPTH_UAV_FALLBACK_RETRIES: AtomicU64 = AtomicU64::new(0);
/// Twins alive.
static TWINS: AtomicUsize = AtomicUsize::new(0);
/// Twins made, UAVs made on a twin, UAVs of depth buffers left null views.
static MADE: AtomicU64 = AtomicU64::new(0);
static REDIRECTED: AtomicU64 = AtomicU64::new(0);
static NULL_VIEWS: AtomicU64 = AtomicU64::new(0);
/// ClearUnorderedAccessView* done on a twin, and not done because what the view names is not known.
static UAV_CLEARS: AtomicU64 = AtomicU64::new(0);
static CLEARS_NOT_DONE: AtomicU64 = AtomicU64::new(0);
/// Cell numbers given.
static CELL_IDS: AtomicU64 = AtomicU64::new(1);
/// Copies of a depth plane into its twin, of a twin into its plane, and copies into the twin not
/// done since the two were in step (`plan_barriers`).
static TO_TWIN: AtomicU64 = AtomicU64::new(0);
static TO_PLANE: AtomicU64 = AtomicU64::new(0);
static IN_STEP: AtomicU64 = AtomicU64::new(0);

/// Whether a twin is alive: the gate of the paths that record.
pub(super) fn any() -> bool {
    TWINS.load(Ordering::Relaxed) != 0
}

/// The PC D3D12 state of a live backed depth/stencil UAV twin (`UNORDERED_ACCESS`), or `None` if
/// `res` is not a backed twin. Every backed twin rests in `UNORDERED_ACCESS` between barriers.
pub(super) fn twin_state(res: usize) -> Option<D3D12_RESOURCE_STATES> {
    if !any() || res == 0 {
        return None;
    }
    TWIN_RES.get(res).map(|_| D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
}

/// True if `res` is a lazy 0-byte reserved depth/stencil UAV twin (`t.unbacked == true`).
/// Fast-paths out lock-free when no twins exist or `res` is already a backed twin.
pub(super) fn is_unbacked_twin(res: usize) -> bool {
    if !any() || res == 0 || TWIN_RES.contains(res) {
        return false;
    }
    let g = KEY_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ks) = g.as_ref() else { return false };
    for cell in ks.cells.values() {
        let inner = cell.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner
            .twins
            .iter()
            .flatten()
            .any(|t| t.unbacked && t.res.as_raw() as usize == res)
        {
            return true;
        }
    }
    false
}

/// Whether a buffer is kept: the gate of ResourceBarrier (`plan_barriers`).
pub(super) fn any_kept() -> bool {
    REGISTERED.load(Ordering::Relaxed) != 0
}

fn u32_at(x: &[u8; 0x38], o: usize) -> u32 {
    u32::from_le_bytes(x[o..o + 4].try_into().unwrap())
}

/// Telemetry snapshot for the Agility SDK 1.621.0 native depth UAV path (`UCL_NATIVE_DEPTH_UAV=1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct NativeDepthUavStats {
    pub resources: u64,
    pub live_resources: usize,
    pub views: u64,
    pub fallback_retries: u64,
}

/// Snapshot of native depth UAV counters.
pub(super) fn native_depth_uav_stats() -> NativeDepthUavStats {
    NativeDepthUavStats {
        resources: NATIVE_DEPTH_UAV_RESOURCES.load(Ordering::Acquire),
        live_resources: NATIVE_REGISTERED.load(Ordering::Acquire),
        views: NATIVE_DEPTH_UAV_VIEWS.load(Ordering::Acquire),
        fallback_retries: NATIVE_DEPTH_UAV_FALLBACK_RETRIES.load(Ordering::Acquire),
    }
}

/// Record a transparent fallback retry where a native `ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS`
/// creation failed and UCL stripped `ALLOW_UNORDERED_ACCESS` to retry on the twin path.
pub(super) fn record_native_fallback_retry() {
    let n = NATIVE_DEPTH_UAV_FALLBACK_RETRIES.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        crate::xlog_warn!(
            "D3D12.X: native depth UAV creation rejected by driver/runtime – stripped ALLOW_UNORDERED_ACCESS and retried on twin fallback ({n} fallback retries so far)"
        );
    }
}

/// Log a concise shutdown telemetry summary when `UCL_NATIVE_DEPTH_UAV=1` is active (or any native
/// depth UAV activity occurred).
pub(super) fn log_native_shutdown_summary() {
    let s = native_depth_uav_stats();
    if native_depth_uav_env_enabled() || s.resources > 0 || s.views > 0 || s.fallback_retries > 0 {
        crate::xlog_info!(
            "D3D12.X: native depth UAV shutdown summary: active={}, resources={} (live {}), views={}, fallback_retries={}",
            native_depth_uav_active(),
            s.resources,
            s.live_resources,
            s.views,
            s.fallback_retries,
        );
    }
}

fn next_entry_gen() -> u64 {
    ENTRY_GEN.fetch_add(1, Ordering::Relaxed)
}

fn key_from_console_desc(at: usize, placed: bool, x: &[u8; 0x38], format: u32) -> Key {
    Key {
        dim: u32_at(x, 0),
        at,
        placed,
        width: u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()) as u32,
        height: u32_at(x, 0x18),
        array: u16::from_le_bytes(x[0x1C..0x1E].try_into().unwrap()),
        mips: u16::from_le_bytes(x[0x1E..0x20].try_into().unwrap()),
        format,
    }
}

/// Canonical placed `(canonical_va(va), shape)` key for a single-sample 1D/2D single-plane
/// depth+UAV console description (`R32_TYPELESS` / `R16_TYPELESS`), or `None` if `x` is not a
/// native-eligible depth+UAV texture description.
fn placed_native_key(va: usize, x: &[u8; 0x38]) -> Option<Key> {
    if va == 0 {
        return None;
    }
    let dim = u32_at(x, 0);
    let samples = u32_at(x, 0x24);
    let flags = u32_at(x, 0x30);
    if !matches!(dim, 2 | 3) || samples > 1 || (flags & 6) != 6 {
        return None;
    }
    let pc_format = u32_at(&super::device_x::pc_resource_desc(x), 0x20);
    if !native_depth_uav_pc_format_eligible(pc_format) {
        return None;
    }
    Some(key_from_console_desc(super::vram::canonical_va(va), true, x, pc_format))
}

fn remove_native_from_key(native_by_key: &mut HashMap<Key, Vec<usize>>, key: Key, res: usize) {
    if let Some(handles) = native_by_key.get_mut(&key) {
        handles.retain(|&h| h != res);
        if handles.is_empty() {
            native_by_key.remove(&key);
        }
    }
}

/// Serialize final `Release` of a live native depth+UAV resource against `lease_live_native_at`
/// (`dev_create_uav_at_x`). Single-atomic fast path when no native depth+UAV resources are live.
pub(in crate::hle::d3d12x) fn lock_native_lifetime(res: usize) -> Option<NativeLifetimeGuard> {
    if res == 0
        || NATIVE_REGISTERED.load(Ordering::Acquire) == 0
        || !NATIVE_RES.contains(res)
    {
        return None;
    }
    Some(NATIVE_LIFETIME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Capture `res`'s current `depth_uav` registration generation before a non-last `Release` can
/// race its refcount to zero (`real::res_release`), so [`forget_gen`] will not erase a newly
/// allocated replacement that reuses `res`'s pointer.
pub(in crate::hle::d3d12x) fn release_ticket(res: usize) -> Option<u64> {
    if res == 0 {
        return None;
    }
    if NATIVE_REGISTERED.load(Ordering::Acquire) != 0 {
        if let Some(g) = NATIVE_RES.read(res, |e| e.generation) {
            return Some(g);
        }
    }
    if REGISTERED.load(Ordering::Acquire) != 0 {
        if let Some(g) = OBJECTS.read(res, |o| o.generation) {
            return Some(g);
        }
    }
    None
}

fn forget_native_only(res: usize, expected_gen: Option<u64>) {
    if res == 0 || NATIVE_REGISTERED.load(Ordering::Acquire) == 0 || !NATIVE_RES.contains(res) {
        return;
    }
    let mut guard = KEY_STATE.lock().unwrap();
    let removed = match expected_gen {
        None => NATIVE_RES.remove(res),
        Some(g) => {
            if NATIVE_RES.read(res, |e| e.generation) == Some(g) {
                NATIVE_RES.remove(res)
            } else {
                None
            }
        }
    };
    if let Some(entry) = removed {
        NATIVE_REGISTERED.fetch_sub(1, Ordering::Release);
        if let Some(key) = entry.key {
            if let Some(state) = guard.as_mut() {
                remove_native_from_key(&mut state.native_by_key, key, res);
            }
        }
    }
}

/// Remove `res` from `NATIVE_RES` and `native_by_key` while `res_release` still holds
/// `NATIVE_LIFETIME` (preventing `lease_live_native_at` from cloning `res` after refcount 0).
pub(in crate::hle::d3d12x) fn forget_native_after_release(
    res: usize,
    lifetime: Option<&NativeLifetimeGuard>,
    last: bool,
    expected_gen: Option<u64>,
) {
    if lifetime.is_none() {
        return;
    }
    if last {
        forget_native_only(res, None);
    } else if let Some(g) = expected_gen {
        forget_native_only(res, Some(g));
    }
}

fn forget_twin_only(res: usize, expected_gen: Option<u64>) {
    if res == 0 || REGISTERED.load(Ordering::Acquire) == 0 || !OBJECTS.contains(res) {
        return;
    }
    let (was_removed, gone) = {
        let mut guard = KEY_STATE.lock().unwrap();
        let removed = match expected_gen {
            None => OBJECTS.remove(res),
            Some(g) => {
                if OBJECTS.read(res, |o| o.generation) == Some(g) {
                    OBJECTS.remove(res)
                } else {
                    None
                }
            }
        };
        if let Some(o) = removed {
            REGISTERED.fetch_sub(1, Ordering::Release);
            let gone = guard.as_mut().map(|state| leave(&mut state.cells, &o.cell));
            (true, gone)
        } else {
            (false, None)
        }
    };
    drop(gone);
    if was_removed {
        sweep_retained();
    }
}

/// Whether a live twin `Cell` currently owns `(canonical_va(va), shape)`.
pub(super) fn has_twin_cell(va: usize, x: &[u8; 0x38]) -> bool {
    if REGISTERED.load(Ordering::Acquire) == 0 {
        return false;
    }
    let Some(key) = placed_native_key(va, x) else {
        return false;
    };
    KEY_STATE
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|s| s.cells.contains_key(&key))
}

/// Whether a placed depth+UAV creation at `(va, x)` must suppress native `DS|UAV` bypass and stay
/// on the twin fallback path: true inside `by_address` (`view_at`, where minting a second native
/// handle stuck in `COMMON` would break barriers and clears) or when a live twin `Cell` already
/// owns `(va, shape)`.
pub(super) fn should_suppress_native_placed(va: usize, x: &[u8; 0x38]) -> bool {
    in_by_address() || has_twin_cell(va, x)
}

/// Look up a live native depth+UAV handle at `(canonical_va(va), shape)` without cloning COM
/// references (for pure unit tests using synthetic addresses).
#[cfg(test)]
pub(super) fn find_native_raw_at(va: usize, x: &[u8; 0x38]) -> Option<usize> {
    if NATIVE_REGISTERED.load(Ordering::Acquire) == 0 {
        return None;
    }
    let key = placed_native_key(va, x)?;
    let guard = KEY_STATE.lock().unwrap();
    let list = guard.as_ref()?.native_by_key.get(&key)?;
    list.iter().rev().copied().find(|&raw| NATIVE_RES.contains(raw))
}

/// Safely lease a strong `ID3D12Resource` reference to an existing live native Agility 1.621.0
/// depth+UAV resource at `(canonical_va(va), shape)` (`dev_create_uav_at_x`), so the UAV binds
/// directly to the title's live resource (sharing its barriers and matching `ClearUnorderedAccessView*`).
/// Serialized with `res_release` via `NATIVE_LIFETIME`.
pub(super) unsafe fn lease_live_native_at(va: usize, x: &[u8; 0x38]) -> Option<ID3D12Resource> {
    if NATIVE_REGISTERED.load(Ordering::Acquire) == 0 {
        return None;
    }
    let key = placed_native_key(va, x)?;
    let _lifetime = NATIVE_LIFETIME.lock().unwrap_or_else(|e| e.into_inner());
    let raw = {
        let guard = KEY_STATE.lock().unwrap();
        let list = guard.as_ref()?.native_by_key.get(&key)?;
        list.iter().rev().copied().find(|&r| NATIVE_RES.contains(r))?
    };
    let ptr = raw as *mut c_void;
    ID3D12Resource::from_raw_borrowed(&ptr).cloned()
}

fn note_native_created(res: usize, key: Option<Key>) {
    // Keep `OBJECTS` and `NATIVE_RES` strictly disjoint on pointer reuse.
    forget_twin_only(res, None);
    let generation = next_entry_gen();
    let mut guard = KEY_STATE.lock().unwrap();
    let state = guard.get_or_insert_with(KeyState::default);
    if let Some(old) = NATIVE_RES.insert(res, NativeEntry { key, generation }) {
        if let Some(old_key) = old.key {
            remove_native_from_key(&mut state.native_by_key, old_key, res);
        }
    } else {
        NATIVE_REGISTERED.fetch_add(1, Ordering::Release);
    }
    if let Some(k) = key {
        let handles = state.native_by_key.entry(k).or_default();
        if !handles.contains(&res) {
            handles.push(res);
        }
    }
    drop(guard);
    let n = NATIVE_DEPTH_UAV_RESOURCES.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || (n >= 8 && n.is_power_of_two()) {
        let s = native_depth_uav_stats();
        crate::xlog_info!(
            "D3D12.X: native depth UAV milestone: resources={} (live {}), views={}, fallback_retries={}",
            s.resources,
            s.live_resources,
            s.views,
            s.fallback_retries,
        );
    }
}

/// Like [`note_created`], also inspecting the actual PC resource description `pc_desc` that
/// succeeded: when `pc_desc` kept `ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS`, records `res`
/// as a native Agility 1.621.0 depth+UAV resource (bypassing twin tracking and `PARK` barriers);
/// otherwise registers `res` on the standard twin path.
pub(super) fn note_created_with_pc(
    res: *mut c_void,
    console_desc: &[u8; 0x38],
    pc_desc: &[u8; 0x38],
    va: Option<usize>,
    pc_state: u32,
) {
    if res.is_null() {
        return;
    }
    if (u32_at(pc_desc, 0x30) & 6) == 6 {
        let pc_format = u32_at(pc_desc, 0x20);
        let key = va
            .filter(|&v| v != 0 && native_depth_uav_pc_format_eligible(pc_format))
            .map(|v| key_from_console_desc(super::vram::canonical_va(v), true, console_desc, pc_format));
        note_native_created(res as usize, key);
        return;
    }
    note_created(res, console_desc, va, pc_state);
}

/// The PC object `res` was made for the console description `console_desc` in PC state
/// `pc_state` (the state of the call that succeeded), at the title address `va` (None: memory of
/// its own). Kept when it is a single-sample 2D depth buffer with unordered access.
pub(super) fn note_created(res: *mut c_void, console_desc: &[u8; 0x38], va: Option<usize>, pc_state: u32) {
    if !enabled() || res.is_null() || !of_interest(console_desc) {
        return;
    }
    register(res as usize, console_desc, va.map(super::vram::canonical_va), pc_state);
}

/// A single-sample 2D depth buffer with unordered access. (Asked before the title's address is
/// looked up: nearly every texture a title places is none.)
fn of_interest(x: &[u8; 0x38]) -> bool {
    let format = u32_at(&super::device_x::pc_resource_desc(x), 0x20);
    u32_at(x, 0) == D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32 && u32_at(x, 0x30) & 6 == 6 && u32_at(x, 0x24) <= 1 && matches!(format, 19 | 39 | 44 | 53)
}

/// `note_created` without the switch, `at` already canonical. True: kept.
fn register(res: usize, x: &[u8; 0x38], at: Option<usize>, pc_state: u32) -> bool {
    if !of_interest(x) {
        return false;
    }
    if NATIVE_REGISTERED.load(Ordering::Acquire) != 0 && NATIVE_RES.contains(res) {
        let _lifetime = NATIVE_LIFETIME.lock().unwrap_or_else(|e| e.into_inner());
        forget_native_only(res, None);
    }
    let format = u32_at(&super::device_x::pc_resource_desc(x), 0x20);
    let key = key_from_console_desc(at.unwrap_or(res), at.is_some(), x, format);
    let generation = next_entry_gen();
    let mut g = KEY_STATE.lock().unwrap();
    let state = g.get_or_insert_with(KeyState::default);
    // Keep `cells` and `native_by_key` strictly disjoint for placed `(va, shape)` keys so a
    // `view_at` SRV handle or fallback handle does not open a competing twin `Cell` while a live
    // native Agility 1.621.0 depth+UAV resource already owns `(va, shape)`.
    if key.placed && state.native_by_key.contains_key(&key) {
        return false;
    }
    let cells = &mut state.cells;
    let cell = cells
        .entry(key)
        .or_insert_with(|| Arc::new(Cell { key, id: CELL_IDS.fetch_add(1, Ordering::Relaxed), console_format: u32_at(x, 0x20), twinned: AtomicBool::new(false), entered: AtomicBool::new(false), stencil_entered: AtomicBool::new(false), inner: Mutex::new(Inner::default()) }))
        .clone();
    {
        let mut inner = cell.inner.lock().unwrap();
        inner.members += 1;
        if inner.made_in.is_none() && !BY_ADDRESS.with(std::cell::Cell::get) {
            inner.made_in = Some(pc_state);
        }
    }
    // `UCL_TRACE_FRAME`: the big ones, with where they are – two buffers at one title address
    // are one memory on the console
    if key.width >= 1920 && super::present::trace_frame() {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 96 {
            crate::xlog_info!(
                "frame trace: depth buffer with unordered access {res:#x}: {}x{}x{} mips {}, PC format {}, console format {}, {} {:#x}, made in PC state {pc_state:#x}{}",
                key.width,
                key.height,
                key.array,
                key.mips,
                key.format,
                u32_at(x, 0x20),
                if key.placed { "at title address" } else { "memory of its own, object" },
                key.at,
                if BY_ADDRESS.with(std::cell::Cell::get) { " (for a view by address)" } else { "" }
            );
        }
    }
    let gone = match OBJECTS.insert(res, Object { cell, state: pc_state, generation }) {
        None => {
            REGISTERED.fetch_add(1, Ordering::Release);
            Default::default()
        }
        // (an object UCL did not see released: its membership goes back)
        Some(old) => leave(cells, &old.cell),
    };
    drop(g);
    drop(gone);
    true
}

thread_local! {
    /// this thread is making the object of a view by address (`by_address`)
    static BY_ADDRESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the current thread is inside [`by_address`] (`view_at::resource_at_pinned`).
pub(super) fn in_by_address() -> bool {
    BY_ADDRESS.with(std::cell::Cell::get)
}

/// `f` makes the object of a view by address (`real::resource_at`): UCL makes it in COMMON, so
/// its state is not the one the title made the buffer in.
pub(super) fn by_address<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            BY_ADDRESS.with(|b| b.set(self.0));
        }
    }
    let prev = BY_ADDRESS.with(|b| b.replace(true));
    let _reset = Reset(prev);
    f()
}

/// One object of `cell` is gone; the last one takes the Cell with it, and its twins, which the
/// caller drops outside every lock (their Release goes through `real::res_release`).
#[must_use]
fn leave(cells: &mut HashMap<Key, Arc<Cell>>, cell: &Arc<Cell>) -> [Option<Twin>; 2] {
    let mut inner = cell.inner.lock().unwrap();
    inner.members = inner.members.saturating_sub(1);
    if inner.members == 0 && cells.get(&cell.key).is_some_and(|c| Arc::ptr_eq(c, cell)) {
        cells.remove(&cell.key);
        return std::mem::take(&mut inner.twins);
    }
    Default::default()
}

/// The last reference of `res` goes (`real::res_release`), or `real::adopt` evicts any residual
/// entry from a prior resource lifetime at `res`.
pub(super) fn forget(res: usize) {
    if res == 0 {
        return;
    }
    if NATIVE_REGISTERED.load(Ordering::Acquire) != 0 && NATIVE_RES.contains(res) {
        let _lifetime = NATIVE_LIFETIME.lock().unwrap_or_else(|e| e.into_inner());
        forget_native_only(res, None);
    }
    forget_twin_only(res, None);
}

/// Generation-checked [`forget`] for a non-last `Release` that raced its refcount to zero
/// (`!last && n == 0`): removes `res` only if its stored generation matches `expected_gen`,
/// preventing ABA erasure of a freshly adopted replacement at the same pointer.
pub(in crate::hle::d3d12x) fn forget_gen(res: usize, expected_gen: u64) {
    if res == 0 {
        return;
    }
    if NATIVE_REGISTERED.load(Ordering::Acquire) != 0 && NATIVE_RES.contains(res) {
        let _lifetime = NATIVE_LIFETIME.lock().unwrap_or_else(|e| e.into_inner());
        forget_native_only(res, Some(expected_gen));
    }
    forget_twin_only(res, Some(expected_gen));
}

/// What a UAV of a resource is made on (`resolve_uav`).
pub(super) enum Resolve {
    /// native Agility 1.621.0 depth+UAV resource and its spec-valid UAV view (no twin allocated)
    Native(*mut c_void, D3D12_UNORDERED_ACCESS_VIEW_DESC),
    /// the twin, and the view of it
    Twin(*mut c_void, D3D12_UNORDERED_ACCESS_VIEW_DESC),
    /// a depth buffer whose UAV stays a null view, and why
    Null(&'static str),
    /// not a depth buffer with unordered access
    NotOurs,
}

/// CreateUnorderedAccessView of `res` (description `rd`) with the title's view `view` as it came:
/// - a native depth+UAV resource (`ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS`) resolves
///   directly to itself with a spec-valid concrete UAV format and `PlaneSlice = 0` (no twin);
/// - a kept depth-only resource (`ALLOW_DEPTH_STENCIL` without `ALLOW_UNORDERED_ACCESS`) resolves
///   to its plane's twin (made now when there is none yet).
pub(super) unsafe fn resolve_uav(dev: *mut c_void, res: *mut c_void, rd: Option<&D3D12_RESOURCE_DESC>, view: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>) -> Resolve {
    let Some(rd) = rd.filter(|d| d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0) else {
        return Resolve::NotOurs;
    };
    if rd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 {
        return match native_depth_uav_view(rd, view) {
            Some(native_view) => {
                NATIVE_DEPTH_UAV_VIEWS.fetch_add(1, Ordering::Relaxed);
                Resolve::Native(res, native_view)
            }
            None => Resolve::Null("unsupported native depth UAV resource or view dimension"),
        };
    }
    if !enabled() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            crate::xlog_info!("D3D12.X: depth UAV twins are off (UCL_DEPTH_UAV_TWIN): a UAV of a depth buffer is a null view");
        }
        return Resolve::Null("UCL_DEPTH_UAV_TWIN is off");
    }
    if rd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || rd.SampleDesc.Count > 1 {
        return Resolve::Null("not a single-sample 2D depth buffer");
    }
    if view.is_some_and(|v| !matches!(v.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2D | D3D12_UAV_DIMENSION_TEXTURE2DARRAY)) {
        return Resolve::Null("not a 2D view");
    }
    // (no twin on a guessed state)
    let Some(o) = OBJECTS.get(res as usize) else { return Resolve::Null("UCL did not see the buffer created") };
    let key = o.cell.key;
    // `UCL_TRACE_FRAME`: which of the big buffers shaders get a UAV of, and of which plane
    if key.width >= 1920 && super::present::trace_frame() {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 96 {
            crate::xlog_info!(
                "frame trace: UAV of depth buffer {:#x} ({}x{} PC format {}, console format {}, at {:#x}): view format {}, its {} plane",
                res as usize,
                key.width,
                key.height,
                key.format,
                o.cell.console_format,
                key.at,
                view.map_or(-1, |v| v.Format.0),
                if stencil_view(view) { "stencil" } else { "depth" }
            );
        }
    }
    let stencil = stencil_view(view);
    if if stencil { !matches!(key.format, 19 | 44) } else { !matches!(key.format, 19 | 39 | 44 | 53) } {
        return Resolve::Null("its depth plane has no twin yet");
    }
    // (its states stay the title's: the twin would never be copied)
    if !stencil && (o.cell.inner.lock().unwrap().made_in.unwrap_or(o.state) | o.state) & UNORDERED_ACCESS != 0 {
        return Resolve::Null("the buffer was made in UNORDERED_ACCESS");
    }
    // (the Cell holds the twin)
    let Some((twin, _)) = plane_twin(&o, stencil as usize, dev) else { return Resolve::Null("the twin could not be made") };
    REDIRECTED.fetch_add(1, Ordering::Relaxed);
    Resolve::Twin(
        twin.as_raw(),
        if stencil {
            twin_view(view, key.array)
        } else {
            depth_twin_view(view, key.array, is_r16_depth(key.format, o.cell.console_format))
        },
    )
}

/// The twin of `plane` (0 depth, 1 stencil) of the buffer `o` is in, and its number: the one it
/// has, or one made now on the device `dev` (None: it could not be made).
unsafe fn plane_twin(o: &Object, plane: usize, dev: *mut c_void) -> Option<(ID3D12Resource, u64)> {
    let key = o.cell.key;
    let r16 = is_r16_depth(key.format, o.cell.console_format);
    let lazy = lazy_backing_enabled();
    {
        let inner = o.cell.inner.lock().unwrap();
        if let Some(t) = &inner.twins[plane] {
            return Some((t.res.clone(), t.n));
        }
    }
    // Create the PC twin (and eager staging buffer) strictly outside `o.cell.inner` so D3D12
    // creation / `real::adopt` / `depth_uav::forget` never run while holding `cell.inner`.
    let fmt = twin_format(key.format, o.cell.console_format, plane);
    let (candidate, is_lazy) = if lazy {
        match make_reserved_twin(dev, &key, fmt) {
            Some(r) => (r, true),
            None => (make_twin(dev, &key, fmt)?, false),
        }
    } else {
        (make_twin(dev, &key, fmt)?, false)
    };
    let candidate_through = if !is_lazy {
        if plane == 1 {
            make_through(dev, &key)
        } else if key.format == 44 {
            make_d24_through(dev, &key, r16)
        } else {
            None
        }
    } else {
        None
    };
    let (installed, t, n, through_for_prio, state, loser) = {
        let mut inner = o.cell.inner.lock().unwrap();
        if let Some(existing) = &inner.twins[plane] {
            (false, existing.res.clone(), existing.n, None, 0u32, Some((candidate, candidate_through)))
        } else {
            TWINS.fetch_add(1, Ordering::Relaxed);
            let n = MADE.fetch_add(1, Ordering::Relaxed) + 1;
            let (twin_entry, through_for_prio) = if is_lazy {
                LAZY_CREATED.fetch_add(1, Ordering::Relaxed);
                (Twin::lazy(candidate.clone(), n), None)
            } else {
                let prio = super::residency_priority::enabled().then(|| candidate_through.clone()).flatten();
                TWIN_RES.insert(candidate.as_raw() as usize, 1);
                (Twin::eager(candidate.clone(), n, candidate_through), prio)
            };
            inner.twins[plane] = Some(twin_entry);
            o.cell.twinned.store(true, Ordering::Relaxed);
            // (the state of the title's object; that of the UAV's own when the title made none)
            let state = inner.made_in.unwrap_or(o.state);
            (true, candidate, n, through_for_prio, state, None)
        }
    };
    drop(loser);
    if !installed {
        return Some((t, n));
    }
    if !is_lazy && super::residency_priority::enabled() {
        if let Some(d) = ID3D12Device::from_raw_borrowed(&dev) {
            super::residency_priority::set_resource(d, &t, super::residency_priority::ResidencyTier::High);
            if let Some(ref buf) = through_for_prio {
                super::residency_priority::set_resource(d, buf, super::residency_priority::ResidencyTier::High);
            }
        }
    }
    if n <= 8 || n.is_power_of_two() {
        let lazy_note = if is_lazy { " (lazy reserved, 0 B until first GPU use)" } else { "" };
        if plane == 1 {
            crate::xlog_info!(
                "D3D12.X: depth UAV twin #{n}: the stencil plane of a {}x{}x{} depth buffer (PC format {}, console format {}) at {:#x} is an R8 texture{lazy_note}; the buffer was made in state {:#x}",
                key.width,
                key.height,
                key.array,
                key.format,
                o.cell.console_format,
                key.at,
                state
            );
        } else {
            crate::xlog_info!(
                "D3D12.X: depth UAV twin #{n}: the depth plane of a {}x{}x{} depth buffer (PC format {}, console format {}) at {:#x} is an R{} texture{lazy_note}, copied from the plane when the title moves the buffer into UNORDERED_ACCESS and back when it moves it out; the buffer was made in state {:#x}",
                key.width,
                key.height,
                key.array,
                key.format,
                o.cell.console_format,
                key.at,
                if r16 { 16 } else { 32 },
                state
            );
        }
    }
    Some((t, n))
}

/// Ensure a lazy reserved twin (`plane`: 0 depth, 1 stencil) has physical tiles mapped onto a
/// dedicated `HIGH`-priority heap (and its `through` staging buffer created when needed: stencil
/// plane 1 or `R24G8_TYPELESS` depth plane 0). Fast-path no-op whenever the twin is already
/// backed and staged. Never holds `cell.inner` across `PAGES` or D3D12 heap creation.
unsafe fn ensure_twin_backed(o: &Object, plane: usize) -> Option<(ID3D12Resource, u64, Option<ID3D12Resource>)> {
    let wants_through = needs_through(o.cell.key.format, plane);
    let (res, n, need_backing, need_through) = {
        let inner = o.cell.inner.lock().unwrap();
        let t = inner.twins[plane].as_ref()?;
        if !t.unbacked && (!wants_through || t.through.is_some()) {
            return Some((t.res.clone(), t.n, t.through.clone()));
        }
        (t.res.clone(), t.n, t.unbacked, wants_through && t.through.is_none())
    };
    let mut dev_opt: Option<ID3D12Device> = None;
    res.GetDevice(&mut dev_opt).ok()?;
    let dev = dev_opt?;
    let dev_raw = dev.as_raw();
    let mapped = if need_backing {
        Some(super::vram::map_dedicated_reserved_resource(&dev, &res)?)
    } else {
        None
    };
    let made_through = if need_through {
        let buf = if plane == 1 {
            make_through(dev_raw, &o.cell.key)?
        } else {
            make_d24_through(dev_raw, &o.cell.key, is_r16_depth(o.cell.key.format, o.cell.console_format))?
        };
        if super::residency_priority::enabled() {
            super::residency_priority::set_resource(&dev, &buf, super::residency_priority::ResidencyTier::High);
        }
        Some(buf)
    } else {
        None
    };
    let mut dropped_heap: Option<ID3D12Heap> = None;
    let mut dropped_through: Option<ID3D12Resource> = None;
    let mut backed_bytes_log = 0u64;
    let result = {
        let mut inner = o.cell.inner.lock().unwrap();
        if let Some(t) = inner.twins[plane].as_mut() {
            if let Some((heap, bytes)) = mapped {
                if t.unbacked {
                    if let Ok(unk) = heap.cast::<windows::core::IUnknown>() {
                        let _ = t.res.SetPrivateDataInterface(&LAZY_TWIN_HEAP_GUID, &unk);
                    }
                    t.backing = Some(heap);
                    t.backing_bytes = bytes;
                    t.backing_device = dev_raw as usize;
                    t.unbacked = false;
                    TWIN_RES.insert(t.res.as_raw() as usize, 1);
                    add_lazy_backing_bytes(dev_raw as usize, bytes);
                    backed_bytes_log = bytes;
                } else {
                    dropped_heap = Some(heap);
                }
            }
            if let Some(buf) = made_through {
                if t.through.is_none() {
                    t.through = Some(buf);
                } else {
                    dropped_through = Some(buf);
                }
            }
            Some((t.res.clone(), t.n, t.through.clone()))
        } else {
            dropped_heap = mapped.map(|(h, _)| h);
            dropped_through = made_through;
            None
        }
    };
    drop(dropped_heap);
    drop(dropped_through);
    if backed_bytes_log > 0 {
        let k = LAZY_BACKED.fetch_add(1, Ordering::Relaxed) + 1;
        if k <= 8 || k.is_power_of_two() {
            let created = LAZY_CREATED.load(Ordering::Relaxed);
            crate::xlog_info!(
                "D3D12.X: depth UAV twin #{n} backed lazily on first GPU use ({} KiB, {k}/{created} lazy twins backed)",
                backed_bytes_log >> 10,
            );
        }
    }
    result
}

/// Whether the depth plane of `(pc_format, console_format)` holds 16-bit depth (`D16_UNORM` or
/// console `D16_UNORM_S8_UINT` 118..=120 widened to PC `R24G8_TYPELESS` 44).
fn is_r16_depth(pc_format: u32, console_format: u32) -> bool {
    pc_format == 53 || (pc_format == 44 && matches!(console_format, 118..=120))
}

/// Whether `plane` of a buffer with PC format `format` copies through a staging buffer.
fn needs_through(format: u32, plane: usize) -> bool {
    plane == 1 || (plane == 0 && format == 44)
}

/// The format of the twin of `plane` of a buffer of `(format, console_format)`: R8 for the
/// stencil plane, R16 for D16 and console D16S8 depth, R32 for D32, D32S8, and D24S8 depth.
fn twin_format(format: u32, console_format: u32, plane: usize) -> DXGI_FORMAT {
    match plane {
        1 => DXGI_FORMAT_R8_TYPELESS,
        _ if is_r16_depth(format, console_format) => DXGI_FORMAT_R16_TYPELESS,
        _ => DXGI_FORMAT_R32_TYPELESS,
    }
}

/// Where a buffer whose depth plane can have a twin rests while the title has it in
/// UNORDERED_ACCESS: COPY_SOURCE, the state the plane is copied into the twin from.
pub(super) const PARK: u32 = 0x800;
/// D3D12_RESOURCE_STATE_UNORDERED_ACCESS, DEPTH_WRITE, COPY_DEST
const UNORDERED_ACCESS: u32 = 0x8;
const DEPTH_WRITE: u32 = 0x10;
const COPY_DEST: u32 = 0x400;
/// The states in which nothing writes a depth plane: DEPTH_READ, NON_PIXEL_SHADER_RESOURCE,
/// PIXEL_SHADER_RESOURCE, INDIRECT_ARGUMENT, COPY_SOURCE, RESOLVE_SOURCE (and their sums).
const READ_ONLY: u32 = 0x20 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000;
/// D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY, END_ONLY
const BEGIN_ONLY: u32 = 1;
const END_ONLY: u32 = 2;

/// Staging metadata for converting between plane 0 of an `R24G8_TYPELESS` (`format == 44`)
/// depth buffer and its `R16_TYPELESS` (`r16`) or `R32_TYPELESS` (`!r16`) UAV twin.
pub(super) struct D24Staging {
    pub through: ID3D12Resource,
    pub r16: bool,
    pub width: u32,
    pub height: u32,
    pub mips: u16,
    pub array: u16,
}

/// A copy between depth plane subresources of a title's object and the same ones of the twin.
pub(super) struct PlaneCopy {
    /// the object the title's transition names
    pub depth: usize,
    /// the subresource the transition names (or D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)
    pub sub: u32,
    /// the depth plane's subresources it copies (the twin's have the same numbers)
    pub subs: Vec<u32>,
    pub twin: ID3D12Resource,
    /// Present for `R24G8_TYPELESS` (`format == 44`), which stages and packs/unpacks through a
    /// UAV buffer; `None` for formats (`19 | 39 | 53`) that copy directly via `CopyTextureRegion`.
    pub d24: Option<D24Staging>,
}

/// A copy between stencil plane subresources of a title's object and the same ones of the
/// stencil twin, through the twin's buffer.
pub(super) struct StencilCopy {
    /// the object the title's transition names
    pub depth: usize,
    /// the stencil plane's subresources it copies, as the twin numbers them (the buffer's are
    /// these + `first`)
    pub subs: Vec<u32>,
    /// the buffer's first stencil plane subresource
    pub first: u32,
    pub twin: ID3D12Resource,
    pub through: ID3D12Resource,
    pub width: u32,
    pub height: u32,
    pub mips: u16,
}

/// What goes on the PC list with a title's barriers (`plan_barriers`).
#[derive(Default)]
pub(super) struct Plan {
    /// before them, and before `to_plane`: stencil twins into stencil planes (the buffer in PARK)
    pub stencil_to_plane: Vec<StencilCopy>,
    /// after them, and after `to_twin`: stencil planes into their twins (the buffer in PARK)
    pub stencil_to_twin: Vec<StencilCopy>,
    /// before them: twins into depth planes (the buffer goes PARK → COPY_DEST / DEPTH_WRITE, the
    /// title's transition takes it on from there; the twin UNORDERED_ACCESS → COPY_SOURCE/SRV and back)
    pub to_plane: Vec<PlaneCopy>,
    /// after them: depth planes into twins (the buffer rests in PARK; the twin
    /// UNORDERED_ACCESS → COPY_DEST and back)
    pub to_twin: Vec<PlaneCopy>,
}

impl Plan {
    /// Consume every twin and stencil staging (`through`) resource referenced by this plan so
    /// the recording command list can retain strong COM references until reset and GPU retirement.
    pub(super) fn into_retained_resources(self) -> Vec<ID3D12Resource> {
        let cap = self.stencil_to_plane.len() * 2
            + self.stencil_to_twin.len() * 2
            + self.to_plane.len()
            + self.to_twin.len();
        let mut out = Vec::with_capacity(cap);
        for c in self.stencil_to_plane {
            out.push(c.twin);
            out.push(c.through);
        }
        for c in self.stencil_to_twin {
            out.push(c.twin);
            out.push(c.through);
        }
        for c in self.to_plane {
            out.push(c.twin);
            if let Some(d24) = c.d24 {
                out.push(d24.through);
            }
        }
        for c in self.to_twin {
            out.push(c.twin);
            if let Some(d24) = c.d24 {
                out.push(d24.through);
            }
        }
        out
    }
}

/// Whether the depth plane of `o`'s buffer can have a twin: a D32, D16, D32S8 or D24S8 buffer,
/// and the object was not made in UNORDERED_ACCESS (that object's states stay the title's).
fn plane_twinnable(o: &Object) -> bool {
    matches!(o.cell.key.format, 19 | 39 | 44 | 53) && o.state & UNORDERED_ACCESS == 0
}

/// Whether the title's transitions of `o` into and out of UNORDERED_ACCESS are parked.
fn parked(o: &Object) -> bool {
    plane_twinnable(o)
}

/// Fast sharded pre-check: true iff `any_kept()` is active AND at least one barrier in `barriers`
/// is either an aliasing barrier (`Type == 1`, which may invalidate `depth_in_step`) or a
/// transition (`Type == 0`) naming a registered parked depth-UAV object. When `false`,
/// [`plan_barriers`] is guaranteed to leave `barriers` and `in_step` unchanged, so callers can
/// skip `LISTS.lock()`, `GetType()`, and spilling inline barriers to the heap.
pub(super) fn barriers_may_need_plan(barriers: &[[u32; 8]]) -> bool {
    if !any_kept() {
        return false;
    }
    barriers.iter().any(|b| {
        b[0] == 1
            || (b[0] == 0 && {
                let res = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                OBJECTS.read(res, parked).unwrap_or(false)
            })
    })
}

/// The title's barriers `barriers` (PC D3D12_RESOURCE_BARRIERs as words, the console's bits
/// dropped) on a list (`direct`: a DIRECT one) as they go to the PC, and the copies around
/// them. A transition of an object whose depth plane can have a twin into or out of
/// UNORDERED_ACCESS goes into or out of `PARK` instead (also on lists that copy nothing, so the
/// buffer's states agree wherever the title moves it; a split one at its end, whole); on a
/// DIRECT list the twin is copied from the plane after a transition into it (the twin made
/// then, when there is none yet, except for D24S8 which only stages once a depth UAV exists)
/// and into the plane before a transition out of it.
///
/// `in_step` holds the Cells whose planes and twins are known to hold the same since a copy
/// earlier on this recording, with no transition to a state that writes the plane after it:
/// their copy into the twin is not done. It is the list's, and goes with its recording – what
/// another list did in between is not seen from here.
pub(super) fn plan_barriers(barriers: &mut Vec<[u32; 8]>, direct: bool, in_step: &mut Vec<u64>) -> Plan {
    plan_with(barriers, direct, in_step, &mut |res, o| unsafe {
        if twin_if_made(o).is_some() {
            return ensure_twin_backed(o, 0);
        }
        if o.cell.key.format == 44 {
            return None;
        }
        let r = res as *mut c_void;
        let mut dev: Option<ID3D12Device> = None;
        ID3D12Resource::from_raw_borrowed(&r)?.GetDevice(&mut dev).ok()?;
        plane_twin(o, 0, dev?.as_raw())?;
        ensure_twin_backed(o, 0)
    })
}

fn make_plane_copy(
    o: &Object,
    depth: usize,
    sub: u32,
    subs: Vec<u32>,
    twin: ID3D12Resource,
    through: Option<ID3D12Resource>,
) -> Option<PlaneCopy> {
    let key = o.cell.key;
    let d24 = if key.format == 44 {
        Some(D24Staging {
            through: through?,
            r16: is_r16_depth(key.format, o.cell.console_format),
            width: key.width,
            height: key.height,
            mips: key.mips.max(1),
            array: key.array.max(1),
        })
    } else {
        None
    };
    Some(PlaneCopy { depth, sub, subs, twin, d24 })
}

/// `plan_barriers` with `twin` giving the depth twin of an object (made when there is none).
fn plan_with(
    barriers: &mut Vec<[u32; 8]>,
    direct: bool,
    in_step: &mut Vec<u64>,
    twin: &mut dyn FnMut(usize, &Object) -> Option<(ID3D12Resource, u64, Option<ID3D12Resource>)>,
) -> Plan {
    let mut plan = Plan::default();
    if !any_kept() {
        return plan;
    }
    let mut out = Vec::with_capacity(barriers.len());
    for mut b in barriers.drain(..) {
        let res = (b[2] as u64 | (b[3] as u64) << 32) as usize;
        if b[0] == 1 {
            // Aliasing barrier (Before=+8, After=+16): memory may have been overwritten via an
            // aliased placement (e.g. a neighbouring transient texture in the same arena), so the
            // depth plane and its twin can no longer be assumed in step.
            let after_res = (b[4] as u64 | (b[5] as u64) << 32) as usize;
            if after_res == 0 {
                in_step.clear();
            } else if let Some(o) = OBJECTS.get(after_res) {
                let id = o.cell.id;
                in_step.retain(|&c| c != id);
            }
            out.push(b);
            continue;
        }
        let Some(o) = (b[0] == 0).then(|| OBJECTS.get(res)).flatten().filter(parked) else {
            out.push(b);
            continue;
        };
        let id = o.cell.id;
        let (flags, sub, mut before, mut after) = (b[1], b[4], b[5], b[6]);
        let (leaving, entering) = (before == UNORDERED_ACCESS, after == UNORDERED_ACCESS);
        let writes = |s: u32| s == 0 || s & !READ_ONLY != 0;
        if !leaving && !entering {
            if writes(after) {
                in_step.retain(|&c| c != id);
            }
            out.push(b);
            continue;
        }
        // a split transition is done whole at its end: the copies go where the buffer is in the
        // state the title left
        if flags & BEGIN_ONLY != 0 {
            continue;
        }
        b[1] = flags & !END_ONLY;
        // the depth plane's subresources the transition names (the stencil plane's come after them)
        let n = o.cell.key.mips.max(1) as u32 * o.cell.key.array.max(1) as u32;
        // (none for a D24S8: its depth plane has no twin)
        let subs: Vec<u32> = if !plane_twinnable(&o) {
            Vec::new()
        } else if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
            (0..n).collect()
        } else {
            (sub < n).then_some(sub).into_iter().collect()
        };
        let entered = &o.cell.entered;
        if !direct {
            let (has_d, has_s) = {
                let inner = o.cell.inner.lock().unwrap();
                (
                    inner.twins[0].as_ref().is_some_and(|t| t.unbacked),
                    inner.twins[1].as_ref().is_some_and(|t| t.unbacked),
                )
            };
            if entering {
                let names_stencil = sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES || (sub >= n && sub < 2 * n);
                if has_d && !subs.is_empty() {
                    let _ = unsafe { ensure_twin_backed(&o, 0) };
                }
                if has_s && names_stencil {
                    let _ = unsafe { ensure_twin_backed(&o, 1) };
                }
            }
            if o.cell.inner.lock().unwrap().twins[0].is_some() {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    crate::xlog_warn!("D3D12.X: a buffer with a depth UAV twin goes into or out of UNORDERED_ACCESS on a compute or copy list: the twin is not copied there");
                }
            }
        }
        let key = o.cell.key;
        // the stencil plane's subresources the transition names, and its twin when shaders were
        // given one: what they store there (a title's masks for its lighting) reaches the plane
        // on the way out of UNORDERED_ACCESS, and what was drawn into the plane reaches the twin
        // on the way in
        let stencil_subs: Vec<u32> = if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES { (0..n).collect() } else { (sub >= n && sub < 2 * n).then(|| sub - n).into_iter().collect() };
        let names_stencil = !stencil_subs.is_empty();
        let stencil_entered = &o.cell.stencil_entered;
        let stencil_wanted = !leaving || stencil_entered.load(Ordering::Relaxed);
        let stencil = (direct && names_stencil && stencil_wanted && matches!(key.format, 19 | 44)).then(|| stencil_twin_if_made(&o)).flatten().map(|(twin, through)| StencilCopy {
            depth: res,
            subs: stencil_subs,
            first: n,
            twin,
            through,
            width: key.width,
            height: key.height,
            mips: key.mips.max(1),
        });
        // (a twin whose last way in was not copied – on a compute list, or made since – holds
        // something else than the plane: not copied back, as for the depth plane)
        if entering && names_stencil {
            stencil_entered.store(stencil.is_some(), Ordering::Relaxed);
        }
        if let Some(s) = stencil {
            let c = STENCIL_COPIES[leaving as usize].fetch_add(1, Ordering::Relaxed) + 1;
            if c <= 2 || c.is_power_of_two() {
                crate::xlog_info!("D3D12.X: depth UAV twin: the stencil plane of depth buffer {res:#x} ({}x{}) and its twin: {} ({c} such copies so far)", key.width, key.height, if leaving { "the twin is copied into the plane on the way out of UNORDERED_ACCESS" } else { "the plane is copied into the twin on the way into UNORDERED_ACCESS" });
            }
            if leaving {
                plan.stencil_to_plane.push(s);
            } else {
                plan.stencil_to_twin.push(s);
            }
        }
        if leaving {
            before = PARK;
            // (a twin whose last way in was not copied holds something else than the plane: not
            // copied back – what the shaders wrote into it is lost, as without a twin)
            // (asked before the twin gets its memory: a title that moves its whole shadow cache out
            // of its first UNORDERED_ACCESS state backed 300 twins, 200 MB, for no copy)
            let t = (direct && !subs.is_empty() && entered.load(Ordering::Relaxed) && twin_if_made(&o).is_some())
                .then(|| unsafe { ensure_twin_backed(&o, 0) })
                .flatten();
            if let Some((t, k, through)) = t {
                if let Some(copy) = make_plane_copy(&o, res, sub, subs.clone(), t, through) {
                    before = if copy.d24.is_some() { DEPTH_WRITE } else { COPY_DEST };
                    let c = TO_PLANE.fetch_add(1, Ordering::Relaxed) + 1;
                    if c <= 4 || c.is_power_of_two() {
                        crate::xlog_info!("D3D12.X: depth UAV twin #{k}: the title moves depth buffer {res:#x} out of UNORDERED_ACCESS into state {after:#x}: the twin is copied into its depth plane first ({c} such copies so far)");
                    }
                    if copy.subs.len() as u32 == n && !in_step.contains(&id) {
                        in_step.push(id);
                    }
                    plan.to_plane.push(copy);
                }
            }
            if writes(after) {
                in_step.retain(|&c| c != id);
            }
        }
        if entering {
            after = PARK;
            // Stencil-only compute barriers must not cancel a pending writeback
            // of the independent depth plane recorded on a DIRECT list.
            if !direct && !subs.is_empty() {
                entered.store(false, Ordering::Relaxed);
            } else if !subs.is_empty() {
                // (a plane written since the copy that put the two in step: again)
                if in_step.contains(&id) && !writes(before) {
                    IN_STEP.fetch_add(1, Ordering::Relaxed);
                    entered.store(true, Ordering::Relaxed);
                } else if let Some((t, k, through)) = twin(res, &o) {
                    if let Some(copy) = make_plane_copy(&o, res, sub, subs, t, through) {
                        let c = TO_TWIN.fetch_add(1, Ordering::Relaxed) + 1;
                        if c <= 4 || c.is_power_of_two() {
                            crate::xlog_info!(
                                "D3D12.X: depth UAV twin #{k}: the title moves depth buffer {res:#x} from state {before:#x} into UNORDERED_ACCESS: its depth plane is copied into the twin ({c} such copies so far, {} not needed)",
                                IN_STEP.load(Ordering::Relaxed)
                            );
                        }
                        if copy.subs.len() as u32 == n && !in_step.contains(&id) {
                            in_step.push(id);
                        }
                        entered.store(true, Ordering::Relaxed);
                        plan.to_twin.push(copy);
                    } else {
                        entered.store(false, Ordering::Relaxed);
                    }
                } else {
                    entered.store(false, Ordering::Relaxed);
                }
            }
        }
        (b[5], b[6]) = (before, after);
        if before != after {
            out.push(b);
        }
    }
    *barriers = out;
    plan
}

/// Copies of a stencil plane into its twin, and of a twin into its plane.
static STENCIL_COPIES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Copies of stencil planes into their twins, and of twins into their planes, so far.
pub(super) fn stencil_copies() -> (u64, u64) {
    (STENCIL_COPIES[0].load(Ordering::Relaxed), STENCIL_COPIES[1].load(Ordering::Relaxed))
}

/// The stencil twin of `o`'s buffer and the buffer the two are copied through, when it has a
/// stencil twin (backing a lazy reserved twin and creating `through` on first actual use).
fn stencil_twin_if_made(o: &Object) -> Option<(ID3D12Resource, ID3D12Resource)> {
    let needs_lazy = {
        let inner = o.cell.inner.lock().unwrap();
        let t = inner.twins[1].as_ref()?;
        if !t.unbacked {
            return Some((t.res.clone(), t.through.clone()?));
        }
        true
    };
    if needs_lazy {
        let (res, _, through) = unsafe { ensure_twin_backed(o, 1)? };
        return Some((res, through?));
    }
    None
}

/// The row pitch of an 8-bit plane `width` texels wide in a buffer (D3D12_TEXTURE_DATA_PITCH_ALIGNMENT).
pub(super) fn stencil_pitch(width: u32) -> u32 {
    width.max(1).next_multiple_of(256)
}

/// The buffer a stencil plane of `key`'s shape and its twin are copied through: room for the
/// largest subresource (one is copied at a time), resting in COPY_DEST.
unsafe fn make_through(dev: *mut c_void, key: &Key) -> Option<ID3D12Resource> {
    if dev.is_null() {
        return None;
    }
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: (stencil_pitch(key.width) as u64 * key.height.max(1) as u64).next_multiple_of(0x1_0000),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut out = std::ptr::null_mut();
    let hr = super::real::dev_create_committed_resource(
        dev,
        &heap as *const _ as usize,
        0,
        &desc as *const _ as usize,
        D3D12_RESOURCE_STATE_COPY_DEST.0 as usize,
        0,
        &ID3D12Resource::IID as *const _ as *const windows_sys::core::GUID,
        &mut out,
    );
    if hr >= 0 && !out.is_null() {
        super::real::claim_committed_default(out as usize, super::real::CommittedOwner::DepthTwin);
        Some(ID3D12Resource::from_raw(out))
    } else {
        None
    }
}

/// The staging buffer an `R24G8_TYPELESS` depth plane and its twin convert through: holds both
/// the 4 B/px plane region (at offset 0) and the 2 or 4 B/px twin region (at `twin_off`), with
/// `ALLOW_UNORDERED_ACCESS`, resting in `COPY_DEST`.
unsafe fn make_d24_through(dev: *mut c_void, key: &Key, r16: bool) -> Option<ID3D12Resource> {
    if dev.is_null() {
        return None;
    }
    let (_, _, _, total_bytes) = d24_staging_layout(key.width, key.height, r16);
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total_bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out = std::ptr::null_mut();
    let hr = super::real::dev_create_committed_resource(
        dev,
        &heap as *const _ as usize,
        0,
        &desc as *const _ as usize,
        D3D12_RESOURCE_STATE_COPY_DEST.0 as usize,
        0,
        &ID3D12Resource::IID as *const _ as *const windows_sys::core::GUID,
        &mut out,
    );
    if hr >= 0 && !out.is_null() {
        super::real::claim_committed_default(out as usize, super::real::CommittedOwner::DepthTwin);
        Some(ID3D12Resource::from_raw(out))
    } else {
        None
    }
}

/// The depth twin of `o`'s buffer when it has one, its number, and its staging buffer (if any).
fn twin_if_made(o: &Object) -> Option<(ID3D12Resource, u64, Option<ID3D12Resource>)> {
    o.cell.inner.lock().unwrap().twins[0].as_ref().map(|t| (t.res.clone(), t.n, t.through.clone()))
}

/// A UAV of a depth buffer stays a null view (`Resolve::Null`), counted overall and per
/// `(pc_format, view_format)` pair so any uncovered depth format surfaces clearly in logs.
pub(super) fn null_view(why: &'static str, pc_format: u32, view_format: u32) {
    #[cfg(test)]
    NULL_REASONS.lock().unwrap().push(why);
    let n = NULL_VIEWS.fetch_add(1, Ordering::Relaxed) + 1;
    let per_fmt = {
        static BY_FMT: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
        let mut g = BY_FMT.lock().unwrap();
        let e = g.get_or_insert_with(HashMap::new).entry((pc_format, view_format)).or_insert(0);
        *e += 1;
        *e
    };
    if per_fmt <= 4 || per_fmt.is_power_of_two() || n <= 4 || n.is_power_of_two() {
        crate::xlog_warn!(
            "D3D12.X: a UAV of a depth buffer stays a null view ({why}, PC format {pc_format}, view format {view_format}): {per_fmt} for this format, {n} total"
        );
    }
}

#[cfg(test)]
static NULL_REASONS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// What a ClearUnorderedAccessView* goes to the PC with (`clear_target`).
#[derive(Debug, PartialEq)]
pub(super) enum Clear {
    /// the resource the title gave
    AsIs,
    /// the twin the slot's view names
    Twin(usize),
    /// nothing: what the slot's view names is not known, or it is a null view
    NotDone,
}

/// ClearUnorderedAccessView* of `res` through a GPU slot whose UAV in the shared heap names
/// `named` (`console_heap::names_of`; None: the slot is not in the shared heap). The PC clear of
/// a view of a twin must name the twin: the depth buffer with the twin's view is an invalid pair.
/// A buffer with a twin whose slot names 0 or `GONE` is not cleared: 0 is also what a copy from a
/// slot outside the shared heap notes, and that copy may hold the twin's view.
#[cfg(test)]
pub(super) fn clear_target(res: usize, named: Option<usize>) -> Clear {
    match clear_target_retained(res, named) {
        ClearRetained::AsIs => Clear::AsIs,
        ClearRetained::Twin(twin) => Clear::Twin(twin.as_raw() as usize),
        ClearRetained::SkippedZeroUnbacked | ClearRetained::NotDone => Clear::NotDone,
    }
}

/// Owned variant of [`Clear`] returned by [`clear_target_retained_with_values`] so the recording
/// command list keeps a strong COM reference to the resolved twin across submission and GPU completion.
pub(super) enum ClearRetained {
    /// the resource the title gave
    AsIs,
    /// strong reference to the twin the slot's view names
    Twin(ID3D12Resource),
    /// bit-zero clear on an unbacked lazy reserved twin: skipped as a no-op so the twin stays 0 B
    SkippedZeroUnbacked,
    /// nothing: what the slot's view names is not known, or it is a null view
    NotDone,
}

/// Like [`clear_target`], cloning the resolved twin under the cell lock so a concurrent release of
/// the source depth buffer cannot drop the twin before the recording list retains it.
#[cfg(test)]
pub(super) fn clear_target_retained(res: usize, named: Option<usize>) -> ClearRetained {
    clear_target_retained_with_values(res, named, None, false)
}

/// Like [`clear_target_retained`], inspecting the 4 raw clear words (`values`, with `is_float`
/// distinguishing `ClearUnorderedAccessViewFloat` from `Uint`): when the matched lazy twin is
/// still `unbacked` and `values` is bit-exact `[0, 0, 0, 0]`, skips physical heap backing and
/// returns [`ClearRetained::SkippedZeroUnbacked`]; non-zero clears still back the twin before
/// returning [`ClearRetained::Twin`].
pub(super) fn clear_target_retained_with_values(
    res: usize,
    named: Option<usize>,
    values: Option<[u32; 4]>,
    is_float: bool,
) -> ClearRetained {
    if !any() {
        return ClearRetained::AsIs;
    }
    let Some(o) = OBJECTS.get(res) else { return ClearRetained::AsIs };
    let inner = o.cell.inner.lock().unwrap();
    let twins = inner.twins.each_ref().map(|t| t.as_ref().map(|t| t.res.as_raw() as usize));
    match clear_choice(twins, named) {
        Clear::Twin(n) => {
            let matched = inner
                .twins
                .iter()
                .enumerate()
                .find_map(|(plane, t)| t.as_ref().filter(|t| t.res.as_raw() as usize == n).map(|t| (plane, t.res.clone(), t.unbacked, t.n)));
            drop(inner);
            match matched {
                Some((plane, twin, unbacked, twin_n)) => {
                    if unbacked {
                        if zero_clear_skip_enabled() && values_all_zero(values) {
                            let k = ZERO_CLEARS_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
                            if k == 1 || k.is_power_of_two() {
                                crate::xlog_info!(
                                    "D3D12.X: depth UAV twin: skipped backing unbacked lazy twin #{twin_n} on bit-zero ClearUnorderedAccessView ({k} zero clears skipped)"
                                );
                            }
                            return ClearRetained::SkippedZeroUnbacked;
                        }
                        let nz = NONZERO_UNBACKED_CLEARS.fetch_add(1, Ordering::Relaxed) + 1;
                        if nz <= 4 || nz.is_power_of_two() {
                            let key = o.cell.key;
                            crate::xlog_info!(
                                "D3D12.X: depth UAV twin #{twin_n} backed on non-zero ClearUnorderedAccessView{} (plane {plane}, {}x{}x{} fmt {}, values {:08x?}; {nz} non-zero unbacked clears)",
                                if is_float { "Float" } else { "Uint" },
                                key.width,
                                key.height,
                                key.array,
                                key.format,
                                values,
                            );
                        }
                        if unsafe { ensure_twin_backed(&o, plane) }.is_none() {
                            CLEARS_NOT_DONE.fetch_add(1, Ordering::Relaxed);
                            return ClearRetained::NotDone;
                        }
                    }
                    UAV_CLEARS.fetch_add(1, Ordering::Relaxed);
                    ClearRetained::Twin(twin)
                }
                None => {
                    CLEARS_NOT_DONE.fetch_add(1, Ordering::Relaxed);
                    ClearRetained::NotDone
                }
            }
        }
        Clear::NotDone => {
            drop(inner);
            CLEARS_NOT_DONE.fetch_add(1, Ordering::Relaxed);
            ClearRetained::NotDone
        }
        Clear::AsIs => ClearRetained::AsIs,
    }
}

struct RetainedRetirements {
    pending: Vec<(super::alloc_pool::SubmissionReceipt, Vec<ID3D12Resource>)>,
    poisoned: Vec<ID3D12Resource>,
    poisoned_raws: Option<HashSet<usize>>,
}

impl RetainedRetirements {
    const fn new() -> Self {
        Self { pending: Vec::new(), poisoned: Vec::new(), poisoned_raws: None }
    }
}

static RETIRING_RESOURCES: Mutex<RetainedRetirements> = Mutex::new(RetainedRetirements::new());
static RETIRING_PENDING: AtomicUsize = AtomicUsize::new(0);

fn dedup_resources<'a>(resources: impl Iterator<Item = &'a ID3D12Resource>) -> Vec<ID3D12Resource> {
    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for res in resources {
        if seen.insert(res.as_raw() as usize) {
            unique.push(res.clone());
        }
    }
    unique
}

/// Keep the `depth_uav` twins and staging buffers referenced by one executed title submission
/// alive until its exact queue receipt completes.
pub(super) fn retire_retained<'a>(
    receipt: super::alloc_pool::SubmissionReceipt,
    resources: impl Iterator<Item = &'a ID3D12Resource>,
) {
    if receipt.is_complete() {
        return;
    }
    let unique = dedup_resources(resources);
    if unique.is_empty() {
        return;
    }
    {
        let mut retiring = RETIRING_RESOURCES.lock().unwrap();
        retiring.pending.push((receipt, unique));
        RETIRING_PENDING.store(retiring.pending.len(), Ordering::Release);
    }
    sweep_retained();
}

/// Native execution began with `depth_uav` companion resources but no exact completion marker
/// could be recorded. Retain them permanently rather than risking a GPU use-after-free.
pub(super) fn poison_retained<'a>(resources: impl Iterator<Item = &'a ID3D12Resource>) {
    let unique = dedup_resources(resources);
    if unique.is_empty() {
        return;
    }
    sweep_retained();
    let duplicates = {
        let retiring = &mut *RETIRING_RESOURCES.lock().unwrap();
        let seen = retiring.poisoned_raws.get_or_insert_with(HashSet::new);
        let mut duplicates = Vec::new();
        for res in unique {
            if seen.insert(res.as_raw() as usize) {
                retiring.poisoned.push(res);
            } else {
                duplicates.push(res);
            }
        }
        duplicates
    };
    drop(duplicates);
}

/// Release every `depth_uav` companion batch whose submission receipt has completed on the GPU.
/// Fence polling and COM Releases both run outside `RETIRING_RESOURCES`.
pub(super) fn sweep_retained() {
    if RETIRING_PENDING.load(Ordering::Acquire) == 0 {
        return;
    }
    let probes = {
        let retiring = RETIRING_RESOURCES.lock().unwrap();
        let mut probes = HashMap::new();
        for (receipt, _) in &retiring.pending {
            probes.entry(receipt.fence_identity()).or_insert_with(|| receipt.clone());
        }
        probes
    };
    let observed: HashMap<usize, u64> = probes
        .into_iter()
        .map(|(id, receipt)| (id, receipt.completed_value()))
        .collect();
    let retired = {
        let mut retiring = RETIRING_RESOURCES.lock().unwrap();
        let mut retired = Vec::new();
        let mut i = 0;
        while i < retiring.pending.len() {
            let done = observed
                .get(&retiring.pending[i].0.fence_identity())
                .is_some_and(|&completed| completed >= retiring.pending[i].0.target_value());
            if done {
                retired.push(retiring.pending.swap_remove(i));
            } else {
                i += 1;
            }
        }
        RETIRING_PENDING.store(retiring.pending.len(), Ordering::Release);
        retired
    };
    drop(retired);
}

/// `clear_target` for a buffer with the twins `twins`: the twin when the view names one; not
/// done when what it names is not known (a null view clears nothing either); else as it came
/// (a view of another resource).
fn clear_choice(twins: [Option<usize>; 2], named: Option<usize>) -> Clear {
    if twins.iter().all(Option::is_none) {
        return Clear::AsIs;
    }
    match named {
        None | Some(0) | Some(super::console_heap::GONE) => Clear::NotDone,
        Some(n) if twins.contains(&Some(n)) => Clear::Twin(n),
        Some(_) => Clear::AsIs,
    }
}

/// `UCL_DUMP_TARGETS`: every twin alive, with its tag in the dump ("twin<n> <plane>"). Each
/// rests in UNORDERED_ACCESS.
pub(super) fn twins_to_dump() -> Vec<(String, ID3D12Resource)> {
    if !any() {
        return Vec::new();
    }
    let cells: Vec<Arc<Cell>> = KEY_STATE.lock().unwrap().as_ref().map_or(Vec::new(), |s| s.cells.values().filter(|c| c.twinned.load(Ordering::Relaxed)).cloned().collect());
    let mut out = Vec::new();
    for c in cells {
        let inner = c.inner.lock().unwrap();
        for (t, plane) in inner.twins.iter().zip(["depth", "stencil"]) {
            if let Some(t) = t.as_ref().filter(|t| !t.unbacked) {
                out.push((format!("twin{} {plane}", t.n), t.res.clone()));
            }
        }
    }
    out
}

/// `UCL_DUMP_TARGETS`: what the twin dumped as `tag` (`twins_to_dump`) into the readback buffer
/// `rb` at `fp` holds: its most frequent values, how many differ and the share of zeros.
pub(super) unsafe fn log_values(rb: &ID3D12Resource, fp: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, tag: &str) {
    let mut p: *mut c_void = std::ptr::null_mut();
    if rb.Map(0, None, Some(&mut p)).is_err() || p.is_null() {
        return;
    }
    let f = &fp.Footprint;
    let len = (rb.GetDesc().Width as usize).saturating_sub(fp.Offset as usize);
    let data = std::slice::from_raw_parts((p as *const u8).add(fp.Offset as usize), len);
    let is_r16 = matches!(f.Format, DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_R16_UINT);
    let (values, distinct, zero) = if is_r16 {
        let counts = u16_counts(data, f.Width as usize, f.Height as usize, f.RowPitch as usize);
        let (top, distinct, zero) = most_frequent_u16(&counts);
        let values = top.iter().map(|(v, c)| format!("{v} ×{c}")).collect::<Vec<_>>().join(", ");
        (values, distinct, zero)
    } else {
        let counts = byte_counts(data, f.Width as usize, f.Height as usize, f.RowPitch as usize);
        let (top, distinct, zero) = most_frequent(&counts);
        let values = top.iter().map(|(v, c)| format!("{v} ×{c}")).collect::<Vec<_>>().join(", ");
        (values, distinct, zero)
    };
    rb.Unmap(0, None);
    let (n, plane) = tag.strip_prefix("twin").and_then(|t| t.split_once(' ')).unwrap_or((tag, ""));
    crate::xlog_info!("D3D12.X: target dump: depth UAV twin #{n} ({}x{}, {plane}, fmt={}): {values} ({distinct} distinct values, {zero:.1} % zero)", f.Width, f.Height, f.Format.0);
}

/// Texels by 16-bit value of a `w`x`h` R16 image whose rows start `pitch` bytes apart.
fn u16_counts(data: &[u8], w: usize, h: usize, pitch: usize) -> Vec<u64> {
    let mut c = vec![0u64; 65536];
    let row_bytes = w.saturating_mul(2);
    for y in 0..h {
        let Some(row) = data.get(y * pitch..y * pitch + row_bytes) else { break };
        for chunk in row.chunks_exact(2) {
            let v = u16::from_le_bytes([chunk[0], chunk[1]]);
            c[v as usize] += 1;
        }
    }
    c
}

/// The eight most frequent 16-bit values with their counts, distinct count, and % zero.
fn most_frequent_u16(c: &[u64]) -> (Vec<(u16, u64)>, usize, f64) {
    let mut v: Vec<(u16, u64)> = c.iter().enumerate().filter(|&(_, &cnt)| cnt != 0).map(|(i, &cnt)| (i as u16, cnt)).collect();
    let distinct = v.len();
    let total: u64 = c.iter().sum();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(8);
    let zero_cnt = c.first().copied().unwrap_or(0);
    (v, distinct, if total == 0 { 0.0 } else { zero_cnt as f64 * 100.0 / total as f64 })
}

/// Texels by byte value of a `w`x`h` 8-bit image whose rows start `pitch` bytes apart (the
/// padding after each row is not counted; a short buffer ends the count).
fn byte_counts(data: &[u8], w: usize, h: usize, pitch: usize) -> [u64; 256] {
    let mut c = [0u64; 256];
    for y in 0..h {
        let Some(row) = data.get(y * pitch..y * pitch + w) else { break };
        for &v in row {
            c[v as usize] += 1;
        }
    }
    c
}

/// The eight most frequent values with their counts (most first; equal counts: the smaller
/// value first), the number of distinct values and the share of zeros in %.
fn most_frequent(c: &[u64; 256]) -> (Vec<(u8, u64)>, usize, f64) {
    let mut v: Vec<(u8, u64)> = (0..256).filter(|&i| c[i] != 0).map(|i| (i as u8, c[i])).collect();
    let distinct = v.len();
    let total: u64 = c.iter().sum();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(8);
    (v, distinct, if total == 0 { 0.0 } else { c[0] as f64 * 100.0 / total as f64 })
}

/// A lazy 0-byte reserved twin of `key` (`UCL_DEPTH_UAV_LAZY_BACKING=1`), in `UNORDERED_ACCESS`.
/// Physical VRAM is mapped onto a dedicated `DEFAULT` heap on first GPU use (`ensure_twin_backed`).
unsafe fn make_reserved_twin(dev: *mut c_void, key: &Key, format: DXGI_FORMAT) -> Option<ID3D12Resource> {
    if dev.is_null() {
        return None;
    }
    let d = ID3D12Device::from_raw_borrowed(&dev)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: key.width as u64,
        Height: key.height,
        DepthOrArraySize: key.array.max(1),
        MipLevels: key.mips,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    super::real::native_create_reserved_resource(d, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32).ok()
}

/// A plane's twin of `key`: `format` (`twin_format`) with unordered access, of the buffer's
/// size, array and mips, in UNORDERED_ACCESS. Made through `real::dev_create_committed_resource`:
/// a PC resource, adopted, never in title memory.
unsafe fn make_twin(dev: *mut c_void, key: &Key, format: DXGI_FORMAT) -> Option<ID3D12Resource> {
    if dev.is_null() {
        return None;
    }
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: key.width as u64,
        Height: key.height,
        DepthOrArraySize: key.array.max(1),
        MipLevels: key.mips,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut out = std::ptr::null_mut();
    let hr = super::real::dev_create_committed_resource(
        dev,
        &heap as *const _ as usize,
        0,
        &desc as *const _ as usize,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as usize,
        0,
        &ID3D12Resource::IID as *const _ as *const windows_sys::core::GUID,
        &mut out,
    );
    if hr >= 0 && !out.is_null() {
        super::real::claim_committed_default(out as usize, super::real::CommittedOwner::DepthTwin);
        Some(ID3D12Resource::from_raw(out))
    } else {
        None
    }
}

/// The view names the stencil plane: plane slice 1, or a stencil or 8-bit format.
fn stencil_view(view: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>) -> bool {
    let Some(v) = view else { return false };
    let plane = unsafe {
        match v.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => v.Anonymous.Texture2D.PlaneSlice,
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => v.Anonymous.Texture2DArray.PlaneSlice,
            _ => 0,
        }
    };
    plane == 1 || matches!(v.Format.0, 22 | 47 | 60..=64 | 120)
}

/// The twin's view: the title's (a Texture2D or Texture2DArray one when it gave none) on plane 0,
/// R8_UINT or the 8-bit class the title asked for (UNORM, SNORM, SINT).
fn twin_view(view: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>, array: u16) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut v = plane_view(view, array);
    v.Format = match v.Format {
        f @ (DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_R8_SNORM | DXGI_FORMAT_R8_SINT) => f,
        _ => DXGI_FORMAT_R8_UINT,
    };
    v
}

/// The depth twin's view (`r16`: of a D16's R16 twin, else of an R32 one): the title's on plane
/// 0, as `twin_view`'s; R32_FLOAT or R16_UNORM – the depth as a shader reads it – unless the
/// title asked for another class of the twin's size (R32_UINT, R16_UINT …).
fn depth_twin_view(view: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>, array: u16, r16: bool) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut v = plane_view(view, array);
    v.Format = match (r16, v.Format) {
        (false, f @ (DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_SINT)) => f,
        (false, _) => DXGI_FORMAT_R32_FLOAT,
        (true, f @ (DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R16_SNORM | DXGI_FORMAT_R16_SINT | DXGI_FORMAT_R16_FLOAT)) => f,
        (true, _) => DXGI_FORMAT_R16_UNORM,
    };
    v
}

/// The title's view (a Texture2D or Texture2DArray one of the whole buffer when it gave none)
/// on plane 0, its format as it came.
fn plane_view(view: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>, array: u16) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut v = match view {
        Some(v) => *v,
        None if array > 1 => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 0, ArraySize: array as u32, PlaneSlice: 0 } },
            ..Default::default()
        },
        None => D3D12_UNORDERED_ACCESS_VIEW_DESC { ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, ..Default::default() },
    };
    match v.ViewDimension {
        D3D12_UAV_DIMENSION_TEXTURE2D => v.Anonymous.Texture2D.PlaneSlice = 0,
        D3D12_UAV_DIMENSION_TEXTURE2DARRAY => v.Anonymous.Texture2DArray.PlaneSlice = 0,
        _ => {}
    }
    v
}

/// Whether `res` is kept (`barrier_groups`: its way into UNORDERED_ACCESS is `plan_barriers`'s).
pub(super) fn kept(res: usize) -> bool {
    any_kept() && OBJECTS.contains(res)
}

/// (tests) Whether `res` is tracked as a live native Agility 1.621.0 depth+UAV resource.
#[cfg(test)]
pub(super) fn is_native(res: usize) -> bool {
    NATIVE_REGISTERED.load(Ordering::Relaxed) != 0 && NATIVE_RES.contains(res)
}

/// (tests) The state line L2 gives for the buffer `res` is in, and whether that buffer has a
/// title address.
#[cfg(test)]
pub(super) fn made_in(res: usize) -> Option<(Option<u32>, Option<usize>)> {
    let o = OBJECTS.get(res)?;
    let made_in = o.cell.inner.lock().unwrap().made_in;
    Some((made_in, o.cell.key.placed.then_some(o.cell.key.at)))
}

/// Non-blocking check whether `res` currently has any live depth/stencil UAV twin resource(s).
/// Returns `None` on cell lock contention so callers conservatively fail closed.
pub(super) fn try_has_twin_nonblocking(res: usize) -> Option<bool> {
    if !any() || res == 0 {
        return Some(false);
    }
    let Some(o) = OBJECTS.get(res) else {
        return Some(false);
    };
    let g = o.cell.inner.try_lock().ok()?;
    Some(g.twins.iter().any(|t| t.is_some()))
}

/// Non-blocking lookup of any live UAV twin resource(s) (depth/stencil) backing `res`.
/// Returns `None` if `res` has no twins or if the cell lock is contended.
pub(super) fn try_twins_of(res: usize) -> Option<Vec<usize>> {
    let o = OBJECTS.get(res)?;
    let g = o.cell.inner.try_lock().ok()?;
    let mut out = Vec::new();
    for twin in g.twins.iter().flatten() {
        let raw = twin.res.as_raw() as usize;
        if raw != 0 && !out.contains(&raw) {
            out.push(raw);
        }
    }
    (!out.is_empty()).then_some(out)
}

/// (tests) The stencil twin of the buffer `res` is in.
#[cfg(test)]
pub(super) fn twin_of(res: usize) -> Option<usize> {
    OBJECTS.get(res)?.cell.inner.lock().unwrap().twins[1].as_ref().map(|t| t.res.as_raw() as usize)
}

/// (tests) The depth twin of the buffer `res` is in.
#[cfg(test)]
pub(super) fn depth_twin_of(res: usize) -> Option<usize> {
    OBJECTS.get(res)?.cell.inner.lock().unwrap().twins[0].as_ref().map(|t| t.res.as_raw() as usize)
}

/// (tests) Copies of depth planes into their twins, of twins into their planes, and copies into
/// twins not done since the two were in step.
#[cfg(test)]
pub(super) fn plane_copies() -> (u64, u64, u64) {
    (TO_TWIN.load(Ordering::Relaxed), TO_PLANE.load(Ordering::Relaxed), IN_STEP.load(Ordering::Relaxed))
}

/// (tests) The object a DSV handle names.
#[cfg(test)]
pub(super) fn dsv_names(handle: usize) -> Option<usize> {
    DSVS.get(handle).map(|d| d.res)
}

/// (tests) Twins made, twins alive, UAVs made on a twin, and the reasons of the null views so far.
#[cfg(test)]
pub(super) fn counts() -> (u64, usize, u64, Vec<&'static str>) {
    (MADE.load(Ordering::Relaxed), TWINS.load(Ordering::Relaxed), REDIRECTED.load(Ordering::Relaxed), NULL_REASONS.lock().unwrap().clone())
}

/// (tests) UAV clears done on a twin, and not done.
#[cfg(test)]
pub(super) fn clears() -> (u64, u64) {
    (UAV_CLEARS.load(Ordering::Relaxed), CLEARS_NOT_DONE.load(Ordering::Relaxed))
}

/// (tests) Bit-zero UAV clears skipped on unbacked lazy twins.
#[cfg(test)]
pub(super) fn zero_clears_skipped() -> u64 {
    ZERO_CLEARS_SKIPPED.load(Ordering::Relaxed)
}

/// (tests) Register a 2D depth+UAV buffer and plant pre-built stand-in depth and/or stencil twins.
#[cfg(test)]
pub(super) fn register_with_twins_for_test(
    res: usize,
    width: u32,
    height: u32,
    console_format: u32,
    pc_state: u32,
    depth_twin: Option<ID3D12Resource>,
    stencil_twin: Option<(ID3D12Resource, ID3D12Resource)>,
) -> bool {
    let mut x = [0u8; 0x38];
    x[0..4].copy_from_slice(&(D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32).to_le_bytes());
    x[0x10..0x18].copy_from_slice(&(width as u64).to_le_bytes());
    x[0x18..0x1C].copy_from_slice(&height.to_le_bytes());
    x[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
    x[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
    x[0x20..0x24].copy_from_slice(&console_format.to_le_bytes());
    x[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    x[0x30..0x34].copy_from_slice(&6u32.to_le_bytes());
    if !register(res, &x, None, pc_state) {
        return false;
    }
    let Some(o) = OBJECTS.get(res) else { return false };
    let mut inner = o.cell.inner.lock().unwrap();
    if let Some(twin) = depth_twin {
        TWINS.fetch_add(1, Ordering::Relaxed);
        inner.twins[0] = Some(Twin::eager(twin, 0, None));
        o.cell.twinned.store(true, Ordering::Relaxed);
    }
    if let Some((twin, through)) = stencil_twin {
        TWINS.fetch_add(1, Ordering::Relaxed);
        inner.twins[1] = Some(Twin::eager(twin, 0, Some(through)));
        o.cell.twinned.store(true, Ordering::Relaxed);
    }
    true
}

#[cfg(test)]
pub(super) fn sweep_retained_for_test() {
    sweep_retained();
}

/// CreateDepthStencilView of `res` at `handle` with D3D12_DSV_FLAGS `flags`.
pub(super) fn note_dsv(handle: usize, res: usize, flags: u32) {
    if REGISTERED.load(Ordering::Relaxed) == 0 && DSV_ENTRIES.load(Ordering::Relaxed) == 0 {
        return;
    }
    match OBJECTS.get(res) {
        Some(o) => {
            if DSVS.insert(handle, Dsv { res, flags, cell: Arc::downgrade(&o.cell) }).is_none() {
                DSV_ENTRIES.fetch_add(1, Ordering::Relaxed);
            }
        }
        None => forget_dsv(handle),
    }
}

/// The `Cell::id` of the kept depth buffer a DSV handle names, so `ClearDepthStencilView`
/// can invalidate `depth_in_step` when the depth plane is cleared directly.
pub(super) fn cell_id_of_dsv(handle: usize) -> Option<u64> {
    if DSV_ENTRIES.load(Ordering::Relaxed) == 0 {
        return None;
    }
    DSVS.get(handle)?.cell.upgrade().map(|c| c.id)
}

/// The D3D12_DSV_FLAGS of the DSV at `handle` when it names a kept buffer (`UCL_TRACE_FRAME`).
pub(super) fn dsv_flags(handle: usize) -> Option<u32> {
    if DSV_ENTRIES.load(Ordering::Relaxed) == 0 {
        return None;
    }
    DSVS.get(handle).map(|d| d.flags)
}

fn forget_dsv(handle: usize) {
    if DSV_ENTRIES.load(Ordering::Relaxed) != 0 && DSVS.remove(handle).is_some() {
        DSV_ENTRIES.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The DSV handle increment of `dev`, read once.
unsafe fn dsv_increment(dev: *mut c_void) -> u64 {
    static INC: AtomicU32 = AtomicU32::new(0);
    let mut inc = INC.load(Ordering::Relaxed);
    if inc == 0 {
        let Some(d) = ID3D12Device::from_raw_borrowed(&dev) else { return 0 };
        inc = d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        INC.store(inc, Ordering::Relaxed);
    }
    inc as u64
}

/// CopyDescriptorsSimple of `n` DSVs from `src` to `dst`: each destination names what its source
/// names, or nothing.
pub(super) unsafe fn dsvs_copied(dev: *mut c_void, n: u32, dst: u64, src: u64) {
    if DSV_ENTRIES.load(Ordering::Relaxed) == 0 {
        return;
    }
    copy_dsvs(n, dst, src, dsv_increment(dev));
}

/// CopyDescriptors of DSVs: destination and source ranges (start, length; no lengths: 1 each)
/// walked in step.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dsv_ranges_copied(dev: *mut c_void, nd: u32, dsts: *const u64, dsizes: *const u32, ns: u32, srcs: *const u64, ssizes: *const u32) {
    if DSV_ENTRIES.load(Ordering::Relaxed) == 0 || dsts.is_null() || srcs.is_null() {
        return;
    }
    let ranges = |starts: *const u64, sizes: *const u32, n: u32| -> Vec<(u64, u32)> {
        (0..n as usize).map(|r| (*starts.add(r), if sizes.is_null() { 1 } else { *sizes.add(r) })).collect()
    };
    let inc = dsv_increment(dev);
    for (dst, src, n) in pieces(&ranges(dsts, dsizes, nd), &ranges(srcs, ssizes, ns), inc) {
        copy_dsvs(n, dst, src, inc);
    }
}

/// Destination and source ranges cut where either one ends: (dst, src, n) runs.
fn pieces(dsts: &[(u64, u32)], srcs: &[(u64, u32)], inc: u64) -> Vec<(u64, u64, u32)> {
    let (mut out, mut d, mut s, mut dk, mut sk) = (Vec::new(), 0, 0, 0u32, 0u32);
    while d < dsts.len() && s < srcs.len() {
        let n = (dsts[d].1 - dk).min(srcs[s].1 - sk);
        if n > 0 {
            out.push((dsts[d].0 + dk as u64 * inc, srcs[s].0 + sk as u64 * inc, n));
        }
        dk += n;
        sk += n;
        if dk == dsts[d].1 {
            (d, dk) = (d + 1, 0);
        }
        if sk == srcs[s].1 {
            (s, sk) = (s + 1, 0);
        }
    }
    out
}

fn copy_dsvs(n: u32, dst: u64, src: u64, inc: u64) {
    for k in 0..n as u64 {
        let (to, from) = ((dst + k * inc) as usize, (src + k * inc) as usize);
        match DSVS.get(from) {
            Some(v) => {
                if DSVS.insert(to, v).is_none() {
                    DSV_ENTRIES.fetch_add(1, Ordering::Relaxed);
                }
            }
            None => forget_dsv(to),
        }
    }
}

#[cfg(test)]
mod tests;

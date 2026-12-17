//! DirectX 12 Agility SDK `1.621.0` capability probing, tight committed-resource alignment
//! (`D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`), and `ID3D12Device15` WDDM trim notifications.
//!
//! All ABI constants, `#[repr(C)]` feature structs, GUIDs, and COM vtable slots missing from
//! `windows = "0.62"` are matched 1:1 against the official Agility SDK `1.621.0` `d3d12.h`.
//! Every feature probe degrades gracefully to `false` / tier `0` on older inbox D3D12 runtimes
//! where `CheckFeatureSupport` returns `E_INVALIDARG` or `QueryInterface` returns `E_NOINTERFACE`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;

use windows::core::{GUID, HRESULT, IUnknown, Interface};
use windows::Win32::Graphics::Direct3D12::*;

// ---------------------------------------------------------------------------
// Agility SDK 1.621.0 ABI definitions (verified against build/native/include/d3d12.h)
// ---------------------------------------------------------------------------

/// `D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT = 54` (`d3d12.h` enum `D3D12_FEATURE`).
pub const D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT: D3D12_FEATURE = D3D12_FEATURE(54);
/// Alias for [`D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT`] (`= 54`).
pub const D3D12_FEATURE_TIGHT_ALIGNMENT: D3D12_FEATURE = D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT;
/// `D3D12_FEATURE_D3D12_OPTIONS22 = 65` (`d3d12.h` enum `D3D12_FEATURE`).
pub const D3D12_FEATURE_D3D12_OPTIONS22: D3D12_FEATURE = D3D12_FEATURE(65);
/// `D3D12_FEATURE_UAV_OF_DEPTH_STENCIL = 81` (`d3d12.h` enum `D3D12_FEATURE`).
pub const D3D12_FEATURE_UAV_OF_DEPTH_STENCIL: D3D12_FEATURE = D3D12_FEATURE(81);

/// `D3D12_TIGHT_ALIGNMENT_TIER_NOT_SUPPORTED = 0` (`d3d12.h`).
pub const D3D12_TIGHT_ALIGNMENT_TIER_NOT_SUPPORTED: u32 = 0;
/// `D3D12_TIGHT_ALIGNMENT_TIER_1 = 1` (`d3d12.h`: tight alignment of buffers / eligible resources).
pub const D3D12_TIGHT_ALIGNMENT_TIER_1: u32 = 1;

/// `D3D12_TIGHT_ALIGNMENT_MAX_COMMITTED_BUFFER_ALIGNMENT = 4096` (`d3d12.h`).
pub const D3D12_TIGHT_ALIGNMENT_MAX_COMMITTED_BUFFER_ALIGNMENT: u64 = 4096;
/// `D3D12_TIGHT_ALIGNMENT_MAX_PLACED_BUFFER_ALIGNMENT = 256` (`d3d12.h`).
pub const D3D12_TIGHT_ALIGNMENT_MAX_PLACED_BUFFER_ALIGNMENT: u64 = 256;
/// `D3D12_TIGHT_ALIGNMENT_MIN_COMMITTED_RESOURCE_ALIGNMENT = 4096` (`d3d12.h`).
pub const D3D12_TIGHT_ALIGNMENT_MIN_COMMITTED_RESOURCE_ALIGNMENT: u64 = 4096;
/// `D3D12_TIGHT_ALIGNMENT_MIN_PLACED_RESOURCE_ALIGNMENT = 8` (`d3d12.h`).
pub const D3D12_TIGHT_ALIGNMENT_MIN_PLACED_RESOURCE_ALIGNMENT: u64 = 8;

/// `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT = 0x400` (`d3d12.h` enum `D3D12_RESOURCE_FLAGS`).
pub const D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAGS(0x400);

/// `D3D12_RESOURCE_FLAG_VIDEO_PROCESS_3DLUT_ONLY = 0x200` (`d3d12.h`).
const D3D12_RESOURCE_FLAG_VIDEO_PROCESS_3DLUT_ONLY_BIT: i32 = 0x200;
/// `D3D12_RESOURCE_FLAG_VIDEO_PROCESS_1DLUT_ONLY = 0x800` (`d3d12.h`).
const D3D12_RESOURCE_FLAG_VIDEO_PROCESS_1DLUT_ONLY_BIT: i32 = 0x800;

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS22` (`d3d12.h`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12FeatureDataOptions22 {
    pub shader_execution_reordering_actually_reorders: i32,
    pub create_byte_offset_views_supported: i32,
    pub max_1d_dispatch_size: u32,
    pub max_1d_dispatch_mesh_size: u32,
}

/// `D3D12_FEATURE_DATA_TIGHT_ALIGNMENT` (`d3d12.h`, 4 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12FeatureDataTightAlignment {
    pub support_tier: u32,
}

/// `D3D12_FEATURE_DATA_UAV_OF_DEPTH_STENCIL` (`d3d12.h`, 8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12FeatureDataUavOfDepthStencil {
    pub uav_of_depth_stencil_supported: i32,
    pub d32s8_interleaved: i32,
}

/// `IID_ID3D12Device15` = `76cff76f-1e9b-4450-8cdc-34f1af788e5b` (`d3d12.h`).
pub const IID_ID3D12_DEVICE15: GUID = GUID::from_u128(0x76cff76f_1e9b_4450_8cdc_34f1af788e5b);

/// `D3D12_TRIM_NOTIFICATION_FLAG_NONE = 0` (`d3d12.h`).
pub const D3D12_TRIM_NOTIFICATION_FLAG_NONE: u32 = 0;
/// `D3D12_TRIM_NOTIFICATION_FLAG_PERIODIC_TRIM = 0x1` (`d3d12.h`).
pub const D3D12_TRIM_NOTIFICATION_FLAG_PERIODIC_TRIM: u32 = 0x1;
/// `D3D12_TRIM_NOTIFICATION_FLAG_RESTART_PERIODIC_TRIM = 0x2` (`d3d12.h`).
pub const D3D12_TRIM_NOTIFICATION_FLAG_RESTART_PERIODIC_TRIM: u32 = 0x2;
/// `D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET = 0x4` (`d3d12.h`).
pub const D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET: u32 = 0x4;

/// `D3D12_TRIM_NOTIFICATION` (`d3d12.h`, 24 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12TrimNotification {
    pub context: *mut c_void,
    pub flags: u32,
    pub num_bytes_to_trim: u64,
}

/// `D3D12_PFN_TRIM_NOTIFICATION_CALLBACK` (`d3d12.h`).
pub type D3d12PfnTrimNotificationCallback =
    unsafe extern "system" fn(notification: *const D3d12TrimNotification);

/// `D3D12_REGISTER_TRIM_NOTIFICATION` (`d3d12.h`, 24 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12RegisterTrimNotification {
    pub callback: D3d12PfnTrimNotificationCallback,
    pub context: *mut c_void,
    pub callback_cookie: u32,
}

/// Prefix of `ID3D12Device15Vtbl` extending `windows`'s `ID3D12Device14_Vtbl` (slots `0..83`).
///
/// Verified slot-by-slot against Agility SDK `1.621.0` `d3d12.h` (`_WIN32` branch):
/// - Slots `0..83`: `ID3D12Device14_Vtbl` (`QueryInterface` .. `CreateRootSignatureFromSubobjectInLibrary`)
/// - Slot `83`: `ID3D12Device15::RegisterTrimNotificationCallback`
/// - Slot `84`: `ID3D12Device15::UnregisterTrimNotificationCallback`
#[repr(C)]
struct ID3D12Device15Vtbl {
    _base: ID3D12Device14_Vtbl,
    register_trim_notification_callback: unsafe extern "system" fn(
        this: *mut c_void,
        data: *mut D3d12RegisterTrimNotification,
    ) -> HRESULT,
    unregister_trim_notification_callback: unsafe extern "system" fn(
        this: *mut c_void,
        callback_cookie: u32,
    ) -> HRESULT,
}

// ---------------------------------------------------------------------------
// Capability snapshot & probing
// ---------------------------------------------------------------------------

/// Cached Agility SDK `1.621.0` device capabilities queried via `CheckFeatureSupport` and
/// `QueryInterface(IID_ID3D12Device15)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AgilityCapabilities {
    // D3D12_FEATURE_D3D12_OPTIONS12 (41)
    pub enhanced_barriers: bool,
    pub relaxed_format_casting: bool,
    // D3D12_FEATURE_D3D12_OPTIONS16 (45)
    pub dynamic_depth_bias: bool,
    pub gpu_upload_heap: bool,
    // D3D12_FEATURE_D3D12_OPTIONS19 (48)
    pub mismatching_output_dimensions: bool,
    pub point_sampling_never_round_up: bool,
    pub aniso_filter_with_point_mip: bool,
    // D3D12_FEATURE_D3D12_OPTIONS20 (49)
    pub recreate_at_tier: u32,
    pub compute_only_write_watch: bool,
    // D3D12_FEATURE_D3D12_OPTIONS21 (53)
    pub work_graphs_tier: u32,
    pub execute_indirect_tier: u32,
    pub sample_cmp_gradient_and_bias: bool,
    // D3D12_FEATURE_D3D12_OPTIONS22 (65)
    pub create_byte_offset_views: bool,
    pub max_1d_dispatch_size: u32,
    pub max_1d_dispatch_mesh_size: u32,
    // D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT (54)
    pub tight_alignment_tier: u32,
    // D3D12_FEATURE_UAV_OF_DEPTH_STENCIL (81)
    pub uav_of_depth_stencil: bool,
    pub d32s8_interleaved: bool,
    // ID3D12Device15 trim notification callback
    pub trim_callback_supported: bool,
    pub trim_callback_registered: bool,
}

impl AgilityCapabilities {
    /// Format the single-line startup capability summary logged once per device.
    pub fn summary_line(&self) -> String {
        format!(
            "D3D12.X: Agility 1.621 capabilities: tight_alignment=T{}, uav_of_depth={}(d32s8_interleaved={}), enhanced_barriers={}, gpu_upload={}, dyn_depth_bias={}, point_no_roundup={}, byte_offset_views={}, recreate_at=T{}, ei_tier=T{}, trim_cb={}",
            self.tight_alignment_tier,
            self.uav_of_depth_stencil,
            self.d32s8_interleaved,
            self.enhanced_barriers,
            self.gpu_upload_heap,
            self.dynamic_depth_bias,
            self.point_sampling_never_round_up,
            self.create_byte_offset_views,
            self.recreate_at_tier,
            self.execute_indirect_tier,
            self.trim_callback_registered,
        )
    }
}

unsafe fn check_feature<T: Default>(dev: &ID3D12Device, feature: D3D12_FEATURE) -> Option<T> {
    let mut data = T::default();
    dev.CheckFeatureSupport(
        feature,
        (&mut data as *mut T).cast::<c_void>(),
        std::mem::size_of::<T>() as u32,
    )
    .ok()
    .map(|()| data)
}

unsafe fn query_device15(dev: &ID3D12Device) -> Option<IUnknown> {
    let mut raw: *mut c_void = std::ptr::null_mut();
    let hr = dev.query(&IID_ID3D12_DEVICE15, &mut raw);
    if hr.is_ok() && !raw.is_null() {
        Some(IUnknown::from_raw(raw))
    } else {
        None
    }
}

/// Safely probe all Agility SDK `1.621.0` capabilities on `dev`.
///
/// Unsupported feature enums (which return `E_INVALIDARG` on older inbox D3D12 runtimes) cleanly
/// yield `false` / tier `0` without failing device initialization. Does not register a trim
/// callback or mutate process-wide caches.
pub fn probe_device(dev: &ID3D12Device) -> AgilityCapabilities {
    let mut caps = AgilityCapabilities::default();
    unsafe {
        if let Some(o12) = check_feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>(
            dev,
            D3D12_FEATURE_D3D12_OPTIONS12,
        ) {
            caps.enhanced_barriers = o12.EnhancedBarriersSupported.as_bool();
            caps.relaxed_format_casting = o12.RelaxedFormatCastingSupported.as_bool();
        }
        if let Some(o16) = check_feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>(
            dev,
            D3D12_FEATURE_D3D12_OPTIONS16,
        ) {
            caps.dynamic_depth_bias = o16.DynamicDepthBiasSupported.as_bool();
            caps.gpu_upload_heap = o16.GPUUploadHeapSupported.as_bool();
        }
        if let Some(o19) = check_feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS19>(
            dev,
            D3D12_FEATURE_D3D12_OPTIONS19,
        ) {
            caps.mismatching_output_dimensions =
                o19.MismatchingOutputDimensionsSupported.as_bool();
            caps.point_sampling_never_round_up =
                o19.PointSamplingAddressesNeverRoundUp.as_bool();
            caps.aniso_filter_with_point_mip =
                o19.AnisoFilterWithPointMipSupported.as_bool();
        }
        if let Some(o20) = check_feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS20>(
            dev,
            D3D12_FEATURE_D3D12_OPTIONS20,
        ) {
            caps.recreate_at_tier = o20.RecreateAtTier.0.max(0) as u32;
            caps.compute_only_write_watch = o20.ComputeOnlyWriteWatchSupported.as_bool();
        }
        if let Some(o21) = check_feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS21>(
            dev,
            D3D12_FEATURE_D3D12_OPTIONS21,
        ) {
            caps.work_graphs_tier = o21.WorkGraphsTier.0.max(0) as u32;
            caps.execute_indirect_tier = o21.ExecuteIndirectTier.0.max(0) as u32;
            caps.sample_cmp_gradient_and_bias =
                o21.SampleCmpGradientAndBiasSupported.as_bool();
        }
        if let Some(o22) = check_feature::<D3d12FeatureDataOptions22>(
            dev,
            D3D12_FEATURE_D3D12_OPTIONS22,
        ) {
            caps.create_byte_offset_views = o22.create_byte_offset_views_supported != 0;
            caps.max_1d_dispatch_size = o22.max_1d_dispatch_size;
            caps.max_1d_dispatch_mesh_size = o22.max_1d_dispatch_mesh_size;
        }
        if let Some(ta) = check_feature::<D3d12FeatureDataTightAlignment>(
            dev,
            D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT,
        ) {
            caps.tight_alignment_tier = ta.support_tier;
        }
        if let Some(uav_ds) = check_feature::<D3d12FeatureDataUavOfDepthStencil>(
            dev,
            D3D12_FEATURE_UAV_OF_DEPTH_STENCIL,
        ) {
            caps.uav_of_depth_stencil = uav_ds.uav_of_depth_stencil_supported != 0;
            caps.d32s8_interleaved = uav_ds.d32s8_interleaved != 0;
        }
        caps.trim_callback_supported = query_device15(dev).is_some();
    }
    caps
}

// ---------------------------------------------------------------------------
// ID3D12Device15 WDDM trim notification callback
// ---------------------------------------------------------------------------

/// RAII registration handle for `ID3D12Device15::RegisterTrimNotificationCallback`.
///
/// Dropping the handle calls `ID3D12Device15::UnregisterTrimNotificationCallback(cookie)` before
/// releasing the `ID3D12Device15` COM reference, ensuring temporary/test devices never outlive an
/// active WDDM callback registration.
pub struct TrimRegistration {
    dev15: IUnknown,
    cookie: u32,
}

// `ID3D12Device15` is a free-threaded COM object.
unsafe impl Send for TrimRegistration {}
unsafe impl Sync for TrimRegistration {}

impl TrimRegistration {
    /// Cookie returned by `ID3D12Device15::RegisterTrimNotificationCallback`.
    pub const fn cookie(&self) -> u32 {
        self.cookie
    }
}

impl Drop for TrimRegistration {
    fn drop(&mut self) {
        // SAFETY: `self.dev15` is a valid COM pointer obtained via `QueryInterface(IID_ID3D12Device15)`
        // and slot 84 is `ID3D12Device15::UnregisterTrimNotificationCallback`.
        unsafe {
            let raw = self.dev15.as_raw();
            let vtbl = *(raw as *const *const ID3D12Device15Vtbl);
            let _ = ((*vtbl).unregister_trim_notification_callback)(raw, self.cookie);
        }
    }
}

/// WDDM trim notification callback (`D3D12_PFN_TRIM_NOTIFICATION_CALLBACK`).
///
/// Strictly lock-free and non-blocking: records atomic counters and signals `local_budget`'s
/// background reclaim worker Win32 Event without taking any lock, allocating, logging, or calling
/// D3D12/DXGI.
unsafe extern "system" fn trim_notification_callback(notification: *const D3d12TrimNotification) {
    let (flags, num_bytes_to_trim) = if notification.is_null() {
        (D3D12_TRIM_NOTIFICATION_FLAG_NONE, 0)
    } else {
        let n = *notification;
        (n.flags, n.num_bytes_to_trim)
    };
    super::vram::notify_os_trim(flags, num_bytes_to_trim);
}

/// Register the lock-free WDDM trim notification callback on `dev` via `ID3D12Device15`.
///
/// Returns `None` cleanly if `dev` does not expose `ID3D12Device15` or registration fails.
///
/// # Safety
/// `dev` must be a valid native (unadopted) `ID3D12Device`.
pub unsafe fn register_trim_callback(dev: &ID3D12Device) -> Option<TrimRegistration> {
    let dev15 = query_device15(dev)?;
    let raw = dev15.as_raw();
    let vtbl = *(raw as *const *const ID3D12Device15Vtbl);
    let mut reg = D3d12RegisterTrimNotification {
        callback: trim_notification_callback,
        context: std::ptr::null_mut(),
        callback_cookie: 0,
    };
    let hr = ((*vtbl).register_trim_notification_callback)(raw, &mut reg);
    if hr.is_err() {
        return None;
    }
    Some(TrimRegistration { dev15, cookie: reg.callback_cookie })
}

// ---------------------------------------------------------------------------
// Primary device startup cache & environment knobs
// ---------------------------------------------------------------------------

static PRIMARY_CAPS: OnceLock<AgilityCapabilities> = OnceLock::new();
static PRIMARY_TRIM_REG: OnceLock<TrimRegistration> = OnceLock::new();
static CACHED_TIGHT_ALIGNMENT_TIER: AtomicU32 = AtomicU32::new(0);
static CACHED_ENHANCED_BARRIERS: AtomicBool = AtomicBool::new(false);

/// Parse a default-on boolean environment override (`"0"`, `"false"`, or `"off"` disables).
pub fn parse_env_default_on(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(v)
            if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") =>
        {
            false
        }
        _ => true,
    }
}

/// Whether committed tight alignment is enabled (`UCL_TIGHT_ALIGNMENT != "0"`, default on when
/// supported by the device).
pub fn tight_alignment_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_env_default_on(std::env::var("UCL_TIGHT_ALIGNMENT").ok().as_deref())
    })
}

/// Whether `ID3D12Device15` trim callback registration is enabled (`UCL_TRIM_CALLBACK != "0"`,
/// default on when supported by the device).
pub fn trim_callback_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_env_default_on(std::env::var("UCL_TRIM_CALLBACK").ok().as_deref())
    })
}

/// Probe and cache Agility SDK `1.621.0` capabilities once for the primary process-wide D3D12
/// device, arm `local_budget`'s reclaim worker and register `ID3D12Device15`'s trim callback when
/// supported and enabled, and log the single startup summary line.
pub fn init_for_device(dev: &ID3D12Device) -> AgilityCapabilities {
    *PRIMARY_CAPS.get_or_init(|| {
        let mut caps = probe_device(dev);
        CACHED_TIGHT_ALIGNMENT_TIER.store(caps.tight_alignment_tier, Ordering::Release);
        CACHED_ENHANCED_BARRIERS.store(caps.enhanced_barriers, Ordering::Release);
        if caps.trim_callback_supported && trim_callback_enabled() {
            // Arm `ucl-local-reclaim` BEFORE registering so its auto-reset Event and device handle
            // are already live if WDDM invokes the callback immediately.
            super::vram::arm_os_trim_worker(dev);
            if let Some(reg) = unsafe { register_trim_callback(dev) } {
                let _ = PRIMARY_TRIM_REG.set(reg);
                caps.trim_callback_registered = true;
            }
        }
        crate::xlog_info!("{}", caps.summary_line());
        if super::depth_uav::native_depth_uav_env_enabled() {
            if caps.uav_of_depth_stencil {
                crate::xlog_info!(
                    "D3D12.X: UCL_NATIVE_DEPTH_UAV=1 active (d32s8_interleaved={}; native bypass for single-plane R32_TYPELESS/R16_TYPELESS depth+UAV; D32S8/D24S8 stay on twin fallback)",
                    caps.d32s8_interleaved,
                );
            } else {
                crate::xlog_warn!(
                    "D3D12.X: UCL_NATIVE_DEPTH_UAV=1 requested, but adapter/runtime lacks D3D12_FEATURE_UAV_OF_DEPTH_STENCIL – staying on depth UAV twin fallback"
                );
            }
        }
        caps
    })
}

/// Cached capabilities for the primary device (`None` before [`init_for_device`] runs).
pub fn cached_capabilities() -> Option<AgilityCapabilities> {
    PRIMARY_CAPS.get().copied()
}

/// Cached `D3D12_TIGHT_ALIGNMENT_TIER` of the primary device (`0` before init or when unsupported).
#[inline]
pub fn tight_alignment_tier() -> u32 {
    CACHED_TIGHT_ALIGNMENT_TIER.load(Ordering::Acquire)
}

/// Cached `D3D12_FEATURE_DATA_D3D12_OPTIONS12::EnhancedBarriersSupported` of the primary device.
#[inline]
pub fn enhanced_barriers_supported() -> bool {
    CACHED_ENHANCED_BARRIERS.load(Ordering::Acquire)
}

// ---------------------------------------------------------------------------
// Committed-resource tight alignment policy & telemetry
// ---------------------------------------------------------------------------

const TIGHT_ALIGNMENT_INCOMPATIBLE_FLAGS: i32 = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER.0
    | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS.0
    | D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY.0
    | D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY.0
    | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE.0
    | D3D12_RESOURCE_FLAG_VIDEO_PROCESS_3DLUT_ONLY_BIT
    | D3D12_RESOURCE_FLAG_VIDEO_PROCESS_1DLUT_ONLY_BIT;

/// Pure D3D12 specification eligibility check for setting
/// `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` (`0x400`) on a **committed** resource description
/// (`CreateCommittedResource*` only — never placed or reserved resources).
///
/// Requires:
/// - `enabled` (`UCL_TIGHT_ALIGNMENT != "0"`),
/// - `tight_alignment_tier >= D3D12_TIGHT_ALIGNMENT_TIER_1` (`1`),
/// - `desc.Alignment == 0`,
/// - valid non-unknown resource dimension,
/// - layout is neither `64KB_UNDEFINED_SWIZZLE` nor `64KB_STANDARD_SWIZZLE`,
/// - single-sample (`SampleDesc.Count <= 1`) for textures,
/// - none of `ALLOW_CROSS_ADAPTER`, `ALLOW_SIMULTANEOUS_ACCESS`, raytracing AS, or video-only flags.
pub fn tight_alignment_eligible_desc(
    desc: &D3D12_RESOURCE_DESC,
    tight_alignment_tier: u32,
    enabled: bool,
) -> bool {
    if !enabled || tight_alignment_tier < D3D12_TIGHT_ALIGNMENT_TIER_1 {
        return false;
    }
    if desc.Alignment != 0 {
        return false;
    }
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_UNKNOWN {
        return false;
    }
    if desc.Layout == D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE
        || desc.Layout == D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE
    {
        return false;
    }
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && desc.SampleDesc.Count > 1 {
        return false;
    }
    if (desc.Flags.0 & TIGHT_ALIGNMENT_INCOMPATIBLE_FLAGS) != 0 {
        return false;
    }
    true
}

/// Return a copy of `desc` with `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` added when the primary
/// device supports tight alignment, `UCL_TIGHT_ALIGNMENT != "0"`, `desc` does not already carry
/// the flag, and `desc` satisfies [`tight_alignment_eligible_desc`].
#[inline]
pub fn tight_aligned_desc_if_eligible(desc: &D3D12_RESOURCE_DESC) -> Option<D3D12_RESOURCE_DESC> {
    if (desc.Flags.0 & D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT.0) != 0 {
        return None;
    }
    let tier = CACHED_TIGHT_ALIGNMENT_TIER.load(Ordering::Acquire);
    if tier < D3D12_TIGHT_ALIGNMENT_TIER_1 {
        return None;
    }
    if !tight_alignment_eligible_desc(desc, tier, tight_alignment_enabled()) {
        return None;
    }
    let mut tight = *desc;
    tight.Flags = D3D12_RESOURCE_FLAGS(tight.Flags.0 | D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT.0);
    Some(tight)
}

const DEFAULT_COMMITTED_ALIGN: u64 = 65_536;
const TIGHT_COMMITTED_ALIGN: u64 = D3D12_TIGHT_ALIGNMENT_MIN_COMMITTED_RESOURCE_ALIGNMENT;

#[inline]
const fn align_up(value: u64, align: u64) -> u64 {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value.saturating_add(align - rem)
    }
}

/// Zero-COM-call estimate of alignment padding bytes saved by committing `desc` with
/// `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` (4 KiB vs standard 64 KiB granularity).
pub const fn estimate_tight_alignment_saved_bytes(desc: &D3D12_RESOURCE_DESC) -> u64 {
    if desc.Dimension.0 == D3D12_RESOURCE_DIMENSION_BUFFER.0 {
        if desc.Width == 0 {
            return 0;
        }
        let std_bytes = align_up(desc.Width, DEFAULT_COMMITTED_ALIGN);
        let tight_bytes = align_up(desc.Width, TIGHT_COMMITTED_ALIGN);
        return std_bytes.saturating_sub(tight_bytes);
    }
    let height = if desc.Height == 0 { 1u64 } else { desc.Height as u64 };
    let depth = if desc.DepthOrArraySize == 0 { 1u64 } else { desc.DepthOrArraySize as u64 };
    let texels = desc.Width.saturating_mul(height).saturating_mul(depth);
    let approx_bytes = texels.saturating_mul(4);
    if approx_bytes == 0 || approx_bytes >= DEFAULT_COMMITTED_ALIGN {
        return 0;
    }
    DEFAULT_COMMITTED_ALIGN.saturating_sub(align_up(approx_bytes, TIGHT_COMMITTED_ALIGN))
}

static TIGHT_ALIGNED_ALLOCS: AtomicU64 = AtomicU64::new(0);
static TIGHT_ALIGNED_SAVED_BYTES: AtomicU64 = AtomicU64::new(0);
static TIGHT_ALIGNED_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Telemetry snapshot for tight-aligned committed resource allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TightAlignmentStats {
    pub allocs: u64,
    pub estimated_saved_bytes: u64,
    pub fallbacks: u64,
}

/// Record a committed resource successfully created with `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`.
pub fn record_tight_aligned_committed(desc: &D3D12_RESOURCE_DESC) {
    let count = TIGHT_ALIGNED_ALLOCS.fetch_add(1, Ordering::Relaxed) + 1;
    let saved = estimate_tight_alignment_saved_bytes(desc);
    let total_saved = if saved > 0 {
        TIGHT_ALIGNED_SAVED_BYTES.fetch_add(saved, Ordering::Relaxed) + saved
    } else {
        TIGHT_ALIGNED_SAVED_BYTES.load(Ordering::Relaxed)
    };
    if (count == 64 || (count >= 256 && count.is_power_of_two())) && total_saved > 0 {
        crate::xlog_info!(
            "D3D12.X: tight-aligned committed allocations: {} (est. {} KiB saved, {} fallbacks)",
            count,
            total_saved >> 10,
            TIGHT_ALIGNED_FALLBACKS.load(Ordering::Relaxed),
        );
    }
}

/// Record a seamless retry without `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` after `E_INVALIDARG`.
pub fn record_tight_aligned_fallback() {
    TIGHT_ALIGNED_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of tight-aligned committed allocation counters.
pub fn tight_alignment_stats() -> TightAlignmentStats {
    TightAlignmentStats {
        allocs: TIGHT_ALIGNED_ALLOCS.load(Ordering::Acquire),
        estimated_saved_bytes: TIGHT_ALIGNED_SAVED_BYTES.load(Ordering::Acquire),
        fallbacks: TIGHT_ALIGNED_FALLBACKS.load(Ordering::Acquire),
    }
}

// ---------------------------------------------------------------------------
// Unit & live adapter probe tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use std::mem::{align_of, offset_of, size_of};
    use std::time::Duration;

    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };

    use super::*;

    fn sample_small_texture_desc() -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        }
    }

    fn sample_small_buffer_desc(width: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        }
    }

    #[test]
    fn agility_1621_abi_constants_structs_and_vtable_slots_match_d3d12_h() {
        // Feature enum constants from Agility SDK 1.621.0 d3d12.h.
        assert_eq!(D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT.0, 54);
        assert_eq!(D3D12_FEATURE_TIGHT_ALIGNMENT.0, 54);
        assert_eq!(D3D12_FEATURE_D3D12_OPTIONS22.0, 65);
        assert_eq!(D3D12_FEATURE_UAV_OF_DEPTH_STENCIL.0, 81);
        assert_eq!(D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT.0, 0x400);
        assert_eq!(D3D12_TIGHT_ALIGNMENT_TIER_NOT_SUPPORTED, 0);
        assert_eq!(D3D12_TIGHT_ALIGNMENT_TIER_1, 1);

        // Trim notification flags.
        assert_eq!(D3D12_TRIM_NOTIFICATION_FLAG_NONE, 0);
        assert_eq!(D3D12_TRIM_NOTIFICATION_FLAG_PERIODIC_TRIM, 0x1);
        assert_eq!(D3D12_TRIM_NOTIFICATION_FLAG_RESTART_PERIODIC_TRIM, 0x2);
        assert_eq!(D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET, 0x4);

        // Feature data struct sizes & field offsets.
        assert_eq!(size_of::<D3d12FeatureDataTightAlignment>(), 4);
        assert_eq!(align_of::<D3d12FeatureDataTightAlignment>(), 4);
        assert_eq!(size_of::<D3d12FeatureDataUavOfDepthStencil>(), 8);
        assert_eq!(offset_of!(D3d12FeatureDataUavOfDepthStencil, uav_of_depth_stencil_supported), 0);
        assert_eq!(offset_of!(D3d12FeatureDataUavOfDepthStencil, d32s8_interleaved), 4);
        assert_eq!(size_of::<D3d12FeatureDataOptions22>(), 16);
        assert_eq!(offset_of!(D3d12FeatureDataOptions22, shader_execution_reordering_actually_reorders), 0);
        assert_eq!(offset_of!(D3d12FeatureDataOptions22, create_byte_offset_views_supported), 4);
        assert_eq!(offset_of!(D3d12FeatureDataOptions22, max_1d_dispatch_size), 8);
        assert_eq!(offset_of!(D3d12FeatureDataOptions22, max_1d_dispatch_mesh_size), 12);

        // Trim notification structs (64-bit Windows ABI).
        assert_eq!(size_of::<D3d12TrimNotification>(), 24);
        assert_eq!(align_of::<D3d12TrimNotification>(), 8);
        assert_eq!(offset_of!(D3d12TrimNotification, context), 0);
        assert_eq!(offset_of!(D3d12TrimNotification, flags), 8);
        assert_eq!(offset_of!(D3d12TrimNotification, num_bytes_to_trim), 16);

        assert_eq!(size_of::<D3d12RegisterTrimNotification>(), 24);
        assert_eq!(align_of::<D3d12RegisterTrimNotification>(), 8);
        assert_eq!(offset_of!(D3d12RegisterTrimNotification, callback), 0);
        assert_eq!(offset_of!(D3d12RegisterTrimNotification, context), 8);
        assert_eq!(offset_of!(D3d12RegisterTrimNotification, callback_cookie), 16);

        // ID3D12Device14_Vtbl has exact 83 slots (0..83); ID3D12Device15 adds slots 83 & 84.
        let ptr_sz = size_of::<usize>();
        assert_eq!(size_of::<ID3D12Device14_Vtbl>(), 83 * ptr_sz);
        assert_eq!(offset_of!(ID3D12Device15Vtbl, register_trim_notification_callback), 83 * ptr_sz);
        assert_eq!(offset_of!(ID3D12Device15Vtbl, unregister_trim_notification_callback), 84 * ptr_sz);

        // IID_ID3D12Device15 = 76cff76f-1e9b-4450-8cdc-34f1af788e5b.
        assert_eq!(IID_ID3D12_DEVICE15.data1, 0x76cff76f);
        assert_eq!(IID_ID3D12_DEVICE15.data2, 0x1e9b);
        assert_eq!(IID_ID3D12_DEVICE15.data3, 0x4450);
        assert_eq!(IID_ID3D12_DEVICE15.data4, [0x8c, 0xdc, 0x34, 0xf1, 0xaf, 0x78, 0x8e, 0x5b]);
    }

    #[test]
    fn tight_alignment_eligible_desc_enforces_spec_and_env_rules() {
        let tex = sample_small_texture_desc();
        let buf = sample_small_buffer_desc(4096);

        // Eligible when Tier 1 + enabled + Alignment == 0 + clean flags/layout.
        assert!(tight_alignment_eligible_desc(&tex, D3D12_TIGHT_ALIGNMENT_TIER_1, true));
        assert!(tight_alignment_eligible_desc(&buf, D3D12_TIGHT_ALIGNMENT_TIER_1, true));

        // Disabled when tier < 1 or UCL_TIGHT_ALIGNMENT=0.
        assert!(!tight_alignment_eligible_desc(&tex, D3D12_TIGHT_ALIGNMENT_TIER_NOT_SUPPORTED, true));
        assert!(!tight_alignment_eligible_desc(&tex, D3D12_TIGHT_ALIGNMENT_TIER_1, false));
        assert!(!parse_env_default_on(Some("0")));
        assert!(!parse_env_default_on(Some("false")));
        assert!(!parse_env_default_on(Some("OFF")));
        assert!(parse_env_default_on(None));
        assert!(parse_env_default_on(Some("1")));

        // Explicit non-zero Alignment must be rejected.
        let non_zero_align = D3D12_RESOURCE_DESC { Alignment: 4096, ..tex };
        assert!(!tight_alignment_eligible_desc(&non_zero_align, D3D12_TIGHT_ALIGNMENT_TIER_1, true));

        // Cross-adapter & simultaneous-access flags must be rejected.
        let cross_adapter = D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            ..buf
        };
        assert!(!tight_alignment_eligible_desc(&cross_adapter, D3D12_TIGHT_ALIGNMENT_TIER_1, true));

        let simultaneous = D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
            ..tex
        };
        assert!(!tight_alignment_eligible_desc(&simultaneous, D3D12_TIGHT_ALIGNMENT_TIER_1, true));

        // 64 KiB swizzled layouts (reserved resources) & MSAA must be rejected.
        let swizzled = D3D12_RESOURCE_DESC {
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            ..tex
        };
        assert!(!tight_alignment_eligible_desc(&swizzled, D3D12_TIGHT_ALIGNMENT_TIER_1, true));

        let msaa = D3D12_RESOURCE_DESC {
            SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 },
            ..tex
        };
        assert!(!tight_alignment_eligible_desc(&msaa, D3D12_TIGHT_ALIGNMENT_TIER_1, true));

        // Savings estimation: 4 KiB buffer saves 60 KiB vs 64 KiB default; 64 KiB buffer saves 0.
        assert_eq!(estimate_tight_alignment_saved_bytes(&sample_small_buffer_desc(256)), 60 << 10);
        assert_eq!(estimate_tight_alignment_saved_bytes(&sample_small_buffer_desc(4096)), 60 << 10);
        assert_eq!(estimate_tight_alignment_saved_bytes(&sample_small_buffer_desc(65_536)), 0);
        assert_eq!(estimate_tight_alignment_saved_bytes(&tex), 48 << 10); // 64*64*4 = 16 KiB -> saves 48 KiB
    }

    #[test]
    fn summary_line_formats_exact_expected_fields() {
        let caps = AgilityCapabilities {
            enhanced_barriers: true,
            relaxed_format_casting: true,
            dynamic_depth_bias: true,
            gpu_upload_heap: false,
            mismatching_output_dimensions: true,
            point_sampling_never_round_up: true,
            aniso_filter_with_point_mip: true,
            recreate_at_tier: 1,
            compute_only_write_watch: false,
            work_graphs_tier: 10,
            execute_indirect_tier: 11,
            sample_cmp_gradient_and_bias: true,
            create_byte_offset_views: true,
            max_1d_dispatch_size: 65535,
            max_1d_dispatch_mesh_size: 65535,
            tight_alignment_tier: 1,
            uav_of_depth_stencil: true,
            d32s8_interleaved: false,
            trim_callback_supported: true,
            trim_callback_registered: true,
        };
        assert_eq!(
            caps.summary_line(),
            "D3D12.X: Agility 1.621 capabilities: tight_alignment=T1, uav_of_depth=true(d32s8_interleaved=false), enhanced_barriers=true, gpu_upload=false, dyn_depth_bias=true, point_no_roundup=true, byte_offset_views=true, recreate_at=T1, ei_tier=T11, trim_cb=true"
        );
    }

    #[test]
    fn notify_os_trim_records_signal_and_wakes_reclaim_worker_cleanly() {
        let _lock = super::super::vram::test_local_budget_global_lock();
        super::super::vram::reset_global_local_budget_for_test();
        assert!(super::super::vram::start_os_trim_worker_for_test());

        let seq_before = super::super::vram::test_os_trim_handled_seq();
        // `RESTART_PERIODIC_TRIM` alone with 0 bytes records the callback without waking reclaim.
        super::super::vram::notify_os_trim(D3D12_TRIM_NOTIFICATION_FLAG_RESTART_PERIODIC_TRIM, 0);
        let (count, last_flags, _) = super::super::vram::os_trim_stats();
        assert_eq!(count, 1);
        assert_eq!(last_flags, D3D12_TRIM_NOTIFICATION_FLAG_RESTART_PERIODIC_TRIM);
        assert!(!super::super::vram::os_trim_pending_for_test());

        // `TRIM_TO_BUDGET` wakes `ucl-local-reclaim` asynchronously without blocking.
        let notif = D3d12TrimNotification {
            context: std::ptr::null_mut(),
            flags: D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET,
            num_bytes_to_trim: 64 << 20,
        };
        unsafe { trim_notification_callback(&notif) };
        let seq_after = super::super::vram::wait_for_test_os_trim_handled(
            seq_before,
            Duration::from_secs(3),
        );
        assert!(seq_after > seq_before);
        let (count2, last_flags2, handled) = super::super::vram::os_trim_stats();
        assert_eq!(count2, 2);
        assert_eq!(last_flags2, D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET);
        assert!(handled >= 1);
    }

    #[test]
    fn agility_1621_adapter_capabilities_probe() {
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory6,
        };

        let factory: IDXGIFactory6 = match unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) } {
            Ok(f) => f,
            Err(_) => return crate::gpu::recomp::runner::skip_test("no DXGI factory"),
        };
        let list = crate::gpu::adapter::candidates(&factory, &crate::gpu::adapter::Selector::Auto);
        let crate::gpu::adapter::Device { device, name, .. } =
            match crate::gpu::adapter::create_device(&factory, &list) {
                Ok(d) => d,
                Err(_) => return crate::gpu::recomp::runner::skip_test("no GPU"),
            };

        let mut caps = probe_device(&device);

        // Exercise ID3D12Device15 register + RAII unregister if exposed on this runtime/driver.
        let trim_reg = if caps.trim_callback_supported {
            unsafe { register_trim_callback(&device) }
        } else {
            None
        };
        caps.trim_callback_registered = trim_reg.is_some();

        eprintln!(
            "agility_1621_adapter_capabilities_probe: adapter={name:?}, agility_sdk={:?}",
            crate::gpu::agility::loaded(),
        );
        eprintln!("  {}", caps.summary_line());
        eprintln!(
            "  details: relaxed_format_casting={}, mismatching_output_dims={}, aniso_point_mip={}, compute_write_watch={}, work_graphs=T{}, sample_cmp_grad_bias={}, max_1d_dispatch={}, max_1d_mesh={}",
            caps.relaxed_format_casting,
            caps.mismatching_output_dimensions,
            caps.aniso_filter_with_point_mip,
            caps.compute_only_write_watch,
            caps.work_graphs_tier,
            caps.sample_cmp_gradient_and_bias,
            caps.max_1d_dispatch_size,
            caps.max_1d_dispatch_mesh_size,
        );

        // If tight alignment is supported on this GPU + Agility runtime, verify a real 256-byte
        // committed buffer succeeds with `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`.
        if caps.tight_alignment_tier >= D3D12_TIGHT_ALIGNMENT_TIER_1 {
            let mut tight_buf = sample_small_buffer_desc(256);
            tight_buf.Flags = D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT;
            let info = unsafe { device.GetResourceAllocationInfo(0, &[tight_buf]) };
            eprintln!(
                "  tight 256B buffer allocation info: size={} align={}",
                info.SizeInBytes, info.Alignment
            );
            assert!(info.SizeInBytes != u64::MAX && info.SizeInBytes > 0);
            assert!(info.Alignment <= D3D12_TIGHT_ALIGNMENT_MAX_COMMITTED_BUFFER_ALIGNMENT);
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &tight_buf,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut res,
                    )
                    .expect("CreateCommittedResource with USE_TIGHT_ALIGNMENT");
            }
            assert!(res.is_some());
        }

        // Explicitly drop trim registration before dropping `device` to verify clean unregister.
        drop(trim_reg);
    }
}

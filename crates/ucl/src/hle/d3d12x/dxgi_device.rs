//! The console device is also an IDXGIDevice: titles reach the display output through it
//! (device → IDXGIDevice1 → GetAdapter → EnumOutputs, the output SetFrameIntervalX takes –
//! as Microsoft's public GDK samples do). A PC D3D12 device is not, so a small object answers
//! IDXGIDevice / 1 / 2 with the device's real adapter; every other interface is the device's.
//! Console code only (`real::dev_qi_x`): DXGI asks the device the same and needs the PC answer.

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};

use windows::core::{BOOL, IUnknown, Interface, GUID};
use windows::Win32::Foundation::{E_INVALIDARG, E_NOINTERFACE, HANDLE, RECT};
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_MODE_DESC,
    DXGI_MODE_ROTATION_IDENTITY, DXGI_MODE_SCALING_UNSPECIFIED,
    DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE, DXGI_RATIONAL,
};
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Graphics::Gdi::HMONITOR;

use crate::util::{HRESULT, S_OK};

const E_NOTIMPL: HRESULT = 0x8000_4001u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003u32 as i32;

/// Whether `iid` is one of the DXGI interfaces this object answers.
pub fn answers(iid: &GUID) -> bool {
    [IDXGIObject::IID, IDXGIDevice::IID, IDXGIDevice1::IID, IDXGIDevice2::IID].contains(iid)
}

#[repr(C)]
struct DxgiDevice {
    vtbl: *const [usize; 17],
    refs: AtomicU32,
    /// the D3D12 device (one reference held)
    device: *mut c_void,
    priority: AtomicI32,
    latency: AtomicU32,
}

fn vtbl() -> &'static [usize; 17] {
    static V: std::sync::OnceLock<[usize; 17]> = std::sync::OnceLock::new();
    V.get_or_init(|| [
        qi as usize,
        add_ref as usize,
        release as usize,
        set_private_data as usize,
        set_private_data_interface as usize,
        get_private_data as usize,
        get_parent as usize,
        get_adapter as usize,
        create_surface as usize,
        query_resource_residency as usize,
        set_gpu_thread_priority as usize,
        get_gpu_thread_priority as usize,
        set_maximum_frame_latency as usize,
        get_maximum_frame_latency as usize,
        offer_resources as usize,
        reclaim_resources as usize,
        enqueue_set_event as usize,
    ])
}

/// A new IDXGIDevice2 for `device` (one reference, the caller's).
pub(super) unsafe fn create(device: *mut c_void) -> *mut c_void {
    if let Some(d) = ID3D12Device::from_raw_borrowed(&device) {
        std::mem::forget(d.clone()); // the reference the object holds
    }
    let o = Box::new(DxgiDevice { vtbl: vtbl(), refs: AtomicU32::new(1), device, priority: AtomicI32::new(0), latency: AtomicU32::new(3) });
    Box::into_raw(o) as *mut c_void
}

unsafe fn this<'a>(p: *mut c_void) -> &'a DxgiDevice {
    &*(p as *const DxgiDevice)
}

unsafe fn device<'a>(p: *mut c_void) -> &'a ID3D12Device {
    ID3D12Device::from_raw_borrowed(&this(p).device).unwrap()
}

unsafe extern "system" fn qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if riid.is_null() || out.is_null() {
        return E_POINTER;
    }
    if answers(&*riid) {
        add_ref(p);
        *out = p;
        return S_OK;
    }
    // IUnknown and the D3D12 interfaces: the device's (one identity)
    device(p).query(&*riid, out).0
}

unsafe extern "system" fn add_ref(p: *mut c_void) -> u32 {
    this(p).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn release(p: *mut c_void) -> u32 {
    let n = this(p).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        let o = Box::from_raw(p as *mut DxgiDevice);
        drop(ID3D12Device::from_raw(o.device));
    }
    n
}

unsafe extern "system" fn set_private_data(p: *mut c_void, name: *const GUID, size: u32, data: *const c_void) -> HRESULT {
    device(p).SetPrivateData(name, size, Some(data)).map_or_else(|e| e.code().0, |_| S_OK)
}

unsafe extern "system" fn set_private_data_interface(p: *mut c_void, name: *const GUID, unknown: *mut c_void) -> HRESULT {
    let u = windows::core::IUnknown::from_raw_borrowed(&unknown);
    device(p).SetPrivateDataInterface(name, u).map_or_else(|e| e.code().0, |_| S_OK)
}

unsafe extern "system" fn get_private_data(p: *mut c_void, name: *const GUID, size: *mut u32, data: *mut c_void) -> HRESULT {
    device(p).GetPrivateData(name, size, Some(data)).map_or_else(|e| e.code().0, |_| S_OK)
}

/// the device's adapter (as on PC: the DXGI adapter with its LUID)
unsafe fn adapter(p: *mut c_void) -> Result<IDXGIAdapter, HRESULT> {
    let luid = device(p).GetAdapterLuid();
    let factory: IDXGIFactory4 = CreateDXGIFactory1().map_err(|e| e.code().0)?;
    factory.EnumAdapterByLuid(luid).map_err(|e| e.code().0)
}

unsafe extern "system" fn get_parent(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if riid.is_null() || out.is_null() {
        return E_POINTER;
    }
    match adapter(p) {
        Ok(a) => {
            if adapter_answers(&*riid) && supports_iid(&a, &*riid) {
                *out = DxgiAdapter::create(a);
                S_OK
            } else {
                a.query(&*riid, out).0
            }
        }
        Err(hr) => {
            *out = std::ptr::null_mut();
            hr
        }
    }
}

unsafe extern "system" fn get_adapter(p: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    match adapter(p) {
        Ok(a) => {
            *out = DxgiAdapter::create(a);
            S_OK
        }
        Err(hr) => {
            *out = std::ptr::null_mut();
            hr
        }
    }
}

unsafe extern "system" fn create_surface(_p: *mut c_void, _desc: *const c_void, _n: u32, _usage: u32, _shared: *const c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    E_NOTIMPL
}

/// everything is resident (DXGI_RESIDENCY_FULLY_RESIDENT)
unsafe extern "system" fn query_resource_residency(_p: *mut c_void, _resources: *const *mut c_void, status: *mut u32, n: u32) -> HRESULT {
    if status.is_null() {
        return E_POINTER;
    }
    std::slice::from_raw_parts_mut(status, n as usize).fill(1);
    S_OK
}

unsafe extern "system" fn set_gpu_thread_priority(p: *mut c_void, priority: i32) -> HRESULT {
    if !(-7..=7).contains(&priority) {
        return windows::Win32::Foundation::E_INVALIDARG.0;
    }
    this(p).priority.store(priority, Ordering::Relaxed);
    S_OK
}

unsafe extern "system" fn get_gpu_thread_priority(p: *mut c_void, out: *mut i32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = this(p).priority.load(Ordering::Relaxed);
    S_OK
}

unsafe extern "system" fn set_maximum_frame_latency(p: *mut c_void, n: u32) -> HRESULT {
    this(p).latency.store(if n == 0 { 3 } else { n.min(16) }, Ordering::Relaxed);
    S_OK
}

unsafe extern "system" fn get_maximum_frame_latency(p: *mut c_void, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = this(p).latency.load(Ordering::Relaxed);
    S_OK
}

unsafe extern "system" fn offer_resources(_p: *mut c_void, _n: u32, _resources: *const *mut c_void, _priority: i32) -> HRESULT {
    S_OK
}

unsafe extern "system" fn reclaim_resources(_p: *mut c_void, n: u32, _resources: *const *mut c_void, discarded: *mut i32) -> HRESULT {
    if !discarded.is_null() {
        std::slice::from_raw_parts_mut(discarded, n as usize).fill(0);
    }
    S_OK
}

/// signalling when the GPU work submitted so far is done needs the title's queues: not done
unsafe extern "system" fn enqueue_set_event(_p: *mut c_void, _event: *mut c_void) -> HRESULT {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) == 0 {
        crate::xlog_warn!("D3D12.X: IDXGIDevice2::EnqueueSetEvent – not supported");
    }
    E_NOTIMPL
}

/// Whether `IDXGIAdapter::EnumOutputs(output_idx)` should fall back from a render adapter with no
/// attached display outputs (hybrid/Optimus laptop GPUs, WARP, or headless adapters).
fn should_fallback_enum_outputs(
    output_idx: u32,
    primary_hr: HRESULT,
    has_native_output0: impl FnOnce() -> bool,
) -> bool {
    if primary_hr != DXGI_ERROR_NOT_FOUND.0 {
        return false;
    }
    if output_idx == 0 {
        true
    } else {
        !has_native_output0()
    }
}

fn adapter_answers(iid: &GUID) -> bool {
    [
        IUnknown::IID,
        IDXGIObject::IID,
        IDXGIAdapter::IID,
        IDXGIAdapter1::IID,
        IDXGIAdapter2::IID,
        IDXGIAdapter3::IID,
        IDXGIAdapter4::IID,
    ]
    .contains(iid)
}

unsafe fn supports_iid(a: &IDXGIAdapter, iid: &GUID) -> bool {
    let mut probe: *mut c_void = std::ptr::null_mut();
    let hr = a.query(iid, &mut probe);
    if hr.is_ok() && !probe.is_null() {
        drop(IUnknown::from_raw(probe));
        true
    } else {
        false
    }
}

/// Wrapper around the device's real `IDXGIAdapter` that keeps `EnumOutputs` working on hybrid
/// laptops (where the discrete render adapter owns 0 outputs and the display adapter owns output 0)
/// and headless/WARP environments (synthetic 1080p60 output 0).
#[repr(C)]
struct DxgiAdapter {
    vtbl: *const [usize; 19],
    refs: AtomicU32,
    inner: *mut c_void,
}

impl DxgiAdapter {
    fn vtbl() -> &'static [usize; 19] {
        static V: std::sync::OnceLock<[usize; 19]> = std::sync::OnceLock::new();
        V.get_or_init(|| {
            [
                adapter_qi as usize,
                adapter_add_ref as usize,
                adapter_release as usize,
                adapter_set_private_data as usize,
                adapter_set_private_data_interface as usize,
                adapter_get_private_data as usize,
                adapter_get_parent as usize,
                adapter_enum_outputs as usize,
                adapter_get_desc as usize,
                adapter_check_interface_support as usize,
                adapter_get_desc1 as usize,
                adapter_get_desc2 as usize,
                adapter_reg_hw_cp_teardown as usize,
                adapter_unreg_hw_cp_teardown as usize,
                adapter_query_video_memory_info as usize,
                adapter_set_video_memory_reservation as usize,
                adapter_reg_budget_change as usize,
                adapter_unreg_budget_change as usize,
                adapter_get_desc3 as usize,
            ]
        })
    }

    unsafe fn create(inner: IDXGIAdapter) -> *mut c_void {
        let o = Box::new(Self {
            vtbl: Self::vtbl(),
            refs: AtomicU32::new(1),
            inner: inner.into_raw(),
        });
        Box::into_raw(o) as *mut c_void
    }
}

unsafe fn adapter_this<'a>(p: *mut c_void) -> &'a DxgiAdapter {
    &*(p as *const DxgiAdapter)
}

unsafe fn adapter_inner<'a>(p: *mut c_void) -> &'a IDXGIAdapter {
    IDXGIAdapter::from_raw_borrowed(&adapter_this(p).inner).unwrap()
}

unsafe extern "system" fn adapter_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if riid.is_null() || out.is_null() {
        return E_POINTER;
    }
    let inner = adapter_inner(p);
    if adapter_answers(&*riid) && (*riid == IUnknown::IID || supports_iid(inner, &*riid)) {
        adapter_add_ref(p);
        *out = p;
        return S_OK;
    }
    inner.query(&*riid, out).0
}

unsafe extern "system" fn adapter_add_ref(p: *mut c_void) -> u32 {
    adapter_this(p).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn adapter_release(p: *mut c_void) -> u32 {
    let n = adapter_this(p).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        let o = Box::from_raw(p as *mut DxgiAdapter);
        drop(IDXGIAdapter::from_raw(o.inner));
    }
    n
}

unsafe extern "system" fn adapter_set_private_data(
    p: *mut c_void,
    name: *const GUID,
    size: u32,
    data: *const c_void,
) -> HRESULT {
    let inner = adapter_inner(p);
    (Interface::vtable(inner).base__.SetPrivateData)(inner.as_raw(), name, size, data).0
}

unsafe extern "system" fn adapter_set_private_data_interface(
    p: *mut c_void,
    name: *const GUID,
    unknown: *mut c_void,
) -> HRESULT {
    let inner = adapter_inner(p);
    (Interface::vtable(inner).base__.SetPrivateDataInterface)(inner.as_raw(), name, unknown).0
}

unsafe extern "system" fn adapter_get_private_data(
    p: *mut c_void,
    name: *const GUID,
    size: *mut u32,
    data: *mut c_void,
) -> HRESULT {
    let inner = adapter_inner(p);
    (Interface::vtable(inner).base__.GetPrivateData)(inner.as_raw(), name, size, data).0
}

unsafe extern "system" fn adapter_get_parent(
    p: *mut c_void,
    riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let inner = adapter_inner(p);
    (Interface::vtable(inner).base__.GetParent)(inner.as_raw(), riid, out).0
}

unsafe extern "system" fn adapter_enum_outputs(
    p: *mut c_void,
    output_idx: u32,
    pp_output: *mut *mut c_void,
) -> HRESULT {
    if pp_output.is_null() {
        return E_POINTER;
    }
    *pp_output = std::ptr::null_mut();
    let inner = adapter_inner(p);
    match inner.EnumOutputs(output_idx) {
        Ok(out) => {
            *pp_output = out.into_raw();
            return S_OK;
        }
        Err(e) => {
            let hr = e.code().0;
            if !should_fallback_enum_outputs(output_idx, hr, || inner.EnumOutputs(0).is_ok()) {
                return hr;
            }
        }
    }

    if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() {
        let mut i = 0u32;
        while let Ok(cand) = factory.EnumAdapters1(i) {
            i += 1;
            if cand.EnumOutputs(0).is_ok() {
                static LOGGED: std::sync::Once = std::sync::Once::new();
                LOGGED.call_once(|| {
                    let desc = cand
                        .GetDesc1()
                        .map(|d| {
                            let end = d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len());
                            String::from_utf16_lossy(&d.Description[..end])
                        })
                        .unwrap_or_else(|_| "unknown".to_string());
                    crate::xlog_info!(
                        "D3D12.X: IDXGIAdapter::EnumOutputs fell back from render adapter to display adapter '{desc}' (hybrid GPU)"
                    );
                });
                return match cand.EnumOutputs(output_idx) {
                    Ok(out) => {
                        *pp_output = out.into_raw();
                        S_OK
                    }
                    Err(e) => e.code().0,
                };
            }
        }
    }

    if output_idx == 0 {
        static LOGGED_SYNTH: std::sync::Once = std::sync::Once::new();
        LOGGED_SYNTH.call_once(|| {
            crate::xlog_info!(
                "D3D12.X: IDXGIAdapter::EnumOutputs(0) found no display outputs; returning synthetic 1920x1080@60Hz output"
            );
        });
        *pp_output = SyntheticOutput::create();
        S_OK
    } else {
        DXGI_ERROR_NOT_FOUND.0
    }
}

unsafe extern "system" fn adapter_get_desc(p: *mut c_void, desc: *mut DXGI_ADAPTER_DESC) -> HRESULT {
    let inner = adapter_inner(p);
    (Interface::vtable(inner).GetDesc)(inner.as_raw(), desc).0
}

unsafe extern "system" fn adapter_check_interface_support(
    p: *mut c_void,
    iid: *const GUID,
    umd_version: *mut i64,
) -> HRESULT {
    let inner = adapter_inner(p);
    (Interface::vtable(inner).CheckInterfaceSupport)(inner.as_raw(), iid, umd_version).0
}

unsafe extern "system" fn adapter_get_desc1(p: *mut c_void, desc: *mut DXGI_ADAPTER_DESC1) -> HRESULT {
    match adapter_inner(p).cast::<IDXGIAdapter1>() {
        Ok(a) => (Interface::vtable(&a).GetDesc1)(a.as_raw(), desc).0,
        Err(e) => e.code().0,
    }
}

unsafe extern "system" fn adapter_get_desc2(p: *mut c_void, desc: *mut DXGI_ADAPTER_DESC2) -> HRESULT {
    match adapter_inner(p).cast::<IDXGIAdapter2>() {
        Ok(a) => (Interface::vtable(&a).GetDesc2)(a.as_raw(), desc).0,
        Err(e) => e.code().0,
    }
}

unsafe extern "system" fn adapter_reg_hw_cp_teardown(
    p: *mut c_void,
    event: HANDLE,
    cookie: *mut u32,
) -> HRESULT {
    match adapter_inner(p).cast::<IDXGIAdapter3>() {
        Ok(a) => (Interface::vtable(&a).RegisterHardwareContentProtectionTeardownStatusEvent)(
            a.as_raw(),
            event,
            cookie,
        )
        .0,
        Err(e) => e.code().0,
    }
}

unsafe extern "system" fn adapter_unreg_hw_cp_teardown(p: *mut c_void, cookie: u32) {
    if let Ok(a) = adapter_inner(p).cast::<IDXGIAdapter3>() {
        (Interface::vtable(&a).UnregisterHardwareContentProtectionTeardownStatus)(a.as_raw(), cookie);
    }
}

unsafe extern "system" fn adapter_query_video_memory_info(
    p: *mut c_void,
    node_index: u32,
    segment_group: DXGI_MEMORY_SEGMENT_GROUP,
    info: *mut DXGI_QUERY_VIDEO_MEMORY_INFO,
) -> HRESULT {
    match adapter_inner(p).cast::<IDXGIAdapter3>() {
        Ok(a) => {
            (Interface::vtable(&a).QueryVideoMemoryInfo)(a.as_raw(), node_index, segment_group, info).0
        }
        Err(e) => e.code().0,
    }
}

unsafe extern "system" fn adapter_set_video_memory_reservation(
    p: *mut c_void,
    node_index: u32,
    segment_group: DXGI_MEMORY_SEGMENT_GROUP,
    reservation: u64,
) -> HRESULT {
    match adapter_inner(p).cast::<IDXGIAdapter3>() {
        Ok(a) => (Interface::vtable(&a).SetVideoMemoryReservation)(
            a.as_raw(),
            node_index,
            segment_group,
            reservation,
        )
        .0,
        Err(e) => e.code().0,
    }
}

unsafe extern "system" fn adapter_reg_budget_change(
    p: *mut c_void,
    event: HANDLE,
    cookie: *mut u32,
) -> HRESULT {
    match adapter_inner(p).cast::<IDXGIAdapter3>() {
        Ok(a) => (Interface::vtable(&a).RegisterVideoMemoryBudgetChangeNotificationEvent)(
            a.as_raw(),
            event,
            cookie,
        )
        .0,
        Err(e) => e.code().0,
    }
}

unsafe extern "system" fn adapter_unreg_budget_change(p: *mut c_void, cookie: u32) {
    if let Ok(a) = adapter_inner(p).cast::<IDXGIAdapter3>() {
        (Interface::vtable(&a).UnregisterVideoMemoryBudgetChangeNotification)(a.as_raw(), cookie);
    }
}

unsafe extern "system" fn adapter_get_desc3(p: *mut c_void, desc: *mut DXGI_ADAPTER_DESC3) -> HRESULT {
    match adapter_inner(p).cast::<IDXGIAdapter4>() {
        Ok(a) => (Interface::vtable(&a).GetDesc3)(a.as_raw(), desc).0,
        Err(e) => e.code().0,
    }
}

/// Minimal synthetic `IDXGIOutput` (1920x1080@60Hz) returned only when no adapter on the host
/// exposes a real display output (headless / CI).
#[repr(C)]
struct SyntheticOutput {
    vtbl: *const [usize; 19],
    refs: AtomicU32,
}

impl SyntheticOutput {
    fn vtbl() -> &'static [usize; 19] {
        static V: std::sync::OnceLock<[usize; 19]> = std::sync::OnceLock::new();
        V.get_or_init(|| {
            [
                out_qi as usize,
                out_add_ref as usize,
                out_release as usize,
                out_set_private_data as usize,
                out_set_private_data_interface as usize,
                out_get_private_data as usize,
                out_get_parent as usize,
                out_get_desc as usize,
                out_get_display_mode_list as usize,
                out_find_closest_matching_mode as usize,
                out_wait_for_vblank as usize,
                out_take_ownership as usize,
                out_release_ownership as usize,
                out_get_gamma_caps as usize,
                out_set_gamma_control as usize,
                out_get_gamma_control as usize,
                out_set_display_surface as usize,
                out_get_display_surface_data as usize,
                out_get_frame_statistics as usize,
            ]
        })
    }

    fn create() -> *mut c_void {
        Box::into_raw(Box::new(Self {
            vtbl: Self::vtbl(),
            refs: AtomicU32::new(1),
        })) as *mut c_void
    }
}

fn synthetic_mode(format: DXGI_FORMAT) -> DXGI_MODE_DESC {
    DXGI_MODE_DESC {
        Width: 1920,
        Height: 1080,
        RefreshRate: DXGI_RATIONAL {
            Numerator: 60000,
            Denominator: 1000,
        },
        Format: if format == DXGI_FORMAT_UNKNOWN {
            DXGI_FORMAT_R8G8B8A8_UNORM
        } else {
            format
        },
        ScanlineOrdering: DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE,
        Scaling: DXGI_MODE_SCALING_UNSPECIFIED,
    }
}

unsafe fn out_this<'a>(p: *mut c_void) -> &'a SyntheticOutput {
    &*(p as *const SyntheticOutput)
}

unsafe extern "system" fn out_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if riid.is_null() || out.is_null() {
        return E_POINTER;
    }
    if [IUnknown::IID, IDXGIObject::IID, IDXGIOutput::IID].contains(&*riid) {
        out_add_ref(p);
        *out = p;
        S_OK
    } else {
        *out = std::ptr::null_mut();
        E_NOINTERFACE.0
    }
}

unsafe extern "system" fn out_add_ref(p: *mut c_void) -> u32 {
    out_this(p).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn out_release(p: *mut c_void) -> u32 {
    let n = out_this(p).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        drop(Box::from_raw(p as *mut SyntheticOutput));
    }
    n
}

unsafe extern "system" fn out_set_private_data(
    _p: *mut c_void,
    _name: *const GUID,
    _size: u32,
    _data: *const c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "system" fn out_set_private_data_interface(
    _p: *mut c_void,
    _name: *const GUID,
    _unknown: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "system" fn out_get_private_data(
    _p: *mut c_void,
    _name: *const GUID,
    _size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    DXGI_ERROR_NOT_FOUND.0
}

unsafe extern "system" fn out_get_parent(
    _p: *mut c_void,
    _riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE.0
}

unsafe extern "system" fn out_get_desc(_p: *mut c_void, desc: *mut DXGI_OUTPUT_DESC) -> HRESULT {
    if desc.is_null() {
        return E_POINTER;
    }
    let mut name = [0u16; 32];
    for (dst, src) in name.iter_mut().zip(r"\\.\DISPLAY1".encode_utf16()) {
        *dst = src;
    }
    *desc = DXGI_OUTPUT_DESC {
        DeviceName: name,
        DesktopCoordinates: RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        },
        AttachedToDesktop: BOOL(1),
        Rotation: DXGI_MODE_ROTATION_IDENTITY,
        Monitor: HMONITOR(std::ptr::null_mut()),
    };
    S_OK
}

unsafe extern "system" fn out_get_display_mode_list(
    _p: *mut c_void,
    enum_format: DXGI_FORMAT,
    _flags: DXGI_ENUM_MODES,
    p_num_modes: *mut u32,
    p_desc: *mut DXGI_MODE_DESC,
) -> HRESULT {
    if p_num_modes.is_null() {
        return E_POINTER;
    }
    if p_desc.is_null() {
        *p_num_modes = 1;
        return S_OK;
    }
    if *p_num_modes == 0 {
        *p_num_modes = 1;
        return DXGI_ERROR_MORE_DATA.0;
    }
    *p_desc = synthetic_mode(enum_format);
    *p_num_modes = 1;
    S_OK
}

unsafe extern "system" fn out_find_closest_matching_mode(
    _p: *mut c_void,
    p_mode_to_match: *const DXGI_MODE_DESC,
    p_closest_match: *mut DXGI_MODE_DESC,
    _p_concerned_device: *mut c_void,
) -> HRESULT {
    if p_mode_to_match.is_null() || p_closest_match.is_null() {
        return E_INVALIDARG.0;
    }
    let fmt = (*p_mode_to_match).Format;
    *p_closest_match = synthetic_mode(fmt);
    S_OK
}

unsafe extern "system" fn out_wait_for_vblank(_p: *mut c_void) -> HRESULT {
    S_OK
}

unsafe extern "system" fn out_take_ownership(
    _p: *mut c_void,
    _p_device: *mut c_void,
    _exclusive: BOOL,
) -> HRESULT {
    S_OK
}

unsafe extern "system" fn out_release_ownership(_p: *mut c_void) {}

unsafe extern "system" fn out_get_gamma_caps(
    _p: *mut c_void,
    _p_caps: *mut windows::Win32::Graphics::Dxgi::Common::DXGI_GAMMA_CONTROL_CAPABILITIES,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "system" fn out_set_gamma_control(
    _p: *mut c_void,
    _p_array: *const windows::Win32::Graphics::Dxgi::Common::DXGI_GAMMA_CONTROL,
) -> HRESULT {
    S_OK
}

unsafe extern "system" fn out_get_gamma_control(
    _p: *mut c_void,
    _p_array: *mut windows::Win32::Graphics::Dxgi::Common::DXGI_GAMMA_CONTROL,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "system" fn out_set_display_surface(
    _p: *mut c_void,
    _p_surface: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "system" fn out_get_display_surface_data(
    _p: *mut c_void,
    _p_dest: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "system" fn out_get_frame_statistics(
    _p: *mut c_void,
    p_stats: *mut DXGI_FRAME_STATISTICS,
) -> HRESULT {
    if !p_stats.is_null() {
        *p_stats = DXGI_FRAME_STATISTICS::default();
    }
    S_OK
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::D3D12CreateDevice;

    #[test]
    fn should_fallback_enum_outputs_preserves_native_end_and_errors() {
        let not_found = DXGI_ERROR_NOT_FOUND.0;
        assert!(!should_fallback_enum_outputs(0, S_OK, || false));
        assert!(!should_fallback_enum_outputs(0, E_POINTER, || false));
        assert!(should_fallback_enum_outputs(0, not_found, || false));
        assert!(should_fallback_enum_outputs(0, not_found, || true));
        assert!(!should_fallback_enum_outputs(1, not_found, || true));
        assert!(should_fallback_enum_outputs(1, not_found, || false));
    }

    #[test]
    fn synthetic_output_reports_valid_1080p_desc_modes_and_vblank() {
        unsafe {
            let out: IDXGIOutput = IDXGIOutput::from_raw(SyntheticOutput::create());
            let desc = out.GetDesc().expect("synthetic GetDesc must succeed");
            assert!(desc.AttachedToDesktop.as_bool());
            assert_eq!(desc.DesktopCoordinates.right - desc.DesktopCoordinates.left, 1920);
            assert_eq!(desc.DesktopCoordinates.bottom - desc.DesktopCoordinates.top, 1080);
            let name_end = desc.DeviceName.iter().position(|&c| c == 0).unwrap_or(desc.DeviceName.len());
            assert_eq!(String::from_utf16_lossy(&desc.DeviceName[..name_end]), r"\\.\DISPLAY1");

            let mut count = 0u32;
            out.GetDisplayModeList(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_ENUM_MODES(0), &mut count, None)
                .expect("mode count query must succeed");
            assert_eq!(count, 1);

            let mut modes = [DXGI_MODE_DESC::default(); 1];
            out.GetDisplayModeList(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                DXGI_ENUM_MODES(0),
                &mut count,
                Some(modes.as_mut_ptr()),
            )
            .expect("mode list query must succeed");
            assert_eq!(count, 1);
            assert_eq!(modes[0].Width, 1920);
            assert_eq!(modes[0].Height, 1080);
            assert_eq!(modes[0].Format, DXGI_FORMAT_R8G8B8A8_UNORM);
            assert_eq!(modes[0].RefreshRate.Numerator, 60000);
            assert_eq!(modes[0].RefreshRate.Denominator, 1000);

            out.WaitForVBlank().expect("WaitForVBlank must succeed");
            let mut stats = DXGI_FRAME_STATISTICS::default();
            out.GetFrameStatistics(&mut stats).expect("GetFrameStatistics must succeed");
            assert_eq!(stats.PresentCount, 0);
        }
    }

    #[test]
    fn warp_device_dxgi_adapter_enum_outputs_falls_back_cleanly_and_terminates() {
        unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
                return crate::gpu::recomp::runner::skip_test("no DXGI factory");
            };
            let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
                return crate::gpu::recomp::runner::skip_test("no WARP adapter");
            };
            let warp_luid = warp.GetDesc().expect("warp GetDesc").AdapterLuid;
            let mut dev_opt: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev_opt).is_err() {
                return crate::gpu::recomp::runner::skip_test("D3D12CreateDevice(WARP) failed");
            }
            let dev = dev_opt.unwrap();

            // Confirm precondition: raw WARP adapter has no directly attached outputs.
            assert_eq!(
                warp.EnumOutputs(0).unwrap_err().code().0,
                DXGI_ERROR_NOT_FOUND.0,
                "expected raw WARP adapter to return DXGI_ERROR_NOT_FOUND on EnumOutputs(0)"
            );

            let dxgi_dev = IDXGIDevice::from_raw(create(dev.as_raw()));
            let adapter = dxgi_dev.GetAdapter().expect("GetAdapter must succeed");
            let out0 = adapter.EnumOutputs(0).expect("wrapped EnumOutputs(0) must fall back cleanly");
            let desc0 = out0.GetDesc().expect("output 0 GetDesc must succeed");
            assert!(desc0.DesktopCoordinates.right > desc0.DesktopCoordinates.left);
            assert!(desc0.DesktopCoordinates.bottom > desc0.DesktopCoordinates.top);

            let adapter1: IDXGIAdapter1 = adapter.cast().expect("QI to IDXGIAdapter1 must succeed");
            let luid1 = adapter1.GetDesc1().expect("GetDesc1 must succeed").AdapterLuid;
            assert_eq!(luid1.LowPart, warp_luid.LowPart);
            assert_eq!(luid1.HighPart, warp_luid.HighPart);
            let _ = adapter1.EnumOutputs(0).expect("IDXGIAdapter1::EnumOutputs(0) must keep fallback");

            let mut ended = false;
            for idx in 0..16u32 {
                match adapter.EnumOutputs(idx) {
                    Ok(_) => continue,
                    Err(e) => {
                        assert_eq!(e.code().0, DXGI_ERROR_NOT_FOUND.0);
                        ended = true;
                        break;
                    }
                }
            }
            assert!(ended, "EnumOutputs loop must terminate with DXGI_ERROR_NOT_FOUND");
        }
    }
}

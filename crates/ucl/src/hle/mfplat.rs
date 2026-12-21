//! `mfplat.dll` – Media Foundation console helpers on top of Windows Media Foundation.
//!
//! All standard Media Foundation exports (`MFStartup`, `MFCreateDXGIDeviceManager`,
//! `MFCreateMediaType`, `MFCreateSample`, `MFCreateAttributes`, …) fall back transparently
//! to the system `mfplat.dll` (see `hle::build`).
//!
//! Xbox GDK titles additionally import `MFResetDXGIDeviceManagerX`, which binds a D3D12
//! device to an `IMFDXGIDeviceManager`. On Windows PC, `IMFDXGIDeviceManager::ResetDevice`
//! expects an `ID3D11Device` (typically with video + BGRA support and multithread
//! protection enabled) and rejects `ID3D12Device` directly. When a direct `ResetDevice`
//! fails for an `ID3D12Device`, we create a companion D3D11 device on the same adapter
//! LUID, enable `ID3D10Multithread::SetMultithreadProtected(TRUE)`, and pass that to
//! `IMFDXGIDeviceManager::ResetDevice` with the caller's `resetToken`.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::ManuallyDrop;

use windows::core::{GUID, IUnknown, Interface};
use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
use windows::Win32::Media::MediaFoundation::IMFDXGIDeviceManager;

use crate::util::{E_POINTER, HRESULT};
pub(crate) use super::d3d11x::nv12::MFCreateNV12ToRGB32ConverterX;

const D3D_DRIVER_TYPE_UNKNOWN: i32 = 0;
const D3D_DRIVER_TYPE_HARDWARE: i32 = 1;
const D3D_DRIVER_TYPE_WARP: i32 = 5;

const D3D11_CREATE_DEVICE_BGRA_SUPPORT: u32 = 0x20;
const D3D11_CREATE_DEVICE_VIDEO_SUPPORT: u32 = 0x800;
const D3D11_SDK_VERSION: u32 = 7;

const D3D_FEATURE_LEVELS: [u32; 4] = [
    0xb100, // D3D_FEATURE_LEVEL_11_1
    0xb000, // D3D_FEATURE_LEVEL_11_0
    0xa100, // D3D_FEATURE_LEVEL_10_1
    0xa000, // D3D_FEATURE_LEVEL_10_0
];

/// `ID3D10Multithread`: `{9B7E4E00-342C-4106-A19F-4F2704F689F0}`.
const IID_ID3D10_MULTITHREAD: GUID = GUID::from_u128(0x9b7e4e00_342c_4106_a19f_4f2704f689f0);
const ID3D10_MULTITHREAD_SET_PROTECTED: usize = 5;

type D3D11CreateDeviceFn = unsafe extern "system" fn(
    pAdapter: *mut c_void,
    DriverType: i32,
    Software: *mut c_void,
    Flags: u32,
    pFeatureLevels: *const u32,
    FeatureLevels: u32,
    SDKVersion: u32,
    ppDevice: *mut *mut c_void,
    pFeatureLevel: *mut u32,
    ppImmediateContext: *mut *mut c_void,
) -> HRESULT;

type SetMultithreadProtectedFn = unsafe extern "system" fn(*mut c_void, i32) -> i32;

pub fn exports() -> Vec<(&'static str, usize)> {
    crate::hle_exports![MFResetDXGIDeviceManagerX]
}

/// Enable `ID3D10Multithread::SetMultithreadProtected(TRUE)` on a D3D11 device as required
/// by `IMFDXGIDeviceManager::ResetDevice`.
unsafe fn enable_multithread_protection(d3d11_dev: &IUnknown) {
    let mut mt_raw: *mut c_void = std::ptr::null_mut();
    let hr = d3d11_dev.query(&IID_ID3D10_MULTITHREAD, &mut mt_raw);
    if hr.is_ok() && !mt_raw.is_null() {
        let mt = IUnknown::from_raw(mt_raw);
        let vtbl = *(mt.as_raw() as *const *const usize);
        let set_protected: SetMultithreadProtectedFn =
            std::mem::transmute(*vtbl.add(ID3D10_MULTITHREAD_SET_PROTECTED));
        set_protected(mt.as_raw(), 1);
    }
}

/// Find the DXGI adapter matching `luid` (if non-zero).
unsafe fn adapter_for_luid(luid: LUID) -> Option<IDXGIAdapter> {
    if luid.LowPart == 0 && luid.HighPart == 0 {
        return None;
    }
    let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
    factory.EnumAdapterByLuid::<IDXGIAdapter>(luid).ok()
}

/// Create a companion D3D11 device (with video + BGRA support and multithread protection)
/// on the given adapter LUID so Windows' `IMFDXGIDeviceManager` can drive hardware MFTs.
unsafe fn create_d3d11_bridge(luid: Option<LUID>) -> Result<IUnknown, String> {
    let d3d11 = crate::resolver::system_module("d3d11.dll")
        .ok_or_else(|| "d3d11.dll not available".to_string())?;
    let proc = crate::resolver::system_proc_in(
        d3d11,
        &crate::pe::ImportName::Name { hint: 0, name: "D3D11CreateDevice".into() },
    )
    .ok_or_else(|| "D3D11CreateDevice export missing".to_string())?;
    let create_device: D3D11CreateDeviceFn = std::mem::transmute(proc);

    let adapter = luid.and_then(|l| adapter_for_luid(l));

    let try_create = |adapter_ptr: *mut c_void, driver_type: i32, flags: u32| -> Result<IUnknown, HRESULT> {
        let mut dev: *mut c_void = std::ptr::null_mut();
        let mut ctx: *mut c_void = std::ptr::null_mut();
        let mut fl: u32 = 0;
        let hr = create_device(
            adapter_ptr,
            driver_type,
            std::ptr::null_mut(),
            flags,
            D3D_FEATURE_LEVELS.as_ptr(),
            D3D_FEATURE_LEVELS.len() as u32,
            D3D11_SDK_VERSION,
            &mut dev,
            &mut fl,
            &mut ctx,
        );
        if !ctx.is_null() {
            drop(IUnknown::from_raw(ctx));
        }
        if hr >= 0 && !dev.is_null() {
            let unk = IUnknown::from_raw(dev);
            enable_multithread_protection(&unk);
            Ok(unk)
        } else {
            if !dev.is_null() {
                drop(IUnknown::from_raw(dev));
            }
            Err(hr)
        }
    };

    let mut last_hr: HRESULT = 0;
    let flag_sets = [
        D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT,
        D3D11_CREATE_DEVICE_BGRA_SUPPORT,
    ];

    // 1. Prefer the exact adapter matching the D3D12 device's LUID.
    if let Some(ref a) = adapter {
        for flags in flag_sets {
            match try_create(a.as_raw(), D3D_DRIVER_TYPE_UNKNOWN, flags) {
                Ok(dev) => return Ok(dev),
                Err(hr) => last_hr = hr,
            }
        }
    }

    // 2. Fall back to default hardware adapter, then WARP.
    for driver_type in [D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP] {
        for flags in flag_sets {
            match try_create(std::ptr::null_mut(), driver_type, flags) {
                Ok(dev) => return Ok(dev),
                Err(hr) => last_hr = hr,
            }
        }
    }

    Err(format!("D3D11CreateDevice failed: {:#x}", last_hr as u32))
}

/// `ID3D12DXVKInteropDevice` (vkd3d-proton's `vkd3d_device_vkd3d_ext.idl`): only a vkd3d-proton
/// device answers it.
pub(crate) const IID_D3D12_DXVK_INTEROP_DEVICE: windows::core::GUID = windows::core::GUID::from_u128(0x39da4e09_bd1c_4198_9fae_86bbe3be41fd);

/// The D3D12 device comes from vkd3d-proton (D3D12 on Vulkan). Its DXGI adapters are not
/// Windows' own, and Windows' d3d11.dll dereferences null on one (a private interface it
/// queries is missing), so no companion D3D11 device can be made for it.
unsafe fn is_vkd3d_proton(device: &ID3D12Device) -> bool {
    let mut p: *mut c_void = std::ptr::null_mut();
    if device.query(&IID_D3D12_DXVK_INTEROP_DEVICE, &mut p).is_ok() && !p.is_null() {
        drop(IUnknown::from_raw(p));
        return true;
    }
    false
}

/// Xbox GDK `MFResetDXGIDeviceManagerX(IMFDXGIDeviceManager*, IUnknown*, UINT32) -> HRESULT`.
pub unsafe extern "system" fn MFResetDXGIDeviceManagerX(
    pDeviceManager: *mut c_void,
    pDevice: *mut c_void,
    resetToken: u32,
) -> HRESULT {
    if pDeviceManager.is_null() || pDevice.is_null() {
        return E_POINTER;
    }

    // Borrow caller-owned COM pointers without taking ownership (no Release on drop).
    let manager = ManuallyDrop::new(IMFDXGIDeviceManager::from_raw(pDeviceManager));
    let device_unk = ManuallyDrop::new(IUnknown::from_raw(pDevice));

    // First try passing the device directly (succeeds if it is already an ID3D11Device
    // or if Windows accepts it directly).
    match manager.ResetDevice(&*device_unk, resetToken) {
        Ok(()) => {
            crate::xlog_debug!("mfplat: MFResetDXGIDeviceManagerX direct ResetDevice succeeded");
            return 0;
        }
        Err(direct_err) => {
            let direct_hr = direct_err.code().0;

            // Xbox titles pass an ID3D12Device; Windows' IMFDXGIDeviceManager::ResetDevice
            // requires an ID3D11Device. Bridge via a companion D3D11 device on the same
            // adapter LUID so Media Foundation hardware transforms / MFSourceReader work.
            if let Ok(d3d12_dev) = device_unk.cast::<ID3D12Device>() {
                if is_vkd3d_proton(&d3d12_dev) {
                    crate::xlog_warn!(
                        "mfplat: MFResetDXGIDeviceManagerX: no D3D11 bridge on vkd3d-proton; returning direct error {:#x}",
                        direct_hr as u32
                    );
                    return direct_hr;
                }
                let luid = d3d12_dev.GetAdapterLuid();
                match create_d3d11_bridge(Some(luid)) {
                    Ok(d3d11_unk) => match manager.ResetDevice(&d3d11_unk, resetToken) {
                        Ok(()) => {
                            crate::xlog_info!(
                                "mfplat: MFResetDXGIDeviceManagerX bridged ID3D12Device (LUID {:x}:{:x}) via companion D3D11 device",
                                luid.HighPart,
                                luid.LowPart
                            );
                            return 0;
                        }
                        Err(bridge_err) => {
                            let bridge_hr = bridge_err.code().0;
                            crate::xlog_warn!(
                                "mfplat: MFResetDXGIDeviceManagerX bridged ResetDevice failed: {:#x} (direct was {:#x})",
                                bridge_hr as u32,
                                direct_hr as u32
                            );
                            return bridge_hr;
                        }
                    },
                    Err(e) => {
                        crate::xlog_warn!(
                            "mfplat: MFResetDXGIDeviceManagerX failed to create D3D11 bridge ({e}); returning direct error {:#x}",
                            direct_hr as u32
                        );
                        return direct_hr;
                    }
                }
            }

            crate::xlog_warn!(
                "mfplat: MFResetDXGIDeviceManagerX ResetDevice failed: {:#x}",
                direct_hr as u32
            );
            direct_hr
        }
    }
}

#[cfg(test)]
mod tests;

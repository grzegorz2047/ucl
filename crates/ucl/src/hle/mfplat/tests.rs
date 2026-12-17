#![cfg(feature = "t-core-host")]
use super::*;
use crate::pe::ImportName;
use crate::resolver::Source;
use crate::util::{E_INVALIDARG, S_OK};

#[test]
fn routing_and_system_fallback() {
    let name = |s: &str| ImportName::Name { hint: 0, name: s.into() };
    assert_eq!(
        crate::resolver::classify("mfplat.dll", &name("MFResetDXGIDeviceManagerX")),
        Source::Hle(crate::hle::MFPLAT.to_string())
    );
    assert_eq!(
        crate::resolver::classify("mfplat.dll", &name("MFStartup")),
        Source::System("mfplat.dll".to_string())
    );
    assert_eq!(
        crate::resolver::classify("mfplat.dll", &name("MFCreateDXGIDeviceManager")),
        Source::System("mfplat.dll".to_string())
    );
    assert_eq!(
        crate::resolver::classify("mfplat.dll", &name("MFCreateMediaType")),
        Source::System("mfplat.dll".to_string())
    );

    // LoadLibrary + GetProcAddress roundtrip for both HLE and system exports.
    let h = crate::resolver::load_library("mfplat.dll").expect("load_library(mfplat.dll)");
    let hle_fn = crate::resolver::get_proc_address(h, &name("MFResetDXGIDeviceManagerX"))
        .expect("GetProcAddress(MFResetDXGIDeviceManagerX)");
    assert_eq!(hle_fn, MFResetDXGIDeviceManagerX as usize);
    let sys_fn = crate::resolver::get_proc_address(h, &name("MFStartup"))
        .expect("GetProcAddress(MFStartup)");
    assert_ne!(sys_fn, 0);
}

#[test]
fn null_pointers_return_e_pointer() {
    unsafe {
        assert_eq!(
            MFResetDXGIDeviceManagerX(std::ptr::null_mut(), std::ptr::null_mut(), 0),
            E_POINTER
        );
        assert_eq!(
            MFResetDXGIDeviceManagerX(0x1000 as *mut c_void, std::ptr::null_mut(), 1),
            E_POINTER
        );
        assert_eq!(
            MFResetDXGIDeviceManagerX(std::ptr::null_mut(), 0x1000 as *mut c_void, 1),
            E_POINTER
        );
    }
}

#[test]
fn reset_dxgi_device_manager_with_d3d12_device_and_token_validation() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Media::MediaFoundation::{
        MFCreateDXGIDeviceManager, MFShutdown, MFStartup, MFSTARTUP_LITE, MF_VERSION,
    };

    unsafe {
        if MFStartup(MF_VERSION, MFSTARTUP_LITE).is_err() {
            return;
        }

        let mut reset_token: u32 = 0;
        let mut manager: Option<IMFDXGIDeviceManager> = None;
        let hr = MFCreateDXGIDeviceManager(&mut reset_token, &mut manager);
        assert!(hr.is_ok(), "MFCreateDXGIDeviceManager failed: {hr:?}");
        let manager = manager.expect("manager");

        let Ok(d3d12_dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
            let _ = MFShutdown();
            return;
        };

        if is_vkd3d_proton(&d3d12_dev) {
            // no companion D3D11 device on vkd3d-proton: the direct result comes back
            let unk: IUnknown = d3d12_dev.cast().unwrap();
            let direct = manager.ResetDevice(&unk, reset_token).map_or_else(|e| e.code().0, |()| S_OK);
            let hr = MFResetDXGIDeviceManagerX(manager.as_raw(), d3d12_dev.as_raw(), reset_token);
            assert_eq!(hr, direct, "vkd3d-proton device: direct ResetDevice result expected");
            drop(manager);
            drop(d3d12_dev);
            let _ = MFShutdown();
            return;
        }

        // Invalid reset token MUST be rejected.
        let bad_token = reset_token.wrapping_add(1);
        let hr_bad = MFResetDXGIDeviceManagerX(
            manager.as_raw(),
            d3d12_dev.as_raw(),
            bad_token,
        );
        assert_eq!(
            hr_bad, E_INVALIDARG,
            "invalid token should return E_INVALIDARG, got {:#x}",
            hr_bad as u32
        );

        // Valid reset token with ID3D12Device must succeed.
        let hr_ok = MFResetDXGIDeviceManagerX(
            manager.as_raw(),
            d3d12_dev.as_raw(),
            reset_token,
        );
        assert_eq!(hr_ok, S_OK, "MFResetDXGIDeviceManagerX failed: {:#x}", hr_ok as u32);

        // Verify the device manager now has a usable device handle.
        let handle = manager
            .OpenDeviceHandle()
            .expect("OpenDeviceHandle should succeed after MFResetDXGIDeviceManagerX");
        manager
            .TestDevice(handle)
            .expect("TestDevice should succeed on reset device");
        manager
            .CloseDeviceHandle(handle)
            .expect("CloseDeviceHandle should succeed");

        // Also verify the D3D11 bridge path works end-to-end on the same adapter LUID.
        let luid = d3d12_dev.GetAdapterLuid();
        let d3d11_unk = create_d3d11_bridge(Some(luid))
            .expect("create_d3d11_bridge should succeed");
        manager
            .ResetDevice(&d3d11_unk, reset_token)
            .expect("ResetDevice with bridged D3D11 device should succeed");
        let handle2 = manager
            .OpenDeviceHandle()
            .expect("OpenDeviceHandle should succeed on bridged D3D11 device");
        manager
            .TestDevice(handle2)
            .expect("TestDevice should succeed on bridged D3D11 device");
        manager
            .CloseDeviceHandle(handle2)
            .expect("CloseDeviceHandle should succeed");

        drop(manager);
        drop(d3d11_unk);
        drop(d3d12_dev);
        let _ = MFShutdown();
    }
}

/// A device of Windows' D3D12 runtime (d3d12.dll from System32) is not taken for vkd3d-proton,
/// and one of vkd3d-proton (its d3d12.dll next to the test binary) is.
#[test]
fn vkd3d_proton_devices_are_recognised() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        let Ok(module) = GetModuleHandleW(windows::core::w!("d3d12.dll")) else { panic!("d3d12.dll not loaded") };
        let mut buf = [0u16; 1024];
        let n = GetModuleFileNameW(Some(module), &mut buf) as usize;
        let path = String::from_utf16_lossy(&buf[..n]).to_lowercase();
        let windows_runtime = path.contains("\\windows\\system32\\");
        assert_eq!(is_vkd3d_proton(&dev), !windows_runtime, "d3d12.dll from {path}");
    }
}

//! ERA extends the standard device enumerator with a channel-count query.
//! Keep the desktop enumerator and endpoints for all other operations.
#![allow(non_snake_case)]
use std::ffi::c_void;
use windows::core::{GUID, HRESULT, Interface, PCWSTR, PWSTR, Ref, Result};
use windows::Win32::Media::Audio::*;
use windows::Win32::System::Com::{CoTaskMemFree, CLSCTX_ALL, CLSCTX, STGM, StructuredStorage::PROPVARIANT};
use windows::Win32::UI::Shell::PropertiesSystem::IPropertyStore;

#[windows_core::interface("8b557adc-555e-47a0-b223-43477e481dad")]
unsafe trait IMMDeviceEnumeratorX: IMMDeviceEnumerator {
    fn GetHdAudioChannelCounts(&self, hdmi: *mut u32, spdif: *mut u32) -> HRESULT;
}

#[windows_core::implement(IMMDeviceEnumeratorX)]
struct Enumerator(IMMDeviceEnumerator);

impl IMMDeviceEnumerator_Impl for Enumerator_Impl {
    fn EnumAudioEndpoints(&self, flow: EDataFlow, mask: DEVICE_STATE) -> Result<IMMDeviceCollection> {
        unsafe { self.0.EnumAudioEndpoints(flow, mask) }
    }
    fn GetDefaultAudioEndpoint(&self, flow: EDataFlow, role: ERole) -> Result<IMMDevice> {
        let endpoint = unsafe { self.0.GetDefaultAudioEndpoint(flow, role)? };
        Ok(if flow == eRender { Output(endpoint).into() } else { endpoint })
    }
    fn GetDevice(&self, id: &PCWSTR) -> Result<IMMDevice> {
        unsafe { self.0.GetDevice(*id) }
    }
    fn RegisterEndpointNotificationCallback(&self, client: Ref<IMMNotificationClient>) -> Result<()> {
        unsafe { self.0.RegisterEndpointNotificationCallback(client.ok()?) }
    }
    fn UnregisterEndpointNotificationCallback(&self, client: Ref<IMMNotificationClient>) -> Result<()> {
        unsafe { self.0.UnregisterEndpointNotificationCallback(client.ok()?) }
    }
}

// Only the ERA enumerator returns this endpoint. Leave the host's COM
// objects untouched, including capture devices and other client interfaces.
#[windows_core::implement(IMMDevice)]
struct Output(IMMDevice);

impl IMMDevice_Impl for Output_Impl {
    fn Activate(&self, iid: *const GUID, context: CLSCTX, params: *const PROPVARIANT,
        out: *mut *mut c_void) -> Result<()>
    {
        if iid.is_null() || out.is_null() {
            return Err(HRESULT(crate::util::E_POINTER).into());
        }
        unsafe {
            (self.0.vtable().Activate)(self.0.as_raw(), iid, context, params, out).ok()?;
            if *iid == IAudioClient2::IID && !(*out).is_null() {
                let client = IAudioClient2::from_raw(*out);
                *out = super::render::direct_client(client).into_raw();
            }
        }
        Ok(())
    }

    fn OpenPropertyStore(&self, access: STGM) -> Result<IPropertyStore> {
        unsafe { self.0.OpenPropertyStore(access) }
    }
    fn GetId(&self) -> Result<PWSTR> { unsafe { self.0.GetId() } }
    fn GetState(&self) -> Result<DEVICE_STATE> { unsafe { self.0.GetState() } }
}

impl IMMDeviceEnumeratorX_Impl for Enumerator_Impl {
    unsafe fn GetHdAudioChannelCounts(&self, hdmi: *mut u32, spdif: *mut u32) -> HRESULT {
        if hdmi.is_null() || spdif.is_null() {
            return HRESULT(crate::util::E_POINTER);
        }
        // Expose the PC's default mix as the primary output and no second
        // digital endpoint. Avoid reporting a fixed surround layout.
        *hdmi = 0;
        *spdif = 0;
        let result = (|| -> Result<()> {
            let device = self.0.GetDefaultAudioEndpoint(eRender, eConsole)?;
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
            let mix = client.GetMixFormat()?;
            if mix.is_null() {
                return Err(HRESULT(crate::util::E_FAIL).into());
            }
            *hdmi = (*mix).nChannels as u32;
            CoTaskMemFree(Some(mix.cast()));
            crate::xlog_info!("WASAPI: ERA default render mix has {} channels", *hdmi);
            Ok(())
        })();
        result.into()
    }
}

fn matches_era(era: bool, class: GUID, iid: GUID) -> bool {
    era && class == MMDeviceEnumerator && iid == IMMDeviceEnumeratorX::IID
}

pub(crate) unsafe extern "system" fn create(
    class: *const GUID, outer: *mut c_void, context: u32, iid: *const GUID, out: *mut *mut c_void,
) -> HRESULT {
    #[link(name = "ole32")]
    extern "system" {
        fn CoCreateInstance(class: *const GUID, outer: *mut c_void, context: u32,
            iid: *const GUID, out: *mut *mut c_void) -> HRESULT;
    }
    if class.is_null() || iid.is_null() || out.is_null() {
        return HRESULT(crate::util::E_POINTER);
    }
    if !outer.is_null() || !matches_era(super::super::era_winrt::is_era_mode(), *class, *iid) {
        return CoCreateInstance(class, outer, context, iid, out);
    }
    *out = std::ptr::null_mut();
    let mut raw = std::ptr::null_mut();
    let hr = CoCreateInstance(class, outer, context, &IMMDeviceEnumerator::IID, &mut raw);
    if hr.is_ok() {
        let proxy: IMMDeviceEnumeratorX = Enumerator(IMMDeviceEnumerator::from_raw(raw)).into();
        *out = proxy.into_raw();
    }
    hr
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;

    #[test]
    fn era_audio_extension_only_matches_its_class_and_interface() {
        assert!(matches_era(true, MMDeviceEnumerator, IMMDeviceEnumeratorX::IID));
        assert!(!matches_era(false, MMDeviceEnumerator, IMMDeviceEnumeratorX::IID));
        assert!(!matches_era(true, GUID::zeroed(), IMMDeviceEnumeratorX::IID));
        assert!(!matches_era(true, MMDeviceEnumerator, IMMDeviceEnumerator::IID));
    }
}

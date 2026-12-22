#![cfg(feature = "t-core-host")]
use super::*;
use crate::util::S_OK;

#[test]
fn era_surround_retry_preserves_float_frames_and_event_delivery() {
    use windows::Win32::Media::Audio::WAVEFORMATEX;
    let f = WAVEFORMATEX {
        wFormatTag: 3, nChannels: 8, nSamplesPerSec: 48_000, nAvgBytesPerSec: 1_536_000,
        nBlockAlign: 32, wBitsPerSample: 32, cbSize: 0,
    };
    let format = std::ptr::addr_of!(f).cast();
    for hr in [0x8889_0008u32 as i32, E_INVALIDARG] {
        let (flags, ext) = unsafe { era_surround_retry(true, hr, 0, 0x40000, format) }.unwrap();
        assert_eq!(flags, 0x8804_0000);
        let out = ext.Format;
        assert_eq!((out.wFormatTag, out.nChannels, out.nSamplesPerSec, out.nAvgBytesPerSec),
            (0xfffe, 8, 48_000, 1_536_000));
        assert_eq!((out.nBlockAlign, out.wBitsPerSample, out.cbSize, ext.dwChannelMask), (32, 32, 22, 0x63f));
        let valid = unsafe { ext.Samples.wValidBitsPerSample };
        let subformat = ext.SubFormat;
        assert_eq!(valid, 32);
        assert_eq!(subformat, windows::core::GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71));
    }
    unsafe {
        assert!(era_surround_retry(false, E_INVALIDARG, 0, 0x40000, format).is_none());
        assert!(era_surround_retry(true, S_OK, 0, 0x40000, format).is_none());
        assert!(era_surround_retry(true, E_INVALIDARG, 1, 0x40000, format).is_none());
        assert!(era_surround_retry(true, E_INVALIDARG, 0, 0x60000, format).is_none());
        assert!(era_surround_retry(true, E_INVALIDARG, 0, 0x40000, std::ptr::null()).is_none());
        let stereo = WAVEFORMATEX { nChannels: 2, nBlockAlign: 8, nAvgBytesPerSec: 384_000, ..f };
        assert!(era_surround_retry(true, E_INVALIDARG, 0, 0x40000, std::ptr::addr_of!(stereo).cast()).is_none());
    }
}

#[test]
fn console_feeder_affinity_and_async_activation_are_routed() {
    let registry = crate::hle::build(&crate::config::Config::default());
    let module = registry.hle_for("mmdevapi.dll").expect("console audio imports");
    let set: extern "system" fn(usize) -> usize = set_wasapi_thread_affinity_mask;
    assert_eq!(module.exports.get("SetWasapiThreadAffinityMask"), Some(&(set as usize)));
    assert_ne!(set(1 << 4), 0);
    assert_eq!(module.exports.get("ActivateAudioInterfaceAsync"), Some(&(render::activate as usize)));
    assert_eq!(module.fallback, &["mmdevapi.dll"]);
}

#[repr(C)]
struct Client {
    vtable: *mut usize,
    calls: Vec<u32>,
    accepts_extra: bool,
    error: HRESULT,
}

unsafe extern "system" fn system_initialize(
    this: *mut c_void, mode: u32, flags: u32, duration: i64, period: i64,
    format: *const c_void, session: *const c_void,
) -> HRESULT {
    assert_eq!((mode, duration, period, format as usize, session as usize), (0, 300000, 100000, 0x1230, 0x4560));
    let client = &mut *(this as *mut Client);
    client.calls.push(flags);
    if client.error != S_OK {
        client.error
    } else if flags & 0x0200_0000 != 0 || (!client.accepts_extra && flags & CONSOLE_STREAM_FLAG != 0) {
        E_INVALIDARG
    } else {
        S_OK
    }
}

unsafe fn invoke(client: &mut Client, flags: u32) -> HRESULT {
    let call: Initialize = std::mem::transmute(*client.vtable.add(INITIALIZE));
    call(client as *mut Client as *mut c_void, 0, flags, 300000, 100000, 0x1230 as _, 0x4560 as _)
}

#[test]
fn rejected_console_initialize_retries_real_client_without_losing_flags_or_errors() {
    unsafe {
        // Keep the test vtable alive because the hook registry retains its address.
        let vtable = Box::leak(Box::new([0, 0, 0, system_initialize as usize])).as_mut_ptr();
        let mut client = Client { vtable, calls: Vec::new(), accepts_extra: false, error: S_OK };
        let flags = CONSOLE_STREAM_FLAG | 0x40000;
        assert_eq!(invoke(&mut client, flags), E_INVALIDARG);
        client.calls.clear();
        assert!(patch_client(&mut client as *mut Client as *mut c_void));
        assert_eq!(invoke(&mut client, flags), S_OK);
        assert_eq!(client.calls, [flags, 0x40000]);

        client.calls.clear();
        client.accepts_extra = true;
        assert_eq!(invoke(&mut client, flags), S_OK);
        assert_eq!(client.calls, [flags], "a host accepting the flag is unchanged");

        client.calls.clear();
        client.error = 0x8889_0008u32 as i32;
        assert_eq!(invoke(&mut client, flags), client.error);
        assert_eq!(client.calls, [flags], "format and device failures are not retried");

        client.calls.clear();
        client.error = S_OK;
        assert_eq!(invoke(&mut client, 0x0204_0000), E_INVALIDARG);
        assert_eq!(client.calls, [0x0204_0000], "other unknown flags remain rejected");
    }
}

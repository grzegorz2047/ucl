//! ERA's game mix is 7.1 even on a stereo endpoint. Keep native activation,
//! event delivery, buffering and playback. Only adapt the render interface
//! returned to the guest, leaving capture and the host's audio clients alone.
#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use windows::core::{GUID, HRESULT, IUnknown, Interface, OutRef, PCWSTR, Ref, Result};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Media::Audio::*;

const FLOAT_PCM: GUID = GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);
const SURROUND_7_1: u32 = 0x63f;

/// 60 ms, in units of 100 ns.
const EMULATOR_BUFFER: i64 = 600_000;

/// Microsoft's Xbox 360 emulator asks for 16 ms and keeps the buffer full. That is enough on a
/// console, which reserves processors for sound. Here its sound thread waits longer now and
/// then, and each time the stream runs dry. Other titles get what they ask for.
fn buffer_duration(emulator: bool, mode: AUDCLNT_SHAREMODE, asked: i64) -> i64 {
    if emulator && mode == AUDCLNT_SHAREMODE_SHARED { asked.max(EMULATOR_BUFFER) } else { asked }
}

/// Three quarters of the 5.33 ms that one of the emulator's packets (256 frames) plays for.
const PACKET_STEP: Duration = Duration::from_millis(4);

/// Spreads out the packets the emulator hands over. The guest keeps four of them in a ring, and
/// the console's sound hardware takes one every 5.33 ms. After a late wake-up the emulator takes
/// all four at once to fill the buffer up; the guest has made no new one by then, and the four
/// old ones play a second time. The step is shorter than a packet, so a late stream still
/// catches up, at a rate the guest can follow.
#[derive(Default)]
struct Pace {
    next: Duration,
}

impl Pace {
    fn ready(&self, now: Duration) -> bool { now >= self.next }

    /// Up to one step of delay is made up for at once.
    fn taken(&mut self, now: Duration) {
        self.next = if now > self.next + PACKET_STEP { now } else { self.next } + PACKET_STEP;
    }
}

/// The emulator's render client. A packet that comes too early gets the answer of a full buffer,
/// after which the emulator waits 1 ms and asks again.
#[windows::core::implement(IAudioRenderClient)]
struct Paced {
    client: IAudioRenderClient,
    start: Instant,
    pace: Mutex<Pace>,
}

impl IAudioRenderClient_Impl for Paced_Impl {
    fn GetBuffer(&self, frames: u32) -> Result<*mut u8> {
        let mut pace = self.pace.lock().unwrap();
        let now = self.start.elapsed();
        if !pace.ready(now) { return Err(AUDCLNT_E_BUFFER_TOO_LARGE.into()); }
        let data = unsafe { self.client.GetBuffer(frames) }?;
        pace.taken(now);
        Ok(data)
    }
    fn ReleaseBuffer(&self, frames: u32, flags: u32) -> Result<()> {
        unsafe { self.client.ReleaseBuffer(frames, flags) }
    }
}

fn render_path(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with("{e6327cad-dcec-4949-ae8a-991e976a79d2}")
        || path.starts_with("{0.0.0.00000000}.")
}

pub(super) unsafe extern "system" fn activate(
    path: PCWSTR, iid: *const GUID, params: *const c_void, callback: *mut c_void, out: *mut *mut c_void,
) -> HRESULT {
    #[link(name = "mmdevapi")]
    extern "system" {
        fn ActivateAudioInterfaceAsync(path: PCWSTR, iid: *const GUID, params: *const c_void,
            callback: *mut c_void, out: *mut *mut c_void) -> HRESULT;
    }

    if !super::super::era_winrt::is_era_mode() || iid.is_null() || *iid != IAudioClient2::IID
        || path.is_null() || callback.is_null() || out.is_null()
        || !render_path(&path.to_string().unwrap_or_default())
    {
        return ActivateAudioInterfaceAsync(path, iid, params, callback, out);
    }
    let handler = IActivateAudioInterfaceCompletionHandler::from_raw_borrowed(&callback).unwrap();
    let completion: IActivateAudioInterfaceCompletionHandler = Completion { handler: handler.clone() }.into();
    let hr = ActivateAudioInterfaceAsync(path, iid, params, completion.as_raw(), out);
    if hr.is_ok() && !(*out).is_null() {
        let native = IActivateAudioInterfaceAsyncOperation::from_raw(*out);
        *out = operation(native).into_raw();
    }
    hr
}

// The result may be requested through the callback or the returned operation.
#[windows::core::implement(IActivateAudioInterfaceCompletionHandler)]
struct Completion {
    handler: IActivateAudioInterfaceCompletionHandler,
}

impl IActivateAudioInterfaceCompletionHandler_Impl for Completion_Impl {
    fn ActivateCompleted(&self, native: Ref<IActivateAudioInterfaceAsyncOperation>) -> Result<()> {
        let op = operation(native.ok()?.clone());
        unsafe { self.handler.ActivateCompleted(&op) }
    }
}

fn operation(native: IActivateAudioInterfaceAsyncOperation) -> IActivateAudioInterfaceAsyncOperation {
    Operation { native }.into()
}

#[windows::core::implement(IActivateAudioInterfaceAsyncOperation)]
struct Operation {
    native: IActivateAudioInterfaceAsyncOperation,
}

impl IActivateAudioInterfaceAsyncOperation_Impl for Operation_Impl {
    fn GetActivateResult(&self, status: *mut HRESULT, out: OutRef<IUnknown>) -> Result<()> {
        let mut object = None;
        unsafe { self.native.GetActivateResult(status, &mut object)?; }
        if let Some(client) = object.as_ref().and_then(|o| o.cast::<IAudioClient2>().ok()) {
            let client: IAudioClientEra = Render { client, convert: AtomicBool::new(false), direct: None }.into();
            return out.write(Some(client.into()));
        }
        out.write(object)
    }
}

// ERA uses the desktop IAudioClient2 IID but appends volume controls after
// the last desktop method. Never dispatch those slots into a native vtable.
#[windows_core::interface("726778cd-f60a-4eda-82de-e47610cd78aa")]
unsafe trait IAudioClientEra: IAudioClient2 {
    fn Reserved18(&self) -> HRESULT;
    fn RegisterXboxVolumeNotificationCallback(&self, callback: *mut c_void) -> HRESULT;
    fn UnregisterXboxVolumeNotificationCallback(&self, callback: *mut c_void) -> HRESULT;
}

#[derive(Default)]
struct Direct {
    event: Mutex<Option<windows::core::Owned<HANDLE>>>,
    volume: Mutex<Option<IUnknown>>,
}

pub(super) fn direct_client(client: IAudioClient2) -> IUnknown {
    let proxy: IAudioClientEra = Render {
        client, convert: AtomicBool::new(false), direct: Some(Direct::default()),
    }.into();
    proxy.into()
}

#[windows::core::implement(IAudioClientEra)]
struct Render {
    client: IAudioClient2,
    convert: AtomicBool,
    direct: Option<Direct>,
}

impl Render {
    /// Whether the title is Microsoft's Xbox 360 emulator.
    fn emulator(&self) -> bool { self.direct.is_some() && super::super::acphal::has_own_kicks() }
}

impl IAudioClientEra_Impl for Render_Impl {
    unsafe fn Reserved18(&self) -> HRESULT { HRESULT(crate::util::E_NOTIMPL) }

    unsafe fn RegisterXboxVolumeNotificationCallback(&self, callback: *mut c_void) -> HRESULT {
        let Some(direct) = &self.direct else { return HRESULT(crate::util::E_NOTIMPL) };
        let Some(callback) = IUnknown::from_raw_borrowed(&callback) else { return HRESULT(crate::util::E_POINTER) };
        // Keep the registration alive. The desktop has no console media
        // focus transitions to report. Release the old sink outside the lock.
        let next = callback.clone();
        let old = direct.volume.lock().unwrap().replace(next);
        drop(old);
        HRESULT(0)
    }

    unsafe fn UnregisterXboxVolumeNotificationCallback(&self, callback: *mut c_void) -> HRESULT {
        let Some(direct) = &self.direct else { return HRESULT(crate::util::E_NOTIMPL) };
        let mut slot = direct.volume.lock().unwrap();
        if slot.as_ref().is_some_and(|sink| sink.as_raw() == callback) {
            let old = slot.take();
            drop(slot);
            drop(old);
        }
        HRESULT(0)
    }
}

// GetMixFormat returns a caller-owned allocation. Only edit a complete,
// extensible float descriptor. Never enlarge the allocation.
unsafe fn console_mix(format: *mut WAVEFORMATEX) -> bool {
    if format.is_null() { return false; }
    let f = format.read_unaligned();
    let channels = f.nChannels;
    if f.wFormatTag != 0xfffe || f.cbSize < 22 || f.wBitsPerSample != 32 || !(1..8).contains(&channels) {
        return false;
    }
    let ext = format.cast::<WAVEFORMATEXTENSIBLE>();
    let mut w = ext.read_unaligned();
    let subformat = w.SubFormat;
    if subformat != FLOAT_PCM { return false; }
    let Some(rate) = f.nSamplesPerSec.checked_mul(32) else { return false; };
    w.Format.nChannels = 8;
    w.Format.nBlockAlign = 32;
    w.Format.nAvgBytesPerSec = rate;
    w.dwChannelMask = SURROUND_7_1;
    ext.write_unaligned(w);
    true
}

impl IAudioClient_Impl for Render_Impl {
    fn GetMixFormat(&self) -> Result<*mut WAVEFORMATEX> {
        unsafe {
            let format = self.client.GetMixFormat()?;
            if console_mix(format) {
                self.convert.store(true, Ordering::Relaxed);
            }
            Ok(format)
        }
    }

    fn Initialize(&self, mode: AUDCLNT_SHAREMODE, mut flags: u32, duration: i64, period: i64,
        format: *const WAVEFORMATEX, session: *const GUID) -> Result<()>
    {
        unsafe {
            let convert = self.convert.load(Ordering::Relaxed) && mode == AUDCLNT_SHAREMODE_SHARED
                && !format.is_null() && (*format).nChannels == 8;
            if convert {
                flags |= AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            }
            let asked = duration;
            let duration = buffer_duration(self.emulator(), mode, asked);
            if duration != asked {
                crate::xlog_info!("WASAPI: sound buffer of {} ms instead of {} ms", duration / 10_000, asked / 10_000);
            }
            let result = self.client.Initialize(mode, flags, duration, period, format, Some(session));
            if let Err(e) = &result {
                if let Some((flags, ext)) = super::era_surround_retry(self.direct.is_some(),
                    e.code().0, mode.0 as u32, flags, format.cast())
                {
                    let retry = self.client.Initialize(mode, flags, duration, period,
                        std::ptr::addr_of!(ext.Format), Some(session));
                    crate::xlog_info!("WASAPI: ERA shared 7.1 render conversion: {retry:?}");
                    return retry;
                }
            }
            if convert && result.is_ok() {
                crate::xlog_info!("WASAPI: enabled shared 7.1 render conversion");
            }
            result
        }
    }

    fn GetBufferSize(&self) -> Result<u32> { unsafe { self.client.GetBufferSize() } }
    fn GetStreamLatency(&self) -> Result<i64> { unsafe { self.client.GetStreamLatency() } }
    fn GetCurrentPadding(&self) -> Result<u32> { unsafe { self.client.GetCurrentPadding() } }
    fn IsFormatSupported(&self, mode: AUDCLNT_SHAREMODE, f: *const WAVEFORMATEX, closest: *mut *mut WAVEFORMATEX) -> HRESULT {
        unsafe { self.client.IsFormatSupported(mode, f, Some(closest)) }
    }
    fn GetDevicePeriod(&self, default: *mut i64, minimum: *mut i64) -> Result<()> {
        unsafe { self.client.GetDevicePeriod(Some(default), Some(minimum)) }
    }
    fn Start(&self) -> Result<()> {
        unsafe {
            let result = self.client.Start();
            let Some(direct) = &self.direct else { return result };
            if result.as_ref().is_err_and(|e| e.code() == AUDCLNT_E_EVENTHANDLE_NOT_SET) {
                // Polling clients can request event delivery without supplying
                // a handle. Keep a private event alive until the client closes.
                let event = windows::core::Owned::new(
                    windows::Win32::System::Threading::CreateEventW(None, false, false, None)?);
                self.client.SetEventHandle(*event)?;
                *direct.event.lock().unwrap() = Some(event);
                let retry = self.client.Start();
                crate::xlog_info!("WASAPI: ERA stream start with private event: {retry:?}");
                return retry;
            }
            result
        }
    }
    fn Stop(&self) -> Result<()> { unsafe { self.client.Stop() } }
    fn Reset(&self) -> Result<()> { unsafe { self.client.Reset() } }
    fn SetEventHandle(&self, handle: HANDLE) -> Result<()> { unsafe { self.client.SetEventHandle(handle) } }
    fn GetService(&self, iid: *const GUID, out: *mut *mut c_void) -> Result<()> {
        unsafe {
            if self.emulator() && !iid.is_null() && !out.is_null() && *iid == IAudioRenderClient::IID {
                let client: IAudioRenderClient = self.client.GetService()?;
                let paced: IAudioRenderClient = Paced { client, start: Instant::now(), pace: Mutex::default() }.into();
                *out = paced.into_raw();
                return Ok(());
            }
            (self.client.vtable().base__.GetService)(self.client.as_raw(), iid, out).ok()
        }
    }
}

impl IAudioClient2_Impl for Render_Impl {
    fn IsOffloadCapable(&self, category: AUDIO_STREAM_CATEGORY) -> Result<windows::core::BOOL> {
        unsafe { self.client.IsOffloadCapable(category) }
    }
    fn SetClientProperties(&self, p: *const AudioClientProperties) -> Result<()> {
        unsafe { self.client.SetClientProperties(p) }
    }
    fn GetBufferSizeLimits(&self, f: *const WAVEFORMATEX, event: windows::core::BOOL, min: *mut i64, max: *mut i64) -> Result<()> {
        // The direct ERA ABI reuses slot 17 for ExcludeFromGameDVRCapture
        // with no arguments. Do not pass absent parameters to WASAPI.
        if self.direct.is_some() {
            return Err(HRESULT(crate::util::E_NOTIMPL).into());
        }
        unsafe { self.client.GetBufferSizeLimits(f, event.as_bool(), min, max) }
    }
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;

    #[test]
    fn era_volume_slot_follows_the_desktop_client_and_one_reserved_entry() {
        assert_eq!(IAudioClientEra::IID, IAudioClient2::IID);
        assert_eq!(std::mem::size_of::<IAudioClient2_Vtbl>(), 18 * std::mem::size_of::<usize>());
        assert_eq!(std::mem::size_of::<IAudioClientEra_Vtbl>(), 21 * std::mem::size_of::<usize>());
    }

    #[test]
    fn only_the_emulators_shared_streams_get_the_longer_buffer() {
        assert_eq!(buffer_duration(true, AUDCLNT_SHAREMODE_SHARED, 160_000), 600_000);
        assert_eq!(buffer_duration(true, AUDCLNT_SHAREMODE_SHARED, 1_000_000), 1_000_000);
        assert_eq!(buffer_duration(true, AUDCLNT_SHAREMODE_EXCLUSIVE, 160_000), 160_000);
        assert_eq!(buffer_duration(false, AUDCLNT_SHAREMODE_SHARED, 160_000), 160_000);
    }

    /// Asks for room every 0.25 ms from `from` to `to` and returns when a packet was taken.
    fn packets(pace: &mut Pace, from: u64, to: u64) -> Vec<Duration> {
        (from * 4..to * 4).map(|t| Duration::from_micros(t * 250)).filter(|&now| {
            let ready = pace.ready(now);
            if ready { pace.taken(now); }
            ready
        }).collect()
    }

    #[test]
    fn a_late_emulator_catches_up_without_taking_the_guests_whole_ring_at_once() {
        let mut pace = Pace::default();
        assert!(pace.ready(Duration::ZERO), "the first packet waits for nothing");
        packets(&mut pace, 0, 100);
        // 25 ms without a wake-up: almost five packets are owed.
        let late = packets(&mut pace, 125, 225);
        assert_eq!(late[0], Duration::from_millis(125));
        assert!(late[1] - late[0] >= Duration::from_millis(4), "the second packet came at once");
        for w in late.windows(3) {
            assert!(w[2] - w[0] >= Duration::from_millis(4), "three packets at once: {w:?}");
        }
        // 100 ms play 18.75 packets; with the owed ones 23.4.
        assert!(late.len() >= 24, "{} packets do not make up for the delay", late.len());
    }

    #[test]
    fn packets_at_the_playing_rate_are_never_held_back() {
        let mut pace = Pace::default();
        for i in 0..1000u64 {
            let now = Duration::from_nanos(i * 5_333_333);
            assert!(pace.ready(now), "packet {i}");
            pace.taken(now);
        }
    }

    #[test]
    fn only_render_device_paths_match() {
        assert!(render_path(r"\\?\SWD#MMDEVAPI#{E6327CAD-DCEC-4949-AE8A-991E976A79D2}"));
        assert!(render_path("{0.0.0.00000000}.{device}"));
        assert!(!render_path("{0.0.1.00000000}.{device}"));
        assert!(!render_path("{2eef81be-33fa-4800-9670-1cd474972c3f}"));
    }

    #[test]
    fn mix_expands_stereo_float_once_without_changing_the_rate() {
        let mut mix = WAVEFORMATEXTENSIBLE::default();
        mix.Format = WAVEFORMATEX {
            wFormatTag: 0xfffe, nChannels: 2, nSamplesPerSec: 48000, nAvgBytesPerSec: 384000,
            nBlockAlign: 8, wBitsPerSample: 32, cbSize: 22,
        };
        mix.SubFormat = FLOAT_PCM;
        mix.dwChannelMask = 3;
        let format = std::ptr::addr_of_mut!(mix.Format);
        unsafe {
            assert!(console_mix(format));
            assert!(!console_mix(format));
        }
        let f = mix.Format;
        assert_eq!((f.nChannels, f.nBlockAlign, f.nSamplesPerSec, f.nAvgBytesPerSec, mix.dwChannelMask),
            (8, 32, 48000, 1536000, SURROUND_7_1));
    }

    #[test]
    fn mix_leaves_short_and_non_float_formats_alone() {
        let mut f = WAVEFORMATEX { wFormatTag: 0xfffe, nChannels: 2, wBitsPerSample: 32, ..Default::default() };
        assert!(!unsafe { console_mix(&mut f) });
        let mut mix = WAVEFORMATEXTENSIBLE::default();
        f.cbSize = 22;
        mix.Format = f;
        assert!(!unsafe { console_mix(std::ptr::addr_of_mut!(mix.Format)) });
        assert_eq!((mix.Format.nChannels, mix.Format.nBlockAlign), (2, 0));
    }
}

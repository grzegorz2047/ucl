//! PlayStation controllers (DualShock 4, DualSense) as the title's gamepad. Windows gives them to
//! XInput only through extra software (Steam Input, DS4Windows), so without it a player with
//! one had no gamepad. They are read here as HID devices: a thread reads the first one found
//! (input report 0x01; a DualShock 4 over Bluetooth sends the same first bytes as over USB) and
//! `gameinput::poll` uses it when no XInput controller answers. Rumble and the light bar are
//! not driven.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use windows_sys::core::GUID;

use super::gameinput::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Layout {
    DualShock4,
    /// over USB (its Bluetooth reports are laid out differently and are not read)
    DualSense,
}

/// Sony's controllers by USB product id (vendor 054C)
const PADS: [(&str, Layout, &str); 5] = [
    ("05c4", Layout::DualShock4, "DualShock 4"),
    ("09cc", Layout::DualShock4, "DualShock 4"),
    ("0ba0", Layout::DualShock4, "DualShock 4 USB wireless adaptor"),
    ("0ce6", Layout::DualSense, "DualSense"),
    ("0df2", Layout::DualSense, "DualSense Edge"),
];

/// the pad's state now; None while no PlayStation controller is read
static STATE: Mutex<Option<GamepadState>> = Mutex::new(None);

/// A PlayStation controller's state, when one is connected (the reading thread starts on the
/// first call).
pub fn pad() -> Option<GamepadState> {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if !STARTED.swap(true, Ordering::Relaxed) && std::env::var("UCL_PLAYSTATION_PAD").map_or(true, |v| v.trim() != "0") {
        if let Err(e) = std::thread::Builder::new().name("ucl playstation pad".into()).spawn(reader) {
            crate::xlog_warn!("GameInput: no thread for PlayStation controllers: {e}");
        }
    }
    *STATE.lock().unwrap()
}

/// Looks for a controller every second; reads one until it is gone.
fn reader() {
    loop {
        if let Some((path, layout, name)) = find() {
            read_until_gone(&path, layout, name);
            *STATE.lock().unwrap() = None;
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}

#[link(name = "cfgmgr32")]
extern "system" {
    fn CM_Get_Device_Interface_List_SizeW(len: *mut u32, guid: *const GUID, device: *const u16, flags: u32) -> u32;
    fn CM_Get_Device_Interface_ListW(guid: *const GUID, device: *const u16, buf: *mut u16, len: u32, flags: u32) -> u32;
}

/// GUID_DEVINTERFACE_HID
const HID: GUID = GUID::from_u128(0x4d1e55b2_f16f_11cf_88cb_001111000030);

/// The first present HID interface of a PlayStation controller: (path, layout, name).
fn find() -> Option<(Vec<u16>, Layout, &'static str)> {
    let mut len = 0u32;
    // (CM_GET_DEVICE_INTERFACE_LIST_PRESENT = 0)
    if unsafe { CM_Get_Device_Interface_List_SizeW(&mut len, &HID, std::ptr::null(), 0) } != 0 || len < 2 {
        return None;
    }
    let mut buf = vec![0u16; len as usize];
    if unsafe { CM_Get_Device_Interface_ListW(&HID, std::ptr::null(), buf.as_mut_ptr(), len, 0) } != 0 {
        return None;
    }
    buf.split(|&c| c == 0).filter(|p| !p.is_empty()).find_map(|p| {
        let (layout, name) = known(&String::from_utf16_lossy(p))?;
        Some((p.iter().copied().chain([0]).collect(), layout, name))
    })
}

/// The controller a HID interface path names, if it is one read here.
pub(crate) fn known(path: &str) -> Option<(Layout, &'static str)> {
    let p = path.to_ascii_lowercase();
    // (USB: vid_054c&pid_xxxx; Bluetooth: vid&0002054c_pid&xxxx)
    if !p.contains("vid_054c") && !p.contains("vid&0002054c") {
        return None;
    }
    // Bluetooth HID (service 1124): a DualSense's reports there are not the USB ones
    let bluetooth = p.contains("00001124-0000-1000-8000-00805f9b34fb");
    PADS.iter()
        .find(|(pid, layout, _)| (p.contains(&format!("pid_{pid}")) || p.contains(&format!("pid&{pid}"))) && !(bluetooth && *layout == Layout::DualSense))
        .map(|&(_, layout, name)| (layout, name))
}

fn read_until_gone(path: &[u16], layout: Layout, name: &str) {
    use windows_sys::Win32::Foundation::{CloseHandle, GENERIC_READ, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{CreateFileW, ReadFile, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING};
    let h = unsafe { CreateFileW(path.as_ptr(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut()) };
    if h == INVALID_HANDLE_VALUE {
        static ONCE: AtomicBool = AtomicBool::new(false);
        if !ONCE.swap(true, Ordering::Relaxed) {
            crate::xlog_warn!("GameInput: the {name} could not be opened ({}) – it is not the title's gamepad", std::io::Error::last_os_error());
        }
        return;
    }
    crate::xlog_info!("GameInput: a {name} is read as the title's gamepad when no XInput controller answers");
    let mut buf = [0u8; 128];
    let mut odd = false;
    loop {
        let mut n = 0u32;
        if unsafe { ReadFile(h, buf.as_mut_ptr(), buf.len() as u32, &mut n, std::ptr::null_mut()) } == 0 {
            break;
        }
        match parse(layout, &buf[..n as usize]) {
            Some(s) => *STATE.lock().unwrap() = Some(s),
            None if !odd => {
                odd = true;
                crate::xlog_info!("GameInput: the {name} sent a report this does not read (id {:#x}, {n} bytes)", buf[0]);
            }
            None => {}
        }
    }
    unsafe { CloseHandle(h as *mut c_void) };
    crate::xlog_info!("GameInput: the {name} was disconnected");
}

/// Input report 0x01 as a GameInput gamepad state (HID sticks: 0 left / up, 128 centre).
pub(crate) fn parse(layout: Layout, r: &[u8]) -> Option<GamepadState> {
    // (face buttons and hat, the byte after it, left trigger, right trigger)
    let (b, l2, r2) = match layout {
        Layout::DualShock4 if r.len() >= 10 => (5, 8, 9),
        Layout::DualSense if r.len() >= 11 => (8, 5, 6),
        _ => return None,
    };
    if r[0] != 0x01 {
        return None;
    }
    const HAT: [u32; 8] = [DPAD_UP, DPAD_UP | DPAD_RIGHT, DPAD_RIGHT, DPAD_DOWN | DPAD_RIGHT, DPAD_DOWN, DPAD_DOWN | DPAD_LEFT, DPAD_LEFT, DPAD_UP | DPAD_LEFT];
    const BITS: [(usize, u8, u32); 10] = [
        (0, 0x10, X),  // square
        (0, 0x20, A),  // cross
        (0, 0x40, B),  // circle
        (0, 0x80, Y),  // triangle
        (1, 0x01, LEFT_SHOULDER),
        (1, 0x02, RIGHT_SHOULDER),
        (1, 0x10, VIEW), // share / create
        (1, 0x20, MENU), // options
        (1, 0x40, LEFT_STICK),
        (1, 0x80, RIGHT_STICK),
    ];
    let hat = HAT.get((r[b] & 0xF) as usize).copied().unwrap_or(0);
    let buttons = BITS.iter().filter(|&&(k, m, _)| r[b + k] & m != 0).fold(hat, |s, &(_, _, g)| s | g);
    let x = |v: u8| ((v as f32 - 128.0) / 127.0).clamp(-1.0, 1.0);
    let y = |v: u8| ((128.0 - v as f32) / 127.0).clamp(-1.0, 1.0);
    Some(GamepadState {
        buttons,
        left_trigger: r[l2] as f32 / 255.0,
        right_trigger: r[r2] as f32 / 255.0,
        left_x: x(r[1]),
        left_y: y(r[2]),
        right_x: x(r[3]),
        right_y: y(r[4]),
    })
}

#[cfg(test)]
mod tests;

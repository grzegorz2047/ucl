#![cfg(feature = "t-core-host")]
use super::*;

/// A DualShock 4 report and a DualSense USB report with the same input give the same
/// gamepad state; idle sticks are centred and no button is pressed.
#[test]
fn playstation_reports_read_as_a_gamepad() {
    // idle DualShock 4 (USB, 64 bytes): sticks 128, hat 8 = none
    let mut ds4 = [0u8; 64];
    ds4[..10].copy_from_slice(&[0x01, 128, 128, 128, 128, 0x08, 0, 0, 0, 0]);
    let idle = parse(Layout::DualShock4, &ds4).unwrap();
    assert_eq!(idle.buttons, 0);
    assert_eq!((idle.left_x, idle.left_y, idle.right_x, idle.right_y), (0.0, 0.0, 0.0, 0.0));
    // cross + circle, hat down-left, L1 + options + R3, left stick full left and up,
    // right stick full right and down, L2 full, R2 half
    ds4[..10].copy_from_slice(&[0x01, 0, 0, 255, 255, 0x60 | 5, 0x01 | 0x20 | 0x80, 0, 255, 128]);
    let s = parse(Layout::DualShock4, &ds4).unwrap();
    assert_eq!(s.buttons, A | B | DPAD_DOWN | DPAD_LEFT | LEFT_SHOULDER | MENU | RIGHT_STICK);
    assert_eq!((s.left_x, s.left_y, s.right_x, s.right_y), (-1.0, 1.0, 1.0, -1.0));
    assert_eq!(s.left_trigger, 1.0);
    assert!((s.right_trigger - 0.502).abs() < 0.001);
    // the same on a DualSense over USB: triggers at 5 and 6, buttons from 8
    let mut ds = [0u8; 64];
    ds[..11].copy_from_slice(&[0x01, 0, 0, 255, 255, 255, 128, 0, 0x60 | 5, 0x01 | 0x20 | 0x80, 0]);
    assert_eq!(parse(Layout::DualSense, &ds), Some(s));
    // other reports and short ones are not read
    assert_eq!(parse(Layout::DualShock4, &[0x11; 64]), None);
    assert_eq!(parse(Layout::DualShock4, &[0x01; 9]), None);
}

#[test]
fn playstation_controllers_are_known_by_their_hid_path() {
    let usb = r"\\?\hid#vid_054c&pid_05c4#6&75b5218&4&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    assert_eq!(known(usb), Some((Layout::DualShock4, "DualShock 4")));
    assert_eq!(known(&usb.to_uppercase()), Some((Layout::DualShock4, "DualShock 4")));
    assert_eq!(known(r"\\?\hid#vid_054c&pid_0ce6#7&1#{4d1e55b2-f16f-11cf-88cb-001111000030}"), Some((Layout::DualSense, "DualSense")));
    let bt = r"\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&";
    assert_eq!(known(&format!("{bt}09cc#9&1#{{4d1e55b2-f16f-11cf-88cb-001111000030}}")).map(|k| k.0), Some(Layout::DualShock4));
    assert_eq!(known(&format!("{bt}0ce6#9&1#{{4d1e55b2-f16f-11cf-88cb-001111000030}}")), None, "a DualSense over Bluetooth is not read");
    assert_eq!(known(r"\\?\hid#vid_045e&pid_0b13#1#{4d1e55b2-f16f-11cf-88cb-001111000030}"), None);
}

#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn bink_header_abi_offsets() {
    assert_eq!(std::mem::offset_of!(BinkHeader, width), 0x00);
    assert_eq!(std::mem::offset_of!(BinkHeader, height), 0x04);
    assert_eq!(std::mem::offset_of!(BinkHeader, frames), 0x08);
    assert_eq!(std::mem::offset_of!(BinkHeader, frame_num), 0x0C);
    assert_eq!(std::mem::offset_of!(BinkHeader, last_frame_num), 0x10);
    assert_eq!(std::mem::offset_of!(BinkHeader, frame_rate), 0x14);
    assert_eq!(std::mem::offset_of!(BinkHeader, frame_rate_div), 0x18);
    assert_eq!(std::mem::offset_of!(BinkHeader, read_error), 0x1C);
    assert_eq!(std::mem::offset_of!(BinkHeader, open_flags), 0x20);
}

#[test]
fn mode_and_dll_matching() {
    assert_eq!(parse_mode(None), Mode::Off);
    assert_eq!(parse_mode(Some("")), Mode::Off);
    assert_eq!(parse_mode(Some("0")), Mode::Off);
    assert_eq!(parse_mode(Some("off")), Mode::Off);
    assert_eq!(parse_mode(Some("false")), Mode::Off);
    assert_eq!(parse_mode(Some("1")), Mode::NonLooping);
    assert_eq!(parse_mode(Some("intro")), Mode::NonLooping);
    assert_eq!(parse_mode(Some("ALL")), Mode::All);

    assert!(is_bink_dll("bink2scarlett.dll"));
    assert!(is_bink_dll("bink2w64.dll"));
    assert!(!is_bink_dll("kernelx.dll"));
    assert!(!is_bink_dll("bink2scarlett.exe"));
}

#[test]
fn fast_advance_respects_loop_flag_and_mode() {
    let mut intro = BinkHeader {
        width: 1920,
        height: 1080,
        frames: 600,
        frame_num: 1,
        last_frame_num: 0,
        frame_rate: 30000,
        frame_rate_div: 1001,
        read_error: 0,
        open_flags: 0,
    };
    unsafe {
        assert!(!fast_advance(&mut intro, Mode::Off));
        assert_eq!((intro.frame_num, intro.last_frame_num), (1, 0));

        assert!(fast_advance(&mut intro, Mode::NonLooping));
        assert_eq!((intro.frame_num, intro.last_frame_num), (600, 600));
    }

    let mut looping = BinkHeader {
        frames: 300,
        frame_num: 1,
        last_frame_num: 0,
        open_flags: BINK_WILL_LOOP,
        ..Default::default()
    };
    unsafe {
        assert!(!fast_advance(&mut looping, Mode::NonLooping));
        assert_eq!((looping.frame_num, looping.last_frame_num), (1, 0));

        assert!(fast_advance(&mut looping, Mode::All));
        assert_eq!((looping.frame_num, looping.last_frame_num), (300, 300));
    }
}

#[test]
fn wrap_only_intercepts_known_exports_when_enabled() {
    let dummy = 0x1234_5678usize;
    assert_eq!(wrap_with_mode(Mode::Off, "BinkNextFrame", dummy), dummy);
    assert_eq!(wrap_with_mode(Mode::NonLooping, "BinkSetMemory", dummy), dummy);
    let hooked = wrap_with_mode(Mode::NonLooping, "BinkNextFrame", dummy);
    assert_eq!(hooked, BinkNextFrame_hook as usize);
    assert_eq!(REAL_NEXT_FRAME.load(Ordering::Acquire), dummy);
}

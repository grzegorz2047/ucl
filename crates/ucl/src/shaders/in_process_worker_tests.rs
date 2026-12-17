#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn spawn_unsupported_detects_win32_error_not_supported_and_unsupported_kind() {
    assert!(spawn_unsupported(&std::io::Error::from_raw_os_error(50)));
    assert!(spawn_unsupported(&std::io::Error::new(std::io::ErrorKind::Unsupported, "unsupported")));
    assert!(!spawn_unsupported(&std::io::Error::from_raw_os_error(2)));
    assert!(!spawn_unsupported(&std::io::Error::new(std::io::ErrorKind::NotFound, "missing")));
}

#[test]
fn in_process_only_flag_round_trips() {
    let prev = in_process_only();
    set_in_process_only(true);
    assert!(in_process_only());
    set_in_process_only(false);
    assert!(!in_process_only());
    set_in_process_only(prev);
}

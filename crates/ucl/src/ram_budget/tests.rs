#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn the_setting_is_a_number_of_megabytes_or_auto() {
    assert_eq!(setting_of(None, None), None);
    assert_eq!(setting_of(Some("0"), None), None);
    assert_eq!(setting_of(Some("lots"), None), None);
    assert_eq!(setting_of(Some(" 10000 "), None), Some(Setting::Fixed(10000 * MB)));
    assert_eq!(setting_of(Some("100"), None), Some(Setting::Fixed(LEAST)), "not under the least");
    assert_eq!(setting_of(Some("auto"), None), Some(Setting::Auto(6144 * MB)));
    assert_eq!(setting_of(Some("AUTO"), Some("8000")), Some(Setting::Auto(8000 * MB)));
}

#[test]
fn an_automatic_maximum_follows_the_ram_available() {
    let keep = 6144 * MB;
    // plenty available: no maximum
    assert_eq!(next_max(None, 5000 * MB, 12000 * MB, keep), None);
    // what is available comes near what is kept: the working set may grow by the difference
    assert_eq!(next_max(None, 9000 * MB, 6500 * MB, keep), Some(9356 * MB));
    // less available than kept: the working set has to shrink by what is missing, a step at most
    assert_eq!(next_max(Some(12000 * MB), 12000 * MB, 5944 * MB, keep), Some(11800 * MB));
    assert_eq!(next_max(Some(12000 * MB), 12000 * MB, 4000 * MB, keep), Some(12000 * MB - STEP));
    assert_eq!(next_max(None, 12000 * MB, 4000 * MB, keep), Some(12000 * MB - STEP));
    // RAM comes back: the maximum goes up again, a step at a time
    assert_eq!(next_max(Some(10000 * MB), 10000 * MB, 6400 * MB, keep), Some(10256 * MB));
    assert_eq!(next_max(Some(8000 * MB), 10000 * MB, 6600 * MB, keep), Some(8000 * MB + STEP));
    // and more than a step to spare again: no maximum
    assert_eq!(next_max(Some(10000 * MB), 10000 * MB, 9000 * MB, keep), None);
    assert_eq!(next_max(Some(LEAST), LEAST, 16_384 * MB, keep), None);
    // never under the least
    assert_eq!(next_max(Some(LEAST), 4096 * MB, 1000 * MB, keep), Some(LEAST));
}

/// A number of MB too large for bytes is no setting (`UCL_RAM_MB`) or the default reserve
/// (`UCL_RAM_FREE_MB`), and a reserve as large as can be does not overflow.
#[test]
fn oversized_megabyte_settings_do_not_overflow() {
    assert_eq!(setting_of(Some("17592186044416"), None), None);
    assert_eq!(setting_of(Some("auto"), Some("17592186044416")), Some(Setting::Auto(6144 * MB)));
    let largest = (u64::MAX / MB) * MB;
    assert_eq!(next_max(None, LEAST, 0, largest), Some(LEAST));
    assert_eq!(next_max(Some(u64::MAX), u64::MAX, 0, 0), Some(u64::MAX));
}

/// Windows takes a hard maximum for this process's working set, and lifts it again.
#[test]
fn windows_takes_a_working_set_maximum_and_lifts_it() {
    assert!(set_max(Some(working_set() + 4096 * MB)));
    assert!(set_max(None));
}

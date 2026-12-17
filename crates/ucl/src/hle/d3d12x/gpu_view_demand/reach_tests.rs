#![cfg(feature = "t-d3d12x-misc")]
/// Only a view without a size reaches further, only when asked to, and never past the
/// view window it is in.
#[test]
fn a_sizeless_view_reaches_further_inside_its_window_only() {
    let all = |_: u64| true;
    assert_eq!(super::longer(true, 0, 0x1_0000, all), 0x1_0000, "off");
    assert_eq!(super::longer(true, 64, 0x1_0000, all), 64 << 20);
    assert_eq!(super::longer(false, 64, 0x1_0000, all), 0x1_0000, "a view with a size keeps it");
    assert_eq!(super::longer(true, 1, 8 << 20, all), 8 << 20, "never shorter");
    assert_eq!(super::longer(true, 64, 0x1_0000, |end| end <= 32 << 20), 0x1_0000, "past the window");
}

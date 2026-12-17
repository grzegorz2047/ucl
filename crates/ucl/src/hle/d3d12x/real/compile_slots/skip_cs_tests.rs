#![cfg(feature = "t-d3d12x-real")]
#[test]
fn the_skip_size_is_in_kib_and_off_unless_a_positive_number() {
    assert_eq!(super::skip_cs_bytes_of(Some(" 400 ")), Some(400 << 10));
    assert_eq!(super::skip_cs_bytes_of(Some("0")), None);
    assert_eq!(super::skip_cs_bytes_of(Some("big")), None);
    assert_eq!(super::skip_cs_bytes_of(None), None);
}

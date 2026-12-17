#![cfg(feature = "t-d3d12x-real")]
use super::*;

fn desc() -> [u8; 0x38] {
    let mut d = [0u8; 0x38];
    for (i, b) in d.iter_mut().enumerate() {
        *b = i as u8 + 1;
    }
    d
}

#[test]
fn padding_a_title_leaves_in_a_resource_desc_does_not_change_the_view_key() {
    let a = desc();
    let mut b = a;
    b[0x4..0x8].copy_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
    b[0x34..].copy_from_slice(&[0xca, 0xfe, 0xf0, 0x0d]);
    assert_eq!(view_at_key(a), view_at_key(b));
    assert_eq!(view_at_key(a)[0x4..0x8], [0; 4]);
    assert_eq!(view_at_key(a)[0x34..], [0; 4]);
}

#[test]
fn every_field_of_a_resource_desc_still_changes_the_view_key() {
    let a = desc();
    for i in (0..0x4).chain(0x8..0x34) {
        let mut b = a;
        b[i] ^= 0x80;
        assert_ne!(view_at_key(a), view_at_key(b), "byte {i:#x}");
    }
}

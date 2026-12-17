#![cfg(feature = "t-d3d12x-real")]
use std::sync::Arc;

#[test]
fn the_key_of_one_shader_is_the_key_of_a_set_of_it() {
    let a = vec![1u8, 2, 3];
    assert_eq!(super::shader_key(&a), super::shaders_key(&[a.clone()]));
    assert_ne!(super::shader_key(&a), super::shader_key(&[4u8, 5]));
}

#[test]
fn a_key_follows_the_shaders_and_their_order_and_is_never_zero() {
    let (a, b): (Arc<[u8]>, Arc<[u8]>) = ([1u8, 2, 3].into(), [4u8, 5].into());
    let key = super::shaders_key(&[a.clone(), b.clone()]);
    assert_eq!(key, super::shaders_key(&[a.clone(), b.clone()]));
    assert_ne!(key, super::shaders_key(&[b.clone(), a.clone()]));
    assert_ne!(key, super::shaders_key(&[a.clone()]));
    assert_ne!(key, super::shaders_key(&[a, [4u8, 6].into()]));
    assert_ne!(super::shaders_key(&[] as &[Arc<[u8]>]), 0);
}

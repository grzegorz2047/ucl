#![cfg(feature = "t-d3d12x-real")]
use super::*;
use std::collections::hash_map::DefaultHasher;

fn hash(key: &ComputeBuildKey) -> u64 {
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish()
}

fn policy() -> ComputePolicyKey {
    ComputePolicyKey {
        direct: false,
        structured: true,
        precise_x64_masks: true,
        x64_lds_mask_demand: false,
        x64_global_waitcnt_order: false,
        x64_pure_lane_w32: false,
        x64_uniform_barrier_sync: false,
        x64_partner_present_verified: false,
        x64_compute_linearize: false,
        x64_compact_lds: false,
        x64_execz_middle: false,
        two_pass_mesh_preclear_nan: false,
        compute_follow_samplers: false,
        wave64_spin: true,
        safe_barrier: true,
        per_access_coherent: false,
        coherent_images: false,
        native_16bit_store: false,
        byte_store_check: false,
        uniform_mem_handles: false,
        wave_uniform_handles: false,
        direct_compact: None,
        direct_compact_nest: None,
        direct_piece_limit: 0,
        per_lane: false,
        disabled_dxil_optimizations: 0,
        intel_workarounds: false,
        exact_rcp: false,
    }
}

fn key() -> ComputeBuildKey {
    ComputeBuildKey::from_parts(1, 2, 3, [4, 5].into(), 6, false, policy())
}

#[test]
fn every_compute_build_input_splits_the_key() {
    let base = key();
    macro_rules! different {
        ($field:ident, $value:expr) => {{
            let mut other = base.clone();
            other.$field = $value;
            assert_ne!(base, other, stringify!($field));
            assert_ne!(hash(&base), hash(&other), stringify!($field));
        }};
    }
    different!(device, 9);
    different!(node_mask, 9);
    different!(flags, 9);
    different!(windows, 9);
    different!(split_wave64, true);
    different!(abi_schema, 9);
    different!(static_sampler_base, 9);

    let mutate_policy = |f: fn(&mut ComputePolicyKey)| {
        let mut other = base.clone();
        f(&mut other.policy);
        assert_ne!(base, other);
        assert_ne!(hash(&base), hash(&other));
    };
    mutate_policy(|p| p.direct = true);
    mutate_policy(|p| p.structured = false);
    mutate_policy(|p| p.precise_x64_masks = false);
    mutate_policy(|p| p.x64_lds_mask_demand = true);
    mutate_policy(|p| p.x64_global_waitcnt_order = true);
    mutate_policy(|p| p.x64_pure_lane_w32 = true);
    mutate_policy(|p| p.x64_uniform_barrier_sync = true);
    mutate_policy(|p| p.x64_partner_present_verified = true);
    mutate_policy(|p| p.x64_compute_linearize = true);
    mutate_policy(|p| p.x64_compact_lds = true);
    mutate_policy(|p| p.x64_execz_middle = true);
    mutate_policy(|p| p.two_pass_mesh_preclear_nan = true);
    mutate_policy(|p| p.compute_follow_samplers = true);
    mutate_policy(|p| p.wave64_spin = false);
    mutate_policy(|p| p.safe_barrier = false);
    mutate_policy(|p| p.per_access_coherent = true);
    mutate_policy(|p| p.coherent_images = true);
    mutate_policy(|p| p.native_16bit_store = true);
    mutate_policy(|p| p.uniform_mem_handles = true);
    mutate_policy(|p| p.wave_uniform_handles = true);
    mutate_policy(|p| p.direct_compact = Some(true));
    mutate_policy(|p| p.direct_compact_nest = Some("outer".into()));
    mutate_policy(|p| p.direct_piece_limit = 1);
    mutate_policy(|p| p.per_lane = true);
    mutate_policy(|p| p.disabled_dxil_optimizations = 1);
    mutate_policy(|p| p.intel_workarounds = true);
    mutate_policy(|p| p.exact_rcp = true);

    let other = ComputeBuildKey::from_parts(1, 2, 3, [4, 6].into(), 6, false, policy());
    assert_ne!(base, other, "shader");
    assert_ne!(hash(&base), hash(&other), "shader");
}

#[test]
fn equal_keys_have_equal_hashes() {
    assert_eq!(hash(&key()), hash(&key()));
}

#[test]
fn shader_identity_compares_all_bytes_after_a_digest_collision() {
    let base = key();
    let other = ComputeBuildKey::from_parts_with_digest(
        1, 2, 3, [5, 4].into(), base.shader_digest, 6, false, policy(),
    );
    assert_eq!(hash(&base), hash(&other));
    assert_ne!(base, other);
}

#[test]
fn descriptor_padding_is_not_part_of_the_key() {
    let mut a = D3D12_COMPUTE_PIPELINE_STATE_DESC::default();
    let mut b = D3D12_COMPUTE_PIPELINE_STATE_DESC::default();
    a.NodeMask = 7;
    b.NodeMask = 7;
    a.Flags = windows::Win32::Graphics::Direct3D12::D3D12_PIPELINE_STATE_FLAGS(1);
    b.Flags = windows::Win32::Graphics::Direct3D12::D3D12_PIPELINE_STATE_FLAGS(1);
    let padding = std::mem::offset_of!(D3D12_COMPUTE_PIPELINE_STATE_DESC, NodeMask)
        + std::mem::size_of::<u32>();
    let padding_end = std::mem::offset_of!(D3D12_COMPUTE_PIPELINE_STATE_DESC, CachedPSO);
    assert!(padding_end > padding);
    unsafe {
        std::ptr::write_bytes((&mut b as *mut _ as *mut u8).add(padding), 0xa5, padding_end - padding);
    }
    assert_eq!(
        ComputeBuildKey::from_descriptor(1, &a, [2, 3].into(), 4, false, policy()),
        ComputeBuildKey::from_descriptor(1, &b, [2, 3].into(), 4, false, policy()),
    );
}

#[test]
fn build_key_shares_the_owned_shader_allocation() {
    let shader: Arc<[u8]> = [7, 8, 9].into();
    let pointer = shader.as_ptr();
    let key = ComputeBuildKey::from_parts(1, 0, 0, shader.clone(), 1, false, policy());
    assert!(matches!(&key.shader, KeyShader::Bytes(b) if b.as_ptr() == pointer));
    assert_eq!(Arc::strong_count(&shader), 2);
}

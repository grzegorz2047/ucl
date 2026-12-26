use std::{
    hash::{Hash, Hasher},
    sync::Arc,
};

use windows::Win32::Graphics::Direct3D12::D3D12_COMPUTE_PIPELINE_STATE_DESC;

use crate::gpu::recomp::pso::ComputePolicyKey;

/// The translated compute root-signature layout. A version change must change this tag.
const COMPUTE_ABI_SCHEMA: u32 = 1;

/// Canonical identity of a requested compute build, before translation begins.
///
/// `device` is safe identity, rather than an unretained COM pointer: the real backend owns its
/// device reference for the process lifetime. The ABI static-sampler set is transitively and
/// collision-freely identified by the complete shader bytes, translation policy, and sampler
/// base; those bytes also identify the program's intrinsic wave mode. The title root signature
/// and cached PSO are intentionally absent: translation replaces both before calling the PC driver.
#[derive(Clone, Debug)]
pub(in crate::hle::d3d12x) struct ComputeBuildKey {
    device: usize,
    node_mask: u32,
    flags: i32,
    shader: KeyShader,
    shader_digest: u64,
    shader_len: usize,
    windows: u32,
    split_wave64: bool,
    policy: ComputePolicyKey,
    abi_schema: u32,
    static_sampler_base: u32,
}

/// The shader a key names: its bytes, or its one place on the shader shelf. The two never compare
/// equal; at worst the same program is then built twice.
#[derive(Clone, Debug, PartialEq, Eq)]
enum KeyShader {
    Bytes(Arc<[u8]>),
    Shelved(super::shader_shelf::ShelfRef),
}

impl PartialEq for ComputeBuildKey {
    fn eq(&self, other: &Self) -> bool {
        self.device == other.device
            && self.node_mask == other.node_mask
            && self.flags == other.flags
            && self.windows == other.windows
            && self.split_wave64 == other.split_wave64
            && self.policy == other.policy
            && self.abi_schema == other.abi_schema
            && self.static_sampler_base == other.static_sampler_base
            && self.shader_digest == other.shader_digest
            && self.shader_len == other.shader_len
            && self.shader == other.shader
    }
}

impl Eq for ComputeBuildKey {}

impl Hash for ComputeBuildKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.device.hash(state);
        self.node_mask.hash(state);
        self.flags.hash(state);
        self.windows.hash(state);
        self.split_wave64.hash(state);
        self.policy.hash(state);
        self.abi_schema.hash(state);
        self.static_sampler_base.hash(state);
        self.shader_digest.hash(state);
        self.shader_len.hash(state);
    }
}

impl ComputeBuildKey {
    /// This key without the shader's bytes, which are on the shader shelf at `shader`.
    pub(super) fn with_shelved_shader(mut self, shader: super::shader_shelf::ShelfRef) -> Self {
        self.shader = KeyShader::Shelved(shader);
        self
    }

    pub(in crate::hle::d3d12x) fn capture(
        device: usize,
        desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
        shader: Arc<[u8]>,
        split_wave64: bool,
    ) -> Self {
        let mut policy = crate::gpu::recomp::pso::compute_policy_key_for_shader(&shader);
        policy.x64_compact_lds &= split_wave64;
        policy.x64_execz_middle &= split_wave64;
        let windows = crate::gpu::recomp::pso::compute_windows_for_blob(&shader, crate::gpu::recomp::pso::mem_windows());
        Self::from_descriptor(
            device,
            desc,
            shader,
            windows,
            split_wave64,
            policy,
        )
    }

    fn from_descriptor(
        device: usize,
        desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
        shader: Arc<[u8]>,
        windows: u32,
        split_wave64: bool,
        policy: ComputePolicyKey,
    ) -> Self {
        Self::from_parts(device, desc.NodeMask, desc.Flags.0, shader, windows, split_wave64, policy)
    }

    fn from_parts(
        device: usize,
        node_mask: u32,
        flags: i32,
        shader: Arc<[u8]>,
        windows: u32,
        split_wave64: bool,
        policy: ComputePolicyKey,
    ) -> Self {
        debug_assert_ne!(device, 0);
        let shader_digest = crate::gpu::shader::fnv64(&shader);
        Self::from_parts_with_digest(
            device, node_mask, flags, shader, shader_digest, windows, split_wave64, policy,
        )
    }

    fn from_parts_with_digest(
        device: usize,
        node_mask: u32,
        flags: i32,
        shader: Arc<[u8]>,
        shader_digest: u64,
        windows: u32,
        split_wave64: bool,
        policy: ComputePolicyKey,
    ) -> Self {
        let shader_len = shader.len();
        Self {
            device,
            node_mask: super::canonical_node_mask(node_mask),
            flags,
            shader: KeyShader::Bytes(shader),
            shader_digest,
            shader_len,
            windows,
            split_wave64,
            policy,
            abi_schema: COMPUTE_ABI_SCHEMA,
            static_sampler_base: 0,
        }
    }
}

#[cfg(test)]
mod tests;

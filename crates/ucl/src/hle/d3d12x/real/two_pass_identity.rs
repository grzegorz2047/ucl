//! Stable driver blob identities for translated two-pass pipelines.
use super::{decode_input_layout_subobject, decode_view_instancing_subobject, payload_shader, stream_subobjects};
use windows::Win32::Graphics::Direct3D12::*;

/// Bump on any change to two-pass cache key fields or ABI root-signature layout to invalidate stale disk entries.
const TWO_PASS_CACHE_SCHEMA: u32 = 2;
/// Native extended graphics streams have a separate identity namespace from two-pass streams.
const GRAPHICS_STREAM_CACHE_SCHEMA: u32 = 1;
/// Direct 1-pass `ms_6_6` streams have their own identity namespace separate from two-pass/graphics streams.
const DIRECT_MESH_STREAM_KIND: u32 = 4;
/// ABI root signature layout tag for two-pass pipelines (`graphics = true`: 6 root UAVs + directly indexed heaps + IA flag).
const TWO_PASS_ABI_RS_TAG: u32 = 0x5253_0001;

pub(super) struct Fnv64(u64);

impl Fnv64 {
    pub(super) fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    pub(super) fn bytes(&mut self, b: &[u8]) {
        for &byte in b {
            self.0 = (self.0 ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    pub(super) fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.bytes(&v.to_le_bytes());
    }
    pub(super) fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    fn bool(&mut self, v: bool) {
        self.bytes(&[v as u8]);
    }
    pub(super) fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
fn samplers_hash_into(h: &mut Fnv64, samplers: &[crate::gpu::recomp::pso::StaticSampler], vs_samplers: usize) {
    samplers_hash_into_with(h, samplers, vs_samplers, 0x5653_5350); // "VSSP": split VS/PS static-sampler root visibility
}

fn samplers_hash_into_with(
    h: &mut Fnv64,
    samplers: &[crate::gpu::recomp::pso::StaticSampler],
    first_samplers: usize,
    split_tag: u32,
) {
    h.u64(samplers.len() as u64);
    for (w, cmp) in samplers {
        for word in w {
            h.u32(*word);
        }
        h.bool(*cmp);
    }
    let eff_first = if first_samplers < samplers.len() { first_samplers } else { 0 };
    if eff_first > 0 {
        h.u32(split_tag);
        h.u64(eff_first as u64);
    }
}

unsafe fn read_state<T: Copy>(payload: &[u8]) -> Option<T> {
    let payload = payload.get(..std::mem::size_of::<T>())?;
    Some(std::ptr::read_unaligned(payload.as_ptr().cast()))
}

unsafe fn hash_blend(h: &mut Fnv64, p: &[u8]) -> Option<()> {
    let b = read_state::<D3D12_BLEND_DESC>(p)?;
    h.u32(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0 as u32);
    let indep = b.IndependentBlendEnable.0 != 0;
    h.bool(b.AlphaToCoverageEnable.0 != 0);
    h.bool(indep);
    let count = if indep { 8 } else { 1 };
    for rt in &b.RenderTarget[..count] {
        h.bool(rt.BlendEnable.0 != 0);
        h.bool(rt.LogicOpEnable.0 != 0);
        h.i32(rt.SrcBlend.0);
        h.i32(rt.DestBlend.0);
        h.i32(rt.BlendOp.0);
        h.i32(rt.SrcBlendAlpha.0);
        h.i32(rt.DestBlendAlpha.0);
        h.i32(rt.BlendOpAlpha.0);
        h.i32(rt.LogicOp.0);
        h.bytes(&[rt.RenderTargetWriteMask]);
    }
    Some(())
}

unsafe fn hash_rast(h: &mut Fnv64, ty: u32, p: &[u8]) -> Option<()> {
    h.u32(ty);
    match ty {
        10 => {
            let r = read_state::<D3D12_RASTERIZER_DESC>(p)?;
            h.i32(r.FillMode.0);
            h.i32(r.CullMode.0);
            h.bool(r.FrontCounterClockwise.0 != 0);
            h.i32(r.DepthBias);
            h.u32(r.DepthBiasClamp.to_bits());
            h.u32(r.SlopeScaledDepthBias.to_bits());
            h.bool(r.DepthClipEnable.0 != 0);
            h.bool(r.MultisampleEnable.0 != 0);
            h.bool(r.AntialiasedLineEnable.0 != 0);
            h.u32(r.ForcedSampleCount);
            h.i32(r.ConservativeRaster.0);
        }
        27 => {
            let r = read_state::<D3D12_RASTERIZER_DESC1>(p)?;
            h.i32(r.FillMode.0);
            h.i32(r.CullMode.0);
            h.bool(r.FrontCounterClockwise.0 != 0);
            h.u32(r.DepthBias.to_bits());
            h.u32(r.DepthBiasClamp.to_bits());
            h.u32(r.SlopeScaledDepthBias.to_bits());
            h.bool(r.DepthClipEnable.0 != 0);
            h.bool(r.MultisampleEnable.0 != 0);
            h.bool(r.AntialiasedLineEnable.0 != 0);
            h.u32(r.ForcedSampleCount);
            h.i32(r.ConservativeRaster.0);
        }
        28 => {
            let r = read_state::<D3D12_RASTERIZER_DESC2>(p)?;
            h.i32(r.FillMode.0);
            h.i32(r.CullMode.0);
            h.bool(r.FrontCounterClockwise.0 != 0);
            h.u32(r.DepthBias.to_bits());
            h.u32(r.DepthBiasClamp.to_bits());
            h.u32(r.SlopeScaledDepthBias.to_bits());
            h.bool(r.DepthClipEnable.0 != 0);
            h.i32(r.LineRasterizationMode.0);
            h.u32(r.ForcedSampleCount);
            h.i32(r.ConservativeRaster.0);
        }
        _ => return None,
    }
    Some(())
}

unsafe fn hash_depth_stencil(h: &mut Fnv64, ty: u32, p: &[u8]) -> Option<()> {
    let op = |h: &mut Fnv64, o: D3D12_DEPTH_STENCILOP_DESC| {
        h.i32(o.StencilFailOp.0);
        h.i32(o.StencilDepthFailOp.0);
        h.i32(o.StencilPassOp.0);
        h.i32(o.StencilFunc.0);
    };
    let op1 = |h: &mut Fnv64, o: D3D12_DEPTH_STENCILOP_DESC1| {
        h.i32(o.StencilFailOp.0);
        h.i32(o.StencilDepthFailOp.0);
        h.i32(o.StencilPassOp.0);
        h.i32(o.StencilFunc.0);
        h.bytes(&[o.StencilReadMask, o.StencilWriteMask]);
    };
    h.u32(ty);
    match ty {
        11 => {
            let d = read_state::<D3D12_DEPTH_STENCIL_DESC>(p)?;
            h.bool(d.DepthEnable.0 != 0);
            h.i32(d.DepthWriteMask.0);
            h.i32(d.DepthFunc.0);
            h.bool(d.StencilEnable.0 != 0);
            h.bytes(&[d.StencilReadMask, d.StencilWriteMask]);
            op(h, d.FrontFace);
            op(h, d.BackFace);
        }
        21 => {
            let d = read_state::<D3D12_DEPTH_STENCIL_DESC1>(p)?;
            h.bool(d.DepthEnable.0 != 0);
            h.i32(d.DepthWriteMask.0);
            h.i32(d.DepthFunc.0);
            h.bool(d.StencilEnable.0 != 0);
            h.bytes(&[d.StencilReadMask, d.StencilWriteMask]);
            op(h, d.FrontFace);
            op(h, d.BackFace);
            h.bool(d.DepthBoundsTestEnable.0 != 0);
        }
        26 => {
            let d = read_state::<D3D12_DEPTH_STENCIL_DESC2>(p)?;
            h.bool(d.DepthEnable.0 != 0);
            h.i32(d.DepthWriteMask.0);
            h.i32(d.DepthFunc.0);
            h.bool(d.StencilEnable.0 != 0);
            op1(h, d.FrontFace);
            op1(h, d.BackFace);
            h.bool(d.DepthBoundsTestEnable.0 != 0);
        }
        _ => return None,
    }
    Some(())
}

unsafe fn hash_input_layout(h: &mut Fnv64, p: &[u8]) -> Option<()> {
    let il = decode_input_layout_subobject(p)?;
    if il.elements.is_empty() {
        return Some(());
    }
    h.u32(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 as u32);
    h.u32(il.elements.len() as u32);
    for e in &il.elements {
        match &e.semantic_name {
            Some(bytes) => {
                h.u32(1);
                h.u64(bytes.len() as u64);
                h.bytes(bytes);
            }
            None => h.u32(0),
        }
        h.u32(e.semantic_index);
        h.i32(e.format);
        h.u32(e.input_slot);
        h.u32(e.aligned_byte_offset);
        h.i32(e.input_slot_class);
        h.u32(e.instance_data_step_rate);
    }
    Some(())
}

unsafe fn hash_view_instancing(h: &mut Fnv64, p: &[u8]) -> Option<()> {
    let vi = decode_view_instancing_subobject(p)?;
    if vi.is_inert() {
        return Some(());
    }
    h.u32(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING.0 as u32);
    h.u32(vi.locations.len() as u32);
    h.i32(vi.flags);
    for &(vp, rt) in &vi.locations {
        h.u32(vp);
        h.u32(rt);
    }
    Some(())
}

/// Canonical cache key `(hash, total_shader_bytes)` for a translated pipeline stream,
/// hashing referenced shader bytecodes, canonical input layouts, view instancing, and normalized
/// fixed-function state (never pointers or struct padding). Referenced shader/layout/view pointers
/// in the stream must be readable. Returns `None` if an unsupported, unreadable, duplicate, or
/// unknown subobject is active.
unsafe fn stream_key(
    stream: &[u8], samplers: &[crate::gpu::recomp::pso::StaticSampler], vs_samplers: usize, schema: u32,
    kind: u32, driver_id: u64, mem_windows: u32, generation: u32,
) -> Option<(u64, usize)> {
    let mut subs = stream_subobjects(stream)?;
    let total = subs.iter().map(|(ty, payload)| {
        let (_, align) = super::super::null::subobject_payload(*ty).unwrap();
        (align + payload.len() + 7) & !7
    }).sum::<usize>();
    if total != stream.len() {
        return None;
    }
    subs.sort_by_key(|s| s.0);
    if subs.windows(2).any(|w| w[0].0 == w[1].0) {
        return None;
    }
    let mut h = Fnv64::new();
    h.u32(schema);
    h.u32(generation);
    h.u32(kind);
    h.u32(TWO_PASS_ABI_RS_TAG);
    h.u32(mem_windows);
    h.u64(driver_id);
    let split_tag = if kind == DIRECT_MESH_STREAM_KIND { 0x4D53_5050 } else { 0x5653_5350 };
    samplers_hash_into_with(&mut h, samplers, vs_samplers, split_tag);
    let mut shader_bytes = 0usize;
    for (ty, payload) in subs {
        match ty {
            0 | 19 => {} // RS replaced by ABI RS via ps_samplers; CACHED_PSO is the lookup input
            // These descriptors can carry inert pointers and padding in a title stream.
            // Their counts and flags determine whether any state needs to be hashed.
            7 => {
                let state = read_state::<D3D12_STREAM_OUTPUT_DESC>(payload)?;
                if state.NumEntries != 0 || state.NumStrides != 0 || state.RasterizedStream != 0 {
                    return None;
                }
            }
            12 => hash_input_layout(&mut h, payload)?,
            22 => hash_view_instancing(&mut h, payload)?,
            1..=6 | 24 | 25 => {
                let state = read_state::<D3D12_SHADER_BYTECODE>(payload)?;
                if state.BytecodeLength == 0 {
                    if ty == 25 {
                        return None;
                    }
                    // For native graphics streams (`kind == 3`), any zero-length shader bytecode
                    // (`(any_ptr, 0)`) is canonically identical to an all-zero empty stage so live,
                    // async-owned, and replayed streams share the exact same key regardless of stale
                    // pointers. Two-pass mesh streams (`kind == 1`) keep their existing all-zero check.
                    if matches!(ty, 1..=5) && (kind == 3 || payload.iter().all(|&byte| byte == 0)) {
                        h.u32(ty);
                        h.u64(0);
                    }
                    continue;
                }
                let code = payload_shader(payload)?;
                shader_bytes = shader_bytes.checked_add(code.len())?;
                h.u32(ty);
                h.u64(code.len() as u64);
                h.bytes(code);
            }
            8 => hash_blend(&mut h, payload)?,
            9 | 13 | 14 | 16 | 17 | 18 | 20 => {
                h.u32(ty);
                h.bytes(payload);
            }
            10 | 27 | 28 => hash_rast(&mut h, ty, payload)?,
            11 | 21 | 26 => hash_depth_stencil(&mut h, ty, payload)?,
            15 => {
                let rt = read_state::<D3D12_RT_FORMAT_ARRAY>(payload)?;
                if rt.NumRenderTargets > 8 {
                    return None;
                }
                let n = rt.NumRenderTargets as usize;
                h.u32(ty);
                h.u32(rt.NumRenderTargets);
                for f in &rt.RTFormats[..n] {
                    h.i32(f.0);
                }
            }
            _ => return None,
        }
    }
    Some((h.finish(), shader_bytes))
}

pub(super) unsafe fn two_pass_stream_key(stream: &[u8], ps_samplers: &[crate::gpu::recomp::pso::StaticSampler], driver_id: u64, mem_windows: u32) -> Option<(u64, usize)> {
    two_pass_stream_key_for_gen(stream, ps_samplers, driver_id, mem_windows, super::driver_cache::GENERATION)
}

unsafe fn two_pass_stream_key_for_gen(
    stream: &[u8], ps_samplers: &[crate::gpu::recomp::pso::StaticSampler], driver_id: u64, mem_windows: u32, generation: u32,
) -> Option<(u64, usize)> {
    stream_key(stream, ps_samplers, 0, TWO_PASS_CACHE_SCHEMA, 1, driver_id, mem_windows, generation)
}

/// Canonical identity for a translated native graphics stream. The distinct schema/kind prevents
/// its driver blobs from aliasing either legacy graphics descriptors or two-pass mesh streams.
#[cfg(test)]
pub(super) unsafe fn graphics_stream_key(stream: &[u8], samplers: &[crate::gpu::recomp::pso::StaticSampler], mem_windows: u32) -> Option<(u64, usize)> {
    graphics_stream_key_for_gen(stream, samplers, 0, mem_windows, super::driver_cache::GENERATION)
}

/// Like [`graphics_stream_key`], also keying the effective VS/PS static-sampler split count
/// matching `abi_rs_for_stages`.
pub(super) unsafe fn graphics_stream_key_for_stages(
    stream: &[u8], samplers: &[crate::gpu::recomp::pso::StaticSampler], vs_samplers: usize, mem_windows: u32,
) -> Option<(u64, usize)> {
    graphics_stream_key_for_gen(stream, samplers, vs_samplers, mem_windows, super::driver_cache::GENERATION)
}

unsafe fn graphics_stream_key_for_gen(
    stream: &[u8], samplers: &[crate::gpu::recomp::pso::StaticSampler], vs_samplers: usize, mem_windows: u32, generation: u32,
) -> Option<(u64, usize)> {
    stream_key(stream, samplers, vs_samplers, GRAPHICS_STREAM_CACHE_SCHEMA, 3, 0, mem_windows, generation)
}

/// Canonical identity for a direct 1-pass `ms_6_6` + `ps_6_6` stream (`UCL_DIRECT_MESH=1`).
pub(super) unsafe fn direct_mesh_stream_key(
    stream: &[u8],
    samplers: &[crate::gpu::recomp::pso::StaticSampler],
    ms_samplers: usize,
    driver_id: u64,
    mem_windows: u32,
) -> Option<(u64, usize)> {
    stream_key(
        stream,
        samplers,
        ms_samplers,
        GRAPHICS_STREAM_CACHE_SCHEMA,
        DIRECT_MESH_STREAM_KIND,
        driver_id,
        mem_windows,
        super::driver_cache::GENERATION,
    )
}

#[cfg(test)]
pub(super) fn two_pass_cs_key(cs: &[u8], samplers: &[crate::gpu::recomp::pso::StaticSampler], driver_id: u64, mem_windows: u32) -> u64 {
    two_pass_cs_key_for_gen(cs, samplers, driver_id, mem_windows, super::driver_cache::GENERATION)
}

#[cfg(test)]
fn two_pass_cs_key_for_gen(
    cs: &[u8], samplers: &[crate::gpu::recomp::pso::StaticSampler], driver_id: u64, mem_windows: u32, generation: u32,
) -> u64 {
    let mut h = Fnv64::new();
    h.u32(TWO_PASS_CACHE_SCHEMA);
    h.u32(generation);
    h.u32(2); // compute-pass kind
    h.u32(TWO_PASS_ABI_RS_TAG);
    h.u32(mem_windows);
    h.u64(driver_id);
    h.u64(cs.len() as u64);
    h.bytes(cs);
    samplers_hash_into(&mut h, samplers, 0);
    h.finish()
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;
    use super::super::StreamOut;
    use std::ffi::c_void;

    #[test]
    fn inactive_shader_stages_keep_a_two_pass_driver_cache_key() {
        let ms = [1u8, 2, 3, 4];
        let key = |stages: &[D3D12_PIPELINE_STATE_SUBOBJECT_TYPE]| {
            let mut stream = StreamOut::default();
            stream.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &ms);
            for &stage in stages { stream.put(stage, &D3D12_SHADER_BYTECODE::default()); }
            unsafe { two_pass_stream_key(&stream.0, &[], 7, 1) }
        };
        let ds = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS;
        let hs = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS;
        let gs = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS;
        let tagged = key(&[ds, hs, gs]).unwrap();
        assert_eq!(tagged.1, ms.len());
        assert_eq!(Some(tagged), key(&[gs, ds, hs]));
        assert_ne!(Some(tagged), key(&[]));
        assert_eq!(key(&[ds, ds]), None);
    }

    #[test]
    fn canonical_stream_key_distinguishes_state_samplers_and_driver() {
        let ms = [1u8, 2, 3, 4];
        let ps = [5u8, 6, 7, 8, 9];
        let rs_a: *mut c_void = 0x1000 as *mut c_void;
        let rs_b: *mut c_void = 0x2000 as *mut c_void;
        let mut s1 = StreamOut::default();
        s1.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &rs_a);
        s1.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &ms);
        s1.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &ps);
        s1.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &u32::MAX);
        s1.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, &45i32);

        let mut s2 = StreamOut::default();
        // Same shaders/state, different RS pointer and extra CACHED_PSO: must keep the same key.
        s2.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, &45i32);
        s2.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &ps);
        s2.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &ms);
        s2.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &rs_b);
        s2.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &u32::MAX);
        let blob = [0xAAu8; 8];
        s2.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,
            &D3D12_CACHED_PIPELINE_STATE { pCachedBlob: blob.as_ptr() as _, CachedBlobSizeInBytes: blob.len() },
        );

        unsafe {
            let k1 = two_pass_stream_key(&s1.0, &[], 0x1234, 1).unwrap();
            let k2 = two_pass_stream_key(&s2.0, &[], 0x1234, 1).unwrap();
            assert_eq!(k1, k2);
            assert_eq!(k1.1, ms.len() + ps.len());
            assert_ne!(k1, two_pass_stream_key(&s1.0, &[([1, 2, 3, 4], false)], 0x1234, 1).unwrap());
            assert_ne!(k1, two_pass_stream_key(&s1.0, &[], 0x5678, 1).unwrap());
        }
    }

    #[test]
    fn canonical_stream_key_normalizes_padding_and_rejects_pointer_subobjects() {
        let mut s1 = StreamOut::default();
        let mut rt1 = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
        rt1.RTFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28);
        rt1.RTFormats[7] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(999);
        let mut blend1 = D3D12_BLEND_DESC::default();
        blend1.IndependentBlendEnable = false.into();
        blend1.RenderTarget[3].RenderTargetWriteMask = 7; // unused when IndependentBlendEnable is false
        s1.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &rt1);
        s1.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, &blend1);

        let mut s2 = StreamOut::default();
        let mut rt2 = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
        rt2.RTFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28);
        let mut blend2 = D3D12_BLEND_DESC::default();
        blend2.IndependentBlendEnable = false.into();
        s2.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &rt2);
        s2.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, &blend2);

        let mut ds_a = [0; std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC1>()];
        let mut ds_b = ds_a;
        let after_masks = std::mem::offset_of!(D3D12_DEPTH_STENCIL_DESC1, StencilWriteMask) + 1;
        let first_face = std::mem::offset_of!(D3D12_DEPTH_STENCIL_DESC1, FrontFace);
        assert!(after_masks < first_face);
        ds_a[after_masks..first_face].fill(0xaa);
        ds_b[after_masks..first_face].fill(0x55);
        let depth = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32;
        s1.raw(depth, &ds_a, false);
        s2.raw(depth, &ds_b, false);

        unsafe {
            assert_eq!(two_pass_stream_key(&s1.0, &[], 1, 1), two_pass_stream_key(&s2.0, &[], 1, 1));
            // Unknown subobject or active pointer subobject returns None safely.
            let mut with_il = StreamOut::default();
            let il = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: 0x1234 as *const _, NumElements: 1 };
            with_il.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, &il);
            assert_eq!(two_pass_stream_key(&with_il.0, &[], 1, 1), None);
        }
    }

    #[test]
    fn empty_stream_descriptors_do_not_change_the_key() {
        let ms = [1u8, 2, 3, 4];
        let mut base = StreamOut::default();
        base.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &ms);
        let mut with_empty = StreamOut(base.0.clone(), base.1);
        with_empty.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT, &D3D12_STREAM_OUTPUT_DESC {
            pSODeclaration: 0x2000 as *const _,
            pBufferStrides: 0x3000 as *const _,
            ..Default::default()
        });
        let mut input = [0u8; std::mem::size_of::<D3D12_INPUT_LAYOUT_DESC>()];
        input[..8].copy_from_slice(&0x4000u64.to_le_bytes());
        let padding = std::mem::offset_of!(D3D12_INPUT_LAYOUT_DESC, NumElements) + std::mem::size_of::<u32>();
        input[padding..].fill(0xaa);
        with_empty.raw(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 as u32, &input, true);
        with_empty.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING, &D3D12_VIEW_INSTANCING_DESC {
            pViewInstanceLocations: 0x5000 as *const _,
            ..Default::default()
        });
        let empty_shader = D3D12_SHADER_BYTECODE { pShaderBytecode: 0x6000 as *const _, BytecodeLength: 0 };
        for stage in [
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        ] {
            with_empty.put(stage, &empty_shader);
        }

        unsafe {
            let key = two_pass_stream_key(&base.0, &[], 1, 4).expect("base mesh key");
            assert_eq!(two_pass_stream_key(&with_empty.0, &[], 1, 4), Some(key));

            let mut empty_ms = StreamOut::default();
            empty_ms.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &empty_shader);
            assert_eq!(two_pass_stream_key(&empty_ms.0, &[], 1, 4), None);
        }
    }

    #[test]
    fn graphics_stream_key_is_canonical_distinct_and_pointer_free() {
        let vs = [1u8, 2, 3, 4];
        let mut a = StreamOut::default();
        a.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        a.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &7u32);
        let mut b = StreamOut::default();
        b.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &7u32);
        b.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        unsafe {
            let ga = graphics_stream_key(&a.0, &[], 1).unwrap();
            assert_eq!(ga, graphics_stream_key(&b.0, &[], 1).unwrap());
            assert_ne!(ga, two_pass_stream_key(&a.0, &[], 0, 1).unwrap());
            assert_ne!(ga, graphics_stream_key(&a.0, &[([1, 2, 3, 4], false)], 1).unwrap());

            let mut pointer = StreamOut(a.0.clone(), a.1);
            pointer.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, &D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: 0x1234 as *const _, NumElements: 1,
            });
            assert_eq!(graphics_stream_key(&pointer.0, &[], 1), None);
        }
    }

    #[test]
    fn two_pass_keys_cover_mem_windows_invalid_counts_and_duplicates() {
        let mut s = StreamOut::default();
        let ms = [1u8, 2, 3, 4];
        s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &ms);
        s.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, &D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0);
        unsafe {
            assert_ne!(two_pass_stream_key(&s.0, &[], 1, 1), two_pass_stream_key(&s.0, &[], 1, 4 | crate::gpu::recomp::HEAP_WINDOWS));
            // Duplicate subobjects fail closed.
            let mut dup = StreamOut(s.0.clone(), s.1);
            dup.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, &D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0);
            assert_eq!(two_pass_stream_key(&dup.0, &[], 1, 1), None);
            // Invalid NumRenderTargets > 8 fails closed.
            let mut bad_rt = StreamOut::default();
            let rt = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 9, ..Default::default() };
            bad_rt.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &rt);
            assert_eq!(two_pass_stream_key(&bad_rt.0, &[], 1, 1), None);
        }
        let cs = [10u8; 64];
        assert_ne!(two_pass_cs_key(&cs, &[], 1, 1), two_pass_cs_key(&cs, &[], 1, 4));
    }

    #[test]
    fn two_pass_cs_key_changes_with_samplers_and_driver() {
        let cs = [10u8; 64];
        let k0 = two_pass_cs_key(&cs, &[], 1, 1);
        assert_eq!(k0, two_pass_cs_key(&cs, &[], 1, 1));
        assert_ne!(k0, two_pass_cs_key(&cs, &[([0, 1, 2, 3], false)], 1, 1));
        assert_ne!(k0, two_pass_cs_key(&cs, &[([0, 1, 2, 3], true)], 1, 1));
        assert_ne!(k0, two_pass_cs_key(&cs, &[], 2, 1));
        assert_ne!(k0, two_pass_cs_key(&[11u8; 64], &[], 1, 1));
    }

    #[test]
    fn two_pass_and_graphics_stream_keys_change_with_generation() {
        let generation = super::super::driver_cache::GENERATION;
        let ms = [1u8, 2, 3, 4];
        let mut s = StreamOut::default();
        s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &ms);
        let mut g = StreamOut::default();
        g.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &ms);
        unsafe {
            assert_eq!(
                two_pass_stream_key(&s.0, &[], 1, 4),
                two_pass_stream_key_for_gen(&s.0, &[], 1, 4, generation),
            );
            assert_ne!(
                two_pass_stream_key_for_gen(&s.0, &[], 1, 4, generation),
                two_pass_stream_key_for_gen(&s.0, &[], 1, 4, generation + 1),
            );
            assert_eq!(
                graphics_stream_key(&g.0, &[], 4),
                graphics_stream_key_for_gen(&g.0, &[], 0, 4, generation),
            );
            assert_ne!(
                graphics_stream_key_for_gen(&g.0, &[], 0, 4, generation),
                graphics_stream_key_for_gen(&g.0, &[], 0, 4, generation + 1),
            );
        }
        let cs = [10u8; 64];
        assert_eq!(two_pass_cs_key(&cs, &[], 1, 4), two_pass_cs_key_for_gen(&cs, &[], 1, 4, generation));
        assert_ne!(
            two_pass_cs_key_for_gen(&cs, &[], 1, 4, generation),
            two_pass_cs_key_for_gen(&cs, &[], 1, 4, generation + 1),
        );
    }

    #[test]
    fn graphics_stream_key_hashes_input_layout_and_view_instancing_canonically() {
        use std::ffi::CString;
        use windows::core::PCSTR;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32_FLOAT,
        };

        let vs = [1u8, 2, 3, 4, 5, 6];
        let build = |elems: &[D3D12_INPUT_ELEMENT_DESC],
                     locs: &[D3D12_VIEW_INSTANCE_LOCATION],
                     flags: D3D12_VIEW_INSTANCING_FLAGS,
                     pad: u8| {
            let mut s = StreamOut::default();
            s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
            // Populate INPUT_LAYOUT and VIEW_INSTANCING with explicit poison bytes in struct padding.
            let mut il_raw = [pad; std::mem::size_of::<D3D12_INPUT_LAYOUT_DESC>()];
            let il_ptr_off = std::mem::offset_of!(D3D12_INPUT_LAYOUT_DESC, pInputElementDescs);
            let il_cnt_off = std::mem::offset_of!(D3D12_INPUT_LAYOUT_DESC, NumElements);
            il_raw[il_ptr_off..il_ptr_off + 8].copy_from_slice(&(elems.as_ptr() as u64).to_le_bytes());
            il_raw[il_cnt_off..il_cnt_off + 4].copy_from_slice(&(elems.len() as u32).to_le_bytes());
            s.raw(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 as u32, &il_raw, true);

            let mut vi_raw = [pad; std::mem::size_of::<D3D12_VIEW_INSTANCING_DESC>()];
            let vi_cnt_off = std::mem::offset_of!(D3D12_VIEW_INSTANCING_DESC, ViewInstanceCount);
            let vi_ptr_off = std::mem::offset_of!(D3D12_VIEW_INSTANCING_DESC, pViewInstanceLocations);
            let vi_flg_off = std::mem::offset_of!(D3D12_VIEW_INSTANCING_DESC, Flags);
            vi_raw[vi_cnt_off..vi_cnt_off + 4].copy_from_slice(&(locs.len() as u32).to_le_bytes());
            vi_raw[vi_ptr_off..vi_ptr_off + 8].copy_from_slice(&(locs.as_ptr() as u64).to_le_bytes());
            vi_raw[vi_flg_off..vi_flg_off + 4].copy_from_slice(&flags.0.to_le_bytes());
            s.raw(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING.0 as u32, &vi_raw, true);
            s
        };

        let names_a = [CString::new("POSITION").unwrap(), CString::new("TEXCOORD").unwrap()];
        let names_b = [CString::new("POSITION").unwrap(), CString::new("TEXCOORD").unwrap()];
        let name_alt = CString::new("NORMAL").unwrap();
        assert_ne!(names_a[0].as_ptr(), names_b[0].as_ptr());

        let make_elems = |n: &[CString; 2]| {
            vec![
                D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: PCSTR(n[0].as_ptr().cast()),
                    SemanticIndex: 0,
                    Format: DXGI_FORMAT_R32G32B32_FLOAT,
                    InputSlot: 0,
                    AlignedByteOffset: 0,
                    InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                    InstanceDataStepRate: 0,
                },
                D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: PCSTR(n[1].as_ptr().cast()),
                    SemanticIndex: 1,
                    Format: DXGI_FORMAT_R32G32_FLOAT,
                    InputSlot: 0,
                    AlignedByteOffset: 12,
                    InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                    InstanceDataStepRate: 0,
                },
            ]
        };
        let elems_a = make_elems(&names_a);
        let elems_b = make_elems(&names_b);
        assert_ne!(elems_a.as_ptr(), elems_b.as_ptr());

        let locs_a = vec![
            D3D12_VIEW_INSTANCE_LOCATION { ViewportArrayIndex: 0, RenderTargetArrayIndex: 0 },
            D3D12_VIEW_INSTANCE_LOCATION { ViewportArrayIndex: 1, RenderTargetArrayIndex: 2 },
        ];
        let locs_b = locs_a.clone();
        assert_ne!(locs_a.as_ptr(), locs_b.as_ptr());

        let sa = build(&elems_a, &locs_a, D3D12_VIEW_INSTANCING_FLAG_NONE, 0xAA);
        let sb = build(&elems_b, &locs_b, D3D12_VIEW_INSTANCING_FLAG_NONE, 0x55);
        let key_a = unsafe { graphics_stream_key(&sa.0, &[], 4) }.expect("canonical key for IL + VI");
        let key_b = unsafe { graphics_stream_key(&sb.0, &[], 4) }.expect("canonical key at different addresses");
        assert_eq!(key_a, key_b, "different addresses and padding bytes must hash identically");
        assert_eq!(key_a.1, vs.len());

        // Single-field mutations on INPUT_LAYOUT must each change the key.
        let mut m = elems_a.clone();
        m[0].SemanticName = PCSTR(name_alt.as_ptr().cast());
        assert_ne!(unsafe { graphics_stream_key(&build(&m, &locs_a, D3D12_VIEW_INSTANCING_FLAG_NONE, 0).0, &[], 4) }, Some(key_a));

        let mut m = elems_a.clone();
        m[0].SemanticIndex = 1;
        assert_ne!(unsafe { graphics_stream_key(&build(&m, &locs_a, D3D12_VIEW_INSTANCING_FLAG_NONE, 0).0, &[], 4) }, Some(key_a));

        let mut m = elems_a.clone();
        m[0].Format = DXGI_FORMAT_R32G32_FLOAT;
        assert_ne!(unsafe { graphics_stream_key(&build(&m, &locs_a, D3D12_VIEW_INSTANCING_FLAG_NONE, 0).0, &[], 4) }, Some(key_a));

        let mut m = elems_a.clone();
        m[0].InputSlot = 1;
        assert_ne!(unsafe { graphics_stream_key(&build(&m, &locs_a, D3D12_VIEW_INSTANCING_FLAG_NONE, 0).0, &[], 4) }, Some(key_a));

        let mut m = elems_a.clone();
        m[1].AlignedByteOffset = 16;
        assert_ne!(unsafe { graphics_stream_key(&build(&m, &locs_a, D3D12_VIEW_INSTANCING_FLAG_NONE, 0).0, &[], 4) }, Some(key_a));

        let mut m = elems_a.clone();
        m[1].InputSlotClass = D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
        assert_ne!(unsafe { graphics_stream_key(&build(&m, &locs_a, D3D12_VIEW_INSTANCING_FLAG_NONE, 0).0, &[], 4) }, Some(key_a));

        let mut m = elems_a.clone();
        m[1].InstanceDataStepRate = 1;
        assert_ne!(unsafe { graphics_stream_key(&build(&m, &locs_a, D3D12_VIEW_INSTANCING_FLAG_NONE, 0).0, &[], 4) }, Some(key_a));

        // Single-field mutations on VIEW_INSTANCING must each change the key.
        assert_ne!(
            unsafe { graphics_stream_key(&build(&elems_a, &locs_a, D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING, 0).0, &[], 4) },
            Some(key_a),
        );
        let mut l = locs_a.clone();
        l[1].ViewportArrayIndex = 3;
        assert_ne!(unsafe { graphics_stream_key(&build(&elems_a, &l, D3D12_VIEW_INSTANCING_FLAG_NONE, 0).0, &[], 4) }, Some(key_a));
        let mut l = locs_a.clone();
        l[1].RenderTargetArrayIndex = 7;
        assert_ne!(unsafe { graphics_stream_key(&build(&elems_a, &l, D3D12_VIEW_INSTANCING_FLAG_NONE, 0).0, &[], 4) }, Some(key_a));
        assert_ne!(
            unsafe { graphics_stream_key(&build(&elems_a, &locs_a[..1], D3D12_VIEW_INSTANCING_FLAG_NONE, 0).0, &[], 4) },
            Some(key_a),
        );

        // Unreadable SemanticName / pViewInstanceLocations / excessive view count fail closed.
        let mut bad_sem = elems_a.clone();
        bad_sem[0].SemanticName = PCSTR(0x1234 as *const u8);
        assert_eq!(unsafe { graphics_stream_key(&build(&bad_sem, &locs_a, D3D12_VIEW_INSTANCING_FLAG_NONE, 0).0, &[], 4) }, None);

        let mut bad_vi = StreamOut::default();
        bad_vi.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        bad_vi.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING,
            &D3D12_VIEW_INSTANCING_DESC {
                ViewInstanceCount: 1,
                pViewInstanceLocations: 0x1234 as *const _,
                Flags: D3D12_VIEW_INSTANCING_FLAG_NONE,
            },
        );
        assert_eq!(unsafe { graphics_stream_key(&bad_vi.0, &[], 4) }, None);
    }

    #[test]
    fn graphics_stream_key_salts_effective_vs_sampler_split() {
        let vs = [0xAAu8; 32];
        let ps = [0xBBu8; 24];
        let mut s = StreamOut::default();
        s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &ps);
        let samplers = [([1, 2, 3, 4], false), ([5, 6, 7, 8], true)];
        unsafe {
            let k_all_ps = graphics_stream_key_for_stages(&s.0, &samplers, 0, 4).unwrap();
            let k_split_1 = graphics_stream_key_for_stages(&s.0, &samplers, 1, 4).unwrap();
            let k_all_vs = graphics_stream_key_for_stages(&s.0, &samplers, 2, 4).unwrap();
            assert_ne!(k_all_ps, k_split_1, "split VS/PS static samplers must not collide with visibility=ALL");
            assert_eq!(k_all_ps, k_all_vs, "vs_samplers == samplers.len() normalizes to 0 like abi_rs_for_stages");
            assert_eq!(k_all_ps, graphics_stream_key(&s.0, &samplers, 4).unwrap());
        }
    }

    #[test]
    fn direct_mesh_stream_key_stays_disjoint_from_two_pass_and_graphics() {
        let ms = [0x11u8; 32];
        let ps = [0x22u8; 24];
        let mut dm = StreamOut::default();
        dm.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &ms);
        dm.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &ps);
        let samplers = [([1, 2, 3, 4], false), ([5, 6, 7, 8], true)];
        unsafe {
            let k_dm0 = direct_mesh_stream_key(&dm.0, &samplers, 0, 7, 4).unwrap();
            let k_dm1 = direct_mesh_stream_key(&dm.0, &samplers, 1, 7, 4).unwrap();
            let k_tp = two_pass_stream_key(&dm.0, &samplers, 7, 4).unwrap();
            let k_gfx = graphics_stream_key_for_stages(&dm.0, &samplers, 1, 4).unwrap();
            assert_ne!(k_dm0, k_dm1);
            assert_ne!(k_dm0, k_tp);
            assert_ne!(k_dm1, k_tp);
            assert_ne!(k_dm1, k_gfx);
        }
    }
}

//! Pipeline state streams: reading the title's, and writing those for the PC.
use super::*;

/// Subobject types whose payload is a `D3D12_SHADER_BYTECODE`.
const SHADER_SUBOBJECTS: [D3D12_PIPELINE_STATE_SUBOBJECT_TYPE; 8] = [
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
];

/// A pipeline state stream being written: subobjects aligned as D3D12 expects
/// (type, payload at 4 or 8, size rounded to 8).
#[derive(Clone, Default)]
pub(super) struct StreamOut(pub(super) Vec<u8>, pub(super) usize);

impl StreamOut {
    pub(super) fn raw(&mut self, ty: u32, payload: &[u8], align8: bool) {
        let at = self.0.len();
        self.0.extend_from_slice(&ty.to_le_bytes());
        self.0.resize(at + if align8 { 8 } else { 4 }, 0);
        self.0.extend_from_slice(payload);
        if SHADER_SUBOBJECTS.iter().any(|t| t.0 as u32 == ty) {
            // a D3D12_SHADER_BYTECODE: pointer, then length
            self.1 += payload.get(8..16).and_then(|b| b.try_into().ok()).map_or(0, usize::from_le_bytes);
        }
        let end = (self.0.len() + 7) & !7;
        self.0.resize(end, 0);
    }
    pub(super) fn put<T>(&mut self, ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, v: &T) {
        let b = unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) };
        self.raw(ty.0 as u32, b, std::mem::align_of::<T>() == 8);
    }
    pub(super) fn shader(&mut self, ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, code: &[u8]) {
        self.put(ty, &D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr() as *const c_void, BytecodeLength: code.len() });
    }
    /// Bytes of shader code referenced by this stream. A shader subobject contains only a
    /// pointer and length; `self.0.len()` therefore does not include the code itself.
    pub(super) fn shader_bytes(&self) -> usize {
        self.1
    }
}

pub(super) fn depth_bounds_key(mut key: (u64, usize), enabled: bool) -> (u64, usize) {
    if enabled {
        for &byte in b"DB01" { key.0 = (key.0 ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3); }
    }
    key
}

/// The richer depth-stencil descriptor can only be passed through a pipeline stream.
pub(super) fn depth_bounds_stream(d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> StreamOut {
    let mut out = StreamOut::default();
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &d.pRootSignature);
    for (stage, code) in [(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &d.VS),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &d.PS), (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS, &d.DS),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, &d.HS), (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, &d.GS)] {
        if code.BytecodeLength != 0 { out.put(stage, code); }
    }
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, &super::super::gfx_records::depth_stencil1(&d.DepthStencilState, true));
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, &d.BlendState);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, &d.RasterizerState);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &d.SampleMask);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, &d.SampleDesc);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        &D3D12_RT_FORMAT_ARRAY { NumRenderTargets: d.NumRenderTargets, RTFormats: d.RTVFormats });
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, &d.DSVFormat);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, &d.PrimitiveTopologyType);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, &d.IBStripCutValue);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, &d.InputLayout);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT, &d.StreamOutput);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK, &d.NodeMask);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, &d.Flags);
    if d.CachedPSO.CachedBlobSizeInBytes != 0 { out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, &d.CachedPSO); }
    out
}

/// The subobjects of a stream: (type, payload).
pub(super) fn stream_subobjects(buf: &[u8]) -> Option<Vec<(u32, &[u8])>> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 8 <= buf.len() {
        let ty = u32::from_le_bytes(buf[off..off + 4].try_into().ok()?);
        let (psize, palign) = super::super::null::subobject_payload(ty)?;
        let poff = if palign == 8 { 8 } else { 4 };
        out.push((ty, buf.get(off + poff..off + poff + psize)?));
        off += (poff + psize + 7) & !7;
    }
    Some(out)
}

/// The stream's subobjects up to the first of a type UCL does not know (logged): a console
/// shader in front of it must still be found.
// Checked parsing and extended rasterizer projection adapted from PR #2621 by Decodere.
pub(super) fn known_subobjects_checked(buf: &[u8]) -> (Vec<(u32, &[u8])>, bool) {
    let mut out = Vec::new();
    let mut off = 0usize;
    loop {
        if off == buf.len() {
            return (out, true);
        }
        let Some(header) = off.checked_add(8) else { return (out, false) };
        if header > buf.len() {
            return (out, false);
        }
        let ty = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let Some((psize, palign)) = super::super::null::subobject_payload(ty) else {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: pipeline stream: unknown subobject type {ty} at {off:#x} of {:#x} - the rest is not read", buf.len());
            }
            return (out, false);
        };
        let poff = if palign == 8 { 8 } else { 4 };
        let Some(start) = off.checked_add(poff) else { return (out, false) };
        let Some(end) = start.checked_add(psize) else { return (out, false) };
        let Some(p) = buf.get(start..end) else { return (out, false) };
        out.push((ty, p));
        let Some(next) = end.checked_add(7).map(|n| n & !7) else { return (out, false) };
        if next > buf.len() {
            return (out, false);
        }
        off = next;
    }
}

pub(super) fn known_subobjects(buf: &[u8]) -> Vec<(u32, &[u8])> {
    known_subobjects_checked(buf).0
}

pub(super) fn stream_node_mask(subobjects: &[(u32, &[u8])]) -> u32 {
    subobjects
        .iter()
        .find(|(ty, payload)| *ty == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK.0 as u32 && payload.len() >= 4)
        .map_or(0, |(_, payload)| u32::from_le_bytes(payload[..4].try_into().unwrap()))
}

pub(super) unsafe fn payload_shader<'a>(p: &[u8]) -> Option<&'a [u8]> {
    let b = D3D12_SHADER_BYTECODE { pShaderBytecode: u64::from_le_bytes(p[0..8].try_into().ok()?) as usize as *const c_void, BytecodeLength: u64::from_le_bytes(p[8..16].try_into().ok()?) as usize };
    shader_bytes(&b)
}

pub(super) enum StreamPipeline {
    Graphics(Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC>, bool),
    GraphicsStream,
    Compute(Box<D3D12_COMPUTE_PIPELINE_STATE_DESC>),
    /// neither with console shaders (or not readable)
    Unknown,
}

pub(super) unsafe fn read_sub<T>(p: &[u8]) -> T {
    let mut d: T = std::mem::zeroed();
    put(&mut d, p);
    d
}

/// Whether a parsed pipeline stream defines active stream output (`NumEntries != 0`).
pub(super) unsafe fn stream_has_active_stream_output(subs: &[(u32, &[u8])]) -> bool {
    subs.iter()
        .find(|(ty, _)| *ty == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT.0 as u32)
        .is_some_and(|(_, p)| read_sub::<D3D12_STREAM_OUTPUT_DESC>(p).NumEntries != 0)
}

/// Whether a parsed pipeline stream already sets `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS`.
pub(super) fn stream_has_dynamic_depth_bias(subs: &[(u32, &[u8])]) -> bool {
    subs.iter()
        .find(|(ty, p)| *ty == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS.0 as u32 && p.len() >= 4)
        .is_some_and(|(_, p)| {
            (u32::from_le_bytes(p[..4].try_into().unwrap()) & super::super::device_x::FLAG_DYNAMIC_DEPTH_BIAS) != 0
        })
}

/// Extract static rasterizer depth bias from `#10` (`RASTERIZER`), `#27` (`RASTERIZER1`), or
/// `#28` (`RASTERIZER2`) subobjects (defaulting to `DepthBias::ZERO`).
pub(super) unsafe fn stream_static_depth_bias(subs: &[(u32, &[u8])]) -> super::super::device_x::DepthBias {
    let clean = |v: f32| if v.is_finite() { v } else { 0.0 };
    let mut bias = super::super::device_x::DepthBias::ZERO;
    for &(ty, p) in subs {
        match ty {
            10 => {
                let r: D3D12_RASTERIZER_DESC = read_sub(p);
                bias = super::super::device_x::DepthBias::new(
                    clean(r.DepthBias as f32),
                    clean(r.DepthBiasClamp),
                    clean(r.SlopeScaledDepthBias),
                );
            }
            27 => {
                let r: D3D12_RASTERIZER_DESC1 = read_sub(p);
                bias = super::super::device_x::DepthBias::new(
                    clean(r.DepthBias),
                    clean(r.DepthBiasClamp),
                    clean(r.SlopeScaledDepthBias),
                );
            }
            28 => {
                let r: D3D12_RASTERIZER_DESC2 = read_sub(p);
                bias = super::super::device_x::DepthBias::new(
                    clean(r.DepthBias),
                    clean(r.DepthBiasClamp),
                    clean(r.SlopeScaledDepthBias),
                );
            }
            _ => {}
        }
    }
    bias
}

/// Return a copy of `stream` with `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS` set in
/// subobject `#20` (`FLAGS`), patching `#20` in-place when already present or appending a single
/// 8-byte-aligned `#20` subobject when absent. Returns `Some((stream, injected))` where `injected`
/// is `true` iff the flag bit was added, or `None` if `stream` contains an unknown/truncated
/// subobject layout.
pub(super) fn stream_with_dynamic_depth_bias(stream: &StreamOut) -> Option<(StreamOut, bool)> {
    let buf = &stream.0;
    let flags_ty = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS.0 as u32;
    let mut off = 0usize;
    let mut flags_payload_off: Option<usize> = None;
    while off < buf.len() {
        let header = off.checked_add(8)?;
        if header > buf.len() {
            return None;
        }
        let ty = u32::from_le_bytes(buf[off..off + 4].try_into().ok()?);
        let (psize, palign) = super::super::null::subobject_payload(ty)?;
        let poff = if palign == 8 { 8 } else { 4 };
        let start = off.checked_add(poff)?;
        let end = start.checked_add(psize)?;
        if end > buf.len() {
            return None;
        }
        if ty == flags_ty {
            if psize < 4 {
                return None;
            }
            flags_payload_off = Some(start);
        }
        let next = end.checked_add(7).map(|n| n & !7)?;
        if next > buf.len() {
            return None;
        }
        off = next;
    }
    let dyn_bit = super::super::device_x::FLAG_DYNAMIC_DEPTH_BIAS;
    if let Some(start) = flags_payload_off {
        let orig = u32::from_le_bytes(buf[start..start + 4].try_into().ok()?);
        if (orig & dyn_bit) != 0 {
            return Some((stream.clone(), false));
        }
        let mut out = stream.clone();
        out.0[start..start + 4].copy_from_slice(&(orig | dyn_bit).to_le_bytes());
        return Some((out, true));
    }
    let mut out = stream.clone();
    let aligned = (out.0.len() + 7) & !7;
    out.0.resize(aligned, 0);
    let flags = D3D12_PIPELINE_STATE_FLAGS(dyn_bit as i32);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, &flags);
    Some((out, true))
}

/// Host D3D12 runtime/device capabilities governing optional graphics-stream subobjects:
/// - `depth_bounds`: `D3D12_FEATURE_D3D12_OPTIONS2::DepthBoundsTestSupported` (`DEPTH_STENCIL1` #21
///   and `DEPTH_STENCIL2` #26 with `DepthBoundsTestEnable != 0`).
/// - `independent_stencil_masks`: `D3D12_FEATURE_D3D12_OPTIONS14::IndependentFrontAndBackStencilRefMaskSupported`
///   (`DEPTH_STENCIL2` #26; requires Agility SDK 1.606+ / WDDM 3.1+ — older inbox D3D12Core rejects
///   subobject #26 with `E_INVALIDARG`).
/// - `view_instancing`: `D3D12_FEATURE_D3D12_OPTIONS3::ViewInstancingTier != NOT_SUPPORTED`
///   (`VIEW_INSTANCING` #22).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StreamCaps {
    pub(super) depth_bounds: bool,
    pub(super) independent_stencil_masks: bool,
    pub(super) view_instancing: bool,
}

static STREAM_CAPS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

const CAPS_PROBED: u8 = 0x80;
const CAPS_DEPTH_BOUNDS: u8 = 0x01;
const CAPS_INDEPENDENT_STENCIL: u8 = 0x02;
const CAPS_VIEW_INSTANCING: u8 = 0x04;

fn decode_stream_caps(bits: u8) -> StreamCaps {
    StreamCaps {
        depth_bounds: (bits & CAPS_DEPTH_BOUNDS) != 0,
        independent_stencil_masks: (bits & CAPS_INDEPENDENT_STENCIL) != 0,
        view_instancing: (bits & CAPS_VIEW_INSTANCING) != 0,
    }
}

fn encode_stream_caps(caps: StreamCaps) -> u8 {
    CAPS_PROBED
        | if caps.depth_bounds { CAPS_DEPTH_BOUNDS } else { 0 }
        | if caps.independent_stencil_masks { CAPS_INDEPENDENT_STENCIL } else { 0 }
        | if caps.view_instancing { CAPS_VIEW_INSTANCING } else { 0 }
}

/// Probe and cache host D3D12 support for optional graphics-stream subobjects (#21, #22, #26).
pub(super) fn probe_stream_caps(dev: &ID3D12Device) -> StreamCaps {
    let mut o2 = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
    let depth_bounds = unsafe {
        dev.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS2,
            &mut o2 as *mut _ as *mut c_void,
            std::mem::size_of_val(&o2) as u32,
        )
    }
    .is_ok()
        && o2.DepthBoundsTestSupported.as_bool();

    let mut o14 = D3D12_FEATURE_DATA_D3D12_OPTIONS14::default();
    let independent_stencil_masks = unsafe {
        dev.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS14,
            &mut o14 as *mut _ as *mut c_void,
            std::mem::size_of_val(&o14) as u32,
        )
    }
    .is_ok()
        && o14.IndependentFrontAndBackStencilRefMaskSupported.as_bool();

    let mut o3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
    let view_instancing = unsafe {
        dev.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS3,
            &mut o3 as *mut _ as *mut c_void,
            std::mem::size_of_val(&o3) as u32,
        )
    }
    .is_ok()
        && o3.ViewInstancingTier != D3D12_VIEW_INSTANCING_TIER_NOT_SUPPORTED;

    let caps = StreamCaps { depth_bounds, independent_stencil_masks, view_instancing };
    let prev = STREAM_CAPS.swap(encode_stream_caps(caps), Ordering::AcqRel);
    if (prev & CAPS_PROBED) == 0 {
        crate::xlog_info!(
            "D3D12.X: stream PSO caps: depth_bounds={} (OPTIONS2), independent_stencil_masks={} (OPTIONS14), view_instancing={} (OPTIONS3 tier {})",
            caps.depth_bounds,
            caps.independent_stencil_masks,
            caps.view_instancing,
            o3.ViewInstancingTier.0,
        );
    }
    caps
}

#[cfg(test)]
thread_local! {
    static TEST_STREAM_CAPS: std::cell::Cell<Option<StreamCaps>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct TestStreamCapsGuard(Option<StreamCaps>);

#[cfg(test)]
impl Drop for TestStreamCapsGuard {
    fn drop(&mut self) {
        TEST_STREAM_CAPS.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
fn set_test_stream_caps(caps: StreamCaps) -> TestStreamCapsGuard {
    let prev = TEST_STREAM_CAPS.with(|c| c.replace(Some(caps)));
    TestStreamCapsGuard(prev)
}

/// Return cached host stream capabilities, lazily probing `dev` on first use if `real::init` has
/// not already probed them.
pub(super) unsafe fn stream_caps_for(dev: *mut c_void) -> StreamCaps {
    #[cfg(test)]
    if let Some(caps) = TEST_STREAM_CAPS.with(|c| c.get()) {
        return caps;
    }
    let raw = STREAM_CAPS.load(Ordering::Acquire);
    if (raw & CAPS_PROBED) != 0 {
        return decode_stream_caps(raw);
    }
    if dev.is_null() {
        return StreamCaps::default();
    }
    ID3D12Device::from_raw_borrowed(&dev).map(probe_stream_caps).unwrap_or_default()
}

fn depth_bias_is_exact_i32(b: f32) -> bool {
    b.is_finite() && b >= i32::MIN as f32 && b < 2147483648.0 && b.fract() == 0.0
}

fn view_instancing_active(d: &D3D12_VIEW_INSTANCING_DESC) -> bool {
    d.ViewInstanceCount > 0
        && d.ViewInstanceCount <= D3D12_MAX_VIEW_INSTANCE_COUNT
        && !d.pViewInstanceLocations.is_null()
        && crate::gpu::shader::readable(
            d.pViewInstanceLocations as usize,
            d.ViewInstanceCount as usize * std::mem::size_of::<D3D12_VIEW_INSTANCE_LOCATION>(),
        )
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StreamExtendedNeeds {
    extended_rasterizer: bool,
    depth_bounds: bool,
    independent_stencil_masks: bool,
    view_instancing: bool,
}

unsafe fn analyze_stream_extended_needs(subs: &[(u32, &[u8])]) -> StreamExtendedNeeds {
    let mut needs = StreamExtendedNeeds::default();
    for &(ty, p) in subs {
        match ty {
            27 if p.len() >= std::mem::size_of::<D3D12_RASTERIZER_DESC1>() => {
                if !depth_bias_is_exact_i32(read_sub::<D3D12_RASTERIZER_DESC1>(p).DepthBias) {
                    needs.extended_rasterizer = true;
                }
            }
            28 if p.len() >= std::mem::size_of::<D3D12_RASTERIZER_DESC2>() => {
                let d: D3D12_RASTERIZER_DESC2 = read_sub(p);
                if !depth_bias_is_exact_i32(d.DepthBias) || d.LineRasterizationMode != D3D12_LINE_RASTERIZATION_MODE_ALIASED {
                    needs.extended_rasterizer = true;
                }
            }
            21 if p.len() >= std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC1>() => {
                let d: D3D12_DEPTH_STENCIL_DESC1 = read_sub(p);
                if d.DepthBoundsTestEnable.0 != 0 {
                    needs.depth_bounds = true;
                }
            }
            26 if p.len() >= std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC2>() => {
                let d: D3D12_DEPTH_STENCIL_DESC2 = read_sub(p);
                if d.DepthBoundsTestEnable.0 != 0 {
                    needs.depth_bounds = true;
                }
                if d.StencilEnable.0 != 0
                    && (d.FrontFace.StencilReadMask != d.BackFace.StencilReadMask
                        || d.FrontFace.StencilWriteMask != d.BackFace.StencilWriteMask)
                {
                    needs.independent_stencil_masks = true;
                }
            }
            22 if p.len() >= std::mem::size_of::<D3D12_VIEW_INSTANCING_DESC>() => {
                let d: D3D12_VIEW_INSTANCING_DESC = read_sub(p);
                if view_instancing_active(&d) {
                    needs.view_instancing = true;
                }
            }
            _ => {}
        }
    }
    needs
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StreamRouteDecision {
    use_native_stream: bool,
    preserve_depth_bounds: bool,
    fallback_depth_bounds: bool,
    preserve_independent_stencil: bool,
    fallback_independent_stencil: bool,
    preserve_view_instancing: bool,
    fallback_view_instancing: bool,
}

fn resolve_stream_route(needs: StreamExtendedNeeds, caps: StreamCaps) -> StreamRouteDecision {
    let preserve_depth_bounds = needs.depth_bounds && caps.depth_bounds;
    let fallback_depth_bounds = needs.depth_bounds && !caps.depth_bounds;
    let preserve_independent_stencil = needs.independent_stencil_masks && caps.independent_stencil_masks;
    let fallback_independent_stencil = needs.independent_stencil_masks && !caps.independent_stencil_masks;
    let preserve_view_instancing = needs.view_instancing && caps.view_instancing;
    let fallback_view_instancing = needs.view_instancing && !caps.view_instancing;
    StreamRouteDecision {
        use_native_stream: needs.extended_rasterizer
            || preserve_depth_bounds
            || preserve_independent_stencil
            || preserve_view_instancing,
        preserve_depth_bounds,
        fallback_depth_bounds,
        preserve_independent_stencil,
        fallback_independent_stencil,
        preserve_view_instancing,
        fallback_view_instancing,
    }
}

static STREAM_AUDIT_LOGGED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn log_stream_audit_once(bit: u8, msg: &str) {
    if (STREAM_AUDIT_LOGGED.fetch_or(bit, Ordering::Relaxed) & bit) == 0 {
        crate::xlog_info!("[GFX-AUDIT] stream PSO: {msg}");
    }
}

fn audit_stream_route(d: StreamRouteDecision) {
    if d.preserve_depth_bounds {
        log_stream_audit_once(1 << 0, "preserving DEPTH_STENCIL1/2 DepthBoundsTestEnable via GraphicsStream (OPTIONS2 supported)");
    }
    if d.fallback_depth_bounds {
        log_stream_audit_once(1 << 1, "falling back on DEPTH_STENCIL1/2 DepthBoundsTestEnable (OPTIONS2 DepthBoundsTestSupported=false)");
    }
    if d.preserve_independent_stencil {
        log_stream_audit_once(1 << 2, "preserving DEPTH_STENCIL2 independent back-face stencil masks via GraphicsStream (OPTIONS14 supported)");
    }
    if d.fallback_independent_stencil {
        log_stream_audit_once(1 << 3, "falling back on DEPTH_STENCIL2 independent back-face stencil masks (OPTIONS14 IndependentFrontAndBackStencilRefMaskSupported=false)");
    }
    if d.preserve_view_instancing {
        log_stream_audit_once(1 << 4, "preserving VIEW_INSTANCING via GraphicsStream (OPTIONS3 supported)");
    }
    if d.fallback_view_instancing {
        log_stream_audit_once(1 << 5, "falling back on VIEW_INSTANCING (OPTIONS3 ViewInstancingTier=NotSupported)");
    }
}

/// A pipeline stream with a console VS (+ PS / GS) or CS as the plain pipeline desc, which is
/// translated like any other (`dev_create_graphics_pso`). The stream itself must not reach the
/// driver: AMD's shader compiler fails on the console's stripped DXIL and takes the device with
/// it (0x887A0020 at the retail game's first graphics pipeline). Extended rasterizer state
/// (#27/#28), depth-bounds test (#21/#26), independent back-face stencil masks (#26), and active
/// view instancing (#22) stay in `StreamPipeline::GraphicsStream` whenever the host D3D12 runtime
/// and device support them.
pub(super) unsafe fn stream_pipeline_for(dev: *mut c_void, desc: *const c_void) -> StreamPipeline {
    stream_pipeline_with_caps(desc, stream_caps_for(dev))
}

#[cfg(test)]
pub(super) unsafe fn stream_pipeline(desc: *const c_void) -> StreamPipeline {
    stream_pipeline_for(std::ptr::null_mut(), desc)
}

unsafe fn stream_pipeline_with_caps(desc: *const c_void, caps: StreamCaps) -> StreamPipeline {
    use crate::gpu::recomp::pso::is_console;
    if !crate::gpu::shader::readable(desc as usize, 16) {
        return StreamPipeline::Unknown;
    }
    let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
    if !crate::gpu::shader::readable(base, size) {
        return StreamPipeline::Unknown;
    }
    let (subs, cacheable) = known_subobjects_checked(std::slice::from_raw_parts(base as *const u8, size));
    if subobjects_have_unreadable_shader(&subs) {
        return StreamPipeline::Unknown;
    }
    let console = |ty: u32| subs.iter().find(|s| s.0 == ty).and_then(|s| payload_shader(s.1)).is_some_and(is_console);
    if console(6) {
        let mut c: D3D12_COMPUTE_PIPELINE_STATE_DESC = std::mem::zeroed();
        for (ty, p) in &subs {
            match ty {
                0 => put(&mut c.pRootSignature, p),
                6 => put(&mut c.CS, p),
                18 => put(&mut c.NodeMask, p),
                20 => put(&mut c.Flags, p),
                _ => {}
            }
        }
        return StreamPipeline::Compute(Box::new(c));
    }
    if !console(1) {
        return StreamPipeline::Unknown;
    }
    // Unknown/truncated suffixes retain Stage 1's conservative projected, uncacheable path:
    // rewriting cannot preserve bytes whose layout is unknown. Console GS needs its two-pass path.
    if cacheable && !console(5) {
        let needs = analyze_stream_extended_needs(&subs);
        let decision = resolve_stream_route(needs, caps);
        audit_stream_route(decision);
        if decision.use_native_stream {
            return StreamPipeline::GraphicsStream;
        }
    }
    let mut g: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::mem::zeroed();
    // what a stream leaves out has the PC's defaults
    g.SampleMask = u32::MAX;
    g.SampleDesc.Count = 1;
    g.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    g.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
    g.RasterizerState.DepthClipEnable = true.into();
    for rt in &mut g.BlendState.RenderTarget {
        rt.SrcBlend = D3D12_BLEND_ONE;
        rt.DestBlend = D3D12_BLEND_ZERO;
        rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ONE;
        rt.DestBlendAlpha = D3D12_BLEND_ZERO;
        rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        rt.LogicOp = D3D12_LOGIC_OP_NOOP;
        rt.RenderTargetWriteMask = 15;
    }
    let keep = D3D12_DEPTH_STENCILOP_DESC { StencilFailOp: D3D12_STENCIL_OP_KEEP, StencilDepthFailOp: D3D12_STENCIL_OP_KEEP, StencilPassOp: D3D12_STENCIL_OP_KEEP, StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS };
    g.DepthStencilState = D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: true.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
        DepthFunc: D3D12_COMPARISON_FUNC_LESS,
        StencilEnable: false.into(),
        StencilReadMask: 0xFF,
        StencilWriteMask: 0xFF,
        FrontFace: keep,
        BackFace: keep,
    };
    let mut has_depth_stencil = false;
    for (ty, p) in &subs {
        match ty {
            0 => put(&mut g.pRootSignature, p),
            1 => put(&mut g.VS, p),
            2 => put(&mut g.PS, p),
            3 => put(&mut g.DS, p),
            4 => put(&mut g.HS, p),
            5 => put(&mut g.GS, p),
            7 => put(&mut g.StreamOutput, p),
            8 => put(&mut g.BlendState, p),
            9 => put(&mut g.SampleMask, p),
            10 => put(&mut g.RasterizerState, p),
            // DEPTH_STENCIL; DEPTH_STENCIL1 is that and the depth bounds test
            11 | 21 => {
                has_depth_stencil = true;
                put(&mut g.DepthStencilState, p);
            }
            12 => put(&mut g.InputLayout, p),
            13 => put(&mut g.IBStripCutValue, p),
            14 => put(&mut g.PrimitiveTopologyType, p),
            15 => {
                let mut rt: D3D12_RT_FORMAT_ARRAY = std::mem::zeroed();
                put(&mut rt, p);
                g.RTVFormats = rt.RTFormats;
                g.NumRenderTargets = rt.NumRenderTargets;
            }
            16 => put(&mut g.DSVFormat, p),
            17 => put(&mut g.SampleDesc, p),
            18 => put(&mut g.NodeMask, p),
            20 => put(&mut g.Flags, p),
            26 => {
                has_depth_stencil = true;
                let mut d: D3D12_DEPTH_STENCIL_DESC2 = std::mem::zeroed();
                put(&mut d, p);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC1| D3D12_DEPTH_STENCILOP_DESC { StencilFailOp: f.StencilFailOp, StencilDepthFailOp: f.StencilDepthFailOp, StencilPassOp: f.StencilPassOp, StencilFunc: f.StencilFunc };
                g.DepthStencilState = D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: d.DepthEnable,
                    DepthWriteMask: d.DepthWriteMask,
                    DepthFunc: d.DepthFunc,
                    StencilEnable: d.StencilEnable,
                    StencilReadMask: d.FrontFace.StencilReadMask,
                    StencilWriteMask: d.FrontFace.StencilWriteMask,
                    FrontFace: face(&d.FrontFace),
                    BackFace: face(&d.BackFace),
                };
            }
            27 => {
                let mut d: D3D12_RASTERIZER_DESC1 = std::mem::zeroed();
                put(&mut d, p);
                g.RasterizerState = D3D12_RASTERIZER_DESC {
                    FillMode: d.FillMode,
                    CullMode: d.CullMode,
                    FrontCounterClockwise: d.FrontCounterClockwise,
                    DepthBias: d.DepthBias as i32,
                    DepthBiasClamp: d.DepthBiasClamp,
                    SlopeScaledDepthBias: d.SlopeScaledDepthBias,
                    DepthClipEnable: d.DepthClipEnable,
                    MultisampleEnable: d.MultisampleEnable,
                    AntialiasedLineEnable: d.AntialiasedLineEnable,
                    ForcedSampleCount: d.ForcedSampleCount,
                    ConservativeRaster: d.ConservativeRaster,
                };
            }
            28 => {
                let mut d: D3D12_RASTERIZER_DESC2 = std::mem::zeroed();
                put(&mut d, p);
                g.RasterizerState = D3D12_RASTERIZER_DESC {
                    FillMode: d.FillMode,
                    CullMode: d.CullMode,
                    FrontCounterClockwise: d.FrontCounterClockwise,
                    DepthBias: d.DepthBias as i32,
                    DepthBiasClamp: d.DepthBiasClamp,
                    SlopeScaledDepthBias: d.SlopeScaledDepthBias,
                    DepthClipEnable: d.DepthClipEnable,
                    ForcedSampleCount: d.ForcedSampleCount,
                    ConservativeRaster: d.ConservativeRaster,
                    ..Default::default()
                };
            }
            _ => {}
        }
    }
    // D3D12 pipeline state streams default DepthEnable to FALSE when no depth-stencil
    // subobject is supplied and DSVFormat is DXGI_FORMAT_UNKNOWN (0).
    if !has_depth_stencil && g.DSVFormat.0 == 0 {
        g.DepthStencilState.DepthEnable = false.into();
    }
    // a rect list stays one for translated_graphics_pso, which gives it its GS (untranslated, it
    // becomes the PC's in graphics_pso)
    if g.PrimitiveTopologyType.0 != RECT_LIST_TYPE {
        pc_topology_type(&mut g);
    }
    StreamPipeline::Graphics(Box::new(g), cacheable)
}

unsafe fn patch_sub<T>(out: &mut StreamOut, ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, payload: &[u8], f: impl FnOnce(&mut T)) {
    let mut v: T = std::ptr::read_unaligned(payload.as_ptr() as *const T);
    f(&mut v);
    out.put(ty, &v);
}

/// Native stream translation adapted from PR #2621 by Decodere.
#[cfg(test)]
pub(super) unsafe fn rewrite_graphics_stream(
    subs: &[(u32, &[u8])], rs: *mut c_void, vs_dxil: &[u8], ps_dxil: Option<&[u8]>, rect_gs: Option<&[u8]>, no_stencil: bool, no_cull: bool,
) -> StreamOut {
    rewrite_graphics_stream_with_caps(subs, rs, vs_dxil, ps_dxil, rect_gs, no_stencil, no_cull, stream_caps_for(std::ptr::null_mut()))
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn rewrite_graphics_stream_with_caps(
    subs: &[(u32, &[u8])],
    rs: *mut c_void,
    vs_dxil: &[u8],
    ps_dxil: Option<&[u8]>,
    rect_gs: Option<&[u8]>,
    no_stencil: bool,
    no_cull: bool,
    caps: StreamCaps,
) -> StreamOut {
    let mut out = StreamOut::default();
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &(rs as usize));
    out.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, vs_dxil);
    if let Some(ps) = ps_dxil { out.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps); }
    if let Some(gs) = rect_gs { out.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, gs); }
    let (mut rt_count, mut rt_formats) = (0u32, [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(0); 8]);
    if let Some((_, p)) = subs.iter().find(|(ty, p)| *ty == 15 && p.len() >= 36) {
        for (k, ch) in p[..32].chunks_exact(4).enumerate() {
            rt_formats[k] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::super::device_x::pc_target_format(u32::from_le_bytes(ch.try_into().unwrap())) as i32);
        }
        rt_count = u32::from_le_bytes(p[32..36].try_into().unwrap());
    }
    let default_topo = if subs.iter().any(|(ty, p)| *ty == 4 && payload_shader(p).is_some()) { D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH } else { D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE };
    let (mut saw_topology, mut saw_rasterizer) = (false, false);
    for &(ty, payload) in subs {
        if matches!(ty, 0 | 1 | 2 | 19) || (ty == 5 && rect_gs.is_some()) { continue; }
        if matches!(ty, 10 | 27 | 28) { saw_rasterizer = true; }
        let (_, palign) = super::super::null::subobject_payload(ty).unwrap_or((0, 4));
        match ty {
            3 | 4 | 5
                if payload.len() >= std::mem::size_of::<D3D12_SHADER_BYTECODE>()
                    && read_sub::<D3D12_SHADER_BYTECODE>(payload).BytecodeLength == 0 =>
            {
                out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(ty as i32), &D3D12_SHADER_BYTECODE::default());
            }
            8 if payload.len() >= std::mem::size_of::<D3D12_BLEND_DESC>() => patch_sub::<D3D12_BLEND_DESC>(&mut out, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, payload, |b| sanitize_integer_rt_blend(b, rt_count, &rt_formats, logic_op_supported())),
            10 if no_cull && payload.len() >= std::mem::size_of::<D3D12_RASTERIZER_DESC>() => patch_sub::<D3D12_RASTERIZER_DESC>(&mut out, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, payload, |r| r.CullMode = D3D12_CULL_MODE_NONE),
            27 if no_cull && payload.len() >= std::mem::size_of::<D3D12_RASTERIZER_DESC1>() => patch_sub::<D3D12_RASTERIZER_DESC1>(&mut out, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1, payload, |r| r.CullMode = D3D12_CULL_MODE_NONE),
            28 if no_cull && payload.len() >= std::mem::size_of::<D3D12_RASTERIZER_DESC2>() => patch_sub::<D3D12_RASTERIZER_DESC2>(&mut out, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2, payload, |r| r.CullMode = D3D12_CULL_MODE_NONE),
            11 if no_stencil && payload.len() >= std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC>() => patch_sub::<D3D12_DEPTH_STENCIL_DESC>(&mut out, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, payload, |d| d.StencilEnable = false.into()),
            21 if (no_stencil || !caps.depth_bounds) && payload.len() >= std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC1>() => {
                patch_sub::<D3D12_DEPTH_STENCIL_DESC1>(&mut out, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, payload, |d| {
                    if no_stencil { d.StencilEnable = false.into(); }
                    if !caps.depth_bounds { d.DepthBoundsTestEnable = false.into(); }
                });
            }
            26 if payload.len() >= std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC2>() => {
                if caps.independent_stencil_masks {
                    if no_stencil || !caps.depth_bounds {
                        patch_sub::<D3D12_DEPTH_STENCIL_DESC2>(&mut out, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2, payload, |d| {
                            if no_stencil { d.StencilEnable = false.into(); }
                            if !caps.depth_bounds { d.DepthBoundsTestEnable = false.into(); }
                        });
                    } else {
                        out.raw(ty, payload, palign == 8);
                    }
                } else {
                    // Runtime lacks OPTIONS14 (`IndependentFrontAndBackStencilRefMaskSupported`):
                    // downgrade DEPTH_STENCIL2 (#26) -> DEPTH_STENCIL1 (#21) or DEPTH_STENCIL (#11)
                    // so inbox D3D12Core never rejects subobject #26 with E_INVALIDARG.
                    let d: D3D12_DEPTH_STENCIL_DESC2 = read_sub(payload);
                    let face = |f: &D3D12_DEPTH_STENCILOP_DESC1| D3D12_DEPTH_STENCILOP_DESC {
                        StencilFailOp: f.StencilFailOp,
                        StencilDepthFailOp: f.StencilDepthFailOp,
                        StencilPassOp: f.StencilPassOp,
                        StencilFunc: f.StencilFunc,
                    };
                    let stencil_en = if no_stencil { false.into() } else { d.StencilEnable };
                    if caps.depth_bounds && d.DepthBoundsTestEnable.0 != 0 {
                        let d1 = D3D12_DEPTH_STENCIL_DESC1 {
                            DepthEnable: d.DepthEnable,
                            DepthWriteMask: d.DepthWriteMask,
                            DepthFunc: d.DepthFunc,
                            StencilEnable: stencil_en,
                            StencilReadMask: d.FrontFace.StencilReadMask,
                            StencilWriteMask: d.FrontFace.StencilWriteMask,
                            FrontFace: face(&d.FrontFace),
                            BackFace: face(&d.BackFace),
                            DepthBoundsTestEnable: d.DepthBoundsTestEnable,
                        };
                        out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, &d1);
                    } else {
                        let d0 = D3D12_DEPTH_STENCIL_DESC {
                            DepthEnable: d.DepthEnable,
                            DepthWriteMask: d.DepthWriteMask,
                            DepthFunc: d.DepthFunc,
                            StencilEnable: stencil_en,
                            StencilReadMask: d.FrontFace.StencilReadMask,
                            StencilWriteMask: d.FrontFace.StencilWriteMask,
                            FrontFace: face(&d.FrontFace),
                            BackFace: face(&d.BackFace),
                        };
                        out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, &d0);
                    }
                }
            }
            22 if !caps.view_instancing
                || (payload.len() >= std::mem::size_of::<D3D12_VIEW_INSTANCING_DESC>()
                    && !view_instancing_active(&read_sub(payload))) => {}
            14 if payload.len() >= 4 => {
                saw_topology = true;
                let t = i32::from_le_bytes(payload[0..4].try_into().unwrap());
                out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, &if (1..=4).contains(&t) { D3D12_PRIMITIVE_TOPOLOGY_TYPE(t) } else { default_topo });
            }
            15 if payload.len() >= 32 => {
                let mut p = payload.to_vec();
                for ch in p[..32].chunks_exact_mut(4) {
                    let f = super::super::device_x::pc_target_format(u32::from_le_bytes(ch.try_into().unwrap()));
                    ch.copy_from_slice(&f.to_le_bytes());
                }
                out.raw(15, &p, false);
            }
            16 if payload.len() >= 4 => out.raw(16, &super::super::device_x::pc_view_format(u32::from_le_bytes(payload[0..4].try_into().unwrap())).to_le_bytes(), false),
            _ => out.raw(ty, payload, palign == 8),
        }
    }
    if !saw_topology { out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, &default_topo); }
    if no_cull && !saw_rasterizer {
        out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, &D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default()
        });
    }
    out
}

/// The bytes of a stream payload as a desc field (no references counted: the desc only borrows).
unsafe fn put<T>(to: &mut T, from: &[u8]) {
    let n = std::mem::size_of::<T>().min(from.len());
    std::ptr::copy_nonoverlapping(from.as_ptr(), to as *mut T as *mut u8, n);
}

/// True when a pipeline stream carries a shader subobject whose non-empty bytecode has a null or
/// unreadable pointer (handing it to D3D12Core would access-violate instead of failing).
pub(super) unsafe fn stream_has_unreadable_shader(desc: *const c_void) -> bool {
    if !crate::gpu::shader::readable(desc as usize, 16) {
        return false;
    }
    let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
    if !crate::gpu::shader::readable(base, size) {
        return false;
    }
    let buf = std::slice::from_raw_parts(base as *const u8, size);
    subobjects_have_unreadable_shader(&known_subobjects(buf))
}

pub(super) fn subobjects_have_unreadable_shader(subs: &[(u32, &[u8])]) -> bool {
    subs.iter().any(|(ty, p)| {
        matches!(ty, 1..=6 | 24 | 25) && p.len() >= 16 && {
            let ptr = u64::from_le_bytes(p[0..8].try_into().unwrap()) as usize;
            let len = u64::from_le_bytes(p[8..16].try_into().unwrap()) as usize;
            (ptr == 0 && len != 0) || (ptr != 0 && len != 0 && !crate::gpu::shader::readable(ptr, len))
        }
    })
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    fn sample_console_shader() -> Vec<u8> {
        crate::gpu::xbox::tests::sample(
            1,
            &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[])],
        )
    }

    fn parse_with_caps(stream: &StreamOut, caps: StreamCaps) -> StreamPipeline {
        let _guard = set_test_stream_caps(caps);
        let desc = [stream.0.len(), stream.0.as_ptr() as usize];
        unsafe { stream_pipeline(desc.as_ptr() as *const c_void) }
    }

    fn all_caps() -> StreamCaps {
        StreamCaps { depth_bounds: true, independent_stencil_masks: true, view_instancing: true }
    }

    #[test]
    fn depth_stencil1_routes_to_native_stream_only_when_depth_bounds_enabled_and_supported() {
        let vs = sample_console_shader();
        let make = |depth_bounds: bool| {
            let mut s = StreamOut::default();
            s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
            s.put(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                &D3D12_DEPTH_STENCIL_DESC1 {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                    StencilEnable: true.into(),
                    StencilReadMask: 0xAA,
                    StencilWriteMask: 0x55,
                    DepthBoundsTestEnable: depth_bounds.into(),
                    ..Default::default()
                },
            );
            s
        };

        // DepthBoundsTestEnable == 0 stays on the projected Graphics desc path even when supported.
        let s_off = make(false);
        assert!(matches!(parse_with_caps(&s_off, all_caps()), StreamPipeline::Graphics(_, true)));

        // DepthBoundsTestEnable == 1 routes to GraphicsStream when OPTIONS2 supports it.
        let s_on = make(true);
        assert!(matches!(parse_with_caps(&s_on, all_caps()), StreamPipeline::GraphicsStream));

        // Rewritten native stream preserves #21 and DepthBoundsTestEnable, and hashes distinctly.
        let (subs_on, ok) = known_subobjects_checked(&s_on.0);
        assert!(ok);
        let (subs_off, _) = known_subobjects_checked(&s_off.0);
        let rew_on = unsafe {
            rewrite_graphics_stream_with_caps(&subs_on, 0x1000usize as *mut c_void, b"PC VS", None, None, false, false, all_caps())
        };
        let rew_off = unsafe {
            rewrite_graphics_stream_with_caps(&subs_off, 0x1000usize as *mut c_void, b"PC VS", None, None, false, false, all_caps())
        };
        let got_on: D3D12_DEPTH_STENCIL_DESC1 = unsafe {
            let parsed = stream_subobjects(&rew_on.0).expect("valid stream");
            read_sub(parsed.iter().find(|(ty, _)| *ty == 21).expect("#21 preserved").1)
        };
        assert!(got_on.DepthBoundsTestEnable.as_bool());
        assert!(got_on.StencilEnable.as_bool());
        let key_on = unsafe { two_pass_identity::graphics_stream_key(&rew_on.0, &[], 1) }.expect("cacheable key");
        let key_off = unsafe { two_pass_identity::graphics_stream_key(&rew_off.0, &[], 1) }.expect("cacheable key");
        assert_ne!(key_on, key_off);

        // UCL_DEBUG_NO_STENCIL clears StencilEnable without losing DepthBoundsTestEnable.
        let rew_nostencil = unsafe {
            rewrite_graphics_stream_with_caps(&subs_on, 0x1000usize as *mut c_void, b"PC VS", None, None, true, false, all_caps())
        };
        let got_ns: D3D12_DEPTH_STENCIL_DESC1 = unsafe {
            let parsed = stream_subobjects(&rew_nostencil.0).expect("valid stream");
            read_sub(parsed.iter().find(|(ty, _)| *ty == 21).unwrap().1)
        };
        assert!(!got_ns.StencilEnable.as_bool());
        assert!(got_ns.DepthBoundsTestEnable.as_bool());

        // When OPTIONS2 DepthBoundsTestSupported is false: falls back to projected Graphics,
        // and rewriting for another extended feature clears DepthBoundsTestEnable safely.
        assert!(matches!(parse_with_caps(&s_on, StreamCaps::default()), StreamPipeline::Graphics(_, true)));
        let rew_unsupported = unsafe {
            rewrite_graphics_stream_with_caps(&subs_on, 0x1000usize as *mut c_void, b"PC VS", None, None, false, false, StreamCaps::default())
        };
        let got_unsup: D3D12_DEPTH_STENCIL_DESC1 = unsafe {
            let parsed = stream_subobjects(&rew_unsupported.0).expect("valid stream");
            read_sub(parsed.iter().find(|(ty, _)| *ty == 21).unwrap().1)
        };
        assert!(!got_unsup.DepthBoundsTestEnable.as_bool());

        // Console GS still uses the projected path (for its two-pass path).
        let mut with_gs = s_on;
        with_gs.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, &vs);
        assert!(matches!(parse_with_caps(&with_gs, all_caps()), StreamPipeline::Graphics(_, true)));
    }

    #[test]
    fn depth_stencil2_gates_independent_back_face_masks_on_options14_and_downgrades_safely() {
        let vs = sample_console_shader();
        let make = |stencil_en: bool, front_rm: u8, front_wm: u8, back_rm: u8, back_wm: u8, depth_bounds: bool| {
            let mut s = StreamOut::default();
            s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
            s.put(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2,
                &D3D12_DEPTH_STENCIL_DESC2 {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                    StencilEnable: stencil_en.into(),
                    FrontFace: D3D12_DEPTH_STENCILOP_DESC1 {
                        StencilFailOp: D3D12_STENCIL_OP_KEEP,
                        StencilDepthFailOp: D3D12_STENCIL_OP_INCR_SAT,
                        StencilPassOp: D3D12_STENCIL_OP_REPLACE,
                        StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                        StencilReadMask: front_rm,
                        StencilWriteMask: front_wm,
                    },
                    BackFace: D3D12_DEPTH_STENCILOP_DESC1 {
                        StencilFailOp: D3D12_STENCIL_OP_ZERO,
                        StencilDepthFailOp: D3D12_STENCIL_OP_DECR_SAT,
                        StencilPassOp: D3D12_STENCIL_OP_INVERT,
                        StencilFunc: D3D12_COMPARISON_FUNC_NOT_EQUAL,
                        StencilReadMask: back_rm,
                        StencilWriteMask: back_wm,
                    },
                    DepthBoundsTestEnable: depth_bounds.into(),
                },
            );
            s
        };

        // Identical front/back masks (and DepthBoundsTestEnable=0) stay on projected Graphics.
        let s_same = make(true, 0xF0, 0x0F, 0xF0, 0x0F, false);
        assert!(matches!(parse_with_caps(&s_same, all_caps()), StreamPipeline::Graphics(_, true)));

        // StencilEnable=0 with mismatched inert masks also stays on projected Graphics.
        let s_disabled = make(false, 0xFF, 0xFF, 0x00, 0x00, false);
        assert!(matches!(parse_with_caps(&s_disabled, all_caps()), StreamPipeline::Graphics(_, true)));

        // Distinct BackFace masks with StencilEnable=1 route to GraphicsStream when OPTIONS14 is supported.
        let s_distinct = make(true, 0xF0, 0x0F, 0x33, 0xCC, false);
        assert!(matches!(parse_with_caps(&s_distinct, all_caps()), StreamPipeline::GraphicsStream));

        // When OPTIONS14 is supported, rewriting keeps #26 intact with distinct back-face masks.
        let (subs_distinct, ok) = known_subobjects_checked(&s_distinct.0);
        assert!(ok);
        let rew_native = unsafe {
            rewrite_graphics_stream_with_caps(&subs_distinct, 0x1000usize as *mut c_void, b"PC VS", None, None, false, false, all_caps())
        };
        let got_ds2: D3D12_DEPTH_STENCIL_DESC2 = unsafe {
            let parsed = stream_subobjects(&rew_native.0).expect("valid stream");
            read_sub(parsed.iter().find(|(ty, _)| *ty == 26).expect("#26 preserved").1)
        };
        assert_eq!((got_ds2.FrontFace.StencilReadMask, got_ds2.FrontFace.StencilWriteMask), (0xF0, 0x0F));
        assert_eq!((got_ds2.BackFace.StencilReadMask, got_ds2.BackFace.StencilWriteMask), (0x33, 0xCC));

        // Distinct BackFace masks produce distinct stream cache keys.
        let (subs_same, _) = known_subobjects_checked(&s_same.0);
        let rew_same = unsafe {
            rewrite_graphics_stream_with_caps(&subs_same, 0x1000usize as *mut c_void, b"PC VS", None, None, false, false, all_caps())
        };
        assert_ne!(
            unsafe { two_pass_identity::graphics_stream_key(&rew_native.0, &[], 1) }.expect("key"),
            unsafe { two_pass_identity::graphics_stream_key(&rew_same.0, &[], 1) }.expect("key"),
        );

        // Without OPTIONS14 (inbox D3D12): distinct masks alone fall back to projected Graphics.
        let inbox_caps = StreamCaps { depth_bounds: true, independent_stencil_masks: false, view_instancing: false };
        let StreamPipeline::Graphics(g, true) = parse_with_caps(&s_distinct, inbox_caps) else {
            panic!("expected projected Graphics fallback without OPTIONS14");
        };
        assert_eq!((g.DepthStencilState.StencilReadMask, g.DepthStencilState.StencilWriteMask), (0xF0, 0x0F));

        // Without OPTIONS14, if #26 also enables DepthBoundsTest (supported by OPTIONS2):
        // routes to GraphicsStream AND downgrades #26 -> #21 (never emits #26 to inbox runtime!).
        let s_both = make(true, 0xF0, 0x0F, 0x33, 0xCC, true);
        assert!(matches!(parse_with_caps(&s_both, inbox_caps), StreamPipeline::GraphicsStream));
        let (subs_both, _) = known_subobjects_checked(&s_both.0);
        let rew_downgraded_ds1 = unsafe {
            rewrite_graphics_stream_with_caps(&subs_both, 0x1000usize as *mut c_void, b"PC VS", None, None, false, false, inbox_caps)
        };
        let parsed_ds1 = stream_subobjects(&rew_downgraded_ds1.0).expect("valid downgraded stream");
        assert!(parsed_ds1.iter().all(|(ty, _)| *ty != 26), "must never emit #26 without OPTIONS14");
        let got_d1: D3D12_DEPTH_STENCIL_DESC1 = unsafe {
            read_sub(parsed_ds1.iter().find(|(ty, _)| *ty == 21).expect("downgraded to #21").1)
        };
        assert!(got_d1.DepthBoundsTestEnable.as_bool());
        assert_eq!((got_d1.StencilReadMask, got_d1.StencilWriteMask), (0xF0, 0x0F));
        assert_eq!(got_d1.BackFace.StencilFunc, D3D12_COMPARISON_FUNC_NOT_EQUAL);

        // Without OPTIONS14 and DepthBoundsTest=0 (e.g. routed for extended rasterizer): downgrades #26 -> #11.
        let rew_downgraded_ds0 = unsafe {
            rewrite_graphics_stream_with_caps(&subs_distinct, 0x1000usize as *mut c_void, b"PC VS", None, None, false, false, inbox_caps)
        };
        let parsed_ds0 = stream_subobjects(&rew_downgraded_ds0.0).expect("valid downgraded stream");
        assert!(parsed_ds0.iter().all(|(ty, _)| *ty != 26 && *ty != 21));
        let got_d0: D3D12_DEPTH_STENCIL_DESC = unsafe {
            read_sub(parsed_ds0.iter().find(|(ty, _)| *ty == 11).expect("downgraded to #11").1)
        };
        assert_eq!((got_d0.StencilReadMask, got_d0.StencilWriteMask), (0xF0, 0x0F));
    }

    #[test]
    fn view_instancing_routes_to_native_stream_when_active_readable_and_supported() {
        let vs = sample_console_shader();
        let locs = [
            D3D12_VIEW_INSTANCE_LOCATION { ViewportArrayIndex: 0, RenderTargetArrayIndex: 0 },
            D3D12_VIEW_INSTANCE_LOCATION { ViewportArrayIndex: 1, RenderTargetArrayIndex: 1 },
        ];
        let make = |vi: D3D12_VIEW_INSTANCING_DESC| {
            let mut s = StreamOut::default();
            s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
            s.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING, &vi);
            s
        };

        // Inactive (count == 0) or null-pointer locations stay on projected Graphics.
        let s_zero = make(D3D12_VIEW_INSTANCING_DESC { ViewInstanceCount: 0, ..Default::default() });
        assert!(matches!(parse_with_caps(&s_zero, all_caps()), StreamPipeline::Graphics(_, true)));
        let s_null = make(D3D12_VIEW_INSTANCING_DESC { ViewInstanceCount: 1, pViewInstanceLocations: std::ptr::null(), ..Default::default() });
        assert!(matches!(parse_with_caps(&s_null, all_caps()), StreamPipeline::Graphics(_, true)));

        // Active readable view instancing routes to GraphicsStream when OPTIONS3 supports it.
        let vi_active = D3D12_VIEW_INSTANCING_DESC {
            ViewInstanceCount: locs.len() as u32,
            pViewInstanceLocations: locs.as_ptr(),
            Flags: D3D12_VIEW_INSTANCING_FLAG_NONE,
        };
        let s_active = make(vi_active);
        assert!(matches!(parse_with_caps(&s_active, all_caps()), StreamPipeline::GraphicsStream));

        let (subs_active, ok) = known_subobjects_checked(&s_active.0);
        assert!(ok);
        let rew_kept = unsafe {
            rewrite_graphics_stream_with_caps(&subs_active, 0x1000usize as *mut c_void, b"PC VS", None, None, false, false, all_caps())
        };
        let parsed_kept = stream_subobjects(&rew_kept.0).expect("valid view instancing stream");
        let got_vi: D3D12_VIEW_INSTANCING_DESC = unsafe {
            read_sub(parsed_kept.iter().find(|(ty, _)| *ty == 22).expect("#22 preserved").1)
        };
        assert_eq!(got_vi.ViewInstanceCount, 2);
        assert_eq!(got_vi.pViewInstanceLocations, locs.as_ptr());

        // Without OPTIONS3 view-instancing support: falls back to projected Graphics, and
        // rewriting omits #22 so CreatePipelineState never fails on an unsupported subobject.
        assert!(matches!(parse_with_caps(&s_active, StreamCaps::default()), StreamPipeline::Graphics(_, true)));
        let rew_stripped = unsafe {
            rewrite_graphics_stream_with_caps(&subs_active, 0x1000usize as *mut c_void, b"PC VS", None, None, false, false, StreamCaps::default())
        };
        let parsed_stripped = stream_subobjects(&rew_stripped.0).expect("valid stripped stream");
        assert!(parsed_stripped.iter().all(|(ty, _)| *ty != 22), "unsupported #22 must be omitted");
    }

    #[test]
    fn stream_with_dynamic_depth_bias_injects_aligned_flags_without_duplicates_and_salts_cache_keys() {
        use crate::hle::d3d12x::device_x::FLAG_DYNAMIC_DEPTH_BIAS;
        let mut base = StreamOut::default();
        base.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &(0x1000usize as *mut c_void));
        base.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, b"PC VS");
        base.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &u32::MAX);
        assert_eq!(base.0.len() % 8, 0);

        // Appends a single 8-byte-aligned #20 FLAGS subobject when absent.
        let (with_dyn, injected) = stream_with_dynamic_depth_bias(&base).expect("inject flags");
        assert!(injected);
        assert_eq!(with_dyn.0.len(), base.0.len() + 8);
        assert_eq!(with_dyn.0.len() % 8, 0);
        let subs_dyn = stream_subobjects(&with_dyn.0).expect("valid stream with appended flags");
        assert_eq!(subs_dyn.iter().filter(|(ty, _)| *ty == 20).count(), 1);
        assert!(stream_has_dynamic_depth_bias(&subs_dyn));
        assert_eq!(
            u32::from_le_bytes(subs_dyn.iter().find(|(ty, _)| *ty == 20).unwrap().1[..4].try_into().unwrap()),
            FLAG_DYNAMIC_DEPTH_BIAS
        );

        // Cache keys stay valid (no duplicate #20) and differ from non-dynamic stream.
        assert_ne!(
            unsafe { two_pass_identity::graphics_stream_key(&base.0, &[], 1) }.expect("base key"),
            unsafe { two_pass_identity::graphics_stream_key(&with_dyn.0, &[], 1) }.expect("dyn key"),
        );

        // Idempotent when FLAG_DYNAMIC_DEPTH_BIAS is already set.
        let (again, injected_again) = stream_with_dynamic_depth_bias(&with_dyn).expect("idempotent");
        assert!(!injected_again);
        assert_eq!(again.0, with_dyn.0);

        // Patches existing #20 FLAGS in-place (preserving existing flag bits without duplicating #20).
        let mut with_existing = base.clone();
        with_existing.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, &D3D12_PIPELINE_STATE_FLAG_TOOL_DEBUG);
        let (patched, injected_patch) = stream_with_dynamic_depth_bias(&with_existing).expect("patch flags");
        assert!(injected_patch);
        assert_eq!(patched.0.len(), with_existing.0.len());
        let subs_patched = stream_subobjects(&patched.0).expect("valid patched stream");
        assert_eq!(subs_patched.iter().filter(|(ty, _)| *ty == 20).count(), 1);
        let got_flags = u32::from_le_bytes(subs_patched.iter().find(|(ty, _)| *ty == 20).unwrap().1[..4].try_into().unwrap());
        assert_eq!(
            got_flags,
            (D3D12_PIPELINE_STATE_FLAG_TOOL_DEBUG.0 as u32) | FLAG_DYNAMIC_DEPTH_BIAS
        );
    }

    #[test]
    fn stream_static_depth_bias_reads_rasterizer_v0_v1_v2_and_defaults_zero() {
        use crate::hle::d3d12x::device_x::DepthBias;
        let mut s_empty = StreamOut::default();
        s_empty.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &u32::MAX);
        let subs_empty = stream_subobjects(&s_empty.0).unwrap();
        assert_eq!(unsafe { stream_static_depth_bias(&subs_empty) }, DepthBias::ZERO);

        let mut s0 = StreamOut::default();
        s0.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            &D3D12_RASTERIZER_DESC {
                DepthBias: -7,
                DepthBiasClamp: 0.25,
                SlopeScaledDepthBias: 1.5,
                ..Default::default()
            },
        );
        let subs0 = stream_subobjects(&s0.0).unwrap();
        assert_eq!(
            unsafe { stream_static_depth_bias(&subs0) },
            DepthBias::new(-7.0, 0.25, 1.5)
        );

        let mut s1 = StreamOut::default();
        s1.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1,
            &D3D12_RASTERIZER_DESC1 {
                DepthBias: 3.25,
                DepthBiasClamp: -0.5,
                SlopeScaledDepthBias: 2.0,
                ..Default::default()
            },
        );
        let subs1 = stream_subobjects(&s1.0).unwrap();
        assert_eq!(
            unsafe { stream_static_depth_bias(&subs1) },
            DepthBias::new(3.25, -0.5, 2.0)
        );

        let mut s2 = StreamOut::default();
        s2.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2,
            &D3D12_RASTERIZER_DESC2 {
                DepthBias: -1.75,
                DepthBiasClamp: 0.125,
                SlopeScaledDepthBias: 0.75,
                ..Default::default()
            },
        );
        let subs2 = stream_subobjects(&s2.0).unwrap();
        assert_eq!(
            unsafe { stream_static_depth_bias(&subs2) },
            DepthBias::new(-1.75, 0.125, 0.75)
        );
    }
}

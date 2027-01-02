//! The graphics pipelines a title used, as it described them, kept for the shader preparation of
//! its next run (`shaders::prepare_for_launch`): it builds them before the title starts, the way
//! the title does (`real::prepare_graphics`), so the title finds their translations and the
//! driver's blobs on disk. `used-pipelines.txt` holds only the keys of the shader sets and the
//! driver cache only blobs named after the translated DXIL: neither is enough to make one again.
//!
//! `used-graphics-pipelines.bin` in the title's cache (older runs used the shared DXIL cache):
//!
//! ```text
//! file     = "UCLGFXP\0", version u32, entry*
//! entry    = length u32, check u32 (the low half of fnv64 of the payload), payload
//! payload  = 1 key u64 shaders [u64; 5] state input*      a pipeline
//!          | 2 key u64 bytes                              a shader (preparation job files only)
//!          | 3 key u64 shaders [u64; 2] layout state     a mesh pipeline stream
//!          | 4 key u64 shaders [u64; 5] state input*     a pipeline with depth bounds enabled
//!          | 5 key u64 shaders [u64; 5] subobjects input* view_instancing
//!                                                         a native graphics pipeline stream
//!          | 6 key u64 shaders [u64; 2] layout state     direct mesh with the quad-mask PS
//!          | 7 key u64 shaders [u64; 2] layout state     two-pass mesh with the quad-mask PS
//! key      = `real::shaders_key` of the set, in mesh then PS order for mesh; in a shader entry,
//!            `real::shader_key` of it
//! shaders  = `real::shader_key` of VS, PS, DS, HS, GS, or mesh, PS (0: none)
//! layout   = subobject count (u8), then subobject types in stream order (u8 each)
//! state    = every field of the description but its pointers, in `state`'s order (varints)
//! input    = count, then each element's semantic name (length, bytes), index, format, slot,
//!            offset, class, step rate (varints)
//! ```
//!
//! Integers little-endian, varints LEB128. A pipeline entry holds no shader code: the preparation
//! takes the shaders from the title's shader files by key, as it does those of `used-shaders.txt`
//! (~200 bytes a pipeline). A file of another version is read as none and started again; an entry
//! cut short or damaged ends the file there (the writer cuts it off before it appends). The title
//! side: a pipeline's description is noted at its first use in a run (`note`, from
//! `pso_async::on_first_use`), each once, written by a thread of its own, the file at most
//! `UCL_GFX_RECORDS_MB` (64).

use std::collections::HashSet;
use std::ffi::CString;
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};
use windows::Win32::Graphics::Direct3D12::*;

const MAGIC: &[u8; 8] = b"UCLGFXP\0";
/// Legacy v1 file magic accepted read-only when reading existing graphics pipeline history files.
const LEGACY_MAGIC: &[u8; 8] = b"XCLGFXP\0";
/// The file format and existing entry layouts. Optional new tags keep earlier entries readable.
const VERSION: u32 = 1;
const HEADER: usize = 12;
const PIPELINE: u8 = 1;
const SHADER: u8 = 2;
const MESH_PIPELINE: u8 = 3;
const DEPTH_BOUNDS_PIPELINE: u8 = 4;
const GRAPHICS_STREAM_PIPELINE: u8 = 5;
const DIRECT_MASK: u8 = 6;
const TWO_PASS_MASK: u8 = 7;
const MAX_MESH_LAYOUT: usize = 19; // includes four inactive shader slots and an empty input layout
const MAX_GRAPHICS_STREAM_SUBOBJECTS: usize = 24;

/// Stable identity of one exact serialized graphics or mesh recipe.
pub(crate) fn payload_key(payload: &[u8]) -> u64 {
    crate::gpu::shader::fnv64(payload)
}

/// Shader-set key of a serialized pipeline payload, shared by a base and its quad-mask PS.
/// The recipe key includes the tag, so the two native pipelines stay distinct.
pub(crate) fn payload_shader_set_key(payload: &[u8]) -> Option<u64> {
    let (&tag, rest) = payload.split_first()?;
    if !matches!(tag, PIPELINE | MESH_PIPELINE | DIRECT_MASK | TWO_PASS_MASK | DEPTH_BOUNDS_PIPELINE | GRAPHICS_STREAM_PIPELINE) || rest.len() < 8 {
        return None;
    }
    let key = u64::from_le_bytes(rest[..8].try_into().ok()?);
    (key != 0).then_some(key)
}

/// New records belong to the active title. A shared translation cache can serve unrelated titles.
pub(crate) fn path() -> PathBuf {
    let name = history_file_name();
    if let Some(boot) = crate::state::boot() { return boot.cache_dir().join(name); }
    shared_history_path()
}

/// `used-graphics-pipelines.bin`, or its Series S (`lockhart`) name.
fn history_file_name() -> String {
    super::pso_async::used_file_name("used-graphics-pipelines", "bin", super::pso_async::profile_is_series_s())
}

pub(crate) fn shared_history_path() -> PathBuf {
    crate::gpu::recomp::dxc::cache_dir().join(history_file_name())
}

/// `UCL_GFX_RECORDS_MB`: the most the records may take on disk (64 MB: ~300 000 pipelines).
fn cap_bytes() -> u64 {
    cap_of(std::env::var("UCL_GFX_RECORDS_MB").ok().as_deref())
}

fn cap_of(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64) << 20
}

fn put_var(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn var(&mut self) -> Option<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = self.0.split_first()?;
            self.0 = rest;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }
    fn u32var(&mut self) -> Option<u32> {
        self.var().and_then(|v| u32::try_from(v).ok())
    }
    fn bounded_var(&mut self, max: u32) -> Option<u32> {
        let before = self.0.len();
        let v = self.u32var()?;
        let bits = (u32::BITS - v.leading_zeros()).max(1);
        (before - self.0.len() == bits.div_ceil(7) as usize && v <= max).then_some(v)
    }
    fn u64(&mut self) -> Option<u64> {
        let (b, rest) = self.0.split_at_checked(8)?;
        self.0 = rest;
        Some(u64::from_le_bytes(b.try_into().ok()?))
    }
    fn bytes(&mut self, n: usize) -> Option<&[u8]> {
        let (b, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(b)
    }
}

/// Every field of `d` but its pointers (shaders, root signature, input layout, stream output,
/// cached blob), each as a u32 handed to `f`, which may change it: one order for writing and
/// reading. What the title's translated pipeline is made of beside its shaders
/// (`real::graphics_blob_key` hashes the same).
fn state(d: &mut D3D12_GRAPHICS_PIPELINE_STATE_DESC, f: &mut dyn FnMut(&mut u32, u32)) {
    macro_rules! int {
        ($x:expr) => {{
            let mut v = $x as u32;
            f(&mut v, u32::MAX);
            $x = v as i32;
        }};
    }
    macro_rules! byte {
        ($x:expr) => {{
            let mut v = $x as u32;
            f(&mut v, u8::MAX.into());
            $x = v as u8;
        }};
    }
    macro_rules! float {
        ($x:expr) => {{
            let mut v = $x.to_bits();
            f(&mut v, u32::MAX);
            $x = f32::from_bits(v);
        }};
    }
    let b = &mut d.BlendState;
    int!(b.AlphaToCoverageEnable.0);
    int!(b.IndependentBlendEnable.0);
    for rt in &mut b.RenderTarget {
        int!(rt.BlendEnable.0);
        int!(rt.LogicOpEnable.0);
        int!(rt.SrcBlend.0);
        int!(rt.DestBlend.0);
        int!(rt.BlendOp.0);
        int!(rt.SrcBlendAlpha.0);
        int!(rt.DestBlendAlpha.0);
        int!(rt.BlendOpAlpha.0);
        int!(rt.LogicOp.0);
        byte!(rt.RenderTargetWriteMask);
    }
    f(&mut d.SampleMask, u32::MAX);
    let r = &mut d.RasterizerState;
    int!(r.FillMode.0);
    int!(r.CullMode.0);
    int!(r.FrontCounterClockwise.0);
    int!(r.DepthBias);
    float!(r.DepthBiasClamp);
    float!(r.SlopeScaledDepthBias);
    int!(r.DepthClipEnable.0);
    int!(r.MultisampleEnable.0);
    int!(r.AntialiasedLineEnable.0);
    f(&mut r.ForcedSampleCount, u32::MAX);
    int!(r.ConservativeRaster.0);
    let z = &mut d.DepthStencilState;
    int!(z.DepthEnable.0);
    int!(z.DepthWriteMask.0);
    int!(z.DepthFunc.0);
    int!(z.StencilEnable.0);
    byte!(z.StencilReadMask);
    byte!(z.StencilWriteMask);
    for face in [&mut z.FrontFace, &mut z.BackFace] {
        int!(face.StencilFailOp.0);
        int!(face.StencilDepthFailOp.0);
        int!(face.StencilPassOp.0);
        int!(face.StencilFunc.0);
    }
    int!(d.IBStripCutValue.0);
    int!(d.PrimitiveTopologyType.0);
    f(&mut d.NumRenderTargets, 8);
    for format in &mut d.RTVFormats {
        int!(format.0);
    }
    int!(d.DSVFormat.0);
    f(&mut d.SampleDesc.Count, u32::MAX);
    f(&mut d.SampleDesc.Quality, u32::MAX);
    f(&mut d.NodeMask, u32::MAX);
    int!(d.Flags.0);
}

/// The pipeline entry of `d` (a title's description, its input layout readable), of the shader
/// set `key` whose shaders are `shaders` (`Record::shaders`).
pub(crate) unsafe fn encode(key: u64, shaders: [u64; 5], d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    out.push(PIPELINE);
    out.extend_from_slice(&key.to_le_bytes());
    for s in shaders {
        out.extend_from_slice(&s.to_le_bytes());
    }
    // (a copy for `state`, which takes the fields by `&mut`; its pointers are not used)
    let mut copy: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::ptr::read(d);
    state(&mut copy, &mut |v, _| put_var(&mut out, *v as u64));
    let il = &d.InputLayout;
    let elems = if il.NumElements > 0 && !il.pInputElementDescs.is_null() { std::slice::from_raw_parts(il.pInputElementDescs, il.NumElements as usize) } else { &[] };
    put_var(&mut out, elems.len() as u64);
    for e in elems {
        let name = if e.SemanticName.0.is_null() { &[][..] } else { std::ffi::CStr::from_ptr(e.SemanticName.0 as *const std::ffi::c_char).to_bytes() };
        put_var(&mut out, name.len() as u64);
        out.extend_from_slice(name);
        for v in [e.SemanticIndex, e.Format.0 as u32, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0 as u32, e.InstanceDataStepRate] {
            put_var(&mut out, v as u64);
        }
    }
    out
}

fn valid_mesh_layout(shaders: [u64; 2], layout: &[u32]) -> bool {
    if shaders[0] == 0 || layout.len() > MAX_MESH_LAYOUT {
        return false;
    }
    let mut seen = 0u32;
    for &id in layout {
        match D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(id as i32) {
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS => {}
            _ => return false,
        }
        let bit = 1 << id;
        if seen & bit != 0 {
            return false;
        }
        seen |= bit;
    }
    let has = |kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE| seen & (1 << kind.0) != 0;
    (has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS) != has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS))
        && (shaders[1] == 0 || has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS))
        && !(has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL) && has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1))
}

/// A mesh stream entry with shader keys in mesh, PS order and subobjects in their original order.
pub(crate) fn encode_mesh(key: u64, shaders: [u64; 2], layout: &[u32], d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, depth_bounds: bool) -> Option<Vec<u8>> {
    if key == 0 || !valid_mesh_layout(shaders, layout) || d.NumRenderTargets > 8 {
        return None;
    }
    let depth1 = layout.contains(&(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32));
    if depth_bounds && !depth1 { return None; }
    let mut values = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        BlendState: d.BlendState,
        SampleMask: d.SampleMask,
        RasterizerState: d.RasterizerState,
        DepthStencilState: d.DepthStencilState,
        IBStripCutValue: d.IBStripCutValue,
        PrimitiveTopologyType: d.PrimitiveTopologyType,
        NumRenderTargets: d.NumRenderTargets,
        RTVFormats: d.RTVFormats,
        DSVFormat: d.DSVFormat,
        SampleDesc: d.SampleDesc,
        NodeMask: d.NodeMask,
        Flags: d.Flags,
        ..Default::default()
    };
    let mut out = Vec::with_capacity(256);
    out.push(MESH_PIPELINE);
    out.extend_from_slice(&key.to_le_bytes());
    for shader in shaders {
        out.extend_from_slice(&shader.to_le_bytes());
    }
    out.push(layout.len() as u8);
    out.extend(layout.iter().map(|&id| id as u8));
    state(&mut values, &mut |v, _| put_var(&mut out, (*v).into()));
    if depth1 { put_var(&mut out, u64::from(depth_bounds)); }
    Some(out)
}

/// Only after a real masked draw needed this specialization. No shader bytes
/// or pointers are added to the ordinary title-local graphics history.
pub(super) fn masked_mesh(mut payload: Vec<u8>, path: MeshPath) -> Option<Vec<u8>> {
    if payload.first() != Some(&MESH_PIPELINE) { return None; }
    payload[0] = match path {
        MeshPath::Base => return None,
        MeshPath::DirectMask => DIRECT_MASK,
        MeshPath::TwoPassMask => TWO_PASS_MASK,
    };
    decode(&payload)?;
    Some(payload)
}

/// A manifest prefix selects graphics by full recipe identity, including the masked path.
pub(super) fn masked_use(payload: &[u8]) -> Option<super::pso_manifest::Event<'static>> {
    if !matches!(payload.first().copied(), Some(DIRECT_MASK | TWO_PASS_MASK)) { return None; }
    Some(super::pso_manifest::Event::Use {
        key: payload_shader_set_key(payload)?,
        compute: false,
        ready: false,
        recipe: Some(payload_key(payload)),
    })
}

/// Canonical pointer-free input element passed to `encode_graphics_stream`.
pub(crate) struct StreamInput<'a> {
    /// `None` when `SemanticName` was null; `Some(bytes)` (without trailing NUL) otherwise.
    pub semantic_name: Option<&'a [u8]>,
    pub semantic_index: u32,
    pub format: i32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: i32,
    pub instance_data_step_rate: u32,
}

fn graphics_stream_subobject_len(ty: u32) -> Option<usize> {
    match ty {
        // Inactive empty shader slots (DS, HS, GS) encoded with 0-byte payload so replay emits
        // an empty `D3D12_SHADER_BYTECODE` subobject matching runtime stream identity.
        3 | 4 | 5 => Some(0),
        8 | 9 | 10 | 11 | 13 | 14 | 15 | 16 | 17 | 18 | 20 | 21 | 26 | 27 | 28 => {
            super::null::subobject_payload(ty).map(|(size, _)| size)
        }
        _ => None,
    }
}

fn normalize_graphics_stream_subobject(ty: u32, payload: &[u8]) -> Option<Vec<u8>> {
    let expected = graphics_stream_subobject_len(ty)?;
    if payload.len() != expected {
        return None;
    }
    let mut out = payload.to_vec();
    match ty {
        8 => {
            let b: D3D12_BLEND_DESC = unsafe { std::ptr::read_unaligned(payload.as_ptr().cast()) };
            let active = if b.IndependentBlendEnable.0 != 0 { 8 } else { 1 };
            let rt_base = std::mem::offset_of!(D3D12_BLEND_DESC, RenderTarget);
            let rt_size = std::mem::size_of::<D3D12_RENDER_TARGET_BLEND_DESC>();
            let mask_end = std::mem::offset_of!(D3D12_RENDER_TARGET_BLEND_DESC, RenderTargetWriteMask) + 1;
            for k in 0..8 {
                let start = rt_base + k * rt_size;
                if k >= active {
                    out[start..start + rt_size].fill(0);
                } else {
                    out[start + mask_end..start + rt_size].fill(0);
                }
            }
        }
        11 => {
            let start = std::mem::offset_of!(D3D12_DEPTH_STENCIL_DESC, StencilWriteMask) + 1;
            let end = std::mem::offset_of!(D3D12_DEPTH_STENCIL_DESC, FrontFace);
            out[start..end].fill(0);
        }
        15 => {
            let rt: D3D12_RT_FORMAT_ARRAY = unsafe { std::ptr::read_unaligned(payload.as_ptr().cast()) };
            if rt.NumRenderTargets > 8 {
                return None;
            }
            let n = rt.NumRenderTargets as usize;
            let fmt_base = std::mem::offset_of!(D3D12_RT_FORMAT_ARRAY, RTFormats);
            out[fmt_base + n * 4..fmt_base + 32].fill(0);
        }
        21 => {
            let start = std::mem::offset_of!(D3D12_DEPTH_STENCIL_DESC1, StencilWriteMask) + 1;
            let end = std::mem::offset_of!(D3D12_DEPTH_STENCIL_DESC1, FrontFace);
            out[start..end].fill(0);
        }
        26 => {
            let op_size = std::mem::size_of::<D3D12_DEPTH_STENCILOP_DESC1>();
            let mask_end = std::mem::offset_of!(D3D12_DEPTH_STENCILOP_DESC1, StencilWriteMask) + 1;
            let front = std::mem::offset_of!(D3D12_DEPTH_STENCIL_DESC2, FrontFace);
            let back = std::mem::offset_of!(D3D12_DEPTH_STENCIL_DESC2, BackFace);
            out[front + mask_end..front + op_size].fill(0);
            out[back + mask_end..back + op_size].fill(0);
        }
        _ => {}
    }
    Some(out)
}

/// Encode a native graphics pipeline stream entry (`GRAPHICS_STREAM_PIPELINE`, tag 5) from
/// pointer-free canonical subobjects, input elements, and optional view instancing.
pub(crate) fn encode_graphics_stream(
    key: u64,
    shaders: [u64; 5],
    subobjects: &[(u32, &[u8])],
    inputs: &[StreamInput<'_>],
    view_instancing: Option<(D3D12_VIEW_INSTANCING_FLAGS, &[(u32, u32)])>,
) -> Option<Vec<u8>> {
    if key == 0 || shaders[0] == 0 || shaders[2] != 0 || shaders[3] != 0 {
        return None;
    }
    if subobjects.len() > MAX_GRAPHICS_STREAM_SUBOBJECTS || inputs.len() > 64 {
        return None;
    }
    let mut seen = 0u32;
    let mut normalized = Vec::with_capacity(subobjects.len());
    for &(ty, payload) in subobjects {
        if ty >= 32 {
            return None;
        }
        let bit = 1u32 << ty;
        if seen & bit != 0 || (ty == 5 && shaders[4] != 0) {
            return None;
        }
        seen |= bit;
        normalized.push((ty, normalize_graphics_stream_subobject(ty, payload)?));
    }
    let ds_mask = (1u32 << 11) | (1u32 << 21) | (1u32 << 26);
    let rs_mask = (1u32 << 10) | (1u32 << 27) | (1u32 << 28);
    if (seen & ds_mask).count_ones() > 1 || (seen & rs_mask).count_ones() > 1 {
        return None;
    }
    normalized.sort_by_key(|(ty, _)| *ty);

    let vi = match view_instancing {
        Some((flags, locs)) if !locs.is_empty() || flags.0 != 0 => {
            if locs.len() > D3D12_MAX_VIEW_INSTANCE_COUNT as usize {
                return None;
            }
            Some((flags, locs))
        }
        _ => None,
    };

    let mut out = Vec::with_capacity(512);
    out.push(GRAPHICS_STREAM_PIPELINE);
    out.extend_from_slice(&key.to_le_bytes());
    for s in shaders {
        out.extend_from_slice(&s.to_le_bytes());
    }
    put_var(&mut out, normalized.len() as u64);
    for (ty, bytes) in &normalized {
        out.push(*ty as u8);
        put_var(&mut out, bytes.len() as u64);
        out.extend_from_slice(bytes);
    }
    put_var(&mut out, inputs.len() as u64);
    for e in inputs {
        match e.semantic_name {
            Some(name) => {
                if name.len() > 256 || name.contains(&0) {
                    return None;
                }
                out.push(1);
                put_var(&mut out, name.len() as u64);
                out.extend_from_slice(name);
            }
            None => out.push(0),
        }
        for v in [
            e.semantic_index,
            e.format as u32,
            e.input_slot,
            e.aligned_byte_offset,
            e.input_slot_class as u32,
            e.instance_data_step_rate,
        ] {
            put_var(&mut out, v as u64);
        }
    }
    match vi {
        Some((flags, locs)) => {
            out.push(1);
            put_var(&mut out, flags.0 as u32 as u64);
            put_var(&mut out, locs.len() as u64);
            for &(vp, rt) in locs {
                put_var(&mut out, vp as u64);
                put_var(&mut out, rt as u64);
            }
        }
        None => out.push(0),
    }
    Some(out)
}

/// A shader entry (the preparation's job files): `bytes`, of `real::shader_key` `key`.
pub(crate) fn shader_entry(key: u64, bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + bytes.len());
    out.push(SHADER);
    out.extend_from_slice(&key.to_le_bytes());
    out.extend_from_slice(bytes);
    out
}

/// A pipeline as a title described it, but its shaders and root signature (`desc` puts them in).
pub(crate) struct Record {
    pub key: u64,
    pub depth_bounds: bool,
    /// `real::shader_key` of the VS, PS, DS, HS, GS (0: none)
    pub shaders: [u64; 5],
    desc: Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC>,
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    _names: Vec<CString>,
}

// (only read once made; the names the inputs point at live as long)
unsafe impl Send for Record {}
unsafe impl Sync for Record {}

impl Record {
    /// The description with the shaders `code` (VS, PS, DS, HS, GS), pointing into `self` and
    /// `code`, with no root signature (a translated pipeline gets UCL's).
    pub(crate) fn desc(&self, code: [Option<&[u8]>; 5]) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // (no root signature in it: nothing is released twice)
        let mut d: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::ptr::read(&*self.desc) };
        let bytecode = |c: Option<&[u8]>| c.map_or_else(D3D12_SHADER_BYTECODE::default, |c| D3D12_SHADER_BYTECODE { pShaderBytecode: c.as_ptr().cast(), BytecodeLength: c.len() });
        let [vs, ps, ds, hs, gs] = code;
        (d.VS, d.PS, d.DS, d.HS, d.GS) = (bytecode(vs), bytecode(ps), bytecode(ds), bytecode(hs), bytecode(gs));
        if !self.inputs.is_empty() {
            d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: self.inputs.as_ptr(), NumElements: self.inputs.len() as u32 };
        }
        d
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MeshPath { Base, DirectMask, TwoPassMask }

pub(crate) struct MeshRecord {
    pub key: u64,
    pub shaders: [u64; 2],
    pub path: MeshPath,
    pub layout: Vec<u32>,
    pub depth_bounds: bool,
    desc: Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC>,
}

pub(crate) fn depth_stencil1(d: &D3D12_DEPTH_STENCIL_DESC, bounds: bool) -> D3D12_DEPTH_STENCIL_DESC1 {
    D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: d.DepthEnable, DepthWriteMask: d.DepthWriteMask, DepthFunc: d.DepthFunc,
        StencilEnable: d.StencilEnable, StencilReadMask: d.StencilReadMask, StencilWriteMask: d.StencilWriteMask,
        FrontFace: d.FrontFace, BackFace: d.BackFace, DepthBoundsTestEnable: bounds.into(),
    }
}

// The decoder starts with null pointers and only fills scalar fields. The descriptor is immutable.
unsafe impl Send for MeshRecord {}
unsafe impl Sync for MeshRecord {}

impl MeshRecord {
    pub(crate) fn state(&self) -> &D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        &self.desc
    }
}

/// A native graphics pipeline stream as a title described it (excluding shader code and root
/// signature), kept so Phase 3 preparation replays it through `real::translated_graphics_stream`
/// and produces the exact runtime `graphics_stream_key`.
pub(crate) struct GraphicsStreamRecord {
    pub key: u64,
    /// `real::shader_key` of VS, PS, DS, HS, GS (0: none)
    pub shaders: [u64; 5],
    /// Normalized non-pointer subobjects (and empty inactive shader slots `3..=5` as empty
    /// payloads), sorted by subobject type.
    pub subobjects: Vec<(u32, Vec<u8>)>,
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    _names: Vec<Option<CString>>,
    view_instancing: Option<(D3D12_VIEW_INSTANCING_FLAGS, Vec<D3D12_VIEW_INSTANCE_LOCATION>)>,
}

// Every pointer in `inputs` refers to `_names`, which lives as long and is never mutated.
unsafe impl Send for GraphicsStreamRecord {}
unsafe impl Sync for GraphicsStreamRecord {}

impl GraphicsStreamRecord {
    pub(crate) fn input_layout(&self) -> Option<D3D12_INPUT_LAYOUT_DESC> {
        (!self.inputs.is_empty()).then(|| D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: self.inputs.as_ptr(),
            NumElements: self.inputs.len() as u32,
        })
    }

    pub(crate) fn view_instancing(&self) -> Option<D3D12_VIEW_INSTANCING_DESC> {
        let (flags, locs) = self.view_instancing.as_ref()?;
        Some(D3D12_VIEW_INSTANCING_DESC {
            ViewInstanceCount: locs.len() as u32,
            pViewInstanceLocations: if locs.is_empty() { std::ptr::null() } else { locs.as_ptr() },
            Flags: *flags,
        })
    }
}

pub(crate) enum Entry {
    Pipeline(Record),
    MeshPipeline(MeshRecord),
    GraphicsStream(GraphicsStreamRecord),
    Shader(u64, Vec<u8>),
}

fn decode_graphics_stream(key: u64, mut r: Reader<'_>) -> Option<GraphicsStreamRecord> {
    if key == 0 {
        return None;
    }
    let mut shaders = [0u64; 5];
    for s in &mut shaders {
        *s = r.u64()?;
    }
    if shaders[0] == 0 || shaders[2] != 0 || shaders[3] != 0 {
        return None;
    }
    let sub_count = r.bounded_var(MAX_GRAPHICS_STREAM_SUBOBJECTS as u32)? as usize;
    let mut subobjects = Vec::with_capacity(sub_count);
    let mut seen = 0u32;
    let mut prev_ty = None;
    for _ in 0..sub_count {
        let ty = u32::from(*r.bytes(1)?.first()?);
        if ty >= 32 || prev_ty.is_some_and(|p| ty <= p) {
            return None;
        }
        prev_ty = Some(ty);
        let expected = graphics_stream_subobject_len(ty)?;
        let bit = 1u32 << ty;
        if seen & bit != 0 || (ty == 5 && shaders[4] != 0) {
            return None;
        }
        seen |= bit;
        let len = r.bounded_var(expected as u32)? as usize;
        if len != expected {
            return None;
        }
        let raw = r.bytes(len)?;
        let norm = normalize_graphics_stream_subobject(ty, raw)?;
        subobjects.push((ty, norm));
    }
    let ds_mask = (1u32 << 11) | (1u32 << 21) | (1u32 << 26);
    let rs_mask = (1u32 << 10) | (1u32 << 27) | (1u32 << 28);
    if (seen & ds_mask).count_ones() > 1 || (seen & rs_mask).count_ones() > 1 {
        return None;
    }
    let input_count = r.bounded_var(64)? as usize;
    let mut names = Vec::with_capacity(input_count);
    let mut fields = Vec::with_capacity(input_count);
    for _ in 0..input_count {
        let has_name = *r.bytes(1)?.first()?;
        let name = match has_name {
            0 => None,
            1 => {
                let len = r.bounded_var(256)? as usize;
                Some(CString::new(r.bytes(len)?).ok()?)
            }
            _ => return None,
        };
        names.push(name);
        let mut f = [0u32; 6];
        for v in &mut f {
            *v = r.u32var()?;
        }
        fields.push(f);
    }
    let has_vi = *r.bytes(1)?.first()?;
    let view_instancing = match has_vi {
        0 => None,
        1 => {
            let flags = D3D12_VIEW_INSTANCING_FLAGS(r.u32var()? as i32);
            let count = r.bounded_var(D3D12_MAX_VIEW_INSTANCE_COUNT)? as usize;
            if count == 0 && flags.0 == 0 {
                return None;
            }
            let mut locs = Vec::with_capacity(count);
            for _ in 0..count {
                let vp = r.u32var()?;
                let rt = r.u32var()?;
                locs.push(D3D12_VIEW_INSTANCE_LOCATION {
                    ViewportArrayIndex: vp,
                    RenderTargetArrayIndex: rt,
                });
            }
            Some((flags, locs))
        }
        _ => return None,
    };
    if !r.0.is_empty() {
        return None;
    }
    let inputs = names
        .iter()
        .zip(&fields)
        .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: match name {
                Some(cstr) => windows::core::PCSTR(cstr.as_ptr().cast()),
                None => windows::core::PCSTR(std::ptr::null()),
            },
            SemanticIndex: f[0],
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f[1] as i32),
            InputSlot: f[2],
            AlignedByteOffset: f[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
            InstanceDataStepRate: f[5],
        })
        .collect();
    Some(GraphicsStreamRecord {
        key,
        shaders,
        subobjects,
        inputs,
        _names: names,
        view_instancing,
    })
}

fn decode_mesh(key: u64, mut r: Reader<'_>, path: MeshPath) -> Option<MeshRecord> {
    let shaders = [r.u64()?, r.u64()?];
    let n = *r.bytes(1)?.first()? as usize;
    if key == 0 || n > MAX_MESH_LAYOUT || (path != MeshPath::Base && shaders[1] == 0) {
        return None;
    }
    let layout: Vec<u32> = r.bytes(n)?.iter().map(|&id| id.into()).collect();
    if !valid_mesh_layout(shaders, &layout) {
        return None;
    }
    let mut desc = Box::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>::default();
    let mut valid = true;
    state(&mut desc, &mut |v, max| match r.bounded_var(max) {
        Some(x) => *v = x,
        None => valid = false,
    });
    let depth_bounds = layout.contains(&(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32)) && r.bounded_var(1)? != 0;
    (valid && r.0.is_empty()).then_some(MeshRecord { key, shaders, path, layout, desc, depth_bounds })
}

/// The entry of `payload` (None: not one this version writes).
pub(crate) fn decode(payload: &[u8]) -> Option<Entry> {
    let (&tag, rest) = payload.split_first()?;
    let mut r = Reader(rest);
    let key = r.u64()?;
    if tag == SHADER {
        return Some(Entry::Shader(key, r.0.to_vec()));
    }
    if matches!(tag, MESH_PIPELINE | DIRECT_MASK | TWO_PASS_MASK) {
        let path = match tag {
            DIRECT_MASK => MeshPath::DirectMask,
            TWO_PASS_MASK => MeshPath::TwoPassMask,
            _ => MeshPath::Base,
        };
        return decode_mesh(key, r, path).map(Entry::MeshPipeline);
    }
    if tag == GRAPHICS_STREAM_PIPELINE {
        return decode_graphics_stream(key, r).map(Entry::GraphicsStream);
    }
    if !matches!(tag, PIPELINE | DEPTH_BOUNDS_PIPELINE) {
        return None;
    }
    let mut shaders = [0u64; 5];
    for s in &mut shaders {
        *s = r.u64()?;
    }
    let mut desc: Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC> = Box::new(unsafe { std::mem::zeroed() });
    let mut short = false;
    state(&mut desc, &mut |v, _| match r.u32var() {
        Some(x) => *v = x,
        None => short = true,
    });
    if short {
        return None;
    }
    let n = r.var()? as usize;
    let mut names = Vec::new();
    let mut fields = Vec::new();
    for _ in 0..n.min(64) {
        let len = r.var()? as usize;
        names.push(CString::new(r.bytes(len)?).ok()?);
        let mut f = [0u32; 6];
        for v in &mut f {
            *v = r.u32var()?;
        }
        fields.push(f);
    }
    if n > 64 || !r.0.is_empty() {
        return None;
    }
    let inputs = names
        .iter()
        .zip(&fields)
        .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
            SemanticIndex: f[0],
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f[1] as i32),
            InputSlot: f[2],
            AlignedByteOffset: f[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
            InstanceDataStepRate: f[5],
        })
        .collect();
    Some(Entry::Pipeline(Record { key, shaders, depth_bounds: tag == DEPTH_BOUNDS_PIPELINE, desc, inputs, _names: names }))
}

fn header_for(magic: &[u8; 8]) -> [u8; HEADER] {
    let mut h = [0u8; HEADER];
    h[..8].copy_from_slice(magic);
    h[8..].copy_from_slice(&VERSION.to_le_bytes());
    h
}

fn header() -> [u8; HEADER] {
    header_for(MAGIC)
}

fn recognized_header(bytes: &[u8]) -> bool {
    bytes.len() >= HEADER
        && (bytes[..HEADER] == header() || bytes[..HEADER] == header_for(LEGACY_MAGIC))
}

fn check(payload: &[u8]) -> u32 {
    crate::gpu::shader::fnv64(payload) as u32
}

/// The payloads of a file's whole entries and where the last of them ends. None: no file of this
/// version (another one, or not one at all). Accepts legacy `XCLGFXP\0` v1 read-only alongside
/// `UCLGFXP\0` v1.
fn payloads(file: &[u8]) -> Option<(Vec<&[u8]>, usize)> {
    if !recognized_header(file) {
        return None;
    }
    let (mut list, mut at) = (Vec::new(), HEADER);
    while let Some(head) = file.get(at..at + 8) {
        let len = u32::from_le_bytes(head[..4].try_into().unwrap()) as usize;
        let Some(payload) = file.get(at + 8..at + 8 + len) else { break };
        if check(payload) != u32::from_le_bytes(head[4..].try_into().unwrap()) {
            break;
        }
        list.push(payload);
        at += 8 + len;
    }
    Some((list, at))
}

/// Only prune a shader pack on a complete, checksum-valid history snapshot.
/// The ordinary graphics reader below still accepts an unfinished final append.
pub(crate) fn complete_history_frames(bytes: &[u8]) -> Option<Vec<&[u8]>> {
    let (frames, end) = payloads(bytes)?;
    (end == bytes.len()).then_some(frames)
}

/// The entries of the file at `path` (none: no file, or one of another version).
pub(crate) fn read(path: &Path) -> Vec<Vec<u8>> {
    let file = std::fs::read(path).unwrap_or_default();
    payloads(&file).map_or_else(Vec::new, |(list, _)| list.into_iter().map(<[u8]>::to_vec).collect())
}

/// A completed worker job must contain only whole, supported records. A title history
/// may end inside an append after the previous run stopped.
fn visit_payloads_with_tail(path: &Path, allow_incomplete_tail: bool, mut visit: impl FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
    use std::io::{BufReader, Read};
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let mut reader = BufReader::new(file);
    let mut magic = [0; HEADER];
    if reader.read_exact(&mut magic).is_err() || !recognized_header(&magic) {
        return Err("unrecognized graphics job header".into());
    }
    let mut offset = HEADER as u64;
    let mut payload = Vec::new();
    while offset < size {
        let damaged = || format!("damaged graphics job at byte {offset}");
        let mut frame = [0; 8];
        if size - offset < 8 {
            if allow_incomplete_tail { break; }
            return Err(damaged());
        }
        reader.read_exact(&mut frame).map_err(|_| damaged())?;
        let len = u32::from_le_bytes(frame[..4].try_into().unwrap()) as usize;
        if len as u64 > size - offset - 8 {
            if allow_incomplete_tail { break; }
            return Err(damaged());
        }
        payload.resize(len, 0);
        reader.read_exact(&mut payload).map_err(|_| damaged())?;
        if check(&payload) != u32::from_le_bytes(frame[4..].try_into().unwrap()) { return Err(damaged()); }
        visit(&payload)?;
        offset += 8 + len as u64;
    }
    Ok(())
}

pub(crate) fn visit_payloads(path: &Path, visit: impl FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
    visit_payloads_with_tail(path, false, visit)
}

pub(crate) fn shader_payload(payload: &[u8]) -> Option<(u64, &[u8])> {
    let (&tag, rest) = payload.split_first()?;
    if tag != SHADER { return None; }
    let mut r = Reader(rest);
    Some((r.u64()?, r.0))
}

fn read_complete<T>(path: &Path, allow_incomplete_tail: bool, mut take: impl FnMut(&[u8], Entry) -> T) -> Result<Vec<T>, String> {
    let mut entries = Vec::new();
    visit_payloads_with_tail(path, allow_incomplete_tail, |bytes| {
        // A newer recorder can add a tag without changing the frame format.
        if allow_incomplete_tail
            && bytes.first().is_some_and(|tag| {
                !matches!(*tag, PIPELINE | SHADER | MESH_PIPELINE | DIRECT_MASK | TWO_PASS_MASK | DEPTH_BOUNDS_PIPELINE | GRAPHICS_STREAM_PIPELINE)
            })
        {
            return Ok(());
        }
        let entry = decode(bytes).ok_or_else(|| format!("invalid graphics job entry {}", entries.len() + 1))?;
        entries.push(take(bytes, entry));
        Ok(())
    })?;
    Ok(entries)
}

pub(crate) fn read_history_payloads(path: &Path) -> Result<Vec<Vec<u8>>, String> {
    read_complete(path, true, |bytes, _| bytes.to_vec())
}

pub(crate) fn read_job(path: &Path) -> Result<Vec<(u64, Entry)>, String> {
    read_complete(path, false, |bytes, entry| {
        let recipe = if matches!(entry, Entry::Shader(_, _)) { 0 } else { crate::gpu::shader::fnv64(bytes) };
        (recipe, entry)
    })
}

/// What became of an entry handed to `Writer::add`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Added {
    New,
    /// in the file already
    Known,
    /// not written: the file is at its cap
    Full,
}

/// Appends entries to a file of records, each once, up to `cap` bytes.
pub(crate) struct Writer {
    file: std::fs::File,
    len: u64,
    cap: u64,
    seen: HashSet<u64>,
    full: bool,
}

impl Writer {
    /// The file at `path` for appending: its whole entries are kept (a cut-short tail is cut off),
    /// one of another version is started again.
    pub(crate) fn open(path: &Path, cap: u64) -> std::io::Result<Writer> {
        let old = std::fs::read(path).unwrap_or_default();
        let (seen, end) = match payloads(&old) {
            Some((list, end)) => (list.iter().map(|p| crate::gpu::shader::fnv64(p)).collect(), end),
            None => (HashSet::new(), 0),
        };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut file = std::fs::OpenOptions::new().write(true).create(true).truncate(false).open(path)?;
        let len = if end == 0 {
            file.set_len(0)?;
            file.write_all(&header())?;
            HEADER as u64
        } else {
            if old.get(..HEADER) != Some(header().as_slice()) {
                file.seek(std::io::SeekFrom::Start(0))?;
                file.write_all(&header())?;
            }
            file.set_len(end as u64)?;
            end as u64
        };
        file.seek(std::io::SeekFrom::Start(len))?;
        Ok(Writer { file, len, cap, seen, full: false })
    }

    /// Entries in the file.
    pub(crate) fn count(&self) -> usize {
        self.seen.len()
    }

    pub(crate) fn add(&mut self, payload: &[u8]) -> std::io::Result<Added> {
        let id = payload_key(payload);
        if self.seen.contains(&id) {
            return Ok(Added::Known);
        }
        let n = 8 + payload.len() as u64;
        if self.full || self.len + n > self.cap {
            self.full = true;
            return Ok(Added::Full);
        }
        let mut entry = Vec::with_capacity(n as usize);
        entry.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        entry.extend_from_slice(&check(payload).to_le_bytes());
        entry.extend_from_slice(payload);
        self.file.write_all(&entry)?;
        self.len += n;
        self.seen.insert(id);
        Ok(Added::New)
    }
}

static TELEMETRY_SEEN_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static TELEMETRY_QUEUED_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static TELEMETRY_LAST_TOUCH_MS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[inline]
fn sub_queued_bytes(counter: &std::sync::atomic::AtomicU64, bytes: u64) {
    use std::sync::atomic::Ordering;
    if bytes == 0 {
        return;
    }
    let _ = counter.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(bytes))
    });
}

/// Enqueue `payload` onto `tx` while maintaining `queued_bytes` without an add-after-send race:
/// when `track` is true, `payload.len()` is added BEFORE `tx.send` (so a fast consumer thread
/// cannot subtract before the producer adds) and rolled back with saturating subtraction if
/// `tx.send` fails.
pub(crate) fn send_with_queued_bytes(
    tx: &std::sync::mpsc::Sender<Vec<u8>>,
    payload: Vec<u8>,
    queued_bytes: &std::sync::atomic::AtomicU64,
    track: bool,
) -> bool {
    use std::sync::atomic::Ordering;
    let payload_len = payload.len() as u64;
    if track {
        queued_bytes.fetch_add(payload_len, Ordering::Relaxed);
    }
    if tx.send(payload).is_ok() {
        true
    } else {
        if track {
            sub_queued_bytes(queued_bytes, payload_len);
        }
        false
    }
}

/// Account for one dequeued `payload` of `len` bytes on the consumer side when `track` is true.
#[inline]
pub(crate) fn note_dequeued_bytes(
    len: u64,
    queued_bytes: &std::sync::atomic::AtomicU64,
    track: bool,
) {
    if track {
        sub_queued_bytes(queued_bytes, len);
    }
}

/// Cheap RAM telemetry snapshot: `(seen_records, estimated_in_memory_bytes, last_touch_ms)`.
pub(crate) fn ram_telemetry_stats() -> (usize, u64, Option<u64>) {
    use std::sync::atomic::Ordering;
    let seen = TELEMETRY_SEEN_COUNT.load(Ordering::Relaxed);
    let queued = TELEMETRY_QUEUED_BYTES.load(Ordering::Relaxed);
    let est_seen_bytes = (seen as u64).saturating_mul(16);
    let raw_touch = TELEMETRY_LAST_TOUCH_MS.load(Ordering::Relaxed);
    (seen, est_seen_bytes.saturating_add(queued), (raw_touch > 0).then(|| raw_touch - 1))
}

/// A graphics pipeline's first use in this run: its entry (`encode`) goes to the file on a thread
/// of its own, not the title's.
pub(crate) fn note(payload: Vec<u8>) {
    use std::sync::atomic::Ordering;
    use std::sync::{mpsc, Mutex, OnceLock};
    // (a test does not write the user's file)
    if cfg!(test) {
        return;
    }
    let track = crate::ram_telemetry::enabled();
    static TX: OnceLock<Mutex<mpsc::Sender<Vec<u8>>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        let _ = std::thread::Builder::new().name("ucl-gfx-records".into()).spawn(move || {
            let track = crate::ram_telemetry::enabled();
            let (path, cap) = (path(), cap_bytes());
            let mut w = match Writer::open(&path, cap) {
                Ok(w) => w,
                Err(e) => {
                    crate::xlog_warn!("D3D12.X: {}: {e} – the graphics pipelines of this run are not prepared before the next", path.display());
                    if track {
                        while let Ok(dropped) = rx.try_recv() {
                            note_dequeued_bytes(dropped.len() as u64, &TELEMETRY_QUEUED_BYTES, true);
                        }
                    }
                    return;
                }
            };
            if track {
                TELEMETRY_SEEN_COUNT.store(w.count(), Ordering::Relaxed);
            }
            crate::xlog_info!("D3D12.X: graphics pipelines are recorded at their first use for the next run's preparation ({} from earlier runs)", w.count());
            for payload in rx.iter() {
                note_dequeued_bytes(payload.len() as u64, &TELEMETRY_QUEUED_BYTES, track);
                match w.add(&payload) {
                    Ok(Added::Full) => {
                        if track {
                            TELEMETRY_SEEN_COUNT.store(w.count(), Ordering::Relaxed);
                        }
                        crate::xlog_warn!("D3D12.X: the graphics pipeline records are at their cap of {} MB (UCL_GFX_RECORDS_MB): pipelines first used from here on are not prepared before the next run", cap >> 20);
                        // (the rest are dropped unread)
                        for dropped in rx.iter() {
                            note_dequeued_bytes(dropped.len() as u64, &TELEMETRY_QUEUED_BYTES, track);
                        }
                        return;
                    }
                    Ok(_) => {
                        if track {
                            TELEMETRY_SEEN_COUNT.store(w.count(), Ordering::Relaxed);
                            TELEMETRY_LAST_TOUCH_MS.store(
                                crate::ram_telemetry::now_ms().saturating_add(1),
                                Ordering::Relaxed,
                            );
                        }
                    }
                    Err(e) => {
                        crate::xlog_warn!("D3D12.X: {}: {e} – no more graphics pipelines are recorded in this run", path.display());
                        if track {
                            while let Ok(dropped) = rx.try_recv() {
                                note_dequeued_bytes(dropped.len() as u64, &TELEMETRY_QUEUED_BYTES, true);
                            }
                        }
                        return;
                    }
                }
            }
        });
        Mutex::new(tx)
    });
    if send_with_queued_bytes(&tx.lock().unwrap(), payload, &TELEMETRY_QUEUED_BYTES, track) && track {
        TELEMETRY_LAST_TOUCH_MS.store(
            crate::ram_telemetry::now_ms().saturating_add(1),
            Ordering::Relaxed,
        );
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    struct Directory(PathBuf);
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn directory(name: &str) -> Directory {
        let dir = std::env::temp_dir().join(format!("ucl-gfx-records-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Directory(dir)
    }

    /// A description with every field set to a value of its own (none its default), written out
    /// field by field here: a field `state` leaves out does not come back.
    fn described() -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
        let mut n = 0x10;
        let mut next = || {
            n += 3;
            n
        };
        let b = &mut d.BlendState;
        b.AlphaToCoverageEnable.0 = 1;
        b.IndependentBlendEnable.0 = 1;
        for rt in &mut b.RenderTarget {
            rt.BlendEnable.0 = 1;
            rt.LogicOpEnable.0 = 1;
            rt.SrcBlend.0 = next();
            rt.DestBlend.0 = next();
            rt.BlendOp.0 = next();
            rt.SrcBlendAlpha.0 = next();
            rt.DestBlendAlpha.0 = next();
            rt.BlendOpAlpha.0 = next();
            rt.LogicOp.0 = next();
            rt.RenderTargetWriteMask = next() as u8;
        }
        d.SampleMask = 0xfedc_ba98;
        let r = &mut d.RasterizerState;
        r.FillMode.0 = next();
        r.CullMode.0 = next();
        r.FrontCounterClockwise.0 = 1;
        r.DepthBias = -1234;
        r.DepthBiasClamp = -0.25;
        r.SlopeScaledDepthBias = 3.5;
        r.DepthClipEnable.0 = 1;
        r.MultisampleEnable.0 = 1;
        r.AntialiasedLineEnable.0 = 1;
        r.ForcedSampleCount = 8;
        r.ConservativeRaster.0 = 1;
        let z = &mut d.DepthStencilState;
        z.DepthEnable.0 = 1;
        z.DepthWriteMask.0 = 1;
        z.DepthFunc.0 = next();
        z.StencilEnable.0 = 1;
        z.StencilReadMask = 0x3c;
        z.StencilWriteMask = 0xc3;
        for face in [&mut z.FrontFace, &mut z.BackFace] {
            face.StencilFailOp.0 = next();
            face.StencilDepthFailOp.0 = next();
            face.StencilPassOp.0 = next();
            face.StencilFunc.0 = next();
        }
        d.IBStripCutValue.0 = 2;
        d.PrimitiveTopologyType.0 = 3;
        d.NumRenderTargets = 7;
        for f in &mut d.RTVFormats {
            *f = DXGI_FORMAT(next());
        }
        d.DSVFormat = DXGI_FORMAT(next());
        d.SampleDesc.Count = 4;
        d.SampleDesc.Quality = 9;
        d.NodeMask = 0x5;
        d.Flags.0 = 1;
        d
    }

    fn pipeline(payload: &[u8]) -> Record {
        match decode(payload) {
            Some(Entry::Pipeline(r)) => r,
            _ => panic!("not a pipeline entry"),
        }
    }

    #[test]
    fn classic_depth_bounds_record_keeps_version_one_state() {
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
        let mut bytes = unsafe { encode(7, [9, 0, 0, 0, 0], &desc) };
        assert!(!pipeline(&bytes).depth_bounds);
        bytes[0] = DEPTH_BOUNDS_PIPELINE;
        let record = pipeline(&bytes);
        assert!(record.depth_bounds);
        assert_eq!(record.shaders, [9, 0, 0, 0, 0]);
        assert_eq!(record.key, 7);
        bytes.pop();
        assert!(decode(&bytes).is_none());
    }

    /// A description comes back with every field (as the key of its translated pipeline's driver
    /// blob sees them), its input layout and its shaders' keys.
    #[test]
    fn a_description_comes_back_as_it_was_written() {
        let names = [CString::new("POSITION").unwrap(), CString::new("TEXCOORD").unwrap()];
        let elems = [
            D3D12_INPUT_ELEMENT_DESC { SemanticName: windows::core::PCSTR(names[0].as_ptr().cast()), SemanticIndex: 0, Format: DXGI_FORMAT(6), InputSlot: 0, AlignedByteOffset: 0, InputSlotClass: D3D12_INPUT_CLASSIFICATION(0), InstanceDataStepRate: 0 },
            D3D12_INPUT_ELEMENT_DESC { SemanticName: windows::core::PCSTR(names[1].as_ptr().cast()), SemanticIndex: 3, Format: DXGI_FORMAT(16), InputSlot: 2, AlignedByteOffset: u32::MAX, InputSlotClass: D3D12_INPUT_CLASSIFICATION(1), InstanceDataStepRate: 7 },
        ];
        let mut d = described();
        d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elems.as_ptr(), NumElements: 2 };
        let shaders = [11, 22, 0, 0, 55];
        let payload = unsafe { encode(0xabcd_ef01, shaders, &d) };
        assert!(payload.len() < 400, "{} bytes", payload.len());
        let r = pipeline(&payload);
        assert_eq!((r.key, r.shaders), (0xabcd_ef01, shaders));
        let (vs, ps, gs) = (b"vs".as_slice(), b"pixel".as_slice(), b"g".as_slice());
        let back = r.desc([Some(vs), Some(ps), None, None, Some(gs)]);
        let key = |d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC| unsafe { super::super::real::graphics_blob_key(d, b"dxil", None, None, &[]) };
        assert_eq!(key(&back), key(&d), "the state and the input layout");
        assert_ne!(key(&back), key(&described()), "(the input layout is in the key)");
        assert_eq!(unsafe { encode(0xabcd_ef01, shaders, &back) }, payload);
        assert_eq!((back.VS.BytecodeLength, back.PS.BytecodeLength, back.DS.BytecodeLength, back.GS.BytecodeLength), (2, 5, 0, 1));
        assert!(back.pRootSignature.is_none());
        // a description without an input layout
        let plain = unsafe { encode(1, [1, 0, 0, 0, 0], &described()) };
        let back = pipeline(&plain).desc([None; 5]);
        assert_eq!((back.InputLayout.NumElements, back.InputLayout.pInputElementDescs.is_null()), (0, true));
        assert_eq!(key(&back), key(&described()));
    }

    #[test]
    fn a_shader_entry_and_a_damaged_payload() {
        match decode(&shader_entry(0x77, b"code")) {
            Some(Entry::Shader(k, b)) => assert_eq!((k, b.as_slice()), (0x77, b"code".as_slice())),
            _ => panic!("not a shader entry"),
        }
        let payload = unsafe { encode(9, [9, 0, 0, 0, 0], &described()) };
        assert!(decode(&payload[..payload.len() - 1]).is_none(), "cut short");
        assert!(decode(&[payload.as_slice(), &[0]].concat()).is_none(), "a byte too many");
        assert!(decode(&[u8::MAX, 0, 0, 0, 0, 0, 0, 0, 0]).is_none(), "another kind of entry");
    }

    #[test]
    fn a_mesh_entry_preserves_moved_shader_slot_order_and_state() {
        let layout = [
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS,
        ].map(|kind| kind.0 as u32);
        let shaders = [0x13, 0x27];
        let mut desc = described();
        let ps = b"pixel";
        desc.PS = D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() };
        let payload = encode_mesh(0x1234, shaders, &layout, &desc, false).unwrap();
        let Some(Entry::MeshPipeline(record)) = decode(&payload) else { panic!("expected a mesh entry") };
        assert_eq!((record.key, record.shaders), (0x1234, shaders));
        assert_eq!(record.layout, layout);
        assert_eq!(record.state().RasterizerState.DepthBias, desc.RasterizerState.DepthBias);
        assert_eq!(record.state().RTVFormats, desc.RTVFormats);
        assert!(record.state().PS.pShaderBytecode.is_null());
        assert_eq!(encode_mesh(record.key, record.shaders, &record.layout, record.state(), record.depth_bounds).unwrap(), payload);
    }

    #[test]
    fn quad_mask_mesh_history_keeps_both_recipes_for_one_shader_set() {
        let dir = directory("quad-mesh");
        let path = dir.0.join("job.bin");
        for ms in [24, 25] {
            let base = encode_mesh(17, [2, 3], &[0, ms, 2, 21, 15], &described(), true).unwrap();
            assert!(masked_use(&base).is_none());
            assert!(masked_mesh(base.clone(), MeshPath::Base).is_none());
            let mut writer = Writer::open(&path, u64::MAX).unwrap();
            assert_eq!(writer.add(&base).unwrap(), Added::New);
            for path in [MeshPath::DirectMask, MeshPath::TwoPassMask] {
                let variant = masked_mesh(base.clone(), path).unwrap();
                assert_ne!(payload_key(&base), payload_key(&variant));
                assert_eq!(payload_shader_set_key(&variant), Some(17));
                assert_eq!(&base[1..], &variant[1..]);
                assert!(matches!(masked_use(&variant), Some(super::super::pso_manifest::Event::Use {
                    key: 17, compute: false, ready: false, recipe: Some(id),
                }) if id == payload_key(&variant)));
                assert_eq!(writer.add(&variant).unwrap(), Added::New);
                assert_eq!(writer.add(&variant).unwrap(), Added::Known);
            }
        }
        let history = read_history_payloads(&path).unwrap();
        let job = read_job(&path).unwrap();
        assert_eq!((history.len(), job.len()), (6, 6));
        for (i, (key, entry)) in job.into_iter().enumerate() {
            let Entry::MeshPipeline(record) = entry else { panic!("mesh expected") };
            assert_eq!(key, payload_key(&history[i]));
            assert_eq!(record.path, [MeshPath::Base, MeshPath::DirectMask, MeshPath::TwoPassMask][i % 3]);
            assert_eq!(record.shaders, [2, 3]);
            assert!(record.depth_bounds);
        }
    }

    #[test]
    fn quad_mask_mesh_requires_a_complete_recipe_and_pixel_shader() {
        for path in [MeshPath::DirectMask, MeshPath::TwoPassMask] {
            assert!(masked_mesh(shader_entry(1, b"example"), path).is_none());
            assert!(masked_mesh(encode_mesh(1, [1, 0], &[25, 2], &described(), false).unwrap(), path).is_none());
            let mut payload = encode_mesh(1, [1, 2], &[25, 2], &described(), false).unwrap();
            assert!(masked_mesh(masked_mesh(payload.clone(), path).unwrap(), path).is_none());
            payload.pop();
            assert!(masked_mesh(payload, path).is_none());
        }
    }

    #[test]
    fn mesh_entries_require_supported_unique_layout_and_exact_payload() {
        let ms = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32;
        let moved = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0 as u32;
        let ps = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0 as u32;
        let input = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 as u32;
        let d = described();
        let stream_output = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT.0 as u32;
        for layout in [vec![], vec![ms, moved], vec![ms, ms], vec![ms, ps, ps], vec![ms, stream_output], vec![ms, 11, 21]] {
            assert!(encode_mesh(1, [1, 0], &layout, &d, false).is_none(), "unsupported layout {layout:?}");
        }
        assert!(encode_mesh(1, [1, 2], &[ms], &d, false).is_none());
        assert!(encode_mesh(1, [0, 0], &[ms], &d, false).is_none());
        let payload = encode_mesh(1, [1, 0], &[ms], &d, false).unwrap();
        assert!(decode(&payload[..payload.len() - 1]).is_none());
        assert!(decode(&[payload.as_slice(), &[0]].concat()).is_none());

        let count_at = 1 + 3 * std::mem::size_of::<u64>();
        let mut invalid = payload.clone();
        invalid[count_at] = MAX_MESH_LAYOUT as u8 + 1;
        assert!(decode(&invalid).is_none());
        invalid[count_at] = 1;
        invalid[count_at + 1] = input as u8;
        assert!(decode(&invalid).is_none());
        let state_at = count_at + 2;
        let overlong = [&payload[..state_at], &[0x81, 0], &payload[state_at + 1..]].concat();
        assert!(decode(&overlong).is_none());
    }

    #[test]
    fn mesh_bounds_and_empty_subobjects_survive_the_worker_job() {
        let layout = [0, 25, 2, 3, 4, 5, 8, 9, 10, 21, 17, 12, 14, 15, 16];
        let desc = described();
        for bounds in [false, true] {
            let job = encode_mesh(1, [1, 0], &layout, &desc, bounds).unwrap();
            let Some(Entry::MeshPipeline(record)) = decode(&job) else { panic!("mesh record missing") };
            assert_eq!(record.layout, layout);
            assert_eq!(record.depth_bounds, bounds);
            assert_eq!(record.shaders, [1, 0]);
            let state = depth_stencil1(&record.state().DepthStencilState, record.depth_bounds);
            assert_eq!(state.BackFace, desc.DepthStencilState.BackFace);
            assert_eq!(state.DepthBoundsTestEnable.as_bool(), bounds);
            assert!(decode(&job[..job.len() - 1]).is_none());
            let mut bad = job; *bad.last_mut().unwrap() = 2;
            assert!(decode(&bad).is_none());
        }
        assert!(encode_mesh(1, [1, 0], &[25, 11], &desc, true).is_none());
    }

    #[test]
    fn complete_jobs_reject_damaged_or_unknown_entries() {
        let dir = directory("complete-job");
        let path = dir.0.join("job.bin");
        assert!(read_job(&path).is_err());
        {
            let mut writer = Writer::open(&path, u64::MAX).unwrap();
            writer.add(&shader_entry(5, b"shader")).unwrap();
        }
        assert_eq!(read_job(&path).unwrap().len(), 1);
        let original = std::fs::read(&path).unwrap();
        std::fs::write(&path, [&original[..], &[1, 2]].concat()).unwrap();
        assert!(read_job(&path).is_err());
        assert_eq!(read(&path).len(), 1);
        std::fs::write(&path, original).unwrap();
        Writer::open(&path, u64::MAX).unwrap().add(&[0xff]).unwrap();
        assert!(read_job(&path).is_err());
    }

    #[test]
    fn history_reader_keeps_verified_entries_after_an_incomplete_final_append() {
        let dir = directory("history-tail");
        let path = dir.0.join("history.bin");
        let first = shader_entry(5, b"shader");
        let mut writer = Writer::open(&path, u64::MAX).unwrap();
        writer.add(&first).unwrap();
        drop(writer);
        let original = std::fs::read(&path).unwrap();
        let mut writer = Writer::open(&path, u64::MAX).unwrap();
        writer.add(&shader_entry(6, b"next")).unwrap();
        drop(writer);
        let complete = std::fs::read(&path).unwrap();
        let second = &complete[original.len()..];
        for tail in [&second[..3], &second[..second.len() - 2]] {
            std::fs::write(&path, [original.as_slice(), tail].concat()).unwrap();
            assert_eq!(read_history_payloads(&path).unwrap(), vec![first.clone()]);
            assert!(read_job(&path).is_err(), "worker jobs still require whole frames");
        }
        let mut corrupt = original;
        corrupt[HEADER + 8] ^= 1;
        std::fs::write(&path, corrupt).unwrap();
        assert!(read_history_payloads(&path).is_err(), "a complete but corrupt frame is not a torn append");
        std::fs::write(&path, &complete).unwrap();
        Writer::open(&path, u64::MAX).unwrap().add(&[0xff]).unwrap();
        assert_eq!(read_history_payloads(&path).unwrap(), vec![first, shader_entry(6, b"next")]);
        assert!(read_job(&path).is_err(), "an unsupported worker entry remains an error");
    }

    #[test]
    fn legacy_pipeline_and_mesh_entries_share_version_one_history() {
        let dir = directory("mesh-version-one");
        let path = dir.0.join("records.bin");
        let legacy = unsafe { encode(3, [3, 0, 0, 0, 0], &described()) };
        let shader = shader_entry(5, b"mesh");
        let mesh = encode_mesh(5, [5, 0], &[D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32], &described(), false).unwrap();
        let mut writer = Writer::open(&path, 1 << 20).unwrap();
        writer.add(&legacy).unwrap();
        writer.add(&mesh).unwrap();
        writer.add(&shader).unwrap();
        drop(writer);
        assert_eq!(&std::fs::read(&path).unwrap()[8..HEADER], &1u32.to_le_bytes());
        assert_eq!(read(&path), vec![legacy.clone(), mesh.clone(), shader.clone()]);
        assert_eq!(pipeline(&legacy).key, 3);
        assert!(matches!(decode(&mesh), Some(Entry::MeshPipeline(_))));
        assert!(matches!(decode(&shader), Some(Entry::Shader(5, _))));
    }

    /// Written, read back in order, each entry once; a file cut short in its last entry keeps the
    /// ones before it and the writer goes on after them.
    #[test]
    fn entries_are_written_once_and_read_back() {
        let dir = directory("round");
        let p = dir.0.join("cache").join("records.bin");
        let a = unsafe { encode(1, [1, 0, 0, 0, 0], &described()) };
        let b = shader_entry(2, b"shader");
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!(w.add(&a).unwrap(), Added::New);
        assert_eq!(w.add(&b).unwrap(), Added::New);
        assert_eq!(w.add(&a).unwrap(), Added::Known);
        drop(w);
        assert_eq!(read(&p), vec![a.clone(), b.clone()]);
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!((w.count(), w.add(&b).unwrap()), (2, Added::Known), "known from the file");
        drop(w);
        // a run cut short in its third entry
        let whole = std::fs::read(&p).unwrap();
        std::fs::write(&p, [whole.as_slice(), &[40, 0, 0, 0, 1, 2]].concat()).unwrap();
        assert_eq!(read(&p), vec![a.clone(), b.clone()]);
        let c = shader_entry(3, b"another");
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!(w.add(&c).unwrap(), Added::New);
        drop(w);
        assert_eq!(read(&p), vec![a.clone(), b.clone(), c.clone()]);
        // a damaged entry ends the file there
        let mut bytes = std::fs::read(&p).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&p, &bytes).unwrap();
        assert_eq!(read(&p), vec![a, b]);
    }

    /// A file of another version (or no file of records at all) is read as none, and the writer
    /// starts it again.
    #[test]
    fn a_file_of_another_version_is_passed_over() {
        let dir = directory("version");
        let p = dir.0.join("records.bin");
        let a = shader_entry(5, b"five");
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        w.add(&a).unwrap();
        drop(w);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[8..12].copy_from_slice(&(VERSION + 1).to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();
        assert!(read(&p).is_empty());
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!((w.count(), w.add(&a).unwrap()), (0, Added::New));
        drop(w);
        assert_eq!(read(&p), vec![a.clone()]);
        assert_eq!(&std::fs::read(&p).unwrap()[8..12], &VERSION.to_le_bytes());
        std::fs::write(&p, b"not records").unwrap();
        assert!(read(&p).is_empty());
        assert!(read(&dir.0.join("none.bin")).is_empty());
    }

    /// An entry that would take the file past its cap is not written, nor any after it.
    #[test]
    fn the_file_stops_at_its_cap() {
        assert_eq!(cap_of(None), 64 << 20);
        assert_eq!(cap_of(Some(" 2 ")), 2 << 20);
        assert_eq!(cap_of(Some("lots")), 64 << 20);
        let dir = directory("cap");
        let p = dir.0.join("records.bin");
        let (a, b, small) = (shader_entry(1, &[1; 40]), shader_entry(2, &[2; 40]), shader_entry(3, &[]));
        // (room for `small` after `a`, not for `b`)
        let cap = (HEADER + 8 + a.len() + 8 + small.len()) as u64;
        let mut w = Writer::open(&p, cap).unwrap();
        assert_eq!(w.add(&a).unwrap(), Added::New);
        assert_eq!(w.add(&b).unwrap(), Added::Full);
        assert_eq!(w.add(&small).unwrap(), Added::Full, "nothing after the cap was hit");
        assert_eq!(w.add(&a).unwrap(), Added::Known);
        drop(w);
        assert_eq!(read(&p), vec![a]);
        assert!(std::fs::metadata(&p).unwrap().len() <= cap);
    }

    #[test]
    fn varints_round_trip() {
        for v in [0u64, 1, 0x7f, 0x80, 0x3fff, 0x4000, u32::MAX as u64, u64::MAX] {
            let mut out = Vec::new();
            put_var(&mut out, v);
            let mut r = Reader(&out);
            assert_eq!(r.var(), Some(v));
            assert!(r.0.is_empty());
        }
        assert_eq!(Reader(&[0x80]).var(), None, "cut short");
    }

    #[test]
    fn legacy_xclgfxp_v1_header_reads_cleanly_and_writer_upgrades_to_uclgfxp() {
        let dir = directory("legacy-xclgfxp");
        let path = dir.0.join("used-graphics-pipelines-lockhart.bin");
        let legacy = unsafe { encode(3, [3, 0, 0, 0, 0], &described()) };
        let mesh = encode_mesh(
            5,
            [5, 0],
            &[D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32],
            &described(),
            false,
        )
        .unwrap();
        let ds1 = depth_stencil1(&described().DepthStencilState, true);
        let ds1_bytes = unsafe {
            std::slice::from_raw_parts(&ds1 as *const _ as *const u8, std::mem::size_of_val(&ds1))
        };
        let stream = encode_graphics_stream(
            7,
            [7, 11, 0, 0, 0],
            &[(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32, ds1_bytes)],
            &[],
            None,
        )
        .unwrap();
        {
            let mut w = Writer::open(&path, 1 << 20).unwrap();
            assert_eq!(w.add(&legacy).unwrap(), Added::New);
            assert_eq!(w.add(&mesh).unwrap(), Added::New);
            assert_eq!(w.add(&stream).unwrap(), Added::New);
        }
        // Rewrite only the 8-byte magic to legacy `XCLGFXP\0` (keeping VERSION = 1).
        let mut disk = std::fs::read(&path).unwrap();
        assert_eq!(&disk[..8], MAGIC);
        disk[..8].copy_from_slice(LEGACY_MAGIC);
        std::fs::write(&path, &disk).unwrap();

        assert_eq!(read(&path), vec![legacy.clone(), mesh.clone(), stream.clone()]);
        assert_eq!(read_history_payloads(&path).unwrap(), vec![legacy.clone(), mesh.clone(), stream.clone()]);
        assert_eq!(read_job(&path).unwrap().len(), 3);

        // Opening a Writer keeps all legacy entries and upgrades the header magic to `UCLGFXP\0`.
        let extra = shader_entry(9, b"extra");
        {
            let mut w = Writer::open(&path, 1 << 20).unwrap();
            assert_eq!(w.count(), 3);
            assert_eq!(w.add(&legacy).unwrap(), Added::Known);
            assert_eq!(w.add(&stream).unwrap(), Added::Known);
            assert_eq!(w.add(&extra).unwrap(), Added::New);
        }
        let upgraded = std::fs::read(&path).unwrap();
        assert_eq!(&upgraded[..HEADER], &header());
        assert_eq!(read(&path), vec![legacy, mesh, stream, extra]);

        // Legacy magic with an unknown version is still rejected.
        let mut wrong_ver = upgraded;
        wrong_ver[..8].copy_from_slice(LEGACY_MAGIC);
        wrong_ver[8..12].copy_from_slice(&(VERSION + 1).to_le_bytes());
        std::fs::write(&path, &wrong_ver).unwrap();
        assert!(read(&path).is_empty());
        assert!(read_history_payloads(&path).is_err());
    }

    #[test]
    fn graphics_stream_record_round_trips_depth_bounds_input_layout_and_view_instancing() {
        let make_subobjects = |pad: u8| {
            let mut ds1_raw = [pad; std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC1>()];
            let ds1 = D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                StencilEnable: true.into(),
                StencilReadMask: 0xAA,
                StencilWriteMask: 0x55,
                FrontFace: described().DepthStencilState.FrontFace,
                BackFace: described().DepthStencilState.BackFace,
                DepthBoundsTestEnable: true.into(),
            };
            unsafe {
                std::ptr::write_unaligned(ds1_raw.as_mut_ptr().cast(), ds1);
            }
            let pad_start = std::mem::offset_of!(D3D12_DEPTH_STENCIL_DESC1, StencilWriteMask) + 1;
            let pad_end = std::mem::offset_of!(D3D12_DEPTH_STENCIL_DESC1, FrontFace);
            ds1_raw[pad_start..pad_end].fill(pad);

            let mut blend_raw = [pad; std::mem::size_of::<D3D12_BLEND_DESC>()];
            let mut blend = D3D12_BLEND_DESC::default();
            blend.RenderTarget[0].BlendEnable = true.into();
            blend.RenderTarget[0].RenderTargetWriteMask = 0xF;
            blend.RenderTarget[4].RenderTargetWriteMask = pad; // unused when IndependentBlendEnable == false
            unsafe {
                std::ptr::write_unaligned(blend_raw.as_mut_ptr().cast(), blend);
            }
            let rt_base = std::mem::offset_of!(D3D12_BLEND_DESC, RenderTarget);
            let mask_end = std::mem::offset_of!(D3D12_RENDER_TARGET_BLEND_DESC, RenderTargetWriteMask) + 1;
            let rt_size = std::mem::size_of::<D3D12_RENDER_TARGET_BLEND_DESC>();
            blend_raw[rt_base + mask_end..rt_base + rt_size].fill(pad);

            let mut rt = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
            rt.RTFormats[0] = DXGI_FORMAT(28);
            rt.RTFormats[5] = DXGI_FORMAT(i32::from(pad)); // unused slot
            let rt_raw = unsafe {
                std::slice::from_raw_parts(&rt as *const _ as *const u8, std::mem::size_of_val(&rt))
            }
            .to_vec();

            let r2 = D3D12_RASTERIZER_DESC2 {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthBias: -1.5,
                LineRasterizationMode: D3D12_LINE_RASTERIZATION_MODE_QUADRILATERAL_NARROW,
                DepthClipEnable: true.into(),
                ..Default::default()
            };
            let r2_raw = unsafe {
                std::slice::from_raw_parts(&r2 as *const _ as *const u8, std::mem::size_of_val(&r2))
            }
            .to_vec();

            (ds1_raw.to_vec(), blend_raw.to_vec(), rt_raw, r2_raw)
        };

        let inputs = [
            StreamInput {
                semantic_name: Some(b"POSITION"),
                semantic_index: 0,
                format: 6,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            StreamInput {
                semantic_name: Some(b"TEXCOORD"),
                semantic_index: 3,
                format: 16,
                input_slot: 1,
                aligned_byte_offset: u32::MAX,
                input_slot_class: 1,
                instance_data_step_rate: 2,
            },
            StreamInput {
                semantic_name: None,
                semantic_index: 0,
                format: 28,
                input_slot: 2,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ];
        let vi_locs = [(0u32, 0u32), (1, 2)];
        let vi = Some((D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING, vi_locs.as_slice()));
        let shaders = [0x1111, 0x2222, 0, 0, 0];

        let (ds1_a, blend_a, rt_a, r2_a) = make_subobjects(0xAA);
        let (ds1_b, blend_b, rt_b, r2_b) = make_subobjects(0x55);
        let payload_a = encode_graphics_stream(
            0x9999,
            shaders,
            &[(28, &r2_a), (21, &ds1_a), (8, &blend_a), (15, &rt_a)],
            &inputs,
            vi,
        )
        .expect("encode graphics stream A");
        let payload_b = encode_graphics_stream(
            0x9999,
            shaders,
            &[(8, &blend_b), (15, &rt_b), (21, &ds1_b), (28, &r2_b)],
            &inputs,
            vi,
        )
        .expect("encode graphics stream B");
        assert_eq!(payload_a, payload_b, "subobject order and padding bytes must normalize identically");
        assert_eq!(payload_shader_set_key(&payload_a), Some(0x9999));

        let Some(Entry::GraphicsStream(rec)) = decode(&payload_a) else {
            panic!("expected Entry::GraphicsStream");
        };
        assert_eq!(rec.key, 0x9999);
        assert_eq!(rec.shaders, shaders);
        assert_eq!(rec.subobjects.iter().map(|(ty, _)| *ty).collect::<Vec<_>>(), vec![8, 15, 21, 28]);

        let got_ds1: D3D12_DEPTH_STENCIL_DESC1 = unsafe {
            std::ptr::read_unaligned(rec.subobjects.iter().find(|(ty, _)| *ty == 21).unwrap().1.as_ptr().cast())
        };
        assert!(got_ds1.DepthBoundsTestEnable.as_bool());
        assert_eq!((got_ds1.StencilReadMask, got_ds1.StencilWriteMask), (0xAA, 0x55));

        let got_r2: D3D12_RASTERIZER_DESC2 = unsafe {
            std::ptr::read_unaligned(rec.subobjects.iter().find(|(ty, _)| *ty == 28).unwrap().1.as_ptr().cast())
        };
        assert_eq!(got_r2.DepthBias, -1.5);
        assert_eq!(got_r2.LineRasterizationMode, D3D12_LINE_RASTERIZATION_MODE_QUADRILATERAL_NARROW);

        let il = rec.input_layout().expect("input layout");
        assert_eq!(il.NumElements, 3);
        let elems = unsafe { std::slice::from_raw_parts(il.pInputElementDescs, il.NumElements as usize) };
        assert_eq!(unsafe { std::ffi::CStr::from_ptr(elems[0].SemanticName.0.cast()).to_bytes() }, b"POSITION");
        assert_eq!(unsafe { std::ffi::CStr::from_ptr(elems[1].SemanticName.0.cast()).to_bytes() }, b"TEXCOORD");
        assert_eq!((elems[1].SemanticIndex, elems[1].Format.0, elems[1].InputSlot, elems[1].InstanceDataStepRate), (3, 16, 1, 2));
        assert!(elems[2].SemanticName.0.is_null());
        assert_eq!((elems[2].Format.0, elems[2].InputSlot), (28, 2));

        let got_vi = rec.view_instancing().expect("view instancing");
        assert_eq!(got_vi.ViewInstanceCount, 2);
        assert_eq!(got_vi.Flags, D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING);
        let got_locs = unsafe { std::slice::from_raw_parts(got_vi.pViewInstanceLocations, got_vi.ViewInstanceCount as usize) };
        assert_eq!((got_locs[0].ViewportArrayIndex, got_locs[0].RenderTargetArrayIndex), (0, 0));
        assert_eq!((got_locs[1].ViewportArrayIndex, got_locs[1].RenderTargetArrayIndex), (1, 2));

        // Truncated or extra-byte payloads and invalid encodings fail closed.
        assert!(decode(&payload_a[..payload_a.len() - 1]).is_none());
        assert!(decode(&[payload_a.as_slice(), &[0]].concat()).is_none());
        assert!(encode_graphics_stream(0, shaders, &[], &[], None).is_none());
        assert!(encode_graphics_stream(1, [0, 2, 0, 0, 0], &[], &[], None).is_none());
        assert!(encode_graphics_stream(1, [1, 0, 3, 0, 0], &[], &[], None).is_none());
        assert!(encode_graphics_stream(1, shaders, &[(21, &ds1_a), (21, &ds1_a)], &[], None).is_none());
        let ds0 = [0u8; std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC>()];
        assert!(encode_graphics_stream(1, shaders, &[(11, &ds0), (21, &ds1_a)], &[], None).is_none());
    }
}

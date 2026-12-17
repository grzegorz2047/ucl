//! Opt-in replayable PSO recipe recorder (`UCL_PSO_RECIPE_DUMP=<dir|1>`, DEFAULT-OFF).
//!
//! When unset, `enabled()` is a single `OnceLock` check returning `false` with zero heap
//! allocations, locks, or disk I/O. When enabled, captures un-mutated guest pipeline descriptors
//! (`Compute`, `LegacyGraphics`, and `Stream`) and persists content-addressed shader blobs
//! (`shaders/<key:016x>.bin`), compact binary `UCLRCP01` recipes (`recipes/<id:016x>.rcp`), and
//! append-only flushed compile telemetry (`events.jsonl`: `start` before entering the driver,
//! `finish` after returning, and `variant` for secondary pipelines) so `ucl prewarm-recipes <dir>`
//! can replay exact driver compiles offline into the normal driver-blob cache.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use super::sharded::Sharded;

pub(crate) const MAGIC: &[u8; 8] = b"UCLRCP01";
pub(crate) const GFX_DESC_SIZE: usize = 0x290;

const _: () = assert!(std::mem::size_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>() == GFX_DESC_SIZE);

const TAG_COMPUTE: u8 = 1;
const TAG_LEGACY_GRAPHICS: u8 = 2;
const TAG_STREAM: u8 = 3;

const SUB_TAG_SHADER: u8 = 1;
const SUB_TAG_STREAM_OUTPUT: u8 = 2;
const SUB_TAG_INPUT_LAYOUT: u8 = 3;
const SUB_TAG_VIEW_INSTANCING: u8 = 4;
const SUB_TAG_RAW: u8 = 5;

const MAX_INPUT_ELEMENTS: usize = 64;
const MAX_SEMANTIC_NAME_LEN: usize = 256;
const MAX_SO_ENTRIES: usize = 128;
const MAX_SO_STRIDES: usize = 4;
const MAX_SUBOBJECTS: usize = 64;
const MAX_SUBOBJECT_PAYLOAD: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RecipeKind {
    Compute,
    LegacyGraphics,
    Stream,
}

impl RecipeKind {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::LegacyGraphics => "legacy_graphics",
            Self::Stream => "stream",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum VariantKind {
    IndirectWhole,
    RemapFallback,
    QuadSampleMask,
}

impl VariantKind {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::IndirectWhole => "indirect_whole",
            Self::RemapFallback => "remap_fallback",
            Self::QuadSampleMask => "quad_sample_mask",
        }
    }

    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "indirect_whole" => Some(Self::IndirectWhole),
            "remap_fallback" => Some(Self::RemapFallback),
            "quad_sample_mask" => Some(Self::QuadSampleMask),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InputElementRecipe {
    pub(crate) semantic_name: Option<Vec<u8>>,
    pub(crate) semantic_index: u32,
    pub(crate) format: i32,
    pub(crate) input_slot: u32,
    pub(crate) aligned_byte_offset: u32,
    pub(crate) input_slot_class: i32,
    pub(crate) instance_data_step_rate: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SoDeclRecipe {
    pub(crate) stream: u32,
    pub(crate) semantic_name: Option<Vec<u8>>,
    pub(crate) semantic_index: u32,
    pub(crate) start_component: u8,
    pub(crate) component_count: u8,
    pub(crate) output_slot: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StreamOutputRecipe {
    pub(crate) entries: Vec<SoDeclRecipe>,
    pub(crate) strides: Vec<u32>,
    pub(crate) rasterized_stream: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ViewInstancingRecipe {
    pub(crate) flags: i32,
    pub(crate) locations: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StreamSubobjectRecipe {
    Shader { ty: u32, shader_key: Option<u64> },
    StreamOutput(StreamOutputRecipe),
    InputLayout(Vec<InputElementRecipe>),
    ViewInstancing(ViewInstancingRecipe),
    Raw { ty: u32, payload: Vec<u8> },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Recipe {
    Compute {
        cs_key: u64,
        flags: i32,
        node_mask: u32,
    },
    LegacyGraphics {
        raw_desc: [u8; GFX_DESC_SIZE],
        inputs: Vec<InputElementRecipe>,
        stream_output: Option<StreamOutputRecipe>,
        stage_keys: [Option<u64>; 5],
    },
    Stream {
        subobjects: Vec<StreamSubobjectRecipe>,
    },
}

impl Recipe {
    pub(crate) fn kind(&self) -> RecipeKind {
        match self {
            Self::Compute { .. } => RecipeKind::Compute,
            Self::LegacyGraphics { .. } => RecipeKind::LegacyGraphics,
            Self::Stream { .. } => RecipeKind::Stream,
        }
    }

    pub(crate) fn shader_keys(&self) -> Vec<u64> {
        let mut keys = Vec::new();
        let mut push_unique = |k: u64| {
            if !keys.contains(&k) {
                keys.push(k);
            }
        };
        match self {
            Self::Compute { cs_key, .. } => push_unique(*cs_key),
            Self::LegacyGraphics { stage_keys, .. } => {
                for key in stage_keys.iter().flatten() {
                    push_unique(*key);
                }
            }
            Self::Stream { subobjects } => {
                for sub in subobjects {
                    if let StreamSubobjectRecipe::Shader { shader_key: Some(key), .. } = sub {
                        push_unique(*key);
                    }
                }
            }
        }
        keys
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(MAGIC);
        match self {
            Self::Compute { cs_key, flags, node_mask } => {
                out.push(TAG_COMPUTE);
                out.extend_from_slice(&cs_key.to_le_bytes());
                out.extend_from_slice(&flags.to_le_bytes());
                out.extend_from_slice(&node_mask.to_le_bytes());
            }
            Self::LegacyGraphics {
                raw_desc,
                inputs,
                stream_output,
                stage_keys,
            } => {
                out.push(TAG_LEGACY_GRAPHICS);
                out.extend_from_slice(raw_desc);
                for key in stage_keys {
                    encode_opt_u64(&mut out, *key);
                }
                encode_inputs(&mut out, inputs);
                match stream_output {
                    Some(so) => {
                        out.push(1);
                        encode_stream_output(&mut out, so);
                    }
                    None => out.push(0),
                }
            }
            Self::Stream { subobjects } => {
                out.push(TAG_STREAM);
                out.extend_from_slice(&(subobjects.len() as u32).to_le_bytes());
                for sub in subobjects {
                    match sub {
                        StreamSubobjectRecipe::Shader { ty, shader_key } => {
                            out.push(SUB_TAG_SHADER);
                            out.extend_from_slice(&ty.to_le_bytes());
                            encode_opt_u64(&mut out, *shader_key);
                        }
                        StreamSubobjectRecipe::StreamOutput(so) => {
                            out.push(SUB_TAG_STREAM_OUTPUT);
                            encode_stream_output(&mut out, so);
                        }
                        StreamSubobjectRecipe::InputLayout(inputs) => {
                            out.push(SUB_TAG_INPUT_LAYOUT);
                            encode_inputs(&mut out, inputs);
                        }
                        StreamSubobjectRecipe::ViewInstancing(vi) => {
                            out.push(SUB_TAG_VIEW_INSTANCING);
                            out.extend_from_slice(&vi.flags.to_le_bytes());
                            out.extend_from_slice(&(vi.locations.len() as u32).to_le_bytes());
                            for &(vp, rt) in &vi.locations {
                                out.extend_from_slice(&vp.to_le_bytes());
                                out.extend_from_slice(&rt.to_le_bytes());
                            }
                        }
                        StreamSubobjectRecipe::Raw { ty, payload } => {
                            out.push(SUB_TAG_RAW);
                            out.extend_from_slice(&ty.to_le_bytes());
                            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                            out.extend_from_slice(payload);
                        }
                    }
                }
            }
        }
        let csum = crate::gpu::shader::fnv64(&out);
        out.extend_from_slice(&csum.to_le_bytes());
        out
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < MAGIC.len() + 1 + 8 {
            return Err("truncated recipe header".into());
        }
        if &bytes[..MAGIC.len()] != MAGIC {
            return Err("invalid recipe magic".into());
        }
        let body = &bytes[..bytes.len() - 8];
        let expected_csum = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap());
        let actual_csum = crate::gpu::shader::fnv64(body);
        if actual_csum != expected_csum {
            return Err("recipe checksum mismatch".into());
        }
        let mut r = Reader::new(&body[MAGIC.len()..]);
        let tag = r.u8()?;
        let recipe = match tag {
            TAG_COMPUTE => {
                let cs_key = r.u64()?;
                let flags = r.i32()?;
                let node_mask = r.u32()?;
                Self::Compute { cs_key, flags, node_mask }
            }
            TAG_LEGACY_GRAPHICS => {
                let raw_slice = r.bytes(GFX_DESC_SIZE)?;
                let mut raw_desc = [0u8; GFX_DESC_SIZE];
                raw_desc.copy_from_slice(raw_slice);
                let mut stage_keys = [None; 5];
                for slot in &mut stage_keys {
                    *slot = r.opt_u64()?;
                }
                let inputs = decode_inputs(&mut r)?;
                let has_so = r.u8()?;
                let stream_output = match has_so {
                    0 => None,
                    1 => Some(decode_stream_output(&mut r)?),
                    _ => return Err(format!("invalid stream-output presence flag {has_so}")),
                };
                Self::LegacyGraphics {
                    raw_desc,
                    inputs,
                    stream_output,
                    stage_keys,
                }
            }
            TAG_STREAM => {
                let count = r.u32()? as usize;
                if count > MAX_SUBOBJECTS {
                    return Err(format!("too many stream subobjects ({count})"));
                }
                let mut subobjects = Vec::with_capacity(count);
                for _ in 0..count {
                    let sub_tag = r.u8()?;
                    let sub = match sub_tag {
                        SUB_TAG_SHADER => {
                            let ty = r.u32()?;
                            if !matches!(ty, 1..=6 | 24 | 25) {
                                return Err(format!("invalid shader subobject type {ty}"));
                            }
                            let shader_key = r.opt_u64()?;
                            StreamSubobjectRecipe::Shader { ty, shader_key }
                        }
                        SUB_TAG_STREAM_OUTPUT => {
                            StreamSubobjectRecipe::StreamOutput(decode_stream_output(&mut r)?)
                        }
                        SUB_TAG_INPUT_LAYOUT => {
                            StreamSubobjectRecipe::InputLayout(decode_inputs(&mut r)?)
                        }
                        SUB_TAG_VIEW_INSTANCING => {
                            let flags = r.i32()?;
                            let n = r.u32()? as usize;
                            if n > D3D12_MAX_VIEW_INSTANCE_COUNT as usize {
                                return Err(format!("too many view instances ({n})"));
                            }
                            let mut locations = Vec::with_capacity(n);
                            for _ in 0..n {
                                let vp = r.u32()?;
                                let rt = r.u32()?;
                                locations.push((vp, rt));
                            }
                            StreamSubobjectRecipe::ViewInstancing(ViewInstancingRecipe { flags, locations })
                        }
                        SUB_TAG_RAW => {
                            let ty = r.u32()?;
                            if matches!(ty, 0 | 19) {
                                return Err(format!("forbidden raw subobject type {ty}"));
                            }
                            let len = r.u32()? as usize;
                            if len > MAX_SUBOBJECT_PAYLOAD {
                                return Err(format!("subobject {ty} payload too large ({len})"));
                            }
                            let payload = r.bytes(len)?.to_vec();
                            StreamSubobjectRecipe::Raw { ty, payload }
                        }
                        _ => return Err(format!("unknown stream subobject tag {sub_tag}")),
                    };
                    subobjects.push(sub);
                }
                Self::Stream { subobjects }
            }
            _ => return Err(format!("unknown recipe tag {tag}")),
        };
        if !r.is_empty() {
            return Err("trailing bytes in recipe".into());
        }
        Ok(recipe)
    }

    pub(crate) fn id_from_encoded(encoded: &[u8]) -> u64 {
        crate::gpu::shader::fnv64(encoded) | 1
    }

    #[cfg(test)]
    pub(crate) fn id(&self) -> u64 {
        Self::id_from_encoded(&self.encode())
    }
}

fn encode_opt_u64(out: &mut Vec<u8>, v: Option<u64>) {
    match v {
        Some(n) => {
            out.push(1);
            out.extend_from_slice(&n.to_le_bytes());
        }
        None => out.push(0),
    }
}

fn encode_opt_bytes(out: &mut Vec<u8>, v: Option<&[u8]>) {
    match v {
        Some(bytes) => {
            out.push(1);
            out.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(bytes);
        }
        None => out.push(0),
    }
}

fn encode_inputs(out: &mut Vec<u8>, inputs: &[InputElementRecipe]) {
    out.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    for e in inputs {
        encode_opt_bytes(out, e.semantic_name.as_deref());
        out.extend_from_slice(&e.semantic_index.to_le_bytes());
        out.extend_from_slice(&e.format.to_le_bytes());
        out.extend_from_slice(&e.input_slot.to_le_bytes());
        out.extend_from_slice(&e.aligned_byte_offset.to_le_bytes());
        out.extend_from_slice(&e.input_slot_class.to_le_bytes());
        out.extend_from_slice(&e.instance_data_step_rate.to_le_bytes());
    }
}

fn encode_stream_output(out: &mut Vec<u8>, so: &StreamOutputRecipe) {
    out.extend_from_slice(&(so.entries.len() as u32).to_le_bytes());
    for e in &so.entries {
        out.extend_from_slice(&e.stream.to_le_bytes());
        encode_opt_bytes(out, e.semantic_name.as_deref());
        out.extend_from_slice(&e.semantic_index.to_le_bytes());
        out.push(e.start_component);
        out.push(e.component_count);
        out.push(e.output_slot);
    }
    out.extend_from_slice(&(so.strides.len() as u32).to_le_bytes());
    for &s in &so.strides {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out.extend_from_slice(&so.rasterized_stream.to_le_bytes());
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos == self.buf.len()
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("recipe offset overflow")?;
        let slice = self.buf.get(self.pos..end).ok_or("unexpected EOF in recipe")?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.bytes(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    fn opt_u64(&mut self) -> Result<Option<u64>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.u64()?)),
            v => Err(format!("invalid optional u64 flag {v}")),
        }
    }

    fn opt_name(&mut self) -> Result<Option<Vec<u8>>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => {
                let len = self.u16()? as usize;
                if len > MAX_SEMANTIC_NAME_LEN {
                    return Err(format!("semantic name too long ({len})"));
                }
                let raw = self.bytes(len)?;
                if raw.contains(&0) {
                    return Err("semantic name contains NUL byte".into());
                }
                Ok(Some(raw.to_vec()))
            }
            v => Err(format!("invalid optional bytes flag {v}")),
        }
    }
}

fn decode_inputs(r: &mut Reader<'_>) -> Result<Vec<InputElementRecipe>, String> {
    let n = r.u32()? as usize;
    if n > MAX_INPUT_ELEMENTS {
        return Err(format!("too many input layout elements ({n})"));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(InputElementRecipe {
            semantic_name: r.opt_name()?,
            semantic_index: r.u32()?,
            format: r.i32()?,
            input_slot: r.u32()?,
            aligned_byte_offset: r.u32()?,
            input_slot_class: r.i32()?,
            instance_data_step_rate: r.u32()?,
        });
    }
    Ok(out)
}

fn decode_stream_output(r: &mut Reader<'_>) -> Result<StreamOutputRecipe, String> {
    let n_entries = r.u32()? as usize;
    if n_entries > MAX_SO_ENTRIES {
        return Err(format!("too many stream-output entries ({n_entries})"));
    }
    let mut entries = Vec::with_capacity(n_entries);
    for _ in 0..n_entries {
        entries.push(SoDeclRecipe {
            stream: r.u32()?,
            semantic_name: r.opt_name()?,
            semantic_index: r.u32()?,
            start_component: r.u8()?,
            component_count: r.u8()?,
            output_slot: r.u8()?,
        });
    }
    let n_strides = r.u32()? as usize;
    if n_strides > MAX_SO_STRIDES {
        return Err(format!("too many stream-output strides ({n_strides})"));
    }
    let mut strides = Vec::with_capacity(n_strides);
    for _ in 0..n_strides {
        strides.push(r.u32()?);
    }
    let rasterized_stream = r.u32()?;
    Ok(StreamOutputRecipe {
        entries,
        strides,
        rasterized_stream,
    })
}

/// Immutable in-memory snapshot of one captured PSO recipe sharing interned `Arc<[u8]>` shader
/// blobs with `OwnedDesc` (zero duplicate shader copies).
pub(crate) struct RecipeSnapshot {
    pub(crate) id: u64,
    pub(crate) kind: RecipeKind,
    encoded: Arc<[u8]>,
    shaders: Box<[(u64, Arc<[u8]>)]>,
    pub(crate) guest_bytes: usize,
}

impl RecipeSnapshot {
    fn from_recipe(recipe: &Recipe, shaders: Vec<(u64, Arc<[u8]>)>) -> Arc<Self> {
        let encoded: Arc<[u8]> = recipe.encode().into();
        let id = Recipe::id_from_encoded(&encoded);
        let guest_bytes = shaders.iter().map(|(_, b)| b.len()).sum();
        Arc::new(Self {
            id,
            kind: recipe.kind(),
            encoded,
            shaders: shaders.into_boxed_slice(),
            guest_bytes,
        })
    }

    #[cfg(test)]
    pub(crate) fn decode_recipe(&self) -> Result<Recipe, String> {
        Recipe::decode(&self.encoded)
    }
}

/// Weak-reference shader pool used only when `UCL_PSO_RECIPE_DUMP` is enabled and a raw capture
/// does not already hold an `Arc<[u8]>` from `OwnedDesc`.
fn intern_blob(bytes: &[u8]) -> (u64, Arc<[u8]>) {
    let key = crate::gpu::shader::fnv64(bytes);
    static POOL: Mutex<Option<HashMap<(u64, usize), Weak<[u8]>>>> = Mutex::new(None);
    let pool_key = (key, bytes.len());
    let mut g = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(existing) = map.get(&pool_key).and_then(Weak::upgrade) {
        if existing.as_ref() == bytes {
            return (key, existing);
        }
    }
    if map.len() >= 4096 && map.len().is_power_of_two() {
        map.retain(|_, w| w.strong_count() > 0);
    }
    let arc: Arc<[u8]> = Arc::from(bytes);
    map.insert(pool_key, Arc::downgrade(&arc));
    (key, arc)
}

unsafe fn read_readable_cstr_bytes(ptr: *const u8) -> Option<Vec<u8>> {
    if ptr.is_null() {
        return None;
    }
    let base = ptr as usize;
    let mut bytes = Vec::new();
    for i in 0..=MAX_SEMANTIC_NAME_LEN {
        let addr = base.checked_add(i)?;
        if (i == 0 || (addr & 0xFFF) == 0) && !crate::gpu::shader::readable(addr, 1) {
            return None;
        }
        let b = *(addr as *const u8);
        if b == 0 {
            return Some(bytes);
        }
        if bytes.len() == MAX_SEMANTIC_NAME_LEN {
            return None;
        }
        bytes.push(b);
    }
    None
}

unsafe fn decode_input_layout_desc(il: &D3D12_INPUT_LAYOUT_DESC) -> Option<Vec<InputElementRecipe>> {
    if il.NumElements == 0 {
        return Some(Vec::new());
    }
    let n = il.NumElements as usize;
    if n > MAX_INPUT_ELEMENTS || il.pInputElementDescs.is_null() {
        return None;
    }
    let bytes = n.checked_mul(std::mem::size_of::<D3D12_INPUT_ELEMENT_DESC>())?;
    if !crate::gpu::shader::readable(il.pInputElementDescs as usize, bytes) {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = std::ptr::read_unaligned(il.pInputElementDescs.add(i));
        let semantic_name = if e.SemanticName.0.is_null() {
            None
        } else {
            Some(read_readable_cstr_bytes(e.SemanticName.0)?)
        };
        out.push(InputElementRecipe {
            semantic_name,
            semantic_index: e.SemanticIndex,
            format: e.Format.0,
            input_slot: e.InputSlot,
            aligned_byte_offset: e.AlignedByteOffset,
            input_slot_class: e.InputSlotClass.0,
            instance_data_step_rate: e.InstanceDataStepRate,
        });
    }
    Some(out)
}

unsafe fn decode_stream_output_desc(so: &D3D12_STREAM_OUTPUT_DESC) -> Option<StreamOutputRecipe> {
    let n_entries = so.NumEntries as usize;
    let n_strides = so.NumStrides as usize;
    if n_entries > MAX_SO_ENTRIES || n_strides > MAX_SO_STRIDES {
        return None;
    }
    let mut entries = Vec::with_capacity(n_entries);
    if n_entries > 0 {
        if so.pSODeclaration.is_null() {
            return None;
        }
        let bytes = n_entries.checked_mul(std::mem::size_of::<D3D12_SO_DECLARATION_ENTRY>())?;
        if !crate::gpu::shader::readable(so.pSODeclaration as usize, bytes) {
            return None;
        }
        for i in 0..n_entries {
            let e = std::ptr::read_unaligned(so.pSODeclaration.add(i));
            let semantic_name = if e.SemanticName.0.is_null() {
                None
            } else {
                Some(read_readable_cstr_bytes(e.SemanticName.0)?)
            };
            entries.push(SoDeclRecipe {
                stream: e.Stream,
                semantic_name,
                semantic_index: e.SemanticIndex,
                start_component: e.StartComponent,
                component_count: e.ComponentCount,
                output_slot: e.OutputSlot,
            });
        }
    }
    let mut strides = Vec::with_capacity(n_strides);
    if n_strides > 0 {
        if so.pBufferStrides.is_null() {
            return None;
        }
        let bytes = n_strides.checked_mul(std::mem::size_of::<u32>())?;
        if !crate::gpu::shader::readable(so.pBufferStrides as usize, bytes) {
            return None;
        }
        for i in 0..n_strides {
            strides.push(std::ptr::read_unaligned(so.pBufferStrides.add(i)));
        }
    }
    Some(StreamOutputRecipe {
        entries,
        strides,
        rasterized_stream: so.RasterizedStream,
    })
}

unsafe fn decode_view_instancing_desc(vi: &D3D12_VIEW_INSTANCING_DESC) -> Option<ViewInstancingRecipe> {
    if vi.ViewInstanceCount > D3D12_MAX_VIEW_INSTANCE_COUNT {
        return None;
    }
    let n = vi.ViewInstanceCount as usize;
    let mut locations = Vec::with_capacity(n);
    if n > 0 {
        if vi.pViewInstanceLocations.is_null() {
            return None;
        }
        let bytes = n.checked_mul(std::mem::size_of::<D3D12_VIEW_INSTANCE_LOCATION>())?;
        if !crate::gpu::shader::readable(vi.pViewInstanceLocations as usize, bytes) {
            return None;
        }
        for i in 0..n {
            let loc = std::ptr::read_unaligned(vi.pViewInstanceLocations.add(i));
            locations.push((loc.ViewportArrayIndex, loc.RenderTargetArrayIndex));
        }
    }
    Some(ViewInstancingRecipe {
        flags: vi.Flags.0,
        locations,
    })
}

fn zero_range(raw: &mut [u8; GFX_DESC_SIZE], start: usize, len: usize) {
    raw[start..start + len].fill(0);
}

/// Zero out pointer-bearing and inter-field padding slots inside `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// so identical descriptors at different guest addresses produce byte-identical recipes.
fn canonicalize_legacy_graphics_bytes(raw: &mut [u8; GFX_DESC_SIZE]) {
    zero_range(raw, std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, pRootSignature), 8);
    zero_range(raw, std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, VS), 16);
    zero_range(raw, std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, PS), 16);
    zero_range(raw, std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, DS), 16);
    zero_range(raw, std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, HS), 16);
    zero_range(raw, std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, GS), 16);
    zero_range(
        raw,
        std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, StreamOutput),
        std::mem::size_of::<D3D12_STREAM_OUTPUT_DESC>(),
    );
    zero_range(
        raw,
        std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, InputLayout),
        std::mem::size_of::<D3D12_INPUT_LAYOUT_DESC>(),
    );
    zero_range(
        raw,
        std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, CachedPSO),
        std::mem::size_of::<D3D12_CACHED_PIPELINE_STATE>(),
    );
    // Clear trailing struct/alignment padding bytes.
    let ds_end = std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, DepthStencilState)
        + std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC>();
    let il_start = std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, InputLayout);
    if ds_end < il_start {
        zero_range(raw, ds_end, il_start - ds_end);
    }
    let node_end = std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, NodeMask) + 4;
    let cached_start = std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, CachedPSO);
    if node_end < cached_start {
        zero_range(raw, node_end, cached_start - node_end);
    }
    let flags_end = std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, Flags) + 4;
    if flags_end < GFX_DESC_SIZE {
        zero_range(raw, flags_end, GFX_DESC_SIZE - flags_end);
    }
}

fn find_or_intern_blob(bytes: &[u8], existing: &[Arc<[u8]>]) -> (u64, Arc<[u8]>) {
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    for b in existing {
        if b.as_ptr() == ptr && b.len() == len {
            return (crate::gpu::shader::fnv64(b), Arc::clone(b));
        }
    }
    intern_blob(bytes)
}

unsafe fn capture_legacy_graphics_inner(
    desc: *const c_void,
    existing_blobs: &[Arc<[u8]>],
    require_console: bool,
) -> Option<Arc<RecipeSnapshot>> {
    if desc.is_null() || !crate::gpu::shader::readable(desc as usize, GFX_DESC_SIZE) {
        return None;
    }
    let mut raw_desc = (desc as *const [u8; GFX_DESC_SIZE]).read_unaligned();
    let d: D3D12_GRAPHICS_PIPELINE_STATE_DESC =
        std::ptr::read_unaligned(raw_desc.as_ptr() as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC);
    let stages = [d.VS, d.PS, d.DS, d.HS, d.GS];
    let mut stage_keys = [None; 5];
    let mut shaders: Vec<(u64, Arc<[u8]>)> = Vec::with_capacity(2);
    let mut any_console = false;
    for (slot, bc) in stage_keys.iter_mut().zip(stages) {
        if bc.BytecodeLength == 0 {
            continue;
        }
        if bc.pShaderBytecode.is_null()
            || !crate::gpu::shader::readable(bc.pShaderBytecode as usize, bc.BytecodeLength)
        {
            return None;
        }
        let bytes = std::slice::from_raw_parts(bc.pShaderBytecode as *const u8, bc.BytecodeLength);
        if crate::gpu::recomp::pso::is_console(bytes) {
            any_console = true;
        }
        let (key, arc) = find_or_intern_blob(bytes, existing_blobs);
        *slot = Some(key);
        if !shaders.iter().any(|(k, _)| *k == key) {
            shaders.push((key, arc));
        }
    }
    if shaders.is_empty() || (require_console && !any_console) {
        return None;
    }
    let inputs = decode_input_layout_desc(&d.InputLayout)?;
    let stream_output = if d.StreamOutput.NumEntries == 0
        && d.StreamOutput.NumStrides == 0
        && d.StreamOutput.RasterizedStream == 0
    {
        None
    } else {
        Some(decode_stream_output_desc(&d.StreamOutput)?)
    };
    canonicalize_legacy_graphics_bytes(&mut raw_desc);
    let recipe = Recipe::LegacyGraphics {
        raw_desc,
        inputs,
        stream_output,
        stage_keys,
    };
    Some(RecipeSnapshot::from_recipe(&recipe, shaders))
}

unsafe fn capture_stream_bytes_inner(
    raw: &[u8],
    existing_blobs: &[Arc<[u8]>],
    require_console: bool,
) -> Option<Arc<RecipeSnapshot>> {
    let size = raw.len();
    if size < 8 {
        return None;
    }
    let mut subobjects = Vec::new();
    let mut shaders: Vec<(u64, Arc<[u8]>)> = Vec::with_capacity(2);
    let mut any_console = false;
    let mut off = 0usize;
    while off < size {
        if off.checked_add(8)? > size || subobjects.len() >= MAX_SUBOBJECTS {
            return None;
        }
        let ty = u32::from_le_bytes(raw[off..off + 4].try_into().ok()?);
        let (psize, palign) = super::null::subobject_payload(ty)?;
        let at = off.checked_add(if palign == 8 { 8 } else { 4 })?;
        let end = at.checked_add(psize)?;
        let next = end.checked_add(7)? & !7;
        if next > size {
            return None;
        }
        let payload = &raw[at..end];
        match ty {
            // Omit borrowed root signature (#0) and cached PSO (#19).
            0 | 19 => {}
            1..=6 | 24 | 25 => {
                if payload.len() < std::mem::size_of::<D3D12_SHADER_BYTECODE>() {
                    return None;
                }
                let bc: D3D12_SHADER_BYTECODE = std::ptr::read_unaligned(payload.as_ptr().cast());
                if bc.BytecodeLength == 0 {
                    subobjects.push(StreamSubobjectRecipe::Shader { ty, shader_key: None });
                } else {
                    if bc.pShaderBytecode.is_null()
                        || !crate::gpu::shader::readable(bc.pShaderBytecode as usize, bc.BytecodeLength)
                    {
                        return None;
                    }
                    let bytes =
                        std::slice::from_raw_parts(bc.pShaderBytecode as *const u8, bc.BytecodeLength);
                    if crate::gpu::recomp::pso::is_console(bytes) {
                        any_console = true;
                    }
                    let (key, arc) = find_or_intern_blob(bytes, existing_blobs);
                    if !shaders.iter().any(|(k, _)| *k == key) {
                        shaders.push((key, arc));
                    }
                    subobjects.push(StreamSubobjectRecipe::Shader {
                        ty,
                        shader_key: Some(key),
                    });
                }
            }
            7 => {
                if payload.len() < std::mem::size_of::<D3D12_STREAM_OUTPUT_DESC>() {
                    return None;
                }
                let so: D3D12_STREAM_OUTPUT_DESC = std::ptr::read_unaligned(payload.as_ptr().cast());
                subobjects.push(StreamSubobjectRecipe::StreamOutput(decode_stream_output_desc(&so)?));
            }
            12 => {
                if payload.len() < std::mem::size_of::<D3D12_INPUT_LAYOUT_DESC>() {
                    return None;
                }
                let il: D3D12_INPUT_LAYOUT_DESC = std::ptr::read_unaligned(payload.as_ptr().cast());
                subobjects.push(StreamSubobjectRecipe::InputLayout(decode_input_layout_desc(&il)?));
            }
            22 => {
                if payload.len() < std::mem::size_of::<D3D12_VIEW_INSTANCING_DESC>() {
                    return None;
                }
                let vi: D3D12_VIEW_INSTANCING_DESC = std::ptr::read_unaligned(payload.as_ptr().cast());
                subobjects.push(StreamSubobjectRecipe::ViewInstancing(decode_view_instancing_desc(&vi)?));
            }
            _ => {
                subobjects.push(StreamSubobjectRecipe::Raw {
                    ty,
                    payload: payload.to_vec(),
                });
            }
        }
        off = next;
    }
    if off != size || shaders.is_empty() || (require_console && !any_console) {
        return None;
    }
    let recipe = Recipe::Stream { subobjects };
    Some(RecipeSnapshot::from_recipe(&recipe, shaders))
}

unsafe fn capture_stream_desc_inner(
    desc: *const c_void,
    existing_blobs: &[Arc<[u8]>],
    require_console: bool,
) -> Option<Arc<RecipeSnapshot>> {
    if desc.is_null() || !crate::gpu::shader::readable(desc as usize, 16) {
        return None;
    }
    let size = *(desc as *const usize);
    let base = *((desc as usize + 8) as *const usize);
    if size < 8 || base == 0 || !crate::gpu::shader::readable(base, size) {
        return None;
    }
    let raw = std::slice::from_raw_parts(base as *const u8, size);
    capture_stream_bytes_inner(raw, existing_blobs, require_console)
}

#[cfg(test)]
pub(crate) unsafe fn capture_legacy_graphics_for_test(desc: *const c_void) -> Option<Arc<RecipeSnapshot>> {
    capture_legacy_graphics_inner(desc, &[], false)
}

#[cfg(test)]
pub(crate) unsafe fn capture_stream_for_test(desc: *const c_void) -> Option<Arc<RecipeSnapshot>> {
    capture_stream_desc_inner(desc, &[], false)
}

/// Capture a compute recipe sharing the already-interned `Arc<[u8]>` shader blob.
pub(crate) fn snapshot_compute(flags: i32, node_mask: u32, cs_blob: Arc<[u8]>) -> Option<Arc<RecipeSnapshot>> {
    if cs_blob.is_empty() || !crate::gpu::recomp::pso::is_console(&cs_blob) {
        return None;
    }
    let cs_key = crate::gpu::shader::fnv64(&cs_blob);
    let recipe = Recipe::Compute {
        cs_key,
        flags,
        node_mask,
    };
    Some(RecipeSnapshot::from_recipe(&recipe, vec![(cs_key, cs_blob)]))
}

/// Capture a legacy graphics recipe sharing `OwnedDesc`'s interned `Arc<[u8]>` blobs.
pub(crate) unsafe fn snapshot_graphics_with_blobs(
    desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    blobs: &[Arc<[u8]>],
) -> Option<Arc<RecipeSnapshot>> {
    capture_legacy_graphics_inner(desc as *const _ as *const c_void, blobs, true)
}

/// Capture a stream recipe sharing `OwnedDesc`'s interned `Arc<[u8]>` blobs.
pub(crate) unsafe fn snapshot_stream_with_blobs(
    stream: &[u8],
    blobs: &[Arc<[u8]>],
) -> Option<Arc<RecipeSnapshot>> {
    capture_stream_bytes_inner(stream, blobs, true)
}

thread_local! {
    static ACTIVE_RECIPE: RefCell<Option<Arc<RecipeSnapshot>>> = const { RefCell::new(None) };
}

pub(crate) struct RecipeGuard {
    prev: Option<Arc<RecipeSnapshot>>,
}

impl Drop for RecipeGuard {
    fn drop(&mut self) {
        ACTIVE_RECIPE.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

pub(crate) fn current_recipe() -> Option<Arc<RecipeSnapshot>> {
    ACTIVE_RECIPE.with(|cell| cell.borrow().clone())
}

pub(crate) fn enter_active_recipe(snap: Option<&Arc<RecipeSnapshot>>) -> RecipeGuard {
    let prev = ACTIVE_RECIPE.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), snap.cloned()));
    RecipeGuard { prev }
}

/// Capture an un-mutated guest `D3D12_GRAPHICS_PIPELINE_STATE_DESC` BEFORE `enable_dynamic_depth_bias`
/// and bind it into `ACTIVE_RECIPE` for the duration of the returned RAII guard.
pub(crate) unsafe fn enter_raw_legacy_graphics(desc: *const c_void) -> Option<RecipeGuard> {
    if !enabled() {
        return None;
    }
    let snap = capture_legacy_graphics_inner(desc, &[], true)?;
    Some(enter_active_recipe(Some(&snap)))
}

/// Capture an un-mutated guest pipeline stream BEFORE `FLAG_DYNAMIC_DEPTH_BIAS` injection and
/// `StreamPipeline::Graphics` projection and bind it into `ACTIVE_RECIPE` for the guard's lifetime.
pub(crate) unsafe fn enter_raw_stream(desc: *const c_void) -> Option<RecipeGuard> {
    if !enabled() {
        return None;
    }
    let snap = capture_stream_desc_inner(desc, &[], true)?;
    Some(enter_active_recipe(Some(&snap)))
}

fn parse_dump_dir(raw: Option<&str>) -> Option<PathBuf> {
    let s = raw?.trim();
    if s.is_empty()
        || s == "0"
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("off")
    {
        return None;
    }
    if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on") {
        return Some(crate::gpu::recomp::dxc::cache_dir().join("pso-recipes"));
    }
    Some(PathBuf::from(s))
}

struct Store {
    shaders_dir: PathBuf,
    recipes_dir: PathBuf,
    events_path: PathBuf,
    written_shaders: Sharded<()>,
    written_recipes: Sharded<()>,
    events: Mutex<Option<BufWriter<File>>>,
    seq: AtomicU64,
}

impl Store {
    fn open(root: PathBuf) -> std::io::Result<Self> {
        let shaders_dir = root.join("shaders");
        let recipes_dir = root.join("recipes");
        let events_path = root.join("events.jsonl");
        crate::vfs_hooks::without_vfs(|| {
            std::fs::create_dir_all(&shaders_dir)?;
            std::fs::create_dir_all(&recipes_dir)?;
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&events_path)?;
            Ok(Self {
                shaders_dir,
                recipes_dir,
                events_path,
                written_shaders: Sharded::new(),
                written_recipes: Sharded::new(),
                events: Mutex::new(Some(BufWriter::new(file))),
                seq: AtomicU64::new(1),
            })
        })
    }

    fn write_atomic_once(&self, target: &Path, bytes: &[u8]) -> std::io::Result<()> {
        crate::vfs_hooks::without_vfs(|| {
            if target.is_file() {
                return Ok(());
            }
            let seq = self.seq.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let tmp = target.with_extension(format!("tmp.{pid}.{seq}"));
            let write_res = (|| -> std::io::Result<()> {
                let mut f = File::create(&tmp)?;
                f.write_all(bytes)?;
                f.sync_data()?;
                Ok(())
            })();
            if let Err(e) = write_res {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
            match std::fs::rename(&tmp, target) {
                Ok(()) => Ok(()),
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp);
                    if target.is_file() {
                        Ok(())
                    } else {
                        Err(e)
                    }
                }
            }
        })
    }

    fn persist_snapshot(&self, snap: &RecipeSnapshot) -> bool {
        for (key, blob) in snap.shaders.iter() {
            if self.written_shaders.contains(*key as usize) {
                continue;
            }
            let path = self.shaders_dir.join(format!("{key:016x}.bin"));
            match self.write_atomic_once(&path, blob) {
                Ok(()) => {
                    self.written_shaders.insert(*key as usize, ());
                }
                Err(e) => {
                    record_capture_failure(snap.id, "shader", &path, &e);
                    return false;
                }
            }
        }
        if !self.written_recipes.contains(snap.id as usize) {
            let path = self.recipes_dir.join(format!("{:016x}.rcp", snap.id));
            match self.write_atomic_once(&path, &snap.encoded) {
                Ok(()) => {
                    self.written_recipes.insert(snap.id as usize, ());
                }
                Err(e) => {
                    record_capture_failure(snap.id, "recipe", &path, &e);
                    return false;
                }
            }
        }
        true
    }

    fn append_event_line(&self, line: &str) {
        crate::vfs_hooks::without_vfs(|| {
            let mut g = self.events.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() {
                if let Ok(file) = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&self.events_path)
                {
                    *g = Some(BufWriter::new(file));
                }
            }
            if let Some(writer) = g.as_mut() {
                if writer.write_all(line.as_bytes()).is_ok()
                    && writer.write_all(b"\n").is_ok()
                {
                    let _ = writer.flush();
                }
            }
        });
    }

    fn note_start(
        &self,
        snap: &RecipeSnapshot,
        compile_kind: &str,
        dxil_bytes: usize,
        record: Option<u64>,
        cached: bool,
    ) -> Option<u64> {
        if !self.persist_snapshot(snap) {
            return None;
        }
        let rec = match record {
            Some(h) if h != 0 => format!("\"{h:016x}\""),
            _ => "null".to_string(),
        };
        let line = format!(
            "{{\"ev\":\"start\",\"id\":\"{:016x}\",\"kind\":\"{}\",\"compile\":\"{}\",\"dxil_bytes\":{},\"guest_bytes\":{},\"record\":{},\"cached\":{}}}",
            snap.id,
            snap.kind.as_str(),
            escape_json_str(compile_kind),
            dxil_bytes,
            snap.guest_bytes,
            rec,
            cached,
        );
        self.append_event_line(&line);
        Some(snap.id)
    }

    #[allow(clippy::too_many_arguments)]
    fn note_finish(
        &self,
        id: u64,
        compile_kind: &str,
        dxil_bytes: usize,
        record: Option<u64>,
        cached: bool,
        driver_ms: u128,
        ok: Option<bool>,
    ) {
        let rec = match record {
            Some(h) if h != 0 => format!("\"{h:016x}\""),
            _ => "null".to_string(),
        };
        let ok_str = match ok {
            Some(true) => "true",
            Some(false) => "false",
            None => "null",
        };
        let line = format!(
            "{{\"ev\":\"finish\",\"id\":\"{:016x}\",\"compile\":\"{}\",\"dxil_bytes\":{},\"record\":{},\"driver_ms\":{},\"cached\":{},\"ok\":{}}}",
            id,
            escape_json_str(compile_kind),
            dxil_bytes,
            rec,
            driver_ms,
            cached,
            ok_str,
        );
        self.append_event_line(&line);
    }

    fn note_variant(&self, snap: &RecipeSnapshot, variant: VariantKind) {
        if !self.persist_snapshot(snap) {
            return;
        }
        let line = format!(
            "{{\"ev\":\"variant\",\"id\":\"{:016x}\",\"variant\":\"{}\"}}",
            snap.id,
            variant.as_str(),
        );
        self.append_event_line(&line);
    }
}

static STORE: OnceLock<Option<Store>> = OnceLock::new();
static CAPTURE_FAILURES: AtomicU64 = AtomicU64::new(0);

fn record_capture_failure(id: u64, what: &str, path: &Path, err: &std::io::Error) {
    let n = CAPTURE_FAILURES.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        crate::xlog_warn!(
            "D3D12.X: UCL_PSO_RECIPE_DUMP failed to persist {what} for recipe {id:016x} ({}): {err} (capture_failures={n})",
            path.display()
        );
    }
}

/// Number of recipe/shader persistence failures encountered while `UCL_PSO_RECIPE_DUMP` was active.
pub(crate) fn capture_failures() -> u64 {
    CAPTURE_FAILURES.load(Ordering::Relaxed)
}

/// Log a shutdown summary warning if any recipe/shader capture persistence failures occurred.
pub(crate) fn log_capture_failures_if_any() {
    let n = capture_failures();
    if n > 0 {
        crate::xlog_warn!(
            "D3D12.X: UCL_PSO_RECIPE_DUMP encountered {n} capture persistence failure(s); unpersisted recipes were omitted from events.jsonl"
        );
    }
}

fn store() -> Option<&'static Store> {
    STORE
        .get_or_init(|| {
            if cfg!(test) {
                return None;
            }
            let dir = parse_dump_dir(std::env::var("UCL_PSO_RECIPE_DUMP").ok().as_deref())?;
            match Store::open(dir.clone()) {
                Ok(s) => {
                    crate::xlog_info!(
                        "D3D12.X: UCL_PSO_RECIPE_DUMP enabled -> {}",
                        dir.display()
                    );
                    Some(s)
                }
                Err(e) => {
                    crate::xlog_warn!(
                        "D3D12.X: UCL_PSO_RECIPE_DUMP failed to open {}: {e}",
                        dir.display()
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Zero-overhead opt-in check (`UCL_PSO_RECIPE_DUMP=<dir|1>`, DEFAULT-OFF).
#[inline]
pub(crate) fn enabled() -> bool {
    store().is_some()
}

/// Persist the thread's active recipe snapshot and emit a flushed `start` event RIGHT BEFORE
/// entering the driver compiler. Returns `Some(recipe_id)` if persisted and recorded, or `None`
/// if disabled, no active recipe is bound, or persisting the shader/recipe failed.
pub(crate) fn note_compile_start(
    compile_kind: &str,
    dxil_bytes: usize,
    record: Option<u64>,
    cached: bool,
) -> Option<u64> {
    let s = store()?;
    let snap = current_recipe()?;
    s.note_start(&snap, compile_kind, dxil_bytes, record, cached)
}

/// Emit a flushed `finish` event RIGHT AFTER returning from the driver compiler.
pub(crate) fn note_compile_finish(
    id: u64,
    compile_kind: &str,
    dxil_bytes: usize,
    record: Option<u64>,
    cached: bool,
    driver_ms: u128,
    ok: Option<bool>,
) {
    if let Some(s) = store() {
        s.note_finish(id, compile_kind, dxil_bytes, record, cached, driver_ms, ok);
    }
}

/// Emit a flushed `variant` event (`IndirectWhole`, `RemapFallback`, or `QuadSampleMask`) for a
/// captured recipe snapshot.
pub(crate) fn note_variant_for(snap: Option<&RecipeSnapshot>, variant: VariantKind) {
    if let (Some(s), Some(snap)) = (store(), snap) {
        s.note_variant(snap, variant);
    }
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RecipeEvent {
    Start {
        id: u64,
        dxil_bytes: usize,
        guest_bytes: usize,
        cached: bool,
    },
    Finish {
        id: u64,
        dxil_bytes: usize,
        driver_ms: u64,
        cached: bool,
        ok: Option<bool>,
    },
    Variant {
        id: u64,
        variant: VariantKind,
    },
}

fn json_str_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":\"");
    let start = line.find(&needle)? + needle.len();
    let rest = &line[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn json_u64_field(line: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\":");
    let start = line.find(&needle)? + needle.len();
    let rest = line[start..].trim_start();
    let digits_len = rest
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if digits_len == 0 {
        return None;
    }
    rest[..digits_len].parse::<u64>().ok()
}

fn json_bool_field(line: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{key}\":");
    let start = line.find(&needle)? + needle.len();
    let rest = line[start..].trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

pub(crate) fn parse_event_line(line: &str) -> Option<RecipeEvent> {
    let trimmed = line.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return None;
    }
    let ev = json_str_field(trimmed, "ev")?;
    let id = u64::from_str_radix(json_str_field(trimmed, "id")?, 16).ok()?;
    match ev {
        "start" => Some(RecipeEvent::Start {
            id,
            dxil_bytes: json_u64_field(trimmed, "dxil_bytes").unwrap_or(0) as usize,
            guest_bytes: json_u64_field(trimmed, "guest_bytes").unwrap_or(0) as usize,
            cached: json_bool_field(trimmed, "cached").unwrap_or(false),
        }),
        "finish" => Some(RecipeEvent::Finish {
            id,
            dxil_bytes: json_u64_field(trimmed, "dxil_bytes").unwrap_or(0) as usize,
            driver_ms: json_u64_field(trimmed, "driver_ms").unwrap_or(0),
            cached: json_bool_field(trimmed, "cached").unwrap_or(false),
            ok: json_bool_field(trimmed, "ok"),
        }),
        "variant" => {
            let variant = VariantKind::parse(json_str_field(trimmed, "variant")?)?;
            Some(RecipeEvent::Variant { id, variant })
        }
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LoadedRecipe {
    pub(crate) id: u64,
    pub(crate) recipe: Recipe,
    pub(crate) guest_bytes: usize,
}

/// Load all valid `recipes/*.rcp` files and `events.jsonl` lines from a recipe dump directory.
pub(crate) fn load_recipes_dir(dir: &Path) -> Result<(Vec<LoadedRecipe>, Vec<RecipeEvent>), String> {
    crate::vfs_hooks::without_vfs(|| {
        let recipes_dir = dir.join("recipes");
        let shaders_dir = dir.join("shaders");
        let entries = std::fs::read_dir(&recipes_dir)
            .map_err(|e| format!("reading {}: {e}", recipes_dir.display()))?;
        let mut shader_sizes: HashMap<u64, usize> = HashMap::new();
        let mut loaded = Vec::new();
        let mut seen_ids = HashSet::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("rcp") {
                continue;
            }
            let bytes = match std::fs::read(&path) {
                Ok(b) => b,
                Err(_) => continue,
            };
            let id = Recipe::id_from_encoded(&bytes);
            if !seen_ids.insert(id) {
                continue;
            }
            let recipe = match Recipe::decode(&bytes) {
                Ok(r) => r,
                Err(_) => continue,
            };
            let mut guest_bytes = 0usize;
            for key in recipe.shader_keys() {
                let sz = *shader_sizes.entry(key).or_insert_with(|| {
                    let sp = shaders_dir.join(format!("{key:016x}.bin"));
                    std::fs::metadata(&sp).map_or(0, |m| m.len() as usize)
                });
                guest_bytes = guest_bytes.saturating_add(sz);
            }
            loaded.push(LoadedRecipe {
                id,
                recipe,
                guest_bytes,
            });
        }
        let mut events = Vec::new();
        let events_path = dir.join("events.jsonl");
        if let Ok(file) = File::open(&events_path) {
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                if let Some(ev) = parse_event_line(&line) {
                    events.push(ev);
                }
            }
        }
        Ok((loaded, events))
    })
}

/// Read and checksum-verify a single content-addressed guest shader blob from `<dir>/shaders/<key:016x>.bin`.
pub(crate) fn load_shader_blob(dir: &Path, key: u64) -> Result<Vec<u8>, String> {
    crate::vfs_hooks::without_vfs(|| {
        let path = dir.join("shaders").join(format!("{key:016x}.bin"));
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("reading shader {}: {e}", path.display()))?;
        let actual = crate::gpu::shader::fnv64(&bytes);
        if actual != key {
            return Err(format!(
                "shader {} checksum mismatch (expected {key:016x}, got {actual:016x})",
                path.display()
            ));
        }
        Ok(bytes)
    })
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;
    use std::ffi::CString;
    use windows::core::PCSTR;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    fn unique_temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ucl-pso-recipes-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn parse_dump_dir_defaults_off_and_accepts_flag_or_path() {
        assert_eq!(parse_dump_dir(None), None);
        assert_eq!(parse_dump_dir(Some("")), None);
        assert_eq!(parse_dump_dir(Some("0")), None);
        assert_eq!(parse_dump_dir(Some("false")), None);
        assert_eq!(parse_dump_dir(Some("OFF")), None);
        assert!(parse_dump_dir(Some("1")).is_some());
        assert!(parse_dump_dir(Some("true")).is_some());
        assert_eq!(
            parse_dump_dir(Some("C:\\temp\\recipes")),
            Some(PathBuf::from("C:\\temp\\recipes"))
        );
    }

    #[test]
    fn uclrcp01_codec_round_trips_compute_legacy_graphics_and_modern_stream_subobjects() {
        // 1. Compute
        let compute = Recipe::Compute {
            cs_key: 0x1122_3344_5566_7788,
            flags: 0x3,
            node_mask: 1,
        };
        let encoded_c = compute.encode();
        assert_eq!(&encoded_c[..8], MAGIC);
        assert_eq!(compute.id(), Recipe::id_from_encoded(&encoded_c));
        assert_eq!(Recipe::decode(&encoded_c).unwrap(), compute);

        // 2. LegacyGraphics with inputs + active stream output
        let mut raw_desc = [0u8; GFX_DESC_SIZE];
        raw_desc[0x1C0..0x1C4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        raw_desc[0x240..0x244].copy_from_slice(&1u32.to_le_bytes());
        let legacy = Recipe::LegacyGraphics {
            raw_desc,
            inputs: vec![InputElementRecipe {
                semantic_name: Some(b"POSITION".to_vec()),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32_FLOAT.0,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA.0,
                instance_data_step_rate: 0,
            }],
            stream_output: Some(StreamOutputRecipe {
                entries: vec![SoDeclRecipe {
                    stream: 0,
                    semantic_name: Some(b"SV_POSITION".to_vec()),
                    semantic_index: 0,
                    start_component: 0,
                    component_count: 4,
                    output_slot: 0,
                }],
                strides: vec![16],
                rasterized_stream: 0,
            }),
            stage_keys: [Some(0xAAAA), Some(0xBBBB), None, None, Some(0xCCCC)],
        };
        let encoded_g = legacy.encode();
        assert_eq!(Recipe::decode(&encoded_g).unwrap(), legacy);

        // 3. Stream with #7 empty & non-empty SO, #12 InputLayout, #22 ViewInstancing,
        //    #26 DEPTH_STENCIL2, #27 RASTERIZER1, #28 RASTERIZER2, and empty/non-empty shaders.
        let stream = Recipe::Stream {
            subobjects: vec![
                StreamSubobjectRecipe::Shader {
                    ty: 1,
                    shader_key: Some(0x1001),
                },
                StreamSubobjectRecipe::Shader {
                    ty: 2,
                    shader_key: Some(0x1002),
                },
                StreamSubobjectRecipe::Shader {
                    ty: 3,
                    shader_key: None,
                },
                StreamSubobjectRecipe::StreamOutput(StreamOutputRecipe {
                    entries: Vec::new(),
                    strides: Vec::new(),
                    rasterized_stream: 0,
                }),
                StreamSubobjectRecipe::StreamOutput(StreamOutputRecipe {
                    entries: vec![SoDeclRecipe {
                        stream: 1,
                        semantic_name: Some(b"TEXCOORD".to_vec()),
                        semantic_index: 2,
                        start_component: 1,
                        component_count: 3,
                        output_slot: 1,
                    }],
                    strides: vec![32, 16],
                    rasterized_stream: 1,
                }),
                StreamSubobjectRecipe::InputLayout(vec![InputElementRecipe {
                    semantic_name: Some(b"NORMAL".to_vec()),
                    semantic_index: 1,
                    format: DXGI_FORMAT_R32G32B32_FLOAT.0,
                    input_slot: 1,
                    aligned_byte_offset: 12,
                    input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA.0,
                    instance_data_step_rate: 1,
                }]),
                StreamSubobjectRecipe::ViewInstancing(ViewInstancingRecipe {
                    flags: D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING.0,
                    locations: vec![(0, 0), (1, 2)],
                }),
                StreamSubobjectRecipe::Raw {
                    ty: 26,
                    payload: vec![0x26; std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC2>()],
                },
                StreamSubobjectRecipe::Raw {
                    ty: 27,
                    payload: vec![0x27; std::mem::size_of::<D3D12_RASTERIZER_DESC1>()],
                },
                StreamSubobjectRecipe::Raw {
                    ty: 28,
                    payload: vec![0x28; std::mem::size_of::<D3D12_RASTERIZER_DESC2>()],
                },
            ],
        };
        let encoded_s = stream.encode();
        assert_eq!(Recipe::decode(&encoded_s).unwrap(), stream);

        // Truncation and corruption rejection across every prefix length.
        for cut in 0..encoded_s.len() {
            assert!(
                Recipe::decode(&encoded_s[..cut]).is_err(),
                "truncated recipe of len {cut} must fail decoding"
            );
        }
        let mut corrupted = encoded_s.clone();
        corrupted[MAGIC.len() + 2] ^= 0xFF;
        assert!(Recipe::decode(&corrupted).is_err(), "bit-flipped recipe must fail checksum");

        let mut trailing = encoded_s.clone();
        let body_len = trailing.len() - 8;
        trailing.insert(body_len, 0x00);
        let new_csum = crate::gpu::shader::fnv64(&trailing[..trailing.len() - 8]);
        let tail_start = trailing.len() - 8;
        trailing[tail_start..].copy_from_slice(&new_csum.to_le_bytes());
        assert!(Recipe::decode(&trailing).is_err(), "trailing bytes must be rejected");
    }

    #[test]
    fn raw_stream_capture_omits_rs_and_cached_pso_and_preserves_modern_subobjects() {
        let vs = [0x11u8; 32];
        let ps = [0x22u8; 24];
        let cached = [0xCCu8; 16];
        let sem = CString::new("POSITION").unwrap();
        let so_sem = CString::new("OUTPOS").unwrap();
        let elems = [D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(sem.as_ptr().cast()),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }];
        let so_entries = [D3D12_SO_DECLARATION_ENTRY {
            Stream: 0,
            SemanticName: PCSTR(so_sem.as_ptr().cast()),
            SemanticIndex: 0,
            StartComponent: 0,
            ComponentCount: 4,
            OutputSlot: 0,
        }];
        let so_strides = [16u32];
        let locs = [D3D12_VIEW_INSTANCE_LOCATION {
            ViewportArrayIndex: 2,
            RenderTargetArrayIndex: 3,
        }];

        let mut buf: Vec<u8> = Vec::new();
        let mut push_raw = |ty: u32, payload: &[u8], align8: bool| {
            let at = buf.len();
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.resize(at + if align8 { 8 } else { 4 }, 0);
            buf.extend_from_slice(payload);
            let end = (buf.len() + 7) & !7;
            buf.resize(end, 0);
        };
        let rs_ptr = 0xDEAD_BEEFu64.to_le_bytes();
        push_raw(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE.0 as u32,
            &rs_ptr,
            true,
        );
        let vs_bc = D3D12_SHADER_BYTECODE {
            pShaderBytecode: vs.as_ptr().cast(),
            BytecodeLength: vs.len(),
        };
        let ps_bc = D3D12_SHADER_BYTECODE {
            pShaderBytecode: ps.as_ptr().cast(),
            BytecodeLength: ps.len(),
        };
        let cached_pso = D3D12_CACHED_PIPELINE_STATE {
            pCachedBlob: cached.as_ptr().cast(),
            CachedBlobSizeInBytes: cached.len(),
        };
        let so = D3D12_STREAM_OUTPUT_DESC {
            pSODeclaration: so_entries.as_ptr(),
            NumEntries: 1,
            pBufferStrides: so_strides.as_ptr(),
            NumStrides: 1,
            RasterizedStream: 0,
        };
        let il = D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: elems.as_ptr(),
            NumElements: 1,
        };
        let vi = D3D12_VIEW_INSTANCING_DESC {
            ViewInstanceCount: 1,
            pViewInstanceLocations: locs.as_ptr(),
            Flags: D3D12_VIEW_INSTANCING_FLAG_NONE,
        };
        let ds2 = D3D12_DEPTH_STENCIL_DESC2 {
            DepthEnable: true.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
            DepthFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
            DepthBoundsTestEnable: true.into(),
            ..Default::default()
        };
        let r1 = D3D12_RASTERIZER_DESC1 {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_BACK,
            DepthBias: -1.5,
            ..Default::default()
        };
        let r2 = D3D12_RASTERIZER_DESC2 {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_FRONT,
            DepthBias: 0.25,
            LineRasterizationMode: D3D12_LINE_RASTERIZATION_MODE_QUADRILATERAL_NARROW,
            ..Default::default()
        };
        let mut rt = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: 1,
            ..Default::default()
        };
        rt.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

        unsafe fn bytes_of<T>(v: &T) -> &[u8] {
            std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>())
        }
        unsafe {
            push_raw(1, bytes_of(&vs_bc), true);
            push_raw(2, bytes_of(&ps_bc), true);
            push_raw(19, bytes_of(&cached_pso), true);
            push_raw(7, bytes_of(&so), true);
            push_raw(12, bytes_of(&il), true);
            push_raw(22, bytes_of(&vi), true);
            push_raw(15, bytes_of(&rt), false);
            push_raw(16, &DXGI_FORMAT_D32_FLOAT.0.to_le_bytes(), false);
            push_raw(26, bytes_of(&ds2), false);
            push_raw(27, bytes_of(&r1), false);
            push_raw(28, bytes_of(&r2), false);
        }

        let desc = [buf.len(), buf.as_ptr() as usize];
        let snap = unsafe { capture_stream_for_test(desc.as_ptr().cast()) }.expect("stream captured");
        let decoded = snap.decode_recipe().unwrap();
        let Recipe::Stream { subobjects } = decoded else {
            panic!("expected Stream recipe");
        };
        // #0 and #19 must be omitted.
        assert!(!subobjects.iter().any(|s| matches!(s, StreamSubobjectRecipe::Raw { ty: 0 | 19, .. })));
        assert!(subobjects.iter().any(|s| matches!(s, StreamSubobjectRecipe::StreamOutput(so) if so.entries.len() == 1 && so.strides == [16])));
        assert!(subobjects.iter().any(|s| matches!(s, StreamSubobjectRecipe::InputLayout(v) if v.len() == 1)));
        assert!(subobjects.iter().any(|s| matches!(s, StreamSubobjectRecipe::ViewInstancing(v) if v.locations == [(2, 3)])));
        assert!(subobjects.iter().any(|s| matches!(s, StreamSubobjectRecipe::Raw { ty: 26, .. })));
        assert!(subobjects.iter().any(|s| matches!(s, StreamSubobjectRecipe::Raw { ty: 27, .. })));
        assert!(subobjects.iter().any(|s| matches!(s, StreamSubobjectRecipe::Raw { ty: 28, .. })));
    }

    #[test]
    fn store_dedups_recipes_and_shaders_and_logs_start_finish_variant_events() {
        let dir = unique_temp_dir("store");
        let store = Store::open(dir.clone()).expect("open store");
        let blob: Arc<[u8]> = Arc::from([0xABu8; 64].as_slice());
        let key = crate::gpu::shader::fnv64(&blob);
        let recipe = Recipe::Compute {
            cs_key: key,
            flags: 0,
            node_mask: 0,
        };
        let snap1 = RecipeSnapshot::from_recipe(&recipe, vec![(key, Arc::clone(&blob))]);
        let snap2 = RecipeSnapshot::from_recipe(&recipe, vec![(key, Arc::clone(&blob))]);
        assert_eq!(snap1.id, snap2.id, "identical recipes must hash to identical ids");

        let id1 = store
            .note_start(&snap1, "compute", 1024, Some(key), false)
            .expect("note_start 1 persisted");
        store.note_finish(id1, "compute", 1024, Some(key), false, 250, Some(true));
        let id2 = store
            .note_start(&snap2, "compute", 2048, Some(key), false)
            .expect("note_start 2 persisted");
        assert_eq!(id1, id2);
        store.note_variant(&snap2, VariantKind::IndirectWhole);
        store.note_variant(&snap2, VariantKind::RemapFallback);
        store.note_variant(&snap2, VariantKind::QuadSampleMask);

        let (recipes, events) = load_recipes_dir(&dir).expect("load dir");
        assert_eq!(recipes.len(), 1, "deduped recipe must produce one .rcp file");
        assert_eq!(recipes[0].id, snap1.id);
        assert_eq!(recipes[0].guest_bytes, 64);
        assert_eq!(load_shader_blob(&dir, key).unwrap(), blob.as_ref());
        assert_eq!(events.len(), 6);
        assert!(matches!(events[0], RecipeEvent::Start { id, dxil_bytes: 1024, .. } if id == id1));
        assert!(matches!(events[1], RecipeEvent::Finish { id, driver_ms: 250, ok: Some(true), .. } if id == id1));
        assert!(matches!(events[2], RecipeEvent::Start { id, dxil_bytes: 2048, .. } if id == id1));
        assert!(matches!(events[3], RecipeEvent::Variant { id, variant: VariantKind::IndirectWhole } if id == id1));
        assert!(matches!(events[4], RecipeEvent::Variant { id, variant: VariantKind::RemapFallback } if id == id1));
        assert!(matches!(events[5], RecipeEvent::Variant { id, variant: VariantKind::QuadSampleMask } if id == id1));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_graphics_capture_canonicalizes_pointers_and_preserves_unmutated_flags() {
        let vs_a = [0x42u8; 40];
        let vs_b = [0x42u8; 40];
        assert_ne!(vs_a.as_ptr(), vs_b.as_ptr());
        let name_a = CString::new("POSITION").unwrap();
        let name_b = CString::new("POSITION").unwrap();
        let elem_a = [D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name_a.as_ptr().cast()),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }];
        let elem_b = [D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name_b.as_ptr().cast()),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }];
        let mut desc_a = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs_a.as_ptr().cast(),
                BytecodeLength: vs_a.len(),
            },
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: elem_a.as_ptr(),
                NumElements: 1,
            },
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
            ..Default::default()
        };
        let desc_b = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs_b.as_ptr().cast(),
                BytecodeLength: vs_b.len(),
            },
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: elem_b.as_ptr(),
                NumElements: 1,
            },
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
            ..Default::default()
        };
        let snap_a = unsafe { capture_legacy_graphics_for_test(&desc_a as *const _ as _) }.unwrap();
        let snap_b = unsafe { capture_legacy_graphics_for_test(&desc_b as *const _ as _) }.unwrap();
        assert_eq!(snap_a.id, snap_b.id, "different guest pointers must deduplicate identically");

        // Mutating desc_a.Flags after capture (simulating enable_dynamic_depth_bias) must not alter snap_a.
        desc_a.Flags = D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS;
        assert_eq!(desc_a.Flags, D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS);
        let Recipe::LegacyGraphics { raw_desc, .. } = snap_a.decode_recipe().unwrap() else {
            panic!("expected LegacyGraphics");
        };
        let flags_off = std::mem::offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, Flags);
        let captured_flags = u32::from_le_bytes(raw_desc[flags_off..flags_off + 4].try_into().unwrap());
        assert_eq!(captured_flags, 0, "captured recipe must keep un-mutated guest flags");
    }

    #[test]
    fn persist_failure_increments_capture_failures_and_skips_start_event() {
        let blob: Arc<[u8]> = Arc::from([0xCDu8; 64].as_slice());
        let key = crate::gpu::shader::fnv64(&blob);
        let recipe = Recipe::Compute {
            cs_key: key,
            flags: 0,
            node_mask: 0,
        };
        let snap = RecipeSnapshot::from_recipe(&recipe, vec![(key, Arc::clone(&blob))]);

        // 1. Replace `recipes` directory with a blocking regular file so recipe persistence fails.
        let dir_rcp = unique_temp_dir("persist-fail-rcp");
        let store_rcp = Store::open(dir_rcp.clone()).expect("open store for recipe failure test");
        let recipes_path = dir_rcp.join("recipes");
        std::fs::remove_dir(&recipes_path).expect("remove empty recipes dir");
        std::fs::write(&recipes_path, b"blocking-file").expect("create blocking file at recipes path");

        let before = capture_failures();
        assert_eq!(
            store_rcp.note_start(&snap, "compute", 4096, Some(key), false),
            None,
            "note_start must return None when recipe persistence fails"
        );
        let after_start = capture_failures();
        assert!(
            after_start >= before + 1,
            "recipe persist failure must increment capture_failures (before={before}, after={after_start})"
        );
        store_rcp.note_variant(&snap, VariantKind::IndirectWhole);
        let after_var = capture_failures();
        assert!(
            after_var >= after_start + 1,
            "variant persist failure must also increment capture_failures"
        );
        drop(store_rcp);
        let events_rcp = std::fs::read_to_string(dir_rcp.join("events.jsonl")).unwrap_or_default();
        assert!(
            events_rcp.trim().is_empty(),
            "events.jsonl must not contain Start/Variant events for an unpersisted recipe: {events_rcp:?}"
        );

        // 2. Replace `shaders` directory with a blocking regular file so shader persistence fails first.
        let dir_sh = unique_temp_dir("persist-fail-sh");
        let store_sh = Store::open(dir_sh.clone()).expect("open store for shader failure test");
        let shaders_path = dir_sh.join("shaders");
        std::fs::remove_dir(&shaders_path).expect("remove empty shaders dir");
        std::fs::write(&shaders_path, b"blocking-file").expect("create blocking file at shaders path");

        let before_sh = capture_failures();
        assert_eq!(
            store_sh.note_start(&snap, "compute", 4096, Some(key), false),
            None,
            "note_start must return None when shader persistence fails"
        );
        let after_sh = capture_failures();
        assert!(
            after_sh >= before_sh + 1,
            "shader persist failure must increment capture_failures"
        );
        drop(store_sh);
        let events_sh = std::fs::read_to_string(dir_sh.join("events.jsonl")).unwrap_or_default();
        assert!(
            events_sh.trim().is_empty(),
            "events.jsonl must not contain Start events when shader persistence failed: {events_sh:?}"
        );
        assert!(
            !dir_sh
                .join("recipes")
                .join(format!("{:016x}.rcp", snap.id))
                .exists(),
            "recipe file must not be written when shader persistence failed"
        );

        let _ = std::fs::remove_dir_all(&dir_rcp);
        let _ = std::fs::remove_dir_all(&dir_sh);
    }
}

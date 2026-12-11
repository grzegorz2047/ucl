//! Pipeline descriptions that own what they point to, and the keys of their shaders.
use super::*;

/// A pipeline description that owns what it points to (shader blobs, input layout and its
/// semantic names), so a worker can build the pipeline after the title's memory is gone.
/// The title's borrowed root signature is cleared; translated paths install UCL's ABI signature.
#[allow(dead_code)] // the slices only keep the copies alive
pub(super) enum OwnedDesc {
    Compute(Box<D3D12_COMPUTE_PIPELINE_STATE_DESC>, Box<[Arc<[u8]>]>),
    Graphics(Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC>, Box<[Arc<[u8]>]>, Box<[D3D12_INPUT_ELEMENT_DESC]>),
    Stream([usize; 2], Box<[u8]>, Box<[Arc<[u8]>]>),
}

unsafe impl Send for OwnedDesc {}
// Every pointer in an `OwnedDesc` refers to immutable backing storage owned by the same value.
// The translated builders only read it, so one retained recipe, or a build and its translation
// ahead (`warm_graphics`), may safely share it.
unsafe impl Sync for OwnedDesc {}

/// A hash of a pipeline's shaders in their order (never 0): what `pso_async` knows a used
/// pipeline by in the next run.
/// `shaders_key` of the one shader `blob`.
pub(crate) fn shader_key(blob: &[u8]) -> u64 {
    shader_key_of_hash(crate::gpu::shader::fnv64(blob))
}

/// `shader_key` of the shader whose dump hash (`fnv64`) is `hash`.
pub(crate) fn shader_key_of_hash(hash: u64) -> u64 {
    ((0xcbf2_9ce4_8422_2325u64 ^ hash).wrapping_mul(0x0000_0100_0000_01b3)) | 1
}

pub(crate) fn shaders_key<T: AsRef<[u8]>>(blobs: &[T]) -> u64 {
    shader_set_key(blobs.iter().map(AsRef::as_ref))
}

pub(crate) fn shader_set_key<'a>(blobs: impl IntoIterator<Item = &'a [u8]>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in blobs {
        h = (h ^ crate::gpu::shader::fnv64(b.as_ref())).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h | 1
}

#[cfg(test)]
mod shaders_key_tests;

impl OwnedDesc {
    fn shader_blobs(&self) -> &[Arc<[u8]>] {
        match self {
            OwnedDesc::Compute(_, b) => b,
            OwnedDesc::Graphics(_, b, ..) => b,
            OwnedDesc::Stream(_, _, b) => b,
        }
    }

    pub(super) fn shader_parts(&self) -> Vec<u64> {
        self.shader_blobs().iter().map(|b| shader_key(b)).collect()
    }

    /// The key of its shaders, and each shader's (`shader_key`, in its own order).
    pub(super) fn shaders_key(&self) -> (u64, Vec<u64>) {
        let blobs = self.shader_blobs();
        let key = shaders_key(blobs);
        // each shader by itself too: what a title's shader preparation translates before the
        // next run (`pso_async::earlier_used_shaders`)
        let parts = self.shader_parts();
        super::super::pso_async::shaders_of(key, parts.clone());
        (key, parts)
    }

    /// A graphics pipeline's entry for the next run's preparation (`gfx_records`), of the set
    /// `key` whose shaders' keys are `parts`, or an eligible mesh stream's entry.
    pub(super) unsafe fn record(&self, key: u64, parts: &[u64]) -> Option<Vec<u8>> {
        if let OwnedDesc::Stream(_, stream, _) = self {
            return record_mesh_stream(stream);
        }
        let OwnedDesc::Graphics(d, ..) = self else { return None };
        // (`own_graphics` copied the stages it has, in this order)
        let mut parts = parts.iter();
        let mut shaders = [0u64; 5];
        for (s, b) in shaders.iter_mut().zip([&d.VS, &d.PS, &d.DS, &d.HS, &d.GS]) {
            if !b.pShaderBytecode.is_null() && b.BytecodeLength != 0 {
                *s = *parts.next()?;
            }
        }
        Some(super::super::gfx_records::encode(key, shaders, d))
    }

    pub(super) fn ptr(&self) -> *const c_void {
        match self {
            OwnedDesc::Compute(d, _) => &**d as *const _ as *const c_void,
            OwnedDesc::Graphics(d, ..) => &**d as *const _ as *const c_void,
            OwnedDesc::Stream(d, ..) => d.as_ptr() as *const c_void,
        }
    }
}

const SHADER_BLOB_SHARDS: usize = 32;
type ShaderBlobBucket = Vec<std::sync::Weak<[u8]>>;
static SHADER_BLOBS: [Mutex<Option<HashMap<(u64, usize), ShaderBlobBucket>>>; SHADER_BLOB_SHARDS] =
    [const { Mutex::new(None) }; SHADER_BLOB_SHARDS];

/// Deduplicate immutable shader blobs across lazy `OwnedDesc` instances using weak references.
/// Titles that register tens of thousands of pipeline state variants reuse the same shader code
/// across many descriptors; sharing one `Arc<[u8]>` per unique blob saves over 1 GiB of heap RAM
/// while releasing blobs automatically once no descriptor references them.
fn intern_shader_blob(bytes: &[u8]) -> Arc<[u8]> {
    let hash = crate::gpu::shader::fnv64(bytes);
    let key = (hash, bytes.len());
    let shard = &SHADER_BLOBS[(hash as usize) & (SHADER_BLOB_SHARDS - 1)];
    let mut g = shard.lock().unwrap();
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(bucket) = map.get_mut(&key) {
        let mut found = None;
        bucket.retain(|w| match w.upgrade() {
            Some(arc) => {
                if found.is_none() && arc.as_ref() == bytes {
                    found = Some(arc);
                }
                true
            }
            None => false,
        });
        if let Some(arc) = found {
            return arc;
        }
        if bucket.is_empty() {
            map.remove(&key);
        }
    }
    if map.len() >= 128 && map.len().is_power_of_two() {
        map.retain(|_, bucket| {
            bucket.retain(|w| w.strong_count() != 0);
            !bucket.is_empty()
        });
    }
    let arc: Arc<[u8]> = bytes.into();
    map.entry(key).or_default().push(Arc::downgrade(&arc));
    arc
}

/// Copy a shader blob into `blobs` (deduplicated) and point `b` at the copy.
unsafe fn own_shader(b: &mut D3D12_SHADER_BYTECODE, blobs: &mut Vec<Arc<[u8]>>) {
    if let Some(bytes) = shader_bytes(b) {
        blobs.push(intern_shader_blob(bytes));
        let v = blobs.last().unwrap();
        *b = bytecode(v);
    } else {
        *b = D3D12_SHADER_BYTECODE::default();
    }
}

/// Intern D3D12 input-layout semantic names (`"POSITION"`, `"TEXCOORD"`, etc.) to avoid
/// allocating hundreds of thousands of duplicate `CString`s across tens of thousands of lazy PSOs.
fn intern_semantic_name(name: &std::ffi::CStr) -> &'static std::ffi::CStr {
    static NAMES: Mutex<Option<HashSet<&'static std::ffi::CStr>>> = Mutex::new(None);
    let mut g = NAMES.lock().unwrap();
    let set = g.get_or_insert_with(HashSet::new);
    if let Some(&existing) = set.get(name) {
        return existing;
    }
    let leaked: &'static std::ffi::CStr = Box::leak(name.to_owned().into_boxed_c_str());
    set.insert(leaked);
    leaked
}

pub(super) unsafe fn own_compute(desc: *const c_void) -> Option<OwnedDesc> {
    let mut d: Box<D3D12_COMPUTE_PIPELINE_STATE_DESC> = Box::new(std::ptr::read(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC));
    let mut blobs = Vec::with_capacity(1);
    own_shader(&mut d.CS, &mut blobs);
    // Console translation installs its ABI root signature. Do not retain the title's borrowed one.
    d.pRootSignature = std::mem::ManuallyDrop::new(None);
    d.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    Some(OwnedDesc::Compute(d, blobs.into_boxed_slice()))
}

/// None with stream output (not copied; such pipelines are built in the call).
pub(super) unsafe fn own_graphics(desc: *const c_void) -> Option<OwnedDesc> {
    let mut d: Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC> = Box::new(std::ptr::read(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC));
    if d.StreamOutput.NumEntries > 0 || d.StreamOutput.NumStrides > 0 {
        return None;
    }
    // Counts are zero, so the pointers are semantically unused; clear them rather than retain
    // borrowed title addresses in an object declared safe to share and possibly reuse.
    d.StreamOutput = D3D12_STREAM_OUTPUT_DESC::default();
    let mut blobs = Vec::with_capacity(2);
    for b in [&mut d.VS, &mut d.PS, &mut d.DS, &mut d.HS, &mut d.GS] {
        own_shader(b, &mut blobs);
    }
    // Console translation installs its ABI root signature. Do not retain the title's borrowed one.
    d.pRootSignature = std::mem::ManuallyDrop::new(None);
    let n = d.InputLayout.NumElements as usize;
    let mut elems = Vec::new();
    if n > 0 && !d.InputLayout.pInputElementDescs.is_null() {
        elems = std::slice::from_raw_parts(d.InputLayout.pInputElementDescs, n).to_vec();
        for e in &mut elems {
            let name = intern_semantic_name(std::ffi::CStr::from_ptr(e.SemanticName.0 as *const std::ffi::c_char));
            e.SemanticName = PCSTR(name.as_ptr() as *const u8);
        }
    }
    let elems = elems.into_boxed_slice();
    d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: if elems.is_empty() { std::ptr::null() } else { elems.as_ptr() }, NumElements: elems.len() as u32 };
    d.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    Some(OwnedDesc::Graphics(d, blobs.into_boxed_slice(), elems))
}

/// A pipeline state stream with its shaders copied. None when the stream is unreadable or
/// truncated, a shader pointer is unreadable, or another subobject points at title memory
/// (input layout, stream output, view instancing).
pub(super) unsafe fn own_stream(desc: *const c_void) -> Option<OwnedDesc> {
    if !crate::gpu::shader::readable(desc as usize, 16) {
        return None;
    }
    let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
    if !crate::gpu::shader::readable(base, size) {
        return None;
    }
    let mut buf = std::slice::from_raw_parts(base as *const u8, size).to_vec();
    let mut blobs: Vec<Arc<[u8]>> = Vec::with_capacity(2);
    let mut off = 0usize;
    while off + 8 <= size {
        let ty = u32::from_le_bytes(buf[off..off + 4].try_into().ok()?);
        let (psize, palign) = super::super::null::subobject_payload(ty)?;
        let at = off.checked_add(if palign == 8 { 8 } else { 4 })?;
        let end = at.checked_add(psize)?;
        if end > size {
            return None;
        }
        let word = |buf: &[u8], k: usize| u64::from_le_bytes(buf[at + 8 * k..at + 8 * k + 8].try_into().unwrap());
        match ty {
            // Translated streams install UCL's ABI root signature.
            0 => buf[at..end].fill(0),
            1..=6 | 24 | 25 => {
                let (p, n) = (word(&buf, 0) as usize, word(&buf, 1) as usize);
                if p == 0 || n == 0 {
                    buf[at..at + 16].fill(0);
                } else if crate::gpu::shader::readable(p, n) {
                    blobs.push(intern_shader_blob(std::slice::from_raw_parts(p as *const u8, n)));
                    buf[at..at + 8].copy_from_slice(&(blobs.last().unwrap().as_ptr() as u64).to_le_bytes());
                } else {
                    return None;
                }
            }
            7 | 12 | 22 if buf[at..end].iter().any(|&b| b != 0) => return None,
            19 => buf[at..at + 16].fill(0),
            _ => {}
        }
        off = end.checked_add(7)? & !7;
    }
    let buf = buf.into_boxed_slice();
    let d = [buf.len(), buf.as_ptr() as usize];
    Some(OwnedDesc::Stream(d, buf, blobs.into_boxed_slice()))
}

#[cfg(test)]
mod owned_desc_tests;

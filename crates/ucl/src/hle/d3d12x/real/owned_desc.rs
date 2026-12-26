//! Pipeline descriptions that own what they point to, and the keys of their shaders.
use super::*;

/// A pipeline description that owns what it points to (shader blobs, input layout and its
/// semantic names, view-instancing locations), so a worker can build the pipeline after the
/// title's memory is gone.
/// The title's borrowed root signature is cleared; translated paths install UCL's ABI signature.
#[allow(dead_code)] // the slices only keep the copies alive
pub(super) enum OwnedDesc {
    Compute(
        Box<D3D12_COMPUTE_PIPELINE_STATE_DESC>,
        Box<[Arc<[u8]>]>,
        Option<Arc<super::super::pso_recipes::RecipeSnapshot>>,
    ),
    Graphics(
        Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC>,
        Box<[Arc<[u8]>]>,
        Box<[D3D12_INPUT_ELEMENT_DESC]>,
        Option<Arc<super::super::pso_recipes::RecipeSnapshot>>,
    ),
    Stream(
        [usize; 2],
        Box<[u8]>,
        Box<[Arc<[u8]>]>,
        Box<[Arc<[D3D12_INPUT_ELEMENT_DESC]>]>,
        Box<[Arc<[D3D12_VIEW_INSTANCE_LOCATION]>]>,
        Option<Arc<super::super::pso_recipes::RecipeSnapshot>>,
    ),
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
    pub(super) fn shader_blobs(&self) -> &[Arc<[u8]>] {
        match self {
            OwnedDesc::Compute(_, b, _) => b,
            OwnedDesc::Graphics(_, b, ..) => b,
            OwnedDesc::Stream(_, _, b, ..) => b,
        }
    }

    pub(super) fn recipe_snapshot(&self) -> Option<&Arc<super::super::pso_recipes::RecipeSnapshot>> {
        match self {
            OwnedDesc::Compute(_, _, r)
            | OwnedDesc::Graphics(_, _, _, r)
            | OwnedDesc::Stream(_, _, _, _, _, r) => r.as_ref(),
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
    /// `key` whose shaders' keys are `parts`, or an eligible mesh / native graphics stream's entry.
    pub(super) unsafe fn record(&self, key: u64, parts: &[u64]) -> Option<Vec<u8>> {
        if let OwnedDesc::Stream(_, stream, ..) = self {
            return record_mesh_stream(stream).or_else(|| record_graphics_stream(stream));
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
            OwnedDesc::Compute(d, ..) => &**d as *const _ as *const c_void,
            OwnedDesc::Graphics(d, ..) => &**d as *const _ as *const c_void,
            OwnedDesc::Stream(d, ..) => d.as_ptr() as *const c_void,
        }
    }

    /// This description without its shaders, for `with_shaders` to complete again: their lengths
    /// stay, their pointers are cleared, or in a stream give the shader's place in `shader_blobs`.
    /// Given back as it was when a shader pointer is not one of its blobs.
    pub(super) fn without_shaders(mut self) -> Result<Self, Self> {
        match &mut self {
            OwnedDesc::Compute(d, blobs, _) => {
                d.CS.pShaderBytecode = std::ptr::null();
                *blobs = Box::default();
            }
            OwnedDesc::Graphics(d, blobs, ..) => {
                for b in [&mut d.VS, &mut d.PS, &mut d.DS, &mut d.HS, &mut d.GS] {
                    b.pShaderBytecode = std::ptr::null();
                }
                *blobs = Box::default();
            }
            OwnedDesc::Stream(_, buf, blobs, ..) => {
                let Some(at) = stream_shader_offsets(buf) else { return Err(self) };
                let places: Option<Vec<usize>> = at
                    .iter()
                    .map(|&at| {
                        let p = u64::from_le_bytes(buf[at..at + 8].try_into().unwrap());
                        blobs.iter().position(|b| b.as_ptr() as u64 == p)
                    })
                    .collect();
                let Some(places) = places else { return Err(self) };
                for (&at, place) in at.iter().zip(places) {
                    buf[at..at + 8].copy_from_slice(&(place as u64).to_le_bytes());
                }
                *blobs = Box::default();
            }
        }
        Ok(self)
    }

    /// A copy of a description from `without_shaders`, with `blobs` for its shaders.
    pub(super) fn with_shaders(&self, blobs: Box<[Arc<[u8]>]>) -> Option<Self> {
        Some(match self {
            OwnedDesc::Compute(d, _, recipe) => {
                let mut d = d.clone();
                d.CS = bytecode(blobs.first()?);
                OwnedDesc::Compute(d, blobs, recipe.clone())
            }
            OwnedDesc::Graphics(d, _, elems, recipe) => {
                let (mut d, elems) = (d.clone(), elems.clone());
                let mut next = blobs.iter();
                // (the order `own_graphics` took them in)
                for b in [&mut d.VS, &mut d.PS, &mut d.DS, &mut d.HS, &mut d.GS] {
                    if b.BytecodeLength != 0 {
                        *b = bytecode(next.next()?);
                    }
                }
                if !elems.is_empty() {
                    d.InputLayout.pInputElementDescs = elems.as_ptr();
                }
                OwnedDesc::Graphics(d, blobs, elems, recipe.clone())
            }
            OwnedDesc::Stream(_, buf, _, layouts, views, recipe) => {
                let mut buf = buf.clone();
                for at in stream_shader_offsets(&buf)? {
                    let place = u64::from_le_bytes(buf[at..at + 8].try_into().unwrap()) as usize;
                    buf[at..at + 8].copy_from_slice(&(blobs.get(place)?.as_ptr() as u64).to_le_bytes());
                }
                let d = [buf.len(), buf.as_ptr() as usize];
                OwnedDesc::Stream(d, buf, blobs, layouts.clone(), views.clone(), recipe.clone())
            }
        })
    }
}

/// Where the shader pointers of an owned pipeline state stream are, those with a shader.
fn stream_shader_offsets(buf: &[u8]) -> Option<Vec<usize>> {
    let (mut found, mut off) = (Vec::with_capacity(2), 0usize);
    while off < buf.len() {
        let ty = u32::from_le_bytes(buf.get(off..off + 4)?.try_into().ok()?);
        let (size, align) = super::super::null::subobject_payload(ty)?;
        let at = off + if align == 8 { 8 } else { 4 };
        if matches!(ty, 1..=6 | 24 | 25) && u64::from_le_bytes(buf.get(at + 8..at + 16)?.try_into().ok()?) != 0 {
            found.push(at);
        }
        off = (at + size + 7) & !7;
    }
    Some(found)
}

const SHADER_BLOB_SHARDS: usize = 32;
type ShaderBlobBucket = Vec<std::sync::Weak<[u8]>>;
static SHADER_BLOBS: [Mutex<Option<ShaderBlobMap>>; SHADER_BLOB_SHARDS] =
    [const { Mutex::new(None) }; SHADER_BLOB_SHARDS];

// An Arc<[u8]> stores its bytes inline. A Weak that cannot upgrade any more still
// pins this entire allocation until the last Weak is dropped. A power-of-two sweep
// during insertion misses quiet shards after the last group of PSOs was retired.
type ShaderBlobMap = HashMap<(u64, usize), ShaderBlobBucket>;

fn take_expired(
    shard: &Mutex<Option<ShaderBlobMap>>,
    retired: &mut ShaderBlobBucket,
) -> (usize, usize) {
    // All removed handles are released AFTER leaving the lock. Never wait for an
    // interning thread or grow a scratch vector while memory is tight.
    debug_assert!(retired.is_empty());
    let Ok(mut guard) = shard.try_lock() else { return (0, 0) };
    let Some(map) = guard.as_mut() else { return (0, 0) };
    let mut bytes = 0usize;
    map.retain(|&(_, len), bucket| {
        let mut i = 0;
        while i < bucket.len() && retired.len() < retired.capacity() {
            if bucket[i].strong_count() == 0 {
                retired.push(bucket.swap_remove(i));
                bytes = bytes.saturating_add(len);
            } else {
                i += 1;
            }
        }
        !bucket.is_empty()
    });
    (retired.len(), bytes)
}

pub(super) fn reclaim_expired_shader_blobs() {
    // Reuse a bounded buffer across shards. There is no call on submit or draw.
    let mut retired = ShaderBlobBucket::new();
    if retired.try_reserve_exact(256).is_err() {
        return;
    }
    let mut entries = 0;
    let mut bytes = 0usize;
    for shard in &SHADER_BLOBS {
        let (n, size) = take_expired(shard, &mut retired);
        entries += n;
        bytes = bytes.saturating_add(size);
        retired.clear();
    }
    if entries != 0 {
        // Other Weak holders and the host allocator can still retain these bytes.
        crate::xlog_info!(
            "D3D12.X: expired shader references removed={} payload_KiB={}",
            entries, bytes >> 10,
        );
    }
}

#[cfg(test)]
pub(super) fn insert_expired_shader_blob_for_test(bytes: &[u8]) -> (u64, usize) {
    let hash = crate::gpu::shader::fnv64(bytes);
    let key = (hash, bytes.len());
    let arc: Arc<[u8]> = bytes.into();
    let weak = Arc::downgrade(&arc);
    drop(arc);
    let shard = &SHADER_BLOBS[(hash as usize) & (SHADER_BLOB_SHARDS - 1)];
    let mut g = shard.lock().unwrap();
    g.get_or_insert_with(HashMap::new).entry(key).or_default().push(weak);
    key
}

#[cfg(test)]
pub(super) fn has_shader_blob_key_for_test(key: (u64, usize)) -> bool {
    let shard = &SHADER_BLOBS[(key.0 as usize) & (SHADER_BLOB_SHARDS - 1)];
    let g = shard.lock().unwrap();
    g.as_ref().is_some_and(|m| m.contains_key(&key))
}

/// Deduplicate immutable shader blobs across lazy `OwnedDesc` instances using weak references.
/// Titles that register tens of thousands of pipeline state variants reuse the same shader code
/// across many descriptors; sharing one `Arc<[u8]>` per unique blob saves over 1 GiB of heap RAM
/// while keeping live shader lifetime independent from the weak lookup table.
pub(super) fn intern_shader_blob(bytes: &[u8]) -> Arc<[u8]> {
    let hash = crate::gpu::shader::fnv64(bytes);
    let key = (hash, bytes.len());
    let shard = &SHADER_BLOBS[(hash as usize) & (SHADER_BLOB_SHARDS - 1)];
    let mut g = shard.lock().unwrap();
    intern_shader_in(g.get_or_insert_with(HashMap::new), key, bytes)
}

#[inline]
fn intern_shader_in(
    map: &mut HashMap<(u64, usize), ShaderBlobBucket>,
    key: (u64, usize),
    bytes: &[u8],
) -> Arc<[u8]> {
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
    let blobs = blobs.into_boxed_slice();
    let recipe = if super::super::pso_recipes::enabled() {
        super::super::pso_recipes::current_recipe().or_else(|| {
            blobs.first().and_then(|cs| {
                super::super::pso_recipes::snapshot_compute(d.Flags.0, d.NodeMask, Arc::clone(cs))
            })
        })
    } else {
        None
    };
    Some(OwnedDesc::Compute(d, blobs, recipe))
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
    let blobs = blobs.into_boxed_slice();
    let recipe = if super::super::pso_recipes::enabled() {
        super::super::pso_recipes::current_recipe()
            .or_else(|| super::super::pso_recipes::snapshot_graphics_with_blobs(&d, &blobs))
    } else {
        None
    };
    Some(OwnedDesc::Graphics(d, blobs, elems, recipe))
}

pub(super) const MAX_INPUT_ELEMENTS: usize = 64;
pub(super) const MAX_SEMANTIC_NAME_LEN: usize = 256;

/// Canonical pointer-free representation of one `D3D12_INPUT_ELEMENT_DESC`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CanonicalInputElement {
    /// `None` when `SemanticName` was null; `Some(bytes)` (without trailing NUL) otherwise.
    pub(super) semantic_name: Option<Vec<u8>>,
    pub(super) semantic_index: u32,
    pub(super) format: i32,
    pub(super) input_slot: u32,
    pub(super) aligned_byte_offset: u32,
    pub(super) input_slot_class: i32,
    pub(super) instance_data_step_rate: u32,
}

/// Canonical pointer-free representation of `D3D12_INPUT_LAYOUT_DESC`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct CanonicalInputLayout {
    pub(super) elements: Vec<CanonicalInputElement>,
}

/// Canonical pointer-free representation of `D3D12_VIEW_INSTANCING_DESC`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct CanonicalViewInstancing {
    pub(super) flags: i32,
    pub(super) locations: Vec<(u32, u32)>,
}

impl CanonicalViewInstancing {
    pub(super) fn is_inert(&self) -> bool {
        self.locations.is_empty() && self.flags == 0
    }
}

/// Read a bounded NUL-terminated C string from readable memory without crossing into unmapped
/// pages. Returns `None` if null, unreadable, or lacking a NUL terminator within
/// `MAX_SEMANTIC_NAME_LEN` bytes.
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

/// Checked decoder from a raw `INPUT_LAYOUT` (12) subobject payload into its canonical
/// pointer-free representation. Shared by `own_stream`, `two_pass_identity::stream_key`, and
/// `record_graphics_stream` so ownership, cache keys, and history records never diverge.
pub(super) unsafe fn decode_input_layout_subobject(payload: &[u8]) -> Option<CanonicalInputLayout> {
    if payload.len() < std::mem::size_of::<D3D12_INPUT_LAYOUT_DESC>() {
        return None;
    }
    let state: D3D12_INPUT_LAYOUT_DESC = std::ptr::read_unaligned(payload.as_ptr().cast());
    if state.NumElements == 0 {
        return Some(CanonicalInputLayout::default());
    }
    let n = state.NumElements as usize;
    if n > MAX_INPUT_ELEMENTS || state.pInputElementDescs.is_null() {
        return None;
    }
    let bytes = n.checked_mul(std::mem::size_of::<D3D12_INPUT_ELEMENT_DESC>())?;
    if !crate::gpu::shader::readable(state.pInputElementDescs as usize, bytes) {
        return None;
    }
    let mut elements = Vec::with_capacity(n);
    for i in 0..n {
        let e = std::ptr::read_unaligned(state.pInputElementDescs.add(i));
        let semantic_name = if e.SemanticName.0.is_null() {
            None
        } else {
            Some(read_readable_cstr_bytes(e.SemanticName.0)?)
        };
        elements.push(CanonicalInputElement {
            semantic_name,
            semantic_index: e.SemanticIndex,
            format: e.Format.0,
            input_slot: e.InputSlot,
            aligned_byte_offset: e.AlignedByteOffset,
            input_slot_class: e.InputSlotClass.0,
            instance_data_step_rate: e.InstanceDataStepRate,
        });
    }
    Some(CanonicalInputLayout { elements })
}

/// Checked decoder from a raw `VIEW_INSTANCING` (22) subobject payload into its canonical
/// pointer-free representation. Shared by `own_stream`, `two_pass_identity::stream_key`, and
/// `record_graphics_stream`.
pub(super) unsafe fn decode_view_instancing_subobject(payload: &[u8]) -> Option<CanonicalViewInstancing> {
    if payload.len() < std::mem::size_of::<D3D12_VIEW_INSTANCING_DESC>() {
        return None;
    }
    let state: D3D12_VIEW_INSTANCING_DESC = std::ptr::read_unaligned(payload.as_ptr().cast());
    if state.ViewInstanceCount > D3D12_MAX_VIEW_INSTANCE_COUNT {
        return None;
    }
    let n = state.ViewInstanceCount as usize;
    if n == 0 {
        return Some(CanonicalViewInstancing { flags: state.Flags.0, locations: Vec::new() });
    }
    if state.pViewInstanceLocations.is_null() {
        return None;
    }
    let bytes = n.checked_mul(std::mem::size_of::<D3D12_VIEW_INSTANCE_LOCATION>())?;
    if !crate::gpu::shader::readable(state.pViewInstanceLocations as usize, bytes) {
        return None;
    }
    let mut locations = Vec::with_capacity(n);
    for i in 0..n {
        let loc = std::ptr::read_unaligned(state.pViewInstanceLocations.add(i));
        locations.push((loc.ViewportArrayIndex, loc.RenderTargetArrayIndex));
    }
    Some(CanonicalViewInstancing { flags: state.Flags.0, locations })
}

/// Canonical stage order for `OwnedDesc::Stream`'s shader blob list so `OwnedDesc::shaders_key()`
/// matches `gfx_records` (`[VS, PS, DS, HS, GS]` for graphics streams and `[MS/AS, PS]` for mesh
/// streams) even when `PS` or `GS` precedes `VS`/`MS` in the raw stream buffer.
const fn stream_shader_stage_rank(ty: u32) -> u8 {
    match ty {
        1 => 0,  // VS
        25 => 1, // MS
        24 => 2, // AS (including console MS in AS slot)
        2 => 3,  // PS
        3 => 4,  // DS
        4 => 5,  // HS
        5 => 6,  // GS
        6 => 7,  // CS
        _ => 8,
    }
}

/// A pipeline state stream with its shaders, input layouts (plus semantic names), and
/// view-instancing location arrays deep-copied into stable heap backing storage.
/// None when the stream is unreadable, truncated, or unaligned, any referenced pointer is
/// unreadable, or stream output is active.
pub(super) unsafe fn own_stream(desc: *const c_void) -> Option<OwnedDesc> {
    if !crate::gpu::shader::readable(desc as usize, 16) {
        return None;
    }
    let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
    if !crate::gpu::shader::readable(base, size) {
        return None;
    }
    let mut buf = std::slice::from_raw_parts(base as *const u8, size).to_vec();
    let mut blobs: Vec<(u8, Arc<[u8]>)> = Vec::with_capacity(2);
    let mut input_layouts: Vec<Arc<[D3D12_INPUT_ELEMENT_DESC]>> = Vec::new();
    let mut view_instancing: Vec<Arc<[D3D12_VIEW_INSTANCE_LOCATION]>> = Vec::new();
    let mut off = 0usize;
    while off < size {
        if off.checked_add(8)? > size {
            return None;
        }
        let ty = u32::from_le_bytes(buf[off..off + 4].try_into().ok()?);
        let (psize, palign) = super::super::null::subobject_payload(ty)?;
        let at = off.checked_add(if palign == 8 { 8 } else { 4 })?;
        let end = at.checked_add(psize)?;
        let next = end.checked_add(7)? & !7;
        if next > size {
            return None;
        }
        let word = |buf: &[u8], k: usize| u64::from_le_bytes(buf[at + 8 * k..at + 8 * k + 8].try_into().unwrap());
        match ty {
            // Translated streams install UCL's ABI root signature.
            0 => buf[at..end].fill(0),
            1..=6 | 24 | 25 => {
                let (p, n) = (word(&buf, 0) as usize, word(&buf, 1) as usize);
                if n == 0 {
                    buf[at..at + 16].fill(0);
                } else if p != 0 && crate::gpu::shader::readable(p, n) {
                    let blob = intern_shader_blob(std::slice::from_raw_parts(p as *const u8, n));
                    buf[at..at + 8].copy_from_slice(&(blob.as_ptr() as u64).to_le_bytes());
                    blobs.push((stream_shader_stage_rank(ty), blob));
                } else {
                    return None;
                }
            }
            7 => {
                if end - at < std::mem::size_of::<D3D12_STREAM_OUTPUT_DESC>() {
                    return None;
                }
                let so: D3D12_STREAM_OUTPUT_DESC = std::ptr::read_unaligned(buf[at..end].as_ptr().cast());
                if so.NumEntries != 0 || so.NumStrides != 0 || so.RasterizedStream != 0 {
                    return None;
                }
                buf[at..end].fill(0);
            }
            12 => {
                let il = decode_input_layout_subobject(&buf[at..end])?;
                buf[at..end].fill(0);
                if !il.elements.is_empty() {
                    let mut elems = Vec::with_capacity(il.elements.len());
                    for e in &il.elements {
                        let semantic_ptr = match &e.semantic_name {
                            Some(bytes) => {
                                let mut nul = [0u8; MAX_SEMANTIC_NAME_LEN + 1];
                                nul[..bytes.len()].copy_from_slice(bytes);
                                let cstr = std::ffi::CStr::from_bytes_with_nul(&nul[..=bytes.len()]).ok()?;
                                PCSTR(intern_semantic_name(cstr).as_ptr() as *const u8)
                            }
                            None => PCSTR(std::ptr::null()),
                        };
                        elems.push(D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: semantic_ptr,
                            SemanticIndex: e.semantic_index,
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(e.format),
                            InputSlot: e.input_slot,
                            AlignedByteOffset: e.aligned_byte_offset,
                            InputSlotClass: D3D12_INPUT_CLASSIFICATION(e.input_slot_class),
                            InstanceDataStepRate: e.instance_data_step_rate,
                        });
                    }
                    // Move into `Arc<[T]>` first so its heap address is fixed and shared-aliased
                    // before patching the stream buffer.
                    let shared: Arc<[D3D12_INPUT_ELEMENT_DESC]> = Arc::from(elems);
                    let ptr_off = at + std::mem::offset_of!(D3D12_INPUT_LAYOUT_DESC, pInputElementDescs);
                    let count_off = at + std::mem::offset_of!(D3D12_INPUT_LAYOUT_DESC, NumElements);
                    buf[ptr_off..ptr_off + 8].copy_from_slice(&(shared.as_ptr() as u64).to_le_bytes());
                    buf[count_off..count_off + 4].copy_from_slice(&(shared.len() as u32).to_le_bytes());
                    input_layouts.push(shared);
                }
            }
            19 => buf[at..at + 16].fill(0),
            22 => {
                let vi = decode_view_instancing_subobject(&buf[at..end])?;
                buf[at..end].fill(0);
                let flags_off = at + std::mem::offset_of!(D3D12_VIEW_INSTANCING_DESC, Flags);
                buf[flags_off..flags_off + 4].copy_from_slice(&vi.flags.to_le_bytes());
                if !vi.locations.is_empty() {
                    let locs: Vec<D3D12_VIEW_INSTANCE_LOCATION> = vi
                        .locations
                        .iter()
                        .map(|&(vp, rt)| D3D12_VIEW_INSTANCE_LOCATION {
                            ViewportArrayIndex: vp,
                            RenderTargetArrayIndex: rt,
                        })
                        .collect();
                    // Move into `Arc<[T]>` first so its heap address is fixed and shared-aliased
                    // before patching the stream buffer.
                    let shared: Arc<[D3D12_VIEW_INSTANCE_LOCATION]> = Arc::from(locs);
                    let count_off = at + std::mem::offset_of!(D3D12_VIEW_INSTANCING_DESC, ViewInstanceCount);
                    let ptr_off = at + std::mem::offset_of!(D3D12_VIEW_INSTANCING_DESC, pViewInstanceLocations);
                    buf[count_off..count_off + 4].copy_from_slice(&(shared.len() as u32).to_le_bytes());
                    buf[ptr_off..ptr_off + 8].copy_from_slice(&(shared.as_ptr() as u64).to_le_bytes());
                    view_instancing.push(shared);
                }
            }
            _ => {}
        }
        off = next;
    }
    if off != size {
        return None;
    }
    blobs.sort_by_key(|(rank, _)| *rank);
    let blobs: Box<[Arc<[u8]>]> = blobs.into_iter().map(|(_, b)| b).collect();
    let buf = buf.into_boxed_slice();
    let recipe = if super::super::pso_recipes::enabled() {
        super::super::pso_recipes::current_recipe()
            .or_else(|| super::super::pso_recipes::snapshot_stream_with_blobs(&buf, &blobs))
    } else {
        None
    };
    let d = [buf.len(), buf.as_ptr() as usize];
    Some(OwnedDesc::Stream(
        d,
        buf,
        blobs,
        input_layouts.into_boxed_slice(),
        view_instancing.into_boxed_slice(),
        recipe,
    ))
}

#[cfg(test)]
mod tests;

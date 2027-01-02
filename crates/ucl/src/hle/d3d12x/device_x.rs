//! The console device's own methods and the PC ones whose arguments differ on the console.
//!
//! The console's ID3D12Device has the PC ID3D12Device methods at slots 0–43; from 44 on its
//! vtable holds console extensions (as observed on game B): CreatePlacedResourceX #44,
//! CreateCommandQueueX #48, SetDebugFlagsX #52, CreateDerivedPipelineStateX #55, the
//! pipeline-state (de)serialisation
//! #56 / #57 / #66 / #67, CreateGraphicsPipelineStateX #60, CreateSamplerX #61,
//! CreateComputePipelineStateX #62, CreateCommandListX #73, page pools #74 / #75, the frame
//! clock #78–#81 (`frame`), CreatePipelineState #86 (streams, mesh shaders). A title call
//! of any other extension slot is logged and answered S_OK (`real::class_for`) – not run as
//! the PC method at that index.
//!
//! Console queue and list types add DMA (0x10, the copy engine); console queue priorities
//! are mapped onto PC ones.

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, AtomicI8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::core::GUID;

use super::real;
use super::texture_cost::{self, Part};
use crate::util::{HRESULT, S_OK};

const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
const E_NOTIMPL: HRESULT = 0x8000_4001u32 as i32;
const E_ACCESSDENIED: HRESULT = 0x8007_0005u32 as i32;
const E_FAIL: HRESULT = 0x8000_4005u32 as i32;

/// D3D12_COMMAND_LIST_TYPE of the console's DMA (copy) engine
pub const XBOX_TYPE_DMA: u32 = 0x10;
/// IID of the console's DMA command list (created as a PC graphics command list)
const IID_XBOX_DMA_COMMAND_LIST: GUID = GUID::from_u128(0x30bc77b9_8379_4b25_95de_b8588c42275d);
const IID_GRAPHICS_COMMAND_LIST: GUID = GUID::from_u128(0x5b160d0f_ac1b_4185_8ba8_b3ae42a5a455);
const IID_PIPELINE_STATE: GUID = GUID::from_u128(0x765a30f3_f624_4c6f_a828_ace948622445);
/// D3D12_INDIRECT_ARGUMENT_TYPE of the console's DispatchX
const XBOX_ARG_DISPATCH_X: u32 = 105;
/// D3D12_INDIRECT_ARGUMENT_TYPE of the console's DispatchMesh (a UE5 title's mesh dispatch
/// signature: this one argument, stride 16)
const XBOX_ARG_DISPATCH_MESH_X: u32 = 107;

fn guid_bytes(g: &GUID) -> (u32, u16, u16, [u8; 8]) {
    (g.data1, g.data2, g.data3, g.data4)
}

fn once(counter: &AtomicU64, n: u64) -> bool {
    counter.fetch_add(1, Ordering::Relaxed) < n
}

/// a console list / allocator type → the PC one
pub fn pc_list_type(t: u32) -> u32 {
    if t == XBOX_TYPE_DMA {
        D3D12_COMMAND_LIST_TYPE_COPY.0 as u32
    } else {
        t
    }
}

/// D3D12_COMMAND_QUEUE_DESC { type, priority, flags, node mask } of the console → PC
pub fn pc_queue_desc(d: [u32; 4]) -> [u32; 4] {
    let priority = match d[1] {
        0 | 100 | 10000 => d[1], // NORMAL, HIGH, GLOBAL_REALTIME
        _ => 100,
    };
    // flags: the PC has only DISABLE_GPU_TIMEOUT (1); the console's others (a retail game: 2, 3 on
    // compute queues) are dropped – the PC refuses them with E_INVALIDARG
    if d[2] & !1 != 0 {
        static SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SEEN.swap(true, Ordering::Relaxed) {
            crate::xlog_info!("D3D12.X: command queue flags {:#x} (type {}) – the console-only bits are dropped", d[2], d[0]);
        }
    }
    [pc_list_type(d[0]), priority, d[2] & 1, if d[3] == 0 { 0 } else { 1 }]
}

/// device #8 CreateCommandQueue / #48 CreateCommandQueueX(desc, riid, queue)
pub(super) unsafe extern "system" fn create_command_queue_x(this: *mut c_void, desc: *const [u32; 4], riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let d = if desc.is_null() { [0; 4] } else { pc_queue_desc(desc.read_unaligned()) };
    let hr = real::dev_create_command_queue(this, d.as_ptr() as usize, riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        super::present::track_queue(*ppv as usize);
        super::list_x::on_queue_create(*ppv as usize, this as usize, D3D12_COMMAND_LIST_TYPE(d[0] as i32));
    }
    hr
}

/// device #9 CreateCommandAllocator(type, riid, allocator)
pub(super) unsafe extern "system" fn create_command_allocator_x(this: *mut c_void, ty: u32, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    real::dev_create_command_allocator(this, pc_list_type(ty) as usize, riid, ppv)
}

fn active_list_allocator(alloc: usize) -> usize {
    active_list_allocator_with(alloc, super::alloc_pool::current)
}

fn active_list_allocator_with(alloc: usize, current: impl FnOnce(usize) -> usize) -> usize {
    current(alloc)
}

unsafe fn create_list(this: *mut c_void, node: u32, ty: u32, alloc: usize, pso: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let dma = !riid.is_null() && guid_bytes(&*riid) == guid_bytes(&IID_XBOX_DMA_COMMAND_LIST);
    let riid = if dma { &IID_GRAPHICS_COMMAND_LIST as *const GUID } else { riid };
    let (node, ty) = (if node == 0 { 0 } else { 1 }, pc_list_type(ty) as usize);
    let hr = if super::console_list::enabled() {
        real::dev_create_command_list_x(this, node, ty, alloc, pso, riid, ppv)
    } else {
        let prepared = super::bind::PreparedNativePipeline::new(pso);
        let resolved_pso = prepared.raw();
        let pc_alloc = active_list_allocator(alloc);
        let hr = real::dev_create_command_list(this, node, ty, pc_alloc, resolved_pso, riid, ppv);
        if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
            super::list_x::on_create_with_backing(*ppv, alloc, pc_alloc, pso, D3D12_COMMAND_LIST_TYPE(ty as i32));
            prepared.commit(*ppv, alloc);
            super::dred::reset(*ppv);
            super::submit_markers::begin_list(*ppv, D3D12_COMMAND_LIST_TYPE(ty as i32), super::submit_markers::Origin::Title);
            if pso != 0 && resolved_pso != 0 {
                super::dred::mark_pipeline(*ppv, pso, resolved_pso);
            }
        }
        hr
    };
    if dma && hr >= 0 && !ppv.is_null() {
        real::readopt(*ppv, real::Kind::DmaList);
        if std::env::var_os("UCL_WATCH_DMA").is_some() {
            crate::eh::watch_writes(*ppv as usize);
        }
    }
    // the title's inline D3D12.X code writes into the list object: it gets one of the
    // console's shape (`title_list`)
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() && !super::console_list::enabled() {
        *ppv = super::title_list::wrap(*ppv);
        super::capture::list_begin(*ppv as usize, pso);
    }
    hr
}

/// device #12 CreateCommandList(node mask, type, allocator, initial pipeline, riid, list):
/// console list types and the DMA list's IID
pub(super) unsafe extern "system" fn create_command_list_pc(this: *mut c_void, node: u32, ty: u32, alloc: usize, pso: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    create_list(this, node, ty, alloc, pso, riid, ppv)
}

/// device #73 CreateCommandListX(params { type @0; node mask @8 }, allocator, initial
/// pipeline, riid, list)
pub(super) unsafe extern "system" fn create_command_list_x(this: *mut c_void, params: *const u32, alloc: usize, pso: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let (ty, node) = if params.is_null() { (0, 1) } else { (params.read_unaligned(), params.add(2).read_unaligned()) };
    create_list(this, node, ty, alloc, pso, riid, ppv)
}

/// device #60 CreateGraphicsPipelineStateX(desc, extension count, extensions, riid, pipeline):
/// the desc is a PC D3D12_GRAPHICS_PIPELINE_STATE_DESC with console shaders; the extensions
/// are not modelled
pub(super) unsafe extern "system" fn create_graphics_pso_x(this: *mut c_void, desc: *const c_void, extensions: u32, _ext: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    static N: AtomicU64 = AtomicU64::new(0);
    if extensions != 0 && once(&N, 1) {
        crate::xlog_info!("D3D12.X: CreateGraphicsPipelineStateX with {extensions} extension(s) – not modelled");
    }
    create_graphics_pso_pc(this, desc, riid, ppv)
}

/// device #10 CreateGraphicsPipelineState(desc, riid, pipeline): remembered as a base for
/// derived pipelines and tagged with `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS` when supported.
pub(super) unsafe extern "system" fn create_graphics_pso_pc(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    create_graphics_pso_tracked(this, desc, riid, ppv)
}

/// Cached result of `CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16).DynamicDepthBiasSupported`:
/// -1 = not yet probed, 0 = unsupported, 1 = supported.
static DYN_DEPTH_BIAS: AtomicI8 = AtomicI8::new(-1);

/// Query `D3D12_FEATURE_D3D12_OPTIONS16` for native dynamic depth bias support and cache it.
pub(super) fn probe_dynamic_depth_bias(dev: &ID3D12Device) -> bool {
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    let supported = unsafe {
        dev.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS16,
            &mut opts as *mut _ as *mut c_void,
            std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() as u32,
        )
        .is_ok()
            && opts.DynamicDepthBiasSupported.as_bool()
    };
    let val = if supported { 1 } else { 0 };
    if DYN_DEPTH_BIAS.swap(val, Ordering::AcqRel) != val {
        crate::xlog_info!(
            "D3D12.X: native dynamic depth bias (OPTIONS16): {}",
            if supported { "supported (ID3D12GraphicsCommandList9::RSSetDepthBias)" } else { "unsupported (using patched-PSO fallback)" }
        );
    }
    supported
}

/// Whether the D3D12 device supports `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS` /
/// `ID3D12GraphicsCommandList9::RSSetDepthBias`. Lazily probes `dev` if not yet probed.
pub(super) unsafe fn dynamic_depth_bias_supported(dev: *mut c_void) -> bool {
    match DYN_DEPTH_BIAS.load(Ordering::Acquire) {
        1 => return true,
        0 => return false,
        _ => {}
    }
    if dev.is_null() {
        return false;
    }
    ID3D12Device::from_raw_borrowed(&dev).is_some_and(probe_dynamic_depth_bias)
}

fn stream_dynamic_depth_bias_for(env: Option<&str>) -> bool {
    matches!(env.map(str::trim), Some("1") | Some("true") | Some("TRUE"))
}

#[cfg(test)]
thread_local! {
    static TEST_STREAM_DYNAMIC_DEPTH_BIAS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestStreamDynamicDepthBiasGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestStreamDynamicDepthBiasGuard {
    fn drop(&mut self) {
        TEST_STREAM_DYNAMIC_DEPTH_BIAS.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(super) fn set_stream_dynamic_depth_bias_for_test(enabled: bool) -> TestStreamDynamicDepthBiasGuard {
    let prev = TEST_STREAM_DYNAMIC_DEPTH_BIAS.with(|c| c.replace(Some(enabled)));
    TestStreamDynamicDepthBiasGuard { prev }
}

/// Env gate for injecting `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS` on stream/mesh PSOs
/// (`UCL_STREAM_DYNAMIC_DEPTH_BIAS`, default OFF; set `=1` for single-axis A/B opt-in).
pub(super) fn stream_dynamic_depth_bias_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_STREAM_DYNAMIC_DEPTH_BIAS.with(std::cell::Cell::get) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        stream_dynamic_depth_bias_for(std::env::var("UCL_STREAM_DYNAMIC_DEPTH_BIAS").ok().as_deref())
    })
}

/// Create a graphics PSO, enabling `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS` when the
/// device supports it (retrying without the flag if creation fails), and record it as a base.
unsafe fn create_graphics_pso_tracked(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let _raw_recipe = if super::pso_recipes::enabled() {
        super::pso_recipes::enter_raw_legacy_graphics(desc)
    } else {
        None
    };
    let mut used_dynamic = false;
    let hr = if !desc.is_null() && crate::gpu::shader::readable(desc as usize, GFX_DESC) {
        let orig = GfxDesc((desc as *const [u8; GFX_DESC]).read_unaligned());
        let already_dynamic = rd32(&orig.0, PSO_FLAGS) & FLAG_DYNAMIC_DEPTH_BIAS != 0;
        let want_dynamic = !already_dynamic && rd32(&orig.0, SO_ENTRIES) == 0 && dynamic_depth_bias_supported(this);
        if want_dynamic {
            let mut dyn_desc = orig;
            enable_dynamic_depth_bias(&mut dyn_desc.0);
            let hr = real::dev_create_graphics_pso(this, dyn_desc.0.as_ptr() as *const c_void, riid, ppv);
            if hr >= 0 {
                used_dynamic = true;
                hr
            } else {
                real::dev_create_graphics_pso(this, desc, riid, ppv)
            }
        } else {
            used_dynamic = already_dynamic;
            real::dev_create_graphics_pso(this, desc, riid, ppv)
        }
    } else {
        real::dev_create_graphics_pso(this, desc, riid, ppv)
    };
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        note_base(*ppv, desc, used_dynamic);
    }
    hr
}

/// size of D3D12_GRAPHICS_PIPELINE_STATE_DESC
const GFX_DESC: usize = 0x290;
/// VS, PS, DS, HS, GS { bytecode; length } in the desc
const STAGES: [usize; 5] = [0x08, 0x18, 0x28, 0x38, 0x48];
const SO_ENTRIES: usize = 0x60;
const INPUT_LAYOUT: usize = 0x228;
const CACHED_PSO: usize = 0x278;
/// Flags field in D3D12_GRAPHICS_PIPELINE_STATE_DESC
const PSO_FLAGS: usize = 0x288;
pub(super) const FLAG_DYNAMIC_DEPTH_BIAS: u32 = D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS.0 as u32;
/// RasterizerState.{DepthBias, DepthBiasClamp, SlopeScaledDepthBias} in D3D12_GRAPHICS_PIPELINE_STATE_DESC
const RASTERIZER_DEPTH_BIAS: usize = 0x1D0;
const RASTERIZER_DEPTH_BIAS_CLAMP: usize = 0x1D4;
const RASTERIZER_SLOPE_SCALED_DEPTH_BIAS: usize = 0x1D8;
/// Maximum cached depth-bias PSO variants across all base pipelines
const MAX_DEPTH_BIAS_PSOS: usize = 1024;
/// CreateDerivedPipelineStateX patch: { u32 part; payload } at this stride (the largest
/// payload is the blend state)
const PATCH: usize = 0x14C;

/// Dynamic depth-bias override from `RSSetDepthBiasX`, stored as canonical f32 bits for hashing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(super) struct DepthBias {
    pub bias: u32,
    pub clamp: u32,
    pub slope: u32,
}

impl DepthBias {
    pub(super) const ZERO: Self = Self { bias: 0, clamp: 0, slope: 0 };

    fn canon(v: f32) -> u32 {
        if v == 0.0 {
            0.0f32.to_bits()
        } else {
            v.to_bits()
        }
    }

    pub(super) fn new(bias: f32, clamp: f32, slope: f32) -> Self {
        Self { bias: Self::canon(bias), clamp: Self::canon(clamp), slope: Self::canon(slope) }
    }

    pub(super) fn is_zero(self) -> bool {
        self == Self::ZERO
    }

    pub(super) fn depth_bias(self) -> f32 {
        f32::from_bits(self.bias)
    }

    pub(super) fn depth_bias_clamp(self) -> f32 {
        f32::from_bits(self.clamp)
    }

    pub(super) fn slope_scaled_depth_bias(self) -> f32 {
        f32::from_bits(self.slope)
    }

    pub(super) fn from_desc(d: &[u8; GFX_DESC]) -> Self {
        let bias = i32::from_le_bytes(d[RASTERIZER_DEPTH_BIAS..RASTERIZER_DEPTH_BIAS + 4].try_into().unwrap()) as f32;
        let clamp = f32::from_le_bytes(d[RASTERIZER_DEPTH_BIAS_CLAMP..RASTERIZER_DEPTH_BIAS_CLAMP + 4].try_into().unwrap());
        let slope = f32::from_le_bytes(d[RASTERIZER_SLOPE_SCALED_DEPTH_BIAS..RASTERIZER_SLOPE_SCALED_DEPTH_BIAS + 4].try_into().unwrap());
        Self::new(bias, clamp, slope)
    }

    pub(super) fn patch_desc(self, d: &mut [u8; GFX_DESC]) {
        let bias_i32 = self.depth_bias().round() as i32;
        d[RASTERIZER_DEPTH_BIAS..RASTERIZER_DEPTH_BIAS + 4].copy_from_slice(&bias_i32.to_le_bytes());
        d[RASTERIZER_DEPTH_BIAS_CLAMP..RASTERIZER_DEPTH_BIAS_CLAMP + 4].copy_from_slice(&self.clamp.to_le_bytes());
        d[RASTERIZER_SLOPE_SCALED_DEPTH_BIAS..RASTERIZER_SLOPE_SCALED_DEPTH_BIAS + 4].copy_from_slice(&self.slope.to_le_bytes());
    }
}

fn enable_dynamic_depth_bias(d: &mut [u8; GFX_DESC]) {
    let flags = rd32(d, PSO_FLAGS) | FLAG_DYNAMIC_DEPTH_BIAS;
    d[PSO_FLAGS..PSO_FLAGS + 4].copy_from_slice(&flags.to_le_bytes());
}

fn clear_dynamic_depth_bias(d: &mut [u8; GFX_DESC]) {
    let flags = rd32(d, PSO_FLAGS) & !FLAG_DYNAMIC_DEPTH_BIAS;
    d[PSO_FLAGS..PSO_FLAGS + 4].copy_from_slice(&flags.to_le_bytes());
}

/// A graphics pipeline desc as bytes, aligned like the struct for the runtime's reads.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct GfxDesc([u8; GFX_DESC]);

/// A title graphics pipeline's description, kept for CreateDerivedPipelineStateX and the
/// patched-PSO fallback of RSSetDepthBiasX. Input layout is copied and stage shader bytecodes are
/// interned into a shared pool (`Arc<[u8]>`) so tens of thousands of PSOs sharing a few thousand
/// unique shaders hold only one copy per unique shader and stay valid after the title frees its
/// original bytecode buffers.
struct Base {
    desc: GfxDesc,
    shader_blobs: [Option<Arc<[u8]>>; 5],
    /// The stages whose bytecode is on the shader shelf and not in `shader_blobs`.
    shelved: [Option<real::ShelfRef>; 5],
    /// Whether this PSO was created with `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS`.
    dynamic_depth_bias: bool,
    /// Original static `RasterizerState.{DepthBias, DepthBiasClamp, SlopeScaledDepthBias}`.
    static_bias: DepthBias,
    _elems: Vec<[u8; 32]>,
    _names: Vec<CString>,
}

// the desc points into `_elems` / `_names` and `shader_blobs` owns shared bytecode; nothing is mutated
unsafe impl Send for Base {}
unsafe impl Sync for Base {}

impl Base {
    /// Clone the pipeline description with stage shader pointers bound to the blobs returned with
    /// it. None when a shader on the shelf cannot be read back.
    fn desc_with_owned_shaders(&self) -> Option<(GfxDesc, [Option<Arc<[u8]>>; 5])> {
        let mut d = self.desc;
        let mut blobs = self.shader_blobs.clone();
        for (blob, shelved) in blobs.iter_mut().zip(&self.shelved) {
            if let Some(r) = shelved {
                *blob = Some(real::unshelve_shader(r)?);
            }
        }
        for (k, &o) in STAGES.iter().enumerate() {
            match &blobs[k] {
                Some(blob) => {
                    d.0[o..o + 8].copy_from_slice(&(blob.as_ptr() as u64).to_le_bytes());
                    d.0[o + 8..o + 16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
                }
                None => d.0[o..o + 16].fill(0),
            }
        }
        Some((d, blobs))
    }
}

/// Lock order when nested: `DEPTH_BIAS_PSOS` -> `BASES` (`BASES` shard lock must NEVER wrap
/// `DEPTH_BIAS_PSOS`).
static BASES: super::sharded::Sharded<Arc<Base>> = super::sharded::Sharded::new();
/// Stream/mesh PSOs created with `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS`: maps PSO handle
/// (or stand-in for projected `StreamPipeline::Graphics`) -> its static rasterizer depth bias.
static DYNAMIC_BIAS_PSOS: super::sharded::Sharded<DepthBias> = super::sharded::Sharded::new();
/// Set once any stream/mesh PSO with a non-zero static depth bias is created with dynamic depth
/// bias, so lazy-resolved PSOs still sync their static bias at draw time even without an explicit
/// `RSSetDepthBiasX` override.
static STREAM_NONZERO_STATIC_BIAS: AtomicBool = AtomicBool::new(false);
/// Diagnostic counter of native `RSSetDepthBias` emissions targeting a stream/mesh PSO.
static STREAM_DYN_BIAS_APPLIED: AtomicU64 = AtomicU64::new(0);
/// Cached derived PSOs for `RSSetDepthBiasX`: (base PSO, override) → owned derived PSO.
/// Released when the base PSO is released in `forget_base`.
/// Lock order: acquire `DEPTH_BIAS_PSOS` before checking `BASES` (never vice-versa).
static DEPTH_BIAS_PSOS: Mutex<Option<HashMap<(usize, DepthBias), usize>>> = Mutex::new(None);

fn rd32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(d[o..o + 4].try_into().unwrap())
}

fn rd64(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(d[o..o + 8].try_into().unwrap())
}

/// Shelve or intern each non-empty stage's shader bytecode; None when one is not readable.
#[allow(clippy::type_complexity)]
unsafe fn stage_blobs(d: &[u8; GFX_DESC]) -> Option<([Option<Arc<[u8]>>; 5], [Option<real::ShelfRef>; 5])> {
    let mut blobs: [Option<Arc<[u8]>>; 5] = Default::default();
    let mut shelved = [None; 5];
    for (k, &o) in STAGES.iter().enumerate() {
        let (p, n) = (rd64(d, o) as usize, rd64(d, o + 8) as usize);
        if p != 0 && n != 0 {
            if !crate::gpu::shader::readable(p, n) {
                return None;
            }
            let bytes = std::slice::from_raw_parts(p as *const u8, n);
            shelved[k] = real::shelve_shader(bytes);
            if shelved[k].is_none() {
                blobs[k] = Some(real::shader_blob_for_base(bytes));
            }
        }
    }
    Some((blobs, shelved))
}

/// Remember a title graphics pipeline's description (not with stream output).
unsafe fn note_base(pso: *mut c_void, desc: *const c_void, dynamic_depth_bias: bool) {
    if pso.is_null() || desc.is_null() || !crate::gpu::shader::readable(desc as usize, GFX_DESC) {
        return;
    }
    let mut d = GfxDesc((desc as *const [u8; GFX_DESC]).read_unaligned());
    if rd32(&d.0, SO_ENTRIES) != 0 {
        return;
    }
    let Some((shader_blobs, shelved)) = stage_blobs(&d.0) else { return };
    for &o in &STAGES {
        d.0[o..o + 16].fill(0);
    }
    let static_bias = DepthBias::from_desc(&d.0);
    let (p, n) = (rd64(&d.0, INPUT_LAYOUT) as usize, rd32(&d.0, INPUT_LAYOUT + 8) as usize);
    let (mut elems, mut names) = (Vec::new(), Vec::new());
    if n > 0 {
        if p == 0 || n > 64 || !crate::gpu::shader::readable(p, 32 * n) {
            return;
        }
        for i in 0..n {
            // D3D12_INPUT_ELEMENT_DESC { SemanticName @0; … }
            let mut e = ((p + 32 * i) as *const [u8; 32]).read_unaligned();
            let s = rd64(&e, 0) as *const c_char;
            let name = if s.is_null() { CString::default() } else { CStr::from_ptr(s).to_owned() };
            e[0..8].copy_from_slice(&(name.as_ptr() as u64).to_le_bytes());
            names.push(name);
            elems.push(e);
        }
    }
    let at = if elems.is_empty() { 0 } else { elems.as_ptr() as u64 };
    d.0[INPUT_LAYOUT..INPUT_LAYOUT + 8].copy_from_slice(&at.to_le_bytes());
    d.0[CACHED_PSO..CACHED_PSO + 16].fill(0);
    let base = Arc::new(Base { desc: d, shader_blobs, shelved, dynamic_depth_bias, static_bias, _elems: elems, _names: names });
    BASES.insert(pso as usize, base);
}

/// Register a stream/mesh PSO created with `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS` so
/// `base_depth_bias_info` enables native `RSSetDepthBias` and preserves its static bias.
pub(super) fn note_dynamic_depth_bias_pso(pso: usize, static_bias: DepthBias) {
    if pso == 0 {
        return;
    }
    DYNAMIC_BIAS_PSOS.insert(pso, static_bias);
    if !static_bias.is_zero() {
        STREAM_NONZERO_STATIC_BIAS.store(true, Ordering::Release);
    }
}

/// Whether any tracked stream/mesh PSO carries a non-zero static depth bias under
/// `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS`.
pub(super) fn any_stream_nonzero_static_bias() -> bool {
    STREAM_NONZERO_STATIC_BIAS.load(Ordering::Acquire)
}

/// Whether `pso` (or its resolved native PSO) is a stream/mesh PSO tracked in `DYNAMIC_BIAS_PSOS`.
pub(super) fn is_dynamic_depth_bias_stream_pso(pso: usize) -> bool {
    if pso == 0 {
        return false;
    }
    if DYNAMIC_BIAS_PSOS.contains(pso) {
        return true;
    }
    let resolved = super::pso_async::peek(pso);
    resolved != 0 && resolved != pso && DYNAMIC_BIAS_PSOS.contains(resolved)
}

/// Record a milestone diagnostic log when native `RSSetDepthBias` applies on a stream/mesh PSO.
pub(super) fn note_stream_dynamic_depth_bias_applied(pso: usize, bias: DepthBias) {
    let n = STREAM_DYN_BIAS_APPLIED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        crate::xlog_info!(
            "D3D12.X: native RSSetDepthBias applied on stream/mesh PSO #{n} (pso={pso:#x}, bias={}, clamp={}, slope={})",
            bias.depth_bias(),
            bias.depth_bias_clamp(),
            bias.slope_scaled_depth_bias(),
        );
    }
}

#[cfg(test)]
pub(super) fn stream_dynamic_depth_bias_applied_count() -> u64 {
    STREAM_DYN_BIAS_APPLIED.load(Ordering::Relaxed)
}

/// Depth-bias metadata for a tracked graphics/stream/mesh PSO:
/// `(created_with_dynamic_depth_bias, static_bias)`.
pub(super) fn base_depth_bias_info(pso: usize) -> Option<(bool, DepthBias)> {
    if pso == 0 {
        return None;
    }
    if let Some(info) = BASES.read(pso, |b| (b.dynamic_depth_bias, b.static_bias)) {
        return Some(info);
    }
    if let Some(static_bias) = DYNAMIC_BIAS_PSOS.get(pso) {
        return Some((true, static_bias));
    }
    let resolved = super::pso_async::peek(pso);
    if resolved != 0 && resolved != pso {
        if let Some(info) = BASES.read(resolved, |b| (b.dynamic_depth_bias, b.static_bias)) {
            return Some(info);
        }
        if let Some(static_bias) = DYNAMIC_BIAS_PSOS.get(resolved) {
            return Some((true, static_bias));
        }
    }
    None
}

#[cfg(test)]
pub(super) fn depth_bias_cache_len() -> usize {
    DEPTH_BIAS_PSOS.lock().unwrap().as_ref().map_or(0, HashMap::len)
}

#[cfg(test)]
pub(super) fn register_test_base(pso: usize, dynamic_depth_bias: bool, static_bias: DepthBias) {
    let base = Arc::new(Base {
        desc: GfxDesc([0u8; GFX_DESC]),
        shader_blobs: Default::default(),
        shelved: [None; 5],
        dynamic_depth_bias,
        static_bias,
        _elems: Vec::new(),
        _names: Vec::new(),
    });
    BASES.insert(pso, base);
}

#[cfg(test)]
pub(super) fn register_test_depth_bias_pso(base: usize, bias: DepthBias, derived: usize) {
    DEPTH_BIAS_PSOS
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert((base, bias), derived);
}

/// Remove `pso` from `BASES` and extract its cached depth-bias variants so the caller can release
/// them outside `pipeline_library::block_loads()` without re-entering `pso_release` under the gate.
pub(super) fn take_base_for_forget(pso: usize) -> Vec<usize> {
    drop(BASES.remove(pso));
    let _ = DYNAMIC_BIAS_PSOS.remove(pso);
    let mut g = DEPTH_BIAS_PSOS.lock().unwrap();
    match g.as_mut() {
        Some(m) => {
            let mut out = Vec::new();
            m.retain(|&(base, _), &mut derived| {
                if base == pso {
                    out.push(derived);
                    false
                } else {
                    true
                }
            });
            out
        }
        None => Vec::new(),
    }
}

/// Release depth-bias variants previously extracted by `take_base_for_forget`.
pub(super) fn release_derived_bases(derived_psos: Vec<usize>) {
    // release outside the lock: pso_release calls forget_pso -> take_base_for_forget on each derived PSO
    for derived in derived_psos {
        super::pso_async::release(derived);
    }
}

#[cfg(test)]
pub(super) fn forget_base(pso: usize) {
    release_derived_bases(take_base_for_forget(pso));
}

/// Commit a newly derived depth-bias PSO into `DEPTH_BIAS_PSOS` only while holding
/// `DEPTH_BIAS_PSOS` and confirming `base` is still live in `BASES`, eliminating TOCTOU leaks
/// against concurrent `take_base_for_forget(base)`. Returns `(result_pso, extra_to_release)`.
fn commit_depth_bias_pso(base: usize, bias: DepthBias, derived: usize) -> (Option<usize>, usize) {
    static CAP_WARN: AtomicU64 = AtomicU64::new(0);
    // Lock order: `DEPTH_BIAS_PSOS` -> `BASES`. Never hold a `BASES` shard lock when locking
    // `DEPTH_BIAS_PSOS` (so `take_base_for_forget` removes from `BASES` and drops its shard lock
    // first, and here re-checking `BASES.contains(base)` under `DEPTH_BIAS_PSOS` either sees
    // `!alive` and drops `derived` immediately or inserts while `take_base_for_forget` waits).
    let mut g = DEPTH_BIAS_PSOS.lock().unwrap();
    if !BASES.contains(base) {
        return (None, derived);
    }
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(&existing) = map.get(&(base, bias)) {
        (Some(existing), derived)
    } else if map.len() >= MAX_DEPTH_BIAS_PSOS {
        if once(&CAP_WARN, 1) {
            crate::xlog_warn!("D3D12.X: RSSetDepthBiasX – derived PSO cache full ({MAX_DEPTH_BIAS_PSOS})");
        }
        (None, derived)
    } else {
        map.insert((base, bias), derived);
        (Some(derived), 0)
    }
}

/// Derive (or reuse from cache) a graphics PSO from `base` with patched rasterizer depth-bias
/// fields for `RSSetDepthBiasX`. Returns `None` if `base` is unknown, its shaders are gone,
/// the cache cap is reached, or creation fails.
pub(super) unsafe fn depth_bias_pso(dev: *mut c_void, base: usize, bias: DepthBias) -> Option<usize> {
    static N: AtomicU64 = AtomicU64::new(0);
    if dev.is_null() || base == 0 {
        return None;
    }
    if let Some(&cached) = DEPTH_BIAS_PSOS.lock().unwrap().as_ref().and_then(|m| m.get(&(base, bias))) {
        return Some(cached);
    }
    let b = BASES.get(base)?;
    let (mut d, _shaders) = b.desc_with_owned_shaders()?;
    clear_dynamic_depth_bias(&mut d.0);
    bias.patch_desc(&mut d.0);
    let _raw_recipe = if super::pso_recipes::enabled() {
        super::pso_recipes::enter_raw_legacy_graphics(d.0.as_ptr() as *const c_void)
    } else {
        None
    };
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = real::dev_create_graphics_pso(dev, d.0.as_ptr() as *const c_void, &IID_PIPELINE_STATE, &mut out);
    if hr < 0 || out.is_null() {
        if once(&N, 4) {
            crate::xlog_warn!("D3D12.X: RSSetDepthBiasX – deriving pipeline from {base:#x} failed ({hr:#x})");
        }
        return None;
    }
    let derived = out as usize;
    let (result, release_extra) = commit_depth_bias_pso(base, bias, derived);
    if release_extra != 0 {
        super::pso_async::release(release_extra);
    }
    result
}

/// Apply one CreateDerivedPipelineStateX patch to a desc: part 0 = depth-stencil state, 1 =
/// rasterizer state, 2 = blend state, 3 = sample mask. Ok(false): part 5 (seen on game B,
/// 0x30 bytes, meaning unknown) – not applied. Err: an unknown part.
fn apply_patch(d: &mut [u8; GFX_DESC], patch: &[u8; PATCH]) -> Result<bool, u32> {
    let (at, n) = match rd32(patch, 0) {
        0 => (0x1F0, 0x34),
        1 => (0x1C4, 0x2C),
        2 => (0x78, 0x148),
        3 => (0x1C0, 4),
        5 => return Ok(false),
        t => return Err(t),
    };
    d[at..at + n].copy_from_slice(&patch[4..4 + n]);
    Ok(true)
}

/// device #55 CreateDerivedPipelineStateX(base, patch count, patches, riid, pipeline): the
/// base pipeline's description with the patched parts, created as a new pipeline (itself a
/// base for further ones)
pub(super) unsafe extern "system" fn create_derived_pso_x(this: *mut c_void, base: *mut c_void, count: u32, patches: *const u8, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    static N: AtomicU64 = AtomicU64::new(0);
    static UNMODELLED: AtomicU64 = AtomicU64::new(0);
    if ppv.is_null() {
        return E_INVALIDARG;
    }
    *ppv = std::ptr::null_mut();
    let found = BASES.get(base as usize);
    let Some(b) = found else {
        if once(&N, 4) {
            crate::xlog_warn!("D3D12.X: CreateDerivedPipelineStateX – base pipeline {base:?} unknown (its creation failed, or it has stream output)");
        }
        return E_FAIL;
    };
    let n = count as usize;
    if n > 64 || (n > 0 && (patches.is_null() || !crate::gpu::shader::readable(patches as usize, n * PATCH))) {
        return E_INVALIDARG;
    }
    let Some((mut d, _shaders)) = b.desc_with_owned_shaders() else { return E_FAIL };
    for i in 0..n {
        let patch = &*(patches.add(i * PATCH) as *const [u8; PATCH]);
        match apply_patch(&mut d.0, patch) {
            Ok(true) => {}
            Ok(false) => {
                if once(&UNMODELLED, 1) {
                    crate::xlog_info!("D3D12.X: CreateDerivedPipelineStateX – patch part 5 not modelled (ignored)");
                }
            }
            Err(t) => {
                if once(&N, 4) {
                    crate::xlog_warn!("D3D12.X: CreateDerivedPipelineStateX – unknown patch part {t}");
                }
                return E_FAIL;
            }
        }
    }
    let desc = d.0.as_ptr() as *const c_void;
    create_graphics_pso_tracked(this, desc, riid, ppv)
}

/// device #86 CreatePipelineState(stream desc, riid, pipeline)
pub(super) unsafe extern "system" fn create_pipeline_state_x(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    real::dev_create_pipeline_state(this, desc, riid, ppv)
}

/// device #56 / #66 SerializePipelineStateX: not available in a release title
pub(super) unsafe extern "system" fn serialize_pso_x(_this: *mut c_void, _pso: *mut c_void) -> HRESULT {
    E_ACCESSDENIED
}

/// device #57 / #67 Deserialize{Graphics,Compute}PipelineStateX(state, riid, pipeline): the
/// serialised form is the console driver's; the title creates the pipeline from its desc
pub(super) unsafe extern "system" fn deserialize_pso_x(_this: *mut c_void, _state: *const u8, _riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    static N: AtomicU64 = AtomicU64::new(0);
    if once(&N, 1) {
        crate::xlog_warn!("D3D12.X: DeserializePipelineStateX – console pipeline caches are not supported");
    }
    if !ppv.is_null() {
        *ppv = std::ptr::null_mut();
    }
    E_NOTIMPL
}

/// device #52 SetDebugFlagsX(flags)
pub(super) unsafe extern "system" fn set_debug_flags_x(_this: *mut c_void, _flags: u32) -> HRESULT {
    S_OK
}

static PAGE_POOLS: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());

/// device #74 RegisterPagePoolX(address, pages, index out)
pub(super) unsafe extern "system" fn register_page_pool_x(_this: *mut c_void, va: u64, pages: u32, out: *mut u32) -> HRESULT {
    if va == 0 || pages == 0 {
        return E_INVALIDARG;
    }
    let mut p = PAGE_POOLS.lock().unwrap();
    let i = p.iter().position(|&e| e == (va, pages)).unwrap_or_else(|| {
        p.push((va, pages));
        p.len() - 1
    });
    if !out.is_null() {
        *out = i as u32;
    }
    S_OK
}

/// device #75 UnregisterPagePoolX(index)
pub(super) unsafe extern "system" fn unregister_page_pool_x(_this: *mut c_void, index: u64) -> HRESULT {
    match PAGE_POOLS.lock().unwrap().get_mut(index as usize) {
        Some(e) if e.1 != 0 => {
            *e = (0, 0);
            S_OK
        }
        _ => E_FAIL,
    }
}

/// Device #61 CreateSamplerX(desc, destination). Only use OPTIONS19 for the device
/// whose capabilities we cached. Other devices use the portable aniso fallback.
pub(super) unsafe extern "system" fn create_sampler_x(this: *mut c_void, x: *const u8, dest: u64) {
    if x.is_null() || !crate::gpu::shader::readable(x as usize, 0x6C) {
        return;
    }
    let words = x.cast::<[u32; 27]>().read_unaligned();
    let point_mip = this == real::device_raw()
        && super::agility_features::cached_capabilities().is_some_and(|c| c.aniso_filter_with_point_mip);
    let d = sampler_x_desc(&words, point_mip);
    real::dev_create_sampler_x(this, &d, dest);
}

/// Diagnostic toggle (`UCL_SAMPLER_X_LEGACY=1`): restore pre-`2dd4d9b` CreateSamplerX mapping.
fn sampler_x_legacy_for(env: Option<&str>) -> bool {
    env.is_some_and(|v| v.trim() == "1")
}

fn sampler_x_legacy() -> bool {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| {
        let on = sampler_x_legacy_for(std::env::var("UCL_SAMPLER_X_LEGACY").ok().as_deref());
        if on {
            crate::xlog_info!("D3D12.X: UCL_SAMPLER_X_LEGACY=1 active; using pre-2dd4d9b CreateSamplerX behavior");
        }
        on
    })
}

/// Console word layout cross-checked against LARP #6531 (2026-12-14).
/// Console titles often leave `w[16]` (`ComparisonFunc`) set on ordinary non-comparison samplers
/// because RDNA2 shader opcodes (`image_sample` vs `image_sample_c`) select comparison. Emitting
/// `D3D12_FILTER_REDUCTION_TYPE_COMPARISON` for standard `Sample()` calls is invalid D3D12 behavior
/// on PC drivers, so `reduction` comes strictly from `w[5]` (`MINIMUM`/`MAXIMUM`, otherwise
/// `STANDARD`), while valid `w[16]` (`1..=8`) is preserved in `ComparisonFunc` (falling back to
/// `D3D12_COMPARISON_FUNC_NEVER` otherwise) for dynamic-heap comparison samplers (`SampleCmp`).
fn sampler_x_desc(w: &[u32; 27], aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
    sampler_x_desc_with(w, aniso_point_mip, sampler_x_legacy())
}

fn sampler_x_desc_with(w: &[u32; 27], aniso_point_mip: bool, legacy: bool) -> D3D12_SAMPLER_DESC {
    if legacy {
        return D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_ANISOTROPIC,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[6] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[7] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[8] as i32),
            MipLODBias: f32::from_bits(w[11]),
            MaxAnisotropy: w[13].clamp(1, 16),
            ComparisonFunc: D3D12_COMPARISON_FUNC(w[16] as i32),
            BorderColor: [0.0; 4],
            MinLOD: f32::from_bits(w[9]),
            MaxLOD: f32::from_bits(w[10]),
        };
    }
    let (mag, min, mip) = (w[1], w[2], w[3]);
    let anisotropic = matches!(mag, 2 | 3) || matches!(min, 2 | 3);
    let base = if !anisotropic {
        (i32::from(min == 1) << 4) | (i32::from(mag == 1) << 2) | i32::from(mip == 2)
    } else if mip == 1 && aniso_point_mip {
        D3D12_FILTER_MIN_MAG_ANISOTROPIC_MIP_POINT.0
    } else {
        D3D12_FILTER_ANISOTROPIC.0
    };
    let reduction = match w[5] {
        1 => D3D12_FILTER_REDUCTION_TYPE_MINIMUM,
        2 => D3D12_FILTER_REDUCTION_TYPE_MAXIMUM,
        _ => D3D12_FILTER_REDUCTION_TYPE_STANDARD,
    };
    let address = |mode: u32| match mode {
        1..=5 => D3D12_TEXTURE_ADDRESS_MODE(mode as i32),
        _ => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    };
    let number = |i: usize, fallback: f32| {
        let value = f32::from_bits(w[i]);
        if value.is_nan() { fallback } else { value.clamp(f32::MIN, f32::MAX) }
    };
    let lod = number(9, 0.0);
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER(base | (reduction.0 << D3D12_FILTER_REDUCTION_TYPE_SHIFT)),
        AddressU: address(w[6]),
        AddressV: address(w[7]),
        AddressW: address(w[8]),
        MipLODBias: number(11, 0.0).clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX),
        MaxAnisotropy: if anisotropic { w[13].clamp(1, 16) } else { 1 },
        ComparisonFunc: if matches!(w[16], 1..=8) {
            D3D12_COMPARISON_FUNC(w[16] as i32)
        } else {
            D3D12_COMPARISON_FUNC_NEVER
        },
        BorderColor: std::array::from_fn(|i| number(17 + i, 0.0).clamp(0.0, 1.0)),
        MinLOD: lod,
        MaxLOD: if mip == 0 { lod } else { number(10, lod).max(lod) },
    }
}

/// Whether a PC DXGI format can carry `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` on a texture
/// resource (typed formats that support typed UAV load/store, plus their typeless family heads).
/// Block-compressed (BC1–BC7), sRGB, 96-bit, depth/stencil, packed 16-bit/XR/YUV, `A8_UNORM`,
/// `B8G8R8X8_*`, and `R9G9B9E5` formats cannot carry `ALLOW_UNORDERED_ACCESS` on PC D3D12
/// (even `GetResourceAllocationInfo` rejects them with validation id=599 / `0x887A0001`).
pub fn texture_format_allows_uav(format: u32) -> bool {
    matches!(
        format,
        1..=4       // R32G32B32A32_TYPELESS / FLOAT / UINT / SINT
        | 9..=14    // R16G16B16A16_TYPELESS / FLOAT / UNORM / UINT / SNORM / SINT
        | 15..=18   // R32G32_TYPELESS / FLOAT / UINT / SINT
        | 23..=25   // R10G10B10A2_TYPELESS / UNORM / UINT
        | 26        // R11G11B10_FLOAT
        | 27 | 28 | 30..=32 // R8G8B8A8_TYPELESS / UNORM / UINT / SNORM / SINT (not 29 SRGB)
        | 33..=38   // R16G16_TYPELESS / FLOAT / UNORM / UINT / SNORM / SINT
        | 39 | 41..=43 // R32_TYPELESS / FLOAT / UINT / SINT (not 40 D32_FLOAT)
        | 48..=52   // R8G8_TYPELESS / UNORM / UINT / SNORM / SINT
        | 53 | 54 | 56..=59 // R16_TYPELESS / FLOAT / UNORM / UINT / SNORM / SINT (not 55 D16_UNORM)
        | 60..=64   // R8_TYPELESS / UNORM / UINT / SNORM / SINT
        | 87 | 90   // B8G8R8A8_UNORM / TYPELESS (not 88 X8, 91 SRGB, 92 X8_TYPELESS)
    )
}

/// Whether `format` is a typeless DXGI family head whose concrete siblings support typed UAVs.
fn is_typeless_uav_format(format: u32) -> bool {
    matches!(format, 1 | 9 | 15 | 23 | 27 | 33 | 39 | 48 | 53 | 60 | 90)
}

/// Evaluate `D3D12_FEATURE_DATA_FORMAT_SUPPORT` bits for whether `format` supports
/// `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` on a PC device: typeless UAV family heads are
/// allowed (D3D12 drivers do not set `TYPED_UNORDERED_ACCESS_VIEW` on `*_TYPELESS` formats
/// because typed UAV views use concrete sibling formats), while concrete formats must advertise
/// `TYPED_UNORDERED_ACCESS_VIEW` and `UAV_TYPED_LOAD | UAV_TYPED_STORE`.
fn uav_format_supported_by_caps(format: u32, support1: u32, support2: u32) -> bool {
    if is_typeless_uav_format(format) {
        return true;
    }
    if (support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 as u32) == 0 {
        return false;
    }
    let typed_rw = (D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0 | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0) as u32;
    (support2 & typed_rw) != 0
}

static UAV_FORMAT_SUPPORT: Mutex<Option<HashMap<((u32, i32), u32), bool>>> = Mutex::new(None);

/// Query (and cache per adapter LUID + format) whether the PC device supports `ALLOW_UNORDERED_ACCESS`
/// on `format`. Falls back to `texture_format_allows_uav` if the device cannot be queried.
unsafe fn device_format_supports_uav(device: *mut c_void, format: u32) -> bool {
    if !texture_format_allows_uav(format) {
        return false;
    }
    if is_typeless_uav_format(format) || device.is_null() {
        return true;
    }
    let Some(dev) = ID3D12Device::from_raw_borrowed(&device) else {
        return true;
    };
    let luid = dev.GetAdapterLuid();
    let key = ((luid.LowPart, luid.HighPart), format);
    if let Some(&cached) = UAV_FORMAT_SUPPORT.lock().unwrap().as_ref().and_then(|m| m.get(&key)) {
        return cached;
    }
    let mut fs = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    let supported = if dev
        .CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            &mut fs as *mut _ as *mut c_void,
            std::mem::size_of_val(&fs) as u32,
        )
        .is_ok()
    {
        uav_format_supported_by_caps(format, fs.Support1.0 as u32, fs.Support2.0 as u32)
    } else {
        true
    };
    UAV_FORMAT_SUPPORT.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, supported);
    supported
}

/// Strip `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` from a PC texture resource desc when the
/// device does not support UAVs for its format (or when the texture is multisampled).
pub(super) unsafe fn strip_unsupported_uav_for_device(device: *mut c_void, mut d: [u8; 0x38]) -> [u8; 0x38] {
    let dim = u32::from_le_bytes(d[0..4].try_into().unwrap());
    let mut flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
    if dim != D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32 && (flags & 4) != 0 {
        let format = u32::from_le_bytes(d[0x20..0x24].try_into().unwrap());
        let samples = u32::from_le_bytes(d[0x24..0x28].try_into().unwrap());
        if samples > 1 || !device_format_supports_uav(device, format) {
            flags &= !4;
            d[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
        }
    }
    d
}

/// `pc_resource_desc` further validated against `device`'s `D3D12_FEATURE_FORMAT_SUPPORT` so
/// `GetResourceAllocationInfo` never sees `ALLOW_UNORDERED_ACCESS` on an unsupported format.
pub(super) unsafe fn pc_resource_desc_for_device(device: *mut c_void, x: &[u8; 0x38]) -> [u8; 0x38] {
    strip_unsupported_uav_for_device(device, pc_resource_desc(x))
}

/// the console resource desc (0x38 bytes, D3D12_RESOURCE_DESC) as a PC one: its tile layouts
/// and console flag bits mean nothing to a PC driver
pub fn pc_resource_desc(x: &[u8; 0x38]) -> [u8; 0x38] {
    let mut d = *x;
    let dim = u32::from_le_bytes(d[0..4].try_into().unwrap());
    let mut flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
    let format = u32::from_le_bytes(d[0x20..0x24].try_into().unwrap());
    // the console's D16_UNORM_S8_UINT family (118 – 120): the PC's D24S8 one, typeless so its
    // depth and stencil views both fit
    if matches!(format, 118..=120) {
        d[0x20..0x24].copy_from_slice(&44u32.to_le_bytes());
    }
    // a depth buffer in a typed depth format: typeless, as the console's shaders read it too
    // (R32_FLOAT of a D32_FLOAT buffer – on the PC only a typeless resource has both views)
    if flags & 2 != 0 {
        if let Some(t) = depth_typeless(format) {
            d[0x20..0x24].copy_from_slice(&t.to_le_bytes());
        }
    }
    // the console's R10G10B10_7E3_A2_FLOAT / _6E4_A2_FLOAT: the PC has none – half floats hold them
    if matches!(format, 116 | 117) {
        d[0x20..0x24].copy_from_slice(&10u32.to_le_bytes());
    }
    // B5G5R5A1 / B4G4R4A4 targets (and B5G6R5 UAVs): not ones a PC driver takes for rendering
    // or unordered access – R8G8B8A8 holds the same values with full PC RTV/UAV/SRV support.
    if (matches!(format, 86 | 115) && flags & 5 != 0) || (format == 85 && flags & 4 != 0) {
        d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
    }
    // B8G8R8X8_UNORM UAVs: PC D3D12 forbids ALLOW_UNORDERED_ACCESS on format 88 – promote to B8G8R8A8_UNORM (87).
    if format == 88 && flags & 4 != 0 {
        d[0x20..0x24].copy_from_slice(&87u32.to_le_bytes());
    }
    // R9G9B9E5_SHAREDEXP targets / UAVs: PC D3D12 forbids ALLOW_RENDER_TARGET and
    // ALLOW_UNORDERED_ACCESS on format 67 (Series S 1920x1080 target, flags 0x300005:
    // E_INVALIDARG) – R11G11B10_FLOAT is the same 32 bpp unsigned HDR float format with full
    // PC RTV/UAV/SRV support. Sampled-only R9G9B9E5 textures stay format 67.
    if format == 67 && flags & 5 != 0 {
        d[0x20..0x24].copy_from_slice(&26u32.to_le_bytes());
    }
    // a depth buffer the console also lets shaders write (ALLOW_DEPTH_STENCIL |
    // ALLOW_UNORDERED_ACCESS): strip ALLOW_UNORDERED_ACCESS unless Agility SDK 1.621.0 native
    // UAV-of-depth is opted in (`UCL_NATIVE_DEPTH_UAV=1`), supported by the device, and the
    // resource is an eligible single-sample single-plane depth buffer (`R32_TYPELESS` or
    // `R16_TYPELESS`). Dual-plane `D32S8`/`D24S8` and MSAA stay on the twin fallback path.
    let samples = u32::from_le_bytes(d[0x24..0x28].try_into().unwrap());
    let pc_format_before_uav = u32::from_le_bytes(d[0x20..0x24].try_into().unwrap());
    if flags & 2 != 0
        && !super::depth_uav::native_depth_uav_eligible(dim, pc_format_before_uav, samples, flags & 0xFF)
    {
        flags &= !4;
    }
    // R8G8B8A8_UNORM_SRGB (29) / B8G8R8A8_UNORM_SRGB (91) textures with ALLOW_UNORDERED_ACCESS:
    // PC D3D12 forbids UAVs on sRGB formats, but promoting the resource to its *_TYPELESS family
    // head (27 / 90) preserves full sRGB RTV/SRV support (via `PROMOTED_SRGB`) AND linear
    // (28 / 87) UAV writes without dropping ALLOW_UNORDERED_ACCESS.
    if dim != D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32 && (flags & 4) != 0 && samples <= 1 {
        match u32::from_le_bytes(d[0x20..0x24].try_into().unwrap()) {
            29 => d[0x20..0x24].copy_from_slice(&27u32.to_le_bytes()),
            91 => d[0x20..0x24].copy_from_slice(&90u32.to_le_bytes()),
            _ => {}
        }
    }
    // Any non-buffer texture whose PC format cannot support typed UAVs (BC1–BC7, sRGB, depth,
    // 96-bit, A8, B5G6R5, B8G8R8X8, etc.) or that is multisampled must not carry
    // ALLOW_UNORDERED_ACCESS: PC D3D12 rejects even GetResourceAllocationInfo (id=599 / 0x887A0001).
    let pc_format = u32::from_le_bytes(d[0x20..0x24].try_into().unwrap());
    if dim != D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32 && (flags & 4) != 0 && (samples > 1 || !texture_format_allows_uav(pc_format)) {
        flags &= !4;
    }
    d[8..16].fill(0); // alignment: the driver's
    let layout = if dim == D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32 { D3D12_TEXTURE_LAYOUT_ROW_MAJOR.0 } else { D3D12_TEXTURE_LAYOUT_UNKNOWN.0 };
    d[0x2C..0x30].copy_from_slice(&(layout as u32).to_le_bytes());
    d[0x30..0x34].copy_from_slice(&(flags & 0xFF).to_le_bytes());
    d
}

/// The PC initial state of a resource the console creates in `state` with resource flags
/// `flags`: the PC's state bits only (console-only ones made the PC refuse it, E_INVALIDARG),
/// and a depth buffer created for unordered access – no longer one on the PC
/// (`pc_resource_desc`), which refuses UNORDERED_ACCESS without the flag – written as depth.
pub fn pc_initial_state(flags: u32, state: u32) -> u32 {
    let state = state & real::PC_RESOURCE_STATES;
    if flags & 2 != 0 && state & 0x8 != 0 {
        return (state & !0x8) | 0x10;
    }
    state
}

/// Like `pc_initial_state`, preserving `D3D12_RESOURCE_STATE_UNORDERED_ACCESS` (`0x8`) when a
/// native Agility 1.621.0 depth+UAV resource kept `ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS`,
/// and dropping `0x8` whenever `pc_resource_desc` stripped `ALLOW_UNORDERED_ACCESS`.
pub fn pc_initial_state_for_desc(orig_flags: u32, pc_flags: u32, state: u32) -> u32 {
    let raw = state & real::PC_RESOURCE_STATES;
    if (pc_flags & 6) == 6 && (raw & 0x8) != 0 {
        return raw;
    }
    let st = pc_initial_state(orig_flags, state);
    if (pc_flags & 4) == 0 && (st & 0x8) != 0 {
        st & !0x8
    } else {
        st
    }
}

/// Strip `ALLOW_UNORDERED_ACCESS` from a native depth+UAV PC resource description `d` and
/// recompute the PC initial state (`UNORDERED_ACCESS` -> `DEPTH_WRITE`) for twin fallback.
pub(super) fn strip_native_depth_uav_for_retry(
    d: &mut [u8; 0x38],
    orig_flags: u32,
    raw_state: u32,
) -> (u32, u32) {
    let flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap()) & !4;
    d[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
    let state = pc_initial_state_for_desc(orig_flags, flags, raw_state);
    (flags, state)
}

/// The PC format of a view, pipeline or clear value in the console's D16_UNORM_S8_UINT family:
/// D24_UNORM_S8_UINT, R24_UNORM_X8_TYPELESS, X24_TYPELESS_G8_UINT (`pc_resource_desc` makes such
/// resources R24G8_TYPELESS).
pub fn pc_view_format(f: u32) -> u32 {
    match f {
        118 => 45,
        119 => 46,
        120 => 47,
        116 | 117 => 10,
        f => f,
    }
}

/// The typeless format of a depth format's family (None: not a depth format).
fn depth_typeless(f: u32) -> Option<u32> {
    match f {
        20 => Some(19), // D32_FLOAT_S8X24_UINT
        40 => Some(39), // D32_FLOAT
        45 => Some(44), // D24_UNORM_S8_UINT
        55 => Some(53), // D16_UNORM
        _ => None,
    }
}

/// The format of a render target / depth view or pipeline on the PC: `pc_view_format`, and a
/// B5G5R5A1 / B4G4R4A4 target is R8G8B8A8, an R9G9B9E5 target is R11G11B10_FLOAT (`pc_resource_desc`).
pub fn pc_target_format(f: u32) -> u32 {
    match f {
        86 | 115 => 28,
        67 => 26,
        f => pc_view_format(f),
    }
}

/// The format a shader's view of a resource whose PC format is `resource` has on the PC (`view`
/// 0: the resource's own). The console names depth buffers' views plainly (R16_UNORM of a D16S8
/// buffer, R32_FLOAT of a D32 one, even the depth format itself); the PC wants its family's
/// readable formats and removes the device for anything else (0x887A0001).
pub fn pc_shader_view_format(resource: u32, view: u32) -> u32 {
    let view = pc_view_format(view);
    match (resource, view) {
        // R32G8X24_TYPELESS: depth 21, stencil 22
        (19..=22, 0 | 19 | 20 | 21 | 39 | 40 | 41) => 21,
        (19..=22, 22 | 61 | 62) => 22,
        // R24G8_TYPELESS: depth 46, stencil 47
        (44..=47, 0 | 41 | 44 | 45 | 46 | 53 | 54 | 55 | 56) => 46,
        (44..=47, 47 | 61 | 62) => 47,
        // R32_TYPELESS, R16_TYPELESS
        (39 | 40, 0 | 39 | 40) => 41,
        (53 | 55, 0 | 53 | 55) => 56,
        // a target made R8G8B8A8 / B8G8R8A8 (`pc_resource_desc`)
        (28, 85 | 86 | 115) => 28,
        (87, 88) => 87,
        // a target made R11G11B10_FLOAT (`pc_resource_desc`)
        (26, 67) => 26,
        (_, v) => v,
    }
}

/// Cached host `D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW` answers per `(adapter LUID, DXGI_FORMAT)`.
static TYPED_UAV_SUPPORT: Mutex<Option<HashMap<((u32, i32), i32), bool>>> = Mutex::new(None);

/// Live resources whose console sRGB format (29 or 91) was promoted to its *_TYPELESS family head
/// (27 or 90) so `ALLOW_UNORDERED_ACCESS` could stay enabled on PC D3D12. Used to supply the
/// concrete sRGB format for NULL / `DXGI_FORMAT_UNKNOWN` RTV and SRV descriptors.
static PROMOTED_SRGB: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);
static PROMOTED_SRGB_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn note_promoted_srgb_from_descs(res: usize, console_x: &[u8; 0x38], pc_d: &[u8; 0x38]) {
    if res == 0 {
        return;
    }
    let console_fmt = u32::from_le_bytes(console_x[0x20..0x24].try_into().unwrap());
    let pc_fmt = u32::from_le_bytes(pc_d[0x20..0x24].try_into().unwrap());
    if matches!((console_fmt, pc_fmt), (29, 27) | (91, 90)) {
        PROMOTED_SRGB.lock().unwrap().get_or_insert_with(HashMap::new).insert(res, console_fmt);
        PROMOTED_SRGB_ANY.store(true, Ordering::Release);
    }
}

pub(super) fn promoted_srgb_format(res: usize) -> Option<u32> {
    if res == 0 || !PROMOTED_SRGB_ANY.load(Ordering::Acquire) {
        return None;
    }
    PROMOTED_SRGB.lock().unwrap().as_ref()?.get(&res).copied()
}

pub(super) fn forget_promoted_srgb(res: usize) {
    if res == 0 || !PROMOTED_SRGB_ANY.load(Ordering::Acquire) {
        return;
    }
    let mut g = PROMOTED_SRGB.lock().unwrap();
    if let Some(m) = g.as_mut() {
        m.remove(&res);
        if m.is_empty() {
            PROMOTED_SRGB_ANY.store(false, Ordering::Release);
        }
    }
}

/// Map sRGB formats (never valid for PC UAVs) and their promoted typeless family heads to linear
/// UAV-capable counterparts.
pub fn pc_uav_linear_format(fmt: u32) -> u32 {
    match fmt {
        27 | 29 => 28,      // R8G8B8A8_TYPELESS / UNORM_SRGB -> R8G8B8A8_UNORM
        90 | 91 | 93 => 87, // B8G8R8A8_TYPELESS / UNORM_SRGB / B8G8R8X8_UNORM_SRGB -> B8G8R8A8_UNORM
        f => f,
    }
}

/// Whether the host D3D12 device supports typed UAV views (`D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW`)
/// for `fmt`. Queries `CheckFeatureSupport` once per `(adapter LUID, fmt)` and caches the answer.
pub(super) unsafe fn pc_typed_uav_supported(dev_raw: *mut c_void, fmt: i32) -> bool {
    if dev_raw.is_null() || fmt <= 0 {
        return true;
    }
    let Some(dev) = ID3D12Device::from_raw_borrowed(&dev_raw) else {
        return true;
    };
    let luid = dev.GetAdapterLuid();
    let key = ((luid.LowPart, luid.HighPart), fmt);
    if let Some(&cached) = TYPED_UAV_SUPPORT.lock().unwrap().as_ref().and_then(|m| m.get(&key)) {
        return cached;
    }
    let mut data = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(fmt),
        ..Default::default()
    };
    let supported = if dev.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &mut data as *mut _ as *mut c_void, std::mem::size_of_val(&data) as u32).is_err() {
        true
    } else {
        data.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
    };
    TYPED_UAV_SUPPORT.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, supported);
    supported
}

/// Whether a shader view in `pc_shader_view_format`'s format reads the stencil (plane 1 on the PC).
pub fn stencil_view(resource: u32, view: u32) -> bool {
    matches!((resource, view), (19..=22, 22) | (44..=47, 47))
}

/// A clear value (D3D12_CLEAR_VALUE: format first) with `pc_view_format`, copied into `buf`.
pub(super) unsafe fn pc_clear(clear: *const c_void, buf: &mut [u8; 24]) -> *const c_void {
    if clear.is_null() || !crate::gpu::shader::readable(clear as usize, 24) {
        return clear;
    }
    std::ptr::copy_nonoverlapping(clear as *const u8, buf.as_mut_ptr(), 24);
    let f = u32::from_le_bytes(buf[0..4].try_into().unwrap());
    buf[0..4].copy_from_slice(&pc_target_format(f).to_le_bytes());
    buf.as_ptr() as *const c_void
}

/// The PC format of an optimized clear value (`clear_format`) for a resource whose PC format is
/// `pc_format`: aligns promoted `B5G6R5` (`85 -> 28`) and `B8G8R8X8` (`88 -> 87`) UAV targets
/// while preserving native `85`/`88` on render-target-only resources without UAV.
pub(super) fn pc_clear_format(pc_format: u32, clear_format: u32) -> u32 {
    match (pc_format, pc_target_format(clear_format)) {
        (28, 85) => 28,
        (87, 88) => 87,
        (_, f) => f,
    }
}

/// Like `pc_clear`, also aligning `clear.Format` with `pc_format` when `pc_resource_desc` promoted
/// a UAV-capable `B5G6R5` (`85 -> 28`) or `B8G8R8X8` (`88 -> 87`) resource.
pub(super) unsafe fn pc_clear_for_desc(clear: *const c_void, pc_format: u32, buf: &mut [u8; 24]) -> *const c_void {
    if clear.is_null() || !crate::gpu::shader::readable(clear as usize, 24) {
        return clear;
    }
    std::ptr::copy_nonoverlapping(clear as *const u8, buf.as_mut_ptr(), 24);
    let f = u32::from_le_bytes(buf[0..4].try_into().unwrap());
    buf[0..4].copy_from_slice(&pc_clear_format(pc_format, f).to_le_bytes());
    buf.as_ptr() as *const c_void
}

/// device #25 GetResourceAllocationInfo(visible mask, count, descs) → {size, alignment},
/// returned through a hidden pointer. Called the C way – (return buffer, device, …), game C –
/// or the C++ way – (device, return buffer, …): whichever argument is the device is `this`.
/// Textures get the console's size (XG: what the title then places them in); buffers and
/// what XG does not model the PC's.
pub(super) unsafe extern "system" fn get_resource_allocation_info_x(a: *mut c_void, b: *mut c_void, mask: u32, n: u32, descs: *const [u8; 0x38]) -> *mut [u64; 2] {
    let (this, ret) = if real::this_first(a, b) { (a, b as *mut [u64; 2]) } else { (b, a as *mut [u64; 2]) };
    type F = unsafe extern "system" fn(*mut c_void, *mut [u64; 2], u32, u32, *const [u8; 0x38]) -> *mut [u64; 2];
    let pc: F = std::mem::transmute(real::orig_fn(this, 25));
    let parts = (0..n as usize).map(|k| {
        let x = if descs.is_null() { [0u8; 0x38] } else { descs.add(k).read_unaligned() };
        match crate::hle::xg::Texture::new(&x).ok().filter(|_| u32::from_le_bytes(x[0..4].try_into().unwrap()) != D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32) {
            Some(t) => (t.size(), t.alignment()),
            None => {
                let mut d = pc_resource_desc_for_device(this, &x);
                let mut r = [0u64; 2];
                pc(this, &mut r, mask, 1, &d);
                if r[0] == u64::MAX {
                    let f = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
                    if (f & 6) == 6 {
                        d[0x30..0x34].copy_from_slice(&(f & !4).to_le_bytes());
                        pc(this, &mut r, mask, 1, &d);
                    }
                }
                (r[0], r[1])
            }
        }
    });
    let (size, align) = allocation_of(parts, |_, _, _, _| {});
    if !ret.is_null() {
        *ret = [size, align];
    }
    ret
}

/// The {size, alignment} of resources of these {size, alignment}s laid out one after another,
/// as GetResourceAllocationInfo does for several: each at a multiple of its own alignment, the
/// whole padded to the largest – a C++ structure's layout (the PC's docs: 64 KiB-, 4 MiB- and
/// 64 KiB-aligned resources take 12 MiB). `placed(index, offset, size, alignment)` for each; a
/// size u64::MAX (or no alignment) stops there with size u64::MAX.
fn allocation_of(parts: impl IntoIterator<Item = (u64, u64)>, mut placed: impl FnMut(usize, u64, u64, u64)) -> (u64, u64) {
    let (mut size, mut align, mut n) = (0u64, 0u64, 0);
    for (k, (s, a)) in parts.into_iter().enumerate() {
        if s == u64::MAX || a == 0 {
            return (u64::MAX, align);
        }
        let offset = size.next_multiple_of(a);
        placed(k, offset, s, a);
        size = offset + s;
        align = align.max(a);
        n += 1;
    }
    // (one resource: its own size, as the driver or XG gives it)
    if n > 1 {
        size = size.next_multiple_of(align);
    }
    (size, align)
}

/// device #108 (a retail game) GetResourceAllocationInfo2(visible mask, count, D3D12_RESOURCE_DESC1s,
/// D3D12_RESOURCE_ALLOCATION_INFO1* each) -> {size, alignment} of them all, returned like #25's;
/// each resource's {offset, alignment, size} goes to the last argument when there is one.
pub(super) unsafe extern "system" fn get_resource_allocation_info2_x(a: *mut c_void, b: *mut c_void, mask: u32, n: u32, descs: *const [u8; 0x48], infos: *mut [u64; 3]) -> *mut [u64; 2] {
    real::note_newer_device_method(108);
    let ret = if real::this_first(a, b) { b } else { a } as *mut [u64; 2];
    let parts = (0..n as usize).map(|k| {
        let mut r = [0u64; 2];
        let d = if descs.is_null() { std::ptr::null() } else { descs.add(k) as *const [u8; 0x38] };
        let (x, y) = if real::this_first(a, b) { (a, &mut r as *mut _ as *mut c_void) } else { (&mut r as *mut _ as *mut c_void, b) };
        get_resource_allocation_info_x(x, y, mask, 1, d);
        (r[0], r[1])
    });
    let (size, align) = allocation_of(parts, |k, offset, s, a| {
        if !infos.is_null() {
            *infos.add(k) = [offset, a, s];
        }
    });
    if !ret.is_null() {
        *ret = [size, align];
    }
    ret
}

/// device #26 GetCustomHeapProperties(node mask, heap type) -> D3D12_HEAP_PROPERTIES (20 bytes),
/// returned through a hidden pointer - like #25 called the C way (a retail game: return buffer, device,
/// ...) or the C++ way.
pub(super) unsafe extern "system" fn get_custom_heap_properties_x(a: *mut c_void, b: *mut c_void, mask: u32, ty: u32) -> *mut [u32; 5] {
    let (this, ret) = if real::this_first(a, b) { (a, b as *mut [u32; 5]) } else { (b, a as *mut [u32; 5]) };
    type F = unsafe extern "system" fn(*mut c_void, *mut [u32; 5], u32, u32) -> *mut [u32; 5];
    let pc: F = std::mem::transmute(real::orig_fn(this, 26));
    let mut r = [0u32; 5];
    pc(this, &mut r, mask, ty);
    if !ret.is_null() {
        *ret = r;
    }
    ret
}

const MAX_ALIAS_LOGS: u64 = 16;
const MAX_ALIAS_TRACKED: usize = 16_384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlacedDescSummary {
    dim: u32,
    width: u64,
    height: u32,
    format: u32,
    flags: u32,
}

impl PlacedDescSummary {
    fn from_desc(x: &[u8; 0x38]) -> Self {
        let u = |o: usize| u32::from_le_bytes(x[o..o + 4].try_into().unwrap());
        Self {
            dim: u(0),
            width: u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()),
            height: u(0x18),
            format: u(0x20),
            flags: u(0x30),
        }
    }
}

impl std::fmt::Display for PlacedDescSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "dimension {} {}x{} format {} flags {:#x}", self.dim, self.width, self.height, self.format, self.flags)
    }
}

fn record_alias_in(
    seen: &mut Option<std::collections::HashMap<usize, PlacedDescSummary>>,
    logged: &AtomicU64,
    va: usize,
    cur: PlacedDescSummary,
    max_tracked: usize,
) -> Option<PlacedDescSummary> {
    if logged.load(Ordering::Relaxed) >= MAX_ALIAS_LOGS {
        *seen = None;
        return None;
    }
    let m = seen.get_or_insert_with(std::collections::HashMap::new);
    if let Some(slot) = m.get_mut(&va) {
        let prev = std::mem::replace(slot, cur);
        let prev_count = logged.fetch_add(1, Ordering::Relaxed);
        if prev_count + 1 >= MAX_ALIAS_LOGS {
            *seen = None;
        }
        return (prev_count < MAX_ALIAS_LOGS).then_some(prev);
    }
    if m.len() < max_tracked {
        m.insert(va, cur);
    }
    None
}

/// Resources the title placed at an address an earlier one was placed at: on the console they
/// share that memory (aliasing – transient render targets reuse it). Logged (first 16).
fn note_alias(va: usize, x: &[u8; 0x38]) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashMap<usize, PlacedDescSummary>>> = std::sync::Mutex::new(None);
    static N: AtomicU64 = AtomicU64::new(0);
    if N.load(Ordering::Relaxed) >= MAX_ALIAS_LOGS {
        return;
    }
    let cur = PlacedDescSummary::from_desc(x);
    let prev = {
        let mut g = SEEN.lock().unwrap();
        record_alias_in(&mut g, &N, va, cur, MAX_ALIAS_TRACKED)
    };
    if let Some(prev) = prev {
        crate::xlog_info!("D3D12.X: CreatePlacedResourceX at {va:#x} ({cur}) – aliases an earlier resource there ({prev})");
    }
}

/// The size of a texture (`x`: the console's desc) in title memory: XG's, or for a 3-D texture
/// XG does not lay out (render targets: a retail title's 33x33x33 RGBA16F colour LUTs, 512 KiB
/// apart) the bytes of its texels, which no console layout of them is smaller than. Without a
/// size, `vram` gave such a texture every tile of the PC texture as a page at its address (18 for
/// that LUT), so neighbouring LUTs shared 10 pages and overwrote each other's rows.
fn console_bytes(x: &[u8; 0x38]) -> Option<u64> {
    crate::hle::xg::Texture::new(x).ok().map(|t| t.size()).filter(|&s| s != u64::MAX && s != 0).or_else(|| volume_texel_bytes(x))
}

/// The bytes of the texels of every level of a 3-D texture (`x`: the console's desc); None for
/// other dimensions and formats `xg::element` does not know.
fn volume_texel_bytes(x: &[u8; 0x38]) -> Option<u64> {
    let u = |o: usize| u32::from_le_bytes(x[o..o + 4].try_into().unwrap());
    let w16 = |o: usize| u16::from_le_bytes(x[o..o + 2].try_into().unwrap()) as u64;
    if u(0) != D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 as u32 {
        return None;
    }
    let (width, height, depth, mips) = (u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()), u(0x18) as u64, w16(0x1C), w16(0x1E));
    if width == 0 || height == 0 || depth == 0 {
        return None;
    }
    let (e, side) = crate::hle::xg::element(u(0x20))?;
    let mips = if mips == 0 { 64 - width.max(height).max(depth).leading_zeros() as u64 } else { mips };
    let mut bytes = 0u64;
    for i in 0..mips.min(16) {
        let level = |n: u64| (n >> i).max(1);
        let texels = level(width).div_ceil(side as u64).checked_mul(level(height).div_ceil(side as u64))?.checked_mul(level(depth))?;
        bytes = bytes.checked_add(texels.checked_mul(1 << e)?)?;
    }
    Some(bytes)
}

/// device #44 CreatePlacedResourceX(address, desc, initial state, clear value, riid, resource):
/// a resource in title memory. A buffer at a 64 KiB-aligned address in unified memory is that
/// memory (placed in its UMA heap); a texture gets a PC texture kept in step with the memory
/// (`title_textures`: detiled as the console lays it out, uploaded again after CPU writes).
pub(super) unsafe extern "system" fn create_placed_resource_x(this: *mut c_void, va: u64, desc: *const u8, state: u32, clear: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    static N: AtomicU64 = AtomicU64::new(0);
    if desc.is_null() || ppv.is_null() || !crate::gpu::shader::readable(desc as usize, 0x38) {
        return E_INVALIDARG;
    }
    let mut cost = crate::hle::api_cost::time(crate::hle::api_cost::Call::PlacedTexture);
    // the PC's reserved resource and tile mappings for it can take long where the console's
    // placement takes no time (`pso_async::title_held`)
    let _in_pc = super::pso_async::pc_call();
    let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    let orig_flags = u32::from_le_bytes(x[0x30..0x34].try_into().unwrap());
    let raw_state = state;
    let mut d = pc_resource_desc_for_device(this, &x);
    let buffer = u32::from_le_bytes(d[0..4].try_into().unwrap()) == D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32;
    if buffer {
        cost.call = crate::hle::api_cost::Call::PlacedBuffer;
    }
    // (the buffers' time is in `api_cost` alone)
    let _whole = (!buffer).then(|| texture_cost::whole(texture_cost::Whole::Place));
    note_alias(va as usize, &x);
    let mut clear_buf = [0u8; 24];
    let pc_format = u32::from_le_bytes(d[0x20..0x24].try_into().unwrap());
    let clear = pc_clear_for_desc(clear, pc_format, &mut clear_buf);
    if buffer {
        let state = pc_initial_state(orig_flags, raw_state);
        if let Some(hr) = real::place_at_title_address(this, va as usize, &d, state, clear, riid, ppv) {
            return hr;
        }
    }
    let mut flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
    if !buffer && (flags & 6) == 6 && super::depth_uav::should_suppress_native_placed(va as usize, &x) {
        // Either we are inside `view_at` (`by_address`, where minting a second native `DS|UAV`
        // handle stuck in `COMMON` would diverge from the title's barriers and clears), or a live
        // twin `Cell` already owns `(va, shape)` — stay unified on the twin fallback path.
        flags &= !4;
        d[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
    }
    // console-only state bits are not the PC's; native depth+UAV resources keep UNORDERED_ACCESS
    // when PC flags retain ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS.
    let mut state = if !buffer {
        pc_initial_state_for_desc(orig_flags, flags, raw_state)
    } else {
        pc_initial_state(orig_flags, raw_state)
    };
    let mut console_bytes_cache: Option<Option<u64>> = None;
    let (hr, placed_hr, small_hr, committed_reason) = loop {
        // render targets, depth buffers, UAV textures: in video memory, aliased by address (`vram`);
        // sampled textures: on the same shared 64 KiB pages when tiled resources allow, else committed
        let mut placed_hr = None;
        let mut committed_reason = super::title_textures::CommittedReason::None;
        let mut budget_refused_place = false;
        let mut fallback_bytes_hint = 0u64;
        if !buffer {
            let pc = std::ptr::read_unaligned(d.as_ptr() as *const D3D12_RESOURCE_DESC);
            // Single-resource relaxed-format-casting alias: if an eligible castable GPU-owned primary
            // is already live at this exact VA, shape, mips, samples, and BPP, return a zero-VRAM
            // alias handle backed directly by that primary (skipping CPU-upload texture registration).
            if let Some(hr) = super::vram::place_as_castable_alias(this, va as usize, &pc, state, riid, ppv) {
                if hr >= 0 && !(*ppv).is_null() {
                    real::note_title_address(*ppv as usize, va as usize);
                    super::lut3d::created("CreatePlacedResourceX (castable alias: single primary)", *ppv, Some(&x), Some(va as usize), false, state);
                }
                return hr;
            }
            let console_bytes = *console_bytes_cache.get_or_insert_with(|| texture_cost::within(Part::Layout, || console_bytes(&x)));
            if super::vram::gpu_owned(flags) {
                if let Some(hr) = super::vram::place(this, va as usize, &pc, state, clear, console_bytes, riid, ppv) {
                    if hr >= 0 && !(*ppv).is_null() {
                        if super::title_textures::register_gpu_owned(this, *ppv, va as usize, &x, D3D12_RESOURCE_STATES(state as i32)).is_err() {
                            if let Some(bytes) = console_bytes {
                                super::title_textures::retire_overlapping(va as usize, bytes as usize);
                            }
                            if super::memory_report::enabled() {
                                let note_bytes = console_bytes.or_else(|| {
                                    ID3D12Device::from_raw_borrowed(&this).map(|dev| dev.GetResourceAllocationInfo(0, &[pc]).SizeInBytes)
                                });
                                if let Some(bytes) = note_bytes.filter(|&s| s != u64::MAX && s != 0) {
                                    super::title_textures::note_not_kept_in_step(*ppv as usize, va as usize, bytes as usize);
                                }
                            }
                        }
                        real::note_title_address(*ppv as usize, va as usize);
                        note_promoted_srgb_from_descs(*ppv as usize, &x, &d);
                        super::depth_uav::note_created_with_pc(*ppv, &x, &d, Some(va as usize), state);
                        super::lut3d::created("CreatePlacedResourceX (GPU-owned: on the title's pages / an arena)", *ppv, Some(&x), Some(va as usize), false, state);
                        return hr;
                    }
                    if (flags & 6) != 6 {
                        return hr;
                    }
                }
                budget_refused_place = super::vram::take_budget_refused_place();
                if (flags & 6) == 6 && !budget_refused_place {
                    // `vram::place` rejected `ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS` (e.g.
                    // `CreateReservedResource` on `Pages` or `CreatePlacedResource` in an `Arena`).
                    // Strip `ALLOW_UNORDERED_ACCESS` and retry `vram::place` immediately BEFORE
                    // falling back to a standalone committed resource so VA aliasing and
                    // `Backing::Pages` are preserved.
                    super::depth_uav::record_native_fallback_retry();
                    (flags, state) = strip_native_depth_uav_for_retry(&mut d, orig_flags, raw_state);
                    continue;
                }
                if budget_refused_place {
                    fallback_bytes_hint = ID3D12Device::from_raw_borrowed(&this)
                        .map(|dev| dev.GetResourceAllocationInfo(0, &[pc]).SizeInBytes)
                        .filter(|&s| s != 0 && s != u64::MAX)
                        .or(console_bytes)
                        .unwrap_or(0);
                }
                committed_reason = super::title_textures::CommittedReason::TargetFlags;
            } else if let Some(hr) = super::vram::place_in_existing_arena(this, va as usize, &pc, state, clear, riid, ppv) {
                placed_hr = Some(hr);
            } else {
                match super::vram::place_pages_with_reason(this, va as usize, &pc, state, clear, console_bytes, riid, ppv) {
                    Ok(hr) => placed_hr = Some(hr),
                    Err(reason) => {
                        budget_refused_place = super::vram::take_budget_refused_place();
                        if budget_refused_place {
                            fallback_bytes_hint = ID3D12Device::from_raw_borrowed(&this)
                                .map(|dev| dev.GetResourceAllocationInfo(0, &[pc]).SizeInBytes)
                                .filter(|&s| s != 0 && s != u64::MAX)
                                .or(console_bytes)
                                .unwrap_or(0);
                        }
                        committed_reason = reason;
                    }
                }
            }
        }
        // (a small one the shared pages do not take: on a 4 KiB placement, `UCL_SMALL_TEXTURES=1`)
        let small_hr = if placed_hr.is_none() && !buffer { super::small_tex::place(this, &std::ptr::read_unaligned(d.as_ptr() as *const D3D12_RESOURCE_DESC), state, clear, riid, ppv) } else { None };
        if small_hr.is_some() {
            committed_reason = super::title_textures::CommittedReason::None;
            let _ = super::vram::take_budget_refused_place();
        } else {
            budget_refused_place |= super::vram::take_budget_refused_place();
        }
        let hr = match placed_hr.or(small_hr) {
            Some(hr) => hr,
            None => {
                let dev = ID3D12Device::from_raw_borrowed(&this);
                if fallback_bytes_hint == 0 && super::vram::local_budget_any_active() {
                    let pc_desc = std::ptr::read_unaligned(d.as_ptr() as *const D3D12_RESOURCE_DESC);
                    fallback_bytes_hint = dev
                        .map(|dev| dev.GetResourceAllocationInfo(0, &[pc_desc]).SizeInBytes)
                        .filter(|&s| s != 0 && s != u64::MAX)
                        .or_else(|| console_bytes(&x))
                        .unwrap_or(64 << 10);
                }
                let mut local_res = None;
                if !budget_refused_place && super::vram::local_budget_all_default_enabled() && super::vram::local_budget_any_active() {
                    if let Some(dev) = dev {
                        match super::vram::reserve_local_budget(dev, fallback_bytes_hint.max(64 << 10)) {
                            Ok(res) => local_res = Some(res),
                            Err(_) => budget_refused_place = true,
                        }
                    }
                }
                let default_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let res_flags = D3D12_RESOURCE_FLAGS(flags as i32);
                let est_bytes = fallback_bytes_hint.max(64 << 10);
                let (mut heap, mut used_l0, total_over) = match dev {
                    Some(dev) => super::vram::fallback_heap_properties(dev, budget_refused_place, buffer, res_flags, est_bytes),
                    None => (default_heap, false, false),
                };
                if budget_refused_place && (total_over || !used_l0) {
                    // Soft budget refusal (not driver E_OUTOFMEMORY): run at most one rate-limited,
                    // segment-scoped reclaim pass per burst/cooldown window; skip redundant double
                    // reserve/fallback checks when suppressed. Real E_OUTOFMEMORY below still always
                    // runs full recovery.
                    if super::vram::reclaim_for_soft_budget_refusal_for(this, est_bytes) {
                        if let Some(dev) = dev {
                            if super::vram::local_budget_all_default_enabled() {
                                if let Ok(res) = super::vram::reserve_local_budget(dev, est_bytes) {
                                    local_res = Some(res);
                                    budget_refused_place = false;
                                }
                            }
                            let (h, l0, _) = super::vram::fallback_heap_properties(dev, budget_refused_place, buffer, res_flags, est_bytes);
                            heap = h;
                            used_l0 = l0;
                        }
                    }
                }
                let pc_desc = std::ptr::read_unaligned(d.as_ptr() as *const D3D12_RESOURCE_DESC);
                let castable_commit = if !buffer
                    && super::vram::gpu_owned(flags)
                    && dev.is_some_and(|d| super::vram::relaxed_format_casting_supported(d))
                {
                    super::vram::castable_formats_for(&pc_desc)
                        .zip(super::vram::castable_initial_state_and_layout(state, pc_desc.Flags.0 as u32))
                } else {
                    None
                };
                let mut used_castable: Option<(&'static [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT], u32, bool)> = None;
                let try_commit = |props: &D3D12_HEAP_PROPERTIES,
                                  used_castable: &mut Option<(&'static [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT], u32, bool)>|
                 -> HRESULT {
                    if let Some((fmts, (pc_state, layout, overridden))) = castable_commit {
                        if let Some(hr3) = texture_cost::within(Part::Driver, || {
                            real::dev_create_committed_resource3_castable(
                                this, props, 0, &pc_desc, layout, clear, fmts, riid, ppv,
                            )
                        }) {
                            if hr3 >= 0 && !(*ppv).is_null() {
                                *used_castable = Some((fmts, pc_state, overridden));
                                return hr3;
                            }
                        }
                    }
                    *used_castable = None;
                    texture_cost::within(Part::Driver, || real::dev_create_committed_resource_maybe_tight(this, props as *const _ as usize, 0, &d, state as usize, clear as usize, riid, ppv))
                };
                let mut hr = try_commit(&heap, &mut used_castable);
                if used_l0 && (hr < 0 || (*ppv).is_null()) {
                    used_l0 = false;
                    hr = try_commit(&default_heap, &mut used_castable);
                }
                if hr == windows::Win32::Foundation::E_OUTOFMEMORY.0 {
                    used_l0 = false;
                    let again = || try_commit(&default_heap, &mut used_castable);
                    if let Some(h) = super::vram::reclaim_and_retry_for_as(
                        this,
                        super::vram::OomClass::Title,
                        super::vram::OomCaller::Device,
                        again,
                        |h| *h >= 0,
                    ) {
                        hr = h;
                    }
                }
                if hr >= 0 && !(*ppv).is_null() {
                    if let (Some((fmts, pc_state, overridden)), Some(d_ref), Some(r_ref)) = (
                        used_castable,
                        dev,
                        ID3D12Resource::from_raw_borrowed(&*ppv),
                    ) {
                        super::vram::register_castable_primary_with_override(
                            d_ref.as_raw() as usize,
                            va as usize,
                            &pc_desc,
                            pc_state,
                            overridden,
                            r_ref,
                            fmts,
                        );
                    }
                }
                if hr >= 0 && !(*ppv).is_null() && super::residency_priority::enabled() {
                    let tier = if used_l0 {
                        super::residency_priority::ResidencyTier::Low
                    } else if !buffer && super::vram::gpu_owned(flags) {
                        super::residency_priority::ResidencyTier::High
                    } else {
                        super::residency_priority::ResidencyTier::Normal
                    };
                    let raw = *ppv;
                    if let (Some(dev), Some(res)) = (dev, ID3D12Resource::from_raw_borrowed(&raw)) {
                        super::residency_priority::set_resource(dev, res, tier);
                    }
                }
                if hr >= 0 && !(*ppv).is_null() {
                    if !buffer {
                        let span = est_bytes.max(console_bytes_cache.flatten().unwrap_or(0));
                        super::vram::note_committed_texture(*ppv as usize, va as usize, span as usize);
                    }
                    if used_l0 {
                        let l0_bytes = if fallback_bytes_hint > 0 { fallback_bytes_hint } else { est_bytes };
                        super::vram::note_local_budget_fallback_l0(l0_bytes);
                        super::vram::track_live_l0_resource(*ppv as usize, l0_bytes);
                    } else if budget_refused_place {
                        super::vram::note_local_budget_fallback_committed(fallback_bytes_hint);
                    } else if let Some(res) = local_res {
                        res.commit(fallback_bytes_hint);
                    }
                }
                if hr >= 0 && !buffer {
                    if let Some(bytes) = texture_cost::within(Part::Layout, || crate::hle::xg::Texture::new(&x)).ok().map(|t| t.size()).filter(|&s| s != u64::MAX && super::sparse::may_demote(s as usize)) {
                        if let Some(va) = super::vram::canonical_va_for_demote(va as usize) {
                            texture_cost::within(Part::Sparse, || super::sparse::demote_texture_tiles(va, bytes as usize));
                        }
                    }
                }
                hr
            }
        };
        if !buffer && (hr < 0 || (*ppv).is_null()) && (flags & 6) == 6 {
            super::depth_uav::record_native_fallback_retry();
            (flags, state) = strip_native_depth_uav_for_retry(&mut d, orig_flags, raw_state);
            continue;
        }
        break (hr, placed_hr, small_hr, committed_reason);
    };
    if hr >= 0 && !buffer && !(*ppv).is_null() {
        static M: AtomicU64 = AtomicU64::new(0);
        match super::title_textures::register_with_reason(this, *ppv, va as usize, &x, D3D12_RESOURCE_STATES(state as i32), committed_reason) {
            Ok(()) => {
                real::note_title_address(*ppv as usize, va as usize);
                note_promoted_srgb_from_descs(*ppv as usize, &x, &d);
                super::depth_uav::note_created_with_pc(*ppv, &x, &d, Some(va as usize), state);
                super::lut3d::created(if placed_hr.is_some() { "CreatePlacedResourceX (sampled: on shared pages)" } else if small_hr.is_some() { "CreatePlacedResourceX (sampled: 4 KiB placement)" } else { "CreatePlacedResourceX (sampled: committed)" }, *ppv, Some(&x), Some(va as usize), true, state);
                return hr;
            }
            Err(e) => {
                if super::memory_report::enabled() {
                    let bytes = crate::hle::xg::Texture::new(&x)
                        .ok()
                        .map(|t| t.size())
                        .filter(|&s| s != u64::MAX && s != 0)
                        .or_else(|| {
                            let pc = std::ptr::read_unaligned(d.as_ptr() as *const D3D12_RESOURCE_DESC);
                            ID3D12Device::from_raw_borrowed(&this)
                                .map(|dev| dev.GetResourceAllocationInfo(0, &[pc]).SizeInBytes)
                                .filter(|&s| s != u64::MAX && s != 0)
                        });
                    if let Some(bytes) = bytes {
                        super::title_textures::note_not_kept_in_step(*ppv as usize, va as usize, bytes as usize);
                    }
                }
                if once(&M, 4) {
                    let u = |o: usize| u32::from_le_bytes(x[o..o + 4].try_into().unwrap());
                    crate::xlog_warn!(
                        "D3D12.X: CreatePlacedResourceX texture at {va:#x} (dimension {} {}x{}x{}, {} mips, format {}, {} samples, layout {:#x}, flags {:#x}): not kept in step with the memory ({e})",
                        u(0), u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()), u(0x18), u16::from_le_bytes(x[0x1C..0x1E].try_into().unwrap()),
                        u16::from_le_bytes(x[0x1E..0x20].try_into().unwrap()), u(0x20), u(0x24), u(0x2C), u(0x30)
                    )
                }
            }
        }
    }
    if hr >= 0 && !(*ppv).is_null() {
        real::note_title_address(*ppv as usize, va as usize);
        if !buffer {
            note_promoted_srgb_from_descs(*ppv as usize, &x, &d);
            super::depth_uav::note_created_with_pc(*ppv, &x, &d, Some(va as usize), state);
            super::lut3d::created("CreatePlacedResourceX (a resource of its own: not kept in step)", *ppv, Some(&x), Some(va as usize), false, state);
        }
    }
    if buffer {
        let in_coherent = crate::gpu::uma::get()
            .and_then(|u| u.window_of(va as usize).map(|k| !u.is_sparse_window(k) && !u.is_view_window(k)))
            .unwrap_or(false);
        if !in_coherent {
            static OWN_OUTSIDE_N: AtomicU64 = AtomicU64::new(0);
            let n = OWN_OUTSIDE_N.fetch_add(1, Ordering::Relaxed) + 1;
            if hr < 0 || n.is_power_of_two() {
                let w = |o: usize| u32::from_le_bytes(x[o..o + 4].try_into().unwrap());
                crate::xlog_info!(
                    "D3D12.X: CreatePlacedResourceX buffer outside coherent window at {va:#x} ({} bytes, flags {:#x}) – a resource of its own ({hr:#x}, #{n})",
                    u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()),
                    w(0x30)
                );
            }
        }
    } else if hr < 0 || once(&N, 4) {
        let w = |o: usize| u32::from_le_bytes(x[o..o + 4].try_into().unwrap());
        crate::xlog_info!(
            "D3D12.X: CreatePlacedResourceX at {va:#x}: dimension {} {}x{} format {} flags {:#x} – a resource of its own ({hr:#x})",
            w(0),
            u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()),
            w(0x18),
            w(0x20),
            w(0x30)
        );
    }
    hr
}

/// device #133 (a retail game): CreatePlacedResourceX with a barrier layout (D3D12_BARRIER_LAYOUT, seen:
/// 0xFFFFFFFF = undefined for a buffer) in the initial state's place.
pub(super) unsafe extern "system" fn create_placed_resource_layout_x(this: *mut c_void, va: u64, desc: *const u8, layout: u32, clear: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    real::note_newer_device_method(133);
    create_placed_resource_x(this, va, desc, layout_state(layout), clear, riid, ppv)
}

/// The resource state (D3D12_RESOURCE_STATES) of a D3D12_BARRIER_LAYOUT (undefined: COMMON).
pub(super) fn layout_state(layout: u32) -> u32 {
    match layout {
        1 => 0xAC3, // generic read
        2 => 0x4,   // render target
        3 => 0x8,   // unordered access
        4 => 0x10,  // depth write
        5 => 0x20,  // depth read
        6 => 0xC0,  // shader resource (all stages)
        7 => 0x800, // copy source
        8 => 0x400, // copy dest
        9 => 0x2000, // resolve source
        10 => 0x1000, // resolve dest
        _ => 0,
    }
}

/// In Xbox One mode the caller advances texture rows in multiples of 1024 bytes.
/// Recompute every offset, including for size-only queries. The last row has no trailing padding.
fn realign_xbox_one_footprints(
    base: u64,
    layouts: &mut [D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    rows: &[u32],
    row_sizes: &[u64],
) -> u64 {
    let mut offset = 0u64;
    let mut total = 0;
    for (i, fp) in layouts.iter_mut().enumerate() {
        let Some(pitch) = fp.Footprint.RowPitch.checked_next_multiple_of(1024) else { return u64::MAX };
        let Some(start) = base.checked_add(offset) else { return u64::MAX };
        fp.Offset = start;
        fp.Footprint.RowPitch = pitch;
        let count = u64::from(rows[i]) * u64::from(fp.Footprint.Depth.max(1));
        if count == 0 { continue; }
        let Some(len) = count.checked_mul(u64::from(pitch)) else { return u64::MAX };
        let Some(end) = offset.checked_add(len) else { return u64::MAX };
        // Full pitches are already aligned to the 512-byte subresource boundary.
        offset = end;
        total = (end - u64::from(pitch)).saturating_add(row_sizes[i]);
        if base.checked_add(total).is_none() { return u64::MAX; }
    }
    total
}

/// device #38 GetCopyableFootprints: a console resource desc the PC rejects (total stays
/// UINT64_MAX) is asked again as the PC desc UCL creates for it
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn get_copyable_footprints_x(
    this: *mut c_void,
    desc: *const u8,
    first: u32,
    num: u32,
    base: u64,
    layouts: *mut c_void,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    type F = unsafe extern "system" fn(*mut c_void, *const u8, u32, u32, u64, *mut c_void, *mut u32, *mut u64, *mut u64);
    let f: F = std::mem::transmute(real::orig_fn(this, 38));
    if desc.is_null() || !crate::gpu::shader::readable(desc as usize, 0x38) {
        return f(this, desc, first, num, base, layouts, rows, row_sizes, total);
    }
    let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    let dim = u32::from_le_bytes(x[0..4].try_into().unwrap());
    let xb1_tex = crate::hle::xg::is_xbox_one_mode() && matches!(dim, 2..=4) && num > 0 && num <= 4096;
    let mut tmp_layouts: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> = if xb1_tex {
        vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); num as usize]
    } else {
        Vec::new()
    };
    let mut tmp_rows: Vec<u32> = if xb1_tex { vec![0; num as usize] } else { Vec::new() };
    let mut tmp_row_sizes: Vec<u64> = if xb1_tex { vec![0; num as usize] } else { Vec::new() };
    let (out_layouts, out_rows, out_row_sizes) = if xb1_tex {
        (
            tmp_layouts.as_mut_ptr() as *mut c_void,
            tmp_rows.as_mut_ptr(),
            tmp_row_sizes.as_mut_ptr(),
        )
    } else {
        (layouts, rows, row_sizes)
    };
    let mut probe = u64::MAX;
    let t = if xb1_tex || total.is_null() { &mut probe as *mut u64 } else { total };
    *t = u64::MAX;
    f(this, x.as_ptr(), first, num, base, out_layouts, out_rows, out_row_sizes, t);
    if *t == u64::MAX {
        let mut d = pc_resource_desc_for_device(this, &x);
        *t = u64::MAX;
        f(this, d.as_ptr(), first, num, base, out_layouts, out_rows, out_row_sizes, t);
        if *t == u64::MAX {
            let bits = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
            if (bits & 6) == 6 {
                d[0x30..0x34].copy_from_slice(&(bits & !4).to_le_bytes());
                f(this, d.as_ptr(), first, num, base, out_layouts, out_rows, out_row_sizes, t);
            }
        }
    }
    if xb1_tex {
        let new_total = if *t != u64::MAX {
            realign_xbox_one_footprints(base, &mut tmp_layouts, &tmp_rows, &tmp_row_sizes)
        } else {
            u64::MAX
        };
        if !layouts.is_null() {
            std::ptr::copy_nonoverlapping(
                tmp_layouts.as_ptr(),
                layouts as *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
                num as usize,
            );
        }
        if !rows.is_null() {
            std::ptr::copy_nonoverlapping(tmp_rows.as_ptr(), rows, num as usize);
        }
        if !row_sizes.is_null() {
            std::ptr::copy_nonoverlapping(tmp_row_sizes.as_ptr(), row_sizes, num as usize);
        }
        if !total.is_null() {
            *total = new_total;
        }
    }
}

/// The PC argument type of a console one: DispatchX (105) is a PC Dispatch, DispatchMeshX (107)
/// a PC DispatchMesh (the PC refuses both console types: debug layer 743, "Unexpected
/// parameter type"); the others are the PC's own.
fn pc_argument_type(t: u32) -> u32 {
    match t {
        XBOX_ARG_DISPATCH_X => D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 as u32,
        XBOX_ARG_DISPATCH_MESH_X => D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH.0 as u32,
        t => t,
    }
}

fn indirect_arg_bytes(arg: &[u32; 4]) -> u32 {
    match arg[0] {
        0 => 16,
        1 => 20,
        2 | 10 => 12,
        3 | 4 => 16,
        5 => arg[3].saturating_mul(4),
        6..=8 => 8,
        9 => 108,
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ArgSlot {
    pub(super) ty: u32,
    pub(super) offset: u32,
    pub(super) address: bool,
}

/// Byte offset and address-carrying classification of each PC indirect argument slot.
pub(super) fn argument_layout(list: &[[u32; 4]]) -> Vec<ArgSlot> {
    let mut offset = 0u32;
    let mut out = Vec::with_capacity(list.len());
    for arg in list {
        let ty = arg[0];
        let address = matches!(ty, 3 | 4 | 6..=9);
        out.push(ArgSlot { ty, offset, address });
        offset = offset.saturating_add(indirect_arg_bytes(arg));
    }
    out
}

/// Byte offsets of every `u64` GPU virtual address field in one command of `slots`.
/// Type 9 (`D3D12_DISPATCH_RAYS_DESC`) holds four address fields per command (+0, +16, +40, +64).
pub(super) fn address_field_offsets(slots: &[ArgSlot]) -> Vec<u32> {
    let mut out = Vec::new();
    for slot in slots {
        match slot.ty {
            3 | 4 | 6..=8 => out.push(slot.offset),
            9 => {
                for delta in [0u32, 16, 40, 64] {
                    out.push(slot.offset.saturating_add(delta));
                }
            }
            _ => {}
        }
    }
    out
}

fn arg_types_mask(list: &[[u32; 4]]) -> u16 {
    let mut mask = 0u16;
    for arg in list {
        let bit = if arg[0] <= 12 { arg[0] } else { 15 };
        mask |= 1u16 << bit;
    }
    mask
}

/// Clamp a `D3D12_COMMAND_SIGNATURE_DESC::NodeMask` to single-adapter PC D3D12 (`0` or `1`).
fn pc_command_signature_node_mask(mask: u32) -> u32 {
    if mask == 0 { 0 } else { 1 }
}

/// device #41 CreateCommandSignature(desc, root signature, riid, signature): console argument
/// types become the PC's (`pc_argument_type`); the root signature only goes with arguments
/// that need one (constants, CBV / SRV / UAV), and multi-bit node masks clamp to single-adapter `1`.
pub(super) unsafe extern "system" fn create_command_signature_x(this: *mut c_void, desc: *const u8, root: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    if desc.is_null() || riid.is_null() || ppv.is_null() {
        return E_INVALIDARG;
    }
    let mut pc = [0u8; 24];
    std::ptr::copy_nonoverlapping(desc, pc.as_mut_ptr(), 24);
    let orig_mask = u32::from_le_bytes(pc[16..20].try_into().unwrap());
    let pc_mask = pc_command_signature_node_mask(orig_mask);
    if pc_mask != orig_mask {
        pc[16..20].copy_from_slice(&pc_mask.to_le_bytes());
    }
    let n = u32::from_le_bytes(pc[4..8].try_into().unwrap()) as usize;
    let args = u64::from_le_bytes(pc[8..16].try_into().unwrap()) as *const [u32; 4];
    let mut list: Vec<[u32; 4]> = if args.is_null() || n > 64 { Vec::new() } else { (0..n).map(|i| args.add(i).read_unaligned()).collect() };
    for a in list.iter_mut() {
        a[0] = pc_argument_type(a[0]);
    }
    let needs_root = list.iter().any(|a| (5..=8).contains(&a[0]));
    pc[8..16].copy_from_slice(&(if list.is_empty() { 0 } else { list.as_ptr() as u64 }).to_le_bytes());
    let hr = real::dev_create_command_signature(this, pc.as_ptr() as usize, if needs_root { root } else { 0 }, riid, ppv);
    if hr < 0 {
        crate::xlog_warn!(
            "D3D12.X: CreateCommandSignature stride {} node mask {orig_mask:#x} (PC {pc_mask:#x}) root {root:#x} arguments {:?} → {hr:#x}",
            u32::from_le_bytes(pc[0..4].try_into().unwrap()),
            list
        );
    }
    let mut companion_mesh: Option<u32> = None;
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        // noted at every creation, so a signature made at a freed one's address does not keep
        // its companion
        super::bind::forget_dispatch_mesh_signature(*ppv as usize);
        // (a signature that changes root arguments gets no companion; it is noted as one in
        // `IndirectSignatureInfo` below)
        if let Some(idx) = list.iter().position(|a| a[0] == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH.0 as u32).filter(|_| !needs_root) {
            let offset: u32 = list[..idx].iter().map(indirect_arg_bytes).sum();
            let byte_stride = u32::from_le_bytes(pc[0..4].try_into().unwrap());
            let mut dispatch_list = list.clone();
            dispatch_list[idx][0] = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 as u32;
            let mut dpc = pc;
            dpc[8..16].copy_from_slice(&(dispatch_list.as_ptr() as u64).to_le_bytes());
            let mut companion: *mut c_void = std::ptr::null_mut();
            let hr2 = real::dev_create_command_signature(this, dpc.as_ptr() as usize, 0, riid, &mut companion);
            if hr2 >= 0 && !companion.is_null() {
                super::bind::note_dispatch_mesh_signature(*ppv as usize, companion as usize, byte_stride, offset);
                companion_mesh = Some(offset);
            }
        }
    }
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        // (noted at every creation, so a signature made at a freed one's address does not keep
        // the old one's kind)
        let dispatches = list.iter().any(|a| a[0] == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 as u32);
        let raw_records = list.iter().any(|a| matches!(a[0], 3 | 4 | 6..=8));
        let stride = u32::from_le_bytes(pc[..4].try_into().unwrap());
        let dispatch_only = list.len() == 1 && dispatches
            && stride >= 12 && stride % 4 == 0;
        let info = super::bind::IndirectSignatureInfo::from_layout(dispatches, needs_root, stride, dispatch_only)
            .with_raw_records(raw_records)
            .with_arg_types(arg_types_mask(&list));
        super::bind::note_indirect_signature(*ppv as usize, info);
        if info.arg_types() & (1 << D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW.0) != 0 {
            crate::hle::kernelx::window_use::writing_signature();
        }
        if super::dred::dred_ei() {
            let slots = argument_layout(&list);
            let offsets = if info.address_args() { address_field_offsets(&slots) } else { Vec::new() };
            super::bind::note_indirect_sig_layout(*ppv as usize, stride, offsets.clone());
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 256 {
                let args_desc: Vec<(u32, u32)> = slots.iter().map(|s| (s.ty, s.offset)).collect();
                let unknown_note = if info.arg_types() & (1 << 15) != 0 {
                    slots
                        .iter()
                        .find(|s| s.ty > 12)
                        .map(|s| format!(" (type {} not a PC type: mesh_offset may be wrong)", s.ty))
                        .unwrap_or_default()
                } else {
                    String::new()
                };
                let (comp_yn, mesh_off) = match companion_mesh {
                    Some(m) => ("yes", m),
                    None => ("no", 0),
                };
                crate::xlog_info!(
                    "D3D12.X: DRED: command signature {:#x} stride {stride}: arguments {args_desc:?}, address fields at {offsets:?}, root {root:#x} ({needs_root}), companion {comp_yn} mesh_offset {mesh_off}{unknown_note}",
                    *ppv as usize,
                );
            } else if n == 257 || n.is_power_of_two() {
                crate::xlog_info!("D3D12.X: DRED: command signature log cap reached ({n} signatures created so far)");
            }
        }
        super::indirect_guard::note_signature(*ppv as usize, &list.iter().map(|a| a[0] as i32).collect::<Vec<_>>());
        if super::capture::enabled() {
            super::capture::note_signature(*ppv as usize, u32::from_le_bytes(pc[0..4].try_into().unwrap()), &list.iter().map(|a| a[0] as i32).collect::<Vec<_>>());
        }
    }
    hr
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod stream_depth_bias_tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;

    #[test]
    fn stream_dynamic_depth_bias_env_gate_defaults_off_and_enables_on_one() {
        assert!(!stream_dynamic_depth_bias_for(None));
        assert!(!stream_dynamic_depth_bias_for(Some("")));
        assert!(!stream_dynamic_depth_bias_for(Some("0")));
        assert!(!stream_dynamic_depth_bias_for(Some(" 0 ")));
        assert!(stream_dynamic_depth_bias_for(Some("1")));
        assert!(stream_dynamic_depth_bias_for(Some(" 1 ")));
        assert!(stream_dynamic_depth_bias_for(Some("true")));

        {
            let _off = set_stream_dynamic_depth_bias_for_test(false);
            assert!(!stream_dynamic_depth_bias_enabled());
            {
                let _on = set_stream_dynamic_depth_bias_for_test(true);
                assert!(stream_dynamic_depth_bias_enabled());
            }
            assert!(!stream_dynamic_depth_bias_enabled());
        }
    }

    #[test]
    fn dynamic_depth_bias_stream_pso_tracks_static_bias_and_cleans_up_on_forget() {
        let pso = 0x0000_57EA_B1A5_0001usize;
        let static_bias = DepthBias::new(12.5, 0.05, 1.75);
        forget_base(pso);
        assert_eq!(base_depth_bias_info(pso), None);
        assert!(!is_dynamic_depth_bias_stream_pso(pso));

        note_dynamic_depth_bias_pso(pso, static_bias);
        assert_eq!(base_depth_bias_info(pso), Some((true, static_bias)));
        assert!(is_dynamic_depth_bias_stream_pso(pso));
        assert!(any_stream_nonzero_static_bias());

        forget_base(pso);
        assert_eq!(base_depth_bias_info(pso), None);
        assert!(!is_dynamic_depth_bias_stream_pso(pso));
    }
}

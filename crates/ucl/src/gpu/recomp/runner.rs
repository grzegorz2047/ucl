//! Runs recompiled kernels on the real GPU (D3D12 compute): the test bench for
//! instruction semantics and for whole console shaders.
//!
//! Kernel ABI (see `recomp`): u0 `io` = initial SGPRs (128 dwords, SCC in slot 125) then
//! 64 lanes × 256 VGPRs; u1 `res` = the same layout after the program plus exports;
//! u2 `mem` = flat memory for scalar/buffer loads.

use std::mem::{transmute_copy, ManuallyDrop};
use std::sync::{LazyLock, Mutex, MutexGuard};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;

use super::{KERNEL_LANES, KERNEL_RES_DWORDS, KERNEL_SCC_SLOT, KERNEL_SGPRS, KERNEL_VGPRS};
use crate::gpu::fence;

/// Initial state of a kernel run.
#[derive(Clone)]
pub struct KernelState {
    pub sgpr: Vec<u32>,
    /// `vgpr[lane][reg]`
    pub vgpr: Vec<Vec<u32>>,
    pub scc: u32,
}

impl Default for KernelState {
    fn default() -> Self {
        let mut sgpr = vec![0u32; KERNEL_SGPRS];
        sgpr[126] = u32::MAX; // EXEC: all 64 lanes
        sgpr[127] = u32::MAX;
        KernelState { sgpr, vgpr: vec![vec![0u32; KERNEL_VGPRS]; KERNEL_LANES], scc: 0 }
    }
}

/// Final state + exports (`exports[target][lane][component]`, raw dwords).
pub struct KernelResult {
    pub sgpr: Vec<u32>,
    pub vgpr: Vec<Vec<u32>>,
    pub scc: u32,
    pub raw: Vec<u32>,
    /// flat memory after the kernel (stores)
    pub mem: Vec<u32>,
    /// contents of the UAV test textures after the kernel (tightly packed)
    pub textures: Vec<Vec<u8>>,
}

impl KernelResult {
    pub fn export(&self, target: usize, lane: usize, comp: usize) -> u32 {
        self.raw[super::KERNEL_EXPORTS + (target * KERNEL_LANES + lane) * 4 + comp]
    }
}

struct Gpu {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    rs: ID3D12RootSignature,
    fence: ID3D12Fence,
    value: u64,
    adapter: String,
    wave64: bool,
    /// 32-lane waves (`[WaveSize(32)]`: the split wave64 form; WARP has neither 32 nor 64)
    wave32: bool,
    /// mesh shader tier 1 or higher (`mesh_draw`)
    mesh: bool,
}

// D3D12 objects are free-threaded; access is serialised by the mutex.
unsafe impl Send for Gpu {}

struct Runner {
    luid: windows::Win32::Foundation::LUID,
    gpu: Mutex<Option<Gpu>>,
}

// Cache the initial capability probe (including "no GPU"). A device lost later
// must not turn every subsequent test into a failure or a hardware skip.
static GPU: LazyLock<Result<Runner, String>> = LazyLock::new(|| {
    let gpu = init()?;
    Ok(Runner { luid: unsafe { gpu.dev.GetAdapterLuid() }, gpu: Mutex::new(Some(gpu)) })
});

fn ensure_device<T>(slot: &mut Option<T>, removed: impl FnOnce(&T) -> bool, create: impl FnOnce() -> Result<T, String>) -> Result<(), String> {
    if slot.as_ref().is_some_and(removed) {
        // D3D12 can return the existing device for this adapter. Release the
        // runner's queue, fence, root signature and device before creating one.
        *slot = None;
    }
    if slot.is_none() {
        *slot = Some(create()?);
    }
    Ok(())
}

// Check on the next acquisition, never replay the dispatch that failed.
fn lock_gpu() -> Result<MutexGuard<'static, Option<Gpu>>, String> {
    let runner = GPU.as_ref().map_err(Clone::clone)?;
    let mut slot = runner.gpu.lock().unwrap();
    let result = ensure_device(&mut *slot, |gpu| unsafe { gpu.dev.GetDeviceRemovedReason().is_err() }, || {
        let fresh = init()?;
        if unsafe { fresh.dev.GetAdapterLuid() } != runner.luid {
            return Err(format!("adapter changed to {}", fresh.adapter));
        }
        unsafe { fresh.dev.GetDeviceRemovedReason() }.map_err(e)?;
        Ok(fresh)
    });
    if let Err(reason) = result {
        drop(slot);
        // Tests treat errors from device() and capability probes as skips.
        // A failed recovery on a previously usable adapter is a real error.
        #[cfg(test)]
        panic!("D3D12 device recovery failed: {reason}");
        #[cfg(not(test))]
        return Err(format!("D3D12 device recovery failed: {reason}"));
    }
    Ok(slot)
}

#[cfg(test)]
mod tests {
    use super::ensure_device;
    use std::rc::Rc;

    #[test]
    fn removed_device_is_released_before_recreation_and_recovery_can_retry() {
        let mut slot = Some(Rc::new(1));
        let old = Rc::downgrade(slot.as_ref().unwrap());
        ensure_device(&mut slot, |_| false, || panic!("healthy device replaced")).unwrap();
        let result = ensure_device(&mut slot, |_| true, || {
            assert!(old.upgrade().is_none());
            Err("device still busy".into())
        });
        assert_eq!(result, Err("device still busy".into()));
        assert!(slot.is_none());
        ensure_device(&mut slot, |_| panic!("lost device reused"), || Ok(Rc::new(2))).unwrap();
        assert_eq!(slot.as_deref(), Some(&2));
    }
}

fn e(x: windows::core::Error) -> String {
    format!("{x}")
}

unsafe fn wait_for_submission(
    dev: &ID3D12Device, queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64, stage: &str,
) -> Result<(), String> {
    queue.Signal(fence, value).map_err(|e| format!("{stage}: {}", fence::api_error(dev, "Signal", e)))?;
    fence::wait(fence, value, dev, None, 10_000).map_err(|e| format!("{stage}: {e}"))
}

fn init() -> Result<Gpu, String> {
    unsafe {
        if crate::state::config().d3d12_debug || std::env::var_os("UCL_D3D12_DEBUG").is_some() {
            // The debug layer must be enabled before this runner creates a device.
            let _ = crate::gpu::agility::enable_debug_layer();
        }
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(e)?;
        // `UCL_ADAPTER` picks the adapter (default: the first in high-performance order)
        let sel = crate::gpu::adapter::Selector::from_env_or("auto");
        let (dev, name): (ID3D12Device, String) = if sel == crate::gpu::adapter::Selector::Warp {
            let warp: IDXGIAdapter1 = factory.EnumWarpAdapter().map_err(e)?;
            let dev = crate::gpu::adapter::LEVELS
                .iter()
                .find_map(|&lvl| crate::gpu::agility::create_device(&warp, lvl).ok())
                .ok_or_else(|| "D3D12 device (WARP)".to_string())?;
            (dev, "WARP (software renderer)".into())
        } else {
            let candidates = crate::gpu::adapter::candidates(&factory, &sel);
            if candidates.is_empty() {
                return Err(crate::gpu::adapter::no_match(&factory, &sel));
            }
            let created = crate::gpu::adapter::create_device(&factory, &candidates)?;
            (created.device, created.name)
        };
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
        dev.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &mut sm as *mut _ as _, std::mem::size_of_val(&sm) as u32)
            .map_err(|x| format!("SM 6.6: {x}"))?;
        if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
            return Err(crate::gpu::agility::format_no_sm66_message(&name, crate::gpu::agility::state()));
        }
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &mut o1 as *mut _ as _, std::mem::size_of_val(&o1) as u32).map_err(e)?;
        if !o1.WaveOps.as_bool() || !o1.Int64ShaderOps.as_bool() {
            return Err(format!("{name}: no wave operations/int64"));
        }
        let wave64 = o1.WaveLaneCountMin <= 64 && o1.WaveLaneCountMax >= 64;
        let wave32 = o1.WaveLaneCountMin <= 32 && o1.WaveLaneCountMax >= 32;
        let mut o7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        let mesh = dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &mut o7 as *mut _ as _, std::mem::size_of_val(&o7) as u32).is_ok()
            && o7.MeshShaderTier.0 >= D3D12_MESH_SHADER_TIER_1.0;
        let queue: ID3D12CommandQueue =
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).map_err(e)?;
        let rs = root_signature(&dev, false)?;
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
        Ok(Gpu { dev, queue, rs, fence, value: 0, adapter: name, wave64, wave32, mesh })
    }
}

/// Root signature: u0 io, u1 res, u2 mem as root UAVs; CBV/SRV/UAV and sampler heaps
/// directly indexed (SM 6.6 `ResourceDescriptorHeap`); `graphics` adds the input assembler.
fn root_signature(dev: &ID3D12Device, graphics: bool) -> Result<ID3D12RootSignature, String> {
    super::pso::abi_root_signature(dev, graphics)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexDim {
    D1Array,
    D2,
    D2Array,
    D3,
    Cube,
    /// Typed buffer (test only): `width` elements of `format`, `height` = `depth` = 1.
    Buffer,
    /// Multisampled 2D texture with this many samples (SRV only). `data` holds every
    /// sample: texel (x, y) sample s at `((y · width + x) · samples + s) · texel_bytes`;
    /// `format` needs 32-bit channels (the samples are written by a per-sample draw).
    D2Ms(u32),
    /// Multisampled 2D array (`depth` slices, laid out as `D2Ms` slice after slice).
    D2MsArray(u32),
}

impl TexDim {
    fn samples(self) -> Option<u32> {
        match self {
            TexDim::D2Ms(n) | TexDim::D2MsArray(n) => Some(n),
            _ => None,
        }
    }
}

/// The typeless depth-stencil format of a stencil view format (None: not a stencil view).
fn stencil_resource(view: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match view {
        DXGI_FORMAT_X24_TYPELESS_G8_UINT => Some(DXGI_FORMAT_R24G8_TYPELESS),
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT => Some(DXGI_FORMAT_R32G8X24_TYPELESS),
        _ => None,
    }
}

/// The plane a test texture's data and SRV are in: 1 for a stencil view.
fn first_plane(t: &TestTexture) -> u32 {
    u32::from(stencil_resource(t.format).is_some())
}

/// A texture for kernel tests: SRV at heap index 2·i, UAV (if `uav`) at 2·i + 1. A D2 texture in
/// a stencil view format (X24_TYPELESS_G8_UINT, X32_TYPELESS_G8X24_UINT) is a depth-stencil
/// buffer whose stencil plane holds `data` (one byte a texel); its SRV is that view of plane 1.
pub struct TestTexture {
    pub dim: TexDim,
    pub format: DXGI_FORMAT,
    pub width: u32,
    pub height: u32,
    /// array slices (cube: 6 per cube) or depth
    pub depth: u32,
    pub texel_bytes: u32,
    /// tightly packed texels, slice after slice
    pub data: Vec<u8>,
    pub uav: bool,
}

/// A sampler for kernel tests at sampler heap index j.
pub struct TestSampler {
    pub filter: D3D12_FILTER,
    pub address: D3D12_TEXTURE_ADDRESS_MODE,
    pub comparison: Option<D3D12_COMPARISON_FUNC>,
}

struct Bound {
    _heaps: [ID3D12DescriptorHeap; 2],
    /// what the multisampled-texture fill draws use (alive until the list ran)
    _msaa: Vec<MsaaFill>,
    textures: Vec<(ID3D12Resource, Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>, u64)>,
    _upload: Option<ID3D12Resource>,
}

/// Create the descriptor heaps (always, so the directly indexed root signature is valid),
/// the test textures and samplers; record the uploads into `list`.
unsafe fn bind_resources(dev: &ID3D12Device, list: &ID3D12GraphicsCommandList, textures: &[TestTexture], samplers: &[TestSampler]) -> Result<Bound, String> {
    let n = (2 * textures.len()).max(2) as u32;
    let heap: ID3D12DescriptorHeap = dev
        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: n,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
        .map_err(e)?;
    let sheap: ID3D12DescriptorHeap = dev
        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: crate::hle::d3d12x::console_heap::GLOBAL_SAMPLER_HALF * 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
        .map_err(e)?;
    let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
    let sinc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
    let at = |h: &ID3D12DescriptorHeap, k: usize, step: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: h.GetCPUDescriptorHandleForHeapStart().ptr + k * step };
    let cmp_half = crate::hle::d3d12x::console_heap::GLOBAL_SAMPLER_HALF as usize;
    for (j, sm) in samplers.iter().take(cmp_half).enumerate() {
        let mut sd = D3D12_SAMPLER_DESC {
            Filter: sm.filter,
            AddressU: sm.address,
            AddressV: sm.address,
            AddressW: sm.address,
            MaxAnisotropy: 1,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ..Default::default()
        };
        if let Some(c) = sm.comparison {
            sd.ComparisonFunc = c;
        }
        dev.CreateSampler(&sd, at(&sheap, j, sinc));
        let cmp = crate::hle::d3d12x::console_heap::comparison_sampler_desc(&sd);
        dev.CreateSampler(&cmp, at(&sheap, j + cmp_half, sinc));
    }
    // all texture data through one upload buffer
    let mut descs = Vec::new();
    let mut total = 0u64;
    let mut plans = Vec::new();
    let mut msaa_plans = Vec::new();
    for t in textures {
        if let Some(n) = t.dim.samples() {
            // the samples go through a raw buffer read by the fill draw (+16: Load4 at the end)
            let size = t.data.len() as u64 + 16;
            msaa_plans.push(total);
            total = (total + size + 511) & !511;
            descs.push(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: t.width as u64,
                Height: t.height,
                DepthOrArraySize: t.depth as u16,
                MipLevels: 1,
                Format: t.format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: n, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            });
            plans.push(Vec::new());
            continue;
        }
        let (dim, depth_or_array) = match t.dim {
            TexDim::D3 => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, t.depth),
            TexDim::D1Array => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, t.depth),
            _ => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, t.depth),
        };
        let rd = if t.dim == TexDim::Buffer {
            D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: (t.width * t.texel_bytes) as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: if t.uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                ..Default::default()
            }
        } else { D3D12_RESOURCE_DESC {
            Dimension: dim,
            Width: t.width as u64,
            Height: t.height,
            DepthOrArraySize: depth_or_array as u16,
            MipLevels: 1,
            Format: stencil_resource(t.format).unwrap_or(t.format),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: if t.uav {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else if stencil_resource(t.format).is_some() {
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        } };
        let subs = if t.dim == TexDim::D3 { 1 } else { t.depth };
        let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subs as usize];
        let mut size = 0u64;
        dev.GetCopyableFootprints(&rd, first_plane(t), subs, total, Some(fps.as_mut_ptr()), None, None, Some(&mut size));
        total = (total + size + 511) & !511;
        plans.push(fps);
        descs.push(rd);
    }
    let upload = if total > 0 { Some(buffer(dev, total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?) } else { None };
    let mut out = Vec::new();
    if let Some(up) = &upload {
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).map_err(e)?;
        let mut mk = 0;
        for t in textures.iter().filter(|t| t.dim.samples().is_some()) {
            std::ptr::copy_nonoverlapping(t.data.as_ptr(), (p as *mut u8).add(msaa_plans[mk] as usize), t.data.len());
            mk += 1;
        }
        for (t, fps) in textures.iter().zip(&plans).filter(|(t, _)| t.dim.samples().is_none()) {
            let row = (t.width * t.texel_bytes) as usize;
            let slices = t.depth as usize;
            for z in 0..slices {
                let fp = if t.dim == TexDim::D3 { &fps[0] } else { &fps[z] };
                let slice_pitch = fp.Footprint.RowPitch as usize * t.height as usize;
                let zoff = if t.dim == TexDim::D3 { z * slice_pitch } else { 0 };
                for y in 0..t.height as usize {
                    let src = &t.data[(z * t.height as usize + y) * row..][..row];
                    let dst = (p as *mut u8).add(fp.Offset as usize + zoff + y * fp.Footprint.RowPitch as usize);
                    std::ptr::copy_nonoverlapping(src.as_ptr(), dst, row);
                }
            }
        }
        up.Unmap(0, None);
    }
    let mut msaa = Vec::new();
    let mut mk = 0;
    for (i, ((t, rd), fps)) in textures.iter().zip(&descs).zip(&plans).enumerate() {
        if t.dim.samples().is_some() {
            assert!(!t.uav, "multisampled test textures are SRVs");
            let f = msaa_fill(dev, list, t, rd, upload.as_ref().unwrap(), msaa_plans[mk])?;
            mk += 1;
            let mut sv = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: t.format, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default() };
            if let TexDim::D2MsArray(_) = t.dim {
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
                sv.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_SRV { FirstArraySlice: 0, ArraySize: t.depth };
            } else {
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
            }
            dev.CreateShaderResourceView(&f.tex, Some(&sv), at(&heap, 2 * i, inc));
            out.push((f.tex.clone(), Vec::new(), 0));
            msaa.push(f);
            continue;
        }
        let mut r: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, rd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r)
            .map_err(e)?;
        let r = r.ok_or("texture")?;
        if t.dim == TexDim::Buffer {
            list.CopyBufferRegion(&r, 0, upload.as_ref().unwrap(), fps[0].Offset, rd.Width);
        }
        for (k, fp) in fps.iter().enumerate().filter(|_| t.dim != TexDim::Buffer) {
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: transmute_copy(&r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: first_plane(t) + k as u32 } };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: transmute_copy(upload.as_ref().unwrap()),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        let after = if t.uav { D3D12_RESOURCE_STATE_UNORDERED_ACCESS } else { D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE };
        list.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, after)]);
        let mut sv = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: t.format, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default() };
        let mut uv = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: t.format, ..Default::default() };
        match t.dim {
            TexDim::D1Array => {
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
                sv.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: t.depth, ..Default::default() };
                uv.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
                uv.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV { ArraySize: t.depth, ..Default::default() };
            }
            TexDim::D2 => {
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                sv.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 1, PlaneSlice: first_plane(t), ..Default::default() };
                uv.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            }
            TexDim::D2Array => {
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                sv.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: t.depth, ..Default::default() };
                uv.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                uv.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { ArraySize: t.depth, ..Default::default() };
            }
            TexDim::D3 => {
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                sv.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() };
                uv.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                uv.Anonymous.Texture3D = D3D12_TEX3D_UAV { WSize: t.depth, ..Default::default() };
            }
            TexDim::Cube => {
                // a cube array, as translated shaders declare it (depth = 6 per cube)
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
                sv.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 1, NumCubes: t.depth / 6, ..Default::default() };
                uv.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                uv.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { ArraySize: t.depth, ..Default::default() };
            }
            TexDim::D2Ms(_) | TexDim::D2MsArray(_) => unreachable!(),
            TexDim::Buffer => {
                sv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
                sv.Anonymous.Buffer = D3D12_BUFFER_SRV { NumElements: t.width, ..Default::default() };
                uv.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                uv.Anonymous.Buffer = D3D12_BUFFER_UAV { NumElements: t.width, ..Default::default() };
            }
        }
        // a UAV texture has its SRV too, as D3D12.X gives a console image UAV a companion SRV
        // (RDNA images have no SRV / UAV distinction: the shader may read the slot)
        dev.CreateShaderResourceView(&r, Some(&sv), at(&heap, 2 * i, inc));
        if t.uav {
            dev.CreateUnorderedAccessView(&r, None::<&ID3D12Resource>, Some(&uv), at(&heap, 2 * i + 1, inc));
        }
        let mut readable = 0u64;
        let subs = fps.len() as u32;
        let mut rfps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subs as usize];
        dev.GetCopyableFootprints(rd, 0, subs, 0, Some(rfps.as_mut_ptr()), None, None, Some(&mut readable));
        out.push((r, rfps, readable));
    }
    list.SetDescriptorHeaps(&[Some(heap.clone()), Some(sheap.clone())]);
    Ok(Bound { _heaps: [heap, sheap], _msaa: msaa, textures: out, _upload: upload })
}

struct MsaaFill {
    tex: ID3D12Resource,
    _data: ID3D12Resource,
    _pso: ID3D12PipelineState,
    _rs: ID3D12RootSignature,
    _rtv: ID3D12DescriptorHeap,
}

/// Write every sample of a multisampled test texture: a full-screen draw per slice whose
/// pixel shader runs per sample (`SV_SampleIndex`) and returns the sample's bits from u0.
/// Leaves `list` with another pipeline and root signature bound.
unsafe fn msaa_fill(dev: &ID3D12Device, list: &ID3D12GraphicsCommandList, t: &TestTexture, rd: &D3D12_RESOURCE_DESC, upload: &ID3D12Resource, at: u64) -> Result<MsaaFill, String> {
    let n = t.dim.samples().unwrap();
    assert!(t.texel_bytes % 4 == 0 && t.texel_bytes <= 16, "multisampled test textures need 32-bit channels");
    let ty = match t.format {
        DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32G32_FLOAT | DXGI_FORMAT_R32G32B32A32_FLOAT => "float4",
        DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32G32_UINT | DXGI_FORMAT_R32G32B32A32_UINT => "uint4",
        DXGI_FORMAT_R32_SINT | DXGI_FORMAT_R32G32_SINT | DXGI_FORMAT_R32G32B32A32_SINT => "int4",
        _ => return Err(format!("multisampled test texture format {:?}", t.format)),
    };
    // u0: the samples of this slice
    let src = format!(
        "RWByteAddressBuffer D : register(u0);\n\
         float4 vs(uint id : SV_VertexID) : SV_Position {{ float2 p = float2((id << 1) & 2, id & 2); return float4(p * float2(2, -2) + float2(-1, 1), 0, 1); }}\n\
         {ty} ps(float4 pos : SV_Position, uint s : SV_SampleIndex) : SV_Target {{\n\
           uint2 xy = uint2(pos.xy);\n\
           uint i = ((xy.y * {w}u + xy.x) * {n}u + s) * {b}u;\n\
           uint4 v = D.Load4(i);\n\
           uint k = {b}u / 4u; v = uint4(v.x, k > 1u ? v.y : 0u, k > 2u ? v.z : 0u, k > 3u ? v.w : 0u);\n\
           return ({ty})({conv}(v));\n\
         }}\n",
        w = t.width,
        b = t.texel_bytes,
        conv = if ty == "float4" { "asfloat" } else { "" },
    );
    let vs = super::dxc::compile(&src, "vs", "vs_6_6", &[])?;
    let ps = super::dxc::compile(&src, "ps", "ps_6_6", &[])?;
    let rs = root_signature(dev, false)?;
    let mut pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: transmute_copy(&rs),
        VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as _, BytecodeLength: vs.len() },
        PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() },
        SampleMask: u32::MAX,
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: n, Quality: 0 },
        ..Default::default()
    };
    pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
    pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pd.RasterizerState.DepthClipEnable = true.into();
    pd.RTVFormats[0] = t.format;
    let pso: ID3D12PipelineState = dev.CreateGraphicsPipelineState(&pd).map_err(|x| format!("CreateGraphicsPipelineState (MSAA fill): {x}"))?;
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, rd, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut r)
        .map_err(|x| format!("MSAA texture: {x}"))?;
    let tex = r.ok_or("texture")?;
    let size = t.data.len() as u64 + 16;
    let data = buffer(dev, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
    list.CopyBufferRegion(&data, 0, upload, at, size);
    list.ResourceBarrier(&[transition(&data, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
    let rtv_heap: ID3D12DescriptorHeap = dev
        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: t.depth.max(1), ..Default::default() })
        .map_err(e)?;
    let rinc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
    list.SetPipelineState(&pso);
    list.SetGraphicsRootSignature(&rs);
    list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: t.width as f32, Height: t.height as f32, MinDepth: 0.0, MaxDepth: 1.0 }]);
    list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: t.width as i32, bottom: t.height as i32 }]);
    let slice_bytes = (t.width * t.height * n * t.texel_bytes) as u64;
    for z in 0..t.depth.max(1) {
        let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_heap.GetCPUDescriptorHandleForHeapStart().ptr + z as usize * rinc };
        let mut rv = D3D12_RENDER_TARGET_VIEW_DESC { Format: t.format, ..Default::default() };
        if let TexDim::D2MsArray(_) = t.dim {
            rv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
            rv.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_RTV { FirstArraySlice: z, ArraySize: 1 };
        } else {
            rv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS;
        }
        dev.CreateRenderTargetView(&tex, Some(&rv), h);
        list.OMSetRenderTargets(1, Some(&h), false, None);
        list.SetGraphicsRootUnorderedAccessView(0, data.GetGPUVirtualAddress() + z as u64 * slice_bytes);
        list.DrawInstanced(3, 1, 0, 0);
    }
    list.ResourceBarrier(&[transition(&tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
    Ok(MsaaFill { tex, _data: data, _pso: pso, _rs: rs, _rtv: rtv_heap })
}

/// The ready mask (`super::PART_MASK`): a raw SRV over an upload buffer with it.
fn part_mask_view(dev: &ID3D12Device, heap: &ID3D12DescriptorHeap, inc: usize) -> Result<ID3D12Resource, String> {
    let buf = buffer(dev, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
    #[cfg(test)]
    let mask = PART_MASK_FOR_TEST.with(|m| m.get());
    #[cfg(not(test))]
    let mask = [u32::MAX; 4];
    unsafe {
        let mut p = std::ptr::null_mut();
        buf.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
        p.cast::<[u32; 4]>().write(mask);
        buf.Unmap(0, None);
        let mut h = heap.GetCPUDescriptorHandleForHeapStart();
        h.ptr += super::PART_MASK as usize * inc;
        dev.CreateShaderResourceView(&buf, Some(&part_mask_srv()), h);
    }
    Ok(buf)
}

/// The view of the ready mask: 16 raw bytes.
pub fn part_mask_srv() -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
        },
    }
}

#[cfg(test)]
thread_local! {
    static PART_MASK_FOR_TEST: std::cell::Cell<[u32; 4]> = const { std::cell::Cell::new([u32::MAX; 4]) };
}

/// This thread's dispatches run with `mask` until the guard is dropped.
#[cfg(test)]
pub(crate) fn set_part_mask_for_test(mask: [u32; 4]) -> impl Drop {
    struct Restore([u32; 4]);
    impl Drop for Restore {
        fn drop(&mut self) {
            PART_MASK_FOR_TEST.with(|m| m.set(self.0));
        }
    }
    Restore(PART_MASK_FOR_TEST.with(|m| m.replace(mask)))
}

fn buffer(dev: &ID3D12Device, size: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    unsafe {
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r)
            .map_err(e)?;
    }
    r.ok_or_else(|| "buffer".into())
}

fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Name of the GPU the kernels run on (None: no usable GPU).
/// The tests' device (with the Agility SDK when there is one): a test that makes its own device
/// first leaves the SDK unappliable for the process (0x887E0003), and the GPU tests after it skip.
pub fn device() -> Result<ID3D12Device, String> {
    Ok(lock_gpu()?.as_ref().unwrap().dev.clone())
}

pub fn adapter() -> Result<String, String> {
    Ok(lock_gpu()?.as_ref().unwrap().adapter.clone())
}

pub fn wave64_supported() -> Result<bool, String> {
    Ok(lock_gpu()?.as_ref().unwrap().wave64)
}

/// Whether the adapter runs 32-lane waves (`[WaveSize(32)]`).
pub fn wave32_supported() -> Result<bool, String> {
    Ok(lock_gpu()?.as_ref().unwrap().wave32)
}

/// Whether wave64 programs need the split form here (`Options::split_wave64`): the
/// adapter runs only 32-lane waves. False without a usable GPU.
pub fn split_wave64() -> bool {
    wave64_supported() == Ok(false) || (super::pso::split_wave64_forced() && wave64_programs_supported() == Ok(true))
}

/// Whether wave64 programs run on this adapter at all: natively (64-lane waves) or split (32).
pub fn wave64_programs_supported() -> Result<bool, String> {
    let g = lock_gpu()?;
    let gpu = g.as_ref().unwrap();
    Ok(gpu.wave64 || gpu.wave32)
}

/// Whether a wave64 VS / PS may run in 32-lane waves here (`pso::graphics_wave32`): the
/// adapter runs 32-lane waves at all, or the split form is forced. False without a usable GPU.
pub fn graphics_wave32() -> bool {
    if split_wave64() {
        return true;
    }
    lock_gpu().is_ok_and(|g| g.as_ref().unwrap().wave32)
}

/// The split flag for a program of `mode` on this adapter: `graphics_wave32` for a VS / PS,
/// `split_wave64` for the rest.
pub fn split_for(mode: &super::Mode) -> bool {
    if matches!(mode, super::Mode::Vertex(_) | super::Mode::Pixel(_)) {
        graphics_wave32()
    } else {
        split_wave64()
    }
}

/// `Options` for programs run on this adapter: the split wave64 form where it is needed.
pub fn options(mode: super::Mode) -> super::Options {
    super::Options { split_wave64: split_for(&mode), mode, ..Default::default() }
}

/// A split wave64 kernel stores the upper half's SGPRs too: both halves must end with the
/// same scalar state (they would otherwise have branched differently).
fn split_halves_agree(raw: &[u32]) -> Result<(), String> {
    let at = super::KERNEL_SPLIT_SGPRS;
    if raw[at + KERNEL_SGPRS] != super::KERNEL_SPLIT_MAGIC {
        return Ok(());
    }
    let differ: Vec<String> = (0..KERNEL_SGPRS).filter(|&i| raw[i] != raw[at + i]).map(|i| format!("s{i}: {:#x} / {:#x}", raw[i], raw[at + i])).collect();
    if differ.is_empty() {
        Ok(())
    } else {
        Err(format!("split wave64: the halves ended with different SGPRs (lower / upper): {}", differ.join(", ")))
    }
}

/// Whether the adapter runs mesh shaders (`mesh_draw`); an integrated RDNA2 GPU, for one,
/// reports wave64 but no mesh shader tier.
pub fn mesh_shaders_supported() -> Result<bool, String> {
    Ok(lock_gpu()?.as_ref().unwrap().mesh)
}

/// A GPU test (or a part of one) that cannot run here, `reason` one of "no GPU", "no DXC",
/// "no wave64", "no mesh shaders": `SKIPPED <test>: <reason>` written to stderr itself, so the
/// line shows without `--nocapture` (libtest captures only `print!` / `eprint!`), and
/// `scripts/test.ps1` counts them. `UCL_REQUIRE_GPU=wave64` or `=mesh` (or both, comma-separated)
/// turns a skip that leaves that coverage out into a failure.
pub fn skip_test(reason: &str) {
    use std::io::Write;
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("?");
    let required = std::env::var("UCL_REQUIRE_GPU").unwrap_or_default();
    let fails = required.split(',').map(str::trim).any(|r| match r {
        "wave64" => reason != "no mesh shaders",
        "mesh" => reason != "no wave64",
        _ => false,
    });
    if fails {
        panic!("{test}: {reason}, but UCL_REQUIRE_GPU={required}");
    }
    let _ = writeln!(std::io::stderr(), "SKIPPED {test}: {reason}");
}

/// Skip a child-process test with a structured marker so the parent reports it via `skip_test`
/// instead of silently treating exit code 0 as a pass.
#[cfg(test)]
pub(crate) fn child_skip(reason: &str) -> ! {
    println!("CHILD_SKIP: {reason}");
    std::process::exit(0);
}

/// Spawn this test binary with `--exact <exact_name> --nocapture` and `env_key=1`:
/// if the child prints `CHILD_SKIP: <reason>`, forward it to `runner::skip_test`; otherwise
/// require exit code 0 and `"1 passed"` in stdout so early exits or renamed tests cannot pass
/// vacuously.
#[cfg(test)]
pub(crate) fn run_child_test(exact_name: &str, env_key: &str, context: &str) {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", exact_name, "--nocapture"]).env(env_key, "1");
    let (status, out, err) = child_output(&mut cmd, context);
    if status.success() {
        if let Some(reason) = out.lines().find_map(|l| l.strip_prefix("CHILD_SKIP: ")) {
            skip_test(reason);
            return;
        }
    }
    assert!(
        status.success() && out.contains("1 passed"),
        "{context} (status={status}): {out}\n{err}",
    );
}

/// Required GPU tests must actually run their one selected test. Exit code zero alone
/// includes a misspelled --exact name, early process exit and explicit child skips.
#[cfg(test)]
pub(crate) fn run_required_child_test(cmd: &mut std::process::Command, context: &str) {
    let (status, out, err) = child_output(cmd, context);
    assert!(
        status.success() && required_child_passed(&out, &err),
        "{context} (status={status}): {out}\n{err}",
    );
}

#[cfg(test)]
fn required_child_passed(out: &str, err: &str) -> bool {
    !out.contains("CHILD_SKIP:") && !err.contains("CHILD_SKIP:")
        && !out.contains("SKIPPED ") && !err.contains("SKIPPED ")
        && out.lines().any(|line| line.starts_with("test result: ok. 1 passed; 0 failed; 0 ignored;"))
}

#[cfg(test)]
#[test]
fn required_child_needs_one_real_pass_and_rejects_skips() {
    let pass = "running 1 test\r\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 23 filtered out\r\n";
    assert!(required_child_passed(pass, "normal diagnostics"));
    for bad in ["", "1 passed", "test result: ok. 0 passed; 0 failed; 0 ignored;",
                "test result: ok. 11 passed; 0 failed; 0 ignored;", "test result: FAILED. 1 passed; 1 failed; 0 ignored;"] {
        assert!(!required_child_passed(bad, ""));
    }
    for marker in ["SKIPPED child: no GPU", "CHILD_SKIP: no GPU"] {
        assert!(!required_child_passed(pass, marker));
        assert!(!required_child_passed(&format!("{marker}\n{pass}"), ""));
    }
}

#[cfg(test)]
fn child_output(cmd: &mut std::process::Command, context: &str) -> (std::process::ExitStatus, String, String) {
    use std::io::Read;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    const CHILD_TIMEOUT: Duration = Duration::from_secs(60);

    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout_pipe = child.stdout.take().unwrap();
    let mut stderr_pipe = child.stderr.take().unwrap();
    let out_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buf);
        buf
    });
    let err_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + CHILD_TIMEOUT;
    // Include pipe readers in the deadline. A descendant can inherit the child's handles
    // and keep both readers blocked even after the test executable exits.
    let mut status = child.try_wait().unwrap();
    while status.is_none() || !out_reader.is_finished() || !err_reader.is_finished() {
        if Instant::now() >= deadline {
            let kill = if status.is_none() { child.kill().err() } else { None };
            let grace = Instant::now() + Duration::from_secs(2);
            while Instant::now() < grace {
                if status.is_none() { status = child.try_wait().unwrap(); }
                if status.is_some() && out_reader.is_finished() && err_reader.is_finished() { break }
                std::thread::sleep(Duration::from_millis(20));
            }
            let partial = |reader: std::thread::JoinHandle<Vec<u8>>| {
                if !reader.is_finished() { return "<pipe still open>".to_string() }
                String::from_utf8_lossy(&reader.join().unwrap_or_default()).into_owned()
            };
            panic!("{context} timed out after {}s (status={status:?}, kill={kill:?}):\n{}\n{}",
                CHILD_TIMEOUT.as_secs(), partial(out_reader), partial(err_reader));
        }
        std::thread::sleep(Duration::from_millis(20));
        if status.is_none() { status = child.try_wait().unwrap(); }
    }

    let out = String::from_utf8_lossy(&out_reader.join().unwrap()).into_owned();
    let err = String::from_utf8_lossy(&err_reader.join().unwrap()).into_owned();
    (status.unwrap(), out, err)
}

/// Run a compiled kernel (DXIL) with `state` and flat memory `mem`.
pub fn run(dxil: &[u8], state: &KernelState, mem: &[u32]) -> Result<KernelResult, String> {
    run_with(dxil, state, mem, &[], &[])
}

/// `run` with test textures (SRV at heap index 2·i, UAV at 2·i + 1) and samplers.
pub fn run_with(dxil: &[u8], state: &KernelState, mem: &[u32], textures: &[TestTexture], samplers: &[TestSampler]) -> Result<KernelResult, String> {
    run_with_statics(dxil, state, mem, textures, samplers, &[])
}

/// `run_with` for a kernel with static samplers (`Translation::static_samplers`).
pub fn run_with_statics(
    dxil: &[u8],
    state: &KernelState,
    mem: &[u32],
    textures: &[TestTexture],
    samplers: &[TestSampler],
    statics: &[super::pso::StaticSampler],
) -> Result<KernelResult, String> {
    let mut g = lock_gpu()?;
    let gpu = g.as_mut().unwrap();
    let rs: ID3D12RootSignature = if statics.is_empty() { gpu.rs.clone() } else { super::pso::abi_root_signature_with(&gpu.dev, false, statics)? };
    let mut io: Vec<u32> = state.sgpr.clone();
    io.resize(KERNEL_SGPRS, 0);
    io[KERNEL_SCC_SLOT] = state.scc;
    for lane in 0..KERNEL_LANES {
        let mut regs = state.vgpr.get(lane).cloned().unwrap_or_default();
        regs.resize(KERNEL_VGPRS, 0);
        io.extend_from_slice(&regs);
    }
    let mem_len = mem.len().max(64);
    unsafe {
        let dev = &gpu.dev;
        let pso: ID3D12PipelineState = dev
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: transmute_copy(&rs),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
                ..Default::default()
            })
            .map_err(|x| format!("CreateComputePipelineState: {x}"))?;
        let io_bytes = (io.len() * 4) as u64;
        let res_bytes = (KERNEL_RES_DWORDS * 4) as u64;
        let mem_bytes = (mem_len * 4) as u64;
        let upload = buffer(dev, io_bytes + mem_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
        let io_buf = buffer(dev, io_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let mem_buf = buffer(dev, mem_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let res_buf = buffer(dev, res_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let readback = buffer(dev, res_bytes + mem_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).map_err(e)?;
        std::ptr::copy_nonoverlapping(io.as_ptr(), p as *mut u32, io.len());
        let mut m = mem.to_vec();
        m.resize(mem_len, 0);
        std::ptr::copy_nonoverlapping(m.as_ptr(), (p as *mut u32).add(io.len()), m.len());
        upload.Unmap(0, None);

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &pso).map_err(e)?;
        list.CopyBufferRegion(&io_buf, 0, &upload, 0, io_bytes);
        list.CopyBufferRegion(&mem_buf, 0, &upload, io_bytes, mem_bytes);
        list.ResourceBarrier(&[
            transition(&io_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&mem_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&res_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        let bound = bind_resources(dev, &list, textures, samplers)?;
        // multisampled test textures were filled by draws
        list.SetPipelineState(&pso);
        list.SetComputeRootSignature(&rs);
        list.SetComputeRootUnorderedAccessView(0, io_buf.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(1, res_buf.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(2, mem_buf.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[
            transition(&res_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&mem_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
        ]);
        list.CopyBufferRegion(&readback, 0, &res_buf, 0, res_bytes);
        list.CopyBufferRegion(&readback, res_bytes, &mem_buf, 0, mem_bytes);
        // UAV textures back for checks
        let mut tex_back = Vec::new();
        for (i, t) in textures.iter().enumerate() {
            if !t.uav {
                continue;
            }
            let (r, fps, size) = &bound.textures[i];
            let rb = buffer(dev, *size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;
            list.ResourceBarrier(&[transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            if t.dim == TexDim::Buffer {
                list.CopyBufferRegion(&rb, fps[0].Offset, r, 0, (t.width * t.texel_bytes) as u64);
            }
            for (k, fp) in fps.iter().enumerate().filter(|_| t.dim != TexDim::Buffer) {
                let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
                let src = D3D12_TEXTURE_COPY_LOCATION { pResource: transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k as u32 } };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            }
            tex_back.push((i, rb));
        }
        list.Close().map_err(e)?;
        gpu.queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
        gpu.value += 1;
        wait_for_submission(dev, &gpu.queue, &gpu.fence, gpu.value, "kernel dispatch")?;
        let mut p = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut p)).map_err(e)?;
        let raw = std::slice::from_raw_parts(p as *const u32, KERNEL_RES_DWORDS).to_vec();
        let mem_out = std::slice::from_raw_parts((p as *const u32).add(KERNEL_RES_DWORDS), mem_len).to_vec();
        readback.Unmap(0, None);
        let mut tex_out = Vec::new();
        for (i, rb) in &tex_back {
            let t = &textures[*i];
            let (_, fps, _) = &bound.textures[*i];
            let mut q = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut q)).map_err(e)?;
            let row = (t.width * t.texel_bytes) as usize;
            let mut v = Vec::new();
            for z in 0..t.depth as usize {
                let fp = if t.dim == TexDim::D3 { &fps[0] } else { &fps[z] };
                let zoff = if t.dim == TexDim::D3 { z * fp.Footprint.RowPitch as usize * t.height as usize } else { 0 };
                for y in 0..t.height as usize {
                    let s = std::slice::from_raw_parts((q as *const u8).add(fp.Offset as usize + zoff + y * fp.Footprint.RowPitch as usize), row);
                    v.extend_from_slice(s);
                }
            }
            rb.Unmap(0, None);
            tex_out.push(v);
        }
        let mut p = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut p)).map_err(e)?;
        readback.Unmap(0, None);
        let vgpr = (0..KERNEL_LANES)
            .map(|l| raw[KERNEL_SGPRS + l * KERNEL_VGPRS..KERNEL_SGPRS + (l + 1) * KERNEL_VGPRS].to_vec())
            .collect();
        drop(bound);
        split_halves_agree(&raw)?;
        Ok(KernelResult { sgpr: raw[..KERNEL_SGPRS].to_vec(), vgpr, scc: raw[KERNEL_SCC_SLOT], raw, mem: mem_out, textures: tex_out })
    }
}

/// Run a whole console program: its code region is also placed in `mem` at address 0,
/// so constants addressed through s_getpc_b64 are found; `extra` follows the code
/// (dword-aligned, at the returned offset).
pub fn run_program(code: &[u8], state: &KernelState, extra: &[u32]) -> Result<(KernelResult, usize), String> {
    let mut mem: Vec<u32> = code.chunks(4).map(|c| {
        let mut b = [0u8; 4];
        b[..c.len()].copy_from_slice(c);
        u32::from_le_bytes(b)
    }).collect();
    let at = mem.len() * 4;
    mem.extend_from_slice(extra);
    Ok((run_code(code, state, &mem)?, at))
}

/// `UCL_DIRECT_DXIL=1`: kernels are translated by the direct DXIL backend (`gpu::dxil::kernel`)
/// instead of HLSL + DXC; an unsupported instruction is an error (no fallback).
pub fn direct_dxil() -> bool {
    crate::gpu::dxil::kernel::enabled()
}

/// A kernel through the direct DXIL backend: a wave64 program in the split form where this
/// adapter needs it, as `options` does for the HLSL path.
pub fn direct_kernel(code: &[u8], wave64: bool) -> Result<Vec<u8>, String> {
    direct_kernel_full(code, wave64).map(|k| k.dxil)
}

/// `direct_kernel` with the static samplers the kernel's root signature needs.
pub fn direct_kernel_full(code: &[u8], wave64: bool) -> Result<crate::gpu::dxil::kernel::Kernel, String> {
    crate::gpu::dxil::kernel::translate_full(code, crate::gpu::dxil::kernel::KernelOptions { wave64, split: wave64 && split_wave64(), mem_windows: 1, sampler_base: 0 })
}

/// Translate + compile + run RDNA2 code as a kernel, with test textures and samplers.
pub fn run_code_with(code: &[u8], state: &KernelState, mem: &[u32], textures: &[TestTexture], samplers: &[TestSampler]) -> Result<KernelResult, String> {
    if direct_dxil() {
        let k = direct_kernel_full(code, true)?;
        return run_with_statics(&k.dxil, state, mem, textures, samplers, &k.static_samplers);
    }
    let t = super::translate(code, &options(super::Mode::Kernel))?;
    if !t.complete() {
        return Err(format!("unsupported instructions: {:?}", t.unsupported));
    }
    let dxil = super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).map_err(|x| format!("{x}\n--- HLSL ---\n{}", t.hlsl))?;
    run_with_statics(&dxil, state, mem, textures, samplers, &t.static_samplers)
}

/// Translate + compile + run RDNA2 code as a kernel.
pub fn run_code(code: &[u8], state: &KernelState, mem: &[u32]) -> Result<KernelResult, String> {
    if direct_dxil() {
        let k = direct_kernel_full(code, true)?;
        return run_with_statics(&k.dxil, state, mem, &[], &[], &k.static_samplers);
    }
    let opt = options(super::Mode::Kernel);
    let t = super::translate(code, &opt)?;
    if !t.complete() {
        return Err(format!("unsupported instructions: {:?}", t.unsupported));
    }
    let dxil = super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).map_err(|x| format!("{x}\n--- HLSL ---\n{}", t.hlsl))?;
    run(&dxil, state, mem)
}

/// One vertex input element: (semantic name, index, format, byte offset).
pub struct VertexElement {
    pub semantic: &'static str,
    pub index: u32,
    pub format: DXGI_FORMAT,
    pub offset: u32,
}

/// Draw the vertices (triangle list) with recompiled VS/PS (DXIL) into a `size`×`size`
/// R32G32B32A32_FLOAT target cleared to `clear`; returns the pixels row by row.
#[allow(clippy::too_many_arguments)]
pub fn draw(
    vs: &[u8],
    ps: &[u8],
    layout: &[VertexElement],
    vertices: &[f32],
    stride: u32,
    sgprs: &[u32],
    mem: &[u32],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    draw_gs(vs, None, ps, layout, vertices, stride, sgprs, mem, size, clear)
}

/// `draw` with a geometry shader (DXIL) between the VS and the PS.
#[allow(clippy::too_many_arguments)]
pub fn draw_gs(
    vs: &[u8],
    gs: Option<&[u8]>,
    ps: &[u8],
    layout: &[VertexElement],
    vertices: &[f32],
    stride: u32,
    sgprs: &[u32],
    mem: &[u32],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    draw_gs_views(vs, gs, ps, layout, vertices, stride, &[], sgprs, mem, &[], &[], size, clear)
}

/// `draw_gs` of an indexed triangle list (`indices`).
#[allow(clippy::too_many_arguments)]
pub fn draw_gs_indexed(
    vs: &[u8],
    gs: Option<&[u8]>,
    ps: &[u8],
    layout: &[VertexElement],
    vertices: &[f32],
    stride: u32,
    indices: &[u32],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    draw_gs_views(vs, gs, ps, layout, vertices, stride, indices, &[], &[], &[], &[], size, clear)
}

/// `draw` with textures and samplers in the directly indexed heaps (see `ViewTexture`).
#[allow(clippy::too_many_arguments)]
pub fn draw_views(
    vs: &[u8],
    ps: &[u8],
    layout: &[VertexElement],
    vertices: &[f32],
    stride: u32,
    sgprs: &[u32],
    mem: &[u32],
    textures: &[ViewTexture],
    samplers: &[D3D12_SAMPLER_DESC],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    draw_gs_views(vs, None, ps, layout, vertices, stride, &[], sgprs, mem, textures, samplers, size, clear)
}

#[allow(clippy::too_many_arguments)]
fn draw_gs_views(
    vs: &[u8],
    gs: Option<&[u8]>,
    ps: &[u8],
    layout: &[VertexElement],
    vertices: &[f32],
    stride: u32,
    indices: &[u32],
    sgprs: &[u32],
    mem: &[u32],
    textures: &[ViewTexture],
    samplers: &[D3D12_SAMPLER_DESC],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    let mut g = lock_gpu()?;
    let gpu = g.as_mut().unwrap();
    unsafe {
        let dev = &gpu.dev;
        let rs = root_signature(dev, true)?;
        let names: Vec<std::ffi::CString> = layout.iter().map(|l| std::ffi::CString::new(l.semantic).unwrap()).collect();
        let elems: Vec<D3D12_INPUT_ELEMENT_DESC> = layout
            .iter()
            .zip(&names)
            .map(|(l, n)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: windows::core::PCSTR(n.as_ptr() as *const u8),
                SemanticIndex: l.index,
                Format: l.format,
                InputSlot: 0,
                AlignedByteOffset: l.offset,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            })
            .collect();
        let mut pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: transmute_copy(&rs),
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as _, BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() },
            GS: gs.map_or_else(D3D12_SHADER_BYTECODE::default, |g| D3D12_SHADER_BYTECODE { pShaderBytecode: g.as_ptr() as _, BytecodeLength: g.len() }),
            SampleMask: u32::MAX,
            InputLayout: D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elems.as_ptr(), NumElements: elems.len() as u32 },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pd.RasterizerState.DepthClipEnable = true.into();
        pd.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
        let pso: ID3D12PipelineState = dev.CreateGraphicsPipelineState(&pd).map_err(|x| format!("CreateGraphicsPipelineState: {x}"))?;
        let draw = Draw { sgprs: sgprs.to_vec(), scissor: [0, 0, size as i32, size as i32] };
        draw_indexed_on(dev, &pso, &rs, vertices, stride, indices, &[draw], mem, textures, samplers, size, clear)
    }
}

/// Render with an existing graphics pipeline on `dev` (its own queue): vertex buffer
/// `vertices` (`stride` bytes per vertex, triangle list), the UCL shader ABI bound – root
/// signature `rs`, u0 = `sgprs` (initial SGPRs), u1 = scratch, u2 = `mem` (flat memory) –
/// into a `size`² RGBA32F target cleared to `clear`. Returns the pixels, row by row.
#[allow(clippy::too_many_arguments)]
pub fn draw_on(
    dev: &ID3D12Device,
    pso: &ID3D12PipelineState,
    rs: &ID3D12RootSignature,
    vertices: &[f32],
    stride: u32,
    sgprs: &[u32],
    mem: &[u32],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    let draw = Draw { sgprs: sgprs.to_vec(), scissor: [0, 0, size as i32, size as i32] };
    draw_on_multi(dev, pso, rs, vertices, stride, &[draw], mem, &[], &[], size, clear)
}

/// A texture in D3D12 terms (e.g. decoded from a console T# by `gpu::desc`): SRV at
/// descriptor heap index 2·i; `data` = the `MipLevels` levels one after the other, each in
/// tightly packed rows (`row_bytes` for level 0, its width's share for the smaller ones).
pub struct ViewTexture {
    pub res: D3D12_RESOURCE_DESC,
    pub srv: D3D12_SHADER_RESOURCE_VIEW_DESC,
    pub data: Vec<u8>,
    pub row_bytes: usize,
}

/// One draw of `draw_on_multi`: its initial SGPRs (u0 – user data) and scissor rectangle
/// (left, top, right, bottom).
pub struct Draw {
    pub sgprs: Vec<u32>,
    pub scissor: [i32; 4],
}

/// Heaps with `textures` (SRV at 2·i) and `samplers` (at j), bound on `list`.
unsafe fn bind_views(dev: &ID3D12Device, list: &ID3D12GraphicsCommandList, textures: &[ViewTexture], samplers: &[D3D12_SAMPLER_DESC]) -> Result<Vec<windows::core::IUnknown>, String> {
    let heap: ID3D12DescriptorHeap = dev
        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: (2 * textures.len()).max(2) as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
        .map_err(e)?;
    let sheap: ID3D12DescriptorHeap = dev
        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: crate::hle::d3d12x::console_heap::GLOBAL_SAMPLER_HALF * 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
        .map_err(e)?;
    let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
    let sinc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
    let at = |h: &ID3D12DescriptorHeap, k: usize, step: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: h.GetCPUDescriptorHandleForHeapStart().ptr + k * step };
    let cmp_half = crate::hle::d3d12x::console_heap::GLOBAL_SAMPLER_HALF as usize;
    for (j, sd) in samplers.iter().take(cmp_half).enumerate() {
        dev.CreateSampler(sd, at(&sheap, j, sinc));
        let cmp = crate::hle::d3d12x::console_heap::comparison_sampler_desc(sd);
        dev.CreateSampler(&cmp, at(&sheap, j + cmp_half, sinc));
    }
    let mut keep: Vec<windows::core::IUnknown> = vec![heap.cast().map_err(e)?, sheap.cast().map_err(e)?];
    for (i, t) in textures.iter().enumerate() {
        let levels = t.res.MipLevels.max(1) as usize;
        let slices = if t.res.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { t.res.DepthOrArraySize.max(1) as usize };
        let subresources = levels * slices;
        let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subresources];
        let (mut rows, mut total) = (vec![0u32; subresources], 0u64);
        dev.GetCopyableFootprints(&t.res, 0, subresources as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), None, Some(&mut total));
        let up = buffer(dev, total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).map_err(e)?;
        let texel = t.row_bytes / (t.res.Width as usize).max(1);
        let mut offset = 0usize;
        for (k, fp) in fps.iter().enumerate() {
            let mip = k % levels;
            let row_bytes = ((t.res.Width as usize) >> mip).max(1) * texel;
            for y in 0..rows[k] as usize {
                if let Some(src) = t.data.get(offset + y * row_bytes..offset + (y + 1) * row_bytes) {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), (p as *mut u8).add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize), row_bytes);
                }
            }
            offset += rows[k] as usize * row_bytes;
        }
        up.Unmap(0, None);
        let mut r: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &t.res, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r)
            .map_err(|x| format!("texture {i}: {x}"))?;
        let r = r.ok_or("texture")?;
        for (k, fp) in fps.iter().enumerate() {
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: transmute_copy(&r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k as u32 } };
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: transmute_copy(&up), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        list.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
        dev.CreateShaderResourceView(&r, Some(&t.srv), at(&heap, 2 * i, inc));
        keep.push(r.cast().map_err(e)?);
        keep.push(up.cast().map_err(e)?);
    }
    list.SetDescriptorHeaps(&[Some(heap), Some(sheap)]);
    Ok(keep)
}

/// Several draws with one pipeline in one command list: each draw gets its own user data
/// (u0 – e.g. a different descriptor table pointer) and scissor; textures and samplers in
/// the directly indexed heaps (see `ViewTexture`). Otherwise as `draw_on`.
#[allow(clippy::too_many_arguments)]
pub fn draw_on_multi(
    dev: &ID3D12Device,
    pso: &ID3D12PipelineState,
    rs: &ID3D12RootSignature,
    vertices: &[f32],
    stride: u32,
    draws: &[Draw],
    mem: &[u32],
    textures: &[ViewTexture],
    samplers: &[D3D12_SAMPLER_DESC],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    draw_indexed_on(dev, pso, rs, vertices, stride, &[], draws, mem, textures, samplers, size, clear)
}

/// `draw_on_multi`, the draws indexed when there are `indices` (one index buffer for all).
#[allow(clippy::too_many_arguments)]
fn draw_indexed_on(
    dev: &ID3D12Device,
    pso: &ID3D12PipelineState,
    rs: &ID3D12RootSignature,
    vertices: &[f32],
    stride: u32,
    indices: &[u32],
    draws: &[Draw],
    mem: &[u32],
    textures: &[ViewTexture],
    samplers: &[D3D12_SAMPLER_DESC],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    unsafe {
        let queue: ID3D12CommandQueue =
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).map_err(e)?;
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;

        let tex = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: size as u64,
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let cv = D3D12_CLEAR_VALUE { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, Anonymous: D3D12_CLEAR_VALUE_0 { Color: clear } };
        let mut rt: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &tex,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            Some(&cv),
            &mut rt,
        )
        .map_err(e)?;
        let rt = rt.ok_or("render target")?;
        let heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .map_err(e)?;
        let rtv = heap.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(&rt, None, rtv);

        // vertex buffer + io (SGPRs) + mem in one upload heap
        let vb_bytes = (vertices.len() * 4) as u64;
        // user data of every draw, 128 dwords (512 bytes) apart
        let mut io = Vec::with_capacity(draws.len() * KERNEL_SGPRS);
        for d in draws {
            let mut r = d.sgprs.clone();
            r.resize(KERNEL_SGPRS, 0);
            io.extend_from_slice(&r);
        }
        let io_bytes = (io.len() * 4) as u64;
        let mem_len = mem.len().max(64);
        let mem_bytes = (mem_len * 4) as u64;
        let upload = buffer(dev, vb_bytes + io_bytes + mem_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).map_err(e)?;
        std::ptr::copy_nonoverlapping(vertices.as_ptr() as *const u32, p as *mut u32, vertices.len());
        std::ptr::copy_nonoverlapping(io.as_ptr(), (p as *mut u32).add(vertices.len()), io.len());
        let mut m = mem.to_vec();
        m.resize(mem_len, 0);
        std::ptr::copy_nonoverlapping(m.as_ptr(), (p as *mut u32).add(vertices.len() + io.len()), m.len());
        upload.Unmap(0, None);
        let io_buf = buffer(dev, io_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let mem_buf = buffer(dev, mem_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let res_buf = buffer(dev, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;

        let mut layout_fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        dev.GetCopyableFootprints(&tex, 0, 1, 0, Some(&mut layout_fp), None, None, Some(&mut total));
        let readback = buffer(dev, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, pso).map_err(e)?;
        list.CopyBufferRegion(&io_buf, 0, &upload, vb_bytes, io_bytes);
        list.CopyBufferRegion(&mem_buf, 0, &upload, vb_bytes + io_bytes, mem_bytes);
        list.ResourceBarrier(&[
            transition(&io_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&mem_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&res_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.ClearRenderTargetView(rtv, &clear, None);
        list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: size as f32, Height: size as f32, MinDepth: 0.0, MaxDepth: 1.0 }]);
        list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: size as i32, bottom: size as i32 }]);
        let _bound = if textures.is_empty() && samplers.is_empty() { bind_resources(dev, &list, &[], &[]).map(|_| Vec::new())? } else { bind_views(dev, &list, textures, samplers)? };
        list.SetGraphicsRootSignature(rs);
        list.SetGraphicsRootUnorderedAccessView(0, io_buf.GetGPUVirtualAddress());
        list.SetGraphicsRootUnorderedAccessView(1, res_buf.GetGPUVirtualAddress());
        list.SetGraphicsRootUnorderedAccessView(2, mem_buf.GetGPUVirtualAddress());
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        let vbv = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: upload.GetGPUVirtualAddress(), SizeInBytes: vb_bytes as u32, StrideInBytes: stride };
        list.IASetVertexBuffers(0, Some(&[vbv]));
        let _index_buf = if indices.is_empty() {
            None
        } else {
            let bytes = (indices.len() * 4) as u64;
            let b = buffer(dev, bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
            let mut p = std::ptr::null_mut();
            b.Map(0, None, Some(&mut p)).map_err(e)?;
            std::ptr::copy_nonoverlapping(indices.as_ptr(), p as *mut u32, indices.len());
            b.Unmap(0, None);
            list.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW { BufferLocation: b.GetGPUVirtualAddress(), SizeInBytes: bytes as u32, Format: DXGI_FORMAT_R32_UINT }));
            Some(b)
        };
        for (k, d) in draws.iter().enumerate() {
            list.SetGraphicsRootUnorderedAccessView(0, io_buf.GetGPUVirtualAddress() + (k * KERNEL_SGPRS * 4) as u64);
            let [left, top, right, bottom] = d.scissor;
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left, top, right, bottom }]);
            if indices.is_empty() {
                list.DrawInstanced((vertices.len() as u32 * 4) / stride, 1, 0, 0);
            } else {
                list.DrawIndexedInstanced(indices.len() as u32, 1, 0, 0, 0);
            }
        }
        list.ResourceBarrier(&[transition(&rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: transmute_copy(&readback),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: layout_fp },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: transmute_copy(&rt),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.Close().map_err(e)?;
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
        wait_for_submission(dev, &queue, &fence, 1, "draw")?;
        let mut p = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut p)).map_err(e)?;
        let pitch = layout_fp.Footprint.RowPitch as usize;
        let mut px = Vec::with_capacity((size * size) as usize);
        for y in 0..size as usize {
            for x in 0..size as usize {
                let q = (p as *const u8).add(y * pitch + x * 16) as *const f32;
                px.push([*q, *q.add(1), *q.add(2), *q.add(3)]);
            }
        }
        readback.Unmap(0, None);
        Ok(px)
    }
}

fn uav_barrier(r: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: unsafe { transmute_copy(r) } }) },
    }
}

/// One pipeline-state-stream subobject (aligned to a pointer, as in d3dx12.h).
#[repr(C, align(8))]
struct Sub<T> {
    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    v: T,
}

#[repr(C)]
struct MeshStream {
    rs: Sub<*mut std::ffi::c_void>,
    /// a mesh shader or a vertex shader
    front: Sub<D3D12_SHADER_BYTECODE>,
    ps: Sub<D3D12_SHADER_BYTECODE>,
    blend: Sub<D3D12_BLEND_DESC>,
    mask: Sub<u32>,
    rast: Sub<D3D12_RASTERIZER_DESC>,
    topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    depth: Sub<D3D12_DEPTH_STENCIL_DESC>,
    rtv: Sub<D3D12_RT_FORMAT_ARRAY>,
    samples: Sub<DXGI_SAMPLE_DESC>,
}

/// Mesh mode, both passes: `cs` = the translated NGG program (writes one record of
/// `record_dwords` per group into u1), `ms` = its pass-through mesh shader, `ps` = pixel
/// shader; `groups` thread groups, initial SGPRs `sgprs` (u0), flat memory `mem` (u2).
/// Returns the RGBA32F pixels of a `size`² target and the records.
#[allow(clippy::too_many_arguments)]
pub fn mesh_draw(
    cs: &[u8],
    ms: &[u8],
    ps: &[u8],
    groups: u32,
    record_dwords: usize,
    sgprs: &[u32],
    mem: &[u32],
    size: u32,
    clear: [f32; 4],
) -> Result<(Vec<[f32; 4]>, Vec<u32>), String> {
    mesh_draw_split(cs, ms, ps, groups, 1, record_dwords, sgprs, mem, size, clear)
}

/// How `records_draw` rasterises the records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordsPass {
    /// `emit::mesh_passthrough_for`, this many mesh groups per record
    Mesh { split: u32 },
    /// `emit::vertex_passthrough_for`, this many vertices per record
    Vertices { vertices: u32 },
}

/// `mesh_draw` with `split` mesh groups per record (`emit::passthrough_split`).
#[allow(clippy::too_many_arguments)]
pub fn mesh_draw_split(
    cs: &[u8],
    ms: &[u8],
    ps: &[u8],
    groups: u32,
    split: u32,
    record_dwords: usize,
    sgprs: &[u32],
    mem: &[u32],
    size: u32,
    clear: [f32; 4],
) -> Result<(Vec<[f32; 4]>, Vec<u32>), String> {
    records_draw(cs, ms, ps, RecordsPass::Mesh { split }, D3D12_CULL_MODE_NONE, groups, record_dwords, sgprs, mem, size, clear)
}

/// `mesh_draw` with the records drawn as `pass` says, by the mesh or vertex shader `front`.
#[allow(clippy::too_many_arguments)]
pub fn records_draw(
    cs: &[u8],
    front: &[u8],
    ps: &[u8],
    pass: RecordsPass,
    cull: D3D12_CULL_MODE,
    groups: u32,
    record_dwords: usize,
    sgprs: &[u32],
    mem: &[u32],
    size: u32,
    clear: [f32; 4],
) -> Result<(Vec<[f32; 4]>, Vec<u32>), String> {
    let mut g = lock_gpu()?;
    let gpu = g.as_mut().unwrap();
    unsafe {
        let dev = &gpu.dev;
        let cpso: ID3D12PipelineState = dev
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: transmute_copy(&gpu.rs),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as _, BytecodeLength: cs.len() },
                ..Default::default()
            })
            .map_err(|x| format!("CreateComputePipelineState: {x}"))?;
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let rast = D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: cull, DepthClipEnable: true.into(), ..Default::default() };
        let mut rtv_formats = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
        rtv_formats.RTFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
        let front_type = match pass {
            RecordsPass::Mesh { .. } => D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
            RecordsPass::Vertices { .. } => D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
        };
        let mut stream = MeshStream {
            rs: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, v: gpu.rs.as_raw() },
            front: Sub { ty: front_type, v: D3D12_SHADER_BYTECODE { pShaderBytecode: front.as_ptr() as _, BytecodeLength: front.len() } },
            ps: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, v: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() } },
            blend: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, v: blend },
            mask: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, v: u32::MAX },
            rast: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, v: rast },
            topology: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, v: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE },
            depth: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, v: D3D12_DEPTH_STENCIL_DESC::default() },
            rtv: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, v: rtv_formats },
            samples: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, v: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 } },
        };
        let dev2: ID3D12Device2 = dev.cast().map_err(e)?;
        let mpso: ID3D12PipelineState = dev2
            .CreatePipelineState(&D3D12_PIPELINE_STATE_STREAM_DESC {
                SizeInBytes: std::mem::size_of::<MeshStream>(),
                pPipelineStateSubobjectStream: &mut stream as *mut MeshStream as *mut std::ffi::c_void,
            })
            .map_err(|x| format!("CreatePipelineState ({pass:?}): {x}"))?;

        let tex = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: size as u64,
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let cv = D3D12_CLEAR_VALUE { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, Anonymous: D3D12_CLEAR_VALUE_0 { Color: clear } };
        let mut rt: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &tex,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            Some(&cv),
            &mut rt,
        )
        .map_err(e)?;
        let rt = rt.ok_or("render target")?;
        let heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .map_err(e)?;
        let rtv = heap.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(&rt, None, rtv);

        let mut io = sgprs.to_vec();
        io.resize(KERNEL_SGPRS, 0);
        let io_bytes = (io.len() * 4) as u64;
        let mem_len = mem.len().max(64);
        let mem_bytes = (mem_len * 4) as u64;
        let res_len = record_dwords * groups as usize;
        let res_bytes = (res_len * 4) as u64;
        let upload = buffer(dev, io_bytes + mem_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).map_err(e)?;
        std::ptr::copy_nonoverlapping(io.as_ptr(), p as *mut u32, io.len());
        let mut m = mem.to_vec();
        m.resize(mem_len, 0);
        std::ptr::copy_nonoverlapping(m.as_ptr(), (p as *mut u32).add(io.len()), m.len());
        upload.Unmap(0, None);
        let io_buf = buffer(dev, io_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let mem_buf = buffer(dev, mem_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let res_buf = buffer(dev, res_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        dev.GetCopyableFootprints(&tex, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total));
        let readback = buffer(dev, total + res_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &cpso).map_err(e)?;
        list.CopyBufferRegion(&io_buf, 0, &upload, 0, io_bytes);
        list.CopyBufferRegion(&mem_buf, 0, &upload, io_bytes, mem_bytes);
        list.ResourceBarrier(&[
            transition(&io_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&mem_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&res_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        // pass 1: the console program as a compute shader
        let _bound = bind_resources(dev, &list, &[], &[])?;
        list.SetComputeRootSignature(&gpu.rs);
        list.SetComputeRootUnorderedAccessView(0, io_buf.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(1, res_buf.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(2, mem_buf.GetGPUVirtualAddress());
        list.Dispatch(groups, 1, 1);
        list.ResourceBarrier(&[uav_barrier(&res_buf)]);
        // pass 2: rasterise the records
        list.SetPipelineState(&mpso);
        list.SetGraphicsRootSignature(&gpu.rs);
        list.SetGraphicsRootUnorderedAccessView(0, io_buf.GetGPUVirtualAddress());
        list.SetGraphicsRootUnorderedAccessView(1, res_buf.GetGPUVirtualAddress());
        list.SetGraphicsRootUnorderedAccessView(2, mem_buf.GetGPUVirtualAddress());
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.ClearRenderTargetView(rtv, &clear, None);
        list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: size as f32, Height: size as f32, MinDepth: 0.0, MaxDepth: 1.0 }]);
        list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: size as i32, bottom: size as i32 }]);
        match pass {
            RecordsPass::Mesh { split } => {
                let list6: ID3D12GraphicsCommandList6 = list.cast().map_err(e)?;
                list6.DispatchMesh(groups * split, 1, 1);
            }
            RecordsPass::Vertices { vertices } => {
                list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.DrawInstanced(vertices, groups, 0, 0);
            }
        }
        list.ResourceBarrier(&[
            transition(&rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&res_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
        ]);
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: transmute_copy(&readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: transmute_copy(&rt), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.CopyBufferRegion(&readback, total, &res_buf, 0, res_bytes);
        list.Close().map_err(e)?;
        gpu.queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
        gpu.value += 1;
        wait_for_submission(dev, &gpu.queue, &gpu.fence, gpu.value, "mesh draw")?;
        let mut q = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut q)).map_err(e)?;
        let pitch = fp.Footprint.RowPitch as usize;
        let mut px = Vec::with_capacity((size * size) as usize);
        for y in 0..size as usize {
            for x in 0..size as usize {
                let c = (q as *const u8).add(y * pitch + x * 16) as *const f32;
                px.push([*c, *c.add(1), *c.add(2), *c.add(3)]);
            }
        }
        let recs = std::slice::from_raw_parts((q as *const u8).add(total as usize) as *const u32, res_len).to_vec();
        readback.Unmap(0, None);
        Ok((px, recs))
    }
}

/// Direct 1-pass mesh draw (`Entry::DirectMesh`): dispatches `ms` + `ps` directly without a compute
/// producer pass or record buffer, populating PS user SGPRs (`io[0..34]`) and MS user SGPRs
/// (`io[IO_DIRECT_MS_USER_BASE..IO_DIRECT_MS_USER_BASE + IO_DIRECT_MS_USER_WORDS]`) identically
/// from `sgprs`.
#[allow(clippy::too_many_arguments)]
pub fn direct_mesh_draw(
    ms: &[u8],
    ps: &[u8],
    groups: u32,
    sgprs: &[u32],
    mem: &[u32],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    direct_mesh_draw_split_sgprs(ms, ps, groups, sgprs, sgprs, mem, size, clear)
}

/// Like [`direct_mesh_draw`], with independent MS and PS initial user SGPR slices to verify
/// dual `io` bank isolation (`0..34` for PS, `40..74` for MS).
#[allow(clippy::too_many_arguments)]
pub fn direct_mesh_draw_split_sgprs(
    ms: &[u8],
    ps: &[u8],
    groups: u32,
    ms_sgprs: &[u32],
    ps_sgprs: &[u32],
    mem: &[u32],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    direct_mesh_draw_grid(ms, ps, [groups, 1, 1], false, ms_sgprs, ps_sgprs, mem, size, clear)
}

/// Like [`direct_mesh_draw_split_sgprs`], with 3D `[x, y, z]` dispatch grid dimensions and optional
/// `IO_DIRECT_MS_DIM_X/XY` population so 3D `DispatchMesh` group linearization can be verified on GPU.
#[allow(clippy::too_many_arguments)]
pub fn direct_mesh_draw_grid(
    ms: &[u8],
    ps: &[u8],
    grid: [u32; 3],
    write_dim_strides: bool,
    ms_sgprs: &[u32],
    ps_sgprs: &[u32],
    mem: &[u32],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    direct_mesh_draw_grid_opts(ms, ps, grid, write_dim_strides, false, ms_sgprs, ps_sgprs, mem, size, clear)
}

/// Like [`direct_mesh_draw_grid`], optionally binding `ResourceDescriptorHeap[MEM_HEAP_BASE..]`
/// (`UCL_HEAP_WINDOWS=1`) so heap-window DirectMesh shaders can be verified on GPU.
#[allow(clippy::too_many_arguments)]
pub fn direct_mesh_draw_grid_opts(
    ms: &[u8],
    ps: &[u8],
    grid: [u32; 3],
    write_dim_strides: bool,
    heap_windows: bool,
    ms_sgprs: &[u32],
    ps_sgprs: &[u32],
    mem: &[u32],
    size: u32,
    clear: [f32; 4],
) -> Result<Vec<[f32; 4]>, String> {
    let mut g = lock_gpu()?;
    let gpu = g.as_mut().unwrap();
    if !gpu.mesh {
        return Err("no mesh shaders".into());
    }
    unsafe {
        let dev = &gpu.dev;
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let rast = D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        };
        let mut rtv_formats = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
        rtv_formats.RTFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
        let mut stream = MeshStream {
            rs: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, v: gpu.rs.as_raw() },
            front: Sub {
                ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
                v: D3D12_SHADER_BYTECODE { pShaderBytecode: ms.as_ptr() as _, BytecodeLength: ms.len() },
            },
            ps: Sub {
                ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                v: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() },
            },
            blend: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, v: blend },
            mask: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, v: u32::MAX },
            rast: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, v: rast },
            topology: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, v: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE },
            depth: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, v: D3D12_DEPTH_STENCIL_DESC::default() },
            rtv: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, v: rtv_formats },
            samples: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, v: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 } },
        };
        let dev2: ID3D12Device2 = dev.cast().map_err(e)?;
        let mpso: ID3D12PipelineState = dev2
            .CreatePipelineState(&D3D12_PIPELINE_STATE_STREAM_DESC {
                SizeInBytes: std::mem::size_of::<MeshStream>(),
                pPipelineStateSubobjectStream: &mut stream as *mut MeshStream as *mut std::ffi::c_void,
            })
            .map_err(|x| format!("CreatePipelineState (DirectMesh): {x}"))?;

        let tex = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: size as u64,
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let cv = D3D12_CLEAR_VALUE { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, Anonymous: D3D12_CLEAR_VALUE_0 { Color: clear } };
        let mut rt: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &tex,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            Some(&cv),
            &mut rt,
        )
        .map_err(e)?;
        let rt = rt.ok_or("render target")?;
        let heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .map_err(e)?;
        let rtv = heap.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(&rt, None, rtv);

        let mut io = vec![0u32; KERNEL_SGPRS];
        let ps_n = ps_sgprs.len().min(super::IO_DIRECT_MS_USER_WORDS);
        io[..ps_n].copy_from_slice(&ps_sgprs[..ps_n]);
        let ms_n = ms_sgprs.len().min(super::IO_DIRECT_MS_USER_WORDS);
        io[super::IO_DIRECT_MS_USER_BASE..super::IO_DIRECT_MS_USER_BASE + ms_n].copy_from_slice(&ms_sgprs[..ms_n]);
        if write_dim_strides {
            io[super::IO_DIRECT_MS_DIM_X] = grid[0];
            io[super::IO_DIRECT_MS_DIM_XY] = grid[0].saturating_mul(grid[1]);
        }
        let io_bytes = (io.len() * 4) as u64;
        let mem_len = mem.len().max(64);
        let mem_bytes = (mem_len * 4) as u64;
        let upload = buffer(dev, io_bytes + mem_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).map_err(e)?;
        std::ptr::copy_nonoverlapping(io.as_ptr(), p as *mut u32, io.len());
        let mut m = mem.to_vec();
        m.resize(mem_len, 0);
        std::ptr::copy_nonoverlapping(m.as_ptr(), (p as *mut u32).add(io.len()), m.len());
        upload.Unmap(0, None);
        let io_buf = buffer(dev, io_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let mem_buf = buffer(dev, mem_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let res_buf = buffer(dev, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        dev.GetCopyableFootprints(&tex, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total));
        let readback = buffer(dev, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &mpso).map_err(e)?;
        list.CopyBufferRegion(&io_buf, 0, &upload, 0, io_bytes);
        list.CopyBufferRegion(&mem_buf, 0, &upload, io_bytes, mem_bytes);
        list.ResourceBarrier(&[
            transition(&io_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&mem_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&res_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        let _bound = bind_resources(dev, &list, &[], &[])?;
        let _heap_win = if heap_windows {
            let win_count = crate::gpu::uma::MAX_HEAP_WINDOWS;
            let dh: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: (super::MEM_HEAP_BASE + win_count as u32).max(super::PART_MASK + 1),
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(e)?;
            let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            for k in 0..win_count {
                let mut h = dh.GetCPUDescriptorHandleForHeapStart();
                h.ptr += (super::MEM_HEAP_BASE as usize + k) * inc;
                dev.CreateUnorderedAccessView(&mem_buf, None::<&ID3D12Resource>, Some(&raw_window_uav(mem_bytes)), h);
            }
            for idx in [super::MEM_NULL_LOAD, super::MEM_NULL_STORE] {
                let mut h = dh.GetCPUDescriptorHandleForHeapStart();
                h.ptr += idx as usize * inc;
                dev.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&raw_window_uav(4)), h);
            }
            let mask = part_mask_view(dev, &dh, inc)?;
            list.SetDescriptorHeaps(&[Some(dh.clone()), Some(_bound._heaps[1].clone())]);
            Some((dh, mask))
        } else {
            None
        };
        list.SetGraphicsRootSignature(&gpu.rs);
        list.SetGraphicsRootUnorderedAccessView(0, io_buf.GetGPUVirtualAddress());
        list.SetGraphicsRootUnorderedAccessView(1, res_buf.GetGPUVirtualAddress());
        list.SetGraphicsRootUnorderedAccessView(2, mem_buf.GetGPUVirtualAddress());
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.ClearRenderTargetView(rtv, &clear, None);
        list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: size as f32, Height: size as f32, MinDepth: 0.0, MaxDepth: 1.0 }]);
        list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: size as i32, bottom: size as i32 }]);
        let list6: ID3D12GraphicsCommandList6 = list.cast().map_err(e)?;
        list6.DispatchMesh(grid[0], grid[1], grid[2]);
        list.ResourceBarrier(&[transition(&rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: transmute_copy(&readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: transmute_copy(&rt), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.Close().map_err(e)?;
        gpu.queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
        gpu.value += 1;
        wait_for_submission(dev, &gpu.queue, &gpu.fence, gpu.value, "direct mesh draw")?;
        let mut q = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut q)).map_err(e)?;
        let pitch = fp.Footprint.RowPitch as usize;
        let mut px = Vec::with_capacity((size * size) as usize);
        for y in 0..size as usize {
            for x in 0..size as usize {
                let c = (q as *const u8).add(y * pitch + x * 16) as *const f32;
                px.push([*c, *c.add(1), *c.add(2), *c.add(3)]);
            }
        }
        readback.Unmap(0, None);
        Ok(px)
    }
}

/// Process memory regions for `run_in_region` (see `gpu::uma`): the memory windows.
struct Arena {
    pub windows: Vec<(*mut u8, usize)>,
}

unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}


/// `run` with a unified memory region as `mem` (u2): the GPU works on the process memory
/// itself, no copies.
pub fn run_in_arena(dxil: &[u8], state: &KernelState, arena: &crate::gpu::uma::Uma) -> Result<KernelResult, String> {
    let arena = Arena { windows: (0..arena.windows()).map(|k| (arena.window(k).0 as *mut u8, arena.window(k).1)).collect() };
    let r = run_in_region(dxil, state, &arena);
    std::mem::forget(arena); // owned by the Uma
    r
}

fn run_in_region(dxil: &[u8], state: &KernelState, arena: &Arena) -> Result<KernelResult, String> {
    let mut g = lock_gpu()?;
    let gpu = g.as_mut().unwrap();
    let mut io: Vec<u32> = state.sgpr.clone();
    io.resize(KERNEL_SGPRS, 0);
    io[KERNEL_SCC_SLOT] = state.scc;
    if let Some(&(base, _)) = arena.windows.first() {
        io[super::IO_UMA_BASE_HI] = ((base as usize) >> 32) as u32;
    }
    for lane in 0..KERNEL_LANES {
        let mut regs = state.vgpr.get(lane).cloned().unwrap_or_default();
        regs.resize(KERNEL_VGPRS, 0);
        io.extend_from_slice(&regs);
    }
    unsafe {
        let dev = &gpu.dev;
        let dev3: ID3D12Device3 = dev.cast().map_err(e)?;
        let mut bufs: Vec<ID3D12Resource> = Vec::new();
        // a D3D12 without heaps over process memory (D3DMetal: E_NOTIMPL): each window is a
        // buffer in video memory, filled from the window before the dispatch and copied back
        // after it -- (upload, readback) per window
        let mut copies: Vec<(ID3D12Resource, ID3D12Resource)> = Vec::new();
        for &(base, size) in &arena.windows {
            let heap: ID3D12Heap = match dev3.OpenExistingHeapFromAddress(base as *const std::ffi::c_void) {
                Ok(h) => h,
                Err(x) if x.code() == windows::Win32::Foundation::E_NOTIMPL => {
                    let up = buffer(dev, size as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
                    let mut p = std::ptr::null_mut();
                    up.Map(0, None, Some(&mut p)).map_err(e)?;
                    std::ptr::copy_nonoverlapping(base, p as *mut u8, size);
                    up.Unmap(0, None);
                    bufs.push(buffer(dev, size as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?);
                    copies.push((up, buffer(dev, size as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?));
                    continue;
                }
                Err(x) => return Err(format!("OpenExistingHeapFromAddress: {x}")),
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
                ..Default::default()
            };
            let mut mem_buf: Option<ID3D12Resource> = None;
            dev.CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut mem_buf).map_err(|x| format!("CreatePlacedResource: {x}"))?;
            bufs.push(mem_buf.ok_or("arena")?);
        }
        let mem_buf = bufs[0].clone();
        let pso: ID3D12PipelineState = dev
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: transmute_copy(&gpu.rs),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
                ..Default::default()
            })
            .map_err(|x| format!("CreateComputePipelineState: {x}"))?;
        let io_bytes = (io.len() * 4) as u64;
        let res_bytes = (KERNEL_RES_DWORDS * 4) as u64;
        let upload = buffer(dev, io_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
        let io_buf = buffer(dev, io_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let res_buf = buffer(dev, res_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let readback = buffer(dev, res_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).map_err(e)?;
        std::ptr::copy_nonoverlapping(io.as_ptr(), p as *mut u32, io.len());
        upload.Unmap(0, None);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &pso).map_err(e)?;
        list.CopyBufferRegion(&io_buf, 0, &upload, 0, io_bytes);
        // (a buffer in COMMON takes the copy as it is)
        for (b, (up, _)) in bufs.iter().zip(&copies) {
            list.CopyBufferRegion(b, 0, up, 0, b.GetDesc().Width);
        }
        let filled = if copies.is_empty() { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_COPY_DEST };
        list.ResourceBarrier(&[
            transition(&io_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&res_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&mem_buf, filled, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        for b in &bufs[1..] {
            list.ResourceBarrier(&[transition(b, filled, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
        // the windows as raw UAVs at MEM_HEAP_BASE.. of a shader-visible heap
        // (`Options::heap_windows`; programs with the root-UAV switch ignore it)
        let win_count = arena.windows.len().clamp(crate::gpu::uma::MAX_WINDOWS, crate::gpu::uma::MAX_HEAP_WINDOWS);
        let dh: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: (super::MEM_HEAP_BASE + win_count as u32).max(super::PART_MASK + 1),
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(e)?;
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        for k in 0..win_count {
            let (b, size) = bufs.get(k).map_or((&mem_buf, arena.windows[0].1), |b| (b, arena.windows[k].1));
            let mut h = dh.GetCPUDescriptorHandleForHeapStart();
            h.ptr += (super::MEM_HEAP_BASE as usize + k) * inc;
            dev.CreateUnorderedAccessView(b, None::<&ID3D12Resource>, Some(&raw_window_uav(size as u64)), h);
        }
        for idx in [super::MEM_NULL_LOAD, super::MEM_NULL_STORE] {
            let mut h = dh.GetCPUDescriptorHandleForHeapStart();
            h.ptr += idx as usize * inc;
            dev.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&raw_window_uav(4)), h);
        }
        let _mask = part_mask_view(dev, &dh, inc)?;
        list.SetDescriptorHeaps(&[Some(dh.clone())]);
        list.SetComputeRootSignature(&gpu.rs);
        list.SetComputeRootUnorderedAccessView(0, io_buf.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(1, res_buf.GetGPUVirtualAddress());
        for k in 0..4 {
            list.SetComputeRootUnorderedAccessView(2 + k as u32, bufs.get(k).unwrap_or(&mem_buf).GetGPUVirtualAddress());
        }
        list.Dispatch(1, 1, 1);
        let after = if copies.is_empty() { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_COPY_SOURCE };
        list.ResourceBarrier(&[
            transition(&res_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&mem_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, after),
        ]);
        for b in &bufs[1..] {
            list.ResourceBarrier(&[transition(b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, after)]);
        }
        list.CopyBufferRegion(&readback, 0, &res_buf, 0, res_bytes);
        for (b, (_, back)) in bufs.iter().zip(&copies) {
            list.CopyBufferRegion(back, 0, b, 0, b.GetDesc().Width);
        }
        list.Close().map_err(e)?;
        gpu.queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
        gpu.value += 1;
        wait_for_submission(dev, &gpu.queue, &gpu.fence, gpu.value, "arena dispatch")?;
        for (&(base, size), (_, back)) in arena.windows.iter().zip(&copies) {
            let mut q = std::ptr::null_mut();
            back.Map(0, None, Some(&mut q)).map_err(e)?;
            std::ptr::copy_nonoverlapping(q as *const u8, base, size);
            back.Unmap(0, None);
        }
        let mut q = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut q)).map_err(e)?;
        let raw = std::slice::from_raw_parts(q as *const u32, KERNEL_RES_DWORDS).to_vec();
        readback.Unmap(0, None);
        let vgpr = (0..KERNEL_LANES).map(|l| raw[KERNEL_SGPRS + l * KERNEL_VGPRS..KERNEL_SGPRS + (l + 1) * KERNEL_VGPRS].to_vec()).collect();
        split_halves_agree(&raw)?;
        Ok(KernelResult { sgpr: raw[..KERNEL_SGPRS].to_vec(), vgpr, scc: raw[KERNEL_SCC_SLOT], raw, mem: Vec::new(), textures: Vec::new() })
    }
}

/// A raw UAV of a memory window of `bytes` (`Options::heap_windows`): at most 4 GiB − 32 bytes.
/// An older D3D12 runtime (the one in Windows 11 23H2, D3D12Core 10.0.22621) refuses a raw view
/// that ends above that from the start of its resource and removes the device; newer ones take
/// 2^30 − 1 dwords (measured by CharlyRien on PR #680). The sparse windows hand out their last
/// 64 KiB tile – a view of 4 GiB − 64 KiB left it unreachable (zeros, dropped stores); this one
/// misses only the window's last 32 bytes
/// (`heap_window_tests::gpu_raw_window_view_reaches_its_top`).
pub fn raw_window_uav(bytes: u64) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let bytes = bytes.min((1u64 << 32) - 32);
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (bytes / 4) as u32, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW },
        },
    }
}

/// Create a committed resource from a description (validation of decoded descriptors).
pub fn try_create_texture(desc: &D3D12_RESOURCE_DESC) -> Result<(), String> {
    let mut g = lock_gpu()?;
    let gpu = g.as_mut().unwrap();
    let mut r: Option<ID3D12Resource> = None;
    unsafe {
        gpu.dev
            .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)
            .map_err(|x| format!("CreateCommittedResource: {x}"))
    }
}

/// A compute shader with the console dispatch ABI (`Mode::Compute`): `groups` thread groups,
/// u0 = user SGPRs, u2 = flat memory. Returns the memory afterwards.
pub fn dispatch(dxil: &[u8], groups: [u32; 3], sgprs: &[u32], mem: &[u32]) -> Result<Vec<u32>, String> {
    dispatch_remapped(dxil, groups, None, sgprs, mem)
}

/// Like [`dispatch`], binding `textures` in the shader-visible CBV/SRV/UAV heap (SRV at `2*i`,
/// UAV at `2*i + 1` when `t.uav` is true; for single-window compute shaders).
#[cfg(test)]
pub(crate) fn dispatch_with_textures(
    dxil: &[u8],
    groups: [u32; 3],
    sgprs: &[u32],
    mem: &[u32],
    textures: &[TestTexture],
) -> Result<Vec<u32>, String> {
    let mut g = lock_gpu()?;
    let gpu = g.as_mut().unwrap();
    let pso: ID3D12PipelineState = unsafe {
        gpu.dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: transmute_copy(&gpu.rs),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
            ..Default::default()
        })
    }
    .map_err(|x| format!("CreateComputePipelineState: {x}"))?;
    dispatch_with_views(&gpu.dev, &gpu.queue, &gpu.fence, &mut gpu.value, &pso, &gpu.rs, groups, sgprs, mem, 1, false, None, textures, #[cfg(all(test, feature = "t-recomp"))] None).map(|(m, _)| m)
}

pub fn dispatch_remapped(dxil: &[u8], mut groups: [u32; 3], remap: Option<(u32, u32)>, sgprs: &[u32], mem: &[u32]) -> Result<Vec<u32>, String> {
    if let Some((ratio, dim)) = remap {
        let count = groups.get_mut(dim as usize).ok_or("invalid remap dimension")?;
        *count = count.checked_mul(ratio).ok_or("remapped dispatch overflows")?;
    }
    let mut g = lock_gpu()?;
    let gpu = g.as_mut().unwrap();
    let pso: ID3D12PipelineState = unsafe {
        gpu.dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: transmute_copy(&gpu.rs),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
            ..Default::default()
        })
    }
    .map_err(|x| format!("CreateComputePipelineState: {x}"))?;
    dispatch_with(&gpu.dev, &gpu.queue, &gpu.fence, &mut gpu.value, &pso, &gpu.rs, groups, sgprs, mem, 1, false, None).map(|(m, _)| m)
}

/// One true ExecuteIndirect on the ordinary Whole ABI, or the real slicer + tail + pieces.
/// The test explicitly builds all PSOs. No cache selection, PSO workers or guest data.
#[cfg(all(test, feature = "t-recomp"))]
pub(crate) fn checked_whole_ei(
    dxil: &[u8], groups: [u32; 3], mem: &[u32],
    split: Option<(&crate::gpu::dxil::kernel::DispatchChain, u64, u32)>,
) -> Result<Vec<u32>, String> {
    let mut guard = lock_gpu()?;
    let gpu = guard.as_mut().unwrap();
    let rs = if split.is_some() {
        super::pso::dispatch_chain_root_signature(&gpu.dev, &[])?
    } else {
        super::pso::abi_root_signature_with(&gpu.dev, true, &[])?
    };
    let build = |code: &[u8]| unsafe {
        gpu.dev.CreateComputePipelineState::<ID3D12PipelineState>(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: transmute_copy(&rs),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        }).map_err(e)
    };
    let whole = build(dxil)?;
    let mut pieces = Vec::new();
    let chain = if let Some((c, most, rounds)) = split {
        if c.pieces.len() < 2 || most == 0 || rounds == 0 || c.dwords_per_group == 0 {
            return Err("invalid synthetic split layout".into());
        }
        for piece in &c.pieces { pieces.push(build(piece)?); }
        Some((pieces.as_slice(), c.dwords_per_group, most, Some(rounds)))
    } else {
        None
    };
    dispatch_with_views(&gpu.dev, &gpu.queue, &gpu.fence, &mut gpu.value, &whole, &rs,
                        groups, &[], mem, 1, false, chain, &[], Some(&whole)).map(|(m, _)| m)
}


#[cfg(test)]
pub(crate) fn dispatch_split(
    chain: &crate::gpu::dxil::kernel::DispatchChain, groups: [u32; 3], mem: &[u32],
) -> Result<Vec<u32>, String> {
    dispatch_split_by(chain, groups, mem, u64::MAX)
}

/// `dispatch_split`, at most `most` groups at once (`pso::dispatch_slabs`).
#[cfg(test)]
pub(crate) fn dispatch_split_by(
    chain: &crate::gpu::dxil::kernel::DispatchChain, groups: [u32; 3], mem: &[u32], most: u64,
) -> Result<Vec<u32>, String> {
    dispatch_split_samples(chain, groups, &[], mem, most, 1, false).map(|(m, _)| m)
}

/// `dispatch_split_by` as an indirect dispatch (`dispatch_chain::execute_indirect`): the groups
/// in an argument buffer, the slicer's rounds (one for each slab) run by the same pieces.
#[cfg(test)]
pub(crate) fn dispatch_split_indirect_by(
    chain: &crate::gpu::dxil::kernel::DispatchChain, groups: [u32; 3], mem: &[u32], most: u64,
) -> Result<Vec<u32>, String> {
    dispatch_split_forms(chain, groups, &[], mem, most, 1, false, Some(0)).map(|(m, _)| m)
}

/// `dispatch_split_indirect_by` with an explicit slicer `rounds` count, allowing tests to exercise
/// trailing inactive rounds (`rounds > used`), `zero_grid` inputs, and `partial` overflow rounds.
#[cfg(test)]
pub(crate) fn dispatch_split_indirect_with_rounds(
    chain: &crate::gpu::dxil::kernel::DispatchChain, groups: [u32; 3], mem: &[u32], most: u64, rounds: u32,
) -> Result<Vec<u32>, String> {
    dispatch_split_forms(chain, groups, &[], mem, most, 1, false, Some(rounds)).map(|(m, _)| m)
}

#[cfg(test)]
pub(crate) fn dispatch_split_samples(
    chain: &crate::gpu::dxil::kernel::DispatchChain, groups: [u32; 3], sgprs: &[u32], mem: &[u32],
    most: u64, reps: usize, timed: bool,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    dispatch_split_forms(chain, groups, sgprs, mem, most, reps, timed, None)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn dispatch_split_forms(
    chain: &crate::gpu::dxil::kernel::DispatchChain, groups: [u32; 3], sgprs: &[u32], mem: &[u32],
    most: u64, reps: usize, timed: bool, indirect_rounds: Option<u32>,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    let mut g = lock_gpu()?;
    let gpu = g.as_mut().unwrap();
    let rs = super::pso::dispatch_chain_root_signature(&gpu.dev, &[])?;
    let pieces: Vec<ID3D12PipelineState> = chain.pieces.iter().map(|dxil| unsafe {
        gpu.dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: transmute_copy(&rs),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
            ..Default::default()
        }).map_err(e)
    }).collect::<Result<_,_>>()?;
    dispatch_with(&gpu.dev, &gpu.queue, &gpu.fence, &mut gpu.value, &pieces[0], &rs, groups, sgprs, mem, reps, timed,
                  Some((&pieces, chain.dwords_per_group, most, indirect_rounds)))
}

/// `dispatch` run `reps` times in one command list (a UAV barrier between them, memory not
/// reset), each between two GPU timestamps: GPU milliseconds per dispatch – no pipeline,
/// buffer, upload, submission or CPU wait time in them. For benchmarks.
pub fn dispatch_timed(dxil: &[u8], groups: [u32; 3], sgprs: &[u32], mem: &[u32], reps: usize) -> Result<Vec<f64>, String> {
    let mut g = lock_gpu()?;
    let gpu = g.as_mut().unwrap();
    let pso: ID3D12PipelineState = unsafe {
        gpu.dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: transmute_copy(&gpu.rs),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
            ..Default::default()
        })
    }
    .map_err(|x| format!("CreateComputePipelineState: {x}"))?;
    dispatch_with(&gpu.dev, &gpu.queue, &gpu.fence, &mut gpu.value, &pso, &gpu.rs, groups, sgprs, mem, reps.max(1), true, None).map(|(_, t)| t)
}

#[cfg(test)]
pub(crate) fn profile_buffer_forms(
    whole: &[u8], chains: [&crate::gpu::dxil::kernel::DispatchChain; 2], groups: [u32; 3],
    sgprs: &[u32], mem: &[u32], expected: &[u32], budget: u64,
) -> Result<(), String> {
    let mut g = lock_gpu()?;
    let gpu = g.as_mut().unwrap();
    let rs = super::pso::dispatch_chain_root_signature(&gpu.dev, &[])?;
    let blob = std::env::var_os("UCL_SAMPLE_REPLAY_WHOLE_PSO").map(std::fs::read).transpose().map_err(|err| err.to_string())?;
    let build = |code: &[u8], signature: &ID3D12RootSignature, cache: Option<&[u8]>| unsafe {
        gpu.dev.CreateComputePipelineState::<ID3D12PipelineState>(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: transmute_copy(signature),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            CachedPSO: cache.map(|bytes| D3D12_CACHED_PIPELINE_STATE {
                pCachedBlob: bytes.as_ptr().cast(), CachedBlobSizeInBytes: bytes.len(),
            }).unwrap_or_default(),
            ..Default::default()
        }).map_err(e)
    };
    let base = build(whole, &gpu.rs, blob.as_deref())?;
    let alternative = std::env::var_os("UCL_SAMPLE_ALTERNATE_WHOLE").map(|path| {
        let dxil = std::fs::read(path).map_err(|err| err.to_string())?;
        build(&dxil, &gpu.rs, None)
    }).transpose()?;
    let count = if alternative.is_some() { 1 } else { 2 };
    let pieces: Vec<Vec<_>> = chains[..count].iter().map(|c| c.pieces.iter().map(|p| build(p, &rs, None)).collect::<Result<_,_>>()).collect::<Result<_,_>>()?;
    let mut samples = [Vec::new(), Vec::new(), Vec::new()];
    for round in 0..12 {
        for pass in 0..3 {
            let variant = (round / 2 + if round % 2 == 0 { pass } else { 2 - pass }) % 3;
            let whole = match variant { 0 => Some(&base), 2 => alternative.as_ref(), _ => None };
            let (pso, signature, chain) = if let Some(pso) = whole { (pso, &gpu.rs, None) } else {
                let i = variant - 1;
                let words = chains[i].dwords_per_group;
                let most = (budget / (u64::from(words) * 4)).max(1);
                (&pieces[i][0], &rs, Some((pieces[i].as_slice(), words, most, None)))
            };
            let (out, times) = dispatch_with(&gpu.dev, &gpu.queue, &gpu.fence, &mut gpu.value, pso, signature,
                groups, sgprs, mem, 12, true, chain)?;
            if out != expected { return Err(format!("replay readback differs for form {variant}")); }
            if round >= 3 { samples[variant].extend_from_slice(&times[2..]); }
        }
    }
    for (i, row) in samples.iter_mut().enumerate() {
        row.sort_by(f64::total_cmp);
        let mid = row.len() / 2;
        println!("FORM_TIME form={i} groups={groups:?} budget={budget} n={} median_us={:.3} p90_us={:.3}",
            row.len(), 500.0 * (row[mid-1]+row[mid]), row[row.len()*9/10]*1000.0);
    }
    Ok(())
}

/// Dispatch with an existing compute pipeline on `dev` (its own queue), e.g. one the D3D12.X
/// backend built from a console shader: root signature `rs` with the UCL shader ABI, u0 =
/// `sgprs`, u2 = `mem`. Returns the memory afterwards.
pub fn dispatch_on(dev: &ID3D12Device, pso: &ID3D12PipelineState, rs: &ID3D12RootSignature, groups: [u32; 3], sgprs: &[u32], mem: &[u32]) -> Result<Vec<u32>, String> {
    unsafe {
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).map_err(e)?;
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
        dispatch_with(dev, &queue, &fence, &mut 0, pso, rs, groups, sgprs, mem, 1, false, None).map(|(m, _)| m)
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_with(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: &mut u64,
    pso: &ID3D12PipelineState,
    rs: &ID3D12RootSignature,
    groups: [u32; 3],
    sgprs: &[u32],
    mem: &[u32],
    reps: usize,
    timed: bool,
    // (pieces, scratch words per group, groups at once, indirect rounds: Some(0)=auto, Some(r)=explicit)
    chain: Option<(&[ID3D12PipelineState], u32, u64, Option<u32>)>,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    dispatch_with_views(dev, queue, fence, value, pso, rs, groups, sgprs, mem, reps, timed, chain, &[], #[cfg(all(test, feature = "t-recomp"))] None)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_with_views(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: &mut u64,
    pso: &ID3D12PipelineState,
    rs: &ID3D12RootSignature,
    groups: [u32; 3],
    sgprs: &[u32],
    mem: &[u32],
    reps: usize,
    timed: bool,
    // (pieces, scratch words per group, groups at once, indirect rounds: Some(0)=auto, Some(r)=explicit)
    chain: Option<(&[ID3D12PipelineState], u32, u64, Option<u32>)>,
    textures: &[TestTexture],
    #[cfg(all(test, feature = "t-recomp"))] check_ei: Option<&ID3D12PipelineState>,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    let mut io = sgprs.to_vec();
    io.resize(KERNEL_SGPRS, 0);
    let mem_len = mem.len().max(64);
    unsafe {
        let (io_bytes, mem_bytes) = ((io.len() * 4) as u64, (mem_len * 4) as u64);
        let upload = buffer(dev, io_bytes + mem_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).map_err(e)?;
        std::ptr::copy_nonoverlapping(io.as_ptr(), p as *mut u32, io.len());
        let mut m = mem.to_vec();
        m.resize(mem_len, 0);
        std::ptr::copy_nonoverlapping(m.as_ptr(), (p as *mut u32).add(io.len()), m.len());
        upload.Unmap(0, None);
        let io_buf = buffer(dev, io_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let mem_buf = buffer(dev, mem_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let res_buf = buffer(dev, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?;
        let readback = buffer(dev, mem_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, pso).map_err(e)?;
        list.CopyBufferRegion(&io_buf, 0, &upload, 0, io_bytes);
        list.CopyBufferRegion(&mem_buf, 0, &upload, io_bytes, mem_bytes);
        list.ResourceBarrier(&[
            transition(&io_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&mem_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&res_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        let bound = bind_resources(dev, &list, textures, &[])?;
        let _window_heap: Option<(ID3D12DescriptorHeap, ID3D12Resource)> = if textures.is_empty() {
            // A PSO built by the backend's hook uses the runtime's window count: with heap windows
            // (`Options::heap_windows`) its accesses go to ResourceDescriptorHeap[MEM_HEAP_BASE + w],
            // so every window slot is a raw view of `mem` (no textures here to share the heap with).
            let win_count = crate::gpu::uma::MAX_HEAP_WINDOWS;
            let dh: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: (super::MEM_HEAP_BASE + win_count as u32).max(super::PART_MASK + 1),
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(e)?;
            let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            for k in 0..win_count {
                let mut h = dh.GetCPUDescriptorHandleForHeapStart();
                h.ptr += (super::MEM_HEAP_BASE as usize + k) * inc;
                dev.CreateUnorderedAccessView(&mem_buf, None::<&ID3D12Resource>, Some(&raw_window_uav(mem_bytes)), h);
            }
            for idx in [super::MEM_NULL_LOAD, super::MEM_NULL_STORE] {
                let mut h = dh.GetCPUDescriptorHandleForHeapStart();
                h.ptr += idx as usize * inc;
                dev.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&raw_window_uav(4)), h);
            }
            let mask = part_mask_view(dev, &dh, inc)?;
            list.SetDescriptorHeaps(&[Some(dh.clone()), Some(bound._heaps[1].clone())]);
            Some((dh, mask))
        } else {
            None
        };
        let bind_root = || {
            list.SetComputeRootSignature(rs);
            list.SetComputeRootUnorderedAccessView(0, io_buf.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, res_buf.GetGPUVirtualAddress());
            // every window (u2..u5) is `mem`, as in the heap above
            for k in 2..6 {
                list.SetComputeRootUnorderedAccessView(k, mem_buf.GetGPUVirtualAddress());
            }
        };
        bind_root();
        // an indirect chain: the groups in an argument buffer, the slicer's commands (a round for
        // each slab, or an explicit `rounds` count) and the pieces' command signature
        #[cfg(all(test, feature = "t-recomp"))]
        let checked = if let Some(whole) = check_ei {
            if reps != 1 || timed { return Err("invalid checked EI pass".into()); }
            let sig = super::pso::dispatch_command_signature(dev)?;
            // A 12-byte record ending exactly at the end of the buffer. Offset
            // zero would fetch a null X dimension and fail the nonzero cases.
            let args = buffer(dev, 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
            let mut a = std::ptr::null_mut();
            args.Map(0, None, Some(&mut a)).map_err(e)?;
            let data = [0u32,groups[0],groups[1],groups[2]];
            std::ptr::copy_nonoverlapping(data.as_ptr(),a.cast::<u32>(),4);
            args.Unmap(0,None);
            Some((whole,sig,args))
        } else { None };
        let indirect = match chain {
            Some((_, _, most, Some(explicit_rounds))) => {
                let rounds = if explicit_rounds == 0 {
                    super::pso::dispatch_slabs(groups, most).len() as u32
                } else {
                    explicit_rounds
                };
                let args = buffer(dev, 12, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
                let mut a = std::ptr::null_mut();
                args.Map(0, None, Some(&mut a)).map_err(e)?;
                std::ptr::copy_nonoverlapping(groups.as_ptr(), a as *mut u32, 3);
                args.Unmap(0, None);
                let commands = super::pso::chain_commands_storage(dev, super::pso::chain_tail_offset(rounds) + 12).ok_or("chain commands")?;
                Some((rounds, args, commands, super::pso::chain_command_signature(dev, rs)?))
            }
            _ => None,
        };
        let scratch = chain.map(|(_, words, most, _)| {
            let first = super::pso::dispatch_slabs(groups, most).first().map_or([1, 1, 1], |s| s.1);
            let bytes = first.iter().fold(4 * u64::from(words), |n, &g| n * u64::from(g)).max(4);
            buffer(dev, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true)
        }).transpose()?;
        // `reps` dispatches, each between two timestamps when `timed`
        let stamps = 2 * reps as u32;
        let queries = if timed {
            let mut h: Option<ID3D12QueryHeap> = None;
            dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: stamps, NodeMask: 0 }, &mut h).map_err(e)?;
            let heap = h.ok_or("CreateQueryHeap")?;
            let out = buffer(dev, stamps as u64 * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;
            Some((heap, out))
        } else {
            None
        };
        for k in 0..reps as u32 {
            if k > 0 {
                list.ResourceBarrier(&[uav_barrier(&mem_buf), uav_barrier(&io_buf)]);
            }
            if let Some((heap, _)) = &queries {
                list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * k);
            }
            #[cfg(all(test, feature = "t-recomp"))]
            if let Some((whole, sig, args)) = &checked {
                if chain.is_none() {
                    list.SetPipelineState(*whole);
                    list.ExecuteIndirect(sig, 1, args, 4, None::<&ID3D12Resource>, 0);
                    continue;
                }
            }
            if let (Some((pieces, _, most, _)), Some(scratch), Some((rounds, args, commands, sig))) = (chain, &scratch, &indirect) {
                super::pso::record_indirect_slicer(&list, args.GetGPUVirtualAddress(), *rounds, most, commands, |slicer| list.SetPipelineState(slicer))?;
                bind_root();
                #[cfg(all(test, feature = "t-recomp"))]
                if let Some((whole, whole_sig, _)) = &checked {
                    // Same extended ABI as the pieces. Never leave a root view unbound.
                    list.SetComputeRootUnorderedAccessView(6, scratch.GetGPUVirtualAddress());
                    list.SetComputeRoot32BitConstants(7, 8, [0u32;8].as_ptr().cast(), 0);
                    list.SetPipelineState(*whole);
                    list.ExecuteIndirect(whole_sig, 1, commands, super::pso::chain_tail_offset(*rounds),
                                         None::<&ID3D12Resource>, 0);
                }
                super::pso::record_dispatch_chain_indirect(&list, sig, commands, *rounds, scratch, pieces, |piece| list.SetPipelineState(piece));
                super::pso::restore_indirect_commands(&list, commands);
            } else if let (Some((pieces, _, most, _)), Some(scratch)) = (chain, &scratch) {
                super::pso::record_dispatch_chain(
                    &list, groups, most, scratch, k > 0, pieces,
                    |piece| list.SetPipelineState(piece),
                );
            } else {
                list.Dispatch(groups[0], groups[1], groups[2]);
            }
            if let Some((heap, _)) = &queries {
                list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * k + 1);
            }
        }
        if let Some((heap, out)) = &queries {
            list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, stamps, out, 0);
        }
        list.ResourceBarrier(&[transition(&mem_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyBufferRegion(&readback, 0, &mem_buf, 0, mem_bytes);
        list.Close().map_err(e)?;
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
        *value += 1;
        wait_for_submission(dev, queue, fence, *value, "compute dispatch")?;
        let mut q = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut q)).map_err(e)?;
        let out = std::slice::from_raw_parts(q as *const u32, mem_len).to_vec();
        readback.Unmap(0, None);
        let mut ms = Vec::new();
        if let Some((_, stamps_buf)) = &queries {
            let hz = queue.GetTimestampFrequency().map_err(e)? as f64;
            let mut t = std::ptr::null_mut();
            stamps_buf.Map(0, None, Some(&mut t)).map_err(e)?;
            let ticks = std::slice::from_raw_parts(t as *const u64, stamps as usize);
            ms = ticks.chunks(2).map(|c| c[1].saturating_sub(c[0]) as f64 * 1000.0 / hz).collect();
            stamps_buf.Unmap(0, None);
        }
        Ok((out, ms))
    }
}

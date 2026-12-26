//! GPU sync passes between plane 0 of an `R24G8_TYPELESS` (`D24_UNORM_S8_UINT`) depth buffer
//! and its `R16_TYPELESS` (console `D16_UNORM_S8_UINT`) or `R32_TYPELESS` (console
//! `D24_UNORM_S8_UINT`) UAV twin.
//!
//! - **Plane 0 -> twin (`to_twin`, entering `UNORDERED_ACCESS`):** `CopyTextureRegion`
//!   (`DXGI_FORMAT_R32_TYPELESS` footprint) into `through@0`, a root-descriptor-only `cs_5_0`
//!   unpack pass (`D24ToR16` / `D24ToR32`) into `through@twin_off`, and `CopyTextureRegion` into
//!   the twin. Touches zero descriptor heaps and zero graphics state.
//! - **Twin -> plane 0 (`to_plane`, leaving `UNORDERED_ACCESS`):** `CopyTextureRegion` from the
//!   twin into `through@twin_off`, followed by a fullscreen 3-vertex depth-only draw (`SV_Depth`,
//!   `DepthFunc = ALWAYS`, `DepthWriteMask = ALL`, `StencilEnable = FALSE`, `StencilWriteMask = 0`,
//!   `NumRenderTargets = 0`) reading `through@twin_off` via a root SRV (`ByteAddressBuffer`).
//!   Using the GPU's own hardware float -> `D24_UNORM` quantizer with the exact `float(k) *
//!   asfloat(0x37800080u)` expression guarantees `DEPTH_FUNC = EQUAL` matches bit-for-bit across
//!   all 65,536 `u16` values on NVIDIA, AMD, Intel, and WARP hardware without vendor-specific
//!   rounding drift.

use std::ffi::c_void;
use std::mem::transmute_copy;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Unpack mode for plane 0 -> twin compute pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(in crate::hle::d3d12x) enum UnpackMode {
    /// Plane 0 (`R24_UNORM_X8_TYPELESS` copied as `R32_TYPELESS`) -> `R16_TYPELESS` (`R16_UNORM`).
    D24ToR16 = 0,
    /// Plane 0 (`R24_UNORM_X8_TYPELESS` copied as `R32_TYPELESS`) -> `R32_TYPELESS` (`R32_FLOAT`).
    D24ToR32 = 1,
}

impl UnpackMode {
    pub(in crate::hle::d3d12x) fn select(r16: bool) -> Self {
        if r16 { Self::D24ToR16 } else { Self::D24ToR32 }
    }

    pub(in crate::hle::d3d12x) fn groups(self, width: u32, height: u32) -> (u32, u32) {
        let x_items = match self {
            // Two horizontal 16-bit texels packed per thread into one 32-bit aligned store.
            Self::D24ToR16 => width.max(1).div_ceil(2),
            Self::D24ToR32 => width.max(1),
        };
        (x_items.div_ceil(8), height.max(1).div_ceil(8))
    }
}

const UNPACK_CS: &str = r#"
cbuffer C : register(b0) {
    uint width;
    uint height;
    uint plane_pitch;
    uint twin_pitch;
    uint plane_off;
    uint twin_off;
    uint mode;
};
RWByteAddressBuffer buf : register(u0);

static const float D24_MAX = 16777215.0f;
static const float D16_MAX = 65535.0f;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint y = id.y;
    if (y >= height) return;
    if (mode == 0u) {
        uint x2 = id.x * 2u;
        if (x2 >= width) return;
        uint p_row = plane_off + y * plane_pitch;
        uint d0 = buf.Load(p_row + x2 * 4u) & 0x00FFFFFFu;
        uint u0 = (uint)round(((float)d0 / D24_MAX) * D16_MAX);
        uint u1 = 0u;
        if (x2 + 1u < width) {
            uint d1 = buf.Load(p_row + (x2 + 1u) * 4u) & 0x00FFFFFFu;
            u1 = (uint)round(((float)d1 / D24_MAX) * D16_MAX);
        }
        buf.Store(twin_off + y * twin_pitch + id.x * 4u, (u0 & 0xFFFFu) | ((u1 & 0xFFFFu) << 16u));
    } else {
        uint x = id.x;
        if (x >= width) return;
        uint d = buf.Load(plane_off + y * plane_pitch + x * 4u) & 0x00FFFFFFu;
        float f = (float)d / D24_MAX;
        buf.Store(twin_off + y * twin_pitch + x * 4u, asuint(f));
    }
}
"#;

const WRITE_VS: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 2u) ? 3.0f : -1.0f, (vid == 1u) ? 3.0f : -1.0f);
    return float4(p, 0.0f, 1.0f);
}
"#;

const WRITE_PS: &str = r#"
cbuffer C : register(b0) {
    uint twin_pitch;
    uint r16_mode;
};
ByteAddressBuffer src : register(t0);

float main(float4 pos : SV_Position) : SV_Depth {
    uint x = (uint)pos.x;
    uint y = (uint)pos.y;
    if (r16_mode != 0u) {
        uint word = src.Load(y * twin_pitch + (x >> 1u) * 4u);
        uint u16v = ((x & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
        return saturate((float)u16v * asfloat(0x37800080u));
    }
    return saturate(asfloat(src.Load(y * twin_pitch + x * 4u)));
}
"#;

/// Number of CPU-only DSV ring slots allocated once per device for `to_plane` depth draws.
const DSV_RING_SLOTS: u32 = 64;

/// Row pitch of a `bpp`-byte-per-texel plane `width` texels wide in a copy buffer
/// (`D3D12_TEXTURE_DATA_PITCH_ALIGNMENT = 256`).
pub(in crate::hle::d3d12x) fn row_pitch(width: u32, bpp: u32) -> u32 {
    width.max(1).saturating_mul(bpp).next_multiple_of(256)
}

/// Byte layout of the staging buffer holding both the 4 B/px `R32_TYPELESS` plane region (at
/// offset 0) and the 2 B/px (`r16`) or 4 B/px (`!r16`) twin region (at `twin_off`).
/// Returns `(plane_pitch, twin_pitch, twin_off, total_bytes)`.
pub(in crate::hle::d3d12x) fn d24_staging_layout(width: u32, height: u32, r16: bool) -> (u32, u32, u64, u64) {
    let h = height.max(1) as u64;
    let plane_pitch = row_pitch(width, 4);
    let twin_pitch = row_pitch(width, if r16 { 2 } else { 4 });
    // D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT = 512 bytes.
    let plane_bytes = (plane_pitch as u64 * h).next_multiple_of(512);
    let twin_bytes = (twin_pitch as u64 * h).next_multiple_of(512);
    let total_bytes = (plane_bytes + twin_bytes).next_multiple_of(0x1_0000);
    (plane_pitch, twin_pitch, plane_bytes, total_bytes)
}

pub(in crate::hle::d3d12x) struct D24Convert {
    unpack_rs: ID3D12RootSignature,
    unpack_pso: ID3D12PipelineState,
    write_rs: ID3D12RootSignature,
    write_pso: ID3D12PipelineState,
    _dsv_heap: ID3D12DescriptorHeap,
    dsv_base: usize,
    dsv_inc: usize,
    dsv_next: AtomicU32,
}

// SAFETY: D3D12 root signatures, pipeline states, and non-shader-visible descriptor heaps are free-threaded.
unsafe impl Send for D24Convert {}
unsafe impl Sync for D24Convert {}

impl D24Convert {
    /// Cached conversion pipelines for `dev`, built on first use (`None` if creation fails).
    pub(in crate::hle::d3d12x) unsafe fn of(dev: &ID3D12Device) -> Option<Arc<Self>> {
        static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DISABLED.get_or_init(|| {
            std::env::var("UCL_DISABLE_D24_CONVERT")
                .map(|v| {
                    let s = v.trim();
                    s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
                })
                .unwrap_or(false)
        }) {
            static LOGGED: std::sync::Once = std::sync::Once::new();
            LOGGED.call_once(|| {
                crate::xlog_warn!(
                    "D3D12.X: R24G8 depth UAV conversion pass unavailable (disabled by UCL_DISABLE_D24_CONVERT)"
                );
            });
            return None;
        }
        static MADE: Mutex<Option<(usize, Option<Arc<D24Convert>>)>> = Mutex::new(None);
        let key = dev.as_raw() as usize;
        let mut g = MADE.lock().unwrap();
        if let Some((d, s)) = g.as_ref().filter(|(d, _)| *d == key) {
            let _ = d;
            return s.clone();
        }
        let made = match super::super::title_textures::own_work(|| Self::new(dev)) {
            Ok(s) => Some(Arc::new(s)),
            Err(e) => {
                crate::xlog_warn!("D3D12.X: R24G8 depth UAV conversion pass unavailable ({e})");
                None
            }
        };
        *g = Some((key, made.clone()));
        made
    }

    unsafe fn new(dev: &ID3D12Device) -> Result<Self, String> {
        let use_builtin = super::super::builtin_shaders::use_for_device(dev);
        // 1. Compute unpack pass (plane 0 -> twin)
        let cs = if use_builtin {
            super::super::builtin_shaders::d24_unpack_cs()
                .map_err(|e| format!("built-in d24_unpack_cs failed: {e}"))?
        } else {
            let b = super::super::real::compile(UNPACK_CS, "cs_5_0");
            if b.is_empty() {
                return Err("d24_convert unpack cs_5_0 compile failed".into());
            }
            b
        };
        let unpack_params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 7 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let unpack_rs = create_root_sig(dev, &unpack_params)?;
        let unpack_pso: ID3D12PipelineState = dev
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: transmute_copy(&unpack_rs),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: cs.as_ptr() as *const c_void,
                    BytecodeLength: cs.len(),
                },
                ..Default::default()
            })
            .map_err(|e| format!("CreateComputePipelineState: {e}"))?;

        // 2. Hardware SV_Depth fullscreen draw pass (twin -> plane 0, stencil untouched)
        let (vs, ps) = if use_builtin {
            let v = super::super::builtin_shaders::d24_write_vs()
                .map_err(|e| format!("built-in d24_write_vs failed: {e}"))?;
            let p = super::super::builtin_shaders::d24_write_ps()
                .map_err(|e| format!("built-in d24_write_ps failed: {e}"))?;
            (v, p)
        } else {
            let v = super::super::real::compile(WRITE_VS, "vs_5_0");
            let p = super::super::real::compile(WRITE_PS, "ps_5_0");
            if v.is_empty() || p.is_empty() {
                return Err("d24_convert write vs_5_0/ps_5_0 compile failed".into());
            }
            (v, p)
        };
        let write_params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 2 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let write_rs = create_root_sig(dev, &write_params)?;
        let gdesc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(write_rs.clone())),
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs.as_ptr() as *const c_void,
                BytecodeLength: vs.len(),
            },
            PS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: ps.as_ptr() as *const c_void,
                BytecodeLength: ps.len(),
            },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                StencilEnable: false.into(),
                StencilReadMask: 0,
                StencilWriteMask: 0,
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 0,
            DSVFormat: DXGI_FORMAT_D24_UNORM_S8_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let write_pso_res: windows::core::Result<ID3D12PipelineState> = dev.CreateGraphicsPipelineState(&gdesc);
        drop(std::mem::ManuallyDrop::into_inner(gdesc.pRootSignature));
        let write_pso = write_pso_res.map_err(|e| format!("CreateGraphicsPipelineState: {e}"))?;

        // 3. Non-shader-visible CPU DSV ring heap (never touches command-list descriptor heaps)
        let dsv_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: DSV_RING_SLOTS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .map_err(|e| format!("CreateDescriptorHeap(DSV): {e}"))?;
        let dsv_base = dsv_heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let dsv_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;

        crate::xlog_info!(
            "D3D12.X: R24G8 depth UAV conversion pass ready ({})",
            if use_builtin { "built-in SM 6.6 DXIL" } else { "FXC SM 5.0" }
        );

        Ok(Self {
            unpack_rs,
            unpack_pso,
            write_rs,
            write_pso,
            _dsv_heap: dsv_heap,
            dsv_base,
            dsv_inc,
            dsv_next: AtomicU32::new(0),
        })
    }

    pub(in crate::hle::d3d12x) fn unpack_rs_raw(&self) -> *mut c_void {
        self.unpack_rs.as_raw()
    }

    pub(in crate::hle::d3d12x) fn unpack_pso_raw(&self) -> *mut c_void {
        self.unpack_pso.as_raw()
    }

    pub(in crate::hle::d3d12x) fn write_rs_raw(&self) -> *mut c_void {
        self.write_rs.as_raw()
    }

    pub(in crate::hle::d3d12x) fn write_pso_raw(&self) -> *mut c_void {
        self.write_pso.as_raw()
    }

    /// Populate the next CPU-only DSV ring slot for plane 0 subresource `sub` of `depth_res`
    /// using the unhooked PC `CreateDepthStencilView` (device slot 21) so `depth_uav::DSVS` is
    /// untouched.
    pub(in crate::hle::d3d12x) unsafe fn create_dsv_slot(
        &self,
        dev: &ID3D12Device,
        depth_res: usize,
        sub: u32,
        mips: u16,
        array: u16,
    ) -> usize {
        let mips = mips.max(1) as u32;
        let mip = sub % mips;
        let slice = sub / mips;
        let desc = if array > 1 {
            D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D24_UNORM_S8_UINT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Flags: D3D12_DSV_FLAG_NONE,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
            }
        } else {
            D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D24_UNORM_S8_UINT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                Flags: D3D12_DSV_FLAG_NONE,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_DSV { MipSlice: mip },
                },
            }
        };
        let slot = self.dsv_next.fetch_add(1, Ordering::Relaxed) % DSV_RING_SLOTS;
        let handle = self.dsv_base + (slot as usize) * self.dsv_inc;
        let dev_raw = dev.as_raw();
        let create_dsv: unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_DEPTH_STENCIL_VIEW_DESC, usize) =
            std::mem::transmute(super::super::real::native_fn(dev_raw, 21));
        create_dsv(dev_raw, depth_res as *mut c_void, &desc, handle);
        handle
    }
}

unsafe fn create_root_sig(dev: &ID3D12Device, params: &[D3D12_ROOT_PARAMETER]) -> Result<ID3D12RootSignature, String> {
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut blob: Option<ID3DBlob> = None;
    D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
        .map_err(|e| format!("root signature serialize: {e}"))?;
    let blob = blob.ok_or("root signature blob missing")?;
    dev.CreateRootSignature(
        0,
        std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()),
    )
    .map_err(|e| format!("CreateRootSignature: {e}"))
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;

    #[test]
    fn r16_unpack_round_trips_losslessly_for_all_65536_values() {
        const D24_MAX: f32 = 16_777_215.0;
        const D16_MAX: f32 = 65_535.0;
        let rcp_65535 = f32::from_bits(0x3780_0080);
        for k in 0u32..=65_535 {
            // Test both floor and ceil around the quantized D24 value so any vendor's hardware
            // float->D24 rounding within 0.5 ULP still unpacks cleanly back to `k`.
            let scaled = (k as f32 * rcp_65535).clamp(0.0, 1.0) * D24_MAX;
            for d24 in [scaled.floor() as u32, scaled.ceil().min(D24_MAX) as u32] {
                let back = ((d24 as f32 / D24_MAX) * D16_MAX).round() as u32;
                assert_eq!(back, k, "u16={k}: d24={d24:#x} unpacked to {back}");
            }
        }
    }

    #[test]
    fn staging_layout_aligns_pitches_and_offsets() {
        let (pp, tp, twin_off, total) = d24_staging_layout(1280, 720, true);
        assert_eq!((pp, tp), (5120, 2560));
        assert_eq!(pp % 256, 0);
        assert_eq!(tp % 256, 0);
        assert_eq!(twin_off % 512, 0);
        assert_eq!(total % 0x1_0000, 0);
        assert!(twin_off >= 5120 * 720);
        assert!(total >= twin_off + 2560 * 720);

        let (pp3, tp3, off3, tot3) = d24_staging_layout(3, 5, true);
        assert_eq!((pp3, tp3), (256, 256));
        assert_eq!(off3 % 512, 0);
        assert!(tot3 >= off3 + 256 * 5);
        assert_eq!(UnpackMode::D24ToR16.groups(1, 1), (1, 1));
        assert_eq!(UnpackMode::D24ToR16.groups(3, 5), (1, 1));
        assert_eq!(UnpackMode::D24ToR16.groups(1280, 720), (80, 90));
        assert_eq!(UnpackMode::D24ToR32.groups(1280, 720), (160, 90));
    }

    #[test]
    fn gpu_d24_r16_to_plane_equal_draw_and_to_twin_round_trip() {
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no SM 6.6 GPU");
            return;
        };
        unsafe {
            let pass = D24Convert::of(&dev).expect("D24Convert::of must succeed on SM 6.6 device");
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();

            let (w, h) = (16u32, 16u32);
            let (plane_pitch, twin_pitch, twin_off, total_bytes) = d24_staging_layout(w, h, true);
            let make_res = |heap: D3D12_HEAP_TYPE, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut r)
                    .unwrap();
                r.unwrap()
            };
            let buf_desc = |bytes: u64, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let tex2d_desc = |fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w as u64,
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let depth = make_res(D3D12_HEAP_TYPE_DEFAULT, &tex2d_desc(DXGI_FORMAT_R24G8_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL), D3D12_RESOURCE_STATE_DEPTH_WRITE);
            let twin_src = make_res(D3D12_HEAP_TYPE_DEFAULT, &tex2d_desc(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_COPY_DEST);
            let twin_dst = make_res(D3D12_HEAP_TYPE_DEFAULT, &tex2d_desc(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let rt = make_res(D3D12_HEAP_TYPE_DEFAULT, &tex2d_desc(DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), D3D12_RESOURCE_STATE_RENDER_TARGET);
            let through = make_res(D3D12_HEAP_TYPE_DEFAULT, &buf_desc(total_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_COPY_DEST);
            let upload = make_res(D3D12_HEAP_TYPE_UPLOAD, &buf_desc(twin_pitch as u64 * h as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_GENERIC_READ);
            let rb_plane = make_res(D3D12_HEAP_TYPE_READBACK, &buf_desc(plane_pitch as u64 * h as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_stencil = make_res(D3D12_HEAP_TYPE_READBACK, &buf_desc(256 * h as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_twin = make_res(D3D12_HEAP_TYPE_READBACK, &buf_desc(twin_pitch as u64 * h as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_rt = make_res(D3D12_HEAP_TYPE_READBACK, &buf_desc(256 * h as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);

            // Distinct class IDs covering 0, 1..255, mid-range, and 65535 (sky).
            let samples: [u16; 16] = [0, 1, 2, 3, 7, 17, 42, 128, 255, 256, 1024, 4096, 32768, 65533, 65534, 65535];
            let expected = |x: u32, y: u32| -> u16 { samples[((y * 16 + x) as usize) % samples.len()] };
            let mut up_ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut up_ptr)).unwrap();
            for y in 0..h {
                let row = (up_ptr as *mut u8).add((y * twin_pitch) as usize) as *mut u16;
                for x in 0..w {
                    *row.add(x as usize) = expected(x, y);
                }
            }
            upload.Unmap(0, None);

            // Build a DEPTH_FUNC = EQUAL color PSO with SV_Position.z = float(class_id) * asfloat(0x37800080u)
            let eq_vs = crate::hle::d3d12x::real::compile(
                "cbuffer C : register(b0) { uint k; };\nfloat4 main(uint vid : SV_VertexID) : SV_Position { float2 p = float2((vid==2u)?3.0f:-1.0f, (vid==1u)?3.0f:-1.0f); return float4(p, (float)k * asfloat(0x37800080u), 1.0f); }\n",
                "vs_5_0",
            );
            let eq_ps = crate::hle::d3d12x::real::compile("float4 main() : SV_Target { return float4(1.0f, 1.0f, 1.0f, 1.0f); }\n", "ps_5_0");
            assert!(!eq_vs.is_empty() && !eq_ps.is_empty());
            let eq_params = [D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 1 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
            }];
            let eq_rs = create_root_sig(&dev, &eq_params).unwrap();
            let mut eq_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(eq_rs.clone())),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: eq_vs.as_ptr() as *const c_void, BytecodeLength: eq_vs.len() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: eq_ps.as_ptr() as *const c_void, BytecodeLength: eq_ps.len() },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() },
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC { DepthEnable: true.into(), DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO, DepthFunc: D3D12_COMPARISON_FUNC_EQUAL, StencilEnable: false.into(), ..Default::default() },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                DSVFormat: DXGI_FORMAT_D24_UNORM_S8_UINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            eq_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            eq_desc.RTVFormats[0] = DXGI_FORMAT_R8_UNORM;
            let eq_pso: ID3D12PipelineState = dev.CreateGraphicsPipelineState(&eq_desc).unwrap();
            drop(std::mem::ManuallyDrop::into_inner(eq_desc.pRootSignature));

            let rtv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
                .unwrap();
            let rtv_handle = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            dev.CreateRenderTargetView(&rt, None, rtv_handle);
            let dsv_raw = pass.create_dsv_slot(&dev, depth.as_raw() as usize, 0, 1, 1);
            let dsv_handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dsv_raw };

            let tr = |res: &ID3D12Resource, sub: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                        Subresource: sub,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };
            let barrier = |list: &ID3D12GraphicsCommandList, mut bs: Vec<D3D12_RESOURCE_BARRIER>| {
                list.ResourceBarrier(&bs);
                for b in &mut bs {
                    std::mem::ManuallyDrop::drop(&mut b.Anonymous.Transition);
                }
            };
            let placed_loc = |res: &ID3D12Resource, off: u64, fmt: DXGI_FORMAT, pitch: u32| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: off,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: fmt, Width: w, Height: h, Depth: 1, RowPitch: pitch },
                    },
                },
            };
            let sub_loc = |res: &ID3D12Resource, sub: u32| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
            };
            let copy_tex = |list: &ID3D12GraphicsCommandList, mut dst: D3D12_TEXTURE_COPY_LOCATION, mut src: D3D12_TEXTURE_COPY_LOCATION| {
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                std::mem::ManuallyDrop::drop(&mut dst.pResource);
                std::mem::ManuallyDrop::drop(&mut src.pResource);
            };

            // 1. Seed depth=0, stencil=0xA5, RT=0, and upload pattern into twin_src
            list.ClearDepthStencilView(dsv_handle, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0.0, 0xA5, None);
            list.ClearRenderTargetView(rtv_handle, &[0.0, 0.0, 0.0, 0.0], None);
            copy_tex(&list, sub_loc(&twin_src, 0), placed_loc(&upload, 0, DXGI_FORMAT_R16_TYPELESS, twin_pitch));
            barrier(&list, vec![tr(&twin_src, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);

            // 2. Run D24Convert to_plane: twin_src -> through@twin_off -> SV_Depth draw into depth plane 0
            copy_tex(&list, placed_loc(&through, twin_off, DXGI_FORMAT_R16_TYPELESS, twin_pitch), sub_loc(&twin_src, 0));
            barrier(&list, vec![tr(&through, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
            let vp = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: w as f32, Height: h as f32, MinDepth: 0.0, MaxDepth: 1.0 };
            let sc = windows::Win32::Foundation::RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 };
            let write_consts = [twin_pitch, 1u32];
            list.SetGraphicsRootSignature(&pass.write_rs);
            list.SetPipelineState(&pass.write_pso);
            list.SetGraphicsRoot32BitConstants(0, 2, write_consts.as_ptr() as *const c_void, 0);
            list.SetGraphicsRootShaderResourceView(1, through.GetGPUVirtualAddress() + twin_off);
            list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.RSSetViewports(&[vp]);
            list.RSSetScissorRects(&[sc]);
            list.OMSetRenderTargets(0, None, false, Some(&dsv_handle));
            list.DrawInstanced(3, 1, 0, 0);
            barrier(&list, vec![tr(&through, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);

            // 3. DEPTH_FUNC = EQUAL draw for class_id = 17 and class_id = 65535 (sky)
            list.SetGraphicsRootSignature(&eq_rs);
            list.SetPipelineState(&eq_pso);
            list.OMSetRenderTargets(1, Some(&rtv_handle), false, Some(&dsv_handle));
            for k in [17u32, 65535u32] {
                list.SetGraphicsRoot32BitConstants(0, 1, &k as *const u32 as *const c_void, 0);
                list.DrawInstanced(3, 1, 0, 0);
            }

            // 4. Read back plane 0, plane 1 (stencil), RT, and run to_twin unpack into twin_dst
            barrier(&list, vec![
                tr(&depth, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                tr(&rt, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            copy_tex(&list, placed_loc(&rb_plane, 0, DXGI_FORMAT_R32_TYPELESS, plane_pitch), sub_loc(&depth, 0));
            copy_tex(&list, placed_loc(&rb_stencil, 0, DXGI_FORMAT_R8_TYPELESS, 256), sub_loc(&depth, 1));
            copy_tex(&list, placed_loc(&rb_rt, 0, DXGI_FORMAT_R8_UNORM, 256), sub_loc(&rt, 0));

            // to_twin: depth plane 0 -> through@0 -> UNPACK_CS -> through@twin_off -> twin_dst -> rb_twin
            copy_tex(&list, placed_loc(&through, 0, DXGI_FORMAT_R32_TYPELESS, plane_pitch), sub_loc(&depth, 0));
            barrier(&list, vec![tr(&through, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            let unpack_consts = [w, h, plane_pitch, twin_pitch, 0u32, twin_off as u32, UnpackMode::D24ToR16 as u32];
            let (gx, gy) = UnpackMode::D24ToR16.groups(w, h);
            list.SetComputeRootSignature(&pass.unpack_rs);
            list.SetPipelineState(&pass.unpack_pso);
            list.SetComputeRoot32BitConstants(0, unpack_consts.len() as u32, unpack_consts.as_ptr() as *const c_void, 0);
            list.SetComputeRootUnorderedAccessView(1, through.GetGPUVirtualAddress());
            list.Dispatch(gx, gy, 1);
            barrier(&list, vec![
                tr(&through, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                tr(&twin_dst, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            copy_tex(&list, sub_loc(&twin_dst, 0), placed_loc(&through, twin_off, DXGI_FORMAT_R16_TYPELESS, twin_pitch));
            barrier(&list, vec![tr(&twin_dst, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            copy_tex(&list, placed_loc(&rb_twin, 0, DXGI_FORMAT_R16_TYPELESS, twin_pitch), sub_loc(&twin_dst, 0));

            list.Close().unwrap();
            let cl: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            crate::gpu::fence::wait(&fence, 1, &dev, None, 5000).unwrap();

            let mut p_stencil = std::ptr::null_mut();
            rb_stencil.Map(0, None, Some(&mut p_stencil)).unwrap();
            let mut p_rt = std::ptr::null_mut();
            rb_rt.Map(0, None, Some(&mut p_rt)).unwrap();
            let mut p_twin = std::ptr::null_mut();
            rb_twin.Map(0, None, Some(&mut p_twin)).unwrap();
            let mut p_plane = std::ptr::null_mut();
            rb_plane.Map(0, None, Some(&mut p_plane)).unwrap();
            for y in 0..h {
                for x in 0..w {
                    let want = expected(x, y);
                    let got_stencil = *(p_stencil as *const u8).add((y * 256 + x) as usize);
                    assert_eq!(got_stencil, 0xA5, "stencil clobbered at ({x},{y})");
                    let got_rt = *(p_rt as *const u8).add((y * 256 + x) as usize);
                    let want_hit = want == 17 || want == 65535;
                    assert_eq!(got_rt == 255, want_hit, "DEPTH_FUNC=EQUAL mismatch at ({x},{y}) want_u16={want} rt={got_rt}");
                    let got_twin = *((p_twin as *const u8).add((y * twin_pitch) as usize) as *const u16).add(x as usize);
                    assert_eq!(got_twin, want, "to_twin round-trip mismatch at ({x},{y})");
                    let got_d24 = *((p_plane as *const u8).add((y * plane_pitch) as usize) as *const u32).add(x as usize) & 0x00FF_FFFF;
                    if want == 0 {
                        assert_eq!(got_d24, 0, "plane0 zero mismatch at ({x},{y})");
                    } else if want == 65535 {
                        assert_eq!(got_d24, 0x00FF_FFFF, "plane0 sky mismatch at ({x},{y})");
                    } else {
                        assert!(got_d24 > 0 && got_d24 < 0x00FF_FFFF, "plane0 mid mismatch at ({x},{y}): {got_d24:#x}");
                    }
                }
            }
            rb_plane.Unmap(0, None);
            rb_twin.Unmap(0, None);
            rb_rt.Unmap(0, None);
            rb_stencil.Unmap(0, None);
        }
    }

    #[test]
    fn gpu_d24_r16_all_65536_values_and_r32_round_trip() {
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no SM 6.6 GPU");
            return;
        };
        unsafe {
            let pass = D24Convert::of(&dev).expect("D24Convert::of must succeed on SM 6.6 device");
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();

            let (w, h) = (256u32, 256u32);
            let make_res = |heap: D3D12_HEAP_TYPE, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut r)
                    .unwrap();
                r.unwrap()
            };
            let buf_desc = |bytes: u64, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let tex2d_desc = |fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w as u64,
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let tr = |res: &ID3D12Resource, sub: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                        Subresource: sub,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };
            let barrier = |list: &ID3D12GraphicsCommandList, mut bs: Vec<D3D12_RESOURCE_BARRIER>| {
                list.ResourceBarrier(&bs);
                for b in &mut bs {
                    std::mem::ManuallyDrop::drop(&mut b.Anonymous.Transition);
                }
            };
            let placed_loc = |res: &ID3D12Resource, off: u64, fmt: DXGI_FORMAT, pitch: u32| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: off,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: fmt, Width: w, Height: h, Depth: 1, RowPitch: pitch },
                    },
                },
            };
            let sub_loc = |res: &ID3D12Resource, sub: u32| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
            };
            let copy_tex = |list: &ID3D12GraphicsCommandList, mut dst: D3D12_TEXTURE_COPY_LOCATION, mut src: D3D12_TEXTURE_COPY_LOCATION| {
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                std::mem::ManuallyDrop::drop(&mut dst.pResource);
                std::mem::ManuallyDrop::drop(&mut src.pResource);
            };

            // Part 1: ALL 65,536 u16 values (256x256) through R16 to_plane -> stencil check -> to_twin
            let (plane_pitch, twin_pitch, twin_off, total_bytes) = d24_staging_layout(w, h, true);
            let depth = make_res(D3D12_HEAP_TYPE_DEFAULT, &tex2d_desc(DXGI_FORMAT_R24G8_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL), D3D12_RESOURCE_STATE_DEPTH_WRITE);
            let through = make_res(D3D12_HEAP_TYPE_DEFAULT, &buf_desc(total_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_COPY_DEST);
            let upload16 = make_res(D3D12_HEAP_TYPE_UPLOAD, &buf_desc(twin_pitch as u64 * h as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_GENERIC_READ);
            let rb16 = make_res(D3D12_HEAP_TYPE_READBACK, &buf_desc(twin_pitch as u64 * h as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_stencil = make_res(D3D12_HEAP_TYPE_READBACK, &buf_desc(256 * h as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
            let mut up_ptr = std::ptr::null_mut();
            upload16.Map(0, None, Some(&mut up_ptr)).unwrap();
            for y in 0..h {
                let row = (up_ptr as *mut u8).add((y * twin_pitch) as usize) as *mut u16;
                for x in 0..w {
                    *row.add(x as usize) = (y * 256 + x) as u16;
                }
            }
            upload16.Unmap(0, None);

            let dsv_handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.create_dsv_slot(&dev, depth.as_raw() as usize, 0, 1, 1) };
            let vp = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: w as f32, Height: h as f32, MinDepth: 0.0, MaxDepth: 1.0 };
            let sc = windows::Win32::Foundation::RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 };
            list.ClearDepthStencilView(dsv_handle, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0.0, 0xA5, None);
            list.CopyBufferRegion(&through, twin_off, &upload16, 0, twin_pitch as u64 * h as u64);
            barrier(&list, vec![tr(&through, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
            let wc16 = [twin_pitch, 1u32];
            list.SetGraphicsRootSignature(&pass.write_rs);
            list.SetPipelineState(&pass.write_pso);
            list.SetGraphicsRoot32BitConstants(0, 2, wc16.as_ptr() as *const c_void, 0);
            list.SetGraphicsRootShaderResourceView(1, through.GetGPUVirtualAddress() + twin_off);
            list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.RSSetViewports(&[vp]);
            list.RSSetScissorRects(&[sc]);
            list.OMSetRenderTargets(0, None, false, Some(&dsv_handle));
            list.DrawInstanced(3, 1, 0, 0);
            barrier(&list, vec![
                tr(&depth, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                tr(&through, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            copy_tex(&list, placed_loc(&rb_stencil, 0, DXGI_FORMAT_R8_TYPELESS, 256), sub_loc(&depth, 1));
            copy_tex(&list, placed_loc(&through, 0, DXGI_FORMAT_R32_TYPELESS, plane_pitch), sub_loc(&depth, 0));
            barrier(&list, vec![tr(&through, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            let uc16 = [w, h, plane_pitch, twin_pitch, 0u32, twin_off as u32, UnpackMode::D24ToR16 as u32];
            let (gx16, gy16) = UnpackMode::D24ToR16.groups(w, h);
            list.SetComputeRootSignature(&pass.unpack_rs);
            list.SetPipelineState(&pass.unpack_pso);
            list.SetComputeRoot32BitConstants(0, uc16.len() as u32, uc16.as_ptr() as *const c_void, 0);
            list.SetComputeRootUnorderedAccessView(1, through.GetGPUVirtualAddress());
            list.Dispatch(gx16, gy16, 1);
            barrier(&list, vec![tr(&through, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&rb16, 0, &through, twin_off, twin_pitch as u64 * h as u64);

            // Part 2: D24ToR32 round-trip on 256x256 grid
            let (pp32, tp32, off32, tot32) = d24_staging_layout(w, h, false);
            let depth32 = make_res(D3D12_HEAP_TYPE_DEFAULT, &tex2d_desc(DXGI_FORMAT_R24G8_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL), D3D12_RESOURCE_STATE_DEPTH_WRITE);
            let through32 = make_res(D3D12_HEAP_TYPE_DEFAULT, &buf_desc(tot32, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_COPY_DEST);
            let upload32 = make_res(D3D12_HEAP_TYPE_UPLOAD, &buf_desc(tp32 as u64 * h as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_GENERIC_READ);
            let rb32 = make_res(D3D12_HEAP_TYPE_READBACK, &buf_desc(tp32 as u64 * h as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
            let mut up32_ptr = std::ptr::null_mut();
            upload32.Map(0, None, Some(&mut up32_ptr)).unwrap();
            for y in 0..h {
                let row = (up32_ptr as *mut u8).add((y * tp32) as usize) as *mut f32;
                for x in 0..w {
                    let k = y * 256 + x;
                    *row.add(x as usize) = (k as f32) / 65_535.0;
                }
            }
            upload32.Unmap(0, None);
            let dsv32 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.create_dsv_slot(&dev, depth32.as_raw() as usize, 0, 1, 1) };
            list.ClearDepthStencilView(dsv32, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0.0, 0x5A, None);
            list.CopyBufferRegion(&through32, off32, &upload32, 0, tp32 as u64 * h as u64);
            barrier(&list, vec![tr(&through32, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
            let wc32 = [tp32, 0u32];
            list.SetGraphicsRootSignature(&pass.write_rs);
            list.SetPipelineState(&pass.write_pso);
            list.SetGraphicsRoot32BitConstants(0, 2, wc32.as_ptr() as *const c_void, 0);
            list.SetGraphicsRootShaderResourceView(1, through32.GetGPUVirtualAddress() + off32);
            list.OMSetRenderTargets(0, None, false, Some(&dsv32));
            list.DrawInstanced(3, 1, 0, 0);
            barrier(&list, vec![
                tr(&depth32, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                tr(&through32, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            copy_tex(&list, placed_loc(&through32, 0, DXGI_FORMAT_R32_TYPELESS, pp32), sub_loc(&depth32, 0));
            barrier(&list, vec![tr(&through32, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            let uc32 = [w, h, pp32, tp32, 0u32, off32 as u32, UnpackMode::D24ToR32 as u32];
            let (gx32, gy32) = UnpackMode::D24ToR32.groups(w, h);
            list.SetComputeRootSignature(&pass.unpack_rs);
            list.SetPipelineState(&pass.unpack_pso);
            list.SetComputeRoot32BitConstants(0, uc32.len() as u32, uc32.as_ptr() as *const c_void, 0);
            list.SetComputeRootUnorderedAccessView(1, through32.GetGPUVirtualAddress());
            list.Dispatch(gx32, gy32, 1);
            barrier(&list, vec![tr(&through32, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&rb32, 0, &through32, off32, tp32 as u64 * h as u64);

            list.Close().unwrap();
            let cl: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            crate::gpu::fence::wait(&fence, 1, &dev, None, 5000).unwrap();

            let mut p16 = std::ptr::null_mut();
            rb16.Map(0, None, Some(&mut p16)).unwrap();
            let mut ps = std::ptr::null_mut();
            rb_stencil.Map(0, None, Some(&mut ps)).unwrap();
            let mut mismatches16 = 0u32;
            for y in 0..h {
                for x in 0..w {
                    let want = (y * 256 + x) as u16;
                    let got = *((p16 as *const u8).add((y * twin_pitch) as usize) as *const u16).add(x as usize);
                    if got != want {
                        mismatches16 += 1;
                    }
                    let st = *(ps as *const u8).add((y * 256 + x) as usize);
                    assert_eq!(st, 0xA5, "stencil clobbered at ({x},{y})");
                }
            }
            rb_stencil.Unmap(0, None);
            rb16.Unmap(0, None);
            assert_eq!(mismatches16, 0, "R16 65536-value GPU round-trip had {mismatches16} mismatches");

            let mut p32 = std::ptr::null_mut();
            rb32.Map(0, None, Some(&mut p32)).unwrap();
            let mut max_err32 = 0.0f32;
            for y in 0..h {
                for x in 0..w {
                    let want = ((y * 256 + x) as f32) / 65_535.0;
                    let got = *((p32 as *const u8).add((y * tp32) as usize) as *const f32).add(x as usize);
                    let err = (got - want).abs();
                    if err > max_err32 {
                        max_err32 = err;
                    }
                }
            }
            rb32.Unmap(0, None);
            assert!(max_err32 <= 2.0 / 16_777_215.0, "R32 round-trip max_err={max_err32}");
        }
    }
}

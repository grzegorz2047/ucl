//! Media Foundation's ERA converter operates on D3D11.X textures. Record
//! the conversion separately so playback preserves the title's pipeline state.
use super::*;
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_SRV_DIMENSION_TEXTURE2D};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11PixelShader, ID3D11Texture2D, ID3D11VertexShader, D3D11_SHADER_RESOURCE_VIEW_DESC,
    D3D11_SHADER_RESOURCE_VIEW_DESC_0, D3D11_TEX2D_SRV, D3D11_VIEWPORT,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_NV12, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8_UNORM,
};
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG as INVALID};
use crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic;

const VS: &str = r"
float4 main(uint id : SV_VertexID) : SV_Position {
    return float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0, 1);
}";

// NV12 video levels, BT.709. One interleaved chroma sample per 2x2 luma block.
const PS: &str = r"
Texture2D<float> luma : register(t0);
Texture2D<float2> chroma : register(t1);
float4 main(float4 pos : SV_Position) : SV_Target {
    int2 xy = int2(pos.xy);
    float y = (luma.Load(int3(xy, 0)) * 255 - 16) / 219;
    float2 uv = (chroma.Load(int3(xy / 2, 0)) * 255 - 128) / 224;
    return float4(y + 1.5748 * uv.y, y - dot(uv, float2(0.187324, 0.468124)), y + 1.8556 * uv.x, 1);
}";

struct Pipeline {
    vs: ID3D11VertexShader,
    ps: ID3D11PixelShader,
    record: Mutex<ID3D11DeviceContext>,
}

impl Pipeline {
    unsafe fn new(device: &ID3D11Device) -> windows::core::Result<Self> {
        let vs_code = compile_fxc_dynamic(VS, "vs_5_0").ok_or(E_FAIL)?;
        let ps_code = compile_fxc_dynamic(PS, "ps_5_0").ok_or(E_FAIL)?;
        let (mut vs, mut ps, mut deferred) = (None, None, None);
        device.CreateVertexShader(&vs_code, None, Some(&mut vs))?;
        device.CreatePixelShader(&ps_code, None, Some(&mut ps))?;
        device.CreateDeferredContext(0, Some(&mut deferred))?;
        Ok(Self {
            vs: vs.ok_or(E_FAIL)?, ps: ps.ok_or(E_FAIL)?,
            record: Mutex::new(deferred.ok_or(E_FAIL)?),
        })
    }

    unsafe fn render(
        &self, device: &ID3D11Device, immediate: &ID3D11DeviceContext,
        src: &ID3D11Texture2D, dst: &ID3D11Texture2D,
    ) -> windows::core::Result<()> {
        let (mut input, mut output) = (D3D11_TEXTURE2D_DESC::default(), D3D11_TEXTURE2D_DESC::default());
        src.GetDesc(&mut input);
        dst.GetDesc(&mut output);
        if input.Format != DXGI_FORMAT_NV12
            || !matches!(output.Format, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM)
            || input.Width != output.Width || input.Height != output.Height
            || [input, output].iter().any(|d| d.ArraySize != 1 || d.MipLevels != 1 || d.SampleDesc.Count != 1)
            || &immediate.GetDevice()? != device || &src.GetDevice()? != device || &dst.GetDevice()? != device
        {
            return Err(INVALID.into());
        }
        let mut planes = [None, None];
        for (plane, format) in planes.iter_mut().zip([DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM]) {
            let desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: format, ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1 },
                },
            };
            device.CreateShaderResourceView(src, Some(&desc), Some(plane))?;
        }
        let mut target = None;
        device.CreateRenderTargetView(dst, None, Some(&mut target))?;
        let ctx = self.record.lock().unwrap_or_else(|e| e.into_inner());
        ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx.VSSetShader(&self.vs, None);
        ctx.PSSetShader(&self.ps, None);
        ctx.PSSetShaderResources(0, Some(&planes));
        ctx.RSSetViewports(Some(&[D3D11_VIEWPORT {
            Width: output.Width as f32, Height: output.Height as f32, MaxDepth: 1.0, ..Default::default()
        }]));
        ctx.OMSetRenderTargets(Some(&[target]), None);
        ctx.Draw(3, 0);
        let mut list = None;
        ctx.FinishCommandList(false, Some(&mut list))?;
        immediate.ExecuteCommandList(&list.ok_or(E_FAIL)?, true);
        Ok(())
    }
}

#[repr(C)]
struct Converter {
    vtbl: *const [usize; 4],
    refs: AtomicU32,
    device: ID3D11Device,
    pipeline: Pipeline,
}

pub(crate) unsafe extern "system" fn MFCreateNV12ToRGB32ConverterX(
    device: *mut c_void, options: *const c_void, out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = ptr::null_mut();
    if device.is_null() { return E_POINTER; }
    if !options.is_null() || *device.cast::<*const [usize; 90]>() != device_x_vtbl() {
        return E_INVALIDARG;
    }
    let raw = unwrap_pc_device(device);
    let Some(dev) = ID3D11Device::from_raw_borrowed(&raw) else { return E_INVALIDARG };
    let pipeline = match Pipeline::new(dev) {
        Ok(p) => p,
        Err(e) => {
            crate::xlog_warn!("mfplat: could not initialize NV12 conversion: {e}");
            return e.code().0;
        }
    };
    static TABLE: OnceLock<[usize; 4]> = OnceLock::new();
    let vtbl = TABLE.get_or_init(|| [query as usize, add_ref as usize, release as usize, transform as usize]);
    *out = Box::into_raw(Box::new(Converter {
        vtbl, refs: AtomicU32::new(1), device: dev.clone(), pipeline,
    })).cast();
    S_OK
}

unsafe extern "system" fn query(this: *mut Converter, iid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = ptr::null_mut();
    if iid.is_null() { return E_POINTER; }
    if *iid != IID_IUNKNOWN { return E_NOINTERFACE; }
    add_ref(this);
    *out = this.cast();
    S_OK
}

unsafe extern "system" fn add_ref(this: *mut Converter) -> u32 {
    (*this).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn release(this: *mut Converter) -> u32 {
    let count = (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if count == 0 { drop(Box::from_raw(this)); }
    count
}

unsafe extern "system" fn transform(
    this: *mut Converter, context: *mut c_void,
    src: *mut c_void, src_sub: u32, src_rect: *const c_void,
    dst: *mut c_void, dst_sub: u32, dst_rect: *const c_void,
) -> HRESULT {
    if context.is_null() || src.is_null() || dst.is_null() { return E_POINTER; }
    let table = *context.cast::<*const [usize; CTX_VTBL_LEN]>();
    if (table != context_x_vtbl() && table != context_x_vtbl_v2()) || ctx_recorder(context).is_some()
        || src_sub != 0 || dst_sub != 0 || !src_rect.is_null() || !dst_rect.is_null()
    {
        return E_INVALIDARG;
    }
    let raw = ctx_inner(context);
    let Some(immediate) = ID3D11DeviceContext::from_raw_borrowed(&raw) else { return E_INVALIDARG };
    let texture = |p| -> windows::core::Result<ID3D11Texture2D> {
        let resource = unwrap_pc_child(p);
        windows_core::IUnknown::from_raw_borrowed(&resource).ok_or(INVALID)?.cast()
    };
    let converter = &*this;
    let result = texture(src).and_then(|input| {
        converter.pipeline.render(&converter.device, immediate, &input, &texture(dst)?)
    });
    match result {
        Ok(()) => {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| crate::xlog_info!("mfplat: submitted NV12 to RGB32 conversion on D3D11"));
            S_OK
        }
        Err(e) => {
            crate::xlog_warn!("mfplat: NV12 conversion failed: {e}");
            e.code().0
        }
    }
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests;

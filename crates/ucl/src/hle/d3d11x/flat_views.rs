//! Compute shaders that declare a 3D texture view but get a view of a 2D texture.
//!
//! The console's image descriptor carries the texture type, so one shader can write to either.
//! A PC driver drops the writes if the bound view isn't of the declared type. For these
//! shaders a variant that declares a 2D texture takes over while such a view is bound.

use std::ffi::c_void;
use windows::core::{Interface, GUID};
use windows::Win32::Graphics::Direct3D11::*;

use crate::hle::d3d11x_dxbc::rewrite_volume_views;

/// The host shader owns its variant, and the variant holds a bit for each changed view.
const VARIANT: GUID = GUID::from_u128(0x7d1f0c52_93a4_4b0e_a6c8_51b2f0e9d734);
const SLOTS: GUID = GUID::from_u128(0x2be6a4c1_5d08_4f97_8e13_c07a9d6b42f5);

/// Prepares the variant of a new host compute shader made from `code`.
pub(super) unsafe fn attach(pc_dev: *mut c_void, pc_shader: *mut c_void, code: &[u8]) {
    let Some((patched, slots)) = rewrite_volume_views(code) else { return };
    let (Some(dev), Some(shader)) =
        (ID3D11Device::from_raw_borrowed(&pc_dev), ID3D11ComputeShader::from_raw_borrowed(&pc_shader))
    else {
        return;
    };
    let mut variant = None;
    if let Err(e) = dev.CreateComputeShader(&patched, None, Some(&mut variant)) {
        crate::xlog_warn!("d3d11x: no 2D variant of a compute shader (len={}): {e}", code.len());
        return;
    }
    let Some(variant) = variant else { return };
    if variant.SetPrivateData(&SLOTS, 1, Some((&raw const slots).cast())).is_ok() {
        let _ = shader.SetPrivateDataInterface(&VARIANT, &variant);
    }
}

/// The variant to use with the views bound now.
unsafe fn variant_for(ctx: &ID3D11DeviceContext, shader: &ID3D11ComputeShader) -> Option<ID3D11ComputeShader> {
    let mut raw: *mut c_void = std::ptr::null_mut();
    let mut size = size_of::<*mut c_void>() as u32;
    shader.GetPrivateData(&VARIANT, &mut size, Some((&raw mut raw).cast())).ok()?;
    if raw.is_null() { return None; }
    let variant = ID3D11ComputeShader::from_raw(raw);
    let mut slots = 0u8;
    let mut size = 1;
    variant.GetPrivateData(&SLOTS, &mut size, Some((&raw mut slots).cast())).ok()?;
    let mut views: [Option<ID3D11UnorderedAccessView>; 8] = Default::default();
    ctx.CSGetUnorderedAccessViews(0, Some(&mut views));
    let mut flat = false;
    for (_, view) in views.iter().enumerate().filter(|(slot, _)| slots >> slot & 1 != 0) {
        let Some(view) = view else { continue };
        let mut desc = D3D11_UNORDERED_ACCESS_VIEW_DESC::default();
        view.GetDesc(&mut desc);
        if desc.ViewDimension != D3D11_UAV_DIMENSION_TEXTURE2D { return None; }
        flat = true;
    }
    flat.then_some(variant)
}

/// Runs `dispatch` with the shader that fits the bound views.
pub(super) unsafe fn with_fitting_shader(inner: *mut c_void, dispatch: impl FnOnce()) {
    let mut shader = None;
    let ctx = ID3D11DeviceContext::from_raw_borrowed(&inner);
    if let Some(ctx) = ctx {
        ctx.CSGetShader(&mut shader, None, None);
    }
    let changed = ctx.zip(shader.as_ref()).and_then(|(ctx, shader)| Some((ctx, variant_for(ctx, shader)?)));
    if let Some((ctx, variant)) = &changed { ctx.CSSetShader(variant, None); }
    dispatch();
    if let Some((ctx, _)) = changed { ctx.CSSetShader(shader.as_ref(), None); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic;
    use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_11_0};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};

    #[test]
    fn volume_shader_writes_to_the_texture_that_is_bound() {
        let src = "RWTexture3D<uint> dst : register(u1);
            [numthreads(4, 4, 1)] void main(uint3 id : SV_DispatchThreadID) { dst[id] = id.y * 4 + id.x + 1; }";
        let code = compile_fxc_dynamic(src, "cs_5_0").unwrap();
        unsafe {
            let (mut device, mut context) = (None, None);
            if D3D11CreateDevice(
                None, D3D_DRIVER_TYPE_WARP, Default::default(), Default::default(),
                Some(&[D3D_FEATURE_LEVEL_11_0]), D3D11_SDK_VERSION, Some(&mut device), None, Some(&mut context),
            ).is_err() {
                return crate::gpu::recomp::runner::skip_test("D3D11 WARP unavailable");
            }
            let (device, ctx) = (device.unwrap(), context.unwrap());
            let mut shader = None;
            device.CreateComputeShader(&code, None, Some(&mut shader)).unwrap();
            let shader = shader.unwrap();
            attach(device.as_raw(), shader.as_raw(), &code);

            let bind = D3D11_BIND_UNORDERED_ACCESS.0 as u32;
            let flat = |usage, bind, access| {
                let desc = D3D11_TEXTURE2D_DESC {
                    Width: 4, Height: 4, MipLevels: 1, ArraySize: 1, Format: DXGI_FORMAT_R32_UINT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Usage: usage, BindFlags: bind, CPUAccessFlags: access, ..Default::default()
                };
                let mut tex = None;
                device.CreateTexture2D(&desc, None, Some(&mut tex)).unwrap();
                tex.unwrap()
            };
            let volume = |usage, bind, access| {
                let desc = D3D11_TEXTURE3D_DESC {
                    Width: 4, Height: 4, Depth: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_UINT,
                    Usage: usage, BindFlags: bind, CPUAccessFlags: access, ..Default::default()
                };
                let mut tex = None;
                device.CreateTexture3D(&desc, None, Some(&mut tex)).unwrap();
                tex.unwrap()
            };
            let read = D3D11_CPU_ACCESS_READ.0 as u32;
            let targets: [(ID3D11Resource, ID3D11Resource); 2] = [
                (flat(D3D11_USAGE_DEFAULT, bind, 0).into(), flat(D3D11_USAGE_STAGING, 0, read).into()),
                (volume(D3D11_USAGE_DEFAULT, bind, 0).into(), volume(D3D11_USAGE_STAGING, 0, read).into()),
            ];
            ctx.CSSetShader(&shader, None);
            for (target, staging) in &targets {
                let mut view = None;
                device.CreateUnorderedAccessView(target, None, Some(&mut view)).unwrap();
                ctx.CSSetUnorderedAccessViews(1, 1, Some(&view), None);
                with_fitting_shader(ctx.as_raw(), || ctx.Dispatch(1, 1, 1));
                let mut bound = None;
                ctx.CSGetShader(&mut bound, None, None);
                assert_eq!(bound.as_ref(), Some(&shader), "the title's shader must stay bound");
                ctx.CopyResource(staging, target);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                ctx.Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).unwrap();
                let texel = |i: usize| {
                    mapped.pData.cast::<u8>().add(i / 4 * mapped.RowPitch as usize).cast::<u32>().add(i % 4).read()
                };
                let got: [u32; 16] = std::array::from_fn(texel);
                ctx.Unmap(staging, 0);
                assert_eq!(got, std::array::from_fn(|i| i as u32 + 1));
            }
            // Without a view, or without a shader, the dispatch still runs once.
            let mut runs = 0;
            ctx.CSSetUnorderedAccessViews(1, 1, Some(&None), None);
            with_fitting_shader(ctx.as_raw(), || runs += 1);
            ctx.CSSetShader(None, None);
            with_fitting_shader(ctx.as_raw(), || runs += 1);
            with_fitting_shader(std::ptr::null_mut(), || runs += 1);
            assert_eq!(runs, 3);
        }
    }
}

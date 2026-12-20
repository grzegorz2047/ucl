//! Expanded HTILE input for Xbox One compute resolves of an unbound MSAA depth surface.
//!
//! The PC driver exposes the depth and stencil planes as ordinary multisample SRVs.
//! It does not populate the guest's raw HTILE allocation or its aliased depth views.
//! A zero ZMask would signal a cleared tile even where geometry has written depth.

use std::ffi::c_void;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::{D3D_SRV_DIMENSION_BUFFEREX, D3D_SRV_DIMENSION_TEXTURE2DMS};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{D3D11ContextXObj, D3D11ContextXV2Obj};

type Inputs = [Option<ID3D11ShaderResourceView>; 3];

// One DWORD per 8x8 tile. ZMask 15 and SMem 2 select uncompressed samples.
const EXPANDED: u32 = 0xf | (2 << 8);

#[derive(Default)]
pub(super) struct State {
    pending: Option<ID3D11DepthStencilView>,
    metadata: Option<(u32, ID3D11ShaderResourceView)>,
}

fn tile_words(groups: [u32; 3], width: u32, height: u32) -> Option<u32> {
    let [x, y, z] = groups;
    if z != 1 || x == 0 || y == 0 || width > 16384 || height > 16384
        || x != width.div_ceil(8) || y != height.div_ceil(8)
    {
        return None;
    }
    Some((x * y).next_multiple_of(1024))
}

unsafe fn raw_words(desc: &D3D11_SHADER_RESOURCE_VIEW_DESC) -> Option<u32> {
    if desc.Format != DXGI_FORMAT_R32_TYPELESS || desc.ViewDimension != D3D_SRV_DIMENSION_BUFFEREX {
        return None;
    }
    let b = desc.Anonymous.BufferEx;
    (b.FirstElement == 0 && b.Flags == D3D11_BUFFEREX_SRV_FLAG_RAW.0 as u32).then_some(b.NumElements)
}

unsafe fn texture(res: &ID3D11Resource) -> Option<D3D11_TEXTURE2D_DESC> {
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    res.cast::<ID3D11Texture2D>().ok()?.GetDesc(&mut desc);
    Some(desc)
}

unsafe fn view(dev: &ID3D11Device, res: &ID3D11Resource, desc: &D3D11_SHADER_RESOURCE_VIEW_DESC)
    -> Option<ID3D11ShaderResourceView>
{
    let mut result = None;
    dev.CreateShaderResourceView(res, Some(desc), Some(&mut result)).ok()?;
    result
}

impl State {
    unsafe fn unbind(&mut self, ctx: &ID3D11DeviceContext) {
        self.pending = None;
        ctx.OMGetRenderTargets(None, Some(&mut self.pending));
    }

    unsafe fn expanded(&mut self, dev: &ID3D11Device, words: u32, desc: &D3D11_SHADER_RESOURCE_VIEW_DESC)
        -> Option<ID3D11ShaderResourceView>
    {
        if let Some((size, srv)) = &self.metadata {
            if *size == words { return Some(srv.clone()); }
        }
        let data = vec![EXPANDED; words as usize];
        let bd = D3D11_BUFFER_DESC {
            ByteWidth: words * 4,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            MiscFlags: D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0 as u32,
            Usage: D3D11_USAGE_IMMUTABLE,
            ..Default::default()
        };
        let init = D3D11_SUBRESOURCE_DATA { pSysMem: data.as_ptr().cast(), ..Default::default() };
        let mut buf = None;
        dev.CreateBuffer(&bd, Some(&init), Some(&mut buf)).ok()?;
        let srv = view(dev, &buf?.cast().ok()?, desc)?;
        self.metadata = Some((words, srv.clone()));
        Some(srv)
    }

    unsafe fn prepare(&mut self, ctx: &ID3D11DeviceContext, groups: [u32; 3]) -> Option<Inputs> {
        // Only the first dispatch following a complete OM unbind can consume this snapshot.
        let source = self.pending.take()?.GetResource().ok()?;
        let td = texture(&source)?;
        let words = tile_words(groups, td.Width, td.Height)?;
        if td.Format != DXGI_FORMAT_R32G8X24_TYPELESS || td.SampleDesc.Count != 2 || td.ArraySize != 1
            || td.BindFlags & D3D11_BIND_SHADER_RESOURCE.0 as u32 == 0
        {
            return None;
        }
        // Require the complete compression table, metadata, paired depth/stencil SRVs
        // and matching single-sample depth/stencil outputs. Leave other passes alone.
        let mut inputs = [None, None, None, None];
        ctx.CSGetShaderResources(0, Some(&mut inputs));
        let mut sd = [D3D11_SHADER_RESOURCE_VIEW_DESC::default(); 4];
        for (slot, desc) in inputs.iter().zip(&mut sd) {
            slot.as_ref()?.GetDesc(desc);
        }
        if raw_words(&sd[0])? != 1024 || raw_words(&sd[1])? != words
            || sd[2].ViewDimension != D3D_SRV_DIMENSION_TEXTURE2DMS
            || sd[3].ViewDimension != D3D_SRV_DIMENSION_TEXTURE2DMS
            || sd[2].Format != DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
            || sd[3].Format != DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
        {
            return None;
        }
        let [_, mask, depth, stencil] = inputs;
        let alias = depth.as_ref()?.GetResource().ok()?;
        let other = texture(&alias)?;
        if alias != stencil.as_ref()?.GetResource().ok()? || other.Width != td.Width
            || other.Height != td.Height || other.Format != td.Format
            || other.SampleDesc != td.SampleDesc || other.ArraySize != td.ArraySize
        {
            return None;
        }
        let mut outputs = [None, None];
        ctx.CSGetUnorderedAccessViews(0, Some(&mut outputs));
        for (out, format) in outputs.iter().zip([DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R8_UINT]) {
            let out = out.as_ref()?;
            let mut desc = D3D11_UNORDERED_ACCESS_VIEW_DESC::default();
            out.GetDesc(&mut desc);
            if desc.ViewDimension != D3D11_UAV_DIMENSION_TEXTURE2D || desc.Format != format
                || desc.Anonymous.Texture2D.MipSlice != 0
            {
                return None;
            }
            let target = texture(&out.GetResource().ok()?)?;
            if target.Width != td.Width || target.Height != td.Height { return None; }
        }
        let dev = ctx.GetDevice().ok()?;
        let replacement = [
            Some(self.expanded(&dev, words, &sd[1])?),
            Some(view(&dev, &source, &sd[2])?),
            Some(view(&dev, &source, &sd[3])?),
        ];
        ctx.CSSetShaderResources(1, Some(&replacement));
        Some([mask, depth, stencil])
    }
}

pub(super) unsafe fn targets(
    this: *mut c_void, inner: *mut c_void, n: usize, rt: *const *mut c_void, ds: *mut c_void,
) {
    if n == D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL as usize { return; }
    if (*(this as *const D3D11ContextXObj)).abi_v2 != 1 { return; }
    let state = &mut (*(this as *mut D3D11ContextXV2Obj)).htile;
    state.pending = None;
    if ds.is_null() && n <= 8 && (0..n).all(|i| rt.is_null() || (*rt.add(i)).is_null()) {
        if let Some(ctx) = ID3D11DeviceContext::from_raw_borrowed(&inner) {
            state.unbind(ctx);
        }
    }
}

// An indirect dispatch consumes the opportunity to resolve, but its group
// counts are unavailable here. Never reuse that depth on a later dispatch.
pub(super) unsafe fn discard_pending(this: *mut c_void) {
    if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
        (*(this as *mut D3D11ContextXV2Obj)).htile.pending = None;
    }
}

pub(super) unsafe fn dispatch(this: *mut c_void, inner: *mut c_void, x: u32, y: u32, z: u32) {
    let Some(ctx) = ID3D11DeviceContext::from_raw_borrowed(&inner) else { return };
    let restore = if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
        (*(this as *mut D3D11ContextXV2Obj)).htile.prepare(ctx, [x, y, z])
    } else {
        None
    };
    ctx.Dispatch(x, y, z);
    if let Some(views) = restore {
        ctx.CSSetShaderResources(1, Some(&views));
    }
}

#[cfg(test)]
mod tests;

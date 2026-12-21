use super::Pipeline;
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_11_0, D3D_SRV_DIMENSION_TEXTURE2D,
};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::*;

#[test]
fn factory_clears_the_result_on_failure() {
    let mut out = std::ptr::dangling_mut();
    let hr = unsafe {
        super::MFCreateNV12ToRGB32ConverterX(std::ptr::null_mut(), std::ptr::null(), &mut out)
    };
    assert_eq!(hr, super::E_POINTER);
    assert!(out.is_null());
}

#[test]
fn nv12_renders_limited_range_black_white_and_red_to_rgba() {
    unsafe {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: 64, Height: 64, MipLevels: 1, ArraySize: 1, Format: DXGI_FORMAT_NV12,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32, ..Default::default()
        };
        let device_with_nv12 = |driver| {
            let (mut device, mut context) = (None, None);
            D3D11CreateDevice(
                None, driver, Default::default(), Default::default(), Some(&[D3D_FEATURE_LEVEL_11_0]),
                D3D11_SDK_VERSION, Some(&mut device), None, Some(&mut context),
            ).ok()?;
            let device = device?;
            let mut src = None;
            device.CreateTexture2D(&desc, None, Some(&mut src)).ok()?;
            let src = src?;
            for format in [DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM] {
                let view = D3D11_SHADER_RESOURCE_VIEW_DESC {
                    Format: format, ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D11_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1 },
                    },
                };
                let mut plane = None;
                device.CreateShaderResourceView(&src, Some(&view), Some(&mut plane)).ok()?;
            }
            Some((device, context?, src))
        };
        let Some((device, ctx, src)) = device_with_nv12(D3D_DRIVER_TYPE_HARDWARE)
            .or_else(|| device_with_nv12(D3D_DRIVER_TYPE_WARP)) else {
            return crate::gpu::recomp::runner::skip_test("D3D11 NV12 plane views unavailable");
        };

        // Pad both planes. The upper half is black and white, the lower half BT.709 red.
        const PITCH: usize = 96;
        let mut pixels = [0u8; PITCH * 96];
        for (y, row) in pixels.chunks_exact_mut(PITCH).enumerate() {
            match y {
                0..32 => { row[..32].fill(16); row[32..64].fill(235); }
                32..64 => row[..64].fill(63),
                64..80 => row[..64].fill(128),
                _ => row[..64].chunks_exact_mut(2).for_each(|uv| uv.copy_from_slice(&[102, 240])),
            }
        }
        ctx.UpdateSubresource(&src, 0, None, pixels.as_ptr().cast(), PITCH as u32, 0);
        let output = D3D11_TEXTURE2D_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            BindFlags: (D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE).0 as u32, ..desc
        };
        let mut dst = None;
        device.CreateTexture2D(&output, None, Some(&mut dst)).unwrap();
        let dst = dst.unwrap();
        Pipeline::new(&device).unwrap().render(&device, &ctx, &src, &dst).unwrap();
        let readback = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING, BindFlags: 0, CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32, ..output
        };
        let mut staging = None;
        device.CreateTexture2D(&readback, None, Some(&mut staging)).unwrap();
        let staging = staging.unwrap();
        ctx.CopyResource(&staging, &dst);
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        ctx.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).unwrap();
        let pixel = |x: usize, y: usize| {
            mapped.pData.byte_add(y * mapped.RowPitch as usize + 4 * x).cast::<[u8; 4]>().read()
        };
        let (black, white, red) = (pixel(16, 16), pixel(48, 16), pixel(32, 48));
        ctx.Unmap(&staging, 0);
        assert!(black[..3].iter().all(|&v| v <= 2) && black[3] == 255, "black: {black:?}");
        assert!(white.iter().all(|&v| v >= 253), "white: {white:?}");
        assert!(red[0] >= 230 && red[1] <= 5 && red[2] <= 5 && red[3] == 255, "red: {red:?}");
    }
}

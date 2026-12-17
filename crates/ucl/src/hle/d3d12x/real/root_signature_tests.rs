#![cfg(feature = "t-d3d12x-real")]
use super::*;

/// A DXBC-wrapped root signature carrying Xbox high-bit flags (`0x0300_0000`:
/// `FORCE_MEMORY_BASED_ABI | FORCE_COMPUTE_2_SPILL_AREA`) is rejected by PC
/// `CreateRootSignature`, so `dev_create_root_signature` strips those flags and recomputes the
/// DXBC digest instead of substituting an empty root signature, while preserving the original
/// `FORCE_MEMORY_BASED_ABI` flag for `console_list`'s layout. On WARP.
#[test]
fn dev_create_root_signature_strips_xbox_flags_and_keeps_parameters() {
    let mut dev: Option<ID3D12Device> = None;
    unsafe {
        let Ok(warp) = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) else {
            return crate::gpu::recomp::runner::skip_test("no WARP adapter");
        };
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            return crate::gpu::recomp::runner::skip_test("no WARP device");
        }
        let Some(dev) = dev else { return crate::gpu::recomp::runner::skip_test("no WARP device") };
        adopt(dev.as_raw(), Kind::Device);

        let param = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 4 },
            },
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: 1,
            pParameters: &param,
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut ser = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut ser, None).expect("serialize root sig");
        let b = ser.expect("blob");
        let mut xbox_blob = std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()).to_vec();
        let parts = crate::gpu::shader::container_parts(&xbox_blob).expect("DXBC container");
        let rts0 = parts.into_iter().find(|p| p.fourcc == "RTS0").expect("RTS0 chunk");
        let foff = rts0.offset + 20;
        let orig_flags = u32::from_le_bytes(xbox_blob[foff..foff + 4].try_into().unwrap());
        xbox_blob[foff..foff + 4].copy_from_slice(&(orig_flags | 0x0300_0000).to_le_bytes());
        let digest = crate::gpu::dxil::container::hash(&xbox_blob[20..]);
        xbox_blob[4..20].copy_from_slice(&digest);

        // Prove unhooked PC CreateRootSignature itself rejects the Xbox flags.
        let riid = &ID3D12RootSignature::IID as *const windows::core::GUID as *const GUID;
        type CreateRsFn = unsafe extern "system" fn(*mut c_void, u32, *const c_void, usize, *const GUID, *mut *mut c_void) -> HRESULT;
        let raw_create_rs: CreateRsFn = std::mem::transmute(orig_fn(dev.as_raw(), slot_of(dev.as_raw(), "CreateRootSignature")));
        let mut raw_out = std::ptr::null_mut();
        let raw_hr = raw_create_rs(dev.as_raw(), 0, xbox_blob.as_ptr() as *const c_void, xbox_blob.len(), riid, &mut raw_out);
        assert!(raw_hr < 0 && raw_out.is_null(), "unhooked PC D3D12 must reject Xbox high-bit root signature flags, got {raw_hr:#x}");

        // dev_create_root_signature strips the Xbox flags and creates the real root signature.
        let mut out = std::ptr::null_mut();
        let hr = dev_create_root_signature(dev.as_raw(), 0, xbox_blob.as_ptr() as *const c_void, xbox_blob.len(), riid, &mut out);
        assert!(hr >= 0 && !out.is_null(), "dev_create_root_signature failed: {hr:#x}");
        let rs = ID3D12RootSignature::from_raw(out);

        // Prove the returned root signature kept parameter 0 (not the empty fallback).
        let args = [
            D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                    Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                        RootParameterIndex: 0,
                        DestOffsetIn32BitValues: 0,
                        Num32BitValuesToSet: 4,
                    },
                },
            },
            D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
                ..Default::default()
            },
        ];
        let cs_desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 28,
            NumArgumentDescs: args.len() as u32,
            pArgumentDescs: args.as_ptr(),
            NodeMask: 0,
        };
        let mut cmd_sig: Option<ID3D12CommandSignature> = None;
        dev.CreateCommandSignature(&cs_desc, &rs, &mut cmd_sig)
            .expect("real root signature must keep parameter 0 for CreateCommandSignature");

        // And console_list saw the original FORCE_MEMORY_BASED_ABI flag -> inline == 0.
        let layout = super::super::console_list::layout_of(rs.as_raw() as usize).expect("recorded layout");
        assert_eq!((layout.size, layout.inline, layout.inline_gfx, layout.inline_ms), (16, 0, 0, 0));
    }
}

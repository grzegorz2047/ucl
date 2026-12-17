#![cfg(feature = "t-d3d12x-misc")]
use super::*;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

#[test]
fn rejected_create_shader_cache_session_falls_back_to_working_in_memory_session() {
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        if !super::super::real::is_adopted(dev.as_raw()) {
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
        }
        let dev9: ID3D12Device9 = match dev.cast() {
            Ok(d) => d,
            Err(_) => return crate::gpu::recomp::runner::skip_test("no GPU"),
        };
        // Bogus flags cause native D3D12 CreateShaderCacheSession to fail with E_INVALIDARG
        // (matching the vkd3d-proton failure in #1108); the hook falls back to an in-memory session.
        let id = GUID::from_u128(0xa1b2c3d4_e5f6_4789_8abc_def012345678);
        let desc = D3D12_SHADER_CACHE_SESSION_DESC {
            Identifier: id,
            Mode: D3D12_SHADER_CACHE_MODE_DISK,
            Flags: D3D12_SHADER_CACHE_FLAGS(0x4000_0000),
            MaximumInMemoryCacheSizeBytes: 1024,
            MaximumInMemoryCacheEntries: 16,
            MaximumValueFileSizeBytes: 4096,
            Version: 7,
        };
        let mut session: Option<ID3D12ShaderCacheSession> = None;
        dev9.CreateShaderCacheSession(&desc, &mut session).expect("fallback session succeeds");
        let session = session.unwrap();
        let got = session.GetDesc();
        assert_eq!(got.Identifier, id);
        assert_eq!(got.Version, 7);

        // Missing entry returns DXGI_ERROR_NOT_FOUND.
        let key = b"pso-key-1";
        let mut sz = 0u32;
        let miss = session.FindValue(key.as_ptr() as *const c_void, key.len() as u32, std::ptr::null_mut(), &mut sz);
        assert_eq!(miss.unwrap_err().code().0, DXGI_ERROR_NOT_FOUND);

        // StoreValue + two-call FindValue (size query, small buffer, full readback).
        let blob = b"cached-dxil-payload";
        session.StoreValue(key.as_ptr() as *const c_void, key.len() as u32, blob.as_ptr() as *const c_void, blob.len() as u32).unwrap();
        session.FindValue(key.as_ptr() as *const c_void, key.len() as u32, std::ptr::null_mut(), &mut sz).unwrap();
        assert_eq!(sz, blob.len() as u32);

        let mut small = [0u8; 4];
        let mut small_sz = small.len() as u32;
        let too_small = session.FindValue(key.as_ptr() as *const c_void, key.len() as u32, small.as_mut_ptr() as *mut c_void, &mut small_sz);
        assert_eq!(too_small.unwrap_err().code().0, E_NOT_SUFFICIENT_BUFFER);
        assert_eq!(small_sz, blob.len() as u32);

        let mut out = vec![0u8; sz as usize];
        session.FindValue(key.as_ptr() as *const c_void, key.len() as u32, out.as_mut_ptr() as *mut c_void, &mut sz).unwrap();
        assert_eq!(out, blob);

        // GetDevice returns the parent device; SetDeleteOnDestroy drops the disk-mode store on Release.
        let mut parent: Option<ID3D12Device> = None;
        session.GetDevice(&mut parent).unwrap();
        assert_eq!(parent.unwrap().as_raw(), dev.as_raw());

        session.SetDeleteOnDestroy();
        drop(session);
        assert!(!disk_stores().lock().unwrap().contains_key(&(id.to_u128(), 7)));
    }
}

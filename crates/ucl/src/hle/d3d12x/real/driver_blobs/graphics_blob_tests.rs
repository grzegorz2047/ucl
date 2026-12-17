#![cfg(feature = "t-d3d12x-real")]
use super::*;

#[test]
fn classic_depth_bounds_record_preserves_native_state_and_cache_identity() {
    let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_GREATER;
    d.DepthStencilState.StencilReadMask = 0x5a;
    let stream = depth_bounds_stream(&d);
    let fields = stream_subobjects(&stream.0).unwrap();
    let (_, bytes) = fields.iter().find(|(ty, _)| *ty == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32).unwrap();
    let state = unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast::<D3D12_DEPTH_STENCIL_DESC1>()) };
    assert!(state.DepthBoundsTestEnable.as_bool());
    assert_eq!(state.DepthFunc, d.DepthStencilState.DepthFunc);
    assert_eq!(state.StencilReadMask, 0x5a);
    let key = (123, 456);
    assert_eq!(depth_bounds_key(key, false), key);
    assert_ne!(depth_bounds_key(key, true), key);
}

#[test]
fn graphics_blob_key_tracks_shaders_samplers_and_state() {
    unsafe {
        let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
        d.NumRenderTargets = 1;
        d.RTVFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        d.SampleDesc.Count = 1;
        let vs = b"vs-dxil-1";
        let ps = b"ps-dxil-1";
        let k0 = graphics_blob_key(&d, vs, Some(ps), None, &[]);
        assert_eq!(k0, graphics_blob_key(&d, vs, Some(ps), None, &[]));
        assert_ne!(k0, graphics_blob_key(&d, b"vs-dxil-2", Some(ps), None, &[]));
        assert_ne!(k0, graphics_blob_key(&d, vs, None, None, &[]));
        assert_ne!(k0, graphics_blob_key(&d, vs, Some(ps), Some(b"gs"), &[]));
        assert_ne!(k0, graphics_blob_key(&d, vs, Some(ps), None, &[([1, 2, 3, 4], false)]));
        let mut d2 = d;
        d2.RTVFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT;
        assert_ne!(k0, graphics_blob_key(&d2, vs, Some(ps), None, &[]));
    }
}

#[test]
fn graphics_blob_cache_skips_pointer_backed_stream_output() {
    let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    assert!(graphics_blob_cacheable(true, &d, false));
    assert!(!graphics_blob_cacheable(false, &d, false));
    d.StreamOutput.NumEntries = 1;
    assert!(!graphics_blob_cacheable(true, &d, false));
    d.StreamOutput.NumEntries = 0;
    d.StreamOutput.NumStrides = 1;
    assert!(!graphics_blob_cacheable(true, &d, false));
    d.StreamOutput.NumStrides = 0;
    d.GS.BytecodeLength = 4;
    assert!(!graphics_blob_cacheable(true, &d, false), "an unreadable native GS has no safe key");
    assert!(graphics_blob_cacheable(true, &d, true));
}

#[test]
fn graphics_blob_key_ignores_struct_padding_bytes() {
    unsafe {
        let mut a: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::mem::zeroed();
        let mut b: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::mem::zeroed();
        // Fill every byte of DepthStencilState and BlendState with distinct poison patterns,
        // then populate every semantic field identically so only padding bytes differ.
        std::ptr::write_bytes(&mut a.DepthStencilState as *mut _ as *mut u8, 0xAA, std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC>());
        std::ptr::write_bytes(&mut b.DepthStencilState as *mut _ as *mut u8, 0x55, std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC>());
        std::ptr::write_bytes(&mut a.BlendState as *mut _ as *mut u8, 0xAA, std::mem::size_of::<D3D12_BLEND_DESC>());
        std::ptr::write_bytes(&mut b.BlendState as *mut _ as *mut u8, 0x55, std::mem::size_of::<D3D12_BLEND_DESC>());

        for d in [&mut a, &mut b] {
            d.DepthStencilState.DepthEnable = true.into();
            d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
            d.DepthStencilState.StencilEnable = false.into();
            d.DepthStencilState.StencilReadMask = 0xFF;
            d.DepthStencilState.StencilWriteMask = 0xFF;
            d.DepthStencilState.FrontFace = D3D12_DEPTH_STENCILOP_DESC::default();
            d.DepthStencilState.BackFace = D3D12_DEPTH_STENCILOP_DESC::default();
            d.BlendState.AlphaToCoverageEnable = false.into();
            d.BlendState.IndependentBlendEnable = false.into();
            for rt in &mut d.BlendState.RenderTarget {
                rt.BlendEnable = false.into();
                rt.LogicOpEnable = false.into();
                rt.SrcBlend = D3D12_BLEND_ONE;
                rt.DestBlend = D3D12_BLEND_ZERO;
                rt.BlendOp = D3D12_BLEND_OP_ADD;
                rt.SrcBlendAlpha = D3D12_BLEND_ONE;
                rt.DestBlendAlpha = D3D12_BLEND_ZERO;
                rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                rt.LogicOp = D3D12_LOGIC_OP_NOOP;
                rt.RenderTargetWriteMask = 0xF;
            }
        }
        let ka = graphics_blob_key(&a, b"vs", Some(b"ps"), None, &[]);
        let kb = graphics_blob_key(&b, b"vs", Some(b"ps"), None, &[]);
        assert_eq!(ka, kb, "padding bytes must not affect graphics_blob_key");

        b.DepthStencilState.StencilWriteMask = 0x7F;
        assert_ne!(ka, graphics_blob_key(&b, b"vs", Some(b"ps"), None, &[]));
    }
}

#[test]
fn stale_cached_graphics_blob_preserves_rect_list_gs_on_retry() {
    const E_INVALIDARG: HRESULT = -2147024809;
    let gs = [1u8; 16];
    let blob = [0xABu8; 32];
    let mut copy = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    copy.GS = bytecode(&gs);
    let mut stale_evicted = 0usize;
    let mut attempts = Vec::new();
    let build = create_graphics_pso_cached(
        &mut copy,
        Some(&blob),
        true,
        |hr| {
            assert_eq!(hr, E_INVALIDARG);
            stale_evicted += 1;
        },
        |label, has_cached, f| {
            let hr = f();
            attempts.push((label.to_string(), has_cached, hr));
            (hr, std::time::Duration::from_millis(if has_cached { 300 } else { 2 }))
        },
        |c| {
            // Driver rejects the stale CachedPSO, and accepts the fresh compile with rect GS intact.
            if !c.CachedPSO.pCachedBlob.is_null() {
                E_INVALIDARG
            } else if !c.GS.pShaderBytecode.is_null() {
                0
            } else {
                E_INVALIDARG
            }
        },
    );
    assert_eq!(build.hr, 0);
    assert_eq!(stale_evicted, 1);
    assert!(!build.reused);
    assert!(build.cache_eligible, "fresh compile with rect GS intact should be cached");
    assert_eq!(build.built_in_driver, std::time::Duration::from_millis(2),
        "a rejected cache lookup must not make a fast fresh build eligible for persistence");
    assert!(!copy.GS.pShaderBytecode.is_null(), "stale cached blob must not strip rect GS");
    assert!(copy.CachedPSO.pCachedBlob.is_null());
    assert_eq!(attempts.len(), 2);
    assert_eq!((attempts[0].0.as_str(), attempts[0].1, attempts[0].2), ("graphics", true, E_INVALIDARG));
    assert_eq!((attempts[1].0.as_str(), attempts[1].1, attempts[1].2), ("graphics retry", false, 0));
}

#[test]
fn rect_list_gs_fallback_does_not_cache_under_with_gs_key() {
    const E_INVALIDARG: HRESULT = -2147024809;
    let gs = [2u8; 16];
    let mut copy = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    copy.GS = bytecode(&gs);
    let mut calls = 0usize;
    let build = create_graphics_pso_cached(
        &mut copy,
        None,
        true,
        |_| panic!("no cached blob to evict"),
        |_, _, f| (f(), std::time::Duration::from_millis(1)),
        |c| {
            calls += 1;
            if c.GS.pShaderBytecode.is_null() { 0 } else { E_INVALIDARG }
        },
    );
    assert_eq!(build.hr, 0);
    assert_eq!(calls, 2);
    assert!(copy.GS.pShaderBytecode.is_null());
    assert!(!build.reused);
    assert!(!build.cache_eligible, "fallback no-GS PSO must not overwrite the with-GS cache key");
}

#[test]
fn valid_cached_graphics_blob_reuses_without_retry() {
    let gs = [3u8; 16];
    let blob = [0xCDu8; 32];
    let mut copy = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    copy.GS = bytecode(&gs);
    let mut calls = 0usize;
    let build = create_graphics_pso_cached(
        &mut copy,
        Some(&blob),
        true,
        |_| panic!("valid cached blob must not be evicted"),
        |_, has_cached, f| {
            assert!(has_cached);
            (f(), std::time::Duration::from_millis(1))
        },
        |c| {
            calls += 1;
            assert!(!c.CachedPSO.pCachedBlob.is_null());
            assert!(!c.GS.pShaderBytecode.is_null());
            0
        },
    );
    assert_eq!(build.hr, 0);
    assert_eq!(calls, 1);
    assert!(build.reused);
    assert!(!build.cache_eligible);
    assert!(!copy.GS.pShaderBytecode.is_null());
}

/// Where the description's parts are (shaders, input layout, semantic names, root signature,
/// a cached blob) never enters the key, only what is there.
#[test]
fn graphics_blob_key_reads_no_pointer() {
    let names = [std::ffi::CString::new("TEXCOORD").unwrap(), std::ffi::CString::new("TEXCOORD").unwrap()];
    let elem = |n: &std::ffi::CStr| D3D12_INPUT_ELEMENT_DESC {
        SemanticName: PCSTR(n.as_ptr() as *const u8),
        SemanticIndex: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT,
        ..Default::default()
    };
    let layouts = [[elem(&names[0])], [elem(&names[1])]];
    let (vs, ps) = ([b"vs-a".to_vec(), b"vs-a".to_vec()], [b"ps-a".to_vec(), b"ps-a".to_vec()]);
    let blob = [7u8; 8];
    let desc = |k: usize| {
        let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
        // (never dereferenced: the root signature is not read)
        d.pRootSignature = unsafe { std::mem::transmute::<usize, std::mem::ManuallyDrop<Option<ID3D12RootSignature>>>(0x1000 * (k + 1)) };
        d.VS = bytecode(&vs[k]);
        d.PS = bytecode(&ps[k]);
        d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: layouts[k].as_ptr(), NumElements: 1 };
        if k == 1 {
            d.CachedPSO = D3D12_CACHED_PIPELINE_STATE { pCachedBlob: blob.as_ptr().cast(), CachedBlobSizeInBytes: blob.len() };
        }
        d.NumRenderTargets = 1;
        d.SampleDesc.Count = 1;
        d
    };
    let (a, b) = (desc(0), desc(1));
    assert_ne!(a.VS.pShaderBytecode, b.VS.pShaderBytecode);
    assert_ne!(a.InputLayout.pInputElementDescs, b.InputLayout.pInputElementDescs);
    unsafe {
        assert_eq!(graphics_blob_key(&a, &vs[0], Some(&ps[0]), None, &[]), graphics_blob_key(&b, &vs[1], Some(&ps[1]), None, &[]));
    }
}

#[test]
fn native_stream_drops_stale_cache_before_rect_gs_fallback() {
    let mut with_gs = StreamOut::default();
    with_gs.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, b"vs");
    with_gs.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, b"gs");
    let mut without_gs = StreamOut::default();
    without_gs.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, b"vs");
    let mut stale = 0;
    let mut attempts = Vec::new();
    let build = create_graphics_stream_cached(
        &with_gs,
        Some(&without_gs),
        Some(b"stale blob"),
        |hr| {
            assert_eq!(hr, E_INVALIDARG);
            stale += 1;
        },
        |_, cached, stream| {
            let subs = stream_subobjects(&stream.0).unwrap();
            let gs = subs.iter().any(|(ty, _)| *ty == 5);
            let has_blob = subs.iter().any(|(ty, _)| *ty == 19);
            attempts.push((cached, has_blob, gs));
            let hr = if cached || gs { E_INVALIDARG } else { S_OK };
            (hr, std::time::Duration::from_millis(1))
        },
    );
    assert_eq!(build.hr, S_OK);
    assert_eq!(stale, 1);
    assert_eq!(attempts, [(true, true, true), (false, false, true), (false, false, false)]);
    assert!(!build.cache_eligible, "the no-GS fallback has a different identity");
    assert!(!build.used_rect_gs);
}

#[test]
fn native_stream_retries_only_cached_blob_refusals() {
    let mut stream = StreamOut::default();
    stream.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, b"vs");
    for failure in [E_OUTOFMEMORY, 0x887a_0005u32 as i32, 0x8000_4005u32 as i32] {
        let (mut calls, mut evictions) = (0, 0);
        let build = create_graphics_stream_cached(
            &stream,
            None,
            Some(b"blob"),
            |_| evictions += 1,
            |_, _, _| { calls += 1; (failure, std::time::Duration::ZERO) },
        );
        assert_eq!(build.hr, failure);
        assert_eq!((calls, evictions), (1, 0), "{failure:#x} is not evidence of a stale blob");
    }

    for stale in [E_INVALIDARG, 0x887e_0001u32 as i32, 0x887e_0002u32 as i32] {
        let (mut calls, mut evictions) = (0, 0);
        let build = create_graphics_stream_cached(
            &stream,
            None,
            Some(b"blob"),
            |hr| {
                assert_eq!(hr, stale);
                evictions += 1;
            },
            |_, cached, _| {
                calls += 1;
                (if cached { stale } else { E_OUTOFMEMORY }, std::time::Duration::ZERO)
            },
        );
        assert_eq!(build.hr, E_OUTOFMEMORY, "the final retry HRESULT is preserved");
        assert_eq!((calls, evictions), (2, 1));
    }
}

#[test]
fn graphics_blob_key_changes_with_generation() {
    let d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    let generation = driver_cache::GENERATION;
    unsafe {
        let cur = graphics_blob_key(&d, b"vs", Some(b"ps"), None, &[]);
        assert_eq!(cur, graphics_blob_key_for_gen(&d, b"vs", Some(b"ps"), None, &[], generation));
        assert_ne!(cur, graphics_blob_key_for_gen(&d, b"vs", Some(b"ps"), None, &[], generation + 1));
    }
}

#[test]
fn graphics_blob_key_salts_effective_vs_sampler_split() {
    let d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    let samplers = [([1, 2, 3, 4], false), ([5, 6, 7, 8], true)];
    unsafe {
        let k_all_ps = graphics_blob_key_for_stages(&d, b"vs", Some(b"ps"), None, &samplers, 0);
        let k_split_1 = graphics_blob_key_for_stages(&d, b"vs", Some(b"ps"), None, &samplers, 1);
        let k_all_vs = graphics_blob_key_for_stages(&d, b"vs", Some(b"ps"), None, &samplers, 2);
        assert_ne!(k_all_ps, k_split_1, "split VS/PS static samplers must not collide with visibility=ALL");
        assert_eq!(k_all_ps, k_all_vs, "vs_samplers == samplers.len() normalizes to 0 like abi_rs_for_stages");
        assert_eq!(k_all_ps, graphics_blob_key(&d, b"vs", Some(b"ps"), None, &samplers));
    }
}

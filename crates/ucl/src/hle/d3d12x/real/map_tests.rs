#![cfg(feature = "t-d3d12x-real")]
use super::*;

/// A title's Map reaches the PC's only for a resource the PC can map: a buffer in an upload,
/// readback or CPU-visible custom heap. One in a DEFAULT heap, a custom heap without CPU pages
/// or a reserved one gets its title address instead (the PC's Map on it is an invalid call).
#[test]
fn only_resources_with_cpu_pages_go_to_the_pc_map() {
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            return; // no D3D12 adapter
        }
        let dev = dev.unwrap();
        let buffer = |props: D3D12_HEAP_PROPERTIES, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 0x1_0000,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r).expect("buffer");
            r.unwrap()
        };
        let heap = |t| D3D12_HEAP_PROPERTIES { Type: t, ..Default::default() };
        let mappable = |r: &ID3D12Resource| pc_can_map(r.as_raw());

        assert!(mappable(&buffer(heap(D3D12_HEAP_TYPE_UPLOAD), D3D12_RESOURCE_STATE_GENERIC_READ)));
        assert!(mappable(&buffer(heap(D3D12_HEAP_TYPE_READBACK), D3D12_RESOURCE_STATE_COPY_DEST)));
        let default = buffer(heap(D3D12_HEAP_TYPE_DEFAULT), D3D12_RESOURCE_STATE_COMMON);
        assert!(!mappable(&default));
        // (what the PC answers there – the call this keeps from being made)
        let mut p = std::ptr::null_mut();
        assert!(default.Map(0, None, Some(&mut p)).is_err(), "a DEFAULT-heap buffer is not mappable on the PC");

        let custom = |page| D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: page, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
        assert!(mappable(&buffer(custom(D3D12_CPU_PAGE_PROPERTY_WRITE_BACK), D3D12_RESOURCE_STATE_COMMON)));
        assert!(!mappable(&buffer(custom(D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE), D3D12_RESOURCE_STATE_COMMON)));

        // a reserved resource has no heap
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            ..Default::default()
        };
        let mut reserved: Option<ID3D12Resource> = None;
        if dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut reserved).is_ok() {
            let r = reserved.unwrap();
            let mut raw = r.as_raw();
            // what dev_create_reserved_resource does with what the PC made
            note_reserved(S_OK, &mut raw);
            assert!(is_reserved(raw) && !pc_can_map(raw), "a reserved resource is not asked for its heap");
            // a buffer at an address a reserved resource left without its last Release seen
            // is not taken for it (its description differs)
            let upload = buffer(heap(D3D12_HEAP_TYPE_UPLOAD), D3D12_RESOURCE_STATE_GENERIC_READ);
            let stale = desc_of(r.as_raw()).unwrap();
            RESERVED.lock().unwrap().as_mut().unwrap().insert(upload.as_raw() as usize, stale);
            assert!(!is_reserved(upload.as_raw()) && mappable(&upload));
            let mut g = RESERVED.lock().unwrap();
            let m = g.as_mut().unwrap();
            m.remove(&(raw as usize));
            m.remove(&(upload.as_raw() as usize));
        }
    }
}

#[test]
fn known_stream_suffix_controls_cacheability() {
    let console_vs = crate::gpu::xbox::tests::sample(
        1,
        &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[])],
    );
    let mut stream = StreamOut::default();
    stream.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &console_vs);
    let (subs, cacheable) = known_subobjects_checked(&stream.0);
    assert!(cacheable);
    assert_eq!(subs.len(), 1);

    let mut unknown = stream.0.clone();
    unknown.extend_from_slice(&999u32.to_le_bytes());
    unknown.extend_from_slice(&0u32.to_le_bytes());
    let (subs, cacheable) = known_subobjects_checked(&unknown);
    assert!(!cacheable, "an unknown suffix must not share a projected-desc cache entry");
    assert_eq!(subs.len(), 1, "the known prefix remains usable");
    let desc = [unknown.len(), unknown.as_ptr() as usize];
    assert!(matches!(unsafe { stream_pipeline(desc.as_ptr() as *const c_void) }, StreamPipeline::Graphics(_, false)));

    let mut truncated_header = stream.0.clone();
    truncated_header.extend_from_slice(&[1, 2, 3, 4]);
    assert!(!known_subobjects_checked(&truncated_header).1);
    let mut truncated_payload = stream.0.clone();
    truncated_payload.pop();
    assert!(!known_subobjects_checked(&truncated_payload).1);
}

#[test]
fn pipeline_stream_node_mask_defaults_and_round_trips() {
    assert_eq!(stream_node_mask(&[]), 0);
    let mut stream = StreamOut::default();
    stream.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK, &4u32);
    assert_eq!(stream_node_mask(&stream_subobjects(&stream.0).unwrap()), 4);
}

#[test]
fn node_mask_one_canonicalizes_to_zero_for_driver_cache() {
    let dxil = b"DXBC_TEST";
    assert_eq!(
        driver_cache::name_for_root_node(dxil, 0, false, &[], 0),
        driver_cache::name_for_root_node(dxil, 0, false, &[], 1),
    );
    assert_ne!(
        driver_cache::name_for_root_node(dxil, 0, false, &[], 0),
        driver_cache::name_for_root_node(dxil, 0, false, &[], 2),
    );
}

#[test]
fn stream_pipeline_projects_legacy_rasterizer_fields() {
    let console_vs = crate::gpu::xbox::tests::sample(
        1,
        &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[])],
    );
    let parse = |ty: u32, raster: &[u8]| -> (D3D12_RASTERIZER_DESC, bool) {
        let mut stream = StreamOut::default();
        stream.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &console_vs);
        stream.raw(ty, raster, false);
        let desc = [stream.0.len(), stream.0.as_ptr() as usize];
        match unsafe { stream_pipeline(desc.as_ptr() as *const c_void) } {
            StreamPipeline::Graphics(g, cacheable) => (g.RasterizerState, cacheable),
            _ => panic!("expected graphics stream pipeline"),
        }
    };
    let bytes = |p: *const u8, n| unsafe { std::slice::from_raw_parts(p, n) };

    let r1 = D3D12_RASTERIZER_DESC1 {
        FillMode: D3D12_FILL_MODE_WIREFRAME,
        CullMode: D3D12_CULL_MODE_FRONT,
        FrontCounterClockwise: true.into(),
        DepthBias: 7.0,
        DepthBiasClamp: 2.5,
        SlopeScaledDepthBias: 1.5,
        DepthClipEnable: false.into(),
        MultisampleEnable: true.into(),
        AntialiasedLineEnable: true.into(),
        ForcedSampleCount: 4,
        ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON,
    };
    let (got, cacheable) = parse(27, bytes(&r1 as *const _ as *const u8, std::mem::size_of_val(&r1)));
    assert!(cacheable);
    assert_eq!((got.FillMode, got.CullMode, got.DepthBias), (r1.FillMode, r1.CullMode, 7));
    assert!(got.MultisampleEnable.as_bool() && got.AntialiasedLineEnable.as_bool());
    assert_eq!((got.ForcedSampleCount, got.ConservativeRaster), (4, r1.ConservativeRaster));

    let r2 = D3D12_RASTERIZER_DESC2 {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: D3D12_CULL_MODE_NONE,
        FrontCounterClockwise: false.into(),
        DepthBias: -3.0,
        DepthBiasClamp: 3.5,
        SlopeScaledDepthBias: -0.5,
        DepthClipEnable: true.into(),
        LineRasterizationMode: D3D12_LINE_RASTERIZATION_MODE_ALIASED,
        ForcedSampleCount: 8,
        ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON,
    };
    let (got, cacheable) = parse(28, bytes(&r2 as *const _ as *const u8, std::mem::size_of_val(&r2)));
    assert!(cacheable);
    assert_eq!((got.FillMode, got.CullMode, got.DepthBias), (r2.FillMode, r2.CullMode, -3));
    assert!(!got.MultisampleEnable.as_bool() && !got.AntialiasedLineEnable.as_bool());
    assert_eq!((got.ForcedSampleCount, got.ConservativeRaster), (8, r2.ConservativeRaster));
}

#[test]
fn extended_rasterizer_state_stays_in_native_stream() {
    let vs = crate::gpu::xbox::tests::sample(
        1,
        &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[])],
    );
    let parse = |stream: &StreamOut| unsafe {
        stream_pipeline([stream.0.len(), stream.0.as_ptr() as usize].as_ptr() as *const c_void)
    };
    let make = |ty, payload: &[u8]| {
        let mut stream = StreamOut::default();
        stream.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        stream.raw(ty, payload, false);
        stream
    };
    let bytes = |p: *const u8, n| unsafe { std::slice::from_raw_parts(p, n) };

    let r1 = D3D12_RASTERIZER_DESC1 { DepthBias: 1.5, FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_BACK, ..Default::default() };
    let s1 = make(27, bytes(&r1 as *const _ as *const u8, std::mem::size_of_val(&r1)));
    assert!(matches!(parse(&s1), StreamPipeline::GraphicsStream));

    let r2_fractional = D3D12_RASTERIZER_DESC2 { DepthBias: -2.25, LineRasterizationMode: D3D12_LINE_RASTERIZATION_MODE_ALIASED, ..Default::default() };
    let s2_fractional = make(28, bytes(&r2_fractional as *const _ as *const u8, std::mem::size_of_val(&r2_fractional)));
    assert!(matches!(parse(&s2_fractional), StreamPipeline::GraphicsStream));

    let r2 = D3D12_RASTERIZER_DESC2 {
        DepthBias: -2.0,
        FillMode: D3D12_FILL_MODE_WIREFRAME,
        CullMode: D3D12_CULL_MODE_FRONT,
        LineRasterizationMode: D3D12_LINE_RASTERIZATION_MODE_QUADRILATERAL_NARROW,
        ForcedSampleCount: 4,
        ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON,
        ..Default::default()
    };
    let mut s2 = make(28, bytes(&r2 as *const _ as *const u8, std::mem::size_of_val(&r2)));
    s2.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, &D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: vs.as_ptr() as *const c_void, CachedBlobSizeInBytes: vs.len(),
    });
    assert!(matches!(parse(&s2), StreamPipeline::GraphicsStream));

    let (subs, cacheable) = known_subobjects_checked(&s2.0);
    assert!(cacheable);
    let rewritten = unsafe { rewrite_graphics_stream(&subs, 0x1234usize as *mut c_void, b"PC VS", None, None, false, false) };
    let rewritten = stream_subobjects(&rewritten.0).expect("valid rewritten stream");
    assert!(rewritten.iter().all(|(ty, _)| *ty != 19), "cached PSO is never copied");
    assert_eq!(u64::from_le_bytes(rewritten.iter().find(|(ty, _)| *ty == 0).unwrap().1[..8].try_into().unwrap()), 0x1234);
    assert_eq!(unsafe { payload_shader(rewritten.iter().find(|(ty, _)| *ty == 1).unwrap().1) }, Some(&b"PC VS"[..]));
    let got: D3D12_RASTERIZER_DESC2 = unsafe { read_sub(rewritten.iter().find(|(ty, _)| *ty == 28).unwrap().1) };
    assert_eq!(got.DepthBias, -2.0);
    assert_eq!(got.LineRasterizationMode, D3D12_LINE_RASTERIZATION_MODE_QUADRILATERAL_NARROW);
    assert_eq!((got.ForcedSampleCount, got.ConservativeRaster), (4, D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON));

    let vi = D3D12_VIEW_INSTANCING_DESC { ViewInstanceCount: 1, ..Default::default() };
    let vi_only = make(22, bytes(&vi as *const _ as *const u8, std::mem::size_of_val(&vi)));
    assert!(matches!(parse(&vi_only), StreamPipeline::Graphics(_, true)), "VIEW_INSTANCING remains Stage 3");

    let mut unknown = s1.0.clone();
    unknown.extend_from_slice(&999u32.to_le_bytes());
    unknown.extend_from_slice(&0u32.to_le_bytes());
    let desc = [unknown.len(), unknown.as_ptr() as usize];
    assert!(matches!(unsafe { stream_pipeline(desc.as_ptr() as *const c_void) }, StreamPipeline::Graphics(_, false)),
        "an unknown suffix retains Stage 1's uncacheable projected path");

    for ty in [2, 5] {
        let mut unreadable = StreamOut::default();
        unreadable.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        unreadable.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(ty), &D3D12_SHADER_BYTECODE {
            pShaderBytecode: 0x1000usize as *const c_void, BytecodeLength: 64,
        });
        unreadable.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1, &r1);
        let desc = [unreadable.0.len(), unreadable.0.as_ptr() as usize];
        assert!(unsafe { stream_has_unreadable_shader(desc.as_ptr() as *const c_void) });
        assert!(matches!(parse(&unreadable), StreamPipeline::Unknown), "unreadable shader type {ty} must fail closed");
    }
    let mut null_ps = StreamOut::default();
    null_ps.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
    null_ps.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &D3D12_SHADER_BYTECODE {
        pShaderBytecode: std::ptr::null(), BytecodeLength: 64,
    });
    let desc = [null_ps.0.len(), null_ps.0.as_ptr() as usize];
    assert!(unsafe { stream_has_unreadable_shader(desc.as_ptr() as *const c_void) });
    assert!(matches!(parse(&null_ps), StreamPipeline::Unknown));
}

#[test]
fn stream_pipeline_defaults_depth_enable_from_dsv_format() {
    let console_vs = crate::gpu::xbox::tests::sample(
        1,
        &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[])],
    );
    let push_sub = |buf: &mut Vec<u8>, ty: u32, payload: &[u8], align: usize| {
        buf.extend_from_slice(&ty.to_le_bytes());
        if align == 8 {
            buf.extend_from_slice(&0u32.to_le_bytes());
        }
        buf.extend_from_slice(payload);
        while buf.len() % 8 != 0 {
            buf.push(0);
        }
    };
    let parse = |dsv_format: Option<u32>, explicit_depth: Option<bool>| -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        let mut stream = Vec::new();
        let mut vs_bc = [0u8; 16];
        vs_bc[0..8].copy_from_slice(&(console_vs.as_ptr() as usize).to_le_bytes());
        vs_bc[8..16].copy_from_slice(&console_vs.len().to_le_bytes());
        push_sub(&mut stream, 1, &vs_bc, 8);
        if let Some(fmt) = dsv_format {
            push_sub(&mut stream, 16, &fmt.to_le_bytes(), 4);
        }
        if let Some(en) = explicit_depth {
            let ds = D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: en.into(),
                ..Default::default()
            };
            let bytes = unsafe {
                std::slice::from_raw_parts(&ds as *const _ as *const u8, std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC>())
            };
            push_sub(&mut stream, 11, bytes, 4);
        }
        #[repr(C)]
        struct StreamDesc {
            size: usize,
            ptr: usize,
        }
        let desc = StreamDesc { size: stream.len(), ptr: stream.as_ptr() as usize };
        match unsafe { stream_pipeline(&desc as *const _ as *const c_void) } {
            StreamPipeline::Graphics(g, _) => *g,
            _ => panic!("expected graphics stream pipeline"),
        }
    };

    // Omitted DEPTH_STENCIL + omitted/UNKNOWN DSVFormat -> DepthEnable defaults to false.
    assert!(!parse(None, None).DepthStencilState.DepthEnable.as_bool());
    assert!(!parse(Some(0), None).DepthStencilState.DepthEnable.as_bool());
    // Omitted DEPTH_STENCIL + non-UNKNOWN DSVFormat (D32_FLOAT = 40) -> DepthEnable defaults to true.
    assert!(parse(Some(40), None).DepthStencilState.DepthEnable.as_bool());
    // Explicit DEPTH_STENCIL subobject is always preserved regardless of DSVFormat.
    assert!(parse(None, Some(true)).DepthStencilState.DepthEnable.as_bool());
    assert!(!parse(Some(40), Some(false)).DepthStencilState.DepthEnable.as_bool());
}

/// A console compute stream's FLAGS subobject reaches the projected descriptor:
/// `dev_create_compute_pso` uses it for the driver's own cache key the same way a
/// legacy desc's flags are used (#2607).
#[test]
fn a_compute_stream_keeps_its_flags_subobject() {
    let console_cs = crate::gpu::xbox::tests::sample(
        1,
        &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[])],
    );
    let parse = |flags: Option<u32>| -> D3D12_COMPUTE_PIPELINE_STATE_DESC {
        let mut stream = Vec::new();
        let mut cs_bc = [0u8; 16];
        cs_bc[0..8].copy_from_slice(&(console_cs.as_ptr() as usize).to_le_bytes());
        cs_bc[8..16].copy_from_slice(&console_cs.len().to_le_bytes());
        stream.extend_from_slice(&6u32.to_le_bytes());
        stream.extend_from_slice(&0u32.to_le_bytes());
        stream.extend_from_slice(&cs_bc);
        while stream.len() % 8 != 0 {
            stream.push(0);
        }
        if let Some(f) = flags {
            stream.extend_from_slice(&20u32.to_le_bytes());
            stream.extend_from_slice(&f.to_le_bytes());
            while stream.len() % 8 != 0 {
                stream.push(0);
            }
        }
        #[repr(C)]
        struct StreamDesc {
            size: usize,
            ptr: usize,
        }
        let desc = StreamDesc { size: stream.len(), ptr: stream.as_ptr() as usize };
        match unsafe { stream_pipeline(&desc as *const _ as *const c_void) } {
            StreamPipeline::Compute(c) => *c,
            _ => panic!("expected compute stream pipeline"),
        }
    };
    assert_eq!(parse(None).Flags.0, 0);
    assert_eq!(parse(Some(1)).Flags.0, 1, "the FLAGS subobject must reach the projected compute desc");
    assert_eq!(parse(Some(3)).Flags.0, 3);
}

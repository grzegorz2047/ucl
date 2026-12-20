#![cfg(feature = "t-d3d12x-real")]
use super::*;

#[test]
fn graphics_recipe_rejects_buffer_strides_without_declarations() {
    let stride = 16u32;
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    desc.StreamOutput.pBufferStrides = &stride;
    desc.StreamOutput.NumStrides = 1;
    desc.StreamOutput.NumEntries = 0;
    assert!(unsafe { own_graphics((&desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC).cast()) }.is_none());
}

#[test]
fn graphics_recipe_clears_unused_stream_output_pointers() {
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    desc.StreamOutput.pSODeclaration = std::ptr::NonNull::dangling().as_ptr();
    desc.StreamOutput.pBufferStrides = std::ptr::NonNull::dangling().as_ptr();
    let Some(OwnedDesc::Graphics(owned, ..)) = (unsafe {
        own_graphics((&desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC).cast())
    }) else {
        panic!("zero-count stream output must be accepted")
    };
    assert!(owned.StreamOutput.pSODeclaration.is_null());
    assert!(owned.StreamOutput.pBufferStrides.is_null());
}

#[test]
fn shader_blob_interner_deduplicates_identical_blobs_and_releases_when_dropped() {
    let a = b"DXBC-interner-test-blob-0001".as_slice();
    let b = b"DXBC-interner-test-blob-0002".as_slice();
    let first = intern_shader_blob(a);
    let second = intern_shader_blob(a);
    let other = intern_shader_blob(b);
    assert!(Arc::ptr_eq(&first, &second), "identical shader blobs must share one Arc<[u8]>");
    assert!(!Arc::ptr_eq(&first, &other), "distinct shader blobs must not alias");
    assert_eq!(first.as_ref(), a);
    assert_eq!(other.as_ref(), b);
    let weak = Arc::downgrade(&first);
    drop(first);
    drop(second);
    assert!(weak.upgrade().is_none(), "released blobs must not stay pinned in the interner");
    let reallocated = intern_shader_blob(a);
    assert_eq!(reallocated.as_ref(), a);
}

#[test]
fn expired_shader_reclaim_keeps_live_collisions_and_is_idempotent() {
    let a: Arc<[u8]> = Arc::from([1u8; 8]);
    let b: Arc<[u8]> = Arc::from([2u8; 8]);
    let c: Arc<[u8]> = Arc::from([3u8; 4]);
    let mut map = ShaderBlobMap::new();
    map.insert((1, 8), vec![Arc::downgrade(&a), Arc::downgrade(&b)]);
    map.insert((2, 4), vec![Arc::downgrade(&c)]);
    let shard = Mutex::new(Some(map));
    drop(a);
    drop(c);
    let mut retired = ShaderBlobBucket::with_capacity(2);
    assert_eq!(take_expired(&shard, &mut retired), (2, 12));
    assert!(retired.iter().all(|w| w.upgrade().is_none()));
    retired.clear();
    assert_eq!(take_expired(&shard, &mut retired), (0, 0));
    let g = shard.lock().unwrap();
    let map = g.as_ref().unwrap();
    assert_eq!(map.len(), 1);
    let bucket = &map[&(1, 8)];
    assert_eq!(bucket.len(), 1);
    assert!(Arc::ptr_eq(&bucket[0].upgrade().unwrap(), &b));
}

#[test]
fn expired_shader_reclaim_skips_busy_shards_and_bounds_retirement() {
    let mut retired = ShaderBlobBucket::with_capacity(1);
    let limit = retired.capacity();
    let mut map = ShaderBlobMap::new();
    for k in 0..=limit {
        let arc: Arc<[u8]> = Arc::from([0u8; 64]);
        map.insert((k as u64, 64), vec![Arc::downgrade(&arc)]);
    }
    let shard = Mutex::new(Some(map));
    let guard = shard.lock().unwrap();
    assert_eq!(take_expired(&shard, &mut retired), (0, 0));
    drop(guard);
    assert_eq!(take_expired(&shard, &mut retired), (limit, limit * 64));
    retired.clear();
    assert_eq!(take_expired(&shard, &mut retired), (1, 64));
    assert!(shard.lock().unwrap().as_ref().unwrap().is_empty());
}

#[test]
fn semantic_name_interner_shares_static_cstr() {
    let a = std::ffi::CString::new("TEXCOORD").unwrap();
    let b = std::ffi::CString::new("TEXCOORD").unwrap();
    let c = std::ffi::CString::new("NORMAL").unwrap();
    let p1 = intern_semantic_name(&a);
    let p2 = intern_semantic_name(&b);
    let p3 = intern_semantic_name(&c);
    assert!(std::ptr::eq(p1.as_ptr(), p2.as_ptr()));
    assert!(!std::ptr::eq(p1.as_ptr(), p3.as_ptr()));
    assert_eq!(p1.to_bytes(), b"TEXCOORD");
    assert_eq!(p3.to_bytes(), b"NORMAL");
}

#[test]
fn own_stream_deep_copies_input_layout_and_view_instancing_across_threads() {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32_FLOAT,
    };

    let mut vs_bytes = vec![0x44u8, 0x58, 0x42, 0x43, 0x10, 0x20, 0x30, 0x40];
    let mut name0 = b"POSITION\0".to_vec();
    let mut name1 = b"TEXCOORD\0".to_vec();
    let mut elems = vec![
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name0.as_ptr()),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name1.as_ptr()),
            SemanticIndex: 2,
            Format: DXGI_FORMAT_R32G32_FLOAT,
            InputSlot: 1,
            AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
            InstanceDataStepRate: 3,
        },
    ];
    let mut locs = vec![
        D3D12_VIEW_INSTANCE_LOCATION { ViewportArrayIndex: 1, RenderTargetArrayIndex: 2 },
        D3D12_VIEW_INSTANCE_LOCATION { ViewportArrayIndex: 4, RenderTargetArrayIndex: 5 },
    ];
    let orig_vs_addr = vs_bytes.as_ptr() as usize;
    let orig_name0_addr = name0.as_ptr() as usize;
    let orig_name1_addr = name1.as_ptr() as usize;
    let orig_il_addr = elems.as_ptr() as usize;
    let orig_vi_addr = locs.as_ptr() as usize;

    let mut stream = StreamOut::default();
    stream.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs_bytes);
    stream.put(
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
        &D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: true.into(),
            DepthBoundsTestEnable: true.into(),
            ..Default::default()
        },
    );
    stream.put(
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
        &D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: elems.as_ptr(),
            NumElements: elems.len() as u32,
        },
    );
    stream.put(
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING,
        &D3D12_VIEW_INSTANCING_DESC {
            ViewInstanceCount: locs.len() as u32,
            pViewInstanceLocations: locs.as_ptr(),
            Flags: D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING,
        },
    );
    // Inert STREAM_OUTPUT with dangling pointers must be accepted and cleared.
    stream.put(
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT,
        &D3D12_STREAM_OUTPUT_DESC {
            pSODeclaration: 0x2000 as *const _,
            pBufferStrides: 0x3000 as *const _,
            ..Default::default()
        },
    );

    let desc = [stream.0.len(), stream.0.as_ptr() as usize];
    let owned = unsafe { own_stream(desc.as_ptr().cast()) }.expect("own_stream must deep-copy IL + VI");

    // Mutate and drop every caller-owned buffer before moving `owned` to another thread.
    vs_bytes.fill(0xFE);
    name0.fill(b'X');
    name1.fill(b'Y');
    for e in &mut elems {
        e.SemanticName = PCSTR(0x1000 as *const u8);
        e.SemanticIndex = 999;
        e.InputSlot = 999;
    }
    for l in &mut locs {
        l.ViewportArrayIndex = 999;
        l.RenderTargetArrayIndex = 999;
    }
    stream.0.fill(0xAA);
    drop(vs_bytes);
    drop(name0);
    drop(name1);
    drop(elems);
    drop(locs);
    drop(stream);

    std::thread::spawn(move || unsafe {
        let raw = owned.ptr() as *const usize;
        let (size, base) = (*raw, *raw.add(1));
        let buf = std::slice::from_raw_parts(base as *const u8, size);
        let subs = stream_subobjects(buf).expect("owned stream parses cleanly");

        let (_, vs_p) = subs.iter().find(|(ty, _)| *ty == 1).expect("VS subobject");
        let vs_code = payload_shader(vs_p).expect("VS bytes");
        assert_ne!(vs_code.as_ptr() as usize, orig_vs_addr);
        assert_eq!(vs_code, [0x44u8, 0x58, 0x42, 0x43, 0x10, 0x20, 0x30, 0x40].as_slice());

        let (_, il_p) = subs.iter().find(|(ty, _)| *ty == 12).expect("INPUT_LAYOUT subobject");
        let il: D3D12_INPUT_LAYOUT_DESC = std::ptr::read_unaligned(il_p.as_ptr().cast());
        assert_eq!(il.NumElements, 2);
        assert!(!il.pInputElementDescs.is_null());
        assert_ne!(il.pInputElementDescs as usize, orig_il_addr);
        let got_elems = std::slice::from_raw_parts(il.pInputElementDescs, il.NumElements as usize);
        assert_ne!(got_elems[0].SemanticName.0 as usize, orig_name0_addr);
        assert_ne!(got_elems[1].SemanticName.0 as usize, orig_name1_addr);
        assert_eq!(std::ffi::CStr::from_ptr(got_elems[0].SemanticName.0 as *const std::ffi::c_char).to_bytes(), b"POSITION");
        assert_eq!(std::ffi::CStr::from_ptr(got_elems[1].SemanticName.0 as *const std::ffi::c_char).to_bytes(), b"TEXCOORD");
        assert_eq!((got_elems[0].SemanticIndex, got_elems[0].Format, got_elems[0].InputSlot, got_elems[0].AlignedByteOffset, got_elems[0].InputSlotClass, got_elems[0].InstanceDataStepRate),
            (0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0));
        assert_eq!((got_elems[1].SemanticIndex, got_elems[1].Format, got_elems[1].InputSlot, got_elems[1].AlignedByteOffset, got_elems[1].InputSlotClass, got_elems[1].InstanceDataStepRate),
            (2, DXGI_FORMAT_R32G32_FLOAT, 1, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 3));

        let (_, vi_p) = subs.iter().find(|(ty, _)| *ty == 22).expect("VIEW_INSTANCING subobject");
        let vi: D3D12_VIEW_INSTANCING_DESC = std::ptr::read_unaligned(vi_p.as_ptr().cast());
        assert_eq!(vi.ViewInstanceCount, 2);
        assert_eq!(vi.Flags, D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING);
        assert!(!vi.pViewInstanceLocations.is_null());
        assert_ne!(vi.pViewInstanceLocations as usize, orig_vi_addr);
        let got_locs = std::slice::from_raw_parts(vi.pViewInstanceLocations, vi.ViewInstanceCount as usize);
        assert_eq!((got_locs[0].ViewportArrayIndex, got_locs[0].RenderTargetArrayIndex), (1, 2));
        assert_eq!((got_locs[1].ViewportArrayIndex, got_locs[1].RenderTargetArrayIndex), (4, 5));

        let (_, so_p) = subs.iter().find(|(ty, _)| *ty == 7).expect("STREAM_OUTPUT subobject");
        assert!(so_p.iter().all(|&b| b == 0), "empty stream output must be zeroed");
    })
    .join()
    .unwrap();
}

#[test]
fn own_stream_rejects_active_stream_output_and_unreadable_layout_or_view_pointers() {
    let vs = [1u8, 2, 3, 4];
    let try_own = |stream: &StreamOut| unsafe {
        let d = [stream.0.len(), stream.0.as_ptr() as usize];
        own_stream(d.as_ptr().cast())
    };

    // Active STREAM_OUTPUT rejected.
    for so in [
        D3D12_STREAM_OUTPUT_DESC { NumEntries: 1, ..Default::default() },
        D3D12_STREAM_OUTPUT_DESC { NumStrides: 1, ..Default::default() },
        D3D12_STREAM_OUTPUT_DESC { RasterizedStream: 1, ..Default::default() },
    ] {
        let mut s = StreamOut::default();
        s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        s.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT, &so);
        assert!(try_own(&s).is_none());
    }

    // Unreadable / null / oversized INPUT_LAYOUT rejected.
    for il in [
        D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: std::ptr::null(), NumElements: 1 },
        D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: 0x1234 as *const _, NumElements: 1 },
        D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: 0x1234 as *const _, NumElements: 65 },
    ] {
        let mut s = StreamOut::default();
        s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        s.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, &il);
        assert!(try_own(&s).is_none());
    }
    let bad_sem = [D3D12_INPUT_ELEMENT_DESC {
        SemanticName: PCSTR(0x1234 as *const u8),
        ..Default::default()
    }];
    let mut s_bad_sem = StreamOut::default();
    s_bad_sem.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
    s_bad_sem.put(
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
        &D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: bad_sem.as_ptr(), NumElements: 1 },
    );
    assert!(try_own(&s_bad_sem).is_none());

    // Unreadable / null / oversized VIEW_INSTANCING rejected.
    for vi in [
        D3D12_VIEW_INSTANCING_DESC { ViewInstanceCount: 1, pViewInstanceLocations: std::ptr::null(), Flags: D3D12_VIEW_INSTANCING_FLAG_NONE },
        D3D12_VIEW_INSTANCING_DESC { ViewInstanceCount: 1, pViewInstanceLocations: 0x1234 as *const _, Flags: D3D12_VIEW_INSTANCING_FLAG_NONE },
        D3D12_VIEW_INSTANCING_DESC { ViewInstanceCount: D3D12_MAX_VIEW_INSTANCE_COUNT + 1, pViewInstanceLocations: 0x1234 as *const _, Flags: D3D12_VIEW_INSTANCING_FLAG_NONE },
    ] {
        let mut s = StreamOut::default();
        s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        s.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING, &vi);
        assert!(try_own(&s).is_none());
    }

    // Zero-count VIEW_INSTANCING with flags clears dangling pointer while preserving flags.
    let mut s_zero_vi = StreamOut::default();
    s_zero_vi.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
    s_zero_vi.put(
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING,
        &D3D12_VIEW_INSTANCING_DESC {
            ViewInstanceCount: 0,
            pViewInstanceLocations: 0x5000 as *const _,
            Flags: D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING,
        },
    );
    let owned = try_own(&s_zero_vi).expect("zero-count VI with flags");
    unsafe {
        let raw = owned.ptr() as *const usize;
        let buf = std::slice::from_raw_parts(*raw.add(1) as *const u8, *raw);
        let subs = stream_subobjects(buf).unwrap();
        let (_, vi_p) = subs.iter().find(|(ty, _)| *ty == 22).unwrap();
        let vi: D3D12_VIEW_INSTANCING_DESC = std::ptr::read_unaligned(vi_p.as_ptr().cast());
        assert_eq!(vi.ViewInstanceCount, 0);
        assert!(vi.pViewInstanceLocations.is_null());
        assert_eq!(vi.Flags, D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING);
    }
}

#[test]
fn own_stream_rejects_null_nonzero_shader_and_unaligned_tail() {
    let vs = [1u8, 2, 3, 4];
    let try_raw = |buf: &[u8]| unsafe {
        let d = [buf.len(), buf.as_ptr() as usize];
        own_stream(d.as_ptr().cast())
    };

    // Corrupt shader bytecode (null pointer with non-zero length) must fail closed.
    let mut null_nonzero = StreamOut::default();
    null_nonzero.put(
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
        &D3D12_SHADER_BYTECODE { pShaderBytecode: std::ptr::null(), BytecodeLength: 16 },
    );
    assert!(try_raw(&null_nonzero.0).is_none());

    // Trailing 4 garbage bytes after a valid 24-byte VS subobject must be rejected.
    let mut with_trailer = StreamOut::default();
    with_trailer.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
    assert!(try_raw(&with_trailer.0).is_some());
    with_trailer.0.extend_from_slice(&[0u8; 4]);
    assert!(try_raw(&with_trailer.0).is_none());

    // Unpadded final subobject: SAMPLE_DESC (17) is 4-byte type + 8-byte payload = 12 bytes,
    // which requires 4 bytes of 8-byte alignment tail (16 bytes total) to match known_subobjects_checked.
    let mut sample_desc = [0u8; 16];
    sample_desc[0..4].copy_from_slice(&(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC.0 as u32).to_le_bytes());
    sample_desc[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert!(try_raw(&sample_desc[..12]).is_none());
    assert!(try_raw(&sample_desc[..16]).is_some());
}

#[test]
fn shared_shader_blob_worker_retains_graphics_after_base_release() {
    let mut guest = b"DXBC/worker-retains-graphics/\x00\xfe".to_vec();
    let expected = guest.clone();
    let base = super::super::shader_blob_for_base(&expected);
    let weak = Arc::downgrade(&base);
    let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    d.VS = bytecode(&guest);
    let owned = unsafe { own_graphics(std::ptr::addr_of!(d).cast()).unwrap() };
    assert_eq!(owned.shader_blobs().len(), 1);
    assert!(Arc::ptr_eq(&owned.shader_blobs()[0], &base));
    drop(base);
    guest.fill(0);
    drop(guest);
    let OwnedDesc::Graphics(desc, ..) = &owned else { unreachable!() };
    assert_eq!(desc.VS.pShaderBytecode, owned.shader_blobs()[0].as_ptr().cast());
    assert_eq!(unsafe { shader_bytes(&desc.VS) }, Some(expected.as_slice()));
    drop(owned);
    assert!(weak.upgrade().is_none());
    let next = super::super::shader_blob_for_base(&expected);
    assert!(!std::sync::Weak::ptr_eq(&weak, &Arc::downgrade(&next)));
    assert_eq!(&*next, expected.as_slice());
}

#[test]
fn shared_shader_blob_collision_and_sweep_preserve_live_bytes() {
    // Exercise the real per-shard operation without mutating unrelated test threads' entries.
    let mut map = HashMap::new();
    let key = (17, 7);
    let a = intern_shader_in(&mut map, key, b"abc\0def");
    let b = intern_shader_in(&mut map, key, b"abc\0deg");
    assert!(!Arc::ptr_eq(&a, &b));
    assert!(Arc::ptr_eq(&a, &intern_shader_in(&mut map, key, b"abc\0def")));
    assert!(Arc::ptr_eq(&b, &intern_shader_in(&mut map, key, b"abc\0deg")));
    let gone = Arc::downgrade(&a);
    drop(a);
    assert!(gone.upgrade().is_none());
    // Simulate churn within one shard, ending at the existing sweep threshold.
    for i in 1..128 {
        let k = (key.0 + i * SHADER_BLOB_SHARDS as u64, key.1);
        drop(intern_shader_in(&mut map, k, b"expired"));
    }
    assert_eq!(map.len(), 128);
    let other = intern_shader_in(&mut map, (key.0, 3), b"abc");
    assert_eq!(map.len(), 2);
    assert_eq!(map[&key].len(), 1);
    assert!(Arc::ptr_eq(&b, &map[&key][0].upgrade().unwrap()));
    assert_eq!(&*other, b"abc");
    let replacement = intern_shader_in(&mut map, key, b"abc\0def");
    assert_eq!(&*replacement, b"abc\0def");
    assert_eq!(&*b, b"abc\0deg");
    assert_eq!(map[&key].len(), 2);
}

#[test]
fn shared_shader_blob_concurrent_base_and_worker_share_one_allocation() {
    let gate = std::sync::Barrier::new(8);
    let copies = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8).map(|i| {
            let gate = &gate;
            scope.spawn(move || {
                let input = vec![0x75u8; 65539];
                gate.wait();
                if i % 2 == 0 { super::super::shader_blob_for_base(&input) } else { intern_shader_blob(&input) }
            })
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
    });
    let weak = Arc::downgrade(&copies[0]);
    assert!(copies.iter().all(|b| Arc::ptr_eq(b, &copies[0])));
    assert_eq!(copies[0].len(), 65539);
    assert!(copies[0].iter().all(|&b| b == 0x75));
    drop(copies);
    assert!(weak.upgrade().is_none());
}

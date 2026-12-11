use super::*;

#[test]
fn driver_blob_export_failure_is_a_cache_miss() {
    unsafe extern "system" fn no_blob(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
        *out = std::ptr::null_mut();
        0x8000_FFFFu32 as HRESULT // E_UNEXPECTED
    }

    let iface = layout::find("ID3D12PipelineState").unwrap();
    let mut pc = vec![0usize; iface.methods.len()];
    pc[layout::slot(iface, "GetCachedBlob").unwrap()] = no_blob as *const () as usize;
    let mut fake = [pc.as_ptr() as usize];
    assert!(unsafe { read_pso_cached_blob(fake.as_mut_ptr().cast()) }.is_none());
}

#[test]
fn empty_driver_blob_is_a_cache_miss() {
    unsafe extern "system" fn get_blob(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
        *out = *this.cast::<*mut c_void>().add(1);
        S_OK
    }
    unsafe extern "system" fn release(_: *mut c_void) -> u32 { 0 }
    unsafe extern "system" fn pointer(_: *mut c_void) -> *mut c_void {
        std::ptr::NonNull::<u8>::dangling().as_ptr().cast()
    }
    unsafe extern "system" fn size(_: *mut c_void) -> usize { 0 }

    let blob_vtable = [0, 0, release as *const () as usize, pointer as *const () as usize, size as *const () as usize];
    let mut blob = [blob_vtable.as_ptr() as usize];
    let iface = layout::find("ID3D12PipelineState").unwrap();
    let mut pc = vec![0usize; iface.methods.len()];
    pc[layout::slot(iface, "GetCachedBlob").unwrap()] = get_blob as *const () as usize;
    let mut fake = [pc.as_ptr() as usize, blob.as_mut_ptr() as usize];
    assert!(unsafe { read_pso_cached_blob(fake.as_mut_ptr().cast()) }.is_none());
}

#[test]
fn own_stream_rejects_null_truncated_and_unreadable_streams() {
    unsafe {
        // null desc pointer and empty / null stream buffer
        assert!(own_stream(std::ptr::null()).is_none());
        let empty_desc: [usize; 2] = [0, 0];
        assert!(own_stream(empty_desc.as_ptr() as *const c_void).is_none());

        // truncated shader subobject (MS = 25, align 8, payload 16 B -> needs 24 B, only 16 B given)
        let mut trunc_ms = [0u8; 16];
        trunc_ms[0..4].copy_from_slice(&25u32.to_le_bytes());
        let d_trunc_ms: [usize; 2] = [trunc_ms.len(), trunc_ms.as_ptr() as usize];
        assert!(own_stream(d_trunc_ms.as_ptr() as *const c_void).is_none());

        // truncated INPUT_LAYOUT (12, align 8, payload 16 B -> only 12 B given)
        let mut trunc_il = [0u8; 12];
        trunc_il[0..4].copy_from_slice(&12u32.to_le_bytes());
        let d_trunc_il: [usize; 2] = [trunc_il.len(), trunc_il.as_ptr() as usize];
        assert!(own_stream(d_trunc_il.as_ptr() as *const c_void).is_none());

        // truncated CACHED_PSO (19, align 8, payload 16 B -> only 16 B given)
        let mut trunc_cache = [0u8; 16];
        trunc_cache[0..4].copy_from_slice(&19u32.to_le_bytes());
        let d_trunc_cache: [usize; 2] = [trunc_cache.len(), trunc_cache.as_ptr() as usize];
        assert!(own_stream(d_trunc_cache.as_ptr() as *const c_void).is_none());

        // unreadable shader pointer in MS subobject (must not leak raw pointer into background worker)
        let mut bad_ptr = [0u8; 24];
        bad_ptr[0..4].copy_from_slice(&25u32.to_le_bytes());
        bad_ptr[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        bad_ptr[16..24].copy_from_slice(&64u64.to_le_bytes());
        let d_bad: [usize; 2] = [bad_ptr.len(), bad_ptr.as_ptr() as usize];
        assert!(own_stream(d_bad.as_ptr() as *const c_void).is_none());

        // valid stream: readable MS blob copied, zero-len stale PS pointer zeroed, CACHED_PSO zeroed
        let shader = vec![0x44u8, 0x58, 0x42, 0x43, 1, 2, 3, 4];
        let mut valid = [0u8; 72];
        // [0..24]: MS (25) with readable shader
        valid[0..4].copy_from_slice(&25u32.to_le_bytes());
        valid[8..16].copy_from_slice(&(shader.as_ptr() as u64).to_le_bytes());
        valid[16..24].copy_from_slice(&(shader.len() as u64).to_le_bytes());
        // [24..48]: PS (2) with non-null pointer and length 0
        valid[24..28].copy_from_slice(&2u32.to_le_bytes());
        valid[32..40].copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
        valid[40..48].copy_from_slice(&0u64.to_le_bytes());
        // [48..72]: CACHED_PSO (19) with non-zero bytes
        valid[48..52].copy_from_slice(&19u32.to_le_bytes());
        valid[56..72].fill(0xAA);

        let d_valid: [usize; 2] = [valid.len(), valid.as_ptr() as usize];
        let owned = own_stream(d_valid.as_ptr() as *const c_void).expect("valid stream");
        let OwnedDesc::Stream(_, buf, blobs, ..) = owned else { panic!("expected Stream") };
        assert_eq!(blobs.len(), 1);
        assert_eq!(&*blobs[0], shader.as_slice());
        let rebased = u64::from_le_bytes(buf[8..16].try_into().unwrap()) as usize;
        assert_eq!(rebased, blobs[0].as_ptr() as usize);
        assert_ne!(rebased, shader.as_ptr() as usize);
        assert_eq!(&buf[32..48], &[0u8; 16], "zero-len shader entry cleared");
        assert_eq!(&buf[56..72], &[0u8; 16], "cached PSO cleared");

        // A retained stream must not extend the title's root-signature lifetime. Translation
        // replaces it, while the shader payload remains rebased to recipe-owned bytes.
        let mut rooted = [0u8; 40];
        rooted[0..4].copy_from_slice(&0u32.to_le_bytes());
        rooted[8..16].copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
        rooted[16..20].copy_from_slice(&25u32.to_le_bytes());
        rooted[24..32].copy_from_slice(&(shader.as_ptr() as u64).to_le_bytes());
        rooted[32..40].copy_from_slice(&(shader.len() as u64).to_le_bytes());
        let rooted_desc = [rooted.len(), rooted.as_ptr() as usize];
        let OwnedDesc::Stream(_, rooted_buf, rooted_blobs, ..) = own_stream(rooted_desc.as_ptr().cast()).unwrap() else {
            panic!("expected Stream")
        };
        assert_eq!(&rooted_buf[8..16], &[0; 8]);
        assert_eq!(u64::from_le_bytes(rooted_buf[24..32].try_into().unwrap()) as usize, rooted_blobs[0].as_ptr() as usize);
    }
}

unsafe extern "system" fn fake_create_pso_null_ok(
    _: *mut c_void,
    _: *const c_void,
    _: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !ppv.is_null() {
        *ppv = std::ptr::null_mut();
    }
    S_OK
}

unsafe extern "system" fn fake_create_compute_unexpected(
    _: *mut c_void,
    _: *const c_void,
    _: *const GUID,
    _: *mut *mut c_void,
) -> HRESULT {
    panic!("CreateComputePipelineState must not be called when mesh PSO out-pointer is null");
}

/// (`driver_identity` asks the device for its adapter: no adapter has LUID 0, so no identity)
unsafe extern "system" fn fake_adapter_luid(_: *mut c_void, luid: *mut windows::Win32::Foundation::LUID) {
    *luid = Default::default();
}

#[test]
fn finish_two_pass_rejects_null_mesh_out_pointer() {
    let iface = layout::find("ID3D12Device2").expect("ID3D12Device2 layout");
    let pso_slot = layout::slot(iface, "CreatePipelineState").expect("CreatePipelineState slot");
    let cs_slot = layout::slot(iface, "CreateComputePipelineState").expect("CreateComputePipelineState slot");
    let luid_slot = layout::slot(iface, "GetAdapterLuid").expect("GetAdapterLuid slot");
    let mut pc = vec![0usize; iface.methods.len()];
    pc[pso_slot] = fake_create_pso_null_ok as usize;
    pc[cs_slot] = fake_create_compute_unexpected as usize;

    // the object's own table (after the PC table's address): what a direct COM call reads
    let mut ext_buf = vec![0usize; 1 + iface.methods.len()];
    ext_buf[0] = pc.as_ptr() as usize;
    ext_buf[1 + luid_slot] = fake_adapter_luid as usize;
    let ext_vtbl = ext_buf.as_ptr() as usize + std::mem::size_of::<usize>();
    let mut fake_dev = [ext_vtbl];
    let this = fake_dev.as_mut_ptr() as *mut c_void;

    // Unique synthetic sampler key so we never touch global ABI_RS or real sampler caches.
    let sampler: crate::gpu::recomp::pso::StaticSampler = ([0x55AA_1968, 0xCAFE_1968, 0xBEEF_1968, 0x0001_1968], true);
    let key = (this as usize, sampler.0.iter().copied().chain([1u32]).collect::<Vec<_>>());
    let other_key = (0x0D15_71C7usize, key.1.clone());

    struct Cleanup {
        ext: usize,
        keys: Vec<(usize, Vec<u32>)>,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            CLASSES.lock().unwrap().retain(|c| c.ext != self.ext);
            if let Some(m) = ABI_RS_SAMPLERS.lock().unwrap().as_mut() {
                for key in &self.keys { m.remove(key); }
            };
        }
    }
    CLASSES.lock().unwrap().push(Class {
        orig: pc.as_ptr() as usize,
        kind: Kind::Device,
        ext: ext_vtbl,
        iface,
        public: iface.methods.len(),
        scanned: iface.methods.len(),
    });
    {
        let mut roots = ABI_RS_SAMPLERS.lock().unwrap();
        let roots = roots.get_or_insert_with(HashMap::new);
        roots.insert(key.clone(), 0x1234_5678);
        roots.insert(other_key.clone(), 0x8765_4321);
    }
    assert_eq!(unsafe { abi_rs_for(this, &[sampler]) }, Some(0x1234_5678 as *mut c_void));
    assert_eq!(unsafe { abi_rs_for(other_key.0 as *mut c_void, &[sampler]) }, Some(0x8765_4321 as *mut c_void));
    let _cleanup = Cleanup { ext: ext_vtbl, keys: vec![key, other_key] };

    let make_tp = || crate::gpu::recomp::pso::TwoPass {
        cs: vec![0; 16],
        draw: TwoPassDraw::Mesh,
        ms: vec![0; 16],
        record: crate::gpu::recomp::MsInterface { outputs: Vec::new(), threads: 32, max_vertices: 3, max_primitives: 1, params: None },
        mesh_groups_per_record: 1,
        samplers: vec![sampler],
    };
    let stream = StreamOut::default();
    let iid = pc_iid(Kind::PipelineState);

    unsafe {
        // Case 1: driver returns S_OK but leaves *ppv == null
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = finish_two_pass(this, &stream, make_tp(), 0x1234_5678 as *mut c_void, &[], 0, "MS", &iid, &mut out);
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());

        // Case 2: caller passes ppv == null
        let hr = finish_two_pass(this, &stream, make_tp(), 0x1234_5678 as *mut c_void, &[], 0, "MS", &iid, std::ptr::null_mut());
        assert_eq!(hr, E_INVALIDARG);
    }
}

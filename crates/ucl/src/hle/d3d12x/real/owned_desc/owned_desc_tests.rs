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

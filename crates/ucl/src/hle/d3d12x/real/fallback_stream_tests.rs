use super::*;

#[test]
fn a_stream_counts_referenced_shader_code_not_its_descriptors() {
    let mut stream = StreamOut::default();
    stream.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &[0; 11]);
    stream.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &[0; 7]);
    stream.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &u32::MAX);
    assert_eq!(stream.shader_bytes(), 18);
    assert_ne!(stream.0.len(), stream.shader_bytes(), "the stream stores bytecode descriptors, not code");
}

/// A stream whose SizeInBytes ends inside its last subobject's payload (a VS subobject with
/// 8 of its 16 bytecode bytes) is not rewritten: None, not a range panic in the device hook
/// (which aborts the title). The whole subobject gets the stand-in VS.
#[test]
fn a_stream_ending_inside_a_payload_is_not_rewritten() {
    let vs = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS.0 as u64;
    let stream = [vs, 0x1234, 0x10];
    unsafe {
        let cut: [usize; 2] = [16, stream.as_ptr() as usize];
        assert!(fallback_stream(cut.as_ptr() as *const u8).is_none());
        let whole: [usize; 2] = [24, stream.as_ptr() as usize];
        let (buf, size) = fallback_stream(whole.as_ptr() as *const u8).expect("a whole VS subobject");
        assert_eq!((buf.len(), size), (24, [24, 0]));
        assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), dummy().vs.len() as u64);
    }
}

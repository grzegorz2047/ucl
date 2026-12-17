#![cfg(feature = "t-d3d12x-real")]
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

#[test]
fn fallback_stream_normalizes_patch_and_rect_topology_and_clears_view_instancing() {
    let vs = [1u8, 2, 3, 4];
    let hs = [5u8, 6, 7, 8];
    let locs = [D3D12_VIEW_INSTANCE_LOCATION { ViewportArrayIndex: 1, RenderTargetArrayIndex: 2 }];

    let run = |topo: D3D12_PRIMITIVE_TOPOLOGY_TYPE| {
        let mut s = StreamOut::default();
        s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        s.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, &hs);
        s.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, &topo);
        s.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING,
            &D3D12_VIEW_INSTANCING_DESC {
                ViewInstanceCount: locs.len() as u32,
                pViewInstanceLocations: locs.as_ptr(),
                Flags: D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING,
            },
        );
        let desc = [s.0.len(), s.0.as_ptr() as usize];
        let (buf, _) = unsafe { fallback_stream(desc.as_ptr().cast()) }.expect("fallback stream");
        let subs = stream_subobjects(&buf).expect("subobjects");
        let (_, hs_p) = subs.iter().find(|(ty, _)| *ty == 4).expect("HS");
        assert!(hs_p.iter().all(|&b| b == 0), "HS must be zeroed on stand-in");
        let (_, vi_p) = subs.iter().find(|(ty, _)| *ty == 22).expect("VIEW_INSTANCING");
        assert!(vi_p.iter().all(|&b| b == 0), "VIEW_INSTANCING must be zeroed on stand-in");
        let (_, topo_p) = subs.iter().find(|(ty, _)| *ty == 14).expect("PRIMITIVE_TOPOLOGY");
        D3D12_PRIMITIVE_TOPOLOGY_TYPE(i32::from_le_bytes(topo_p[0..4].try_into().unwrap()))
    };

    assert_eq!(run(D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH), D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    assert_eq!(run(D3D12_PRIMITIVE_TOPOLOGY_TYPE(RECT_LIST_TYPE)), D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    assert_eq!(run(D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE), D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE);
}

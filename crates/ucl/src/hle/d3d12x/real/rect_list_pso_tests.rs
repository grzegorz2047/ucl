#![cfg(feature = "t-d3d12x-real")]
use super::*;

const REFUSED: HRESULT = 0x8007_0057u32 as i32;

fn with_gs(gs: &[u8]) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC { GS: D3D12_SHADER_BYTECODE { pShaderBytecode: gs.as_ptr() as _, BytecodeLength: gs.len() }, ..Default::default() }
}

/// A pipeline the driver refuses with the rect list GS is made again without it, once; one
/// it accepts keeps the GS, and a refused pipeline without a rect list GS is not retried.
#[test]
fn a_refused_rect_list_gs_is_retried_without_it() {
    let gs = [0u8; 4];
    let mut copy = with_gs(&gs);
    let mut calls = Vec::new();
    let hr = retry_without_rect_gs(&mut copy, true, |c| {
        calls.push(c.GS.pShaderBytecode.is_null());
        if c.GS.pShaderBytecode.is_null() {
            0
        } else {
            REFUSED
        }
    });
    assert_eq!((hr, calls), (0, vec![false, true]));
    let mut copy = with_gs(&gs);
    let mut n = 0;
    assert_eq!(
        retry_without_rect_gs(&mut copy, true, |_| {
            n += 1;
            0
        }),
        0
    );
    assert!(n == 1 && !copy.GS.pShaderBytecode.is_null());
    let mut n = 0;
    assert_eq!(
        retry_without_rect_gs(&mut copy, false, |_| {
            n += 1;
            REFUSED
        }),
        REFUSED
    );
    assert!(n == 1 && !copy.GS.pShaderBytecode.is_null());

    for rejected in [E_OUTOFMEMORY, 0x887A_0005u32 as i32, 0x8000_4005u32 as i32] {
        let mut copy = with_gs(&gs);
        let mut n = 0;
        assert_eq!(retry_without_rect_gs(&mut copy, true, |_| { n += 1; rejected }), rejected);
        assert_eq!(n, 1, "{rejected:#x} must not be treated as a rect-GS rejection");
    }
    let mut copy = with_gs(&gs);
    let mut n = 0;
    assert_eq!(retry_without_rect_gs(&mut copy, true, |_| { n += 1; if n == 1 { E_INVALIDARG } else { E_OUTOFMEMORY } }), E_OUTOFMEMORY);
    assert_eq!(n, 2, "the retry's HRESULT is returned unchanged");
}

/// `has_rect_list_gs`: a pipeline made with the rect list GS, not one made again without it
/// (or never given it), and not once its address is forgotten.
#[test]
fn pipelines_with_the_rect_list_gs_are_known_until_forgotten() {
    let gs = [0u8; 4];
    let (kept, dropped, none) = (0x7E57_1000usize, 0x7E57_2000usize, 0x7E57_3000usize);
    let mut copy = with_gs(&gs);
    note_rect_list_gs(kept, &copy, true);
    assert!(retry_without_rect_gs(&mut copy, true, |c| if c.GS.pShaderBytecode.is_null() { 0 } else { REFUSED }) == 0);
    note_rect_list_gs(dropped, &copy, true);
    note_rect_list_gs(none, &with_gs(&gs), false);
    assert!(has_rect_list_gs(kept) && !has_rect_list_gs(dropped) && !has_rect_list_gs(none) && !has_rect_list_gs(0));
    forget_pso(kept);
    assert!(!has_rect_list_gs(kept));

    // A reused address without rect_list_gs clears any stale tag immediately.
    note_rect_list_gs(kept, &with_gs(&gs), true);
    assert!(has_rect_list_gs(kept));
    note_rect_list_gs(kept, &with_gs(&gs), false);
    assert!(!has_rect_list_gs(kept));
}

#[test]
fn create_graphics_pso_cached_clears_used_rect_gs_when_gs_fallback_runs() {
    let gs = [0u8; 4];
    let mut copy = with_gs(&gs);
    let build = create_graphics_pso_cached(
        &mut copy,
        None,
        true,
        |_| panic!("unexpected stale cache callback"),
        |_, _, f| (f(), std::time::Duration::ZERO),
        |c| if c.GS.pShaderBytecode.is_null() { 0 } else { REFUSED },
    );
    assert_eq!(build.hr, 0);
    assert!(!build.used_rect_gs, "GS-less fallback must clear used_rect_gs so .plib store is skipped");
    assert!(!build.cache_eligible);
}

/// An untranslated rect list pipeline from a stream gets the PC's topology type (TRIANGLE),
/// as at 956a476; other types, and a direct CreateGraphicsPipelineState, are left as they are.
#[test]
fn untranslated_stream_rect_lists_get_the_pcs_topology_type() {
    let at = |t: i32| D3D12_GRAPHICS_PIPELINE_STATE_DESC { PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE(t), ..Default::default() };
    let desc = |g: &D3D12_GRAPHICS_PIPELINE_STATE_DESC| g as *const _ as *const c_void;
    let (rect, tri) = (at(RECT_LIST_TYPE), at(3));
    unsafe {
        let g = untranslated_stream_desc(desc(&rect), true).expect("a stream's rect list");
        assert_eq!(g.PrimitiveTopologyType, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
        assert!(untranslated_stream_desc(desc(&tri), true).is_none());
        assert!(untranslated_stream_desc(desc(&rect), false).is_none());
    }
}

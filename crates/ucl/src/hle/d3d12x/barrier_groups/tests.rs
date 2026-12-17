#![cfg(feature = "t-d3d12x-misc")]
use super::*;

const ALL: u32 = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
const NO_ACCESS: u32 = 0x8000_0000;

#[test]
fn a_layout_stands_for_the_state_the_pc_has_the_texture_in() {
    assert_eq!(state_of(2, 0x8, false), Some(RENDER_TARGET));
    assert_eq!(state_of(6, 0x80, false), Some(SHADER_RESOURCE));
    assert_eq!(state_of(21, 0x80, false), Some(SHADER_RESOURCE), "the direct queue's own");
    assert_eq!(state_of(3, 0x10, true), Some(UNORDERED_ACCESS));
    assert_eq!(state_of(4, 0x20, true), Some(DEPTH_WRITE));
    assert_eq!(state_of(5, 0x40, true), Some(DEPTH_READ | SHADER_RESOURCE));
    assert_eq!(state_of(6, 0x80, true), Some(SHADER_RESOURCE), "a depth buffer only shaders read");
    assert_eq!(state_of(6, 0x80 | 0x40, true), Some(SHADER_RESOURCE | DEPTH_READ));
    assert_eq!(state_of(31, NO_ACCESS, false), Some(SHADER_RESOURCE | COPY_SOURCE));
    assert_eq!(state_of(0, 0, false), Some(0));
    assert_eq!(state_of(UNDEFINED, NO_ACCESS, false), None);
    assert_eq!(state_of(12, 0, false), None, "a video layout");
}

#[test]
fn a_state_the_pcs_texture_or_list_cannot_have_is_left_out_or_refused() {
    // (flags: 1 render target, 2 depth, 4 unordered access, 8 no shader resource)
    assert_eq!(legal(RENDER_TARGET, 0x1, true), Some(RENDER_TARGET));
    assert_eq!(legal(RENDER_TARGET, 0x0, true), None, "the PC's copy is no render target");
    assert_eq!(legal(UNORDERED_ACCESS, 0x1, true), None);
    assert_eq!(legal(DEPTH_WRITE, 0x1, true), None);
    assert_eq!(legal(SHADER_RESOURCE | DEPTH_READ, 0x0, true), Some(SHADER_RESOURCE), "not a depth buffer");
    assert_eq!(legal(SHADER_RESOURCE | DEPTH_READ, 0x2 | 0x8, true), Some(DEPTH_READ), "a depth buffer no shader reads");
    assert_eq!(legal(0, 0x0, true), Some(0));
    // a compute list
    assert_eq!(legal(SHADER_RESOURCE, 0x0, false), Some(0x40));
    assert_eq!(legal(UNORDERED_ACCESS, 0x4, false), Some(UNORDERED_ACCESS));
    assert_eq!(legal(RENDER_TARGET, 0x1, false), None);
    assert_eq!(legal(DEPTH_READ | SHADER_RESOURCE, 0x2, false), None);
    assert_eq!(legal(COPY_SOURCE | SHADER_RESOURCE, 0x0, false), Some(COPY_SOURCE | 0x40));
}

#[test]
fn a_range_names_its_subresources_or_all_of_them() {
    // an index
    assert_eq!(subresources([u32::MAX, 0, 0, 0, 0, 0], 4, 2, 1), None);
    assert_eq!(subresources([5, 0, 0, 0, 0, 0], 4, 2, 1).as_deref(), Some(&[5][..]));
    assert_eq!(subresources([0, 0, 0, 0, 0, 0], 1, 1, 1), None, "the one there is");
    // a range: all of it, a level of each slice, the stencil plane
    assert_eq!(subresources([0, 4, 0, 2, 0, 1], 4, 2, 1), None);
    assert_eq!(subresources([1, 1, 0, 2, 0, 1], 4, 2, 1).as_deref(), Some(&[1, 5][..]));
    assert_eq!(subresources([0, 1, 0, 1, 1, 1], 1, 1, 2).as_deref(), Some(&[1][..]));
    assert_eq!(subresources([0, 1, 0, 0, 0, 0], 1, 1, 1), None, "no slices and planes named: one of each");
    // past the texture: what there is of it
    assert_eq!(subresources([2, 8, 0, 1, 0, 1], 4, 1, 1).as_deref(), Some(&[2, 3][..]));
    // large partial ranges stay exact instead of widening to ALL_SUBRESOURCES
    let expected_65: Vec<u32> = (0..130).step_by(2).collect();
    let expected_100: Vec<u32> = (0..200).step_by(2).collect();
    assert_eq!(subresources([0, 1, 0, 65, 0, 1], 2, 66, 1).as_deref(), Some(expected_65.as_slice()));
    assert_eq!(subresources([0, 1, 0, 100, 0, 1], 2, 100, 1).as_deref(), Some(expected_100.as_slice()));
    assert_eq!(subresources([0, 2, 0, 66, 0, 1], 2, 66, 1), None, "genuine full range uses ALL");
}

#[test]
fn subresources_inline_vs_heap_overflow_boundary() {
    // Full range / ALL returns None (no buffer needed).
    assert!(subresources([u32::MAX, 0, 0, 0, 0, 0], 4, 5, 1).is_none());
    assert!(subresources([0, 4, 0, 5, 0, 1], 4, 5, 1).is_none());

    // Single subresource index stays inline.
    let single = subresources([7, 0, 0, 0, 0, 0], 4, 5, 1).expect("single index");
    assert!(single.is_inline());
    assert_eq!(single.as_slice(), &[7]);

    // Exactly INLINE_SUBRESOURCES (16) subresources stays inline on the stack.
    let at_limit = subresources([0, 4, 0, 4, 0, 1], 4, 5, 1).expect("16 subresources");
    assert!(at_limit.is_inline(), "count == {INLINE_SUBRESOURCES} must use inline storage");
    let expected_16: Vec<u32> = (0..16).collect();
    assert_eq!(at_limit.as_slice(), expected_16.as_slice());

    // INLINE_SUBRESOURCES + 1 (17) overflows cleanly to heap Vec with exact indices.
    let over_limit = subresources([0, 1, 0, 17, 0, 1], 2, 18, 1).expect("17 subresources");
    assert!(!over_limit.is_inline(), "count > {INLINE_SUBRESOURCES} must overflow to heap");
    let expected_17: Vec<u32> = (0..34).step_by(2).collect();
    assert_eq!(over_limit.as_slice(), expected_17.as_slice());

    // Out-of-bounds empty partial range stays inline with len 0.
    let empty = subresources([4, 2, 0, 1, 0, 1], 4, 1, 1).expect("empty range");
    assert!(empty.is_inline());
    assert!(empty.as_slice().is_empty());
}

fn t(res: usize, layout: (u32, u32), access: (u32, u32)) -> Texture {
    Texture { sync: (0, 0), access, layout, res, range: [u32::MAX, 0, 0, 0, 0, 0] }
}

#[test]
fn pt40_compute_last_drives_undefined_direct_transition() {
    let mut last = std::collections::HashMap::<usize, Tracked>::new();
    let _ = transitions_of_with_noop(
        &[t(99, (26, 25), (0, 0))],
        true,
        &mut |_| Some((false, 1, 1, 1)),
        &mut |res, _, apply| apply(last.entry(res).or_default()),
        &mut |_| false,
        &mut |_| {},
    );
    assert_eq!(last[&99].at(0), Some(0x840));
    let out = run(&[t(99, (UNDEFINED, 8), (0, 0))], &mut last);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].2, 0x840);
    assert_eq!(last[&99].at(0), Some(COPY_DEST));
}

fn run(b: &[Texture], last: &mut std::collections::HashMap<usize, Tracked>) -> Vec<(usize, u32, u32, u32, u32)> {
    let out = transitions_of_with_noop(
        b,
        false,
        &mut |res| match res {
            0xBAD => None,
            0xA2 => Some((false, 2, 2, 1)),
            0xD2 => Some((true, 2, 1, 2)),
            _ => Some((res == 0xD, 1, 1, if res == 0xD { 2 } else { 1 })),
        },
        &mut |res, _, apply| apply(last.entry(res).or_default()),
        &mut |_| false,
        &mut |_| {},
    );
    out.iter().map(|w| ((w[2] as u64 | (w[3] as u64) << 32) as usize, w[4], w[5], w[6], w[1])).collect()
}

#[test]
fn copy_source_does_not_spread_to_other_sampled_mips_and_slices() {
    let mut last = Default::default();
    let mut copy = t(0xA2, (6, 7), (0x80, 0x800));
    copy.range = [1, 1, 1, 1, 0, 1];
    let srv = t(0xA2, (UNDEFINED, 6), (NO_ACCESS, 0x80));
    assert_eq!(run(&[srv, copy, srv], &mut last), [
        (0xA2, 3, SHADER_RESOURCE, COPY_SOURCE, 0),
        (0xA2, 3, COPY_SOURCE, SHADER_RESOURCE, 0),
    ]);
    assert_eq!(run(&[t(0xA2, (UNDEFINED, 2), (NO_ACCESS, 8))], &mut last),
        [(0xA2, ALL, SHADER_RESOURCE, RENDER_TARGET, 0)]);
}

#[test]
fn depth_copy_restores_only_known_subresources_and_respects_split() {
    let mut last = Default::default();
    let mut copy = t(0xD2, (5, 7), (0x40, 0x800));
    copy.range = [2, 0, 0, 0, 0, 0];
    let read = t(0xD2, (UNDEFINED, 5), (NO_ACCESS, 0x40));
    let state = DEPTH_READ | SHADER_RESOURCE;
    assert_eq!(run(&[copy, read], &mut last), [
        (0xD2, 2, state, COPY_SOURCE, 0),
        (0xD2, 2, COPY_SOURCE, state, 0),
    ]);
    let mut first = t(0xD2, (UNDEFINED, 7), (NO_ACCESS, 0x800));
    first.range = [1, 0, 0, 0, 0, 0];
    first.sync = (0x4, SYNC_SPLIT);
    let mut second = first;
    second.sync = (SYNC_SPLIT, 0x8);
    assert_eq!(run(&[first, second, read], &mut last), [
        (0xD2, 1, state, COPY_SOURCE, BEGIN_ONLY),
        (0xD2, 1, state, COPY_SOURCE, END_ONLY),
        (0xD2, 1, COPY_SOURCE, state, 0),
    ]);
}

#[test]
fn subresource_copy_expands_only_exact_states_and_collapses_after_restore() {
    let mut last = Default::default();
    let srv = t(0xA2, (UNDEFINED, 6), (NO_ACCESS, 0x80));
    assert!(run(&[srv], &mut last).is_empty());
    // Interleaved legacy copies and layout barriers on different slices.
    for sub in [1, 3] {
        last.get_mut(&0xA2).unwrap().set_one(sub, COPY_SOURCE);
    }
    let mut dst = t(0xA2, (UNDEFINED, 8), (NO_ACCESS, 0x400));
    dst.range = [0, 1, 0, 2, 0, 1];
    assert_eq!(run(&[dst], &mut last), [
        (0xA2, 0, SHADER_RESOURCE, COPY_DEST, 0),
        (0xA2, 2, SHADER_RESOURCE, COPY_DEST, 0),
    ]);
    assert_eq!(run(&[srv], &mut last), [
        (0xA2, 0, COPY_DEST, SHADER_RESOURCE, 0),
        (0xA2, 1, COPY_SOURCE, SHADER_RESOURCE, 0),
        (0xA2, 2, COPY_DEST, SHADER_RESOURCE, 0),
        (0xA2, 3, COPY_SOURCE, SHADER_RESOURCE, 0),
    ]);
    assert!(last[&0xA2].uniform());
    assert!(last[&0xA2].overrides.is_none());
    let mut invalid = t(0xA2, (6, 8), (0x80, 0x400));
    invalid.range = [4, 0, 0, 0, 0, 0];
    assert!(run(&[invalid, srv], &mut last).is_empty());
    invalid.res = 0xA;
    assert!(run(&[invalid], &mut last).is_empty());
    assert!(!last.contains_key(&0xA));
}

#[test]
fn texture_barriers_become_transitions_between_their_layouts_states() {
    let mut last = Default::default();
    // render target → sampled → render target
    assert_eq!(run(&[t(0xA, (2, 6), (0x8, 0x80))], &mut last), [(0xA, ALL, RENDER_TARGET, SHADER_RESOURCE, 0)]);
    assert_eq!(run(&[t(0xA, (6, 2), (0x80, 0x8))], &mut last), [(0xA, ALL, SHADER_RESOURCE, RENDER_TARGET, 0)]);
    // a depth buffer into unordered access and out of it
    assert_eq!(run(&[t(0xD, (4, 3), (0x20, 0x10)), t(0xD, (3, 6), (0x10, 0x80))], &mut last), [(0xD, ALL, DEPTH_WRITE, UNORDERED_ACCESS, 0), (0xD, ALL, UNORDERED_ACCESS, SHADER_RESOURCE, 0)]);
    // only the access changes: nothing to move
    assert_eq!(run(&[t(0xA, (3, 3), (0x10, 0x10)), t(0xA, (6, 21), (0x80, 0x80))], &mut last), []);
    // not a texture UCL can ask, and no resource
    assert_eq!(run(&[t(0xBAD, (2, 6), (0x8, 0x80)), t(0, (2, 6), (0x8, 0x80))], &mut last), []);
}

#[test]
fn the_undefined_layout_moves_nothing_and_is_left_from_where_the_texture_was() {
    let mut last = Default::default();
    // never moved here: where it goes is noted, nothing is sent
    assert_eq!(run(&[t(0xB, (UNDEFINED, 2), (NO_ACCESS, 0x8))], &mut last), []);
    assert_eq!(last[&0xB].states, [Some(RENDER_TARGET), None]);
    // to the undefined layout: it stays a render target
    assert_eq!(run(&[t(0xB, (2, UNDEFINED), (0x8, NO_ACCESS))], &mut last), []);
    assert_eq!(last[&0xB].states, [Some(RENDER_TARGET), None]);
    // from it into unordered access: from the render target it still is
    assert_eq!(run(&[t(0xB, (UNDEFINED, 3), (NO_ACCESS, 0x10))], &mut last), [(0xB, ALL, RENDER_TARGET, UNORDERED_ACCESS, 0)]);
    // and where it already is: nothing
    assert_eq!(run(&[t(0xB, (UNDEFINED, 3), (NO_ACCESS, 0x10))], &mut last), []);
    // a texture first seen leaving for the undefined layout is where it says it was
    assert_eq!(run(&[t(0xC, (6, UNDEFINED), (0x80, NO_ACCESS))], &mut last), []);
    assert_eq!(last[&0xC].states, [Some(SHADER_RESOURCE), None]);
}

#[test]
fn the_halves_of_a_split_barrier_are_the_pcs_begin_and_end() {
    let mut last = Default::default();
    let mut first = t(0xA, (2, 6), (0x8, 0x80));
    first.sync = (0x4, SYNC_SPLIT);
    let mut second = first;
    second.sync = (SYNC_SPLIT, 0x8);
    assert_eq!(run(&[first], &mut last), [(0xA, ALL, RENDER_TARGET, SHADER_RESOURCE, BEGIN_ONLY)]);
    assert_eq!(run(&[second], &mut last), [(0xA, ALL, RENDER_TARGET, SHADER_RESOURCE, END_ONLY)]);
}

#[test]
fn a_ranged_barrier_names_each_subresource() {
    let mut last = Default::default();
    let mut b = t(0xD, (4, 6), (0x20, 0x80));
    b.range = [0, 1, 0, 1, 1, 1];
    assert_eq!(run(&[b], &mut last), [(0xD, 1, DEPTH_WRITE, SHADER_RESOURCE, 0)], "the stencil plane of a one-level depth buffer");
}

#[test]
fn depth_and_stencil_planes_track_independent_states() {
    let mut last = Default::default();
    // Put both planes into DEPTH_WRITE, then move only stencil (plane 1) to SHADER_RESOURCE.
    assert_eq!(run(&[t(0xD, (UNDEFINED, 4), (NO_ACCESS, 0x20))], &mut last), []);
    let mut stencil_srv = t(0xD, (4, 6), (0x20, 0x80));
    stencil_srv.range = [0, 1, 0, 1, 1, 1];
    assert_eq!(run(&[stencil_srv], &mut last), [(0xD, 1, DEPTH_WRITE, SHADER_RESOURCE, 0)]);
    assert_eq!(last[&0xD].states, [Some(DEPTH_WRITE), Some(SHADER_RESOURCE)]);

    // Moving plane 0 from UNDEFINED -> SHADER_RESOURCE must still emit DEPTH_WRITE -> SHADER_RESOURCE
    // rather than thinking plane 0 is already SHADER_RESOURCE.
    let mut depth_from_undef = t(0xD, (UNDEFINED, 6), (NO_ACCESS, 0x80));
    depth_from_undef.range = [0, 1, 0, 1, 0, 1];
    assert_eq!(run(&[depth_from_undef], &mut last), [(0xD, 0, DEPTH_WRITE, SHADER_RESOURCE, 0)]);

    // Now diverge planes again (plane 0 -> DEPTH_WRITE, plane 1 stays SHADER_RESOURCE) and
    // transition ALL subresources from UNDEFINED -> COPY_SOURCE: emits one per-plane transition each.
    let mut depth_write = t(0xD, (6, 4), (0x80, 0x20));
    depth_write.range = [0, 1, 0, 1, 0, 1];
    assert_eq!(run(&[depth_write], &mut last), [(0xD, 0, SHADER_RESOURCE, DEPTH_WRITE, 0)]);
    assert_eq!(
        run(&[t(0xD, (UNDEFINED, 7), (NO_ACCESS, 0x200))], &mut last),
        [(0xD, 0, DEPTH_WRITE, COPY_SOURCE, 0), (0xD, 1, SHADER_RESOURCE, COPY_SOURCE, 0)]
    );
    // Once both planes agree (COPY_SOURCE), an ALL-subresource UNDEFINED transition emits ALL.
    assert_eq!(
        run(&[t(0xD, (UNDEFINED, 4), (NO_ACCESS, 0x20))], &mut last),
        [(0xD, ALL, COPY_SOURCE, DEPTH_WRITE, 0)]
    );
}

#[test]
fn group_sync_access_classifies_writes_reads_and_splits() {
    // Write -> Read (RAW) with active syncs requires barrier.
    assert!(group_sync_access_needs_uav(0x4, 0x4, ACCESS_UNORDERED_ACCESS, 0x80));
    // Read -> Write (WAR) requires barrier.
    assert!(group_sync_access_needs_uav(0x4, 0x4, 0x80, ACCESS_UNORDERED_ACCESS));
    // COMMON (0) conservatively treated as potential write.
    assert!(group_sync_access_needs_uav(0x4, 0x4, ACCESS_COMMON, 0x80));
    // Pure read-to-read (SRV -> COPY_SOURCE) does NOT need global UAV barrier.
    assert!(!group_sync_access_needs_uav(
        0x4,
        0x4,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
        D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
    ));
    // Non-UAV write accesses (COPY_DEST, DEPTH_STENCIL_WRITE, STREAM_OUTPUT) MUST require barrier.
    assert!(group_sync_access_needs_uav(
        D3D12_BARRIER_SYNC_COPY.0 as u32,
        D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32,
        D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
        D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32,
    ));
    assert!(group_sync_access_needs_uav(
        D3D12_BARRIER_SYNC_DEPTH_STENCIL.0 as u32,
        D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32,
        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
    ));
    assert!(group_sync_access_needs_uav(
        D3D12_BARRIER_SYNC_DRAW.0 as u32,
        D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32,
        D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0 as u32,
        D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32,
    ));
    // NO_ACCESS -> SRV does NOT need global UAV barrier.
    assert!(!group_sync_access_needs_uav(0x4, 0x4, ACCESS_NO_ACCESS, 0x80));
    // SYNC_NONE on either side does NOT need global UAV barrier.
    assert!(!group_sync_access_needs_uav(0, 0x4, ACCESS_UNORDERED_ACCESS, 0x80));
    assert!(!group_sync_access_needs_uav(0x4, 0, ACCESS_UNORDERED_ACCESS, 0x80));
    // SYNC_SPLIT begin-only (SyncAfter == SYNC_SPLIT) defers to the matching END_ONLY.
    assert!(!group_sync_access_needs_uav(0x4, SYNC_SPLIT, ACCESS_UNORDERED_ACCESS, 0x80));
    // SYNC_SPLIT end-only (SyncBefore == SYNC_SPLIT) DOES execute the barrier.
    assert!(group_sync_access_needs_uav(SYNC_SPLIT, 0x4, ACCESS_UNORDERED_ACCESS, 0x80));
}

#[test]
fn plan_barriers_classifies_global_buffer_and_fallback() {
    unsafe {
        // Empty / null falls back conservatively to global UAV(NULL).
        let empty = plan_barriers(0, std::ptr::null(), true);
        assert!(empty.need_global_uav);
        assert!(!empty.tex_only_no_uav);

        // GLOBAL barrier with UAV write -> needs global UAV(NULL).
        let gb_write = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x4),
            SyncAfter: D3D12_BARRIER_SYNC(0x4),
            AccessBefore: D3D12_BARRIER_ACCESS(ACCESS_UNORDERED_ACCESS as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(0x80),
        };
        let grp_write = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb_write },
        };
        let p_write = plan_barriers(1, &grp_write as *const _ as *const c_void, true);
        assert!(p_write.need_global_uav);
        assert!(!p_write.tex_only_no_uav);

        // GLOBAL barrier with read-only access (SRV -> COPY_SOURCE) -> no global UAV(NULL) needed.
        let gb_read = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x4),
            SyncAfter: D3D12_BARRIER_SYNC(0x4),
            AccessBefore: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
        };
        let grp_read = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb_read },
        };
        let p_read = plan_barriers(1, &grp_read as *const _ as *const c_void, true);
        assert!(!p_read.need_global_uav);
        assert!(p_read.enhanced_global.is_none());

        // GLOBAL barrier with COPY_DEST -> VERTEX_BUFFER MUST NOT be dropped; translates into
        // enhanced_global preserving SYNC_COPY/ACCESS_COPY_DEST -> SYNC_VERTEX_SHADING/ACCESS_VERTEX_BUFFER.
        let gb_copy_vb = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COPY,
            SyncAfter: D3D12_BARRIER_SYNC_VERTEX_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
            AccessAfter: D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
        };
        let grp_copy_vb = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb_copy_vb },
        };
        let p_copy_vb = plan_barriers(1, &grp_copy_vb as *const _ as *const c_void, true);
        assert!(p_copy_vb.need_global_uav);
        let eg = p_copy_vb.enhanced_global.expect("COPY_DEST -> VERTEX_BUFFER enhanced_global");
        assert_eq!(eg.SyncBefore, D3D12_BARRIER_SYNC_COPY);
        assert_eq!(eg.AccessBefore, D3D12_BARRIER_ACCESS_COPY_DEST);
        assert_eq!(
            eg.SyncAfter,
            D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_VERTEX_SHADING.0 | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0),
        );
        assert_ne!(eg.AccessAfter.0 & D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0, 0);

        // BUFFER barrier with DEPTH_STENCIL_WRITE / STREAM_OUTPUT / COPY_DEST -> captured into enhanced_global.
        for (sb, sa, ab, aa) in [
            (
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            ),
            (
                D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                D3D12_BARRIER_SYNC_PIXEL_SHADING,
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            ),
            (
                D3D12_BARRIER_SYNC_DRAW,
                D3D12_BARRIER_SYNC_VERTEX_SHADING,
                D3D12_BARRIER_ACCESS_STREAM_OUTPUT,
                D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
            ),
        ] {
            let bb = D3D12_BUFFER_BARRIER {
                SyncBefore: sb,
                SyncAfter: sa,
                AccessBefore: ab,
                AccessAfter: aa,
                pResource: std::mem::ManuallyDrop::new(None),
                Offset: 0,
                Size: u64::MAX,
            };
            let grp = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &bb },
            };
            let p = plan_barriers(1, &grp as *const _ as *const c_void, true);
            assert!(p.need_global_uav, "non-UAV write barrier ({ab:?} -> {aa:?}) must not be dropped");
            let eg = p.enhanced_global.expect("enhanced_global must be populated");
            assert_ne!(eg.SyncBefore.0 & sb.0, 0);
            assert_ne!(eg.AccessBefore.0 & ab.0, 0);
            assert_ne!(eg.SyncAfter.0 & sa.0, 0);
            assert_ne!(eg.AccessAfter.0 & aa.0, 0);
        }

        // BUFFER barrier with UAV write -> needs global UAV(NULL) (UMA window aliasing).
        let bb_write = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x4),
            SyncAfter: D3D12_BARRIER_SYNC(0x4),
            AccessBefore: D3D12_BARRIER_ACCESS(ACCESS_UNORDERED_ACCESS as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(0x80),
            pResource: std::mem::ManuallyDrop::new(None),
            Offset: 0,
            Size: u64::MAX,
        };
        let grp_buf = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &bb_write },
        };
        let p_buf = plan_barriers(1, &grp_buf as *const _ as *const c_void, true);
        assert!(p_buf.need_global_uav);

        // Scoped barriers toggle defaults off and supports `elide_only` and `1` (`Full`).
        assert_eq!(
            super::super::barrier_stats::scoped_barriers_mode(),
            super::super::barrier_stats::ScopedBarriersMode::Off
        );
        assert!(!super::super::barrier_stats::scoped_barriers_enabled());
        assert_eq!(
            super::super::barrier_stats::parse_scoped_barriers_mode(None),
            super::super::barrier_stats::ScopedBarriersMode::Off
        );
        assert_eq!(
            super::super::barrier_stats::parse_scoped_barriers_mode(Some("0")),
            super::super::barrier_stats::ScopedBarriersMode::Off
        );
        assert_eq!(
            super::super::barrier_stats::parse_scoped_barriers_mode(Some("elide_only")),
            super::super::barrier_stats::ScopedBarriersMode::ElideOnly
        );
        assert_eq!(
            super::super::barrier_stats::parse_scoped_barriers_mode(Some("elide")),
            super::super::barrier_stats::ScopedBarriersMode::ElideOnly
        );
        assert_eq!(
            super::super::barrier_stats::parse_scoped_barriers_mode(Some("1")),
            super::super::barrier_stats::ScopedBarriersMode::Full
        );
        assert_eq!(
            super::super::barrier_stats::parse_scoped_barriers_mode(Some("full")),
            super::super::barrier_stats::ScopedBarriersMode::Full
        );
        {
            let _g = super::super::barrier_stats::set_scoped_barriers_mode_for_test(
                super::super::barrier_stats::ScopedBarriersMode::ElideOnly,
            );
            assert_eq!(
                super::super::barrier_stats::scoped_barriers_mode(),
                super::super::barrier_stats::ScopedBarriersMode::ElideOnly
            );
            assert!(!super::super::barrier_stats::scoped_barriers_enabled());
        }
        {
            let _g = super::super::barrier_stats::set_scoped_barriers_for_test(true);
            assert!(super::super::barrier_stats::scoped_barriers_enabled());
        }
        assert!(!super::super::barrier_stats::scoped_barriers_enabled());
        assert!(!super::super::barrier_stats::scoped_indirect_barriers_enabled());
    }
}

#[test]
fn tex_desc_cache_hits_for_adopted_skips_unadopted_and_evicts_on_forget() {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    let make_desc = |dim, mips: u16, depth_or_array: u16, fmt: i32, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
        Dimension: dim,
        MipLevels: mips,
        DepthOrArraySize: depth_or_array,
        Format: DXGI_FORMAT(fmt),
        Flags: flags,
        ..Default::default()
    };

    let adopted_ptr = 0x7E57_B001usize;
    let unadopted_ptr = 0x7E57_B002usize;
    forget(adopted_ptr);
    forget(unadopted_ptr);

    // 1. Null pointer and buffer descriptors return None and never cache.
    let mut queries = 0u32;
    assert_eq!(
        resolve_tex_desc(0, || true, || {
            queries += 1;
            Some(make_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1, 1, 28, D3D12_RESOURCE_FLAG_NONE))
        }),
        None
    );
    assert_eq!(queries, 0);
    assert_eq!(
        resolve_tex_desc(adopted_ptr, || true, || {
            queries += 1;
            Some(make_desc(D3D12_RESOURCE_DIMENSION_BUFFER, 1, 1, 0, D3D12_RESOURCE_FLAG_NONE))
        }),
        None
    );
    assert_eq!(queries, 1);

    // 2. Unadopted resource (`adopted == false`) is NEVER inserted into DESC_CACHE (every lookup queries).
    let tex_color = make_desc(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        4,
        2,
        28, // R8G8B8A8_UNORM
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let mut unadopted_queries = 0u32;
    for _ in 0..2 {
        let got = resolve_tex_desc(unadopted_ptr, || false, || {
            unadopted_queries += 1;
            Some(tex_color)
        })
        .expect("unadopted tex desc");
        assert_eq!(got.shape(), (false, 4, 2, 1));
        assert_eq!(got.format, 28);
    }
    assert_eq!(unadopted_queries, 2, "unadopted resources must never populate DESC_CACHE");

    // 3. Adopted resource (`adopted == true`) queries once on miss, then serves hits without calling query/adopted.
    let mut adopted_queries = 0u32;
    let mut adopted_checks = 0u32;
    let first = resolve_tex_desc(
        adopted_ptr,
        || {
            adopted_checks += 1;
            true
        },
        || {
            adopted_queries += 1;
            Some(tex_color)
        },
    )
    .expect("adopted first lookup");
    assert_eq!(first.shape(), (false, 4, 2, 1));
    assert_eq!(adopted_queries, 1);
    assert_eq!(adopted_checks, 1);

    let hit = resolve_tex_desc(
        adopted_ptr,
        || panic!("cache hit must not re-check is_adopted"),
        || panic!("cache hit must not re-query GetDesc"),
    )
    .expect("adopted cache hit");
    assert_eq!(hit, first);

    // 4. `forget(res)` evicts the entry so address reuse with a different texture desc never observes stale data.
    forget(adopted_ptr);
    let tex_depth = make_desc(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        1,
        1,
        44, // R24G8_TYPELESS -> 2 planes
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    );
    let reused = resolve_tex_desc(
        adopted_ptr,
        || true,
        || {
            adopted_queries += 1;
            Some(tex_depth)
        },
    )
    .expect("reused address lookup after forget");
    assert_eq!(adopted_queries, 2, "address reuse after forget must re-query GetDesc");
    assert_eq!(reused.shape(), (true, 1, 1, 2));
    assert_eq!(reused.format, 44);
    assert_ne!(reused, first);

    // 5. Texture3D maps array size to 1 (matching D3D12 subresource math).
    forget(adopted_ptr);
    let tex_3d = make_desc(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 3, 16, 28, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let got_3d = resolve_tex_desc(adopted_ptr, || true, || Some(tex_3d)).expect("3D texture");
    assert_eq!(got_3d.shape(), (false, 3, 1, 1));

    forget(adopted_ptr);
    forget(unadopted_ptr);
}

#[test]
fn tex_desc_cache_aborts_stale_insert_on_concurrent_forget_and_handles_uncacheable() {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    let make_desc = |mips: u16, fmt: i32, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        MipLevels: mips,
        DepthOrArraySize: 1,
        Format: DXGI_FORMAT(fmt),
        Flags: flags,
        ..Default::default()
    };

    let ptr = 0x7E57_B101usize;
    forget(ptr);

    let tex_old = make_desc(2, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let tex_new = make_desc(5, 44, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);

    // 1. Concurrent `forget(ptr)` during `query()` advances `FORGET_GEN`, so `store_tex_desc`
    //    must abort inserting the stale pre-forget desc (even though `resolve_tex_desc` returns
    //    the queried desc to the racing caller).
    let got_racing = resolve_tex_desc(
        ptr,
        || true,
        || {
            forget(ptr);
            Some(tex_old)
        },
    )
    .expect("racing lookup still returns queried desc");
    assert_eq!(got_racing.format, 28);
    assert_eq!(got_racing.mips, 2);

    // Next lookup MUST miss `DESC_CACHE` and observe the reused texture's new desc.
    let mut queries = 0u32;
    let after_forget = resolve_tex_desc(
        ptr,
        || true,
        || {
            queries += 1;
            Some(tex_new)
        },
    )
    .expect("lookup after TOCTOU abort");
    assert_eq!(queries, 1, "stale pre-forget desc must NOT have been cached");
    assert_eq!(after_forget.format, 44);
    assert_eq!(after_forget.mips, 5);

    // 2. Concurrent `forget(ptr)` during `adopted()` also advances `FORGET_GEN` and aborts insert.
    forget(ptr);
    let _ = resolve_tex_desc(
        ptr,
        || {
            forget(ptr);
            true
        },
        || Some(tex_old),
    )
    .expect("racing adopted lookup");
    let mut queries_after_adopted_race = 0u32;
    let fresh = resolve_tex_desc(
        ptr,
        || true,
        || {
            queries_after_adopted_race += 1;
            Some(tex_new)
        },
    )
    .expect("fresh lookup after adopted-phase TOCTOU abort");
    assert_eq!(queries_after_adopted_race, 1, "forget during adopted() must abort stale insert");
    assert_eq!(fresh.format, 44);

    // Confirm `fresh` is now cached (hit without calling query).
    let hit = resolve_tex_desc(
        ptr,
        || panic!("cache hit must not re-check adopted"),
        || panic!("cache hit must not re-query"),
    )
    .expect("cached hit");
    assert_eq!(hit, fresh);

    // 3. `evict_desc_cache(ptr)` (used before `!last` native decrement in `res_release`) evicts
    //    `DESC_CACHE` and bumps `FORGET_GEN` (aborting concurrent inserts).
    evict_desc_cache(ptr);
    let mut queries_after_evict = 0u32;
    let _ = resolve_tex_desc(
        ptr,
        || true,
        || {
            queries_after_evict += 1;
            evict_desc_cache(ptr);
            Some(tex_old)
        },
    )
    .expect("lookup racing evict_desc_cache");
    assert_eq!(queries_after_evict, 1);
    let mut queries_post_evict_race = 0u32;
    let recached = resolve_tex_desc(
        ptr,
        || true,
        || {
            queries_post_evict_race += 1;
            Some(tex_new)
        },
    )
    .expect("post-evict lookup");
    assert_eq!(queries_post_evict_race, 1, "evict_desc_cache during query must abort stale insert");
    assert_eq!(recached.format, 44);

    // 4. `mark_uncacheable(ptr)` (used when QI hands out a distinct tear-off `*ppv != this`)
    //    evicts any cached entry, suppresses caching on subsequent lookups, and survives
    //    `evict_desc_cache` until `forget(ptr)` clears it on final release / `adopt`.
    mark_uncacheable(ptr);
    let mut uncacheable_queries = 0u32;
    for _ in 0..2 {
        let got = resolve_tex_desc(
            ptr,
            || true,
            || {
                uncacheable_queries += 1;
                Some(tex_old)
            },
        )
        .expect("uncacheable lookup");
        assert_eq!(got.format, 28);
    }
    assert_eq!(uncacheable_queries, 2, "uncacheable resource must never populate DESC_CACHE");

    // Non-final `evict_desc_cache` must preserve the `Uncacheable` mark.
    evict_desc_cache(ptr);
    let mut still_uncacheable = 0u32;
    let _ = resolve_tex_desc(
        ptr,
        || true,
        || {
            still_uncacheable += 1;
            Some(tex_old)
        },
    );
    let _ = resolve_tex_desc(
        ptr,
        || true,
        || {
            still_uncacheable += 1;
            Some(tex_old)
        },
    );
    assert_eq!(still_uncacheable, 2, "evict_desc_cache must preserve Uncacheable");

    // Final `forget(ptr)` clears `Uncacheable` so a newly adopted resource at `ptr` caches again.
    forget(ptr);
    let mut recache_after_forget = 0u32;
    let _ = resolve_tex_desc(
        ptr,
        || true,
        || {
            recache_after_forget += 1;
            Some(tex_new)
        },
    );
    let hit_again = resolve_tex_desc(
        ptr,
        || panic!("should hit after forget cleared Uncacheable"),
        || panic!("should hit after forget cleared Uncacheable"),
    )
    .expect("cached hit after forget");
    assert_eq!(recache_after_forget, 1);
    assert_eq!(hit_again.format, 44);

    forget(ptr);
}

#[test]
fn small_buf_stays_inline_through_limit_spills_and_retains_in_place() {
    let mut buf: SmallBuf<u32, INLINE_PLAN_ITEMS> = SmallBuf::new();
    assert!(buf.is_inline());
    for i in 0..INLINE_PLAN_ITEMS as u32 {
        buf.push(i + 1);
        assert!(buf.is_inline());
    }
    assert_eq!(buf.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);

    // `retain_mut` on inline variant compacts and mutates in place.
    buf.retain_mut(|x| {
        *x *= 10;
        *x % 20 == 0
    });
    assert!(buf.is_inline());
    assert_eq!(buf.as_slice(), &[20, 40, 60, 80]);

    // Pushing past INLINE_PLAN_ITEMS spills cleanly to Heap preserving all items.
    buf.extend([100, 120, 140, 160, 180]);
    assert!(!buf.is_inline());
    assert_eq!(buf.as_slice(), &[20, 40, 60, 80, 100, 120, 140, 160, 180]);

    buf.retain_mut(|x| {
        *x /= 10;
        *x >= 10
    });
    assert_eq!(buf.as_slice(), &[10, 12, 14, 16, 18]);

    let pre_heap: SmallBuf<u32, INLINE_PLAN_ITEMS> = SmallBuf::with_capacity(INLINE_PLAN_ITEMS + 1);
    assert!(!pre_heap.is_inline());
}

#[test]
fn plan_barriers_sets_need_global_uav_on_unemitted_undefined_or_uav_texture_barrier() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    unsafe extern "system" fn get_tex_desc(
        _: *mut c_void,
        out: *mut D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_DESC {
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        });
        out
    }

    let mut vt = Box::new([0usize; 16]);
    vt[10] = get_tex_desc as usize;
    let obj = Box::new(vt.as_ptr());
    let raw = &*obj as *const *const usize as usize;
    let ptr = raw as *mut c_void;

    let make_tb = |lb: u32, la: u32, ab: u32, aa: u32| unsafe {
        D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x100),
            SyncAfter: D3D12_BARRIER_SYNC(0x100),
            AccessBefore: D3D12_BARRIER_ACCESS(ab as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(aa as i32),
            LayoutBefore: D3D12_BARRIER_LAYOUT(lb as i32),
            LayoutAfter: D3D12_BARRIER_LAYOUT(la as i32),
            pResource: std::mem::ManuallyDrop::new(Some(ID3D12Resource::from_raw(ptr))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        }
    };

    unsafe {
        // 1. LayoutBefore == UNDEFINED with missing LAST (`None`) -> 0 transitions, MUST set need_global_uav.
        forget(raw);
        let tb_missing = make_tb(UNDEFINED, 6, NO_ACCESS, 0x80); // UNDEFINED -> SHADER_RESOURCE
        let grp = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_missing },
        };
        let p1 = plan_barriers(1, &grp as *const _ as *const c_void, true);
        assert!(p1.transitions.is_empty());
        assert!(p1.had_unemitted_undefined_or_uav);
        assert!(p1.need_global_uav, "UNDEFINED with missing LAST must fail closed to need_global_uav");

        // 2. LayoutBefore == UNDEFINED with matching LAST (`Some(SHADER_RESOURCE)`) -> 0 transitions, MUST set need_global_uav.
        let p2 = plan_barriers(1, &grp as *const _ as *const c_void, true);
        assert!(p2.transitions.is_empty());
        assert!(p2.had_unemitted_undefined_or_uav);
        assert!(p2.need_global_uav, "UNDEFINED with matching LAST (SRV) must fail closed to need_global_uav");

        // 3. LayoutBefore == UNDEFINED -> UNORDERED_ACCESS:
        //    - missing LAST (`p3`): MUST fail closed to need_global_uav.
        //    - matching LAST == Some(UAV) on non-depth UAV color texture (`p4`): routes into
        //      `scoped_uav` (`barriers_and_copies.rs` enforces `texture_is_known_unaliased` before scoping).
        //    - matching LAST == Some(UAV) on depth texture (`p4_depth`): MUST still fail closed so
        //      no depth/HiZ/twin discard semantics are lost.
        forget(raw);
        let tb_uav = make_tb(UNDEFINED, 3, NO_ACCESS, ACCESS_UNORDERED_ACCESS);
        let grp_uav = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_uav },
        };
        let p3 = plan_barriers(1, &grp_uav as *const _ as *const c_void, true);
        assert!(p3.transitions.is_empty());
        assert!(p3.had_unemitted_undefined_or_uav);
        assert!(p3.need_global_uav, "UNDEFINED -> UAV with missing LAST must fail closed to need_global_uav");

        let p4 = plan_barriers(1, &grp_uav as *const _ as *const c_void, true);
        assert!(p4.transitions.is_empty());
        assert!(p4.scoped_uav.is_empty(), "UNDEFINED -> UAV must never rely on recording-time LAST to skip global sync");
        assert!(p4.had_unemitted_undefined_or_uav);
        assert!(p4.need_global_uav, "UNDEFINED -> UAV with LAST == UAV must fail closed to need_global_uav");

        unsafe extern "system" fn get_depth_uav_desc(
            _: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(39), // R32_TYPELESS
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            });
            out
        }
        let mut depth_vt = Box::new([0usize; 16]);
        depth_vt[10] = get_depth_uav_desc as usize;
        let depth_obj = Box::new(depth_vt.as_ptr());
        let depth_raw = &*depth_obj as *const *const usize as usize;
        let depth_ptr = depth_raw as *mut c_void;
        forget(depth_raw);
        let tb_depth_uav = D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x100),
            SyncAfter: D3D12_BARRIER_SYNC(0x100),
            AccessBefore: D3D12_BARRIER_ACCESS(NO_ACCESS as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(ACCESS_UNORDERED_ACCESS as i32),
            LayoutBefore: D3D12_BARRIER_LAYOUT(UNDEFINED as i32),
            LayoutAfter: D3D12_BARRIER_LAYOUT(3),
            pResource: std::mem::ManuallyDrop::new(Some(ID3D12Resource::from_raw(depth_ptr))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        };
        let grp_depth_uav = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_depth_uav },
        };
        let _seed_depth = plan_barriers(1, &grp_depth_uav as *const _ as *const c_void, true);
        let p4_depth = plan_barriers(1, &grp_depth_uav as *const _ as *const c_void, true);
        assert!(p4_depth.transitions.is_empty());
        assert!(p4_depth.had_unemitted_undefined_or_uav, "depth texture UNDEFINED -> UAV must fail closed");

        // Multi-subresource color UAV texture (`MipLevels = 2`): plane-level `LAST` cannot guarantee
        // every subresource is already in `UNORDERED_ACCESS`, so `UNDEFINED -> UAV` MUST fail closed.
        unsafe extern "system" fn get_multimip_uav_desc(
            _: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 2,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            });
            out
        }
        let mut mm_vt = Box::new([0usize; 16]);
        mm_vt[10] = get_multimip_uav_desc as usize;
        let mm_obj = Box::new(mm_vt.as_ptr());
        let mm_raw = &*mm_obj as *const *const usize as usize;
        let mm_ptr = mm_raw as *mut c_void;
        forget(mm_raw);
        let tb_mm_uav = D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x100),
            SyncAfter: D3D12_BARRIER_SYNC(0x100),
            AccessBefore: D3D12_BARRIER_ACCESS(NO_ACCESS as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(ACCESS_UNORDERED_ACCESS as i32),
            LayoutBefore: D3D12_BARRIER_LAYOUT(UNDEFINED as i32),
            LayoutAfter: D3D12_BARRIER_LAYOUT(3),
            pResource: std::mem::ManuallyDrop::new(Some(ID3D12Resource::from_raw(mm_ptr))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        };
        let grp_mm_uav = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_mm_uav },
        };
        let _seed_mm = plan_barriers(1, &grp_mm_uav as *const _ as *const c_void, true);
        let p4_mm = plan_barriers(1, &grp_mm_uav as *const _ as *const c_void, true);
        assert!(p4_mm.transitions.is_empty());
        assert!(p4_mm.had_unemitted_undefined_or_uav, "multi-subresource color UAV UNDEFINED -> UAV must fail closed");
        assert!(p4_mm.need_global_uav, "multi-subresource color UAV UNDEFINED -> UAV must fail closed to global");
        forget(mm_raw);
        assert!(p4_depth.need_global_uav, "depth texture UNDEFINED -> UAV must fail closed to need_global_uav");
        forget(depth_raw);

        // 4. Control: LayoutBefore == UNDEFINED -> SHADER_RESOURCE when LAST is RENDER_TARGET DOES emit
        //    a real RT -> SRV transition, so need_global_uav stays false.
        forget(raw);
        let tb_seed_rt = make_tb(6, 2, 0x80, 0x4); // SRV -> RT seeds LAST = RENDER_TARGET
        let grp_seed = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_seed_rt },
        };
        let _ = plan_barriers(1, &grp_seed as *const _ as *const c_void, true);
        let p5 = plan_barriers(1, &grp as *const _ as *const c_void, true);
        assert_eq!(p5.transitions.len(), 1);
        assert_eq!((p5.transitions[0][5], p5.transitions[0][6]), (RENDER_TARGET, SHADER_RESOURCE));
        assert!(!p5.had_unemitted_undefined_or_uav);
        assert!(!p5.need_global_uav);
    }

    forget(raw);
}

#[test]
fn plan_barriers_forces_need_global_uav_when_uav_access_uses_non_uav_layouts() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    unsafe extern "system" fn get_tex_desc(
        _: *mut c_void,
        out: *mut D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_DESC {
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        });
        out
    }

    let mut vt = Box::new([0usize; 16]);
    vt[10] = get_tex_desc as usize;
    let obj = Box::new(vt.as_ptr());
    let raw = &*obj as *const *const usize as usize;
    let ptr = raw as *mut c_void;

    let make_tb = |lb: u32, la: u32, ab: u32, aa: u32| unsafe {
        D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x100),
            SyncAfter: D3D12_BARRIER_SYNC(0x100),
            AccessBefore: D3D12_BARRIER_ACCESS(ab as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(aa as i32),
            LayoutBefore: D3D12_BARRIER_LAYOUT(lb as i32),
            LayoutAfter: D3D12_BARRIER_LAYOUT(la as i32),
            pResource: std::mem::ManuallyDrop::new(Some(ID3D12Resource::from_raw(ptr))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        }
    };

    unsafe {
        // 1. RENDER_TARGET (2) -> SHADER_RESOURCE (6) with AccessBefore = UAV:
        //    Emitted legacy transition is RT -> SRV (neither state has UNORDERED_ACCESS bit),
        //    so plan_barriers MUST set need_global_uav = true to guarantee a UAV cache flush.
        forget(raw);
        let tb_ab_uav = make_tb(2, 6, ACCESS_UNORDERED_ACCESS, 0x80);
        let grp_ab = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_ab_uav },
        };
        let p_ab = plan_barriers(1, &grp_ab as *const _ as *const c_void, true);
        assert_eq!(p_ab.transitions.len(), 1);
        assert_eq!((p_ab.transitions[0][5], p_ab.transitions[0][6]), (RENDER_TARGET, SHADER_RESOURCE));
        assert!(p_ab.need_global_uav, "AccessBefore=UAV on non-UAV layouts must force need_global_uav");
        assert!(!p_ab.tex_only_no_uav);

        // 2. RENDER_TARGET (2) -> SHADER_RESOURCE (6) with AccessAfter = UAV: MUST also set need_global_uav.
        forget(raw);
        let tb_aa_uav = make_tb(2, 6, 0x4, ACCESS_UNORDERED_ACCESS);
        let grp_aa = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_aa_uav },
        };
        let p_aa = plan_barriers(1, &grp_aa as *const _ as *const c_void, true);
        assert_eq!(p_aa.transitions.len(), 1);
        assert!(p_aa.need_global_uav, "AccessAfter=UAV on non-UAV layouts must force need_global_uav");
        assert!(!p_aa.tex_only_no_uav);

        // 3. COMMON (0) -> SHADER_RESOURCE (6) with AccessBefore = UAV: MUST also set need_global_uav.
        forget(raw);
        let tb_common_uav = make_tb(0, 6, ACCESS_UNORDERED_ACCESS, 0x80);
        let grp_common = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_common_uav },
        };
        let p_common = plan_barriers(1, &grp_common as *const _ as *const c_void, true);
        assert_eq!(p_common.transitions.len(), 1);
        assert!(p_common.need_global_uav, "AccessBefore=UAV on COMMON -> SRV must force need_global_uav");

        // 4. Control: RENDER_TARGET (2) -> SHADER_RESOURCE (6) with non-UAV accesses keeps need_global_uav = false.
        forget(raw);
        let tb_ctrl = make_tb(2, 6, 0x4, 0x80);
        let grp_ctrl = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_ctrl },
        };
        let p_ctrl = plan_barriers(1, &grp_ctrl as *const _ as *const c_void, true);
        assert_eq!(p_ctrl.transitions.len(), 1);
        assert!(!p_ctrl.need_global_uav);
        assert!(p_ctrl.tex_only_no_uav);
    }

    forget(raw);
}

#[test]
fn plan_barriers_flags_same_layout_rt_and_depth_write_sync() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    unsafe extern "system" fn get_rt_desc(
        _: *mut c_void,
        out: *mut D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_DESC {
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        });
        out
    }
    unsafe extern "system" fn get_ds_desc(
        _: *mut c_void,
        out: *mut D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_DESC {
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(40), // D32_FLOAT
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ..Default::default()
        });
        out
    }

    let mut rt_vt = Box::new([0usize; 16]);
    rt_vt[10] = get_rt_desc as usize;
    let rt_obj = Box::new(rt_vt.as_ptr());
    let rt_raw = &*rt_obj as *const *const usize as usize;

    let mut ds_vt = Box::new([0usize; 16]);
    ds_vt[10] = get_ds_desc as usize;
    let ds_obj = Box::new(ds_vt.as_ptr());
    let ds_raw = &*ds_obj as *const *const usize as usize;

    let make_tb = |raw: usize, sb: D3D12_BARRIER_SYNC, sa: D3D12_BARRIER_SYNC, ab: D3D12_BARRIER_ACCESS, aa: D3D12_BARRIER_ACCESS, lb: u32, la: u32| unsafe {
        D3D12_TEXTURE_BARRIER {
            SyncBefore: sb,
            SyncAfter: sa,
            AccessBefore: ab,
            AccessAfter: aa,
            LayoutBefore: D3D12_BARRIER_LAYOUT(lb as i32),
            LayoutAfter: D3D12_BARRIER_LAYOUT(la as i32),
            pResource: std::mem::ManuallyDrop::new(Some(ID3D12Resource::from_raw(raw as *mut c_void))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        }
    };

    unsafe {
        // 1. Same-layout RENDER_TARGET -> RENDER_TARGET must set had_same_layout_rt_ds,
        //    need_global_uav, and fail-closed full_global_barrier().
        forget(rt_raw);
        let tb_rt = make_tb(
            rt_raw,
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            2,
            2,
        );
        let grp_rt = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_rt },
        };
        let p_rt = plan_barriers(1, &grp_rt as *const _ as *const c_void, true);
        assert!(p_rt.transitions.is_empty());
        assert!(p_rt.had_same_layout_rt_ds);
        assert!(p_rt.need_global_uav);
        assert!(!p_rt.tex_only_no_uav);
        let gb_rt = p_rt.enhanced_global.expect("full global barrier for RT->RT");
        assert!(crate::hle::d3d12x::list_x::enhanced_barriers::is_full_global_sync(&gb_rt));

        // 2. Same-layout DEPTH_STENCIL_WRITE -> DEPTH_STENCIL_WRITE must also flag and fail closed.
        forget(ds_raw);
        let tb_ds = make_tb(
            ds_raw,
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
            4,
            4,
        );
        let grp_ds = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_ds },
        };
        let p_ds = plan_barriers(1, &grp_ds as *const _ as *const c_void, true);
        assert!(p_ds.transitions.is_empty());
        assert!(p_ds.had_same_layout_rt_ds);
        assert!(p_ds.need_global_uav);
        assert!(!p_ds.tex_only_no_uav);
        let gb_ds = p_ds.enhanced_global.expect("full global barrier for DSW->DSW");
        assert!(crate::hle::d3d12x::list_x::enhanced_barriers::is_full_global_sync(&gb_ds));

        // 3. Controls: RT -> SRV transition, SYNC_NONE RT->RT, and same-layout SRV->SRV do NOT flag.
        let tb_rt_to_srv = make_tb(
            rt_raw,
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            2,
            6,
        );
        let grp_rt_to_srv = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_rt_to_srv },
        };
        let p_rt_srv = plan_barriers(1, &grp_rt_to_srv as *const _ as *const c_void, true);
        assert!(!p_rt_srv.had_same_layout_rt_ds);
        assert!(!p_rt_srv.need_global_uav);
        assert_eq!(p_rt_srv.transitions.len(), 1);

        let tb_rt_noop = make_tb(
            rt_raw,
            D3D12_BARRIER_SYNC_NONE,
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_NO_ACCESS,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            2,
            2,
        );
        let grp_rt_noop = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_rt_noop },
        };
        let p_rt_noop = plan_barriers(1, &grp_rt_noop as *const _ as *const c_void, true);
        assert!(!p_rt_noop.had_same_layout_rt_ds);
        assert!(!p_rt_noop.need_global_uav);

        let tb_srv_srv = make_tb(
            rt_raw,
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            6,
            6,
        );
        let grp_srv_srv = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_srv_srv },
        };
        let p_srv_srv = plan_barriers(1, &grp_srv_srv as *const _ as *const c_void, true);
        assert!(!p_srv_srv.had_same_layout_rt_ds);
        assert!(!p_srv_srv.need_global_uav);
    }

    forget(rt_raw);
    forget(ds_raw);
}

#[test]
fn pt40_compute_noop_srv_does_not_narrow_direct_last_state() {
    use std::ffi::c_void;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    unsafe extern "system" fn get_tex_desc(
        _: *mut c_void,
        out: *mut D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_DESC {
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        });
        out
    }

    let mut vt = Box::new([0usize; 16]);
    vt[10] = get_tex_desc as usize;
    let obj = Box::new(vt.as_ptr());
    let raw = &*obj as *const *const usize as usize;
    forget(raw);

    let make_tb = |before: i32, after: i32, acc_b: i32, acc_a: i32| unsafe {
        D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_ALL_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS(acc_b),
            AccessAfter: D3D12_BARRIER_ACCESS(acc_a),
            LayoutBefore: D3D12_BARRIER_LAYOUT(before),
            LayoutAfter: D3D12_BARRIER_LAYOUT(after),
            pResource: std::mem::ManuallyDrop::new(Some(ID3D12Resource::from_raw(raw as *mut c_void))),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
        }
    };

    unsafe {
        // 1. Direct list transitions RT -> SHADER_RESOURCE (0xC0).
        let tb1 = make_tb(2, 6, D3D12_BARRIER_ACCESS_RENDER_TARGET.0, D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0);
        let g1 = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb1 },
        };
        let p1 = plan_barriers(1, &g1 as *const _ as *const c_void, true);
        assert_eq!(p1.transitions.len(), 1);
        assert_eq!(p1.transitions[0][6], SHADER_RESOURCE);

        // 2. Compute list issues no-op SRV -> SRV (0x40 -> 0x40): emits nothing AND must leave LAST at 0xC0!
        let tb2 = make_tb(6, 6, D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0, D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0);
        let g2 = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb2 },
        };
        let p2 = plan_barriers(1, &g2 as *const _ as *const c_void, false);
        assert!(p2.transitions.is_empty());

        // 3. Subsequent direct UNDEFINED -> COPY_DEST must observe full StateBefore == 0xC0 (not narrowed 0x40).
        let tb3 = make_tb(UNDEFINED as i32, 8, D3D12_BARRIER_ACCESS_NO_ACCESS.0, D3D12_BARRIER_ACCESS_COPY_DEST.0);
        let g3 = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb3 },
        };
        let p3 = plan_barriers(1, &g3 as *const _ as *const c_void, true);
        assert_eq!(p3.transitions.len(), 1);
        assert_eq!(p3.transitions[0][5], SHADER_RESOURCE);
        assert_eq!(p3.transitions[0][6], COPY_DEST);
    }

    forget(raw);
}

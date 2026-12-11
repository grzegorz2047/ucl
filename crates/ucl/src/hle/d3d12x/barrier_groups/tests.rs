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

fn run(b: &[Texture], last: &mut std::collections::HashMap<usize, PlaneStates>) -> Vec<(usize, u32, u32, u32, u32)> {
    let state = std::cell::RefCell::new(std::mem::take(last));
    let out = transitions_of(
        b,
        &mut |res| (res != 0xBAD).then_some((res == 0xD, 1, 1, if res == 0xD { 2 } else { 1 })),
        &mut |res| state.borrow().get(&res).copied().unwrap_or([None, None]),
        &mut |res, plane, s, _| {
            state.borrow_mut().entry(res).or_insert([None, None])[plane] = Some(s);
        },
    );
    *last = state.into_inner();
    out.iter().map(|w| ((w[2] as u64 | (w[3] as u64) << 32) as usize, w[4], w[5], w[6], w[1])).collect()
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
    assert_eq!(last.get(&0xB), Some(&[Some(RENDER_TARGET), None]));
    // to the undefined layout: it stays a render target
    assert_eq!(run(&[t(0xB, (2, UNDEFINED), (0x8, NO_ACCESS))], &mut last), []);
    assert_eq!(last.get(&0xB), Some(&[Some(RENDER_TARGET), None]));
    // from it into unordered access: from the render target it still is
    assert_eq!(run(&[t(0xB, (UNDEFINED, 3), (NO_ACCESS, 0x10))], &mut last), [(0xB, ALL, RENDER_TARGET, UNORDERED_ACCESS, 0)]);
    // and where it already is: nothing
    assert_eq!(run(&[t(0xB, (UNDEFINED, 3), (NO_ACCESS, 0x10))], &mut last), []);
    // a texture first seen leaving for the undefined layout is where it says it was
    assert_eq!(run(&[t(0xC, (6, UNDEFINED), (0x80, NO_ACCESS))], &mut last), []);
    assert_eq!(last.get(&0xC), Some(&[Some(SHADER_RESOURCE), None]));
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
    assert_eq!(last.get(&0xD), Some(&[Some(DEPTH_WRITE), Some(SHADER_RESOURCE)]));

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
    assert!(!group_sync_access_needs_uav(0x4, 0x4, 0x80, 0x400));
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

        // GLOBAL barrier with read-only access -> no global UAV(NULL) needed.
        let gb_read = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(0x4),
            SyncAfter: D3D12_BARRIER_SYNC(0x4),
            AccessBefore: D3D12_BARRIER_ACCESS(0x80),
            AccessAfter: D3D12_BARRIER_ACCESS(0x400),
        };
        let grp_read = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb_read },
        };
        let p_read = plan_barriers(1, &grp_read as *const _ as *const c_void, true);
        assert!(!p_read.need_global_uav);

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

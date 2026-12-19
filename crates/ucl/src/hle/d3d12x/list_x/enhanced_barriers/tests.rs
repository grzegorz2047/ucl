#![cfg(feature = "t-d3d12x-real")]
use super::*;
use crate::hle::d3d12x::barrier_stats;
use crate::hle::d3d12x::list_x::{
    PC_GET_TYPE, PC_RESOURCE_BARRIER, flush_pipeline_x, on_create, on_release, uav_barrier_x,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[test]
fn env_gate_defaults_off_and_opt_in_enables_emission() {
    assert!(!parse_env_enhanced_barriers(None));
    assert!(!parse_env_enhanced_barriers(Some("")));
    assert!(parse_env_enhanced_barriers(Some("1")));
    assert!(parse_env_enhanced_barriers(Some("true")));
    assert!(parse_env_enhanced_barriers(Some("ON")));
    assert!(!parse_env_enhanced_barriers(Some("0")));
    assert!(!parse_env_enhanced_barriers(Some("false")));
    assert!(!parse_env_enhanced_barriers(Some("off")));
    assert!(!parse_env_enhanced_barriers(Some("OFF")));

    let spy_hits = Arc::new(AtomicUsize::new(0));
    let spy_hits_cb = spy_hits.clone();
    let _spy = set_barrier_spy_for_test(move |_list, _groups| {
        spy_hits_cb.fetch_add(1, Ordering::Relaxed);
        true
    });

    {
        let _off = set_enhanced_barriers_for_test(Some(false));
        assert!(!enabled());
        let ok = unsafe { emit_global_barrier(0x1000 as *mut c_void, split_chain_inter_piece_barrier()) };
        assert!(!ok, "UCL_ENHANCED_BARRIERS=0 must decline enhanced barrier emission");
        assert_eq!(spy_hits.load(Ordering::Relaxed), 0);
    }
    {
        let _on = set_enhanced_barriers_for_test(Some(true));
        assert!(enabled());
        let before = barrier_stats::enhanced_counts_total().0;
        let ok = unsafe { emit_global_barrier(0x1000 as *mut c_void, split_chain_inter_piece_barrier()) };
        assert!(ok);
        assert_eq!(spy_hits.load(Ordering::Relaxed), 1);
        assert!(barrier_stats::enhanced_counts_total().0 > before);
    }
}

#[test]
fn global_barrier_accum_translates_slot146_conservatively_and_fails_closed() {
    let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    let ps = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
    let all_shading = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
    let ei = D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32;
    let copy = D3D12_BARRIER_SYNC_COPY.0 as u32;
    let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    let srv = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    let indirect = D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32;
    let rt = D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32;
    let copy_dst = D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32;
    let common = D3D12_BARRIER_ACCESS_COMMON.0 as u32;
    let no_access = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;

    // 1. BUFFER compute UAV -> SRV barrier on DIRECT list conservatively ORs UNORDERED_ACCESS,
    //    EXECUTE_INDIRECT, and INDIRECT_ARGUMENT on the after-side.
    let mut acc = GlobalBarrierAccum::new();
    acc.push(cs, cs, uav, srv, true);
    let gb = acc.finish(true).expect("global barrier");
    assert_eq!(gb.SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
    assert_ne!(gb.SyncAfter.0 as u32 & cs, 0);
    assert_ne!(gb.SyncAfter.0 as u32 & ei, 0);
    assert_eq!(gb.AccessBefore, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    assert_ne!(gb.AccessAfter.0 as u32 & srv, 0);
    assert_ne!(gb.AccessAfter.0 as u32 & uav, 0);
    assert_ne!(gb.AccessAfter.0 as u32 & indirect, 0);
    assert!(!is_full_global_sync(&gb));

    // 2. GLOBAL ALL_SHADING barrier conservatively includes EXECUTE_INDIRECT / INDIRECT_ARGUMENT.
    let mut acc = GlobalBarrierAccum::new();
    acc.push(cs, all_shading, uav, srv, false);
    let gb = acc.finish(true).expect("all_shading global barrier");
    assert_ne!(gb.SyncAfter.0 as u32 & all_shading, 0);
    assert_ne!(gb.SyncAfter.0 as u32 & ei, 0);
    assert_ne!(gb.AccessAfter.0 as u32 & indirect, 0);

    // 3. ACCESS_COMMON combined with a narrower barrier MUST NOT narrow COMMON to the narrow bit.
    let mut acc = GlobalBarrierAccum::new();
    // 3. Asymmetric COMMON on either side promotes symmetrically to full global sync (D3D12
    //    Debug Layer rejects `AccessBefore == COMMON && AccessAfter != COMMON`).
    acc.push(cs, cs, common, uav, false);
    acc.push(cs, cs, uav, srv, false);
    let gb = acc.finish(true).expect("common preservation");
    assert!(is_full_global_sync(&gb), "asymmetric COMMON must promote symmetrically, got {gb:?}");

    // 4. NO_ACCESS combined with a real access bit MUST NOT produce `NO_ACCESS | uav`.
    let mut acc = GlobalBarrierAccum::new();
    acc.push(cs, cs, no_access, no_access, false);
    acc.push(cs, cs, uav, srv, false);
    let gb = acc.finish(true).expect("no_access merge");
    assert_eq!(gb.AccessBefore.0 as u32 & no_access, 0);
    assert_eq!(gb.AccessAfter.0 as u32 & no_access, 0);
    assert_ne!(gb.AccessBefore.0 as u32 & uav, 0);

    // 5. Execution-only NO_ACCESS -> NO_ACCESS promotes to full `SYNC_ALL / ACCESS_COMMON` so
    //    `#146` shader/UMA writebacks & cache invalidations are never skipped AND no original
    //    sync stage (such as `RENDER_TARGET -> RESOLVE`) is dropped.
    let mut acc = GlobalBarrierAccum::new();
    acc.push(copy, cs, no_access, no_access, false);
    let gb = acc.finish(true).expect("execution-only barrier");
    assert!(is_full_global_sync(&gb), "COPY -> CS NO_ACCESS must promote to full global sync, got {gb:?}");

    let rt_sync = D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32;
    let resolve_sync = D3D12_BARRIER_SYNC_RESOLVE.0 as u32;
    let mut acc = GlobalBarrierAccum::new();
    acc.push(rt_sync, resolve_sync, no_access, no_access, false);
    let gb = acc.finish(true).expect("rt->resolve execution-only barrier");
    assert!(
        is_full_global_sync(&gb),
        "DIRECT RENDER_TARGET -> RESOLVE NO_ACCESS must promote to full global sync, got {gb:?}"
    );

    // 6. Graphics-only bits on a COMPUTE list (`direct = false`) strip illegal graphics bits and
    //    widen safely to compute-legal scopes instead of dropping synchronization.
    let mut acc = GlobalBarrierAccum::new();
    acc.push(ps, ps, rt, srv, false);
    let gb = acc.finish(false).expect("compute-sanitized barrier");
    assert_eq!(gb.SyncBefore.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_eq!(gb.SyncAfter.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_eq!(gb.AccessBefore.0 as u32 & ACCESS_DIRECT_ONLY, 0);
    assert_eq!(gb.AccessAfter.0 as u32 & ACCESS_DIRECT_ONLY, 0);
    assert_ne!(gb.SyncBefore.0 as u32 & cs, 0);
    assert_ne!(gb.SyncAfter.0 as u32 & cs, 0);

    // 7. Unknown sync bits, SYNC_SPLIT before-half, and explicit fail-closed all yield full sync.
    let mut unk = GlobalBarrierAccum::new();
    unk.push(0x4000_0000, cs, uav, uav, false);
    let mut split = GlobalBarrierAccum::new();
    split.push(SYNC_SPLIT_BITS, cs, uav, uav, false);
    let mut fc = GlobalBarrierAccum::new();
    fc.mark_fail_closed();
    for acc in [unk, split, fc] {
        let gb = acc.finish(true).expect("fail-closed global barrier");
        assert!(is_full_global_sync(&gb), "expected full global sync, got {gb:?}");
    }

    // 8. SYNC_NONE or SYNC_SPLIT end-half are no-ops.
    let mut noop = GlobalBarrierAccum::new();
    noop.push(0, cs, uav, uav, false);
    noop.push(cs, 0, uav, uav, false);
    noop.push(cs, SYNC_SPLIT_BITS, uav, uav, false);
    assert!(noop.finish(true).is_none());

    // 9. `slot146_global_for_plan`:
    //    (a) fails closed if a non-UAV global barrier is combined with a texture UAV transition;
    //    (b) widens SyncBefore/SyncAfter with ALL_SHADING | CLEAR_UNORDERED_ACCESS_VIEW when a
    //        narrow compute-only UAV barrier is combined with a texture UAV transition.
    let mut copy_only = GlobalBarrierAccum::new();
    copy_only.push(copy, copy, copy_dst, copy_dst, false);
    let copy_gb = copy_only.finish(true).unwrap();
    let widened_fail_closed = slot146_global_for_plan(Some(copy_gb), true, true);
    assert!(is_full_global_sync(&widened_fail_closed));

    let mut compute_uav = GlobalBarrierAccum::new();
    compute_uav.push(cs, cs, uav, uav, false);
    let cs_gb = compute_uav.finish(true).unwrap();
    assert_eq!(cs_gb.SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
    let widened_uav = slot146_global_for_plan(Some(cs_gb), true, true);
    let required_sync =
        D3D12_BARRIER_SYNC_ALL_SHADING.0 | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0;
    assert_eq!(widened_uav.SyncBefore.0 & required_sync, required_sync);
    assert_eq!(widened_uav.SyncAfter.0 & required_sync, required_sync);
    assert_ne!(widened_uav.AccessBefore.0 & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0, 0);
    assert_ne!(widened_uav.AccessAfter.0 & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0, 0);
}

#[test]
fn global_barrier_presets_cover_required_sync_and_access_scopes() {
    // 1. slot146_fallback_global_barrier(true) (DIRECT: symmetric RAW/WAW/WAR including RT/BVH, PREDICATION & COPY_DEST)
    let fb_dir = slot146_fallback_global_barrier(true);
    let exp_fb_sync = D3D12_BARRIER_SYNC_ALL_SHADING.0
        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
        | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
        | D3D12_BARRIER_SYNC_INDEX_INPUT.0
        | D3D12_BARRIER_SYNC_COPY.0
        | D3D12_BARRIER_SYNC_PREDICATION.0;
    let exp_fb_access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
        | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
        | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
        | D3D12_BARRIER_ACCESS_COPY_DEST.0
        | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
        | D3D12_BARRIER_ACCESS_PREDICATION.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0;
    assert_eq!(fb_dir.SyncBefore.0 & exp_fb_sync, exp_fb_sync);
    assert_eq!(fb_dir.SyncAfter.0 & exp_fb_sync, exp_fb_sync);
    assert_eq!(fb_dir.AccessBefore.0 & exp_fb_access, exp_fb_access);
    assert_eq!(fb_dir.AccessAfter.0 & exp_fb_access, exp_fb_access);

    // 2. compute_flush_barrier() (COMPUTE: symmetric RAW/WAW/WAR including RT/BVH, zero direct-only bits)
    let cf = compute_flush_barrier();
    assert_eq!(cf, slot146_fallback_global_barrier(false));
    assert_eq!(cf.SyncBefore.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_eq!(cf.SyncAfter.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_eq!(cf.AccessBefore.0 as u32 & ACCESS_DIRECT_ONLY, 0);
    assert_eq!(cf.AccessAfter.0 as u32 & ACCESS_DIRECT_ONLY, 0);
    let exp_cf_sync = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
        | D3D12_BARRIER_SYNC_ALL_SHADING.0
        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
        | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
        | D3D12_BARRIER_SYNC_COPY.0
        | D3D12_BARRIER_SYNC_PREDICATION.0;
    let exp_cf_access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
        | D3D12_BARRIER_ACCESS_COPY_DEST.0
        | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
        | D3D12_BARRIER_ACCESS_PREDICATION.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0;
    assert_eq!(cf.SyncBefore.0 & exp_cf_sync, exp_cf_sync);
    assert_eq!(cf.SyncAfter.0 & exp_cf_sync, exp_cf_sync);
    assert_eq!(cf.AccessBefore.0 & exp_cf_access, exp_cf_access);
    assert_eq!(cf.AccessAfter.0 & exp_cf_access, exp_cf_access);

    // 3. split_chain_trailing_barrier(true / false)
    let tr_dir = split_chain_trailing_barrier(true);
    let exp_tr_sa = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
        | D3D12_BARRIER_SYNC_ALL_SHADING.0
        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
        | D3D12_BARRIER_SYNC_INDEX_INPUT.0
        | D3D12_BARRIER_SYNC_COPY.0;
    let exp_tr_aa = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
        | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
        | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
        | D3D12_BARRIER_ACCESS_COPY_SOURCE.0;
    assert_eq!(tr_dir.SyncAfter.0 & exp_tr_sa, exp_tr_sa);
    assert_eq!(tr_dir.AccessAfter.0 & exp_tr_aa, exp_tr_aa);

    let tr_comp = split_chain_trailing_barrier(false);
    assert_eq!(tr_comp.SyncBefore.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_eq!(tr_comp.SyncAfter.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_eq!(tr_comp.AccessBefore.0 as u32 & ACCESS_DIRECT_ONLY, 0);
    assert_eq!(tr_comp.AccessAfter.0 as u32 & ACCESS_DIRECT_ONLY, 0);
    assert_ne!(tr_comp.SyncAfter.0 & D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0, 0);
    assert_ne!(tr_comp.SyncAfter.0 & D3D12_BARRIER_SYNC_COPY.0, 0);
    assert_ne!(tr_comp.AccessAfter.0 & D3D12_BARRIER_ACCESS_COPY_SOURCE.0, 0);
    assert_ne!(tr_comp.AccessAfter.0 & D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0, 0);

    // 4. pre_compute_helper_global_barrier()
    let pre = pre_compute_helper_global_barrier();
    let exp_pre_sb = D3D12_BARRIER_SYNC_ALL_SHADING.0
        | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
        | D3D12_BARRIER_SYNC_COPY.0;
    let exp_pre_ab =
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0;
    assert_eq!(pre.SyncBefore.0 & exp_pre_sb, exp_pre_sb);
    assert_eq!(pre.AccessBefore.0 & exp_pre_ab, exp_pre_ab);
    assert_eq!(pre.SyncBefore.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_eq!(pre.SyncAfter.0 as u32 & SYNC_DIRECT_ONLY, 0);

    // 5. Scoped two-pass buffer barrier presets: conservative ALL_SHADING + UAV|SRV scopes on
    //    DIRECT and fail-closed on COPY_*.
    let c2m = two_pass_records_compute_to_mesh(true);
    assert_eq!(c2m.0, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
    assert_eq!(c2m.1, D3D12_BARRIER_SYNC_ALL_SHADING);
    assert_eq!(
        c2m.3.0 & (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0),
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
    );
    let m2c = two_pass_records_mesh_to_compute(true);
    assert_eq!(m2c.0, D3D12_BARRIER_SYNC_ALL_SHADING);
    assert_eq!(m2c.1, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
    let halves = two_pass_records_halves_barrier(true);
    let both = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_ALL_SHADING.0;
    assert_eq!(halves.0.0 & both, both);
    assert_eq!(halves.1.0 & both, both);
    // Compute queue strips direct-only VERTEX_SHADING cleanly.
    assert_eq!(two_pass_records_compute_to_mesh(false).1.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_eq!(two_pass_records_mesh_to_compute(false).0.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_eq!(two_pass_records_halves_barrier(false).0.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_eq!(two_pass_uav_buffer_params(false).0.0 as u32 & SYNC_DIRECT_ONLY, 0);
    // Scoped general/UMA buffer barrier uses explicit non-zero queue-legal buffer sync & access
    // masks (never `ACCESS_COMMON == 0` and never RT_AS bits on non-AS buffers).
    for direct in [true, false] {
        let p = two_pass_uav_buffer_params(direct);
        assert_eq!(p.0, p.1);
        assert_eq!(p.2, p.3);
        assert_ne!(p.2, D3D12_BARRIER_ACCESS_COMMON);
        assert_ne!(p.3, D3D12_BARRIER_ACCESS_COMMON);
        assert_ne!(p.2.0 & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0, 0);
        assert_ne!(p.3.0 & D3D12_BARRIER_ACCESS_COPY_SOURCE.0, 0);
        assert_ne!(p.2.0 & D3D12_BARRIER_ACCESS_COPY_DEST.0, 0);
        assert_eq!(
            p.2.0
                & (D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
                    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0),
            0,
            "D3D12_BUFFER_BARRIER on non-AS UAV buffers must not include RT_AS access bits"
        );
        if !direct {
            assert_eq!(p.0.0 as u32 & SYNC_DIRECT_ONLY, 0);
            assert_eq!(p.2.0 as u32 & ACCESS_DIRECT_ONLY, 0);
        } else {
            assert_ne!(p.0.0 & D3D12_BARRIER_SYNC_INDEX_INPUT.0, 0);
            assert_ne!(p.2.0 & D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0, 0);
        }
    }
    // Copy-queue global barrier contains ONLY SYNC_COPY + COPY_DEST|COPY_SOURCE.
    let copy_gb = copy_queue_global_barrier();
    assert_eq!(copy_gb.SyncBefore, D3D12_BARRIER_SYNC_COPY);
    assert_eq!(copy_gb.SyncAfter, D3D12_BARRIER_SYNC_COPY);
    assert_eq!(
        copy_gb.AccessBefore,
        D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_COPY_DEST.0 | D3D12_BARRIER_ACCESS_COPY_SOURCE.0)
    );
    assert_eq!(copy_gb.AccessAfter, copy_gb.AccessBefore);
    // Scratch transitions map the 4 two-pass states and fail closed (None) on COPY_*.
    assert!(two_pass_scratch_transition_params(
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS
    ).is_some());
    assert!(two_pass_scratch_transition_params(
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
    ).is_some());
    assert!(two_pass_scratch_transition_params(
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS
    ).is_some());
    assert!(two_pass_scratch_transition_params(
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        D3D12_RESOURCE_STATE_COMMON
    ).is_some());
    assert!(two_pass_scratch_transition_params(
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS
    ).is_none());
    assert!(two_pass_scratch_transition_params(
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE
    ).is_none());
}

#[test]
fn slot146_uav_barrier_x_and_compute_flush_emit_enhanced_global_and_respect_opt_out() {
    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        ty: D3D12_COMMAND_LIST_TYPE,
        legacy_barriers: AtomicUsize,
    }
    unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        (*(this as *const FakeList)).ty
    }
    unsafe extern "system" fn fake_resource_barrier(this: *mut c_void, n: u32, _: *const [u32; 8]) {
        (*(this as *const FakeList)).legacy_barriers.fetch_add(n as usize, Ordering::Relaxed);
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[PC_GET_TYPE] = fake_get_type as usize;
    orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
    let mut ext_vt = [0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let mut list = FakeList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        legacy_barriers: AtomicUsize::new(0),
    };
    let list_ptr = (&mut list as *mut FakeList).cast::<c_void>();
    unsafe { on_create(list_ptr, 0xA100, 0, D3D12_COMMAND_LIST_TYPE_DIRECT) };

    // Build a console #146 group: 1 BUFFER barrier (COMPUTE UAV -> COMPUTE SRV).
    #[repr(C)]
    struct ConsoleBufferBarrier {
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
        resource: usize,
        offset: u64,
        size: u64,
    }
    #[repr(C)]
    struct ConsoleBarrierGroup {
        ty: u32,
        num: u32,
        ptr: *const c_void,
    }
    let buf_b = ConsoleBufferBarrier {
        sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
        sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
        access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
        access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
        resource: 0xDEAD_0001,
        offset: 0,
        size: u64::MAX,
    };
    let group = ConsoleBarrierGroup {
        ty: 2, // D3D12_BARRIER_TYPE_BUFFER
        num: 1,
        ptr: (&buf_b as *const ConsoleBufferBarrier).cast::<c_void>(),
    };

    let recorded: Arc<Mutex<Vec<(D3D12_BARRIER_TYPE, Option<D3D12_GLOBAL_BARRIER>)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let rec_cb = recorded.clone();
    let _spy = set_barrier_spy_for_test(move |_list, groups| {
        let mut out = rec_cb.lock().unwrap();
        for g in groups {
            assert_ne!(g.Type, D3D12_BARRIER_TYPE_TEXTURE, "must never emit texture enhanced barriers");
            let gb = if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                Some(unsafe { *g.Anonymous.pGlobalBarriers })
            } else {
                None
            };
            out.push((g.Type, gb));
        }
        true
    });

    // 1. Enabled: `#146 BUFFER` group emits a single `D3D12_GLOBAL_BARRIER` and ZERO legacy barriers.
    {
        let _on = set_enhanced_barriers_for_test(Some(true));
        crate::hle::d3d12x::bind::mark_uav_dirty(list_ptr);
        unsafe { uav_barrier_x(list_ptr, 1, (&group as *const ConsoleBarrierGroup).cast::<c_void>()) };
        assert_eq!(list.legacy_barriers.load(Ordering::Relaxed), 0);
        let events = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, D3D12_BARRIER_TYPE_GLOBAL);
        let gb = events[0].1.expect("global barrier payload");
        assert_eq!(gb.SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_ne!(gb.SyncAfter.0 & D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0, 0);
        // Narrow compute barrier must NOT mark the list globally UAV-clean (prevents eliding a
        // later broader barrier).
        assert!(crate::hle::d3d12x::bind::is_uav_dirty(list_ptr));
    }

    // 2. Opt-out (`UCL_ENHANCED_BARRIERS=0`): same `#146` call falls back cleanly to legacy ResourceBarrier.
    {
        let _off = set_enhanced_barriers_for_test(Some(false));
        crate::hle::d3d12x::bind::mark_uav_dirty(list_ptr);
        unsafe { uav_barrier_x(list_ptr, 1, (&group as *const ConsoleBarrierGroup).cast::<c_void>()) };
        assert_eq!(list.legacy_barriers.load(Ordering::Relaxed), 1);
        assert!(recorded.lock().unwrap().is_empty());
    }

    // 3. Compute-queue `flush_barrier`: uses `compute_flush_barrier` when enabled, legacy when off.
    let mut comp_list = FakeList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
        legacy_barriers: AtomicUsize::new(0),
    };
    let comp_ptr = (&mut comp_list as *mut FakeList).cast::<c_void>();
    unsafe { on_create(comp_ptr, 0xA200, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE) };
    {
        let _on = set_enhanced_barriers_for_test(Some(true));
        unsafe { flush_pipeline_x(comp_ptr, 0, 0, 0) };
        assert_eq!(comp_list.legacy_barriers.load(Ordering::Relaxed), 0);
        let events = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].1, Some(compute_flush_barrier()));
    }
    {
        let _off = set_enhanced_barriers_for_test(Some(false));
        unsafe { flush_pipeline_x(comp_ptr, 0, 0, 0) };
        assert_eq!(comp_list.legacy_barriers.load(Ordering::Relaxed), 1);
        assert!(recorded.lock().unwrap().is_empty());
    }

    // 4. Full-mode aliased texture UAV->UAV fallback combined with a COPY-only BUFFER group
    //    must route through `slot146_global_for_plan` (failing closed to full global sync rather
    //    than emitting only the COPY barrier).
    {
        let _on = set_enhanced_barriers_for_test(Some(true));
        let _full = barrier_stats::set_scoped_barriers_mode_for_test(
            barrier_stats::ScopedBarriersMode::Full,
        );
        // Unreadable fake texture pointer -> `resolve_scoped_uav_targets` returns None (aliased fallback).
        let copy_buf = ConsoleBufferBarrier {
            sync_before: D3D12_BARRIER_SYNC_COPY.0 as u32,
            sync_after: D3D12_BARRIER_SYNC_COPY.0 as u32,
            access_before: D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
            access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
            resource: 0xDEAD_0002,
            offset: 0,
            size: u64::MAX,
        };
        let tex_uav = D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            LayoutBefore: D3D12_BARRIER_LAYOUT(3), // UNORDERED_ACCESS
            LayoutAfter: D3D12_BARRIER_LAYOUT(3),  // same-state UAV->UAV
            pResource: ManuallyDrop::new(unsafe {
                std::mem::transmute_copy::<usize, Option<ID3D12Resource>>(&0xDEAD_0003usize)
            }),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                NumMipLevels: 0,
                FirstArraySlice: 0,
                NumArraySlices: 0,
                FirstPlane: 0,
                NumPlanes: 0,
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
        let groups = [
            ConsoleBarrierGroup {
                ty: 2, // BUFFER
                num: 1,
                ptr: (&copy_buf as *const ConsoleBufferBarrier).cast::<c_void>(),
            },
            ConsoleBarrierGroup {
                ty: 1, // TEXTURE
                num: 1,
                ptr: (&tex_uav as *const D3D12_TEXTURE_BARRIER).cast::<c_void>(),
            },
        ];
        crate::hle::d3d12x::bind::mark_uav_dirty(list_ptr);
        unsafe { uav_barrier_x(list_ptr, groups.len() as u32, groups.as_ptr().cast::<c_void>()) };
        let events = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(events.len(), 1);
        let gb = events[0].1.expect("global barrier payload");
        assert!(
            is_full_global_sync(&gb),
            "Full-mode aliased UAV fallback + COPY buffer group must widen via slot146_global_for_plan, got {gb:?}"
        );
    }

    on_release(list_ptr as usize);
    on_release(comp_ptr as usize);
    crate::hle::d3d12x::bind::forget(list_ptr);
    crate::hle::d3d12x::bind::forget(comp_ptr);
}

#[test]
fn native_barrier_cache_probes_qi_once_follows_vtable_swap_and_handles_tearoff_and_unsupported() {
    #[repr(C)]
    struct FakeCl7 {
        vt: AtomicUsize,
        qi_calls: AtomicUsize,
        release_calls: AtomicUsize,
        tearoff_ptr: AtomicUsize,
        calls: Mutex<Vec<(u8, u32)>>,
    }
    #[repr(C)]
    struct FakeTearoff {
        vt: *const usize,
        parent: *const FakeCl7,
    }

    unsafe extern "system" fn fake_addref(_: *mut c_void) -> u32 { 2 }
    unsafe extern "system" fn fake_release_direct(this: *mut c_void) -> u32 {
        (*(this as *const FakeCl7)).release_calls.fetch_add(1, Ordering::Relaxed);
        1
    }
    unsafe extern "system" fn fake_qi_direct(
        this: *mut c_void,
        riid: *const windows::core::GUID,
        ppv: *mut *mut c_void,
    ) -> i32 {
        (*(this as *const FakeCl7)).qi_calls.fetch_add(1, Ordering::Relaxed);
        if !riid.is_null() && *riid == ID3D12GraphicsCommandList7::IID {
            *ppv = this;
            0
        } else {
            *ppv = std::ptr::null_mut();
            0x8000_4002u32 as i32
        }
    }
    unsafe extern "system" fn fake_qi_unsupported(
        this: *mut c_void,
        _: *const windows::core::GUID,
        ppv: *mut *mut c_void,
    ) -> i32 {
        (*(this as *const FakeCl7)).qi_calls.fetch_add(1, Ordering::Relaxed);
        *ppv = std::ptr::null_mut();
        0x8000_4002u32 as i32
    }
    unsafe extern "system" fn fake_qi_tearoff(
        this: *mut c_void,
        riid: *const windows::core::GUID,
        ppv: *mut *mut c_void,
    ) -> i32 {
        let obj = &*(this as *const FakeCl7);
        obj.qi_calls.fetch_add(1, Ordering::Relaxed);
        if !riid.is_null() && *riid == ID3D12GraphicsCommandList7::IID {
            *ppv = obj.tearoff_ptr.load(Ordering::Acquire) as *mut c_void;
            0
        } else {
            *ppv = std::ptr::null_mut();
            0x8000_4002u32 as i32
        }
    }
    unsafe extern "system" fn fake_barrier_v1(this: *mut c_void, n: u32, _: *const D3D12_BARRIER_GROUP) {
        (*(this as *const FakeCl7)).calls.lock().unwrap().push((1, n));
    }
    unsafe extern "system" fn fake_barrier_v2(this: *mut c_void, n: u32, _: *const D3D12_BARRIER_GROUP) {
        (*(this as *const FakeCl7)).calls.lock().unwrap().push((2, n));
    }
    unsafe extern "system" fn fake_release_tearoff(this: *mut c_void) -> u32 {
        let parent = &*(*(this as *const FakeTearoff)).parent;
        parent.release_calls.fetch_add(1, Ordering::Relaxed);
        1
    }
    unsafe extern "system" fn fake_barrier_tearoff(this: *mut c_void, n: u32, _: *const D3D12_BARRIER_GROUP) {
        let parent = &*(*(this as *const FakeTearoff)).parent;
        parent.calls.lock().unwrap().push((3, n));
    }

    let _on = set_enhanced_barriers_for_test(Some(true));

    // 1. DirectSlot: 1 QI, zero QI on subsequent calls, refreshes slot 80 on vtable swap.
    let mut vt1 = [0usize; PC_BARRIER + 1];
    vt1[0] = fake_qi_direct as usize;
    vt1[1] = fake_addref as usize;
    vt1[2] = fake_release_direct as usize;
    vt1[PC_BARRIER] = fake_barrier_v1 as usize;
    let mut vt2 = vt1;
    vt2[PC_BARRIER] = fake_barrier_v2 as usize;

    let direct = Box::new(FakeCl7 {
        vt: AtomicUsize::new(vt1.as_ptr() as usize),
        qi_calls: AtomicUsize::new(0),
        release_calls: AtomicUsize::new(0),
        tearoff_ptr: AtomicUsize::new(0),
        calls: Mutex::new(Vec::new()),
    });
    let direct_ptr = &*direct as *const FakeCl7 as *mut c_void;
    unsafe {
        on_create(direct_ptr, 0xE701, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert!(emit_global_barrier(direct_ptr, split_chain_inter_piece_barrier()));
        assert!(emit_global_barrier(direct_ptr, split_chain_inter_piece_barrier()));
        assert_eq!(direct.qi_calls.load(Ordering::Relaxed), 1);
        assert_eq!(direct.release_calls.load(Ordering::Relaxed), 1);
        direct.vt.store(vt2.as_ptr() as usize, Ordering::Release);
        assert!(emit_global_barrier(direct_ptr, split_chain_inter_piece_barrier()));
        assert_eq!(direct.qi_calls.load(Ordering::Relaxed), 1);
    }
    assert_eq!(*direct.calls.lock().unwrap(), vec![(1, 1), (1, 1), (2, 1)]);
    // The primed list now uses v2. Re-enter through the recording-local
    // wrapper; a test override or a live vtable change must not be hidden.
    direct.calls.lock().unwrap().clear();
    unsafe {
        let cl = ID3D12GraphicsCommandList::from_raw_borrowed(&direct_ptr).unwrap();
        let mut chain = SplitChainBarriers::new(cl);
        assert_eq!(chain.lookups, 0);
        for _ in 0..127 { assert!(chain.emit()); }
        assert_eq!(chain.lookups, 1);
        {
            let _off = set_enhanced_barriers_for_test(Some(false));
            assert!(!chain.emit());
        }
        {
            let _spy = set_barrier_spy_for_test(|_, _| false);
            assert!(!chain.emit());
        }
        assert_eq!(chain.lookups, 1);
        direct.vt.store(vt1.as_ptr() as usize, Ordering::Release);
        assert!(chain.emit());
        assert!(chain.emit());
        assert_eq!(chain.lookups, 2);
        let mut next = SplitChainBarriers::new(cl);
        assert!(next.emit());
        assert_eq!(next.lookups, 1);
    }
    let mut want = vec![(2, 1); 127];
    want.extend([(1, 1); 3]);
    assert_eq!(*direct.calls.lock().unwrap(), want);
    assert_eq!(direct.qi_calls.load(Ordering::Relaxed), 1);
    assert_eq!(direct.release_calls.load(Ordering::Relaxed), 1);
    on_release(direct_ptr as usize);

    // 2. Unsupported: 1 QI, cached.
    let mut vt_unsup = [0usize; PC_BARRIER + 1];
    vt_unsup[0] = fake_qi_unsupported as usize;
    vt_unsup[1] = fake_addref as usize;
    vt_unsup[2] = fake_release_direct as usize;
    // A different list may reuse the same address after final Release.
    // Its unsupported interface must not inherit the previous direct slot.
    direct.vt.store(vt_unsup.as_ptr() as usize, Ordering::Release);
    unsafe {
        on_create(direct_ptr, 0xE704, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let cl = ID3D12GraphicsCommandList::from_raw_borrowed(&direct_ptr).unwrap();
        let mut next = SplitChainBarriers::new(cl);
        assert!(!next.emit());
        assert!(next.direct.is_none());
    }
    assert_eq!(direct.qi_calls.load(Ordering::Relaxed), 2);
    assert_eq!(*direct.calls.lock().unwrap(), want);
    on_release(direct_ptr as usize);
    let unsup = Box::new(FakeCl7 {
        vt: AtomicUsize::new(vt_unsup.as_ptr() as usize),
        qi_calls: AtomicUsize::new(0),
        release_calls: AtomicUsize::new(0),
        tearoff_ptr: AtomicUsize::new(0),
        calls: Mutex::new(Vec::new()),
    });
    let unsup_ptr = &*unsup as *const FakeCl7 as *mut c_void;
    unsafe {
        on_create(unsup_ptr, 0xE702, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let cl = ID3D12GraphicsCommandList::from_raw_borrowed(&unsup_ptr).unwrap();
        let mut chain = SplitChainBarriers::new(cl);
        assert!(!chain.emit());
        assert!(!chain.emit());
        assert_eq!(chain.lookups, 2);
        assert!(chain.direct.is_none());
    }
    assert_eq!(unsup.qi_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        LISTS.with_if_present(unsup_ptr as usize, |s| s.native_barrier_cache),
        Some(NativeBarrierCache::Unsupported)
    );
    on_release(unsup_ptr as usize);

    // 3. Tearoff: QI on demand and balanced Release.
    let mut vt_tp = [0usize; PC_BARRIER + 1];
    vt_tp[0] = fake_qi_tearoff as usize;
    vt_tp[1] = fake_addref as usize;
    vt_tp[2] = fake_release_direct as usize;
    let mut vt_to = [0usize; PC_BARRIER + 1];
    vt_to[1] = fake_addref as usize;
    vt_to[2] = fake_release_tearoff as usize;
    vt_to[PC_BARRIER] = fake_barrier_tearoff as usize;
    let tear_parent = Box::new(FakeCl7 {
        vt: AtomicUsize::new(vt_tp.as_ptr() as usize),
        qi_calls: AtomicUsize::new(0),
        release_calls: AtomicUsize::new(0),
        tearoff_ptr: AtomicUsize::new(0),
        calls: Mutex::new(Vec::new()),
    });
    let tear_obj = Box::new(FakeTearoff {
        vt: vt_to.as_ptr(),
        parent: &*tear_parent as *const FakeCl7,
    });
    tear_parent.tearoff_ptr.store(&*tear_obj as *const FakeTearoff as usize, Ordering::Release);
    let tear_ptr = &*tear_parent as *const FakeCl7 as *mut c_void;
    unsafe {
        on_create(tear_ptr, 0xE703, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let cl = ID3D12GraphicsCommandList::from_raw_borrowed(&tear_ptr).unwrap();
        let mut chain = SplitChainBarriers::new(cl);
        assert!(chain.emit());
        assert!(chain.emit());
        assert_eq!(chain.lookups, 2);
        assert!(chain.direct.is_none());
    }
    assert_eq!(
        LISTS.with_if_present(tear_ptr as usize, |s| s.native_barrier_cache),
        Some(NativeBarrierCache::Tearoff)
    );
    assert_eq!(tear_parent.qi_calls.load(Ordering::Relaxed), 2);
    assert_eq!(tear_parent.release_calls.load(Ordering::Relaxed), 2);
    assert_eq!(*tear_parent.calls.lock().unwrap(), vec![(3, 1), (3, 1)]);
    on_release(tear_ptr as usize);
}

/// Live RTX 3060 / Agility SDK 1.621.0 GPU test:
/// Verifies `ID3D12GraphicsCommandList7::Barrier` (`D3D12_GLOBAL_BARRIER` + `D3D12_BUFFER_BARRIER`)
/// executing real compute UAV write -> enhanced global barrier -> compute UAV read + indirect args
/// write -> enhanced buffer+global barrier -> `ExecuteIndirect` compute dispatch -> readback,
/// alongside a legacy texture `ResourceBarrier` on the same command list AND on a `COMPUTE` queue,
/// with zero D3D12 errors and exact data visibility.
#[test]
fn gpu_agility_1621_enhanced_barriers_live_compute_and_indirect() {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory6,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    let factory: IDXGIFactory6 = match unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) } {
        Ok(f) => f,
        Err(_) => return crate::gpu::recomp::runner::skip_test("no DXGI factory"),
    };
    let candidates = crate::gpu::adapter::candidates(&factory, &crate::gpu::adapter::Selector::Auto);
    let crate::gpu::adapter::Device { device: dev, name, .. } =
        match crate::gpu::adapter::create_device(&factory, &candidates) {
            Ok(d) => d,
            Err(_) => return crate::gpu::recomp::runner::skip_test("no GPU"),
        };

    let caps = crate::hle::d3d12x::agility_features::probe_device(&dev);
    eprintln!(
        "gpu_agility_1621_enhanced_barriers_live_compute_and_indirect: adapter={name:?} agility={:?} enhanced_barriers={}",
        crate::gpu::agility::loaded(),
        caps.enhanced_barriers
    );
    if !caps.enhanced_barriers {
        return crate::gpu::recomp::runner::skip_test("Enhanced Barriers unsupported on this runtime/GPU");
    }

    const COUNT: usize = 64;
    const HLSL_STAGE1: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer bufA : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    bufA.Store(i * 4, 0x1000u + i * 7u);
}
"#;
    const HLSL_STAGE2: &str = r#"
#define RS "UAV(u0), UAV(u1), UAV(u2)"
RWByteAddressBuffer bufA : register(u0);
RWByteAddressBuffer bufB : register(u1);
RWByteAddressBuffer indirectArgs : register(u2);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint v = bufA.Load(i * 4);
    bufB.Store(i * 4, v ^ 0x5A5Au);
    if (i == 0) {
        indirectArgs.Store3(0, uint3(4u, 1u, 1u));
    }
}
"#;
    const HLSL_STAGE3: &str = r#"
#define RS "UAV(u0), UAV(u1)"
RWByteAddressBuffer bufB : register(u0);
RWByteAddressBuffer bufC : register(u1);
[RootSignature(RS)]
[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint v = bufB.Load(i * 4);
    bufC.Store(i * 4, v + 1u);
}
"#;

    let compile_pso = |src: &str| -> (ID3D12RootSignature, ID3D12PipelineState) {
        let dxil = crate::gpu::recomp::dxc::compile(src, "main", "cs_6_0", &[]).expect("dxc compile");
        unsafe {
            let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).expect("root sig");
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr() as *const c_void,
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            };
            let pso = dev.CreateComputePipelineState(&desc).expect("compute pso");
            drop(ManuallyDrop::into_inner(desc.pRootSignature));
            (rs, pso)
        }
    };

    let (rs1, pso1) = compile_pso(HLSL_STAGE1);
    let (rs2, pso2) = compile_pso(HLSL_STAGE2);
    let (rs3, pso3) = compile_pso(HLSL_STAGE3);

    let make_uav_buf = |bytes: u64| -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut out,
            )
            .expect("uav buffer");
        }
        out.unwrap()
    };

    let make_readback = |bytes: u64| -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut out,
            )
            .expect("readback buffer");
        }
        out.unwrap()
    };

    let _on = set_enhanced_barriers_for_test(Some(true));

    unsafe {
        let bytes = (COUNT * 4) as u64;
        let buf_a = make_uav_buf(bytes);
        let buf_b = make_uav_buf(bytes);
        let buf_c = make_uav_buf(bytes);
        // Private COMMON-initial indirect-args buffer that NEVER passes through legacy ResourceBarrier.
        let indirect_args = make_uav_buf(256);
        let rb = make_readback(bytes * 2);

        // Separate 2D texture to prove legacy texture ResourceBarrier mixes legally with
        // D3D12_GLOBAL_BARRIER and private D3D12_BUFFER_BARRIER on the same command list.
        let tex_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut dummy_tex: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &tex_heap,
            D3D12_HEAP_FLAG_NONE,
            &tex_desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut dummy_tex,
        )
        .expect("dummy texture");
        let dummy_tex = dummy_tex.unwrap();

        let arg_desc = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            ..Default::default()
        };
        let csig_desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 12,
            NumArgumentDescs: 1,
            pArgumentDescs: &arg_desc,
            NodeMask: 0,
        };
        let mut dispatch_sig: Option<ID3D12CommandSignature> = None;
        dev.CreateCommandSignature(&csig_desc, None, &mut dispatch_sig).expect("command signature");
        let dispatch_sig = dispatch_sig.unwrap();

        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");

        // --- Part A: DIRECT queue (compute UAV -> enhanced global -> compute UAV + indirect args ->
        //             enhanced buffer+global -> ExecuteIndirect -> enhanced global -> Copy -> readback,
        //             plus legacy texture ResourceBarrier in the exact same command list) ---
        let dq: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("direct queue");
        let da: ID3D12CommandAllocator =
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("direct alloc");
        let dl: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da, None).expect("direct list");
        assert!(dl.cast::<ID3D12GraphicsCommandList7>().is_ok(), "Agility 1.621 must expose ID3D12GraphicsCommandList7");

        on_create(dl.as_raw(), da.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

        // Legacy texture barrier on `dummy_tex` (textures NEVER use enhanced barriers).
        let tex_tr = |before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(dummy_tex.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        dl.ResourceBarrier(&[tex_tr(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);

        // Stage 1: write bufA
        dl.SetComputeRootSignature(&rs1);
        dl.SetPipelineState(&pso1);
        dl.SetComputeRootUnorderedAccessView(0, buf_a.GetGPUVirtualAddress());
        dl.Dispatch(1, 1, 1);

        // Inter-piece enhanced global barrier (COMPUTE -> COMPUTE)
        let global_before = barrier_stats::enhanced_counts_total().0;
        let buf_before = barrier_stats::enhanced_counts_total().1;
        assert!(emit_split_chain_inter_piece(&dl));

        // Stage 2: read bufA -> write bufB and indirect_args=(4,1,1)
        dl.SetComputeRootSignature(&rs2);
        dl.SetPipelineState(&pso2);
        dl.SetComputeRootUnorderedAccessView(0, buf_a.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(1, buf_b.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(2, indirect_args.GetGPUVirtualAddress());
        dl.Dispatch(1, 1, 1);

        // Private buffer barrier (COMPUTE UAV -> EXECUTE_INDIRECT INDIRECT_ARGUMENT) + global barrier
        assert!(emit_buffer_and_global_barrier(
            dl.as_raw(),
            &indirect_args,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            split_chain_trailing_barrier(true),
        ));

        // Stage 3: ExecuteIndirect reading indirect_args and bufB -> write bufC
        dl.SetComputeRootSignature(&rs3);
        dl.SetPipelineState(&pso3);
        dl.SetComputeRootUnorderedAccessView(0, buf_b.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(1, buf_c.GetGPUVirtualAddress());
        dl.ExecuteIndirect(&dispatch_sig, 1, &indirect_args, 0, None, 0);

        // Also exercise pre_compute_helper & slot146 fallback barriers on DIRECT list
        assert!(emit_pre_indirect_helper_barrier(dl.as_raw()));
        assert!(emit_global_barrier(dl.as_raw(), slot146_fallback_global_barrier(true)));

        // Drain compute UAV writes before CopyBufferRegion to readback
        assert!(emit_global_barrier(
            dl.as_raw(),
            D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            },
        ));
        dl.ResourceBarrier(&[tex_tr(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
        dl.CopyBufferRegion(&rb, 0, &buf_b, 0, bytes);
        dl.CopyBufferRegion(&rb, bytes, &buf_c, 0, bytes);

        assert!(barrier_stats::enhanced_counts_total().0 >= global_before + 5);
        assert!(barrier_stats::enhanced_counts_total().1 >= buf_before + 1);

        dl.Close().expect("DIRECT list Close after enhanced barriers");
        let dcl: ID3D12CommandList = dl.cast().unwrap();
        dq.ExecuteCommandLists(&[Some(dcl)]);
        dq.Signal(&fence, 1).expect("signal 1");
        crate::gpu::fence::wait(&fence, 1, &dev, None, 5000).expect("DIRECT enhanced barriers wait");
        on_release(dl.as_raw() as usize);

        let mut ptr = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut ptr)).expect("map readback");
        let words = std::slice::from_raw_parts(ptr as *const u32, COUNT * 2);
        for i in 0..COUNT {
            let expected_a = 0x1000u32 + (i as u32) * 7;
            let expected_b = expected_a ^ 0x5A5A;
            let expected_c = expected_b + 1;
            assert_eq!(words[i], expected_b, "DIRECT bufB[{i}] mismatch");
            assert_eq!(words[COUNT + i], expected_c, "DIRECT bufC[{i}] mismatch");
        }
        rb.Unmap(0, None);

        // --- Part B: COMPUTE queue (exercises compute-only enhanced barriers end-to-end) ---
        let buf_a2 = make_uav_buf(bytes);
        let buf_b2 = make_uav_buf(bytes);
        let indirect_args2 = make_uav_buf(256);
        let rb2 = make_readback(bytes);

        let cq: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .expect("compute queue");
        let ca: ID3D12CommandAllocator =
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).expect("compute alloc");
        let cl: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ca, None).expect("compute list");
        on_create(cl.as_raw(), ca.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);

        cl.SetComputeRootSignature(&rs1);
        cl.SetPipelineState(&pso1);
        cl.SetComputeRootUnorderedAccessView(0, buf_a2.GetGPUVirtualAddress());
        cl.Dispatch(1, 1, 1);

        assert!(emit_split_chain_inter_piece(&cl));
        assert!(emit_compute_flush_barrier(cl.as_raw()));
        assert!(emit_split_chain_trailing(&cl));
        assert!(emit_pre_indirect_helper_barrier(cl.as_raw()));
        assert!(emit_global_barrier(cl.as_raw(), slot146_fallback_global_barrier(false)));
        assert!(emit_global_barrier(
            cl.as_raw(),
            D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            },
        ));

        cl.SetComputeRootSignature(&rs2);
        cl.SetPipelineState(&pso2);
        cl.SetComputeRootUnorderedAccessView(0, buf_a2.GetGPUVirtualAddress());
        cl.SetComputeRootUnorderedAccessView(1, buf_b2.GetGPUVirtualAddress());
        cl.SetComputeRootUnorderedAccessView(2, indirect_args2.GetGPUVirtualAddress());
        cl.Dispatch(1, 1, 1);

        assert!(emit_global_barrier(
            cl.as_raw(),
            D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            },
        ));
        cl.CopyBufferRegion(&rb2, 0, &buf_b2, 0, bytes);

        cl.Close().expect("COMPUTE list Close after enhanced barriers");
        let ccl: ID3D12CommandList = cl.cast().unwrap();
        cq.ExecuteCommandLists(&[Some(ccl)]);
        cq.Signal(&fence, 2).expect("signal 2");
        crate::gpu::fence::wait(&fence, 2, &dev, None, 5000).expect("COMPUTE enhanced barriers wait");
        on_release(cl.as_raw() as usize);

        let mut ptr2 = std::ptr::null_mut();
        rb2.Map(0, None, Some(&mut ptr2)).expect("map readback 2");
        let words2 = std::slice::from_raw_parts(ptr2 as *const u32, COUNT);
        for i in 0..COUNT {
            let expected_b = (0x1000u32 + (i as u32) * 7) ^ 0x5A5A;
            assert_eq!(words2[i], expected_b, "COMPUTE bufB[{i}] mismatch");
        }
        rb2.Unmap(0, None);
    }
}

/// Isolated-subprocess Agility SDK 1.621.0 D3D12 Debug Layer test: verifies every global and
/// private-buffer enhanced barrier preset emits ZERO `ERROR`/`CORRUPTION` messages on BOTH
/// `DIRECT` and `COMPUTE` command lists under `d3d12SDKLayers.dll`.
#[test]
fn gpu_agility_1621_enhanced_barriers_debug_layer_clean() {
    const CHILD: &str = "UCL_TEST_ENHANCED_BARRIERS_DEBUG_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::list_x::enhanced_barriers::tests::gpu_agility_1621_enhanced_barriers_debug_layer_clean",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "debug-layer child failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory6,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    if let Ok(dbg) = crate::gpu::agility::configuration_interface::<ID3D12Debug>(&CLSID_D3D12Debug) {
        unsafe { dbg.EnableDebugLayer() };
    }
    let factory: IDXGIFactory6 = match unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) } {
        Ok(f) => f,
        Err(_) => return crate::gpu::recomp::runner::skip_test("no DXGI factory"),
    };
    let candidates = crate::gpu::adapter::candidates(&factory, &crate::gpu::adapter::Selector::Auto);
    let crate::gpu::adapter::Device { device: dev, .. } =
        match crate::gpu::adapter::create_device(&factory, &candidates) {
            Ok(d) => d,
            Err(_) => return crate::gpu::recomp::runner::skip_test("no GPU"),
        };
    let caps = crate::hle::d3d12x::agility_features::probe_device(&dev);
    if !caps.enhanced_barriers {
        return crate::gpu::recomp::runner::skip_test("Enhanced Barriers unsupported");
    }
    // Discard capability-probe deprecation notices (`CheckFeatureSupport` -> `CheckFeatureSupport1`)
    // emitted during `probe_device` so InfoQueue strictly validates resource creation, mixed
    // enhanced/legacy barriers, compute dispatches, `ExecuteIndirect`, and readback.
    if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
        unsafe { iq.ClearStoredMessages() };
    }

    let _on = set_enhanced_barriers_for_test(Some(true));
    unsafe {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let bdesc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut priv_buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &bdesc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut priv_buf,
        )
        .expect("private buf");
        let priv_buf = priv_buf.unwrap();

        let mut work_src: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &bdesc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut work_src,
        )
        .expect("work src");
        let work_src = work_src.unwrap();

        let mut work_dst: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &bdesc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut work_dst,
        )
        .expect("work dst");
        let work_dst = work_dst.unwrap();

        let mut rec_buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &bdesc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut rec_buf,
        )
        .expect("records buf");
        let rec_buf = rec_buf.unwrap();

        let mut uma_mix_buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &bdesc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut uma_mix_buf,
        )
        .expect("uma mix buf");
        let uma_mix_buf = uma_mix_buf.unwrap();

        let buf_before = barrier_stats::enhanced_counts_total().1;

        let mut copy_vb = GlobalBarrierAccum::new();
        copy_vb.push(
            D3D12_BARRIER_SYNC_COPY.0 as u32,
            D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
            D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32,
            false,
        );
        let copy_vb_gb = copy_vb.finish(true).unwrap();

        let mut cs_uav = GlobalBarrierAccum::new();
        cs_uav.push(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            false,
        );
        let widened_dir = slot146_global_for_plan(cs_uav.finish(true), true, true);
        let widened_comp = slot146_global_for_plan(cs_uav.finish(false), true, false);

        // 1. DIRECT list: every direct preset + translated COPY_DEST->VB + widened + private buffer,
        //    bracketed by real GPU copy work so ExecuteCommandLists validates active synchronization.
        let da: ID3D12CommandAllocator =
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("da");
        let dl: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da, None).expect("dl");
        on_create(dl.as_raw(), da.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        dl.CopyBufferRegion(&work_dst, 0, &work_src, 0, 16);
        assert!(emit_split_chain_inter_piece(&dl));
        assert!(emit_split_chain_trailing(&dl));
        assert!(emit_pre_indirect_helper_barrier(dl.as_raw()));
        assert!(emit_global_barrier(dl.as_raw(), slot146_fallback_global_barrier(true)));
        assert!(emit_global_barrier(dl.as_raw(), texture_only_alias_global_barrier(true)));
        assert!(emit_global_barrier(
            dl.as_raw(),
            merge_global_barriers(copy_vb_gb, texture_only_alias_global_barrier(true)),
        ));
        assert!(emit_global_barrier(
            dl.as_raw(),
            merge_global_barriers(full_global_barrier(), texture_only_alias_global_barrier(true)),
        ));
        assert!(emit_global_barrier(dl.as_raw(), copy_vb_gb));
        assert!(emit_global_barrier(dl.as_raw(), widened_dir));
        assert!(emit_buffer_and_global_barrier(
            dl.as_raw(),
            &priv_buf,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            split_chain_inter_piece_barrier(),
        ));
        assert!(emit_buffer_barrier(
            dl.as_raw(),
            &priv_buf,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        ));
        // Exercise EVERY two-pass scoped D3D12_BUFFER_BARRIER preset & multi-buffer batch on DIRECT:
        // scratch COMMON->UAV, UAV->INDIRECT_ARGUMENT, INDIRECT_ARGUMENT->UAV, INDIRECT_ARGUMENT->COMMON,
        // records compute->mesh, mesh->compute, halves, symmetric UAV, and batched buffers+global.
        let s_c2u = two_pass_scratch_transition_params(
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .unwrap();
        let s_u2i = two_pass_scratch_transition_params(
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        )
        .unwrap();
        let s_i2u = two_pass_scratch_transition_params(
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .unwrap();
        let s_i2c = two_pass_scratch_transition_params(
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .unwrap();
        assert!(emit_buffers_and_global_barrier(
            dl.as_raw(),
            &[(&priv_buf, s_c2u)],
            slot146_fallback_global_barrier(true),
        ));
        assert!(emit_buffer_barriers(
            dl.as_raw(),
            &[
                (&priv_buf, s_u2i),
                (&rec_buf, two_pass_records_compute_to_mesh(true)),
            ],
        ));
        assert!(emit_buffer_barriers(
            dl.as_raw(),
            &[
                (&rec_buf, two_pass_records_mesh_to_compute(true)),
                (&priv_buf, s_i2u),
            ],
        ));
        assert!(emit_buffer_barriers(
            dl.as_raw(),
            &[
                (&rec_buf, two_pass_records_halves_barrier(true)),
                (&priv_buf, s_i2c),
            ],
        ));
        assert!(emit_buffer_barriers(
            dl.as_raw(),
            &[(&rec_buf, two_pass_uav_buffer_params(true))],
        ));
        // Empirically validate mixing legacy COMMON->COPY_SOURCE->COMMON with a subsequent
        // D3D12_BUFFER_BARRIER on the same COMMON-initial buffer (as with UMA window buffers).
        let mix_tr = |before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(uma_mix_buf.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        let mut b_to_src = [mix_tr(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)];
        dl.ResourceBarrier(&b_to_src);
        ManuallyDrop::drop(&mut (*b_to_src[0].Anonymous.Transition).pResource);
        dl.CopyBufferRegion(&work_dst, 0, &uma_mix_buf, 0, 16);
        let mut b_to_com = [mix_tr(D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)];
        dl.ResourceBarrier(&b_to_com);
        ManuallyDrop::drop(&mut (*b_to_com[0].Anonymous.Transition).pResource);
        assert!(emit_buffer_barriers(
            dl.as_raw(),
            &[(&uma_mix_buf, two_pass_uav_buffer_params(true))],
        ));
        dl.CopyBufferRegion(&work_dst, 0, &work_src, 0, 16);
        if let Err(e) = dl.Close() {
            if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
                for i in 0..iq.GetNumStoredMessages() {
                    let mut len = 0usize;
                    let _ = iq.GetMessage(i, None, &mut len);
                    let mut buf = vec![0u8; len];
                    if iq.GetMessage(i, Some(buf.as_mut_ptr() as *mut D3D12_MESSAGE), &mut len).is_ok() {
                        let msg = &*(buf.as_ptr() as *const D3D12_MESSAGE);
                        let s = std::slice::from_raw_parts(
                            msg.pDescription,
                            msg.DescriptionByteLength.saturating_sub(1),
                        );
                        eprintln!("IQ[{i}] {:?}: {}", msg.Severity, String::from_utf8_lossy(s));
                    }
                }
            }
            panic!("DIRECT close failed: {e:?}");
        }

        // 2. COMPUTE list: every compute preset (including RT/BVH sync+access) + widened +
        //    scoped two-pass D3D12_BUFFER_BARRIER presets + full global sync, bracketed by copy work.
        let ca: ID3D12CommandAllocator =
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).expect("ca");
        let cl: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ca, None).expect("cl");
        on_create(cl.as_raw(), ca.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        cl.CopyBufferRegion(&work_dst, 0, &work_src, 0, 16);
        assert!(emit_split_chain_inter_piece(&cl));
        assert!(emit_split_chain_trailing(&cl));
        assert!(emit_pre_indirect_helper_barrier(cl.as_raw()));
        assert!(emit_compute_flush_barrier(cl.as_raw()));
        assert!(emit_global_barrier(cl.as_raw(), slot146_fallback_global_barrier(false)));
        assert!(emit_global_barrier(cl.as_raw(), texture_only_alias_global_barrier(false)));
        assert!(emit_global_barrier(
            cl.as_raw(),
            merge_global_barriers(widened_comp, texture_only_alias_global_barrier(false)),
        ));
        assert!(emit_global_barrier(cl.as_raw(), widened_comp));
        assert!(emit_buffers_and_global_barrier(
            cl.as_raw(),
            &[(&priv_buf, s_c2u)],
            slot146_fallback_global_barrier(false),
        ));
        assert!(emit_buffer_barriers(
            cl.as_raw(),
            &[
                (&priv_buf, s_u2i),
                (&rec_buf, two_pass_records_compute_to_mesh(false)),
                (&rec_buf, two_pass_records_mesh_to_compute(false)),
                (&rec_buf, two_pass_records_halves_barrier(false)),
                (&rec_buf, two_pass_uav_buffer_params(false)),
                (&priv_buf, s_i2u),
                (&priv_buf, s_i2c),
            ],
        ));
        assert!(
            barrier_stats::enhanced_counts_total().1 >= buf_before + 15,
            "scoped D3D12_BUFFER_BARRIER emissions must increment enhanced_buf telemetry"
        );
        assert!(emit_global_barrier(
            cl.as_raw(),
            D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            },
        ));
        cl.CopyBufferRegion(&work_dst, 0, &work_src, 0, 16);
        cl.Close().expect("COMPUTE close");

        // 3. COPY list: copy_queue_global_barrier (SYNC_COPY + COPY_DEST|COPY_SOURCE) bracketed
        //    by live CopyBufferRegion work (zero COMPUTE/ALL_SHADING/RT bits).
        let cpa: ID3D12CommandAllocator =
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).expect("cpa");
        let cpl: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &cpa, None).expect("cpl");
        on_create(cpl.as_raw(), cpa.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COPY);
        cpl.CopyBufferRegion(&work_dst, 0, &work_src, 0, 16);
        assert!(emit_global_barrier(cpl.as_raw(), copy_queue_global_barrier()));
        cpl.CopyBufferRegion(&work_dst, 0, &work_src, 0, 16);
        cpl.Close().expect("COPY close");

        // Execute DIRECT, COMPUTE, and COPY lists on live queues so the D3D12 Debug Layer validates
        // every preset at both record time AND submit time with 0 errors and 0 warnings.
        let dq: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("dq");
        let cq: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .expect("cq");
        let cpq: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })
            .expect("cpq");
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let dcl: ID3D12CommandList = dl.cast().unwrap();
        dq.ExecuteCommandLists(&[Some(dcl)]);
        dq.Signal(&fence, 1).expect("dq signal");
        crate::gpu::fence::wait(&fence, 1, &dev, None, 5000).expect("dq wait");
        on_release(dl.as_raw() as usize);

        let ccl: ID3D12CommandList = cl.cast().unwrap();
        cq.ExecuteCommandLists(&[Some(ccl)]);
        cq.Signal(&fence, 2).expect("cq signal");
        crate::gpu::fence::wait(&fence, 2, &dev, None, 5000).expect("cq wait");
        on_release(cl.as_raw() as usize);

        let cpcl: ID3D12CommandList = cpl.cast().unwrap();
        cpq.ExecuteCommandLists(&[Some(cpcl)]);
        cpq.Signal(&fence, 3).expect("cpq signal");
        crate::gpu::fence::wait(&fence, 3, &dev, None, 5000).expect("cpq wait");
        on_release(cpl.as_raw() as usize);

        if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
            let mut errors = Vec::new();
            for i in 0..iq.GetNumStoredMessages() {
                let mut len = 0usize;
                let _ = iq.GetMessage(i, None, &mut len);
                let mut buf = vec![0u8; len];
                if iq.GetMessage(i, Some(buf.as_mut_ptr() as *mut D3D12_MESSAGE), &mut len).is_ok() {
                    let msg = &*(buf.as_ptr() as *const D3D12_MESSAGE);
                    if matches!(
                        msg.Severity,
                        D3D12_MESSAGE_SEVERITY_CORRUPTION
                            | D3D12_MESSAGE_SEVERITY_ERROR
                            | D3D12_MESSAGE_SEVERITY_WARNING
                    ) {
                        let s = std::slice::from_raw_parts(
                            msg.pDescription,
                            msg.DescriptionByteLength.saturating_sub(1),
                        );
                        errors.push(format!("[{:?}] {}", msg.Severity, String::from_utf8_lossy(s)));
                    }
                }
            }
            assert!(errors.is_empty(), "Agility 1.621 D3D12 Debug Layer reported errors/warnings: {errors:#?}");
            eprintln!(
                "gpu_agility_1621_enhanced_barriers_debug_layer_clean: InfoQueue verified 0 errors/warnings across {} messages",
                iq.GetNumStoredMessages()
            );
        } else {
            eprintln!("gpu_agility_1621_enhanced_barriers_debug_layer_clean: ID3D12InfoQueue unavailable");
        }
    }
}

/// Live Agility SDK 1.621.0 + D3D12 Debug Layer subprocess test:
/// Executes the exact mixed sequence emitted by two-pass `Cmd::Barriers { all: true }` and
/// `emit_uav_and_transition(None, ...)` on a live `DIRECT` queue:
/// - compute UAV writes (`src_args` + `data_buf`),
/// - `emit_scaled_args_global_barrier` (`D3D12_GLOBAL_BARRIER`) + legacy
///   `COMMON -> UNORDERED_ACCESS` transition on `scratch_block`,
/// - rewrite compute dispatch -> legacy `UNORDERED_ACCESS -> INDIRECT_ARGUMENT` -> `ExecuteIndirect`,
/// - second pass reusing the same `scratch_block` via `D3D12_GLOBAL_BARRIER` + legacy
///   `INDIRECT_ARGUMENT -> UNORDERED_ACCESS` -> rewrite dispatch -> legacy
///   `UNORDERED_ACCESS -> INDIRECT_ARGUMENT` -> `ExecuteIndirect`,
/// - legacy texture transition & scoped legacy `UAV(Some(res))` on the same command list,
/// - `D3D12_GLOBAL_BARRIER` + legacy `UNORDERED_ACCESS -> COPY_SOURCE` -> readback,
/// verifying exact GPU output AND 0 D3D12 Debug Layer `CORRUPTION` / `ERROR` / `WARNING` messages.
#[test]
fn gpu_agility_1621_scaled_args_mixed_global_and_legacy_transitions_debug_layer_clean() {
    const CHILD: &str = "UCL_TEST_SCALED_ARGS_MIXED_DEBUG_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::list_x::enhanced_barriers::tests::gpu_agility_1621_scaled_args_mixed_global_and_legacy_transitions_debug_layer_clean",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "scaled-args debug-layer child failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory6,
    };

    if let Ok(dbg) = crate::gpu::agility::configuration_interface::<ID3D12Debug>(&CLSID_D3D12Debug) {
        unsafe { dbg.EnableDebugLayer() };
    }
    let factory: IDXGIFactory6 = match unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) } {
        Ok(f) => f,
        Err(_) => return crate::gpu::recomp::runner::skip_test("no DXGI factory"),
    };
    let candidates = crate::gpu::adapter::candidates(&factory, &crate::gpu::adapter::Selector::Auto);
    let crate::gpu::adapter::Device { device: dev, name, .. } =
        match crate::gpu::adapter::create_device(&factory, &candidates) {
            Ok(d) => d,
            Err(_) => return crate::gpu::recomp::runner::skip_test("no GPU"),
        };
    let caps = crate::hle::d3d12x::agility_features::probe_device(&dev);
    if !caps.enhanced_barriers {
        return crate::gpu::recomp::runner::skip_test("Enhanced Barriers unsupported");
    }
    // Discard capability-probe deprecation notices (`CheckFeatureSupport` -> `CheckFeatureSupport1`)
    // emitted during `probe_device` so InfoQueue strictly validates resource creation, mixed
    // enhanced/legacy barriers, compute dispatches, `ExecuteIndirect`, and readback.
    if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
        unsafe { iq.ClearStoredMessages() };
    }

    const COUNT: usize = 64;
    const HLSL_PRODUCE: &str = r#"
#define RS "UAV(u0), UAV(u1)"
RWByteAddressBuffer srcArgs : register(u0);
RWByteAddressBuffer dataBuf : register(u1);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    dataBuf.Store(i * 4, 0x2000u + i * 5u);
    if (i == 0) {
        srcArgs.Store3(0, uint3(2u, 1u, 1u));
        srcArgs.Store3(16, uint3(4u, 1u, 1u));
    }
}
"#;
    const HLSL_REWRITE: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint srcOffset; };
RWByteAddressBuffer srcArgs : register(u0);
RWByteAddressBuffer scratchArgs : register(u1);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint3 g = srcArgs.Load3(srcOffset);
    scratchArgs.Store3(0, uint3(g.x * 2u, g.y, g.z));
}
"#;
    const HLSL_CONSUME: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint addVal; };
RWByteAddressBuffer inBuf : register(u0);
RWByteAddressBuffer outBuf : register(u1);
[RootSignature(RS)]
[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < 64u) {
        outBuf.Store(i * 4, inBuf.Load(i * 4) + addVal);
    }
}
"#;

    let compile_pso = |src: &str| -> (ID3D12RootSignature, ID3D12PipelineState) {
        let dxil = crate::gpu::recomp::dxc::compile(src, "main", "cs_6_0", &[]).expect("dxc compile");
        unsafe {
            let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).expect("root sig");
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr() as *const c_void,
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            };
            let pso = dev.CreateComputePipelineState(&desc).expect("compute pso");
            drop(ManuallyDrop::into_inner(desc.pRootSignature));
            (rs, pso)
        }
    };

    let (rs_prod, pso_prod) = compile_pso(HLSL_PRODUCE);
    let (rs_rw, pso_rw) = compile_pso(HLSL_REWRITE);
    let (rs_cons, pso_cons) = compile_pso(HLSL_CONSUME);

    let make_buf = |bytes: u64, heap_type: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, flags: D3D12_RESOURCE_FLAGS| -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .expect("buffer");
        }
        out.unwrap()
    };

    let legacy_tr = |res: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(res.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    let legacy_uav = |res: &ID3D12Resource| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: ManuallyDrop::new(Some(res.clone())),
            }),
        },
    };
    let emit_legacy = |list: &ID3D12GraphicsCommandList, mut barriers: Vec<D3D12_RESOURCE_BARRIER>| unsafe {
        list.ResourceBarrier(&barriers);
        for b in &mut barriers {
            if b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV {
                ManuallyDrop::drop(&mut (*b.Anonymous.UAV).pResource);
            } else {
                ManuallyDrop::drop(&mut (*b.Anonymous.Transition).pResource);
            }
        }
    };

    let _on = set_enhanced_barriers_for_test(Some(true));
    unsafe {
        let bytes = (COUNT * 4) as u64;
        let src_args = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let scratch_block = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let data_buf = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mid_buf = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let out_buf = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let rb = make_buf(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);

        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &tex_desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut tex,
        )
        .expect("dummy texture");
        let tex = tex.unwrap();

        let arg_desc = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            ..Default::default()
        };
        let mut dispatch_sig: Option<ID3D12CommandSignature> = None;
        dev.CreateCommandSignature(
            &D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: 12,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg_desc,
                NodeMask: 0,
            },
            None,
            &mut dispatch_sig,
        )
        .expect("command signature");
        let dispatch_sig = dispatch_sig.unwrap();

        let dq: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("direct queue");
        let da: ID3D12CommandAllocator =
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("direct alloc");
        let dl: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da, None).expect("direct list");
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        on_create(dl.as_raw(), da.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

        // Legacy texture transition alongside enhanced global barriers.
        emit_legacy(&dl, vec![legacy_tr(&tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);

        // Step 1: Produce src_args + data_buf via compute UAV writes.
        dl.SetComputeRootSignature(&rs_prod);
        dl.SetPipelineState(&pso_prod);
        dl.SetComputeRootUnorderedAccessView(0, src_args.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(1, data_buf.GetGPUVirtualAddress());
        dl.Dispatch(1, 1, 1);

        // Step 2 (Pass 1 Barrier 1): Enhanced D3D12_GLOBAL_BARRIER + legacy COMMON -> UNORDERED_ACCESS.
        assert!(emit_scaled_args_global_barrier(&dl));
        emit_legacy(&dl, vec![legacy_tr(&scratch_block, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);

        // Step 3: Rewrite src_args[0] (2,1,1) -> scratch_block (4,1,1), then legacy UAV -> INDIRECT_ARGUMENT.
        dl.SetComputeRootSignature(&rs_rw);
        dl.SetPipelineState(&pso_rw);
        dl.SetComputeRoot32BitConstant(0, 0, 0);
        dl.SetComputeRootUnorderedAccessView(1, src_args.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(2, scratch_block.GetGPUVirtualAddress());
        dl.Dispatch(1, 1, 1);
        emit_legacy(&dl, vec![legacy_tr(&scratch_block, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)]);

        // Step 4: ExecuteIndirect #1 reading scratch_block (4 groups x 16 threads = 64) + data_buf -> mid_buf.
        dl.SetComputeRootSignature(&rs_cons);
        dl.SetPipelineState(&pso_cons);
        dl.SetComputeRoot32BitConstant(0, 0x100, 0);
        dl.SetComputeRootUnorderedAccessView(1, data_buf.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(2, mid_buf.GetGPUVirtualAddress());
        dl.ExecuteIndirect(&dispatch_sig, 1, &scratch_block, 0, None, 0);

        // Step 5 (Pass 2 Barrier 1): Enhanced D3D12_GLOBAL_BARRIER + legacy INDIRECT_ARGUMENT -> UNORDERED_ACCESS
        // reusing the SAME scratch_block (plus scoped legacy UAV(Some(mid_buf)) matching Barrier 3).
        assert!(emit_scaled_args_global_barrier(&dl));
        emit_legacy(&dl, vec![legacy_tr(&scratch_block, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        emit_legacy(&dl, vec![legacy_uav(&mid_buf)]);

        // Step 6: Rewrite src_args[16] (4,1,1) -> scratch_block (8,1,1), then legacy UAV -> INDIRECT_ARGUMENT.
        dl.SetComputeRootSignature(&rs_rw);
        dl.SetPipelineState(&pso_rw);
        dl.SetComputeRoot32BitConstant(0, 16, 0);
        dl.SetComputeRootUnorderedAccessView(1, src_args.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(2, scratch_block.GetGPUVirtualAddress());
        dl.Dispatch(1, 1, 1);
        emit_legacy(&dl, vec![legacy_tr(&scratch_block, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)]);

        // Step 7: ExecuteIndirect #2 reading scratch_block + mid_buf -> out_buf.
        dl.SetComputeRootSignature(&rs_cons);
        dl.SetPipelineState(&pso_cons);
        dl.SetComputeRoot32BitConstant(0, 0x20, 0);
        dl.SetComputeRootUnorderedAccessView(1, mid_buf.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(2, out_buf.GetGPUVirtualAddress());
        dl.ExecuteIndirect(&dispatch_sig, 1, &scratch_block, 0, None, 0);

        // Step 8: Enhanced global barrier + legacy transitions for readback & texture restore.
        assert!(emit_scaled_args_global_barrier(&dl));
        emit_legacy(
            &dl,
            vec![
                legacy_tr(&out_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                legacy_tr(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
            ],
        );
        dl.CopyBufferRegion(&rb, 0, &out_buf, 0, bytes);

        if let Err(e) = dl.Close() {
            if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
                for i in 0..iq.GetNumStoredMessages() {
                    let mut len = 0usize;
                    let _ = iq.GetMessage(i, None, &mut len);
                    let mut buf = vec![0u8; len];
                    if iq.GetMessage(i, Some(buf.as_mut_ptr() as *mut D3D12_MESSAGE), &mut len).is_ok() {
                        let msg = &*(buf.as_ptr() as *const D3D12_MESSAGE);
                        let s = std::slice::from_raw_parts(msg.pDescription, msg.DescriptionByteLength.saturating_sub(1));
                        eprintln!("[DIRECT Close InfoQueue {:?}] {}", msg.Severity, String::from_utf8_lossy(s));
                    }
                }
            }
            panic!("DIRECT list Close: {e:?}");
        }
        let dcl: ID3D12CommandList = dl.cast().unwrap();
        dq.ExecuteCommandLists(&[Some(dcl)]);
        dq.Signal(&fence, 1).expect("signal 1");
        crate::gpu::fence::wait(&fence, 1, &dev, None, 5000).expect("GPU wait");
        on_release(dl.as_raw() as usize);

        // Verify exact GPU results through both enhanced+legacy ExecuteIndirect rounds.
        let mut ptr = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut ptr)).expect("map readback");
        let words = std::slice::from_raw_parts(ptr as *const u32, COUNT);
        for (i, &w) in words.iter().enumerate() {
            let expected = (0x2000u32 + (i as u32) * 5) + 0x100 + 0x20;
            assert_eq!(w, expected, "mixed enhanced+legacy ExecuteIndirect output[{i}] mismatch");
        }
        rb.Unmap(0, None);

        // Assert ZERO Debug Layer CORRUPTION, ERROR, or WARNING messages.
        if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
            let mut issues = Vec::new();
            let total = iq.GetNumStoredMessages();
            for i in 0..total {
                let mut len = 0usize;
                let _ = iq.GetMessage(i, None, &mut len);
                let mut buf = vec![0u8; len];
                if iq.GetMessage(i, Some(buf.as_mut_ptr() as *mut D3D12_MESSAGE), &mut len).is_ok() {
                    let msg = &*(buf.as_ptr() as *const D3D12_MESSAGE);
                    if matches!(
                        msg.Severity,
                        D3D12_MESSAGE_SEVERITY_CORRUPTION
                            | D3D12_MESSAGE_SEVERITY_ERROR
                            | D3D12_MESSAGE_SEVERITY_WARNING
                    ) {
                        let s = std::slice::from_raw_parts(
                            msg.pDescription,
                            msg.DescriptionByteLength.saturating_sub(1),
                        );
                        issues.push(format!("[{:?}] {}", msg.Severity, String::from_utf8_lossy(s)));
                    }
                }
            }
            assert!(
                issues.is_empty(),
                "Agility 1.621 D3D12 Debug Layer reported errors/warnings on {name:?}: {issues:#?}"
            );
            eprintln!(
                "gpu_agility_1621_scaled_args_mixed_global_and_legacy_transitions_debug_layer_clean: adapter={name:?} verified 0 errors/warnings across {total} InfoQueue messages"
            );
        } else {
            eprintln!("gpu_agility_1621_scaled_args_mixed_global_and_legacy_transitions_debug_layer_clean: ID3D12InfoQueue unavailable");
        }
    }
}

/// Live Agility SDK 1.621.0 + D3D12 Debug Layer subprocess test:
/// Executes the exact RunEnd::Full chained two-pass ExecuteIndirect barrier sequence using
/// scoped `D3D12_BUFFER_BARRIER`s (`emit_buffers_and_global_barrier` on Pass 1, pure
/// `emit_buffer_barriers` with ZERO `D3D12_GLOBAL_BARRIER` on Pass 2!) on a live `DIRECT` queue,
/// verifying exact GPU data visibility, `enhanced_buf > 0`, AND 0 Debug Layer errors/warnings.
#[test]
fn gpu_agility_1621_scoped_two_pass_buffer_barriers_debug_layer_clean() {
    const CHILD: &str = "UCL_TEST_SCOPED_TWO_PASS_BUF_DEBUG_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::list_x::enhanced_barriers::tests::gpu_agility_1621_scoped_two_pass_buffer_barriers_debug_layer_clean",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "scoped-buffer debug-layer child failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory6,
    };

    if let Ok(dbg) = crate::gpu::agility::configuration_interface::<ID3D12Debug>(&CLSID_D3D12Debug) {
        unsafe { dbg.EnableDebugLayer() };
    }
    let factory: IDXGIFactory6 = match unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) } {
        Ok(f) => f,
        Err(_) => return crate::gpu::recomp::runner::skip_test("no DXGI factory"),
    };
    let candidates = crate::gpu::adapter::candidates(&factory, &crate::gpu::adapter::Selector::Auto);
    let crate::gpu::adapter::Device { device: dev, name, .. } =
        match crate::gpu::adapter::create_device(&factory, &candidates) {
            Ok(d) => d,
            Err(_) => return crate::gpu::recomp::runner::skip_test("no GPU"),
        };
    let caps = crate::hle::d3d12x::agility_features::probe_device(&dev);
    if !caps.enhanced_barriers {
        return crate::gpu::recomp::runner::skip_test("Enhanced Barriers unsupported");
    }
    if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
        unsafe { iq.ClearStoredMessages() };
    }

    const COUNT: usize = 64;
    const HLSL_PRODUCE: &str = r#"
#define RS "UAV(u0), UAV(u1)"
RWByteAddressBuffer srcArgs : register(u0);
RWByteAddressBuffer dataBuf : register(u1);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    dataBuf.Store(i * 4, 0x3000u + i * 3u);
    if (i == 0) {
        srcArgs.Store3(0, uint3(4u, 1u, 1u));
        srcArgs.Store3(16, uint3(4u, 1u, 1u));
    }
}
"#;
    const HLSL_REWRITE: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint srcOffset; };
RWByteAddressBuffer srcArgs : register(u0);
RWByteAddressBuffer scratchArgs : register(u1);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint3 g = srcArgs.Load3(srcOffset);
    scratchArgs.Store3(0, g);
}
"#;
    const HLSL_STEP: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint addVal; };
RWByteAddressBuffer inBuf : register(u0);
RWByteAddressBuffer recBuf : register(u1);
[RootSignature(RS)]
[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < 64u) {
        recBuf.Store(i * 4, inBuf.Load(i * 4) + addVal);
    }
}
"#;

    let compile_pso = |src: &str| -> (ID3D12RootSignature, ID3D12PipelineState) {
        let dxil = crate::gpu::recomp::dxc::compile(src, "main", "cs_6_0", &[]).expect("dxc compile");
        unsafe {
            let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).expect("root sig");
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr() as *const c_void,
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            };
            let pso = dev.CreateComputePipelineState(&desc).expect("compute pso");
            drop(ManuallyDrop::into_inner(desc.pRootSignature));
            (rs, pso)
        }
    };
    let (rs_prod, pso_prod) = compile_pso(HLSL_PRODUCE);
    let (rs_rw, pso_rw) = compile_pso(HLSL_REWRITE);
    let (rs_step, pso_step) = compile_pso(HLSL_STEP);

    let make_buf = |bytes: u64, heap_type: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, flags: D3D12_RESOURCE_FLAGS| -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .expect("buffer");
        }
        out.unwrap()
    };

    let _on = set_enhanced_barriers_for_test(Some(true));
    unsafe {
        let bytes = (COUNT * 4) as u64;
        let src_args = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let scratch = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let records = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let data_buf = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let out_buf = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let rb = make_buf(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);

        let arg_desc = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
        let mut dispatch_sig: Option<ID3D12CommandSignature> = None;
        dev.CreateCommandSignature(
            &D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &arg_desc, NodeMask: 0 },
            None,
            &mut dispatch_sig,
        )
        .expect("command signature");
        let dispatch_sig = dispatch_sig.unwrap();

        let dq: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .expect("dq");
        let da: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("da");
        let dl: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da, None).expect("dl");
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        on_create(dl.as_raw(), da.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

        let (global_start, buf_start) = barrier_stats::enhanced_counts_total();

        // Step 1: Produce src_args + data_buf (simulating title pre-batch UAV writes).
        dl.SetComputeRootSignature(&rs_prod);
        dl.SetPipelineState(&pso_prod);
        dl.SetComputeRootUnorderedAccessView(0, src_args.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(1, data_buf.GetGPUVirtualAddress());
        dl.Dispatch(1, 1, 1);

        // Batch 1 Barrier 1: Global (covering title UAV writes) + scoped scratch COMMON->UAV.
        let s_c2u = two_pass_scratch_transition_params(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS).unwrap();
        let s_u2i = two_pass_scratch_transition_params(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT).unwrap();
        let s_i2u = two_pass_scratch_transition_params(D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS).unwrap();
        assert!(emit_buffers_and_global_barrier(dl.as_raw(), &[(&scratch, s_c2u)], slot146_fallback_global_barrier(true)));

        // Batch 1 Rewrite + Barrier 2 (scoped scratch UAV->INDIRECT_ARGUMENT).
        dl.SetComputeRootSignature(&rs_rw);
        dl.SetPipelineState(&pso_rw);
        dl.SetComputeRoot32BitConstant(0, 0, 0);
        dl.SetComputeRootUnorderedAccessView(1, src_args.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(2, scratch.GetGPUVirtualAddress());
        dl.Dispatch(1, 1, 1);
        assert!(emit_buffer_barriers(dl.as_raw(), &[(&scratch, s_u2i)]));

        // Batch 1 Pass 1 ExecuteIndirect (data_buf -> records) + Barrier 3 (scoped records UAV).
        dl.SetComputeRootSignature(&rs_step);
        dl.SetPipelineState(&pso_step);
        dl.SetComputeRoot32BitConstant(0, 0x100, 0);
        dl.SetComputeRootUnorderedAccessView(1, data_buf.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(2, records.GetGPUVirtualAddress());
        dl.ExecuteIndirect(&dispatch_sig, 1, &scratch, 0, None, 0);
        assert!(emit_buffer_barriers(dl.as_raw(), &[(&records, two_pass_uav_buffer_params(true))]));

        // Batch 2 (chained RunEnd::Full): PURE D3D12_BUFFER_BARRIERs (ZERO D3D12_GLOBAL_BARRIER!)
        let global_after_b1 = barrier_stats::enhanced_counts_total().0;
        assert!(emit_buffer_barriers(
            dl.as_raw(),
            &[(&records, two_pass_uav_buffer_params(true)), (&scratch, s_i2u)],
        ));
        dl.SetComputeRootSignature(&rs_rw);
        dl.SetPipelineState(&pso_rw);
        dl.SetComputeRoot32BitConstant(0, 16, 0);
        dl.SetComputeRootUnorderedAccessView(1, src_args.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(2, scratch.GetGPUVirtualAddress());
        dl.Dispatch(1, 1, 1);
        assert!(emit_buffer_barriers(dl.as_raw(), &[(&scratch, s_u2i)]));

        dl.SetComputeRootSignature(&rs_step);
        dl.SetPipelineState(&pso_step);
        dl.SetComputeRoot32BitConstant(0, 0x20, 0);
        dl.SetComputeRootUnorderedAccessView(1, records.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(2, out_buf.GetGPUVirtualAddress());
        dl.ExecuteIndirect(&dispatch_sig, 1, &scratch, 0, None, 0);
        assert_eq!(
            barrier_stats::enhanced_counts_total().0,
            global_after_b1,
            "chained RunEnd::Full pass must emit ZERO D3D12_GLOBAL_BARRIERs"
        );

        // Drain out_buf -> COPY_SOURCE via scoped D3D12_BUFFER_BARRIER and copy to readback.
        assert!(emit_buffer_barrier(
            dl.as_raw(),
            &out_buf,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_COPY_SOURCE,
        ));
        dl.CopyBufferRegion(&rb, 0, &out_buf, 0, bytes);

        let (global_end, buf_end) = barrier_stats::enhanced_counts_total();
        assert_eq!(global_end - global_start, 1, "expected exactly 1 global barrier across 2 chained passes");
        assert!(buf_end - buf_start >= 7, "expected >= 7 scoped D3D12_BUFFER_BARRIERs");

        dl.Close().expect("DIRECT close");
        let dcl: ID3D12CommandList = dl.cast().unwrap();
        dq.ExecuteCommandLists(&[Some(dcl)]);
        dq.Signal(&fence, 1).expect("signal 1");
        crate::gpu::fence::wait(&fence, 1, &dev, None, 5000).expect("GPU wait");
        on_release(dl.as_raw() as usize);

        let mut ptr = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut ptr)).expect("map readback");
        let words = std::slice::from_raw_parts(ptr as *const u32, COUNT);
        for (i, &w) in words.iter().enumerate() {
            let expected = (0x3000u32 + (i as u32) * 3) + 0x100 + 0x20;
            assert_eq!(w, expected, "scoped two-pass buffer barrier output[{i}] mismatch");
        }
        rb.Unmap(0, None);

        if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
            let mut issues = Vec::new();
            let total = iq.GetNumStoredMessages();
            for i in 0..total {
                let mut len = 0usize;
                let _ = iq.GetMessage(i, None, &mut len);
                let mut buf = vec![0u8; len];
                if iq.GetMessage(i, Some(buf.as_mut_ptr() as *mut D3D12_MESSAGE), &mut len).is_ok() {
                    let msg = &*(buf.as_ptr() as *const D3D12_MESSAGE);
                    if matches!(
                        msg.Severity,
                        D3D12_MESSAGE_SEVERITY_CORRUPTION
                            | D3D12_MESSAGE_SEVERITY_ERROR
                            | D3D12_MESSAGE_SEVERITY_WARNING
                    ) {
                        let s = std::slice::from_raw_parts(
                            msg.pDescription,
                            msg.DescriptionByteLength.saturating_sub(1),
                        );
                        issues.push(format!("[{:?}] {}", msg.Severity, String::from_utf8_lossy(s)));
                    }
                }
            }
            assert!(
                issues.is_empty(),
                "Agility 1.621 D3D12 Debug Layer reported errors/warnings on {name:?}: {issues:#?}"
            );
            eprintln!(
                "gpu_agility_1621_scoped_two_pass_buffer_barriers_debug_layer_clean: adapter={name:?} verified 0 errors/warnings across {total} InfoQueue messages (global=1, buf={})",
                buf_end - buf_start
            );
        }
    }
}

#[test]
fn slot146_buffer_scopes_allow_scoped_matrix() {
    let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    let ps = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
    let vs = D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32;
    let all_sh = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
    let idx = D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32;
    let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    let srv = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    let cbv = D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0 as u32;
    let vb = D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32;
    let ib = D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32;
    let no_acc = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;

    // Allowed pure shader / VB / IB producer -> consumer (including COPY/INDIRECT/PREDICATION
    // consumers covered by `two_pass_uav_buffer_params(direct)`).
    assert!(slot146_buffer_scopes_allow_scoped(cs, cs, uav, srv, true));
    assert!(slot146_buffer_scopes_allow_scoped(cs, cs, uav, uav, false));
    assert!(slot146_buffer_scopes_allow_scoped(all_sh, ps | vs, uav, srv | cbv, true));
    assert!(slot146_buffer_scopes_allow_scoped(cs, idx, uav, vb | ib, true));
    assert!(slot146_buffer_scopes_allow_scoped(cs, cs, no_acc, uav, false));
    // Non-UMA console-buffer consumers (EXECUTE_INDIRECT, COPY, PREDICATION) MUST fail closed to
    // D3D12_GLOBAL_BARRIER because `win_raw` and `console_buf` are distinct ID3D12Resources.
    for direct in [true, false] {
        assert!(!slot146_buffer_scopes_allow_scoped(
            cs,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32,
            uav,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(
            cs,
            D3D12_BARRIER_SYNC_COPY.0 as u32,
            uav,
            D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(
            cs,
            D3D12_BARRIER_SYNC_COPY.0 as u32,
            uav,
            D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(
            cs,
            D3D12_BARRIER_SYNC_PREDICATION.0 as u32,
            uav,
            D3D12_BARRIER_ACCESS_PREDICATION.0 as u32,
            direct
        ));
    }

    // Direct-only bits rejected on COMPUTE list.
    assert!(!slot146_buffer_scopes_allow_scoped(cs, ps, uav, srv, false));
    assert!(!slot146_buffer_scopes_allow_scoped(cs, idx, uav, ib, false));
    assert!(!slot146_buffer_scopes_allow_scoped(cs, cs, uav, vb, false));

    // Direct-handle producers, CLEAR_UAV, COMMON, SYNC_ALL, RT_AS, and SYNC_SPLIT MUST fail
    // closed on BOTH DIRECT and COMPUTE.
    for direct in [true, false] {
        assert!(!slot146_buffer_scopes_allow_scoped(
            D3D12_BARRIER_SYNC_COPY.0 as u32,
            cs,
            D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
            uav,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(
            D3D12_BARRIER_SYNC_COPY.0 as u32,
            cs,
            D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
            uav,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32,
            cs,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32,
            uav,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(
            D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32,
            cs,
            uav,
            srv,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(
            D3D12_BARRIER_SYNC_ALL.0 as u32,
            cs,
            uav,
            srv,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(
            cs,
            cs,
            D3D12_BARRIER_ACCESS_COMMON.0 as u32,
            srv,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(
            cs,
            cs,
            uav,
            D3D12_BARRIER_ACCESS_COMMON.0 as u32,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32,
            cs,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32,
            srv,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(
            D3D12_BARRIER_SYNC_SPLIT.0 as u32,
            cs,
            uav,
            srv,
            direct
        ));
        assert!(!slot146_buffer_scopes_allow_scoped(0, cs, uav, srv, direct));
    }
}

/// Live Agility SDK 1.621.0 + D3D12 Debug Layer subprocess test verifying the full run31
/// barrier matrix (`UCL_SCOPED_BARRIERS=1` + `UCL_ENHANCED_BARRIERS=1` +
/// `UCL_SCOPED_BATCH_INDIRECT_BARRIERS=1`) on BOTH `DIRECT` and `COMPUTE` queues:
/// - Scoped UMA-window `D3D12_BUFFER_BARRIER(SYNC_ALL / ACCESS_COMMON)` for `#146` & `#26`,
/// - Mixed `console_buf` legacy `UAV` + `Transition` alongside Enhanced `uma_win` + `scratch`
///   (`emit_scoped_uavs_and_transition` partitioning, zero Enhanced/Legacy mixing hazard),
/// - `indirect_guard` `pre_compute_helper_global_barrier()` (including `EMIT_RT_POSTBUILD` +
///   `COPY_DEST -> COMPUTE`) after `CopyBufferRegion` -> compute guard -> `ExecuteIndirect`,
/// - Interleaved legacy texture transitions on the same `DIRECT` list,
/// - Readback verification AND 0 `ID3D12InfoQueue` CORRUPTION / ERROR / WARNING messages.
#[test]
fn gpu_agility_1621_scoped_barriers_full_and_indirect_guard_debug_layer_clean() {
    const CHILD: &str = "UCL_TEST_SCOPED_FULL_GUARD_DEBUG_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::list_x::enhanced_barriers::tests::gpu_agility_1621_scoped_barriers_full_and_indirect_guard_debug_layer_clean",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_SCOPED_BARRIERS", "1")
            .env("UCL_ENHANCED_BARRIERS", "1")
            .env("UCL_SCOPED_BATCH_INDIRECT_BARRIERS", "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "run31 scoped-barriers + indirect-guard debug-layer child failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory6,
    };

    if let Ok(dbg) = crate::gpu::agility::configuration_interface::<ID3D12Debug>(&CLSID_D3D12Debug) {
        unsafe { dbg.EnableDebugLayer() };
    }
    let factory: IDXGIFactory6 = match unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) } {
        Ok(f) => f,
        Err(_) => return crate::gpu::recomp::runner::skip_test("no DXGI factory"),
    };
    let candidates = crate::gpu::adapter::candidates(&factory, &crate::gpu::adapter::Selector::Auto);
    let crate::gpu::adapter::Device { device: dev, name, .. } =
        match crate::gpu::adapter::create_device(&factory, &candidates) {
            Ok(d) => d,
            Err(_) => return crate::gpu::recomp::runner::skip_test("no GPU"),
        };
    let caps = crate::hle::d3d12x::agility_features::probe_device(&dev);
    if !caps.enhanced_barriers {
        return crate::gpu::recomp::runner::skip_test("Enhanced Barriers unsupported");
    }
    if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
        unsafe { iq.ClearStoredMessages() };
    }

    const COUNT: usize = 64;
    const HLSL_WRITE_ADD: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint delta; };
RWByteAddressBuffer srcBuf : register(u0);
RWByteAddressBuffer dstBuf : register(u1);
[RootSignature(RS)]
[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint v = srcBuf.Load(i * 4);
    dstBuf.Store(i * 4, v + delta);
}
"#;
    const HLSL_GUARD_COPY: &str = r#"
#define RS "UAV(u0), UAV(u1)"
RWByteAddressBuffer srcArgs : register(u0);
RWByteAddressBuffer outArgs : register(u1);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint3 g = srcArgs.Load3(0);
    // Guard rejects garbage (> 65535) and copies clean (4, 1, 1).
    uint3 safe = (g.x <= 65535u && g.y <= 65535u && g.z <= 65535u) ? g : uint3(0u, 1u, 1u);
    outArgs.Store3(0, safe);
}
"#;

    let compile_pso = |src: &str| -> (ID3D12RootSignature, ID3D12PipelineState) {
        let dxil = crate::gpu::recomp::dxc::compile(src, "main", "cs_6_0", &[]).expect("dxc compile");
        unsafe {
            let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).expect("rs");
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr() as *const c_void,
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            };
            let pso = dev.CreateComputePipelineState(&desc).expect("pso");
            drop(ManuallyDrop::into_inner(desc.pRootSignature));
            (rs, pso)
        }
    };
    let (rs_add, pso_add) = compile_pso(HLSL_WRITE_ADD);
    let (rs_guard, pso_guard) = compile_pso(HLSL_GUARD_COPY);

    let make_buf = |bytes: u64,
                    heap_type: D3D12_HEAP_TYPE,
                    state: D3D12_RESOURCE_STATES,
                    flags: D3D12_RESOURCE_FLAGS|
     -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .expect("buf");
        }
        out.unwrap()
    };

    let _on = set_enhanced_barriers_for_test(Some(true));
    let _mode = barrier_stats::set_scoped_barriers_mode_for_test(barrier_stats::ScopedBarriersMode::Full);

    unsafe {
        let bytes = (COUNT * 4) as u64;
        let upload = make_buf(bytes + 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        {
            let mut p = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut p)).unwrap();
            let u = std::slice::from_raw_parts_mut(p as *mut u32, COUNT + 64);
            for (i, w) in u[..COUNT].iter_mut().enumerate() {
                *w = 0x2000 + (i as u32) * 5;
            }
            // Indirect dispatch args at offset `bytes`: (4, 1, 1) -> 4 * 16 = 64 threads.
            u[COUNT] = 4;
            u[COUNT + 1] = 1;
            u[COUNT + 2] = 1;
            upload.Unmap(0, None);
        }

        let arg_desc = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            ..Default::default()
        };
        let mut dispatch_sig: Option<ID3D12CommandSignature> = None;
        dev.CreateCommandSignature(
            &D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: 12,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg_desc,
                NodeMask: 0,
            },
            None,
            &mut dispatch_sig,
        )
        .expect("dispatch_sig");
        let dispatch_sig = dispatch_sig.unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");

        // --- Part A: DIRECT queue ---
        // Exercises: CopyBufferRegion -> indirect_guard pre_compute_helper_global_barrier ->
        // scoped UMA D3D12_BUFFER_BARRIER + legacy console_buf UAV + Transition(UAV->SRV) +
        // mixed emit_scoped_uavs_and_transition([uma_win, console_buf], scratch) +
        // legacy texture transitions + ExecuteIndirect + readback.
        let uma_win_a = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let uma_win_b = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let console_buf = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let copied_args = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let scratch = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let rb_dir = make_buf(bytes * 2 + 64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);

        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &tex_desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut tex,
        )
        .expect("tex");
        let tex = tex.unwrap();

        let dq: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("dq");
        let da: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("da");
        let dl: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da, None).expect("dl");
        on_create(dl.as_raw(), da.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

        let console_raw = console_buf.as_raw() as usize;
        crate::hle::d3d12x::real::set_test_console_buffer(console_raw, Some((0x5B00_0000, 256)));

        // Copy initial data + indirect args via CopyBufferRegion.
        dl.CopyBufferRegion(&uma_win_a, 0, &upload, 0, bytes);
        dl.CopyBufferRegion(&copied_args, 0, &upload, bytes, 12);

        // indirect_guard pre-barrier: flushes COPY_DEST -> COMPUTE_SHADING (with EMIT_RT_POSTBUILD),
        // and verify `pre_indirect_buffer_params(true)` is 100% D3D12 Debug Layer clean on non-AS buffers.
        assert!(emit_pre_indirect_helper_barrier(dl.as_raw()));
        assert!(emit_buffer_barriers(dl.as_raw(), &[(&uma_win_a, pre_indirect_buffer_params(true))]));

        // Guard pass reads copied_args and writes safe (4, 1, 1) into scratch (scratch COMMON->UAV first).
        let s_c2u = two_pass_scratch_transition_params(
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .unwrap();
        let s_u2i = two_pass_scratch_transition_params(
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        )
        .unwrap();
        let s_i2u = two_pass_scratch_transition_params(
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .unwrap();
        assert!(emit_buffer_barriers(dl.as_raw(), &[(&scratch, s_c2u)]));

        dl.SetComputeRootSignature(&rs_guard);
        dl.SetPipelineState(&pso_guard);
        dl.SetComputeRootUnorderedAccessView(0, copied_args.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(1, scratch.GetGPUVirtualAddress());
        dl.Dispatch(1, 1, 1);

        // Transition scratch UAV -> INDIRECT_ARGUMENT via Enhanced Buffer Barrier.
        assert!(emit_buffer_barriers(dl.as_raw(), &[(&scratch, s_u2i)]));

        // Interleave legacy texture transition on the exact same DIRECT list.
        let make_tr = |res: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        dl.ResourceBarrier(&[
            make_tr(
                &tex,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            make_tr(
                &console_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ]);

        // Pass 1 via ExecuteIndirect: uma_win_a (+0x10) -> uma_win_b.
        dl.SetComputeRootSignature(&rs_add);
        dl.SetPipelineState(&pso_add);
        dl.SetComputeRoot32BitConstant(0, 0x10, 0);
        dl.SetComputeRootUnorderedAccessView(1, uma_win_a.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(2, uma_win_b.GetGPUVirtualAddress());
        dl.ExecuteIndirect(&dispatch_sig, 1, &scratch, 0, None, 0);

        // Scoped #146 / #26 UMA window barrier (SYNC_ALL / ACCESS_COMMON) + legacy console_buf UAV +
        // Transition(UAV->SRV) in exact non-reordered sequence!
        assert!(emit_buffer_barriers(
            dl.as_raw(),
            &[(&uma_win_b, two_pass_uav_buffer_params(true))],
        ));
        let uav_console = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: ManuallyDrop::new(Some(console_buf.clone())),
                }),
            },
        };
        dl.ResourceBarrier(&[
            uav_console,
            make_tr(
                &console_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
        ]);
        dl.ResourceBarrier(&[make_tr(
            &console_buf,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);

        // Mixed batch indirect Barrier 1 (exact partitioned sequence from
        // `bind::resource_barriers::emit_scoped_uavs_and_transition`):
        // [uma_win_b + scratch -> Enhanced D3D12_BUFFER_BARRIER] + [console_buf -> legacy UAV(c)],
        // proving zero Enhanced/Legacy state-mixing hazard on `scratch` or `console_buf`.
        assert!(emit_buffer_barriers(
            dl.as_raw(),
            &[
                (&uma_win_b, two_pass_uav_buffer_params(true)),
                (&scratch, s_i2u),
            ],
        ));
        let uav_console_mixed = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: ManuallyDrop::new(Some(console_buf.clone())),
                }),
            },
        };
        dl.ResourceBarrier(&[uav_console_mixed]);
        // Re-run guard + transition scratch back to INDIRECT_ARGUMENT.
        dl.SetComputeRootSignature(&rs_guard);
        dl.SetPipelineState(&pso_guard);
        dl.SetComputeRootUnorderedAccessView(0, copied_args.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(1, scratch.GetGPUVirtualAddress());
        dl.Dispatch(1, 1, 1);
        assert!(emit_buffer_barriers(dl.as_raw(), &[(&scratch, s_u2i)]));

        // Pass 2 via ExecuteIndirect: uma_win_b (+0x200) -> uma_win_a.
        dl.SetComputeRootSignature(&rs_add);
        dl.SetPipelineState(&pso_add);
        dl.SetComputeRoot32BitConstant(0, 0x200, 0);
        dl.SetComputeRootUnorderedAccessView(1, uma_win_b.GetGPUVirtualAddress());
        dl.SetComputeRootUnorderedAccessView(2, uma_win_a.GetGPUVirtualAddress());
        dl.ExecuteIndirect(&dispatch_sig, 1, &scratch, 0, None, 0);

        // Scoped buffer barrier (SYNC_ALL / ACCESS_COMMON) before CopyBufferRegion to readback.
        assert!(emit_buffer_barriers(
            dl.as_raw(),
            &[
                (&uma_win_a, two_pass_uav_buffer_params(true)),
                (&uma_win_b, two_pass_uav_buffer_params(true)),
                (&copied_args, two_pass_uav_buffer_params(true)),
                (&scratch, two_pass_uav_buffer_params(true)),
            ],
        ));
        dl.ResourceBarrier(&[make_tr(
            &tex,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )]);
        dl.CopyBufferRegion(&rb_dir, 0, &uma_win_a, 0, bytes);
        dl.CopyBufferRegion(&rb_dir, bytes, &uma_win_b, 0, bytes);
        dl.CopyBufferRegion(&rb_dir, bytes * 2, &copied_args, 0, 16);
        dl.CopyBufferRegion(&rb_dir, bytes * 2 + 16, &scratch, 0, 16);

        if let Err(e) = dl.Close() {
            if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
                for i in 0..iq.GetNumStoredMessages() {
                    let mut len = 0usize;
                    let _ = iq.GetMessage(i, None, &mut len);
                    let mut buf = vec![0u8; len];
                    if iq.GetMessage(i, Some(buf.as_mut_ptr() as *mut D3D12_MESSAGE), &mut len).is_ok() {
                        let msg = &*(buf.as_ptr() as *const D3D12_MESSAGE);
                        let s = std::slice::from_raw_parts(msg.pDescription, msg.DescriptionByteLength.saturating_sub(1));
                        eprintln!("[DIRECT Close InfoQueue {:?}] {}", msg.Severity, String::from_utf8_lossy(s));
                    }
                }
            }
            panic!("DIRECT list Close: {e:?}");
        }
        let dcl: ID3D12CommandList = dl.cast().unwrap();
        dq.ExecuteCommandLists(&[Some(dcl)]);
        dq.Signal(&fence, 1).expect("signal direct");
        crate::gpu::fence::wait(&fence, 1, &dev, None, 5000).expect("wait direct");
        on_release(dl.as_raw() as usize);
        crate::hle::d3d12x::real::set_test_console_buffer(console_raw, None);

        {
            let mut ptr = std::ptr::null_mut();
            rb_dir.Map(0, None, Some(&mut ptr)).expect("map rb_dir");
            let words = std::slice::from_raw_parts(ptr as *const u32, COUNT * 2 + 8);
            assert_eq!(&words[COUNT * 2..COUNT * 2 + 3], &[4, 1, 1], "DIRECT copied_args mismatch");
            assert_eq!(&words[COUNT * 2 + 4..COUNT * 2 + 7], &[4, 1, 1], "DIRECT scratch mismatch");
            for (i, &w) in words[..COUNT].iter().enumerate() {
                let expected = (0x2000u32 + (i as u32) * 5) + 0x10 + 0x200;
                assert_eq!(w, expected, "DIRECT scoped-barrier output[{i}] mismatch");
            }
            for (i, &w) in words[COUNT..COUNT * 2].iter().enumerate() {
                let expected = (0x2000u32 + (i as u32) * 5) + 0x10;
                assert_eq!(w, expected, "DIRECT uma_win_b[{i}] mismatch");
            }
            rb_dir.Unmap(0, None);
        }

        // --- Part B: COMPUTE queue ---
        // Exercises scoped UMA D3D12_BUFFER_BARRIER(SYNC_ALL / ACCESS_COMMON) +
        // pre_compute_helper_global_barrier (with EMIT_RT_POSTBUILD) + ExecuteIndirect on COMPUTE.
        let c_win_a = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let c_win_b = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let c_args = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let c_scratch = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let rb_cmp = make_buf(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);

        let cq: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .expect("cq");
        let ca: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).expect("ca");
        let cl: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ca, None).expect("cl");
        on_create(cl.as_raw(), ca.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);

        cl.CopyBufferRegion(&c_win_a, 0, &upload, 0, bytes);
        cl.CopyBufferRegion(&c_args, 0, &upload, bytes, 12);
        assert!(emit_pre_indirect_helper_barrier(cl.as_raw()));
        assert!(emit_buffer_barriers(cl.as_raw(), &[(&c_scratch, s_c2u)]));

        cl.SetComputeRootSignature(&rs_guard);
        cl.SetPipelineState(&pso_guard);
        cl.SetComputeRootUnorderedAccessView(0, c_args.GetGPUVirtualAddress());
        cl.SetComputeRootUnorderedAccessView(1, c_scratch.GetGPUVirtualAddress());
        cl.Dispatch(1, 1, 1);
        assert!(emit_buffer_barriers(cl.as_raw(), &[(&c_scratch, s_u2i)]));

        cl.SetComputeRootSignature(&rs_add);
        cl.SetPipelineState(&pso_add);
        cl.SetComputeRoot32BitConstant(0, 0x33, 0);
        cl.SetComputeRootUnorderedAccessView(1, c_win_a.GetGPUVirtualAddress());
        cl.SetComputeRootUnorderedAccessView(2, c_win_b.GetGPUVirtualAddress());
        cl.ExecuteIndirect(&dispatch_sig, 1, &c_scratch, 0, None, 0);

        // Pure scoped D3D12_BUFFER_BARRIER(SYNC_ALL / ACCESS_COMMON) on COMPUTE list!
        assert!(emit_buffer_barriers(
            cl.as_raw(),
            &[(&c_win_b, two_pass_uav_buffer_params(false)), (&c_scratch, s_i2u)],
        ));
        cl.SetComputeRootSignature(&rs_add);
        cl.SetPipelineState(&pso_add);
        cl.SetComputeRoot32BitConstant(0, 0x44, 0);
        cl.SetComputeRootUnorderedAccessView(1, c_win_b.GetGPUVirtualAddress());
        cl.SetComputeRootUnorderedAccessView(2, c_win_a.GetGPUVirtualAddress());
        cl.Dispatch(4, 1, 1);

        assert!(emit_buffer_barriers(
            cl.as_raw(),
            &[(&c_win_a, two_pass_uav_buffer_params(false))],
        ));
        cl.CopyBufferRegion(&rb_cmp, 0, &c_win_a, 0, bytes);

        cl.Close().expect("COMPUTE list Close");
        let ccl: ID3D12CommandList = cl.cast().unwrap();
        cq.ExecuteCommandLists(&[Some(ccl)]);
        cq.Signal(&fence, 2).expect("signal compute");
        crate::gpu::fence::wait(&fence, 2, &dev, None, 5000).expect("wait compute");
        on_release(cl.as_raw() as usize);

        {
            let mut ptr = std::ptr::null_mut();
            rb_cmp.Map(0, None, Some(&mut ptr)).expect("map rb_cmp");
            let words = std::slice::from_raw_parts(ptr as *const u32, COUNT);
            for (i, &w) in words.iter().enumerate() {
                let expected = (0x2000u32 + (i as u32) * 5) + 0x33 + 0x44;
                assert_eq!(w, expected, "COMPUTE scoped-barrier output[{i}] mismatch");
            }
            rb_cmp.Unmap(0, None);
        }

        if let Ok(iq) = dev.cast::<ID3D12InfoQueue>() {
            let mut issues = Vec::new();
            let total = iq.GetNumStoredMessages();
            for i in 0..total {
                let mut len = 0usize;
                let _ = iq.GetMessage(i, None, &mut len);
                let mut buf = vec![0u8; len];
                if iq.GetMessage(i, Some(buf.as_mut_ptr() as *mut D3D12_MESSAGE), &mut len).is_ok() {
                    let msg = &*(buf.as_ptr() as *const D3D12_MESSAGE);
                    if matches!(
                        msg.Severity,
                        D3D12_MESSAGE_SEVERITY_CORRUPTION
                            | D3D12_MESSAGE_SEVERITY_ERROR
                            | D3D12_MESSAGE_SEVERITY_WARNING
                    ) {
                        let s = std::slice::from_raw_parts(
                            msg.pDescription,
                            msg.DescriptionByteLength.saturating_sub(1),
                        );
                        issues.push(format!("[{:?}] {}", msg.Severity, String::from_utf8_lossy(s)));
                    }
                }
            }
            assert!(
                issues.is_empty(),
                "Agility 1.621 D3D12 Debug Layer reported errors/warnings on {name:?}: {issues:#?}"
            );
            eprintln!(
                "gpu_agility_1621_scoped_barriers_full_and_indirect_guard_debug_layer_clean: adapter={name:?} verified 0 CORRUPTION/ERROR/WARNING across {total} InfoQueue messages (DIRECT + COMPUTE)"
            );
        }
    }
}

#[test]
fn clears_uav_dirty_requires_full_global_sync_and_buffer_flush_checks_exact_masks() {
    // Full SYNC_ALL / ACCESS_COMMON clears uav_dirty AND flushes UMA buffer scopes on both queues.
    let full = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    };
    assert!(clears_uav_dirty(&full, true));
    assert!(clears_uav_dirty(&full, false));
    assert!(flushes_uma_buffer_scopes(&full, true));
    assert!(flushes_uma_buffer_scopes(&full, false));

    // Partial fallback presets omit RENDER_TARGET / DEPTH_STENCIL / RESOLVE / STREAM_OUTPUT:
    // they clear `uma_uav_dirty` (`clears_uma_uav_dirty`) on their matching queue type while
    // preserving `rt_ds_dirty` (`!clears_rt_ds_dirty`, `!clears_uav_dirty`) and requiring NO RT/DS
    // sync (`!global_barrier_requires_rt_ds_sync`).
    let direct_fb = slot146_fallback_global_barrier(true);
    let compute_fb = slot146_fallback_global_barrier(false);
    assert!(clears_uma_uav_dirty(&direct_fb, true));
    assert!(clears_uma_uav_dirty(&direct_fb, false));
    assert!(clears_uma_uav_dirty(&compute_fb, false));
    assert!(clears_uma_uav_dirty(&compute_flush_barrier(), false));
    assert!(!clears_uma_uav_dirty(&compute_fb, true));
    assert!(!clears_rt_ds_dirty(&direct_fb, true));
    assert!(!clears_rt_ds_dirty(&compute_fb, false));
    assert!(!clears_uav_dirty(&direct_fb, true));
    assert!(!clears_uav_dirty(&direct_fb, false));
    assert!(!clears_uav_dirty(&compute_fb, false));
    assert!(!clears_uav_dirty(&compute_fb, true));
    assert!(!clears_uav_dirty(&compute_flush_barrier(), false));
    assert!(!global_barrier_requires_rt_ds_sync(&direct_fb));
    assert!(!global_barrier_requires_rt_ds_sync(&compute_fb));
    assert!(!global_barrier_requires_rt_ds_sync(&compute_flush_barrier()));
    assert!(global_barrier_requires_rt_ds_sync(&full));
    let rt_gb = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_RENDER_TARGET.0 | D3D12_BARRIER_SYNC_ALL_SHADING.0),
        SyncAfter: D3D12_BARRIER_SYNC_PIXEL_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_RENDER_TARGET.0 | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0),
        AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    };
    assert!(global_barrier_requires_rt_ds_sync(&rt_gb));
    assert!(!clears_uma_uav_dirty(&rt_gb, true));
    assert!(!clears_rt_ds_dirty(&rt_gb, true));
    let full_explicit_rt = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(
            direct_fb.SyncBefore.0
                | D3D12_BARRIER_SYNC_RENDER_TARGET.0
                | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
                | D3D12_BARRIER_SYNC_RESOLVE.0
                | D3D12_BARRIER_SYNC_DRAW.0,
        ),
        SyncAfter: D3D12_BARRIER_SYNC(
            direct_fb.SyncAfter.0
                | D3D12_BARRIER_SYNC_RENDER_TARGET.0
                | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
                | D3D12_BARRIER_SYNC_RESOLVE.0
                | D3D12_BARRIER_SYNC_DRAW.0,
        ),
        AccessBefore: D3D12_BARRIER_ACCESS(
            direct_fb.AccessBefore.0
                | D3D12_BARRIER_ACCESS_RENDER_TARGET.0
                | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
                | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
                | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
                | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
                | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0,
        ),
        AccessAfter: D3D12_BARRIER_ACCESS(
            direct_fb.AccessAfter.0
                | D3D12_BARRIER_ACCESS_RENDER_TARGET.0
                | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
                | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
                | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
                | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
                | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0,
        ),
    };
    assert!(clears_uma_uav_dirty(&full_explicit_rt, true));
    assert!(clears_rt_ds_dirty(&full_explicit_rt, true));
    assert!(clears_uav_dirty(&full_explicit_rt, true));

    assert!(flushes_uma_buffer_scopes(&direct_fb, true));
    assert!(flushes_uma_buffer_scopes(&direct_fb, false));
    assert!(flushes_uma_buffer_scopes(&compute_fb, false));
    assert!(flushes_uma_buffer_scopes(&compute_flush_barrier(), false));
    assert!(
        !flushes_uma_buffer_scopes(&compute_fb, true),
        "compute fallback missing INDEX_INPUT / VERTEX_BUFFER / INDEX_BUFFER must not flush DIRECT buffer scopes"
    );

    // Narrow presets MUST NOT clear either dirty flag or flush full UMA buffer scopes.
    assert!(
        !clears_uma_uav_dirty(&pre_compute_helper_global_barrier(), true)
            && !clears_uma_uav_dirty(&pre_compute_helper_global_barrier(), false)
            && !clears_uav_dirty(&pre_compute_helper_global_barrier(), true)
            && !clears_uav_dirty(&pre_compute_helper_global_barrier(), false),
        "pre_compute_helper_global_barrier (SyncAfter = COMPUTE_SHADING only) must not clear uav_dirty"
    );
    assert!(
        !flushes_uma_buffer_scopes(&pre_compute_helper_global_barrier(), true)
            && !flushes_uma_buffer_scopes(&pre_compute_helper_global_barrier(), false),
    );
    assert!(!clears_uav_dirty(&split_chain_inter_piece_barrier(), true));
    assert!(!clears_uav_dirty(&split_chain_inter_piece_barrier(), false));
    assert!(!flushes_uma_buffer_scopes(&split_chain_inter_piece_barrier(), true));
    assert!(!flushes_uma_buffer_scopes(&split_chain_inter_piece_barrier(), false));
    assert!(!clears_uav_dirty(&split_chain_trailing_barrier(true), true));
    assert!(!clears_uav_dirty(&split_chain_trailing_barrier(false), false));
    assert!(!flushes_uma_buffer_scopes(&split_chain_trailing_barrier(true), true));
    assert!(!flushes_uma_buffer_scopes(&split_chain_trailing_barrier(false), false));
    assert!(!clears_uav_dirty(&copy_queue_global_barrier(), true));
    assert!(!clears_uav_dirty(&copy_queue_global_barrier(), false));
    assert!(!flushes_uma_buffer_scopes(&copy_queue_global_barrier(), true));
    assert!(!flushes_uma_buffer_scopes(&copy_queue_global_barrier(), false));

    // Partial #146 global barriers missing INDEX_INPUT, VERTEX_BUFFER/INDEX_BUFFER, PREDICATION,
    // COPY_DEST (after), COPY_SOURCE (before), EXECUTE_INDIRECT, COPY, or RT_AS MUST fail both
    // `clears_uav_dirty` and `flushes_uma_buffer_scopes`.
    let strip_sync_before = |mut gb: D3D12_GLOBAL_BARRIER, bit: D3D12_BARRIER_SYNC| {
        gb.SyncBefore = D3D12_BARRIER_SYNC(gb.SyncBefore.0 & !bit.0);
        gb
    };
    let strip_sync_after = |mut gb: D3D12_GLOBAL_BARRIER, bit: D3D12_BARRIER_SYNC| {
        gb.SyncAfter = D3D12_BARRIER_SYNC(gb.SyncAfter.0 & !bit.0);
        gb
    };
    let strip_acc_before = |mut gb: D3D12_GLOBAL_BARRIER, bit: D3D12_BARRIER_ACCESS| {
        gb.AccessBefore = D3D12_BARRIER_ACCESS(gb.AccessBefore.0 & !bit.0);
        gb
    };
    let strip_acc_after = |mut gb: D3D12_GLOBAL_BARRIER, bit: D3D12_BARRIER_ACCESS| {
        gb.AccessAfter = D3D12_BARRIER_ACCESS(gb.AccessAfter.0 & !bit.0);
        gb
    };

    // DIRECT-only graphics input bits:
    assert!(!flushes_uma_buffer_scopes(&strip_sync_before(direct_fb, D3D12_BARRIER_SYNC_INDEX_INPUT), true));
    assert!(!flushes_uma_buffer_scopes(&strip_sync_after(direct_fb, D3D12_BARRIER_SYNC_INDEX_INPUT), true));
    assert!(!flushes_uma_buffer_scopes(&strip_acc_before(direct_fb, D3D12_BARRIER_ACCESS_VERTEX_BUFFER), true));
    assert!(!flushes_uma_buffer_scopes(&strip_acc_after(direct_fb, D3D12_BARRIER_ACCESS_VERTEX_BUFFER), true));
    assert!(!flushes_uma_buffer_scopes(&strip_acc_before(direct_fb, D3D12_BARRIER_ACCESS_INDEX_BUFFER), true));
    assert!(!flushes_uma_buffer_scopes(&strip_acc_after(direct_fb, D3D12_BARRIER_ACCESS_INDEX_BUFFER), true));

    // Shared required sync/access bits on both DIRECT and COMPUTE:
    for (gb, direct) in [(direct_fb, true), (compute_fb, false)] {
        assert!(!flushes_uma_buffer_scopes(&strip_sync_before(gb, D3D12_BARRIER_SYNC_PREDICATION), direct));
        assert!(!flushes_uma_buffer_scopes(&strip_sync_after(gb, D3D12_BARRIER_SYNC_PREDICATION), direct));
        assert!(!flushes_uma_buffer_scopes(&strip_sync_before(gb, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT), direct));
        assert!(!flushes_uma_buffer_scopes(&strip_sync_after(gb, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT), direct));
        assert!(!flushes_uma_buffer_scopes(&strip_sync_before(gb, D3D12_BARRIER_SYNC_COPY), direct));
        assert!(!flushes_uma_buffer_scopes(&strip_sync_after(gb, D3D12_BARRIER_SYNC_COPY), direct));
        assert!(!flushes_uma_buffer_scopes(&strip_acc_after(gb, D3D12_BARRIER_ACCESS_COPY_DEST), direct));
        assert!(!flushes_uma_buffer_scopes(&strip_acc_before(gb, D3D12_BARRIER_ACCESS_COPY_DEST), direct));
        assert!(!flushes_uma_buffer_scopes(&strip_acc_before(gb, D3D12_BARRIER_ACCESS_COPY_SOURCE), direct));
        assert!(!flushes_uma_buffer_scopes(&strip_acc_after(gb, D3D12_BARRIER_ACCESS_COPY_SOURCE), direct));
        assert!(!flushes_uma_buffer_scopes(&strip_acc_before(gb, D3D12_BARRIER_ACCESS_PREDICATION), direct));
        assert!(!flushes_uma_buffer_scopes(&strip_acc_after(gb, D3D12_BARRIER_ACCESS_PREDICATION), direct));
        assert!(!flushes_uma_buffer_scopes(
            &strip_acc_before(gb, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ),
            direct,
        ));
        assert!(!flushes_uma_buffer_scopes(
            &strip_acc_after(gb, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ),
            direct,
        ));
        assert!(!flushes_uma_buffer_scopes(
            &strip_acc_before(gb, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE),
            direct,
        ));
        assert!(!flushes_uma_buffer_scopes(
            &strip_acc_after(gb, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE),
            direct,
        ));
    }

    // Narrow #146 barriers (compute-only or shading-only without COPY/CLEAR_UAV/RT_AS) must fail both.
    let mut acc_cs = GlobalBarrierAccum::new();
    acc_cs.push(
        D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
        true,
    );
    let cs_gb = acc_cs.finish(true).unwrap();
    assert!(!clears_uav_dirty(&cs_gb, true));
    assert!(!flushes_uma_buffer_scopes(&cs_gb, true));

    let mut acc_shading = GlobalBarrierAccum::new();
    acc_shading.push(
        D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
        D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
        false,
    );
    let shading_gb = acc_shading.finish(true).unwrap();
    assert!(
        !clears_uav_dirty(&shading_gb, true) && !flushes_uma_buffer_scopes(&shading_gb, true),
        "ALL_SHADING-only barrier missing COPY/CLEAR_UAV/RT_AS/PREDICATION/INDEX_INPUT must not clear uav_dirty or flush buffer scopes"
    );
}

#[test]
fn enhanced_tp_buf_barrier_switch_and_global_subsumption_work() {
    assert!(!parse_env_enhanced_tp_buf_barrier(None));
    assert!(!parse_env_enhanced_tp_buf_barrier(Some("")));
    assert!(!parse_env_enhanced_tp_buf_barrier(Some("0")));
    assert!(parse_env_enhanced_tp_buf_barrier(Some("1")));
    assert!(parse_env_enhanced_tp_buf_barrier(Some(" ON ")));

    let full = two_pass_records_global_barrier();
    assert!(is_full_global_sync(&full));
    let narrow = split_chain_inter_piece_barrier();
    assert!(global_barrier_subsumes(&full, &full));
    assert!(global_barrier_subsumes(&full, &narrow));
    assert!(!global_barrier_subsumes(&narrow, &full));

    let wider = slot146_fallback_global_barrier(true);
    assert!(global_barrier_subsumes(&wider, &narrow));
    assert!(!global_barrier_subsumes(&narrow, &wider));
    assert!(!global_barrier_subsumes(&wider, &full));
}

#[test]
fn bug2a_rt_and_bvh_barriers_include_compute_shading_and_uav_srv() {
    let build_as = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    let copy_as = D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    let rt_sync = D3D12_BARRIER_SYNC_RAYTRACING.0 as u32;
    let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    let ps = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
    let as_write = D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32;
    let as_read = D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32;
    let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    let srv = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;

    for direct in [true, false] {
        // BUILD_RT_AS -> COPY_RT_AS with AS_WRITE -> AS_READ must include COMPUTE_SHADING and
        // UAV | SRV on both sides, with zero direct-only bits on COMPUTE lists.
        let mut acc_bvh = GlobalBarrierAccum::new();
        acc_bvh.push(build_as, copy_as, as_write, as_read, true);
        let gb_bvh = acc_bvh.finish(direct).expect("bvh barrier");
        assert_ne!(gb_bvh.SyncBefore.0 as u32 & build_as, 0);
        assert_ne!(gb_bvh.SyncBefore.0 as u32 & cs, 0);
        assert_ne!(gb_bvh.SyncAfter.0 as u32 & copy_as, 0);
        assert_ne!(gb_bvh.SyncAfter.0 as u32 & cs, 0);
        assert_eq!(gb_bvh.AccessBefore.0 as u32 & (uav | srv), uav | srv);
        assert_eq!(gb_bvh.AccessAfter.0 as u32 & (uav | srv), uav | srv);
        if !direct {
            assert_eq!(gb_bvh.SyncBefore.0 as u32 & SYNC_DIRECT_ONLY, 0);
            assert_eq!(gb_bvh.SyncAfter.0 as u32 & SYNC_DIRECT_ONLY, 0);
            assert_eq!(gb_bvh.AccessBefore.0 as u32 & ACCESS_DIRECT_ONLY, 0);
            assert_eq!(gb_bvh.AccessAfter.0 as u32 & ACCESS_DIRECT_ONLY, 0);
        }

        // BUILD_RT_AS -> RAYTRACING (AS_WRITE -> AS_READ): RAYTRACING adds COMPUTE_SHADING
        // (+ PIXEL_SHADING ONLY on DIRECT) and UAV | SRV.
        let mut acc_rt = GlobalBarrierAccum::new();
        acc_rt.push(build_as, rt_sync, as_write, as_read, false);
        let gb_rt = acc_rt.finish(direct).expect("rt barrier");
        assert_ne!(gb_rt.SyncBefore.0 as u32 & cs, 0);
        assert_ne!(gb_rt.SyncAfter.0 as u32 & cs, 0);
        assert_eq!(gb_rt.AccessBefore.0 as u32 & (uav | srv), uav | srv);
        assert_eq!(gb_rt.AccessAfter.0 as u32 & (uav | srv), uav | srv);
        if direct {
            assert_ne!(gb_rt.SyncAfter.0 as u32 & ps, 0);
        } else {
            assert_eq!(gb_rt.SyncAfter.0 as u32 & ps, 0);
            assert_eq!(gb_rt.SyncBefore.0 as u32 & SYNC_DIRECT_ONLY, 0);
            assert_eq!(gb_rt.SyncAfter.0 as u32 & SYNC_DIRECT_ONLY, 0);
            assert_eq!(gb_rt.AccessBefore.0 as u32 & ACCESS_DIRECT_ONLY, 0);
            assert_eq!(gb_rt.AccessAfter.0 as u32 & ACCESS_DIRECT_ONLY, 0);
        }

        // RAYTRACING -> RAYTRACING with non-AS access (UAV -> SRV) also widens sync + UAV|SRV.
        let mut acc_rt_uav = GlobalBarrierAccum::new();
        acc_rt_uav.push(rt_sync, rt_sync, uav, srv, false);
        let gb_rt_uav = acc_rt_uav.finish(direct).expect("rt uav barrier");
        assert_ne!(gb_rt_uav.SyncBefore.0 as u32 & cs, 0);
        assert_ne!(gb_rt_uav.SyncAfter.0 as u32 & cs, 0);
        assert_eq!(gb_rt_uav.AccessBefore.0 as u32 & (uav | srv), uav | srv);
        assert_eq!(gb_rt_uav.AccessAfter.0 as u32 & (uav | srv), uav | srv);
        if direct {
            assert_ne!(gb_rt_uav.SyncBefore.0 as u32 & ps, 0);
            assert_ne!(gb_rt_uav.SyncAfter.0 as u32 & ps, 0);
        } else {
            assert_eq!(gb_rt_uav.SyncBefore.0 as u32 & SYNC_DIRECT_ONLY, 0);
            assert_eq!(gb_rt_uav.SyncAfter.0 as u32 & SYNC_DIRECT_ONLY, 0);
        }
    }
}

#[test]
fn bug2b_non_pixel_shading_widens_on_direct_and_does_not_subsume_compute_or_rt() {
    let non_pixel = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32;
    let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    let srv = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;

    // On DIRECT lists, NON_PIXEL_SHADING widens with COMPUTE_SHADING (two-pass mesh Pass 1).
    let mut acc = GlobalBarrierAccum::new();
    acc.push(non_pixel, non_pixel, uav, srv, false);
    let gb_dir = acc.finish(true).expect("direct non_pixel barrier");
    assert_ne!(gb_dir.SyncBefore.0 as u32 & non_pixel, 0);
    assert_ne!(gb_dir.SyncBefore.0 as u32 & cs, 0);
    assert_ne!(gb_dir.SyncAfter.0 as u32 & non_pixel, 0);
    assert_ne!(gb_dir.SyncAfter.0 as u32 & cs, 0);

    // On COMPUTE lists, NON_PIXEL_SHADING is stripped and widened to COMPUTE_SHADING only.
    let mut acc_comp = GlobalBarrierAccum::new();
    acc_comp.push(non_pixel, non_pixel, uav, srv, false);
    let gb_comp = acc_comp.finish(false).expect("compute non_pixel barrier");
    assert_eq!(gb_comp.SyncBefore.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_eq!(gb_comp.SyncAfter.0 as u32 & SYNC_DIRECT_ONLY, 0);
    assert_ne!(gb_comp.SyncBefore.0 as u32 & cs, 0);
    assert_ne!(gb_comp.SyncAfter.0 as u32 & cs, 0);

    // global_barrier_subsumes: NON_PIXEL_SHADING covers VERTEX_SHADING, but MUST NOT subsume
    // COMPUTE_SHADING or RAYTRACING.
    let prev_non_pixel = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
        ),
    };
    let next_vs = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_VERTEX_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_VERTEX_SHADING,
        ..prev_non_pixel
    };
    let next_cs = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        ..prev_non_pixel
    };
    let next_rt = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_RAYTRACING,
        SyncAfter: D3D12_BARRIER_SYNC_RAYTRACING,
        ..prev_non_pixel
    };
    assert!(global_barrier_subsumes(&prev_non_pixel, &next_vs));
    assert!(
        !global_barrier_subsumes(&prev_non_pixel, &next_cs),
        "NON_PIXEL_SHADING must NOT subsume COMPUTE_SHADING"
    );
    assert!(
        !global_barrier_subsumes(&prev_non_pixel, &next_rt),
        "NON_PIXEL_SHADING must NOT subsume RAYTRACING"
    );
}

#[test]
fn bug2c_same_layout_rt_and_depth_write_slot146_emits_sync_under_full_mode() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        ty: D3D12_COMMAND_LIST_TYPE,
        legacy_barriers: AtomicUsize,
    }
    unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        (*(this as *const FakeList)).ty
    }
    unsafe extern "system" fn fake_resource_barrier(this: *mut c_void, n: u32, _: *const [u32; 8]) {
        (*(this as *const FakeList)).legacy_barriers.fetch_add(n as usize, Ordering::Relaxed);
    }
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

    let mut orig_vt = [0usize; 64];
    orig_vt[PC_GET_TYPE] = fake_get_type as usize;
    orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
    let mut ext_vt = [0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let mut list = FakeList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        legacy_barriers: AtomicUsize::new(0),
    };
    let list_ptr = (&mut list as *mut FakeList).cast::<c_void>();
    unsafe { on_create(list_ptr, 0xA2C0, 0, D3D12_COMMAND_LIST_TYPE_DIRECT) };

    let mut rt_vt = Box::new([0usize; 16]);
    rt_vt[10] = get_rt_desc as usize;
    let rt_obj = Box::new(rt_vt.as_ptr());
    let rt_raw = &*rt_obj as *const *const usize as usize;

    let mut ds_vt = Box::new([0usize; 16]);
    ds_vt[10] = get_ds_desc as usize;
    let ds_obj = Box::new(ds_vt.as_ptr());
    let ds_raw = &*ds_obj as *const *const usize as usize;

    let recorded: Arc<Mutex<Vec<D3D12_GLOBAL_BARRIER>>> = Arc::new(Mutex::new(Vec::new()));
    let rec_cb = recorded.clone();
    let _spy = set_barrier_spy_for_test(move |_list, groups| {
        let mut out = rec_cb.lock().unwrap();
        for g in groups {
            if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                out.push(unsafe { *g.Anonymous.pGlobalBarriers });
            }
        }
        true
    });

    let _full = barrier_stats::set_scoped_barriers_mode_for_test(
        barrier_stats::ScopedBarriersMode::Full,
    );

    let tb_rt = D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_RENDER_TARGET,
        SyncAfter: D3D12_BARRIER_SYNC_RENDER_TARGET,
        AccessBefore: D3D12_BARRIER_ACCESS_RENDER_TARGET,
        AccessAfter: D3D12_BARRIER_ACCESS_RENDER_TARGET,
        LayoutBefore: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        LayoutAfter: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        pResource: ManuallyDrop::new(unsafe {
            std::mem::transmute_copy::<usize, Option<ID3D12Resource>>(&rt_raw)
        }),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            ..Default::default()
        },
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    let grp_rt = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_rt },
    };

    let tb_ds = D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_DEPTH_STENCIL,
        SyncAfter: D3D12_BARRIER_SYNC_DEPTH_STENCIL,
        AccessBefore: D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
        AccessAfter: D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
        LayoutBefore: D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        LayoutAfter: D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        pResource: ManuallyDrop::new(unsafe {
            std::mem::transmute_copy::<usize, Option<ID3D12Resource>>(&ds_raw)
        }),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            ..Default::default()
        },
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    let grp_ds = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &tb_ds },
    };

    // ENH=1: RT->RT and DSW->DSW must emit full_global_barrier() even if only rt_ds_dirty is set
    // (uma_uav_dirty cleared by an earlier UMA barrier), and must clear rt_ds_dirty afterward.
    {
        let _on = set_enhanced_barriers_for_test(Some(true));
        crate::hle::d3d12x::bind::mark_rt_ds_dirty(list_ptr);
        crate::hle::d3d12x::bind::clear_uma_uav_dirty(list_ptr);
        unsafe { uav_barrier_x(list_ptr, 1, (&grp_rt as *const D3D12_BARRIER_GROUP).cast::<c_void>()) };
        let ev_rt = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(ev_rt.len(), 1);
        assert!(is_full_global_sync(&ev_rt[0]), "expected full_global_barrier for RT->RT, got {:?}", ev_rt[0]);
        assert!(!crate::hle::d3d12x::bind::is_rt_ds_dirty(list_ptr));
        assert!(flushes_uma_buffer_scopes(&ev_rt[0], true));
        assert!(clears_rt_ds_dirty(&ev_rt[0], true));

        crate::hle::d3d12x::bind::mark_rt_ds_dirty(list_ptr);
        crate::hle::d3d12x::bind::clear_uma_uav_dirty(list_ptr);
        unsafe { uav_barrier_x(list_ptr, 1, (&grp_ds as *const D3D12_BARRIER_GROUP).cast::<c_void>()) };
        let ev_ds = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(ev_ds.len(), 1);
        assert!(is_full_global_sync(&ev_ds[0]), "expected full_global_barrier for DSW->DSW, got {:?}", ev_ds[0]);
        assert!(!crate::hle::d3d12x::bind::is_rt_ds_dirty(list_ptr));
    }

    // ENH=0: RT->RT and DSW->DSW must emit legacy UAV(NULL) rather than dropping silently.
    {
        let _off = set_enhanced_barriers_for_test(Some(false));
        list.legacy_barriers.store(0, Ordering::Relaxed);
        crate::hle::d3d12x::bind::mark_rt_ds_dirty(list_ptr);
        unsafe { uav_barrier_x(list_ptr, 1, (&grp_rt as *const D3D12_BARRIER_GROUP).cast::<c_void>()) };
        assert_eq!(list.legacy_barriers.load(Ordering::Relaxed), 1);

        crate::hle::d3d12x::bind::mark_rt_ds_dirty(list_ptr);
        unsafe { uav_barrier_x(list_ptr, 1, (&grp_ds as *const D3D12_BARRIER_GROUP).cast::<c_void>()) };
        assert_eq!(list.legacy_barriers.load(Ordering::Relaxed), 2);
    }

    crate::hle::d3d12x::barrier_groups::forget(rt_raw);
    crate::hle::d3d12x::barrier_groups::forget(ds_raw);
    on_release(list_ptr as usize);
    crate::hle::d3d12x::bind::forget(list_ptr);
}

#[test]
fn merge_global_barriers_collapses_sync_all_and_promotes_illegal_combinations() {
    let tex_dir = texture_only_alias_global_barrier(true);
    let tex_comp = texture_only_alias_global_barrier(false);
    // Compute texture-only preset must never carry DIRECT-only `SYNC_ALL_SHADING`.
    assert_eq!(
        (tex_comp.SyncBefore.0 | tex_comp.SyncAfter.0) & D3D12_BARRIER_SYNC_ALL_SHADING.0,
        0,
        "COMPUTE texture-only preset must omit SYNC_ALL_SHADING"
    );
    // Neither preset may carry layout-exclusive RT/DS/Resolve accesses alongside UAV/SRV/COPY.
    let layout_excl = D3D12_BARRIER_ACCESS_RENDER_TARGET.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
        | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
        | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0;
    assert_eq!((tex_dir.AccessBefore.0 | tex_dir.AccessAfter.0) & layout_excl, 0);
    assert_eq!((tex_comp.AccessBefore.0 | tex_comp.AccessAfter.0) & layout_excl, 0);

    // 1. Merging `SYNC_ALL` with narrower sync bits collapses cleanly to `SYNC_ALL` (never OR'd).
    let sync_all_uav = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    };
    let merged_all = merge_global_barriers(sync_all_uav, tex_dir);
    assert_eq!(merged_all.SyncBefore, D3D12_BARRIER_SYNC_ALL);
    assert_ne!(merged_all.SyncAfter, D3D12_BARRIER_SYNC_ALL);

    // 2. Asymmetric `ACCESS_COMMON` (one side COMMON, other side non-COMMON) promotes to `full_global_barrier()`.
    let asym_common = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COPY,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    };
    assert_eq!(merge_global_barriers(asym_common, tex_dir), full_global_barrier());

    // 3. `SYNC_SPLIT` promotes to `full_global_barrier()`.
    let split_gb = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_SPLIT,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    };
    assert_eq!(merge_global_barriers(split_gb, tex_dir), full_global_barrier());

    // 4. Mixing layout-exclusive `RENDER_TARGET` with `UNORDERED_ACCESS` promotes to `full_global_barrier()`.
    let rt_only = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_RENDER_TARGET,
        SyncAfter: D3D12_BARRIER_SYNC_RENDER_TARGET,
        AccessBefore: D3D12_BARRIER_ACCESS_RENDER_TARGET,
        AccessAfter: D3D12_BARRIER_ACCESS_RENDER_TARGET,
    };
    assert_eq!(merge_global_barriers(rt_only, tex_dir), full_global_barrier());
}

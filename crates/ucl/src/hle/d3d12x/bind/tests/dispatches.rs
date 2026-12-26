use super::*;

static FAKE_CLEAR_CALLS: AtomicUsize = AtomicUsize::new(0);
static FAKE_CLOSE_CALLS: AtomicUsize = AtomicUsize::new(0);
static FAKE_CLOSED: AtomicBool = AtomicBool::new(false);
static FAKE_RESET_FAIL: AtomicBool = AtomicBool::new(false);
static FAKE_LAST_RESET_PSO: AtomicUsize = AtomicUsize::new(0);
static FAKE_LAST_CLEAR_PSO: AtomicUsize = AtomicUsize::new(usize::MAX);

unsafe extern "system" fn fake_clear_state(_this: *mut c_void, pso: *mut c_void) {
    FAKE_CLEAR_CALLS.fetch_add(1, Ordering::Relaxed);
    FAKE_LAST_CLEAR_PSO.store(pso as usize, Ordering::Release);
}
unsafe extern "system" fn fake_close(_this: *mut c_void) -> windows::core::HRESULT {
    FAKE_CLOSE_CALLS.fetch_add(1, Ordering::Relaxed);
    FAKE_CLOSED.store(true, Ordering::Release);
    windows::core::HRESULT(0)
}
unsafe extern "system" fn fake_reset(_this: *mut c_void, _alloc: usize, pso: usize) -> i32 {
    FAKE_LAST_RESET_PSO.store(pso, Ordering::Release);
    if FAKE_RESET_FAIL.load(Ordering::Acquire) || !FAKE_CLOSED.swap(false, Ordering::AcqRel) {
        crate::util::E_FAIL
    } else { 0 }
}

/// A `DispatchX` with thread dimensions of more than 65 535 groups once converted is folded
/// as a dispatch of that many groups (`translated_dispatch`: conversion first, then `fold`):
/// the console's group count goes to `IO_GROUP_LIMIT`, the thread count to
/// `IO_THREAD_LIMIT`. Taken as groups, the same counts were 64x the groups and left out.
#[test]
fn dispatch_x_with_thread_dimensions_past_the_d3d12_limit_is_folded_in_groups() {
    let most = 1 << 22;
    let pso = 0x7300_0011usize;
    real::register_threads_for_test(pso, [64, 1, 1]);
    // 10 000 001 threads: 156 251 groups of 64, the last with one thread
    let (groups, limits) = dispatch_groups(pso, [10_000_001, 1, 1], 0x20).unwrap();
    assert_eq!((groups, limits), ([156_251, 1, 1], [10_000_001, 0, 0]));
    let (limit, folded) = fold_counts_within(groups[0], groups[1], groups[2], most);
    assert_eq!((limit, folded), (156_251, [65_535, 3, 1]));
    assert!(folded[0] * folded[1] >= groups[0] && folded[0] * folded[1] - groups[0] < folded[0]);
    // the counts as groups: past what a dispatch may run, nothing at all
    assert_eq!(fold_counts_within(10_000_001, 1, 1, most), (0, [0, 0, 0]));
    // 8 x 8 groups, 600 000 x 8 threads: one row of 75 000 groups, foldable (as groups the
    // counts were two dimensions past the limit, clamped)
    let pso2 = 0x7300_0012usize;
    real::register_threads_for_test(pso2, [8, 8, 1]);
    let (groups, limits) = dispatch_groups(pso2, [600_000, 8, 1], 0x8020).unwrap();
    assert_eq!((groups, limits), ([75_000, 1, 1], [0, 0, 0]));
    assert_eq!(fold_counts_within(groups[0], groups[1], groups[2], most), (75_000, [65_535, 2, 1]));
}

/// `IO_THREAD_LIMIT` takes three io slots no other value has: in the trap-temp range
/// (ttmp0..15, SGPRs 108..=123, which titles' programs do not use), apart from each other
/// and from the GS, UMA base, loop budget and group limit slots.
#[test]
fn dispatch_thread_limit_slots_collide_with_no_other_io_slot() {
    use crate::gpu::recomp::{
        IO_DIRECT_MS_DIM_X, IO_DIRECT_MS_DIM_XY, IO_GROUP_LIMIT, IO_GS_PRIMS, IO_GS_VERTICES,
        IO_LOOP_BUDGET, IO_MESH_GROUP_BASE, IO_QUAD_SAMPLE_MASK_HI, IO_QUAD_SAMPLE_MASK_LO,
        IO_THREAD_LIMIT, IO_UMA_BASE_HI, IO_USER_ZERO, KERNEL_SCC_SLOT, KERNEL_SGPRS,
    };
    let mut all = vec![
        IO_GS_PRIMS,
        IO_GS_VERTICES,
        IO_UMA_BASE_HI,
        IO_LOOP_BUDGET,
        IO_GROUP_LIMIT,
        IO_MESH_GROUP_BASE,
        IO_USER_ZERO,
        IO_DIRECT_MS_DIM_X,
        IO_DIRECT_MS_DIM_XY,
        IO_QUAD_SAMPLE_MASK_LO,
        IO_QUAD_SAMPLE_MASK_HI,
    ];
    all.extend(IO_THREAD_LIMIT);
    let mut unique = all.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), all.len(), "{all:?}");
    for s in all {
        assert!((108..=123).contains(&s) && s < KERNEL_SGPRS && s != KERNEL_SCC_SLOT, "slot {s}");
    }
}

/// The frame capture records a `DispatchX` with thread dimensions with its thread counts,
/// flags and the groups they launch (none known for a pipeline whose group shape is not);
/// other dispatches with their groups.
#[test]
fn a_dispatch_x_with_thread_dimensions_is_captured_with_its_groups() {
    use super::super::super::capture::WorkKind;
    let pso = 0x7300_0021usize;
    real::register_threads_for_test(pso, [64, 1, 1]);
    assert_eq!(captured_dispatch(pso, [100, 1, 1], 0x20), WorkKind::DispatchThreads { threads: [100, 1, 1], flags: 0x20, groups: Some([2, 1, 1]) });
    assert_eq!(captured_dispatch(0x7300_00FE, [100, 1, 1], 0x8020), WorkKind::DispatchThreads { threads: [100, 1, 1], flags: 0x8020, groups: None });
    assert_eq!(captured_dispatch(pso, [7, 2, 1], 0x8000), WorkKind::Dispatch([7, 2, 1]));
    assert_eq!(captured_dispatch(pso, [7, 2, 1], 0), WorkKind::Dispatch([7, 2, 1]));
}

#[test]
fn deferred_reset_virtual_null_keeps_the_split_resolution_only_on_the_resetting_segment() {
    #[repr(C)]
    struct List {
        vt: *const usize,
        other: *mut c_void,
        native: AtomicUsize,
    }

    unsafe extern "system" fn native_set(this: *mut c_void, pso: *mut c_void) {
        (*(this as *const List)).native.store(pso as usize, Ordering::Relaxed);
    }

    // Mirror vkd3d: Reset re-enters the adopted SetPipelineState slot, including for NULL.
    unsafe extern "system" fn native_reset(this: *mut c_void, _: usize, initial: usize) -> i32 {
        let list = &*(this as *const List);
        let set: unsafe extern "system" fn(*mut c_void, *mut c_void) = std::mem::transmute(*list.vt.add(25));
        set(this, initial as *mut c_void);
        set(list.other, std::ptr::null_mut());
        0
    }

    let mut orig = [0usize; 64];
    orig[10] = native_reset as usize;
    orig[25] = native_set as usize;
    let mut ext = [0usize; 65];
    ext[0] = orig.as_ptr() as usize;
    ext[1..].copy_from_slice(&orig);
    ext[1 + 25] = set_pipeline_state as usize;
    let vt = unsafe { ext.as_ptr().add(1) };
    let _class = real::test_adopted_command_list_class(orig.as_ptr() as usize, vt as usize);
    let source = List { vt, other: std::ptr::null_mut(), native: AtomicUsize::new(1) };
    let src = &source as *const List as *mut c_void;
    let segment = List { vt, other: src, native: AtomicUsize::new(1) };
    let seg = &segment as *const List as *mut c_void;

    let standin = 0x7128_6101usize;
    let pso_vt = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut built = ResolutionPso { vtable: pso_vt.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut built as *mut ResolutionPso as usize;
    pso_async::submit_lazy(standin, true, Box::new(move || raw), 0);
    for list in [src, seg] {
        unsafe { list_x::on_create(list, 0, standin, D3D12_COMMAND_LIST_TYPE_DIRECT) };
    }
    reset(src, 0, standin);
    seed_reset_state_for_test(src, 0, standin, Vec::new());
    install_prepared_split(prepare_split(src, seg, 0));
    let identity = with(seg, |s| s.resolution.as_ref().unwrap().identity_for_test());
    let saved = reset_state_for_test(seg);
    set_pc_bound_pso_if_present(seg, raw);
    let epoch = real::native_pso_bind_epoch(seg);
    assert_eq!(unsafe { list_x::reset_deferred_segment(seg, 0) }, 0);

    assert_eq!(segment.native.load(Ordering::Relaxed), 0);
    assert_ne!(real::native_pso_bind_epoch(seg), epoch);
    assert_eq!(with(seg, |s| s.pc_bound_pso), 0);
    assert_eq!(reset_state_for_test(seg), saved);
    assert_eq!(list_x::bound_pipeline_for_test(seg as usize), standin);
    let resolution = with(seg, |s| s.resolution.clone()).unwrap();
    assert_eq!(resolution.identity_for_test(), identity);
    assert_eq!(resolve_pipeline(seg as usize, bound_pso(seg), Some(resolution)), Some(raw));
    assert_eq!(list_x::native_generation_count_for_test(seg as usize), 1);

    // A different list on the same thread, and an explicit NULL after Reset, both clear.
    assert_eq!(source.native.load(Ordering::Relaxed), 0);
    assert_eq!(bound_pso(src), 0);
    assert!(with(src, |s| s.resolution.is_none()));
    unsafe { set_pipeline_state(seg, std::ptr::null_mut()) };
    assert_eq!(bound_pso(seg), 0);
    assert!(with(seg, |s| s.resolution.is_none()));
    assert_eq!(list_x::bound_pipeline_for_test(seg as usize), 0);

    for list in [src, seg] {
        forget(list);
        list_x::on_release(list as usize);
    }
    assert_eq!(pso_async::released(standin), raw);
    assert_eq!(unsafe { resolution_release(raw as *mut c_void) }, 0);
}

#[test]
fn title_pipeline_binds_use_one_retained_identity_and_fail_closed() {
    let _stop_abi = STOP_ABI_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize; orig_vt[2] = fake_release as usize;
    orig_vt[9] = fake_close as usize; orig_vt[11] = fake_clear_state as usize;
    orig_vt[10] = fake_reset as usize; orig_vt[14] = fake_dispatch as usize;
    orig_vt[25] = fake_set_pso as usize; orig_vt[59] = fake_execute_indirect as usize;
    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    let fake = Box::new(FakeAdoptedList {
        vt: unsafe { ext_vt.as_ptr().add(1) }, refs: AtomicUsize::new(1),
        dispatch_calls: AtomicUsize::new(0), set_compute_rs_calls: AtomicUsize::new(0),
        set_compute_uav_calls: AtomicUsize::new(0), set_pso_calls: AtomicUsize::new(0),
        last_pso: AtomicUsize::new(0), execute_indirect_calls: AtomicUsize::new(0),
    });
    let list = &*fake as *const FakeAdoptedList as *mut c_void;
    let _class = real::test_command_list_class(
        orig_vt.as_ptr() as usize,
        unsafe { ext_vt.as_ptr().add(1) } as usize,
    );
    unsafe { list_x::on_create(list, 0, 0, D3D12_COMMAND_LIST_TYPE_DIRECT) };
    let pso_vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut old = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let old_raw = &mut old as *mut ResolutionPso as usize;
    let replacement_raw = &mut replacement as *mut ResolutionPso as usize;
    let original = 0x7100_48F8usize;
    pso_async::submit_lazy(original, true, Box::new(move || old_raw), 0);
    assert_eq!(pso_async::resolve_wait(original), old_raw);
    let retained = pso_async::begin_pipeline_resolution(original).unwrap();
    let retained_identity = retained.identity_for_test();
    let old_owner = pso_async::released(original);
    let replacement_calls = Arc::new(AtomicUsize::new(0)); let calls = replacement_calls.clone();
    pso_async::submit_lazy(original, true, Box::new(move || {
        calls.fetch_add(1, Ordering::Relaxed);
        replacement_raw
    }), 0);
    let alias_calls = Arc::new(AtomicUsize::new(0)); let calls = alias_calls.clone();
    pso_async::submit_lazy(old_raw, true, Box::new(move || {
        calls.fetch_add(1, Ordering::Relaxed);
        replacement_raw
    }), 0);
    FAKE_PIN_COUNT_AT_SET.store(0, Ordering::Release);
    unsafe { set_pipeline_state_retained(list, original, Some(retained)) };
    assert_eq!(fake.last_pso.load(Ordering::Acquire), old_raw);
    assert_eq!(FAKE_PIN_COUNT_AT_SET.load(Ordering::Acquire), 1, "exact generation was not pinned before native SetPipelineState");
    assert_eq!(replacement_calls.load(Ordering::Relaxed), 0);
    assert_eq!(alias_calls.load(Ordering::Relaxed), 0);
    assert_eq!(list_x::bound_pipeline_for_test(list as usize), original);
    assert_eq!(with(list, |s| s.resolution.as_ref().unwrap().identity_for_test()), retained_identity);
    let clear_resolution = with(list, |s| s.resolution.clone());
    FAKE_CLEAR_CALLS.store(0, Ordering::Release);
    unsafe { clear_pipeline_state_retained(list, original, clear_resolution) };
    assert_eq!(FAKE_CLEAR_CALLS.load(Ordering::Acquire), 1);
    assert_eq!(FAKE_LAST_CLEAR_PSO.load(Ordering::Acquire), old_raw);
    assert_eq!(list_x::native_generation_count_for_test(list as usize), 1, "Set and Clear duplicated the exact generation pin");
    assert_eq!(replacement_calls.load(Ordering::Relaxed), 0);
    assert_eq!(alias_calls.load(Ordering::Relaxed), 0);
    let unavailable = pso_async::pipeline_resolution_for_compute_test(original, || {})
        .unavailable_for_test();
    let (before_sets, before_clears) = (fake.set_pso_calls.load(Ordering::Relaxed), FAKE_CLEAR_CALLS.load(Ordering::Relaxed));
    unsafe { set_pipeline_state_retained(list, original, Some(unavailable)) };
    assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), before_sets, "unavailable SetPipelineState rebound the prior native pipeline");
    assert_eq!(FAKE_CLEAR_CALLS.load(Ordering::Relaxed), before_clears, "eligible omission reset logical root state");
    assert!(!list_x::recording_poisoned(list as usize));
    unsafe {
        assert!(!dispatch_flags(list, 1, 1, 1, 0), "unavailable Dispatch must report emitted=false");
        assert!(
            !execute_indirect_retained(
                list, 1, 1, 0, 0, 0, 0, IndirectSignatureInfo::new(true, false, None),
            ),
            "unavailable ExecuteIndirect must report emitted=false"
        );
    }
    assert_eq!(fake.dispatch_calls.load(Ordering::Relaxed), 0, "unavailable Dispatch executed the preceding PSO");
    assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 0, "unavailable ExecuteIndirect executed the preceding PSO");

    let unavailable = pso_async::pipeline_resolution_for_test(original, || {}).unavailable_for_test();
    let (before_sets, before_clears) = (fake.set_pso_calls.load(Ordering::Relaxed), FAKE_CLEAR_CALLS.load(Ordering::Relaxed));
    unsafe { set_pipeline_state_retained(list, original, Some(unavailable)) };
    assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), before_sets);
    assert_eq!(FAKE_CLEAR_CALLS.load(Ordering::Relaxed), before_clears, "poisoning reset physical state");
    assert!(list_x::recording_poisoned(list as usize));
    FAKE_CLOSE_CALLS.store(0, Ordering::Release);
    FAKE_CLOSED.store(false, Ordering::Release);
    assert!(unsafe { real::close_for_test(list) } < 0);
    assert_eq!(FAKE_CLOSE_CALLS.load(Ordering::Acquire), 1, "poisoned Close did not close natively");
    assert!(real::submission_rejected_for_test(&[list]), "poisoned recording passed submission guard");

    let (parent, bundle) = (0x7100_48FAusize, 0x7100_48FBusize);
    unsafe {
        list_x::on_create(parent as *mut c_void, 0, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        list_x::on_create(bundle as *mut c_void, 0, 0, D3D12_COMMAND_LIST_TYPE_BUNDLE);
    }
    list_x::poison_recording(bundle);
    list_x::on_execute_bundle(parent, bundle); list_x::on_execute_bundle(parent, bundle);
    assert!(real::submission_rejected_for_test(&[parent as *mut c_void]));
    list_x::on_release(parent); list_x::on_release(bundle);

    let unavailable = pso_async::pipeline_resolution_for_test(original, || {}).unavailable_for_test();
    FAKE_LAST_CLEAR_PSO.store(usize::MAX, Ordering::Release);
    unsafe { clear_pipeline_state_retained(list, original, Some(unavailable)) };
    assert_eq!(FAKE_LAST_CLEAR_PSO.load(Ordering::Acquire), 0, "unavailable ClearState did not send NULL");
    assert_eq!(with(list, |s| s.pso), original);
    assert_eq!(list_x::bound_pipeline_for_test(list as usize), original);
    assert!(list_x::recording_poisoned(list as usize), "ClearState must not unpoison a recording");
    assert_eq!(unsafe { list_x::reset_pc(list, 0, 0) }, 0);
    assert!(!list_x::recording_poisoned(list as usize), "successful Reset must clear poison");

    forget(list);
    list_x::clear_segment_state(list as usize);
    list_x::on_release(list as usize);
    assert_eq!(pso_async::released(original), 0);
    assert_eq!(pso_async::released(old_raw), 0);
    assert_eq!(unsafe { resolution_release(old_owner as *mut c_void) }, 0);
    assert_eq!(unsafe { resolution_release(replacement_raw as *mut c_void) }, 0);
}

#[test]
fn prepared_initial_pipeline_commits_only_after_create_or_reset_success() {
    let _stop_abi = STOP_ABI_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize; orig_vt[2] = fake_release as usize;
    orig_vt[10] = fake_reset as usize;
    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize; ext_vt[1..].copy_from_slice(&orig_vt);
    let fake = Box::new(FakeAdoptedList {
        vt: unsafe { ext_vt.as_ptr().add(1) }, refs: AtomicUsize::new(1),
        dispatch_calls: AtomicUsize::new(0), set_compute_rs_calls: AtomicUsize::new(0),
        set_compute_uav_calls: AtomicUsize::new(0), set_pso_calls: AtomicUsize::new(0),
        last_pso: AtomicUsize::new(0), execute_indirect_calls: AtomicUsize::new(0),
    });
    let list = &*fake as *const FakeAdoptedList as *mut c_void;
    let _class = real::test_command_list_class(
        orig_vt.as_ptr() as usize,
        unsafe { ext_vt.as_ptr().add(1) } as usize,
    );
    unsafe { list_x::on_create(list, 0, 0, D3D12_COMMAND_LIST_TYPE_DIRECT) };
    let fallback = PreparedNativePipeline::from_resolution(
        0x7100_4900, Some(pso_async::pipeline_resolution_for_test(0x7100_4900, || {})),
    );
    assert_eq!(fallback.raw(), 0x7100_4900); drop(fallback);
    let pso_vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut exact = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let (exact_raw, replacement_raw) = (&mut exact as *mut ResolutionPso as usize, &mut replacement as *mut ResolutionPso as usize);
    let original = 0x7100_4901usize;
    pso_async::submit_lazy(original, false, Box::new(move || exact_raw), 0);
    assert_eq!(pso_async::resolve_wait(original), exact_raw);
    let failed_create = PreparedNativePipeline::from_resolution(
        original, pso_async::begin_pipeline_resolution(original),
    );
    assert_eq!(failed_create.raw(), exact_raw); drop(failed_create);
    assert_eq!(list_x::native_generation_count_for_test(list as usize), 0);
    let retained = pso_async::begin_pipeline_resolution(original).unwrap();
    let identity = retained.identity_for_test();
    let prepared = PreparedNativePipeline::from_resolution(original, Some(retained));
    assert_eq!(prepared.raw(), exact_raw);
    let exact_owner = pso_async::released(original);
    let replacement_calls = Arc::new(AtomicUsize::new(0)); let calls = replacement_calls.clone();
    pso_async::submit_lazy(original, false, Box::new(move || { calls.fetch_add(1, Ordering::Relaxed); replacement_raw }), 0);
    prepared.commit(list, 0);
    assert_eq!(with(list, |s| s.resolution.as_ref().unwrap().identity_for_test()), identity);
    assert_eq!(list_x::native_generation_count_for_test(list as usize), 1);
    assert_eq!(replacement_calls.load(Ordering::Relaxed), 0);

    let unavailable = pso_async::pipeline_resolution_for_compute_test(0x7100_4902, || {}).unavailable_for_test();
    let prepared = PreparedNativePipeline::from_resolution(0x7100_4902, Some(unavailable));
    assert_eq!(prepared.raw(), 0); prepared.commit(list, 0);
    assert!(!list_x::recording_poisoned(list as usize));
    let unavailable = pso_async::pipeline_resolution_for_test(0x7100_4903, || {}).unavailable_for_test();
    PreparedNativePipeline::from_resolution(0x7100_4903, Some(unavailable)).commit(list, 0);
    assert!(list_x::recording_poisoned(list as usize));
    let old_identity = with(list, |s| s.resolution.as_ref().unwrap().identity_for_test());
    drop(PreparedNativePipeline::from_resolution(
        0x7100_4904, Some(pso_async::pipeline_resolution_for_test(0x7100_4904, || {})),
    ));
    assert_eq!(with(list, |s| s.resolution.as_ref().unwrap().identity_for_test()), old_identity);
    assert!(list_x::recording_poisoned(list as usize));

    let mut reset_exact = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let reset_raw = &mut reset_exact as *mut ResolutionPso as usize;
    let reset_original = 0x7100_4906usize;
    pso_async::submit_lazy(reset_original, false, Box::new(move || reset_raw), 0);
    assert_eq!(pso_async::resolve_wait(reset_original), reset_raw);
    FAKE_CLOSED.store(true, Ordering::Release); FAKE_RESET_FAIL.store(true, Ordering::Release);
    assert!(unsafe { real::reset_for_test(list, std::ptr::null_mut(), reset_original as *mut c_void) } < 0);
    assert_eq!(FAKE_LAST_RESET_PSO.load(Ordering::Acquire), reset_raw);
    assert!(list_x::recording_poisoned(list as usize));
    assert_eq!(with(list, |s| s.resolution.as_ref().unwrap().identity_for_test()), old_identity);
    assert_eq!(list_x::native_generation_count_for_test(list as usize), 1);
    FAKE_RESET_FAIL.store(false, Ordering::Release);
    FAKE_CLOSED.store(true, Ordering::Release);
    assert_eq!(unsafe { real::reset_for_test(list, std::ptr::null_mut(), std::ptr::null_mut()) }, 0);
    assert_eq!(FAKE_LAST_RESET_PSO.load(Ordering::Acquire), 0);
    assert!(!list_x::recording_poisoned(list as usize));

    FAKE_CLOSED.store(true, Ordering::Release);
    assert_eq!(unsafe { list_x::reset_pc(list, 0, reset_original) }, 0);
    assert_eq!(FAKE_LAST_RESET_PSO.load(Ordering::Acquire), reset_raw);
    assert_eq!(tracked_pso(list), reset_original);
    assert_eq!(list_x::native_generation_count_for_test(list as usize), 1);
    let reset_owner = pso_async::released(reset_original);

    forget(list); list_x::clear_segment_state(list as usize); list_x::on_release(list as usize);
    assert_eq!(pso_async::released(original), 0);
    assert_eq!(unsafe { resolution_release(exact_owner as *mut c_void) }, 0);
    assert_eq!(unsafe { resolution_release(replacement_raw as *mut c_void) }, 0);
    assert_eq!(unsafe { resolution_release(reset_owner as *mut c_void) }, 0);
}

/// `DispatchX` with thread dimensions (flag 0x20, as the BVH builder's rehydration passes
/// use it): the console launches whole groups of the pipeline's `numthreads` and leaves
/// the lanes past the count out; without the flag the counts are groups. With the flag
/// and a group shape not known, nothing is launched (the counts as groups was the bug).
#[test]
fn dispatch_x_with_thread_dimensions_launches_whole_groups() {
    let pso = 0x7300_0001usize;
    real::register_threads_for_test(pso, [64, 1, 1]);
    // 640 threads in groups of 64: 10 groups, the last one whole
    assert_eq!(dispatch_groups(pso, [640, 1, 1], 0x20), Some(([10, 1, 1], [0, 0, 0])));
    // 100 threads: 2 groups, and the lanes past 100 to leave out
    assert_eq!(dispatch_groups(pso, [100, 1, 1], 0x20), Some(([2, 1, 1], [100, 0, 0])));
    // the wave32 bit (0x8000) changes nothing here
    assert_eq!(dispatch_groups(pso, [100, 1, 1], 0x8020), Some(([2, 1, 1], [100, 0, 0])));
    // a 2-D group shape
    let pso2 = 0x7300_0002usize;
    real::register_threads_for_test(pso2, [8, 8, 1]);
    assert_eq!(dispatch_groups(pso2, [20, 16, 3], 0x20), Some(([3, 2, 3], [20, 0, 0])));
    // group counts (Dispatch, DispatchX without the flag) are launched as they are
    assert_eq!(dispatch_groups(pso, [7, 2, 1], 0), Some(([7, 2, 1], [0, 0, 0])));
    assert_eq!(dispatch_groups(pso, [7, 2, 1], 0x8000), Some(([7, 2, 1], [0, 0, 0])));
    // no threads: no groups
    assert_eq!(dispatch_groups(pso, [0, 1, 1], 0x20), Some(([0, 1, 1], [0, 0, 0])));
    // thread dimensions on a pipeline whose group shape is not known: not launched
    assert_eq!(dispatch_groups(0x7300_00FF, [100, 1, 1], 0x20), None);
    assert_eq!(dispatch_groups(0x7300_00FF, [100, 1, 1], 0), Some(([100, 1, 1], [0, 0, 0])));

    // past the PC's 65 535 groups a dimension: folded (or clamped), never dispatched as asked
    let last = 65_535 * 64;
    let at_limit = dispatch_groups(pso, [last, 1, 1], 0x20).unwrap().0;
    let past_limit = dispatch_groups(pso, [last + 1, 1, 1], 0x20).unwrap().0;
    assert_eq!(fold_counts_within(at_limit[0], at_limit[1], at_limit[2], u32::MAX).1, at_limit);
    let (limit, folded) = fold_counts_within(past_limit[0], past_limit[1], past_limit[2], u32::MAX);
    assert_eq!(limit, 65_536);
    assert!(folded.iter().all(|&n| n <= 65_535), "{folded:?}");
    for k in 0..3 {
        let mut grid = [1; 3];
        grid[k] = 65_535;
        if k > 0 {
            assert_eq!(fold_counts_within(grid[0], grid[1], grid[2], u32::MAX), (0, grid), "axis {k} at the D3D12 limit");
        }
        grid[k] += 1;
        let (_, folded) = fold_counts_within(grid[0], grid[1], grid[2], u32::MAX);
        assert!(folded.iter().all(|&n| n <= 65_535), "axis {k} past the D3D12 limit: {folded:?}");
    }
}

#[test]
fn abi_preparation_snapshots_state_and_reserves_disjoint_regions() {
    let list = 0x7301_0001usize as *mut c_void;
    let u = crate::gpu::uma::Uma::with_windows(1, 8 << 20).expect("test UMA");
    let layout = Arc::new(Layout { size: 64, inline: 4, ..Default::default() });
    let args = (0..64u8).collect::<Vec<_>>();
    with(list, |state| {
        state.layout = Some(layout.clone());
        state.args = args.clone();
        state.allocator = 0x7301_1000;
    });

    let prepared = prepare_abi_state(list, &u, false, None).unwrap();
    assert!(Arc::ptr_eq(prepared.layout.as_ref().unwrap(), &layout));
    assert_eq!(prepared.args, args);
    assert_eq!(prepared.inline, 4);
    assert_eq!(prepared.allocator, 0x7301_1000);
    assert_eq!((prepared.table_at | prepared.io_at | prepared.res_at) & 255, 0);
    assert!(prepared.table_at + 60 <= prepared.io_at);
    assert!(prepared.io_at + crate::gpu::recomp::KERNEL_SGPRS * std::mem::size_of::<u32>() <= prepared.res_at);

    with(list, |state| {
        state.layout = None;
        state.args.clear();
        state.allocator = 0x7301_2000;
    });
    assert!(Arc::ptr_eq(prepared.layout.as_ref().unwrap(), &layout));
    assert_eq!(prepared.args, args);
    assert_eq!(prepared.allocator, 0x7301_1000);

    let state = take_state(list as usize).unwrap();
    assert_eq!(state.uma.len(), 1, "the three reservations should share one arena block");
    for block in state.uma {
        assert!(u.free(block));
    }
}

#[test]
fn dispatch_limits_are_explicit_and_graphics_ignores_them() {
    let slots = crate::gpu::recomp::IO_THREAD_LIMIT;
    let compute = prepared_abi_io(None, &[], 0x1234_0000, false, None, 0, [0; 2], [100, 17, 0], None, 0);
    assert_eq!([compute[slots[0]], compute[slots[1]], compute[slots[2]]], [100, 17, 0]);

    let ordinary = prepared_abi_io(None, &[], 0x1234_1000, false, None, 0, [0; 2], [0; 3], None, 0);
    assert_eq!([ordinary[slots[0]], ordinary[slots[1]], ordinary[slots[2]]], [0; 3]);

    let graphics = prepared_abi_io(None, &[], 0x1234_2000, true, None, 0, [0; 2], [9, 8, 7], None, 0);
    assert_eq!([graphics[slots[0]], graphics[slots[1]], graphics[slots[2]]], [0; 3]);
}

#[test]
fn command_signature_recreation_replaces_every_classification_bit() {
    assert_eq!(std::mem::size_of::<IndirectSignatureInfo>(), 8);
    let root_reuse = 0x7301_2800usize;
    note_indirect_signature(root_reuse, IndirectSignatureInfo::new(true, true, Some(12)));
    note_indirect_signature(root_reuse, IndirectSignatureInfo::default());
    assert_eq!(indirect_signature(root_reuse), IndirectSignatureInfo::default(),
        "a plain signature inherited root-changing or dispatch state");

    let dispatch_reuse = 0x7301_2810usize;
    note_indirect_signature(dispatch_reuse, IndirectSignatureInfo::new(true, false, Some(16)));
    let replacement = IndirectSignatureInfo::new(true, true, None);
    note_indirect_signature(dispatch_reuse, replacement);
    assert_eq!(indirect_signature(dispatch_reuse), replacement,
        "a non-dispatch-only replacement inherited the old stride");
}

#[test]
fn command_signature_snapshot_never_mixes_generations() {
    let sig = 0x7301_2820usize;
    let a = IndirectSignatureInfo::new(true, false, Some(12));
    let b = IndirectSignatureInfo::new(false, true, None);
    note_indirect_signature(sig, a);
    let writer = std::thread::spawn(move || {
        for n in 0..20_000 {
            note_indirect_signature(sig, if n & 1 == 0 { b } else { a });
        }
    });
    for _ in 0..20_000 {
        let seen = indirect_signature(sig);
        assert!(seen == a || seen == b, "mixed command-signature snapshot: {seen:?}");
    }
    writer.join().unwrap();
}

#[test]
fn deferred_indirect_owns_its_command_signature_snapshot() {
    let sig = 0x7301_2830usize;
    let original = IndirectSignatureInfo::new(true, false, Some(12));
    note_indirect_signature(sig, original);
    let deferred = list_x::Deferred::Indirect {
        sig: 1, max: 2, args: 3, args_off: 4, count_buf: 5, count_off: 6,
        signature: indirect_signature(sig),
    };
    note_indirect_signature(sig, IndirectSignatureInfo::new(false, true, None));

    let list_x::Deferred::Indirect { signature: retained, .. } = deferred else { unreachable!() };
    assert_eq!(retained, original,
        "deferred replay followed the classification now stored at a reused signature address");
}

#[test]
fn resolved_compute_metadata_does_not_follow_a_reused_native_address() {
    let exact = 0x7301_3000usize;
    let replacement = 0x7301_4000usize;
    real::register_compute_metadata_for_test(exact, 6, [4, 2, 1], (2, 0), 0x7301_5000);
    real::register_compute_metadata_for_test(replacement, 9, [8, 1, 1], (3, 1), 0x7301_6000);
    pso_async::submit_lazy(exact, true, Box::new(move || replacement), 0);
    assert_eq!(pso_async::resolve_wait(exact), replacement);

    assert_eq!(real::pso_threads(exact), Some([8, 1, 1]),
        "the title-address accessor should still resolve an active stand-in");
    assert_eq!(real::pso_threads_exact(exact), Some([4, 2, 1]));
    assert_eq!(real::pso_user_sgprs_exact(exact), Some(6));
    assert_eq!(real::pso_dispatch_remap_exact(exact), Some((2, 0)));
    assert_eq!(real::pso_root_signature_exact(exact), Some(0x7301_5000));
    assert_eq!(dispatch_groups(exact, [8, 4, 1], DISPATCH_THREAD_DIMENSIONS),
        Some(([2, 2, 1], [0; 3])),
        "an already-selected native generation was redirected through PENDING");

    assert_eq!(pso_async::released(exact), replacement);
    real::forget_pso_for_test(exact);
    real::forget_pso_for_test(replacement);
}

#[test]
fn async_compute_pso_success_and_failure_in_dispatch_and_execute_indirect() {
    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[14] = fake_dispatch as usize;
    orig_vt[25] = fake_set_pso as usize;
    orig_vt[29] = fake_set_compute_rs as usize;
    orig_vt[30] = fake_noop_ptr as usize; // SetGraphicsRootSignature
    orig_vt[41] = fake_set_compute_uav as usize;
    orig_vt[59] = fake_execute_indirect as usize;
    // (a draw signature with a PC pipeline needs the title's graphics root signature)
    let title_rs = 0x7200_0200usize;

    // Extended vtable layout expected by `real::orig_fn`: entry -1 holds `orig_vt` pointer,
    // and entries 0..64 hold the COM method pointers used via `ID3D12GraphicsCommandList`.
    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let fake = Box::new(FakeAdoptedList {
        // SAFETY: `ext_vt` has 65 elements so `.add(1)` points to slot 0 with `orig_vt` at `-1`.
        vt: unsafe { ext_vt.as_ptr().add(1) },
        refs: AtomicUsize::new(1),
        dispatch_calls: AtomicUsize::new(0),
        set_compute_rs_calls: AtomicUsize::new(0),
        set_compute_uav_calls: AtomicUsize::new(0),
        set_pso_calls: AtomicUsize::new(0),
        last_pso: AtomicUsize::new(0),
        execute_indirect_calls: AtomicUsize::new(0),
    });
    let list_ptr = &*fake as *const FakeAdoptedList as *mut c_void;

    // 1. Background compute build SUCCEEDS: real PSO R is registered in TRANSLATED_COMPUTE,
    // stand-in S is NOT. ExecuteIndirect resolves S -> R and treats it as translated.
    let standin_ok = 0x7200_0001usize;
    let pso_vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut real_ok_pso = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let real_ok = &mut real_ok_pso as *mut ResolutionPso as usize;
    let sig_root_changing = 0x7200_00F0usize;
    note_indirect_signature(sig_root_changing, IndirectSignatureInfo::new(false, true, None));

    pso_async::submit(
        standin_ok,
        true,
        Box::new(move || {
            real::register_translated_compute_for_test(real_ok);
            real_ok
        }),
    );
    assert_eq!(pso_async::resolve_wait(standin_ok), real_ok);
    assert!(!real::is_translated_compute(standin_ok));
    assert!(real::is_translated_compute(real_ok));

    reset(list_ptr, 0x7200_0100, standin_ok);
    unsafe {
        // With `sig_root_changing`, a translated compute PSO is caught by the root-changing
        // guard instead of falling through to `pc` (which happened when `R` wasn't registered).
        execute_indirect(list_ptr, sig_root_changing, 1, 0, 0, 0, 0);
    }
    assert_eq!(
        fake.execute_indirect_calls.load(Ordering::Relaxed),
        0,
        "ExecuteIndirect must recognize resolved async compute PSO R as translated"
    );

    // 2. Background compute build FAILS (returns 0): stand-in S_fail is NOT in
    // TRANSLATED_COMPUTE. Dispatch must skip cleanly without binding UCL's ABI RS/UAVs
    // onto S_fail, and ExecuteIndirect must not enter bind_abi either.
    let standin_fail = 0x7200_0003usize;
    pso_async::submit(standin_fail, true, Box::new(|| 0));
    assert_eq!(pso_async::resolve_wait(standin_fail), standin_fail);
    assert!(!real::is_translated_compute(standin_fail));

    reset(list_ptr, 0x7200_0100, standin_fail);
    unsafe { set_graphics_root_signature(list_ptr, title_rs as *mut c_void) };
    let before = counts_snapshot();
    unsafe {
        dispatch(list_ptr, 1, 1, 1);
    }
    let after = counts_snapshot();
    assert_eq!(after[DISPATCHES], before[DISPATCHES]);
    assert!(after[DISPATCHES_SKIPPED] > before[DISPATCHES_SKIPPED]);
    assert_eq!(fake.set_compute_rs_calls.load(Ordering::Relaxed), 0);
    assert_eq!(fake.set_compute_uav_calls.load(Ordering::Relaxed), 0);
    assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 0);
    assert_eq!(fake.dispatch_calls.load(Ordering::Relaxed), 0);

    unsafe {
        execute_indirect(list_ptr, sig_root_changing, 1, 0, 0, 0, 0);
    }
    assert_eq!(fake.set_compute_rs_calls.load(Ordering::Relaxed), 0);
    assert_eq!(fake.set_compute_uav_calls.load(Ordering::Relaxed), 0);
    assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        fake.execute_indirect_calls.load(Ordering::Relaxed),
        1,
        "failed async compute stand-in must not enter translated ExecuteIndirect path"
    );

    // 3. The same failed stand-in (made from a console shader) with a Dispatch signature:
    // nothing to run, as for Dispatch – the PC call would pair the stand-in with the list's
    // compute root signature (UCL's ABI one after a translated dispatch: debug layer 953)
    let sig_dispatch = 0x7200_00F8usize;
    real::register_console_compute_for_test(standin_fail);
    note_indirect_signature(sig_dispatch, IndirectSignatureInfo::new(true, false, None));
    let before = counts_snapshot();
    unsafe {
        execute_indirect(list_ptr, sig_dispatch, 1, 0, 0, 0, 0);
    }
    let after = counts_snapshot();
    assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 1, "a dispatch of an untranslated console compute pipeline must not reach the PC ExecuteIndirect");
    assert!(after[DISPATCHES_SKIPPED] > before[DISPATCHES_SKIPPED]);

    // 3b. The same with a shared stand-in (`pso_standin::shell`): the failed build resolves to the
    // driver pipeline, which was never registered – the title's object is
    let shell_fail = 0x7200_0005usize;
    let driver = 0x7200_0006usize;
    pso_async::submit(shell_fail, true, Box::new(|| 0));
    pso_async::shared(shell_fail, driver);
    assert_eq!(pso_async::resolve_wait(shell_fail), driver);
    real::register_console_compute_for_test(shell_fail);
    reset(list_ptr, 0x7200_0100, shell_fail);
    let before = counts_snapshot();
    unsafe {
        execute_indirect(list_ptr, sig_dispatch, 1, 0, 0, 0, 0);
    }
    let after = counts_snapshot();
    assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 1, "a failed shared stand-in's dispatch must not reach the PC ExecuteIndirect");
    assert!(after[DISPATCHES_SKIPPED] > before[DISPATCHES_SKIPPED]);
    let _ = pso_async::released(shell_fail);
    real::forget_pso_for_test(shell_fail);

    // 4. A native PC compute pipeline (not made from a console shader) with the same Dispatch
    // signature still goes to the PC call, as on main
    let native = 0x7200_0004usize;
    reset(list_ptr, 0x7200_0100, native);
    unsafe {
        execute_indirect(list_ptr, sig_dispatch, 1, 0, 0, 0, 0);
    }
    assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 2, "a native PC compute pipeline must still reach the PC ExecuteIndirect");

    // a signature made later at the same address without a Dispatch argument goes to the PC
    reset(list_ptr, 0x7200_0100, standin_fail);
    note_indirect_signature(sig_dispatch, IndirectSignatureInfo::default());
    unsafe {
        set_graphics_root_signature(list_ptr, title_rs as *mut c_void);
        execute_indirect(list_ptr, sig_dispatch, 1, 0, 0, 0, 0);
    }
    assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 3);

    forget(list_ptr);
    list_x::on_release(list_ptr as usize);
    let real_ok_owner = pso_async::released(standin_ok);
    let _ = pso_async::released(standin_fail);
    real::forget_pso_for_test(real_ok);
    real::forget_pso_for_test(standin_fail);
    assert_eq!(real_ok_owner, real_ok);
    assert_eq!(unsafe { resolution_release(real_ok_owner as *mut c_void) }, 0);
    assert!(!real::is_console_compute(standin_fail), "a released pipeline's address does not stay a console one");
}

/// A root view left unset after its root signature holds nothing, and a driver that reads it
/// ahead faults at GPU address 0. A chain's signature has the scratch view (6) and the slab's
/// constants (7) past the ABI's six views, and its whole form runs on the bind alone: the bind
/// sets them too – and only there, as the ABI signature has no such parameters.
#[test]
fn a_split_programs_bind_sets_every_root_parameter() {
    use crate::gpu::recomp::runner::skip_test;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        set: Mutex<Vec<(u32, u64)>>,
    }
    unsafe extern "system" fn set_rs(this: *mut c_void, _rs: *mut c_void) {
        (*(this as *const FakeList)).set.lock().unwrap().clear();
    }
    unsafe extern "system" fn set_constants(this: *mut c_void, slot: u32, n: u32, data: *const u32, at: u32) {
        assert_eq!((n, at), (8, 0));
        let sum = std::slice::from_raw_parts(data, 8).iter().map(|&v| v as u64).sum();
        (*(this as *const FakeList)).set.lock().unwrap().push((slot, sum));
    }
    unsafe extern "system" fn set_view(this: *mut c_void, slot: u32, va: u64) {
        (*(this as *const FakeList)).set.lock().unwrap().push((slot, va));
    }
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            return skip_test("no GPU");
        }
        let dev = dev.unwrap();
        let Some((first, rs)) = real::dispatch_chain::tests::chain_for_test(&dev, true) else {
            return skip_test("no DXC");
        };
        let key = first.as_raw() as usize;
        let mut vt = [0usize; 64];
        vt[29] = set_rs as usize;
        vt[35] = set_constants as usize;
        vt[41] = set_view as usize;
        let fake = Box::new(FakeList { vt: vt.as_ptr(), set: Mutex::new(Vec::new()) });
        let this = &*fake as *const FakeList as *mut c_void;
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&this).unwrap();
        let b = Bound { rs, views: [0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000], original: key, pso: first, io: 0x1000 };
        let abi: Vec<(u32, u64)> = (0..6).map(|k| (k, 0x1000 * (k as u64 + 1))).collect();
        set_abi_roots(list, &b, false);
        assert_eq!(*fake.set.lock().unwrap(), [abi.clone(), vec![(6, 0x1000), (7, 0)]].concat(), "a split program");
        real::forget_pso_for_test(key);
        set_abi_roots(list, &b, false);
        assert_eq!(*fake.set.lock().unwrap(), abi, "any other program has the ABI's six views alone");
    }
}

#[test]
fn zero_alloc_io_matches_legacy_console_list_helpers() {
    let layout = Layout {
        params: vec![
            Param::Table { at: 0 },
            Param::Descriptor { at: 4 },
            Param::Constants { at: 12, count: 6 },
        ],
        size: 36,
        inline: 28,
        inline_gfx: 20,
        heaps: [true, true],
        inline_ms: 24,
        remap_tables: None,
        uav_tables: None,
    };
    let args: Vec<u8> = (0..36u8).map(|b| b.wrapping_mul(7).wrapping_add(3)).collect();
    let table_at = 0x0004_1234_5600usize;
    let uma_base = 0x0004_0000_0000usize;
    let heaps = [0x6000_0000u32, 0x6381_0000u32];

    for user_sgprs in [None, Some(8), Some(14), Some(4)] {
        let got = prepared_abi_io(Some(&layout), &args, table_at, false, user_sgprs, uma_base, heaps, [11, 22, 33], None, 44);
        let mut expected = console_list::with_heaps(
            &layout,
            user_sgprs,
            console_list::user_data_for(&layout, user_sgprs, &args, table_at as u64),
            heaps,
        );
        expected.resize(crate::gpu::recomp::KERNEL_SGPRS, 0);
        expected[crate::gpu::recomp::IO_UMA_BASE_HI] = (uma_base >> 32) as u32;
        expected[crate::gpu::recomp::IO_GROUP_LIMIT] = 44;
        expected[crate::gpu::recomp::IO_THREAD_LIMIT[0]] = 11;
        expected[crate::gpu::recomp::IO_THREAD_LIMIT[1]] = 22;
        expected[crate::gpu::recomp::IO_THREAD_LIMIT[2]] = 33;
        assert_eq!(got.as_slice(), expected.as_slice(), "compute user_sgprs={user_sgprs:?}");
    }

    let got_gfx = prepared_abi_io(Some(&layout), &args, table_at, true, None, uma_base, heaps, [1, 2, 3], None, 0);
    let mut exp_gfx = console_list::with_heaps(&layout, None, console_list::user_data_gfx(&layout, &args, table_at as u64), heaps);
    exp_gfx.resize(crate::gpu::recomp::KERNEL_SGPRS, 0);
    exp_gfx[crate::gpu::recomp::IO_UMA_BASE_HI] = (uma_base >> 32) as u32;
    assert_eq!(got_gfx.as_slice(), exp_gfx.as_slice(), "graphics ABI io mismatch");

    for compute_pass in [true, false] {
        let got_tp = two_pass_io(Some(&layout), &args, table_at as u64, compute_pass, uma_base, heaps);
        let base_vec = if compute_pass {
            console_list::user_data_ms(&layout, &args, table_at as u64)
        } else {
            console_list::user_data_gfx(&layout, &args, table_at as u64)
        };
        let mut exp_tp = console_list::with_heaps(&layout, None, base_vec, heaps);
        exp_tp.resize(crate::gpu::recomp::KERNEL_SGPRS, 0);
        exp_tp[crate::gpu::recomp::IO_UMA_BASE_HI] = (uma_base as u64 >> 32) as u32;
        assert_eq!(got_tp.as_slice(), exp_tp.as_slice(), "two_pass compute_pass={compute_pass}");
    }
}

#[test]
fn cached_table_and_want_reuse_and_invalidation_invariants() {
    let list_box = Box::new(0u64);
    let list = &*list_box as *const u64 as *mut c_void;
    remove_state_for_test(list);
    let other_box = Box::new(0u64);
    let other = &*other_box as *const u64 as *mut c_void;
    remove_state_for_test(other);

    let u = crate::gpu::uma::Uma::with_windows(1, 8 << 20).expect("test UMA");
    // Param 0: 4 inline constants (0..16), Param 1: spilled descriptor (16..24), Param 2: spilled constants (24..40).
    let layout = Arc::new(Layout {
        params: vec![
            Param::Constants { at: 0, count: 4 },
            Param::Descriptor { at: 16 },
            Param::Constants { at: 24, count: 4 },
        ],
        size: 40,
        inline: 16,
        inline_gfx: 16,
        heaps: [false; 2],
        inline_ms: 16,
        remap_tables: None,
        uav_tables: None,
    });

    let span = (0x8_0000_0000u64, 0x1_0000_0000u64);
    let view_va = 0x8_0001_0000u64;
    let view_va2 = 0x8_0002_0000u64;

    with(list, |s| {
        s.layout_gfx = Some(layout.clone());
        s.args_gfx = vec![0u8; 40];
        s.put_arg_bytes(true, 1, 0, &view_va.to_le_bytes());

        // First two-pass stage writes table and caches it.
        let io1 = unsafe { write_two_pass_stage_locked(s, &u, false, 0) }.unwrap();
        let t1 = s.cached_table_gfx.expect("table cached after first stage").table_at;
        let mut views = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut views);
        assert_eq!(views.as_slice(), &[view_va]);

        // Unchanged args reuse exact same table_at and skip duplicate want_root_views collection.
        let io2 = unsafe { write_two_pass_stage_locked(s, &u, false, 0) }.unwrap();
        assert_ne!(io1, io2, "io block is still freshly allocated per stage");
        assert_eq!(s.cached_table_gfx.unwrap().table_at, t1, "unchanged args must reuse cached table_at");
        let mut views2 = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut views2);
        assert!(views2.as_slice().is_empty(), "unchanged want cache must skip redundant collection");

        // Writing identical bytes to spilled descriptor keeps both caches valid.
        s.put_arg_bytes(true, 1, 0, &view_va.to_le_bytes());
        assert_eq!(s.cached_table_gfx.unwrap().table_at, t1);
        assert!(s.cached_want_gfx.is_some());

        // Changing inline-only constant (bytes 0..4 <= inline 16) preserves BOTH cached_table_gfx and cached_want_gfx.
        s.put_arg_words(true, 0, 0, &[0xDEAD_BEEF]);
        assert_eq!(s.cached_table_gfx.unwrap().table_at, t1);
        assert!(s.cached_want_gfx.is_some());

        // Changing spilled non-descriptor constant (bytes 24..28 > inline 16) invalidates cached_table_gfx only.
        s.put_arg_words(true, 2, 0, &[0x1234_5678]);
        assert!(s.cached_table_gfx.is_none(), "spilled write must invalidate cached_table_gfx");
        assert!(s.cached_want_gfx.is_some(), "non-descriptor write must preserve cached_want_gfx");
        let _ = unsafe { write_two_pass_stage_locked(s, &u, false, 0) }.unwrap();
        let t2 = s.cached_table_gfx.unwrap().table_at;
        assert_ne!(t2, t1, "re-allocated table after spilled update");

        // Changing descriptor to another 64 KiB tile invalidates cached_want_gfx (and cached_table_gfx since it is spilled).
        s.put_arg_bytes(true, 1, 0, &view_va2.to_le_bytes());
        assert!(s.cached_want_gfx.is_none(), "descriptor write to new tile must invalidate cached_want_gfx");
        assert!(s.cached_table_gfx.is_none(), "spilled descriptor write must invalidate cached_table_gfx");
        let mut views3 = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut views3);
        assert_eq!(views3.as_slice(), &[view_va2]);

        // Crossing from aligned tile (t, t) to unaligned (t, t + 1) invalidates cached_want_gfx so the new tail tile is asked.
        let view_va2_off1 = view_va2 + 0x100;
        s.put_arg_bytes(true, 1, 0, &view_va2_off1.to_le_bytes());
        assert!(s.cached_want_gfx.is_none(), "tile-boundary expansion must invalidate cached_want_gfx");
        let mut views4 = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut views4);
        assert_eq!(views4.as_slice(), &[view_va2_off1]);

        // Updating root descriptor within the exact same 64 KiB tile span preserves cached_want_gfx while invalidating spilled table.
        let view_va2_off2 = view_va2 + 0x400;
        s.put_arg_bytes(true, 1, 0, &view_va2_off2.to_le_bytes());
        assert!(s.cached_want_gfx.is_some(), "same-tile root descriptor update must preserve cached_want_gfx");
        assert!(s.cached_table_gfx.is_none(), "spilled descriptor write must still invalidate cached_table_gfx");
        let mut views5 = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut views5);
        assert!(views5.as_slice().is_empty(), "preserved cached_want_gfx must skip redundant MeshStage view collection");

        // Switching to Path::RootView runs collection once for RootView while preserving MeshStage cache;
        // alternating back to MeshStage and RootView at unchanged generation skips redundant collection.
        let mut views_path = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::RootView, &mut views_path);
        assert_eq!(views_path.as_slice(), &[view_va2_off2]);
        let mut views_mesh_again = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut views_mesh_again);
        assert!(views_mesh_again.as_slice().is_empty(), "RootView pass must NOT evict cached MeshStage");
        let mut views_root_again = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::RootView, &mut views_root_again);
        assert!(views_root_again.as_slice().is_empty(), "MeshStage pass must NOT evict cached RootView");

        // Bumping generation invalidates both paths independently.
        let mut views_gen = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (2, 0), super::super::super::gpu_view_demand::Path::RootView, &mut views_gen);
        assert_eq!(views_gen.as_slice(), &[view_va2_off2]);
        let mut views_gen_mesh = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (2, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut views_gen_mesh);
        assert_eq!(views_gen_mesh.as_slice(), &[view_va2_off2]);

        // Populate table cache again before testing lifecycle invalidations.
        let _ = unsafe { write_two_pass_stage_locked(s, &u, false, 0) }.unwrap();
        assert!(s.cached_table_gfx.is_some() && s.cached_want_gfx.is_some());
    });

    // `invalidate_root_caches_if_present` (called on Close) clears caches.
    invalidate_root_caches_if_present(list);
    with(list, |s| {
        assert!(s.cached_table_gfx.is_none() && s.cached_want_gfx.is_none());
        let _ = unsafe { write_two_pass_stage_locked(s, &u, false, 0) }.unwrap();
        assert!(s.cached_table_gfx.is_some());
    });

    // `pass_arena` invalidates both source and destination caches.
    pass_arena(list, other);
    with(list, |s| assert!(s.cached_table_gfx.is_none()));
    with(other, |s| assert!(s.cached_table_gfx.is_none()));

    // Clean up UMA blocks allocated from test UMA.
    for key in [list as usize, other as usize] {
        if let Some(state) = take_state(key) {
            for block in state.uma {
                assert!(u.free(block));
            }
        }
    }
}

#[test]
fn gfx_want_cache_per_slot_dirty_mask_rechecks_only_changed_slots() {
    let list = 0x7E57_9042usize as *mut c_void;
    reset(list, 0x7E57_9041, 0);

    // 4 root descriptors at params 1, 2, 3, 5 (with inline constants at 0 and 4).
    let layout = Arc::new(Layout {
        params: vec![
            Param::Constants { at: 0, count: 4 },
            Param::Descriptor { at: 16 },
            Param::Descriptor { at: 24 },
            Param::Descriptor { at: 32 },
            Param::Constants { at: 40, count: 2 },
            Param::Descriptor { at: 48 },
        ],
        size: 56,
        inline: 16,
        inline_gfx: 16,
        heaps: [false; 2],
        inline_ms: 16,
        remap_tables: None,
        uav_tables: None,
    });

    let span = (0x8_0000_0000u64, 0x1_0000_0000u64);
    let va1 = 0x8_0001_0000u64;
    let va2 = 0x8_0002_0000u64;
    let va3 = 0x8_0003_0000u64;
    let va5 = 0x8_0005_0000u64;
    let outside_va = 0x1_0000_0000u64;

    with(list, |s| {
        s.layout_gfx = Some(layout.clone());
        s.args_gfx = vec![0u8; 56];
        s.put_arg_bytes(true, 1, 0, &va1.to_le_bytes());
        s.put_arg_bytes(true, 2, 0, &va2.to_le_bytes());
        s.put_arg_bytes(true, 3, 0, &va3.to_le_bytes());
        s.put_arg_bytes(true, 5, 0, &va5.to_le_bytes());

        // 1. Initial MeshStage & RootView collections perform a full scan of all 4 slots.
        let mut init_ms = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut init_ms);
        assert_eq!(init_ms.as_slice(), &[va1, va2, va3, va5]);

        let mut init_rv = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::RootView, &mut init_rv);
        assert_eq!(init_rv.as_slice(), &[va1, va2, va3, va5]);

        // 2. Single-slot tile-span change (slot 2 moves to a new 64 KiB tile):
        //    MeshStage re-emits ONLY slot 2 (not slots 1, 3, 5), and RootView independently
        //    still sees slot 2 dirty and re-emits ONLY slot 2!
        let va2_new = 0x8_0020_0000u64;
        s.put_arg_bytes(true, 2, 0, &va2_new.to_le_bytes());

        let mut single_ms = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut single_ms);
        assert_eq!(single_ms.as_slice(), &[va2_new], "single-slot change must re-check only dirty slot 2");

        let mut repeat_ms = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut repeat_ms);
        assert!(repeat_ms.as_slice().is_empty(), "clean MeshStage after single-slot flush must emit nothing");

        let mut single_rv = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::RootView, &mut single_rv);
        assert_eq!(single_rv.as_slice(), &[va2_new], "RootView must independently flush only dirty slot 2");

        // 3. Multiple-slot tile-span update (slots 1 and 5 change, slot 3 stays within same tile):
        //    only slots 1 and 5 are re-emitted (in param order, skipping unchanged slots 2 and 3).
        let va1_new = 0x8_0010_0000u64;
        let va3_same_tile = va3; // identical -> no-op
        let va5_new = 0x8_0050_0000u64;
        s.put_arg_bytes(true, 5, 0, &va5_new.to_le_bytes());
        s.put_arg_bytes(true, 1, 0, &va1_new.to_le_bytes());
        s.put_arg_bytes(true, 3, 0, &va3_same_tile.to_le_bytes());

        let mut multi_ms = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut multi_ms);
        assert_eq!(multi_ms.as_slice(), &[va1_new, va5_new], "multi-slot update must emit only dirty slots 1 and 5");

        // 4. Moving slot 3 outside view span and back in: outside emits nothing; back in emits slot 3 only.
        s.put_arg_bytes(true, 3, 0, &outside_va.to_le_bytes());
        let mut out_ms = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut out_ms);
        assert!(out_ms.as_slice().is_empty(), "dirty slot moved outside span must emit nothing");
        let va3_back = 0x8_0033_0000u64;
        s.put_arg_bytes(true, 3, 0, &va3_back.to_le_bytes());
        let mut back_ms = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (1, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut back_ms);
        assert_eq!(back_ms.as_slice(), &[va3_back], "slot moved back into span must be emitted");

        // 5. Generation bump (`vw_gen = (2, 0)`) performs a full refresh of all 4 slots even when clean.
        let mut gen_ms = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (2, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut gen_ms);
        assert_eq!(gen_ms.as_slice(), &[va1_new, va2_new, va3_back, va5_new], "generation bump must refresh all slots");

        // 6. Full invalidation (`invalidate_gfx_caches`) performs a full refresh even at same generation.
        s.invalidate_gfx_caches();
        let mut inv_ms = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (2, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut inv_ms);
        assert_eq!(inv_ms.as_slice(), &[va1_new, va2_new, va3_back, va5_new], "invalidation must refresh all slots");

        // 7. Parameter index >= 64 fails closed to full scan (`full_dirty = true`).
        s.cached_want_gfx.mark_slot_dirty(64);
        let mut hi_ms = SmallU64::<16>::new();
        collect_want_views_locked(s, true, span, (2, 0), super::super::super::gpu_view_demand::Path::MeshStage, &mut hi_ms);
        assert_eq!(hi_ms.as_slice(), &[va1_new, va2_new, va3_back, va5_new], "param >= 64 must fail closed to full scan");
    });

    let _ = take_state(list as usize);
}

#[test]
fn set_abi_roots_caches_rs_and_uma_windows_and_invalidates_cleanly() {
    #[derive(Debug, PartialEq, Eq)]
    enum RootCall {
        ComputeRs(usize),
        GraphicsRs(usize),
        ComputeUav(u32, u64),
        GraphicsUav(u32, u64),
    }

    #[repr(C)]
    struct FakeRootList {
        vt: *const usize,
        calls: Mutex<Vec<RootCall>>,
    }
    #[repr(C)]
    struct FakeCom {
        vt: *const usize,
    }
    unsafe extern "system" fn noop_addref(_: *mut c_void) -> u32 { 2 }
    unsafe extern "system" fn noop_release(_: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn set_cs_rs(this: *mut c_void, rs: *mut c_void) {
        (*(this as *const FakeRootList)).calls.lock().unwrap().push(RootCall::ComputeRs(rs as usize));
    }
    unsafe extern "system" fn set_gfx_rs(this: *mut c_void, rs: *mut c_void) {
        (*(this as *const FakeRootList)).calls.lock().unwrap().push(RootCall::GraphicsRs(rs as usize));
    }
    unsafe extern "system" fn set_cs_uav(this: *mut c_void, slot: u32, va: u64) {
        (*(this as *const FakeRootList)).calls.lock().unwrap().push(RootCall::ComputeUav(slot, va));
    }
    unsafe extern "system" fn set_gfx_uav(this: *mut c_void, slot: u32, va: u64) {
        (*(this as *const FakeRootList)).calls.lock().unwrap().push(RootCall::GraphicsUav(slot, va));
    }

    // Pure plan_and_update checks.
    let mut cache = CachedPcRootState::default();
    assert_eq!(AbiRootBindPlan::plan_and_update(&mut cache, 0x100, [10, 20, 30, 40]), AbiRootBindPlan::FULL);
    assert_eq!(
        AbiRootBindPlan::plan_and_update(&mut cache, 0x100, [10, 20, 30, 40]),
        AbiRootBindPlan { bind_rs: false, window_mask: 0 }
    );
    assert_eq!(
        AbiRootBindPlan::plan_and_update(&mut cache, 0x100, [10, 25, 30, 45]),
        AbiRootBindPlan { bind_rs: false, window_mask: 0b1010 }
    );
    assert_eq!(AbiRootBindPlan::plan_and_update(&mut cache, 0x200, [10, 25, 30, 45]), AbiRootBindPlan::FULL);
    cache = CachedPcRootState::default();
    assert_eq!(AbiRootBindPlan::plan_and_update(&mut cache, 0x200, [10, 25, 30, 45]), AbiRootBindPlan::FULL);

    // End-to-end set_abi_roots on a tracked FakeList verifying RS+UMA caching & all invalidations.
    let mut com_vt = [0usize; 8];
    com_vt[1] = noop_addref as usize;
    com_vt[2] = noop_release as usize;
    let fake_rs_a = Box::new(FakeCom { vt: com_vt.as_ptr() });
    let fake_rs_b = Box::new(FakeCom { vt: com_vt.as_ptr() });
    let fake_pso = Box::new(FakeCom { vt: com_vt.as_ptr() });

    let mut vt = [0usize; 64];
    vt[1] = noop_addref as usize;
    vt[2] = noop_release as usize;
    vt[29] = set_cs_rs as usize;
    vt[30] = set_gfx_rs as usize;
    vt[41] = set_cs_uav as usize;
    vt[42] = set_gfx_uav as usize;

    let fake = Box::new(FakeRootList { vt: vt.as_ptr(), calls: Mutex::new(Vec::new()) });
    let this = &*fake as *const FakeRootList as *mut c_void;
    let take_calls = || std::mem::take(&mut *fake.calls.lock().unwrap());

    unsafe {
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&this).unwrap();
        let rs_a_raw = &*fake_rs_a as *const FakeCom as *mut c_void;
        let rs_b_raw = &*fake_rs_b as *const FakeCom as *mut c_void;
        let pso_raw = &*fake_pso as *const FakeCom as *mut c_void;
        let make_bound = |rs_raw: *mut c_void, io: u64, wins: [u64; 4]| Bound {
            rs: ID3D12RootSignature::from_raw(rs_raw),
            views: [io, 0x2000, wins[0], wins[1], wins[2], wins[3]],
            original: 0x9999,
            pso: ID3D12PipelineState::from_raw(pso_raw),
            io,
        };

        reset(this, 0xA000, 0);
        let w1 = [0x3000, 0x4000, 0x5000, 0x6000];
        let b1 = make_bound(rs_a_raw, 0x1000, w1);

        // 1. First compute bind emits RS + all 6 UAVs.
        set_abi_roots(list, &b1, false);
        assert_eq!(
            take_calls(),
            vec![
                RootCall::ComputeRs(rs_a_raw as usize),
                RootCall::ComputeUav(0, 0x1000),
                RootCall::ComputeUav(1, 0x2000),
                RootCall::ComputeUav(2, 0x3000),
                RootCall::ComputeUav(3, 0x4000),
                RootCall::ComputeUav(4, 0x5000),
                RootCall::ComputeUav(5, 0x6000),
            ]
        );

        // 2. Second compute bind with same RS & UMA windows skips RS + views[2..6] (saves 5 COM calls).
        let b2 = make_bound(rs_a_raw, 0x1100, w1);
        set_abi_roots(list, &b2, false);
        assert_eq!(
            take_calls(),
            vec![RootCall::ComputeUav(0, 0x1100), RootCall::ComputeUav(1, 0x2000)]
        );

        // 3. Graphics bind is tracked independently from compute bind.
        set_abi_roots(list, &b2, true);
        assert_eq!(
            take_calls(),
            vec![
                RootCall::GraphicsRs(rs_a_raw as usize),
                RootCall::GraphicsUav(0, 0x1100),
                RootCall::GraphicsUav(1, 0x2000),
                RootCall::GraphicsUav(2, 0x3000),
                RootCall::GraphicsUav(3, 0x4000),
                RootCall::GraphicsUav(4, 0x5000),
                RootCall::GraphicsUav(5, 0x6000),
            ]
        );
        set_abi_roots(list, &b2, true);
        assert_eq!(
            take_calls(),
            vec![RootCall::GraphicsUav(0, 0x1100), RootCall::GraphicsUav(1, 0x2000)]
        );

        // 4. Changing only window slot 3 (index 1 in windows) skips RS and rebinds only slot 3.
        let b_win = make_bound(rs_a_raw, 0x1200, [0x3000, 0x4444, 0x5000, 0x6000]);
        set_abi_roots(list, &b_win, false);
        assert_eq!(
            take_calls(),
            vec![
                RootCall::ComputeUav(0, 0x1200),
                RootCall::ComputeUav(1, 0x2000),
                RootCall::ComputeUav(3, 0x4444),
            ]
        );

        // 5. Switching PC root signature forces full RS + 6-view rebind on that pipeline only.
        let b_other_rs = make_bound(rs_b_raw, 0x1300, w1);
        set_abi_roots(list, &b_other_rs, false);
        assert_eq!(take_calls().len(), 7);
        // Graphics cache is still hot for rs_a!
        set_abi_roots(list, &b2, true);
        assert_eq!(take_calls().len(), 2);

        // 6. Reset invalidates both compute and graphics PC root caches.
        reset(this, 0xA000, 0);
        set_abi_roots(list, &b2, false);
        assert_eq!(take_calls().len(), 7);
        set_abi_roots(list, &b2, true);
        assert_eq!(take_calls().len(), 7);

        // 7. ClearState invalidates both compute and graphics PC root caches.
        clear_state(this, 0);
        set_abi_roots(list, &b2, false);
        assert_eq!(take_calls().len(), 7);
        set_abi_roots(list, &b2, true);
        assert_eq!(take_calls().len(), 7);

        // 8. Non-ABI root signature / helper pass invalidation via invalidate_pc_root_cache.
        invalidate_pc_root_cache(this, false);
        set_abi_roots(list, &b2, false);
        assert_eq!(take_calls().len(), 7, "compute cache must be invalidated");
        set_abi_roots(list, &b2, true);
        assert_eq!(take_calls().len(), 2, "graphics cache must stay hot");

        invalidate_pc_root_cache_both(this);
        set_abi_roots(list, &b2, true);
        assert_eq!(take_calls().len(), 7, "both caches invalidated");

        // 9. Prevent fake COM pointers from calling Drop on real Release semantics (noop_release is safe).
        drop(b1);
        drop(b2);
        drop(b_win);
        drop(b_other_rs);
        remove_state_for_test(this);
    }
}

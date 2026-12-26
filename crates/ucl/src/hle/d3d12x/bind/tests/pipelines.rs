use super::*;

#[test]
fn out_of_bounds_root_constants_do_not_clobber_adjacent_parameter() {
    // Param 0: Constants(count=2) -> bytes 0..8; Param 1: Descriptor (CBV=2) -> bytes 8..16.
    let words: [u32; 18] = [
        2, 2, 24, 0, 0, 0,
        1, 0, 48, // param 0: Constants
        2, 0, 60, // param 1: CBV Descriptor
        0, 0, 2,  // param 0 payload: reg=0, space=0, count=2
        0, 0, 0,  // param 1 payload
    ];
    let blob: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let list = 0x7100_00F1usize as *mut c_void;
    let rs = 0x7100_00F2usize;
    console_list::note_root_signature(rs, &blob);
    unsafe {
        set_compute_root_signature(list, rs as *mut c_void);
        set_compute_root_descriptor(list, 1, 0x1122_3344_5566_7788);
        // Offset 2 is past count=2: must not overwrite param 1 at bytes 8..12.
        set_compute_root_constant(list, 0, 0xDEAD_BEEF, 2);
        // Multi-constant write starting at offset 1 with 3 dwords: only offset 1 fits.
        let vals = [0xAAAA_BBBBu32, 0xCCCC_DDDDu32, 0xEEEE_FFFFu32];
        set_compute_root_constants(list, 0, vals.len() as u32, vals.as_ptr(), 1);
        // Overflowing offset must not panic.
        set_compute_root_constant(list, 0, 0x9999_9999, u32::MAX);
    }
    let (_, _, args, _, _) = reset_state_for_test(list);
    remove_state_for_test(list);
    assert_eq!(&args[0..4], &0u32.to_le_bytes());
    assert_eq!(&args[4..8], &0xAAAA_BBBBu32.to_le_bytes());
    assert_eq!(
        &args[8..16],
        &0x1122_3344_5566_7788u64.to_le_bytes(),
        "out-of-bounds root constant overwrote adjacent root descriptor"
    );
}

#[test]
fn reset_and_clear_state_track_initial_pso_and_clear_root_args() {
    let list = 0x7100_0001usize as *mut c_void;
    let rs_compute = 0x7100_0010usize;
    let rs_gfx = 0x7100_0020usize;
    let alloc1 = 0x7100_0100usize;
    let alloc2 = 0x7100_0200usize;
    let pso_init = 0x7100_1000usize;
    let pso_mid = 0x7100_2000usize;
    let pso_cleared = 0x7100_3000usize;
    let pso_reset = 0x7100_4000usize;

    let blob = test_rts0_blob();
    console_list::note_root_signature(rs_compute, &blob);
    console_list::note_root_signature(rs_gfx, &blob);

    // Initial CreateCommandList / reset seeds PSO and allocator with clean root state.
    reset(list, alloc1, pso_init);
    with(list, |s| {
        assert_eq!(s.pso, pso_init);
        assert_eq!(s.allocator, alloc1);
        assert!(s.layout.is_none() && s.args.is_empty());
        assert!(s.layout_gfx.is_none() && s.args_gfx.is_empty());
    });

    // Populate compute + graphics root signatures, constants, and a different PSO.
    unsafe {
        set_compute_root_signature(list, rs_compute as *mut c_void);
        set_compute_root_constant(list, 0, 0xDEAD_BEEF, 0);
        set_graphics_root_signature(list, rs_gfx as *mut c_void);
        set_graphics_root_constant(list, 0, 0xCAFE_BABE, 0);
    }
    with(list, |s| {
        s.pso = pso_mid;
        assert!(s.layout.is_some() && !s.args.is_empty());
        assert!(s.layout_gfx.is_some() && !s.args_gfx.is_empty());
    });

    // ClearState(pso_cleared) updates PSO and clears root signatures/args while keeping allocator.
    clear_state(list, pso_cleared);
    with(list, |s| {
        assert_eq!(s.pso, pso_cleared);
        assert_eq!(s.allocator, alloc1);
        assert!(s.layout.is_none() && s.args.is_empty());
        assert!(s.layout_gfx.is_none() && s.args_gfx.is_empty());
    });

    // ClearState(null) clears PSO to 0.
    clear_state(list, 0);
    assert_eq!(tracked_pso(list), 0);

    // Re-populate root args, then Reset(alloc2, pso_reset) switches allocator/PSO and clears root args.
    unsafe {
        set_compute_root_signature(list, rs_compute as *mut c_void);
        set_compute_root_constant(list, 0, 0x1234_5678, 0);
        set_graphics_root_signature(list, rs_gfx as *mut c_void);
        set_graphics_root_constant(list, 0, 0x8765_4321, 0);
    }
    reset(list, alloc2, pso_reset);
    with(list, |s| {
        assert_eq!(s.pso, pso_reset);
        assert_eq!(s.allocator, alloc2);
        assert!(s.layout.is_none() && s.args.is_empty());
        assert!(s.layout_gfx.is_none() && s.args_gfx.is_empty());
    });

    // Reset with null initial PSO clears stale PSO back to 0.
    reset(list, alloc2, 0);
    assert_eq!(tracked_pso(list), 0);

    forget(list);
}

fn probed_resolution(
    list: usize,
    original: usize,
    entry: std::sync::Weak<BindEntry>,
    dropped: Arc<AtomicBool>,
)
    -> pso_async::PipelineResolution {
    pso_async::pipeline_resolution_for_test(original, move || {
        assert!(state_locks_available_for_test(list), "pipeline resolution dropped under bind-state locks");
        let entry = entry.upgrade().expect("old bind entry disappeared before its resolution");
        assert!(entry.state.try_lock().is_ok(), "pipeline resolution dropped under its old entry lock");
        dropped.store(true, Ordering::Release);
    })
}

#[test]
fn pipeline_changes_retain_the_pending_they_classified() {
    let list = 0x7100_4800usize as *mut c_void;
    let psos = [0x7100_4810usize, 0x7100_4820, 0x7100_4830];
    for pso in psos {
        pso_async::submit_lazy(pso, false, Box::new(|| {
            panic!("bind-time classification ran pipeline work")
        }), 0);
    }
    let identity = |pso| with(list, |s| {
        assert_eq!(s.pso, pso);
        s.resolution.as_ref().expect("registered pipeline was not classified").identity_for_test()
    });

    set_tracked_pipeline_state(list, psos[0]);
    assert_eq!(identity(psos[0]), pso_async::pending_identity_for_test(psos[0]).unwrap());
    clear_state(list, psos[1]);
    assert_eq!(identity(psos[1]), pso_async::pending_identity_for_test(psos[1]).unwrap());
    reset(list, 0, psos[2]);
    assert_eq!(identity(psos[2]), pso_async::pending_identity_for_test(psos[2]).unwrap());

    set_tracked_pipeline_state(list, 0x7100_4840);
    with(list, |s| assert!(s.resolution.is_none(), "unregistered pipeline got a decision"));
    clear_state(list, 0);
    with(list, |s| assert!(s.resolution.is_none(), "null pipeline got a decision"));

    forget(list);
    for pso in psos {
        assert_eq!(pso_async::released(pso), 0);
    }
}

#[test]
fn pipeline_bind_retains_pending_across_real_address_reuse() {
    let old_list = 0x7100_4850usize as *mut c_void;
    let new_list = 0x7100_4860usize as *mut c_void;
    let pso = 0x7100_4870usize;
    pso_async::submit_lazy(pso, false, Box::new(|| {
        panic!("old retained pipeline work ran")
    }), 0);
    set_tracked_pipeline_state(old_list, pso);
    let old_identity = with(old_list, |s| {
        s.resolution.as_ref().unwrap().identity_for_test()
    });
    assert_eq!(Some(old_identity), pso_async::pending_identity_for_test(pso));

    assert_eq!(pso_async::released(pso), 0);
    assert!(pso_async::pending_identity_for_test(pso).is_none());
    pso_async::submit_lazy(pso, false, Box::new(|| {
        panic!("replacement pipeline work ran")
    }), 0);
    let replacement_identity = pso_async::pending_identity_for_test(pso).unwrap();
    assert_ne!(replacement_identity.1, old_identity.1);
    set_tracked_pipeline_state(new_list, pso);

    assert_eq!(with(old_list, |s| s.resolution.as_ref().unwrap().identity_for_test()), old_identity);
    assert_eq!(with(new_list, |s| s.resolution.as_ref().unwrap().identity_for_test()), replacement_identity);
    forget(old_list);
    forget(new_list);
    assert_eq!(pso_async::released(pso), 0);
}

#[test]
fn graphics_resolution_uses_retained_identity_and_records_its_pin() {
    let vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut old = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let old_raw = &mut old as *mut ResolutionPso as usize;
    let replacement_raw = &mut replacement as *mut ResolutionPso as usize;
    let standin = 0x7100_4880usize;
    let list = 0x7100_4890usize;
    pso_async::submit_lazy(standin, false, Box::new(move || old_raw), 0);
    assert_eq!(pso_async::resolve_wait(standin), old_raw);
    let retained = pso_async::begin_pipeline_resolution(standin).unwrap();
    assert_eq!(pso_async::released(standin), old_raw);
    pso_async::submit_lazy(standin, false, Box::new(move || replacement_raw), 0);

    assert_eq!(resolve_pipeline(list, standin, Some(retained)), Some(old_raw));
    assert_eq!(list_x::native_generation_count_for_test(list), 1);
    assert_eq!(replacement.refs.load(Ordering::Relaxed), 1, "the reused registry address must not be resolved");

    list_x::clear_segment_state(list);
    assert_eq!(pso_async::released(standin), 0);
    assert_eq!(unsafe { resolution_release(old_raw as *mut c_void) }, 0);
    assert_eq!(unsafe { resolution_release(replacement_raw as *mut c_void) }, 0);
}

#[test]
fn graphics_entrypoints_pass_the_retained_raw_to_the_abi() {
    let _stop_abi = STOP_ABI_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[25] = fake_set_pso as usize;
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
    let vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut old = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut selected_alias = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let old_raw = &mut old as *mut ResolutionPso as usize;
    let replacement_raw = &mut replacement as *mut ResolutionPso as usize;
    let selected_alias_raw = &mut selected_alias as *mut ResolutionPso as usize;
    let standin = 0x7100_4898usize;
    pso_async::submit_lazy(standin, false, Box::new(move || old_raw), 0);
    assert_eq!(pso_async::resolve_wait(standin), old_raw);
    real::register_translated_graphics_for_test(old_raw);
    unsafe { list_x::on_create(list, 0, standin, D3D12_COMMAND_LIST_TYPE_DIRECT) };
    set_tracked_pipeline_state(list, standin);
    assert_eq!(pso_async::released(standin), old_raw);
    pso_async::submit_lazy(standin, false, Box::new(move || replacement_raw), 0);
    let alias_calls = Arc::new(AtomicUsize::new(0));
    let selected_calls = alias_calls.clone();
    pso_async::submit_lazy(old_raw, false, Box::new(move || {
        selected_calls.fetch_add(1, Ordering::Relaxed);
        selected_alias_raw
    }), 0);
    STOP_ABI_AFTER_BIND_LIST.store(list as usize, Ordering::Release);

    LAST_ABI_PSO.store(0, Ordering::Release);
    assert!(unsafe { graphics_bound(list) }.is_none());
    assert_eq!(LAST_ABI_PSO.load(Ordering::Acquire), old_raw);
    LAST_ABI_PSO.store(0, Ordering::Release);
    assert!(unsafe { prepare_indexed_draw(list, 3, 1, 0, 0) }.is_none());
    assert_eq!(LAST_ABI_PSO.load(Ordering::Acquire), old_raw,
        "indexed draw must reuse the retained generation, not the title or replacement address");
    assert_eq!(fake.last_pso.load(Ordering::Acquire), old_raw);
    assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 2);
    assert_eq!(alias_calls.load(Ordering::Relaxed), 0, "graphics ABI bind ran selected raw's alias build");
    assert_eq!(list_x::bound_pipeline_for_test(list as usize), standin,
        "graphics ABI bind replaced title-visible pipeline state");

    STOP_ABI_AFTER_BIND_LIST.store(0, Ordering::Release);
    forget(list);
    list_x::clear_segment_state(list as usize);
    list_x::on_release(list as usize);
    assert_eq!(pso_async::released(standin), 0);
    assert_eq!(pso_async::released(old_raw), 0);
    real::forget_pso_for_test(old_raw);
    assert_eq!(unsafe { resolution_release(old_raw as *mut c_void) }, 0);
    assert_eq!(unsafe { resolution_release(replacement_raw as *mut c_void) }, 0);
    assert_eq!(unsafe { resolution_release(selected_alias_raw as *mut c_void) }, 0);
}

#[test]
fn dispatch_entrypoint_uses_the_retained_generation_after_address_reuse() {
    let _stop_abi = STOP_ABI_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let list_object = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let list = &list_object as *const ResolutionPso as *mut c_void;
    let mut original = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let original_raw = &mut original as *mut ResolutionPso as usize;
    let replacement_raw = &mut replacement as *mut ResolutionPso as usize;
    let standin = 0x7100_489Cusize;

    pso_async::submit_lazy(standin, true, Box::new(move || original_raw), 0);
    assert_eq!(pso_async::resolve_wait(standin), original_raw);
    real::register_translated_compute_for_test(original_raw);
    set_tracked_pipeline_state(list, standin);
    let original_owner = pso_async::released(standin);
    assert_eq!(original_owner, original_raw);

    let replacement_calls = Arc::new(AtomicUsize::new(0));
    let replacement_build_calls = replacement_calls.clone();
    pso_async::submit_lazy(standin, true, Box::new(move || {
        replacement_build_calls.fetch_add(1, Ordering::Relaxed);
        replacement_raw
    }), 0);
    STOP_ABI_LIST.store(list as usize, Ordering::Release);
    for _ in 0..2 {
        LAST_ABI_PSO.store(0, Ordering::Release);
        unsafe { dispatch_flags(list, 1, 1, 1, 0) };
        assert_eq!(LAST_ABI_PSO.load(Ordering::Acquire), original_raw);
    }
    assert_eq!(replacement_calls.load(Ordering::Relaxed), 0, "Dispatch ran the replacement build");
    assert_eq!(replacement.refs.load(Ordering::Relaxed), 1, "Dispatch retained the replacement generation");
    assert_eq!(list_x::native_generation_count_for_test(list as usize), 1, "repeated Dispatch duplicated its exact pin");

    STOP_ABI_LIST.store(0, Ordering::Release);
    forget(list);
    list_x::clear_segment_state(list as usize);
    assert_eq!(pso_async::released(standin), 0);
    real::forget_pso_for_test(original_raw);
    assert_eq!(unsafe { resolution_release(original_owner as *mut c_void) }, 0);
    assert_eq!(unsafe { resolution_release(replacement_raw as *mut c_void) }, 0);
}

#[test]
fn execute_indirect_uses_retained_generation_after_address_reuse() {
    let _stop_abi = STOP_ABI_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[25] = fake_set_pso as usize;
    orig_vt[59] = fake_execute_indirect as usize;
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
    let pso_vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut original = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut selected_alias = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let original_raw = &mut original as *mut ResolutionPso as usize;
    let replacement_raw = &mut replacement as *mut ResolutionPso as usize;
    let selected_alias_raw = &mut selected_alias as *mut ResolutionPso as usize;
    let standin = 0x7100_48B0usize;
    let signature = IndirectSignatureInfo::new(true, false, None);

    pso_async::submit_lazy(standin, true, Box::new(move || original_raw), 0);
    assert_eq!(pso_async::resolve_wait(standin), original_raw);
    real::register_translated_compute_for_test(original_raw);
    unsafe { list_x::on_create(list, 0, standin, D3D12_COMMAND_LIST_TYPE_DIRECT) };
    set_tracked_pipeline_state(list, standin);
    let original_owner = pso_async::released(standin);
    let replacement_calls = Arc::new(AtomicUsize::new(0));
    let calls = replacement_calls.clone();
    pso_async::submit_lazy(standin, true, Box::new(move || {
        calls.fetch_add(1, Ordering::Relaxed);
        replacement_raw
    }), 0);
    let alias_calls = Arc::new(AtomicUsize::new(0));
    let selected_calls = alias_calls.clone();
    pso_async::submit_lazy(original_raw, true, Box::new(move || {
        selected_calls.fetch_add(1, Ordering::Relaxed);
        selected_alias_raw
    }), 0);
    STOP_ABI_AFTER_BIND_LIST.store(list as usize, Ordering::Release);
    for _ in 0..2 {
        LAST_ABI_PSO.store(0, Ordering::Release);
        unsafe { execute_indirect_classified(list, 1, 1, 0, 0, 0, 0, signature) };
        assert_eq!(LAST_ABI_PSO.load(Ordering::Acquire), original_raw);
        assert_eq!(fake.last_pso.load(Ordering::Acquire), original_raw,
            "selected raw was redirected through its registry alias at native bind");
    }
    assert_eq!(replacement_calls.load(Ordering::Relaxed), 0, "ExecuteIndirect ran a replacement build at the reused title address");
    assert_eq!(alias_calls.load(Ordering::Relaxed), 0, "ExecuteIndirect ran the selected raw's alias build");
    assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 2);
    assert_eq!(list_x::bound_pipeline_for_test(list as usize), standin,
        "exact internal bind replaced title-visible pipeline state");
    assert_eq!(list_x::native_generation_count_for_test(list as usize), 1, "repeated ExecuteIndirect duplicated its exact pin");

    STOP_ABI_AFTER_BIND_LIST.store(0, Ordering::Release);
    forget(list);
    list_x::clear_segment_state(list as usize);
    list_x::on_release(list as usize);
    assert_eq!(pso_async::released(standin), 0);
    assert_eq!(pso_async::released(original_raw), 0);
    real::forget_pso_for_test(original_raw);
    assert_eq!(unsafe { resolution_release(original_owner as *mut c_void) }, 0);
    assert_eq!(unsafe { resolution_release(replacement_raw as *mut c_void) }, 0);
    assert_eq!(unsafe { resolution_release(selected_alias_raw as *mut c_void) }, 0);
}

#[test]
fn execute_indirect_checks_argument_and_count_ranges_before_submission() {
    #[repr(C)]
    struct List { vt: *const usize, calls: Vec<(u32, u64, u64)> }
    unsafe extern "system" fn record(this: *mut c_void, _: usize, max: u32, _: usize, off: u64, _: usize, count_off: u64) {
        (*this.cast::<List>()).calls.push((max, off, count_off));
    }
    let mut orig = [0usize; 64];
    orig[30] = fake_noop_ptr as usize;
    orig[59] = record as usize;
    let mut ext = [0usize; 65];
    ext[0] = orig.as_ptr() as usize;
    ext[1..].copy_from_slice(&orig);
    let mut fake = List { vt: unsafe { ext.as_ptr().add(1) }, calls: Vec::new() };
    let list = (&mut fake as *mut List).cast();
    let (args, count) = (0x7700_0a10, 0x7700_0b20);
    reset(list, 0, 0x7100_5fb2);
    real::set_test_console_buffer(args, Some((0x4560_0000, 32)));
    real::set_test_console_buffer(count, Some((0x4561_0000, 8)));
    real::set_test_buffer_delta(args, Some(256));
    real::set_test_buffer_delta(count, Some(512));
    let signature = IndirectSignatureInfo::new(true, false, Some(12));
    let run = |max, off, buf, at| unsafe {
        execute_indirect_classified(list, 1, max, args, off, buf, at, signature)
    };
    let named = || crate::hle::d3d12x::sparse::NAMED.with(|n| n.take());
    named();
    run(2, 8, count, 4);
    let l = list as usize;
    assert_eq!(named(), [(l, args), (l, count)], "the GPU reads both");
    run(2, 12, 0, 0);
    run(1, 24, count, 4);
    run(1, 2, count, 4);
    run(1, 0, count, 2);
    run(1, 0, count, 8);
    run(1, 20, 0, 0);
    run(3, 8, count, 4); // The counter can select at most two complete records.
    run(1, u64::MAX - 3, 0, 0);
    run(1, 0, count, u64::MAX - 3);
    let draw = IndirectSignatureInfo::from_layout(false, false, 16, false);
    assert_eq!(draw.dispatch_only(), None);
    unsafe {
        set_graphics_root_signature(list, 0x7100_5fb4usize as *mut c_void);
        execute_indirect_classified(list, 2, 2, args, 4, 0, 0, draw);
        execute_indirect_classified(list, 2, 2, args, 0, 0, 0, draw);
    }
    for resource in [args, count] {
        real::set_test_buffer_delta(resource, None);
        real::set_test_console_buffer(resource, None);
    }
    // Unknown host resources still need a representable end address.
    run(2, u64::MAX - 15, 0, 0);
    run(1, 0, count, u64::MAX - 3);
    forget(list);
    assert_eq!(fake.calls, [(2, 264, 516), (1, 276, 0), (2, 264, 516), (2, 256, 0)]);
}

#[test]
fn execute_indirect_native_snapshot_ignores_a_later_registry_alias() {
    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[30] = fake_noop_ptr as usize; // SetGraphicsRootSignature
    orig_vt[59] = fake_execute_indirect as usize;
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
    let native = 0x7100_48B2usize;
    reset(list, 0, native);
    // a PC pipeline's indirect draw needs the title's graphics root signature (else skipped)
    unsafe { set_graphics_root_signature(list, 0x7100_48B4usize as *mut c_void) };
    let build_calls = Arc::new(AtomicUsize::new(0));
    let calls = build_calls.clone();
    pso_async::submit_lazy(native, true, Box::new(move || {
        calls.fetch_add(1, Ordering::Relaxed);
        0x7100_48B3
    }), 0);

    unsafe { execute_indirect_classified(list, 1, 1, 0, 0, 0, 0, IndirectSignatureInfo::default()) };
    assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 1);
    assert_eq!(build_calls.load(Ordering::Relaxed), 0, "native ExecuteIndirect re-resolved its raw address through the registry");
    assert_eq!(list_x::native_generation_count_for_test(list as usize), 0);

    forget(list);
    let _ = pso_async::released(native);
}

#[test]
fn deferred_execute_indirect_replays_its_inherited_resolution_once() {
    let _stop_abi = STOP_ABI_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[59] = fake_execute_indirect as usize;
    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    let make_list = || Box::new(FakeAdoptedList {
        vt: unsafe { ext_vt.as_ptr().add(1) }, refs: AtomicUsize::new(1),
        dispatch_calls: AtomicUsize::new(0), set_compute_rs_calls: AtomicUsize::new(0),
        set_compute_uav_calls: AtomicUsize::new(0), set_pso_calls: AtomicUsize::new(0),
        last_pso: AtomicUsize::new(0), execute_indirect_calls: AtomicUsize::new(0),
    });
    let source_object = make_list();
    let replay_object = make_list();
    let source = &*source_object as *const FakeAdoptedList as *mut c_void;
    let replay = &*replay_object as *const FakeAdoptedList as *mut c_void;
    let pso_vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut old = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let old_raw = &mut old as *mut ResolutionPso as usize;
    let replacement_raw = &mut replacement as *mut ResolutionPso as usize;
    let standin = 0x7100_48B4usize;

    pso_async::submit_lazy(standin, true, Box::new(move || old_raw), 0);
    assert_eq!(pso_async::resolve_wait(standin), old_raw);
    real::register_translated_compute_for_test(old_raw);
    set_tracked_pipeline_state(source, standin);
    let (inherited_pso, inherited_resolution) = with(source, |state| {
        (state.pso, state.resolution.clone())
    });
    with(replay, |state| {
        state.pso = inherited_pso;
        state.resolution = inherited_resolution;
    });

    let old_owner = pso_async::released(standin);
    pso_async::submit_lazy(standin, true, Box::new(move || replacement_raw), 0);
    set_tracked_pipeline_state(source, standin);
    STOP_ABI_LIST.store(replay as usize, Ordering::Release);
    LAST_ABI_PSO.store(0, Ordering::Release);
    unsafe {
        execute_indirect_retained(
            replay, 1, 1, 0, 0, 0, 0, IndirectSignatureInfo::new(true, false, None),
        )
    };
    assert_eq!(LAST_ABI_PSO.load(Ordering::Acquire), old_raw);
    assert_eq!(list_x::native_generation_count_for_test(replay as usize), 1);
    assert_eq!(list_x::native_generation_count_for_test(source as usize), 0,
        "deferred replay recursively split or pinned the source segment");
    assert_eq!(replacement.refs.load(Ordering::Relaxed), 1,
        "deferred replay resolved the replacement generation");

    STOP_ABI_LIST.store(0, Ordering::Release);
    forget(source);
    forget(replay);
    list_x::clear_segment_state(replay as usize);
    assert_eq!(pso_async::released(standin), 0);
    real::forget_pso_for_test(old_raw);
    assert_eq!(unsafe { resolution_release(old_owner as *mut c_void) }, 0);
    assert_eq!(unsafe { resolution_release(replacement_raw as *mut c_void) }, 0);
}

#[test]
fn unavailable_execute_indirect_counts_one_signature_selected_skip() {
    let _stop_abi = STOP_ABI_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[59] = fake_execute_indirect as usize;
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
    STOP_ABI_LIST.store(list as usize, Ordering::Release);
    LAST_ABI_PSO.store(0, Ordering::Release);
    let _ = take_indirect_skip_counts();

    let compute = pso_async::pipeline_resolution_for_compute_test(0x7100_48B6, || {});
    with(list, |state| {
        state.pso = 0x7100_48B6;
        state.resolution = Some(compute.unavailable_for_test());
    });
    unsafe {
        execute_indirect_retained(
            list, 1, 1, 0, 0, 0, 0, IndirectSignatureInfo::new(true, false, None),
        )
    };
    assert_eq!(take_indirect_skip_counts(), [0, 1]);

    let graphics = pso_async::pipeline_resolution_for_test(0x7100_48B7, || {});
    with(list, |state| {
        state.pso = 0x7100_48B7;
        state.resolution = Some(graphics.unavailable_for_test());
    });
    unsafe {
        execute_indirect_retained(list, 1, 1, 0, 0, 0, 0, IndirectSignatureInfo::default())
    };
    assert_eq!(take_indirect_skip_counts(), [1, 0]);
    assert_eq!(LAST_ABI_PSO.load(Ordering::Acquire), 0, "unavailable resolution reached ABI binding");
    assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 0, "unavailable resolution reached PC ExecuteIndirect");
    assert_eq!(list_x::native_generation_count_for_test(list as usize), 0);

    STOP_ABI_LIST.store(0, Ordering::Release);
    forget(list);
}

#[test]
fn dispatch_waits_outside_states_and_selects_the_build_once() {
    let _stop_abi = STOP_ABI_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let list_object = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let list = &list_object as *const ResolutionPso as *mut c_void;
    let mut native = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut ResolutionPso as usize;
    let standin = 0x7100_489Dusize;
    let list_key = list as usize;
    let calls = Arc::new(AtomicUsize::new(0));
    let build_calls = calls.clone();
    pso_async::submit_lazy(standin, true, Box::new(move || {
        assert!(state_locks_available_for_test(list_key), "Dispatch waited for its build under bind-state locks");
        build_calls.fetch_add(1, Ordering::Relaxed);
        real::register_translated_compute_for_test(raw);
        raw
    }), 0);
    set_tracked_pipeline_state(list, standin);
    STOP_ABI_LIST.store(list as usize, Ordering::Release);

    LAST_ABI_PSO.store(0, Ordering::Release);
    unsafe { dispatch_flags(list, 1, 1, 1, 0) };
    assert_eq!(LAST_ABI_PSO.load(Ordering::Acquire), raw);
    LAST_ABI_PSO.store(0, Ordering::Release);
    unsafe { dispatch_flags(list, 1, 1, 1, 0) };
    assert_eq!(LAST_ABI_PSO.load(Ordering::Acquire), raw);
    assert_eq!(calls.load(Ordering::Relaxed), 1, "repeated Dispatch consumed the build more than once");
    assert_eq!(list_x::native_generation_count_for_test(list as usize), 1);

    STOP_ABI_LIST.store(0, Ordering::Release);
    forget(list);
    list_x::clear_segment_state(list as usize);
    let raw_owner = pso_async::released(standin);
    real::forget_pso_for_test(raw);
    assert_eq!(unsafe { resolution_release(raw_owner as *mut c_void) }, 0);
}

#[test]
fn exact_compute_bind_bypasses_a_registry_alias_and_preserves_title_state() {
    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[25] = fake_set_pso as usize;
    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    let fake = Box::new(FakeAdoptedList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        refs: AtomicUsize::new(1),
        dispatch_calls: AtomicUsize::new(0),
        set_compute_rs_calls: AtomicUsize::new(0),
        set_compute_uav_calls: AtomicUsize::new(0),
        set_pso_calls: AtomicUsize::new(0),
        last_pso: AtomicUsize::new(0),
        execute_indirect_calls: AtomicUsize::new(0),
    });
    let list = &*fake as *const FakeAdoptedList as *mut c_void;
    let _class = real::test_command_list_class(
        orig_vt.as_ptr() as usize,
        unsafe { ext_vt.as_ptr().add(1) } as usize,
    );
    let original = 0x7100_489Eusize;
    let exact_raw = 0x7100_489Fusize;
    let replacement = 0x7100_48A1usize;
    unsafe { list_x::on_set_pipeline_state(list, original) };
    assert_eq!(list_x::bound_pipeline_for_test(list as usize), original);
    pso_async::submit_lazy(exact_raw, false, Box::new(move || replacement), 0);
    assert_eq!(pso_async::resolve_wait(exact_raw), replacement);

    unsafe { real::bind_pipeline_exact(list, original, exact_raw) };
    assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 1);
    assert_eq!(fake.last_pso.load(Ordering::Acquire), exact_raw, "exact raw was re-resolved through its alias");
    assert_eq!(list_x::bound_pipeline_for_test(list as usize), original, "internal compute bind replaced title-visible state");
    assert_eq!(list_x::native_generation_count_for_test(list as usize), 0, "internal exact bind pinned the alias generation");

    assert_eq!(pso_async::released(exact_raw), replacement);
    list_x::on_release(list as usize);
}

#[test]
fn graphics_resolution_waits_outside_states_and_selects_only_once() {
    let vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut real = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut real as *mut ResolutionPso as usize;
    let standin = 0x7100_48A0usize;
    let list = 0x7100_48B0usize as *mut c_void;
    let list_key = list as usize;
    let calls = Arc::new(AtomicUsize::new(0));
    let build_calls = calls.clone();
    pso_async::submit_recipe_keyed(standin, false, pso_async::Recipe::new(move || {
        assert!(state_locks_available_for_test(list_key), "pipeline build waited under bind-state locks");
        build_calls.fetch_add(1, Ordering::Relaxed);
        raw
    }), false, 0, None);
    set_tracked_pipeline_state(list, standin);

    assert_eq!(resolve_bound_graphics_pipeline(list, list as usize), Some((standin, raw)));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert!(cpu_rect_expansion(raw));
    assert_eq!(calls.load(Ordering::Relaxed), 1, "downstream draw decisions must reuse the selected raw PSO");

    forget(list);
    list_x::clear_segment_state(list as usize);
    assert_eq!(pso_async::released(standin), raw);
    assert_eq!(unsafe { resolution_release(raw as *mut c_void) }, 0);
}

#[test]
fn graphics_resolution_pins_one_shot_and_fails_closed_when_unavailable() {
    let one_shot = 0x7100_48C0usize;
    let vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut real = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let one_shot_real = &mut real as *mut ResolutionPso as usize;
    let calls = Arc::new(AtomicUsize::new(0));
    let build_calls = calls.clone();
    pso_async::submit_lazy(one_shot, false, Box::new(move || {
        build_calls.fetch_add(1, Ordering::Relaxed);
        one_shot_real
    }), 0);
    let retained = pso_async::begin_pipeline_resolution(one_shot).unwrap();
    let list = 0x7100_48E0;
    assert_eq!(resolve_pipeline(list, one_shot, Some(retained.clone())), Some(one_shot_real));
    assert_eq!(resolve_pipeline(list, one_shot, Some(retained)), Some(one_shot_real));
    assert_eq!(calls.load(Ordering::Relaxed), 1, "one-shot build must be consumed once");
    assert_eq!(list_x::native_generation_count_for_test(list), 1);
    assert_eq!(real.refs.load(Ordering::Relaxed), 2, "repeated draws retained more than one COM owner");
    assert_eq!(pso_async::released(one_shot), one_shot_real);
    list_x::clear_segment_state(list);
    assert_eq!(unsafe { resolution_release(one_shot_real as *mut c_void) }, 0);

    let failed = 0x7100_48E8usize;
    pso_async::submit_lazy(failed, false, Box::new(|| 0), 0);
    let retained = pso_async::begin_pipeline_resolution(failed).unwrap();
    assert_eq!(resolve_pipeline(0x7100_48E9, failed, Some(retained)), None);
    assert_eq!(pso_async::released(failed), 0);

    let unavailable = 0x7100_48F0usize;
    pso_async::submit_recipe_keyed(unavailable, false, pso_async::Recipe::new(|| panic!("orphan recipe ran")), false, 0, None);
    let retained = pso_async::begin_pipeline_resolution(unavailable).unwrap();
    assert_eq!(pso_async::released(unavailable), 0);
    assert_eq!(resolve_pipeline(0x7100_4900, unavailable, Some(retained)), None);

    let replacement = 0x7100_4910usize;
    pso_async::submit_lazy(replacement, false, Box::new(|| panic!("unregistered bind adopted later registry entry")), 0);
    assert_eq!(resolve_pipeline(0, replacement, None), Some(replacement));
    assert_eq!(pso_async::released(replacement), 0);
}

#[test]
fn pipeline_resolution_replacements_drop_outside_state_lock() {
    let cases: [fn(*mut c_void); 4] = [
        |list| clear_state(list, 0x7100_5001),
        |list| reset(list, 0, 0x7100_5002),
        |list| set_tracked_pipeline_state(list, 0x7100_5003),
        forget,
    ];
    for (n, replace) in cases.into_iter().enumerate() {
        let list = (0x7100_5100usize + n) as *mut c_void;
        let dropped = Arc::new(AtomicBool::new(false));
        with(list, |_| {});
        let old_entry = STATES.get(list as usize).unwrap();
        let resolution = probed_resolution(
            list as usize,
            0x7100_5200 + n,
            Arc::downgrade(&old_entry),
            dropped.clone(),
        );
        with(list, |s| s.resolution = Some(resolution));
        replace(list);
        assert!(dropped.load(Ordering::Acquire), "case {n} retained the replaced resolution");
        drop(old_entry);
        if n + 1 != cases.len() {
            forget(list);
        }
    }
}

#[test]
fn split_retains_the_exact_resolution_across_address_reuse() {
    let from = 0x7100_6001usize as *mut c_void;
    let to = 0x7100_6002usize as *mut c_void;
    let original = 0x7100_6100usize;
    let old = pso_async::pipeline_resolution_for_test(original, || {});
    let old_identity = old.identity_for_test();
    with(from, |s| {
        s.pso = original;
        s.resolution = Some(old);
    });
    reset(to, 0, 0);

    let prepared = prepare_split(from, to, 0);
    let replacement = pso_async::pipeline_resolution_for_test(original, || {});
    let replacement_identity = replacement.identity_for_test();
    assert_ne!(old_identity.1, replacement_identity.1);
    with(from, |s| s.resolution = Some(replacement));
    install_prepared_split(prepared);

    assert_eq!(with(to, |s| s.resolution.as_ref().unwrap().identity_for_test()), old_identity,
        "split state was redirected to the Pending now stored at the reused title address");
    assert_eq!(with(from, |s| s.resolution.as_ref().unwrap().identity_for_test()), replacement_identity);
    forget(from);
    forget(to);
}

#[test]
fn split_reset_uses_only_an_owned_ready_generation() {
    let vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut native = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut ResolutionPso as usize;
    let standin = 0x7100_6200usize;
    let from = 0x7100_6201usize as *mut c_void;
    let to = 0x7100_6202usize as *mut c_void;
    pso_async::submit_lazy(standin, false, Box::new(move || raw), 0);
    assert_eq!(pso_async::resolve_wait(standin), raw);
    set_tracked_pipeline_state(from, standin);
    reset(to, 0, 0);
    let prepared = prepare_split(from, to, 0);
    let (initial, pin) = prepared.initial_pipeline();
    assert_eq!(initial, raw);
    assert!(pin.is_some(), "ready split initial pipeline has no exact owner");
    drop(pin); drop(prepared); forget(from); forget(to);
    let raw_owner = pso_async::released(standin);
    assert_eq!(raw_owner, raw);
    assert_eq!(unsafe { resolution_release(raw_owner as *mut c_void) }, 0);

    let pending = 0x7100_6210usize;
    let from = 0x7100_6211usize as *mut c_void;
    let to = 0x7100_6212usize as *mut c_void;
    pso_async::submit_lazy(pending, false, Box::new(|| panic!("split Reset started pending build")), 0);
    set_tracked_pipeline_state(from, pending);
    reset(to, 0, 0);
    let prepared = prepare_split(from, to, 0);
    assert!(matches!(prepared.initial_pipeline(), (0, None)), "pending split consulted its reusable address");
    drop(prepared); forget(from); forget(to);
    assert_eq!(pso_async::released(pending), 0);
}

#[test]
fn kickoff_reset_uses_the_retained_generation_after_address_reuse() {
    let vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut original = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = ResolutionPso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let original_raw = &mut original as *mut ResolutionPso as usize;
    let replacement_raw = &mut replacement as *mut ResolutionPso as usize;
    let standin = 0x7100_6220usize;
    let list = 0x7100_6221usize as *mut c_void;

    pso_async::submit_lazy(standin, false, Box::new(move || original_raw), 0);
    assert_eq!(pso_async::resolve_wait(standin), original_raw);
    set_tracked_pipeline_state(list, standin);
    let original_owner = pso_async::released(standin);
    assert_eq!(original_owner, original_raw);

    pso_async::submit_lazy(standin, false, Box::new(move || replacement_raw), 0);
    assert_eq!(pso_async::resolve_wait(standin), replacement_raw);
    let (initial, pin) = initial_pipeline(list);
    assert_eq!(initial, original_raw, "Kickoff Reset followed the reused title address");
    assert!(pin.is_some(), "Kickoff Reset did not own the retained generation");
    assert_eq!(replacement.refs.load(Ordering::Relaxed), 1, "Kickoff Reset retained the replacement generation");

    let replacement_owner = pso_async::released(standin);
    assert_eq!(replacement_owner, replacement_raw);
    drop(pin);
    forget(list);
    assert_eq!(unsafe { resolution_release(original_owner as *mut c_void) }, 0);
    assert_eq!(unsafe { resolution_release(replacement_owner as *mut c_void) }, 0);
}

#[test]
fn split_preflight_transfers_destination_uma_before_install() {
    let from = 0x7101_0001usize as *mut c_void;
    let to = 0x7101_0002usize as *mut c_void;
    let (old_alloc, new_alloc) = (0x7101_0100usize, 0x7101_0200usize);
    let _ = console_list::take_pending_for_test(old_alloc);
    seed_reset_state_for_test(from, 0x7101_0300, 0x7101_1000, vec![0x7101_4000]);
    seed_reset_state_for_test(to, old_alloc, 0x7101_2000, vec![0x7101_5000, 0x7101_6000]);

    let prepared = prepare_split(from, to, new_alloc);
    assert_eq!(reset_state_for_test(from), (0x7101_0300, 0x7101_1000, vec![1, 2, 3, 4], vec![5, 6, 7, 8], vec![0x7101_4000]));
    assert_eq!(reset_state_for_test(to), (0, 0x7101_2000, vec![1, 2, 3, 4], vec![5, 6, 7, 8], Vec::new()));

    install_prepared_split(prepared);
    assert_eq!(reset_state_for_test(to), (new_alloc, 0x7101_1000, vec![1, 2, 3, 4], vec![5, 6, 7, 8], Vec::new()));
    assert_eq!(console_list::take_pending_for_test(old_alloc), vec![0x7101_5000, 0x7101_6000]);
    remove_state_for_test(from);
    remove_state_for_test(to);
}

#[test]
fn reset_keys_uma_to_the_lists_native_allocator_backing() {
    let list = 0x7101_7001usize as *mut c_void;
    let (logical, native, old_native, block) = (0x7101_7100usize, 0x7101_7200usize, 0x7101_7300usize, 0x7101_7400usize);
    let _ = console_list::take_pending_for_test(old_native);
    super::super::super::alloc_pool::created_on(list as usize, native, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    seed_reset_state_for_test(list, old_native, 0, vec![block]);

    reset(list, logical, 0);

    assert_eq!(reset_state_for_test(list).0, native,
        "UMA ownership follows the recording's native backing, not the title allocator");
    assert_eq!(console_list::take_pending_for_test(old_native), vec![block]);
    remove_state_for_test(list);
    super::super::super::alloc_pool::forget_list(list as usize);
    unsafe { super::super::super::alloc_pool::forget(native); }
}

#[test]
fn abandoned_split_preflight_keeps_old_uma_under_its_allocator() {
    let from = 0x7102_0001usize as *mut c_void;
    let to = 0x7102_0002usize as *mut c_void;
    let old_alloc = 0x7102_0100usize;
    let _ = console_list::take_pending_for_test(old_alloc);
    seed_reset_state_for_test(from, 0x7102_0200, 0x7102_1000, Vec::new());
    seed_reset_state_for_test(to, old_alloc, 0x7102_2000, vec![0x7102_5000]);

    drop(prepare_split(from, to, 0x7102_0300));
    forget(to);

    assert_eq!(console_list::take_pending_for_test(old_alloc), vec![0x7102_5000]);
    assert_eq!(reset_state_for_test(from).0, 0x7102_0200, "the active producer must remain untouched");
    remove_state_for_test(from);
}

#[test]
fn the_same_root_signature_again_keeps_the_root_arguments() {
    let list = 0x7100_0301usize as *mut c_void;
    let (rs_a, rs_b) = (0x7100_0310usize, 0x7100_0320usize);
    console_list::note_root_signature(rs_a, &test_rts0_blob());
    console_list::note_root_signature(rs_b, &test_rts0_blob());
    let set = |gfx: bool, rs: usize| unsafe {
        if gfx { set_graphics_root_signature(list, rs as *mut c_void) } else { set_compute_root_signature(list, rs as *mut c_void) }
    };
    let args = |gfx: bool| with(list, |s| if gfx { s.args_gfx.clone() } else { s.args.clone() });
    reset(list, 0x7100_0330, 0);
    set(false, rs_a);
    set(true, rs_a);
    unsafe { set_compute_root_constant(list, 0, 0xABCD, 0) };
    assert!(args(false).iter().any(|b| *b != 0));
    assert!(args(true).iter().all(|b| *b == 0), "compute and graphics arguments are separate");
    // the same signature again: the arguments stay
    set(false, rs_a);
    assert_eq!(&args(false)[..4], &0xABCDu32.to_le_bytes());
    // graphics is independent: a different one there leaves compute alone
    unsafe { set_graphics_root_constant(list, 0, 0x1234, 0) };
    set(true, rs_b);
    assert!(args(true).iter().all(|b| *b == 0));
    assert_eq!(&args(false)[..4], &0xABCDu32.to_le_bytes());
    // a different signature clears
    set(false, rs_b);
    assert!(args(false).iter().all(|b| *b == 0));
    // a signature re-made at the same address is a different one
    unsafe { set_compute_root_constant(list, 0, 0xABCD, 0) };
    console_list::note_root_signature(rs_b, &test_rts0_blob());
    set(false, rs_b);
    assert!(args(false).iter().all(|b| *b == 0));
    // Reset and ClearState clear, so the signature set again afterwards starts empty
    unsafe { set_compute_root_constant(list, 0, 0xABCD, 0) };
    clear_state(list, 0);
    set(false, rs_b);
    assert!(args(false).iter().all(|b| *b == 0));
    unsafe { set_compute_root_constant(list, 0, 0xABCD, 0) };
    reset(list, 0x7100_0330, 0);
    set(false, rs_b);
    assert!(args(false).iter().all(|b| *b == 0));
    forget(list);
}

#[test]
fn finish_abi_bind_borrowed_elides_consecutive_set_pso_and_resets_on_invalidation() {
    #[repr(C)]
    struct FakeCom {
        vt: *const usize,
    }
    unsafe extern "system" fn noop_addref(_: *mut c_void) -> u32 { 2 }
    unsafe extern "system" fn noop_release(_: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn fake_set_gfx_rs(_: *mut c_void, _: *mut c_void) {}
    unsafe extern "system" fn fake_set_gfx_uav(_: *mut c_void, _: u32, _: u64) {}

    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[25] = fake_set_pso as usize;
    orig_vt[30] = fake_set_gfx_rs as usize;
    orig_vt[42] = fake_set_gfx_uav as usize;
    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    let fake = Box::new(FakeAdoptedList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        refs: AtomicUsize::new(1),
        dispatch_calls: AtomicUsize::new(0),
        set_compute_rs_calls: AtomicUsize::new(0),
        set_compute_uav_calls: AtomicUsize::new(0),
        set_pso_calls: AtomicUsize::new(0),
        last_pso: AtomicUsize::new(0),
        execute_indirect_calls: AtomicUsize::new(0),
    });
    let this = &*fake as *const FakeAdoptedList as *mut c_void;
    let _class = real::test_adopted_command_list_class(
        orig_vt.as_ptr() as usize,
        unsafe { ext_vt.as_ptr().add(1) } as usize,
    );

    let mut com_vt = [0usize; 8];
    com_vt[1] = noop_addref as usize;
    com_vt[2] = noop_release as usize;
    let fake_rs = Box::new(FakeCom { vt: com_vt.as_ptr() });
    let rs_raw = &*fake_rs as *const FakeCom as usize;
    let (pso_a, pso_b, pso_c) = (0x7100_C311usize, 0x7100_C322usize, 0x7100_C333usize);
    let u = crate::gpu::uma::Uma::with_windows(1, 8 << 20).expect("test UMA");
    let first = u.base() as u64;
    let win_vas = [first; 4];

    unsafe {
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&this).unwrap();
        reset(this, 0x7100_C300, 0);
        with(this, |s| s.heap_bound = true);

        let bind_with = |pso: usize| {
            let mut wanted = SmallU64::<16>::new();
            let prep = with(this, |s| {
                prepare_abi_bind_locked(
                    s, &u, true, None, rs_raw, win_vas, [0; 3], None, 0, (0, 0), (0, 0), false, false, None, 0, pso,
                    &mut wanted,
                )
            })
            .unwrap()
            .unwrap();
            finish_abi_bind_borrowed(
                this, list, &u, 0x7100_C301, pso, true, 0, rs_raw, first, win_vas, prep, &wanted, false, false,
            )
            .unwrap();
        };

        // Consecutive draws with pso_a emit SetPipelineState only once.
        bind_with(pso_a);
        bind_with(pso_a);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 1);
        assert_eq!(fake.last_pso.load(Ordering::Acquire), pso_a);

        // Switching to pso_b binds once; repeat pso_b is elided.
        bind_with(pso_b);
        bind_with(pso_b);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 2);
        assert_eq!(fake.last_pso.load(Ordering::Acquire), pso_b);

        // Helper pass / graphics invalidation forces rebind on next draw.
        invalidate_pc_root_cache(this, true);
        bind_with(pso_b);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 3);

        // ExecuteBundle invalidation forces rebind.
        invalidate_pc_root_cache_both(this);
        bind_with(pso_b);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 4);

        // Close cache invalidation forces rebind.
        invalidate_root_caches_if_present(this);
        bind_with(pso_b);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 5);

        // Explicit/internal SetPipelineState tracking updates pc_bound_pso accurately.
        set_pc_bound_pso_if_present(this, pso_c);
        bind_with(pso_c);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 5);
        bind_with(pso_b);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 6);

        // Reset clears pc_bound_pso and rebinds on the next draw.
        reset(this, 0x7100_C300, 0);
        with(this, |s| s.heap_bound = true);
        bind_with(pso_b);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 7);

        let blocks = with(this, |s| std::mem::take(&mut s.uma));
        for block in blocks {
            assert!(u.free(block));
        }
        forget(this);
    }
}

#[test]
fn fallback_depth_bias_pso_survives_consecutive_same_base_abi_binds() {
    #[repr(C)]
    struct FakeCom {
        vt: *const usize,
    }
    thread_local! {
        static TEST_DEVICE_PTR: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    unsafe extern "system" fn noop_addref(_: *mut c_void) -> u32 { 2 }
    unsafe extern "system" fn noop_release(_: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn fake_get_device(
        _this: *mut c_void,
        _riid: *const windows::core::GUID,
        out: *mut *mut c_void,
    ) -> i32 {
        if out.is_null() {
            return 0x8007_0057u32 as i32;
        }
        let ptr = TEST_DEVICE_PTR.with(|c| c.get()) as *mut c_void;
        if ptr.is_null() {
            *out = std::ptr::null_mut();
            return 0x8000_4005u32 as i32;
        }
        resolution_add_ref(ptr);
        *out = ptr;
        0
    }
    unsafe extern "system" fn fake_set_gfx_rs(_: *mut c_void, _: *mut c_void) {}
    unsafe extern "system" fn fake_set_gfx_uav(_: *mut c_void, _: u32, _: u64) {}

    let res_vt = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let fake_dev = Box::new(ResolutionPso { vtable: res_vt.as_ptr(), refs: AtomicUsize::new(1) });
    let dev_raw = &*fake_dev as *const ResolutionPso as usize;
    TEST_DEVICE_PTR.with(|c| c.set(dev_raw));

    let base_real_obj = Box::new(ResolutionPso { vtable: res_vt.as_ptr(), refs: AtomicUsize::new(1) });
    let base_real = &*base_real_obj as *const ResolutionPso as usize;
    let derived1_obj = Box::new(ResolutionPso { vtable: res_vt.as_ptr(), refs: AtomicUsize::new(1) });
    let derived1 = &*derived1_obj as *const ResolutionPso as usize;
    let derived2_obj = Box::new(ResolutionPso { vtable: res_vt.as_ptr(), refs: AtomicUsize::new(1) });
    let derived2 = &*derived2_obj as *const ResolutionPso as usize;
    let pso_b_obj = Box::new(ResolutionPso { vtable: res_vt.as_ptr(), refs: AtomicUsize::new(1) });
    let pso_b = &*pso_b_obj as *const ResolutionPso as usize;

    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[7] = fake_get_device as usize;
    orig_vt[25] = fake_set_pso as usize;
    orig_vt[30] = fake_set_gfx_rs as usize;
    orig_vt[42] = fake_set_gfx_uav as usize;
    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    let fake = Box::new(FakeAdoptedList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        refs: AtomicUsize::new(1),
        dispatch_calls: AtomicUsize::new(0),
        set_compute_rs_calls: AtomicUsize::new(0),
        set_compute_uav_calls: AtomicUsize::new(0),
        set_pso_calls: AtomicUsize::new(0),
        last_pso: AtomicUsize::new(0),
        execute_indirect_calls: AtomicUsize::new(0),
    });
    let this = &*fake as *const FakeAdoptedList as *mut c_void;
    let _class = real::test_adopted_command_list_class(
        orig_vt.as_ptr() as usize,
        unsafe { ext_vt.as_ptr().add(1) } as usize,
    );

    let mut com_vt = [0usize; 8];
    com_vt[1] = noop_addref as usize;
    com_vt[2] = noop_release as usize;
    let fake_rs = Box::new(FakeCom { vt: com_vt.as_ptr() });
    let rs_raw = &*fake_rs as *const FakeCom as usize;

    let title_pso = 0x7100_C410usize;
    let bias1 = device_x::DepthBias::new(-10.0, 0.0, 1.0);
    let bias2 = device_x::DepthBias::new(-25.0, 0.0, 2.0);
    pso_async::submit_lazy(title_pso, false, Box::new(move || base_real), 0);
    assert_eq!(pso_async::resolve_wait(title_pso), base_real);
    device_x::register_test_base(title_pso, false, device_x::DepthBias::ZERO);
    device_x::register_test_depth_bias_pso(title_pso, bias1, derived1);
    device_x::register_test_depth_bias_pso(title_pso, bias2, derived2);

    let u = crate::gpu::uma::Uma::with_windows(1, 8 << 20).expect("test UMA");
    let first = u.base() as u64;
    let win_vas = [first; 4];

    unsafe {
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&this).unwrap();
        list_x::on_create(this, 0x7100_C400, title_pso, D3D12_COMMAND_LIST_TYPE_DIRECT);
        reset(this, 0x7100_C400, title_pso);
        set_tracked_pipeline_state(this, title_pso);
        list_x::on_set_pipeline_state(this, title_pso);
        with(this, |s| s.heap_bound = true);
        list_x::set_depth_bias_x(this, -10, 0.0, 1.0, 1);

        let bind_with = |pso: usize| {
            let mut wanted = SmallU64::<16>::new();
            let prep = with(this, |s| {
                prepare_abi_bind_locked(
                    s, &u, true, None, rs_raw, win_vas, [0; 3], None, 0, (0, 0), (0, 0), false, false, None, 0, pso,
                    &mut wanted,
                )
            })
            .unwrap()
            .unwrap();
            finish_abi_bind_borrowed(
                this, list, &u, title_pso, pso, true, 0, rs_raw, first, win_vas, prep, &wanted, false, false,
            )
            .unwrap();
        };

        // Draw #1: ABI binds `base_real`, then `prepare_draw` binds fallback `derived1`.
        bind_with(base_real);
        list_x::prepare_draw(this);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 2);
        assert_eq!(fake.last_pso.load(Ordering::Acquire), derived1);

        // Draw #2: same base PSO (`base_real`) + same fallback bias MUST elide `base_real`
        // so `derived1` remains active on the PC command list without being clobbered.
        bind_with(base_real);
        list_x::prepare_draw(this);
        assert_eq!(
            fake.set_pso_calls.load(Ordering::Relaxed),
            2,
            "consecutive draw must not clobber active fallback depth-bias PSO with base_real"
        );
        assert_eq!(fake.last_pso.load(Ordering::Acquire), derived1);

        // Draw #3: bias changes while `base_real` stays the same -> ABI still elides `base_real`,
        // then `prepare_draw` updates PC PSO to `derived2` while preserving `pc_bound_derived_for_base`.
        list_x::set_depth_bias_x(this, -25, 0.0, 2.0, 1);
        bind_with(base_real);
        list_x::prepare_draw(this);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 3);
        assert_eq!(fake.last_pso.load(Ordering::Acquire), derived2);

        // Draw #4: consecutive draw with `derived2` elides cleanly too.
        bind_with(base_real);
        list_x::prepare_draw(this);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 3);
        assert_eq!(fake.last_pso.load(Ordering::Acquire), derived2);

        // Clearing depth bias restores `base_real` and clears `pc_bound_derived_for_base`, so a
        // subsequent same-base draw elides and a different PSO `pso_b` rebinds normally.
        list_x::set_depth_bias_x(this, 0, 0.0, 0.0, 1);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 4);
        assert_eq!(fake.last_pso.load(Ordering::Acquire), base_real);
        bind_with(base_real);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 4);
        bind_with(pso_b);
        assert_eq!(fake.set_pso_calls.load(Ordering::Relaxed), 5);
        assert_eq!(fake.last_pso.load(Ordering::Acquire), pso_b);

        let blocks = with(this, |s| std::mem::take(&mut s.uma));
        for block in blocks {
            assert!(u.free(block));
        }
        forget(this);
        list_x::clear_segment_state(this as usize);
        list_x::on_release(this as usize);
    }
    TEST_DEVICE_PTR.with(|c| c.set(0));
    assert_eq!(pso_async::released(title_pso), base_real);
    device_x::forget_base(title_pso);
    assert_eq!(unsafe { resolution_release(base_real as *mut c_void) }, 0);
    assert_eq!(derived1_obj.refs.load(Ordering::SeqCst), 0);
    assert_eq!(derived2_obj.refs.load(Ordering::SeqCst), 0);
    assert_eq!(unsafe { resolution_release(pso_b as *mut c_void) }, 0);
    assert_eq!(fake_dev.refs.load(Ordering::SeqCst), 1);
}

#[test]
fn draw_instanced_and_indexed_bypass_wrapper_reentry_on_adopted_list() {
    #[repr(C)]
    struct FakeAdoptedDrawList {
        vt: *const usize,
        addref_calls: AtomicUsize,
        release_calls: AtomicUsize,
        native_draw_calls: AtomicUsize,
        native_draw_indexed_calls: AtomicUsize,
        set_gfx_rs_calls: AtomicUsize,
    }
    unsafe extern "system" fn count_addref(this: *mut c_void) -> u32 {
        (*this.cast::<FakeAdoptedDrawList>()).addref_calls.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }
    unsafe extern "system" fn count_release(this: *mut c_void) -> u32 {
        (*this.cast::<FakeAdoptedDrawList>()).release_calls.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }
    unsafe extern "system" fn native_draw(this: *mut c_void, _: u32, _: u32, _: u32, _: u32) {
        (*this.cast::<FakeAdoptedDrawList>()).native_draw_calls.fetch_add(1, Ordering::SeqCst);
    }
    unsafe extern "system" fn native_draw_indexed(this: *mut c_void, _: u32, _: u32, _: u32, _: i32, _: u32) {
        (*this.cast::<FakeAdoptedDrawList>()).native_draw_indexed_calls.fetch_add(1, Ordering::SeqCst);
    }
    unsafe extern "system" fn on_set_gfx_rs(this: *mut c_void, _: *mut c_void) {
        (*this.cast::<FakeAdoptedDrawList>()).set_gfx_rs_calls.fetch_add(1, Ordering::SeqCst);
    }
    unsafe extern "system" fn wrapper_reentry_draw(_: *mut c_void, _: u32, _: u32, _: u32, _: u32) {
        panic!("draw_instanced re-entered DrawInstanced wrapper slot");
    }
    unsafe extern "system" fn wrapper_reentry_draw_indexed(_: *mut c_void, _: u32, _: u32, _: u32, _: i32, _: u32) {
        panic!("draw_indexed_instanced re-entered DrawIndexedInstanced wrapper slot");
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[1] = count_addref as usize;
    orig_vt[2] = count_release as usize;
    orig_vt[12] = native_draw as usize;
    orig_vt[13] = native_draw_indexed as usize;
    orig_vt[30] = on_set_gfx_rs as usize;

    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    // Poison wrapper slots 12 and 13 on the adopted vtable to assert native_draw_* bypasses them.
    ext_vt[1 + 12] = wrapper_reentry_draw as usize;
    ext_vt[1 + 13] = wrapper_reentry_draw_indexed as usize;

    let ext_ptr = unsafe { ext_vt.as_ptr().add(1) };
    let _class = real::test_adopted_command_list_class(orig_vt.as_ptr() as usize, ext_ptr as usize);

    let fake_rs_vt = [0usize; 8];
    let fake_rs = Box::new(fake_rs_vt.as_ptr());
    let rs_raw = (&*fake_rs as *const *const usize) as usize;
    let fake = Box::new(FakeAdoptedDrawList {
        vt: ext_ptr,
        addref_calls: AtomicUsize::new(0),
        release_calls: AtomicUsize::new(0),
        native_draw_calls: AtomicUsize::new(0),
        native_draw_indexed_calls: AtomicUsize::new(0),
        set_gfx_rs_calls: AtomicUsize::new(0),
    });
    let this = &*fake as *const FakeAdoptedDrawList as *mut c_void;

    with(this, |s| {
        s.pso = 0x7100_C399;
        s.rs_gfx = rs_raw;
    });

    unsafe {
        draw_instanced(this, 3, 1, 0, 0);
        draw_indexed_instanced(this, 6, 1, 0, 0, 0);
    }

    assert_eq!(fake.native_draw_calls.load(Ordering::SeqCst), 1);
    assert_eq!(fake.native_draw_indexed_calls.load(Ordering::SeqCst), 1);
    assert_eq!(fake.set_gfx_rs_calls.load(Ordering::SeqCst), 2);
    assert_eq!(fake.addref_calls.load(Ordering::SeqCst), 0);
    assert_eq!(fake.release_calls.load(Ordering::SeqCst), 0);

    remove_state_for_test(this);
}

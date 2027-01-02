use super::*;

/// Two-pass buffers of a recording with no known allocator are kept, not dropped at once (the
/// GPU may not have run the list), and go once they are 10 s old; past the cap the oldest go.
#[test]
fn buffers_with_no_allocator_are_kept_until_old_enough() {
    let _warp_guard = lock_warp_tests();
    use std::time::{Duration, Instant};
    let t = Instant::now();
    let mut a: Aging<u32> = Aging::new(100);
    assert_eq!(a.hold(t, vec![(10, 1), (10, 2)]), 0);
    assert_eq!(a.hold(t + Duration::from_secs(4), vec![(10, 3)]), 0);
    assert!(a.take_older(t + Duration::from_secs(9), UNKNOWN_RES_AGE).is_empty(), "the list may still run");
    assert_eq!(a.take_older(t + Duration::from_secs(10), UNKNOWN_RES_AGE), vec![1, 2]);
    assert_eq!(a.take_older(t + Duration::from_secs(14), UNKNOWN_RES_AGE), vec![3]);
    assert_eq!(a.bytes, 0);
    // past the cap: the oldest go, never the one just handed over
    assert_eq!(a.hold(t, vec![(60, 4)]), 0);
    assert_eq!(a.hold(t, vec![(60, 5)]), 1);
    assert_eq!(a.hold(t, vec![(200, 6)]), 1);
    assert_eq!(a.take_older(t + UNKNOWN_RES_AGE, UNKNOWN_RES_AGE), vec![6]);
    // through `hold_res_until_reset` with allocator 0: kept, not dropped
    unsafe {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        // (WARP only: no hardware device)
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else { return };
        let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else { return };
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            return;
        }
        let buf = TwoPassBuf::make(&dev.unwrap(), 1 << 16, "test").unwrap();
        let raw = buf.res.as_raw() as usize;
        let kept = |r: usize| UNKNOWN_RES.lock().unwrap().held.iter().any(|h| h.2.res.as_raw() as usize == r);
        hold_res_until_reset(0, vec![buf]);
        assert!(kept(raw), "a buffer of a recording with no allocator is kept");
    }
}

/// A draw decides once what its pipeline is, from what its retained resolution gave (the
/// pipeline and whether it was bound unbuilt, `resolve_indirect_pipeline`): the stand-in of a
/// two-pass pipeline whose build finished after that is still the stand-in (skipped), never
/// the two passes with the stand-in as their mesh pipeline; the built one runs the two passes.
#[test]
fn a_draw_with_the_stand_in_of_a_two_pass_pipeline_is_not_recorded_as_its_passes() {
    let (standin, real_mesh, failed, native) = (0x7E57_7001usize, 0x7E57_7002usize, 0x7E57_7003usize, 0x7E57_7004usize);
    real::register_two_pass_for_test(real_mesh, "MS");
    // lazy submits: no worker starts them, so the states stay under the test's control
    pso_async::submit_lazy(standin, false, Box::new(move || real_mesh), 0);
    pso_async::submit_lazy(failed, false, Box::new(|| 0), 0);
    assert!(matches!(draw_pipeline(standin, true), DrawPipeline::StandIn), "being built");
    // built now: a bind that resolved before has the stand-in (the second resolve that
    // `two_pass_of` makes finds the two passes – what recorded them with the stand-in)
    assert_eq!(pso_async::resolve_wait(standin), real_mesh);
    assert!(real::two_pass_of(standin).is_some());
    assert!(matches!(draw_pipeline(standin, true), DrawPipeline::StandIn), "resolved before the build finished");
    assert!(matches!(draw_pipeline(real_mesh, false), DrawPipeline::TwoPass(_)));
    assert_eq!(pso_async::resolve_wait(failed), failed);
    assert!(matches!(draw_pipeline(failed, false), DrawPipeline::Other), "a failed build's stand-in draws as before");
    assert!(matches!(draw_pipeline(native, false), DrawPipeline::Other));
    // a shared stand-in (`pso_standin::shell`): `resolve_wait` gives the driver pipeline behind it
    let (shell, driver) = (0x7E57_7005usize, 0x7E57_7006usize);
    pso_async::submit_lazy(shell, false, Box::new(|| 0), 0);
    pso_async::shared(shell, driver);
    assert!(matches!(draw_pipeline(driver, true), DrawPipeline::StandIn), "a shared stand-in being built");
    pso_async::released(shell);
    pso_async::released(standin);
    pso_async::released(failed);
    real::forget_pso_for_test(real_mesh);
    assert!(matches!(draw_pipeline(real_mesh, false), DrawPipeline::Other));
}

#[test]
fn direct_mesh_pso_selects_direct_pipeline_and_skips_direct_draw_or_unmatched_indirect() {
    #[repr(C)]
    struct FakeDmList {
        vt: *const usize,
        refs: AtomicUsize,
        set_graphics_rs_calls: AtomicUsize,
        execute_indirect_calls: AtomicUsize,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakeDmList)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*(this as *const FakeDmList)).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
    }
    unsafe extern "system" fn set_graphics_rs(this: *mut c_void, _rs: *mut c_void) {
        (*(this as *const FakeDmList)).set_graphics_rs_calls.fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "system" fn exec_indirect(
        this: *mut c_void,
        _sig: usize,
        _max: u32,
        _args: usize,
        _args_off: u64,
        _count_buf: usize,
        _count_off: u64,
    ) {
        (*(this as *const FakeDmList)).execute_indirect_calls.fetch_add(1, Ordering::Relaxed);
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[1] = add_ref as usize;
    orig_vt[2] = release as usize;
    orig_vt[30] = set_graphics_rs as usize;
    orig_vt[59] = exec_indirect as usize;
    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    let fake = Box::new(FakeDmList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        refs: AtomicUsize::new(1),
        set_graphics_rs_calls: AtomicUsize::new(0),
        execute_indirect_calls: AtomicUsize::new(0),
    });
    let list_ptr = &*fake as *const FakeDmList as *mut c_void;

    let dm_pso = 0x7250_D001usize;
    real::register_direct_mesh_for_test(dm_pso);
    assert!(matches!(draw_pipeline(dm_pso, false), DrawPipeline::DirectMesh));
    assert!(real::is_direct_mesh_exact(dm_pso));
    assert!(!real::is_translated_graphics(dm_pso));

    reset(list_ptr, 0x7250_D100, dm_pso);
    unsafe { set_graphics_root_signature(list_ptr, list_ptr); }

    let before = counts_snapshot();
    assert!(unsafe { graphics_bound(list_ptr) }.is_none(), "DirectMesh PSO must skip DrawInstanced");
    let after = counts_snapshot();
    assert!(after[DRAWS_SKIPPED] > before[DRAWS_SKIPPED]);
    assert_eq!(fake.set_graphics_rs_calls.load(Ordering::Relaxed), 0);

    let before = counts_snapshot();
    unsafe { execute_indirect(list_ptr, 0x7250_D0F0, 1, 0, 0, 0, 0); }
    let after = counts_snapshot();
    assert!(after[DRAWS_SKIPPED] > before[DRAWS_SKIPPED]);
    assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 0);

    // Even with a plain DispatchMesh command signature, non-UMA args fail closed rather than
    // dispatching unflattened 3D Indirect DispatchMesh arguments under DirectMesh.
    let dm_sig = 0x7250_D0F1usize;
    note_dispatch_mesh_signature(dm_sig, 0x7250_D0F2, 16, 4);
    let before = counts_snapshot();
    unsafe { execute_indirect(list_ptr, dm_sig, 1, 0x1000, 0, 0, 0); }
    let after = counts_snapshot();
    assert!(after[DRAWS_SKIPPED] > before[DRAWS_SKIPPED]);
    assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 0);
    forget_dispatch_mesh_signature(dm_sig);

    forget(list_ptr);
    list_x::clear_segment_state(list_ptr as usize);
    real::forget_pso_for_test(dm_pso);
    assert!(!real::is_direct_mesh_exact(dm_pso));
    assert!(matches!(draw_pipeline(dm_pso, false), DrawPipeline::Other));
}

static FAKE_DRAWS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn fake_draw_instanced(_this: *mut c_void, _v: u32, _i: u32, _sv: u32, _si: u32) {
    FAKE_DRAWS.fetch_add(1, Ordering::Relaxed);
}

/// A two-pass pipeline never reaches a PC call under the title's root signature: not an
/// ExecuteIndirect whose signature is not a noted DispatchMesh one, not a Draw. A draw with a
/// PC pipeline and no graphics root signature on the list is skipped too.
#[test]
fn a_two_pass_pipeline_or_a_list_without_a_root_signature_does_not_reach_the_pc_call() {
    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[12] = fake_draw_instanced as usize;
    orig_vt[25] = fake_set_pso as usize;
    orig_vt[30] = fake_noop_ptr as usize; // SetGraphicsRootSignature
    orig_vt[59] = fake_execute_indirect as usize;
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
    let list = &*fake as *const FakeAdoptedList as *mut c_void;
    let (mesh, native, rs, sig) = (0x7E57_8001usize, 0x7E57_8002usize, 0x7E57_8003usize, 0x7E57_80F0usize);
    real::register_two_pass_for_test(mesh, "MS");
    reset(list, 0x7E57_8100, mesh);
    unsafe {
        set_graphics_root_signature(list, rs as *mut c_void);
        let before = counts_snapshot();
        execute_indirect(list, sig, 1, 0, 0, 0, 0);
        assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 0, "a signature that is not a noted DispatchMesh one");
        draw_instanced(list, 3, 1, 0, 0);
        assert_eq!(FAKE_DRAWS.load(Ordering::Relaxed), 0, "a Draw with a mesh pipeline");
        assert!(counts_snapshot()[DRAWS_SKIPPED] >= before[DRAWS_SKIPPED] + 2);
        // a PC pipeline draws, with the title's root signature
        reset(list, 0x7E57_8100, native);
        set_graphics_root_signature(list, rs as *mut c_void);
        draw_instanced(list, 3, 1, 0, 0);
        execute_indirect(list, sig, 1, 0, 0, 0, 0);
        assert_eq!((FAKE_DRAWS.load(Ordering::Relaxed), fake.execute_indirect_calls.load(Ordering::Relaxed)), (1, 1));
        // … and without one (a reset clears it), not: it would run under what the list holds
        reset(list, 0x7E57_8100, native);
        draw_instanced(list, 3, 1, 0, 0);
        execute_indirect(list, sig, 1, 0, 0, 0, 0);
        assert_eq!((FAKE_DRAWS.load(Ordering::Relaxed), fake.execute_indirect_calls.load(Ordering::Relaxed)), (1, 1));
        // a dispatch signature does not need it
        note_indirect_signature(sig, IndirectSignatureInfo::new(true, false, None));
        execute_indirect(list, sig, 1, 0, 0, 0, 0);
        assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 2);
        note_indirect_signature(sig, IndirectSignatureInfo::default());
    }
    forget(list);
    real::forget_pso_for_test(mesh);
}

#[test]
fn execute_indirect_skips_failed_shared_console_compute_standin() {
    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[14] = fake_dispatch as usize;
    orig_vt[25] = fake_set_pso as usize;
    orig_vt[29] = fake_set_compute_rs as usize;
    orig_vt[41] = fake_set_compute_uav as usize;
    orig_vt[59] = fake_execute_indirect as usize;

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
    let list_ptr = &*fake as *const FakeAdoptedList as *mut c_void;

    // With shared stand-ins (`pso_standin::shell`), `dev_create_compute_pso` registers the
    // title-facing shell in `CONSOLE_COMPUTE`, while `pso_async::resolve_wait` returns the
    // shared driver pipeline when the background build fails.
    let shell_fail = 0x7210_0001usize;
    let shell_ok = 0x7210_0002usize;
    let shared_driver = 0x7210_0003usize;
    let pso_vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut real_ok_pso = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let real_ok = &mut real_ok_pso as *mut ResolutionPso as usize;
    let sig_dispatch = 0x7210_00F8usize;
    let sig_root_changing = 0x7210_00F0usize;
    note_indirect_signature(sig_dispatch, IndirectSignatureInfo::new(true, false, None));
    note_indirect_signature(sig_root_changing, IndirectSignatureInfo::new(false, true, None));

    pso_async::submit_lazy(shell_fail, true, Box::new(|| 0), 0);
    pso_async::shared(shell_fail, shared_driver);
    real::register_console_compute_for_test(shell_fail);

    pso_async::submit_lazy(
        shell_ok,
        true,
        Box::new(move || {
            real::register_translated_compute_for_test(real_ok);
            real_ok
        }),
        0,
    );
    pso_async::shared(shell_ok, shared_driver);
    real::register_console_compute_for_test(shell_ok);

    assert_eq!(pso_async::resolve_wait(shell_fail), shared_driver);
    assert!(!pso_async::is_pending(shell_fail));
    assert!(real::is_console_compute(shell_fail));
    assert!(!real::is_console_compute(shared_driver));

    // 1. Failed shared console compute stand-in with a Dispatch signature must be skipped,
    // never forwarded to PC ExecuteIndirect with the shared driver pipeline.
    reset(list_ptr, 0x7210_0100, shell_fail);
    let before = counts_snapshot();
    unsafe {
        execute_indirect(list_ptr, sig_dispatch, 1, 0, 0, 0, 0);
    }
    let after = counts_snapshot();
    assert_eq!(
        fake.execute_indirect_calls.load(Ordering::Relaxed),
        0,
        "failed shared console compute stand-in must not reach PC ExecuteIndirect"
    );
    assert!(after[DISPATCHES_SKIPPED] > before[DISPATCHES_SKIPPED]);

    // 2. Another shell sharing the same driver pipeline whose build succeeds still takes the
    // translated path (caught here by the root-changing guard rather than falling through to PC).
    reset(list_ptr, 0x7210_0100, shell_ok);
    unsafe {
        execute_indirect(list_ptr, sig_root_changing, 1, 0, 0, 0, 0);
    }
    assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 0);

    // 3. Releasing `shell_fail` forgets its `CONSOLE_COMPUTE` entry so a native PC compute
    // pipeline later allocated at the same address still reaches PC ExecuteIndirect.
    let _ = pso_async::released(shell_fail);
    real::forget_pso_for_test(shell_fail);
    assert!(!real::is_console_compute(shell_fail));
    reset(list_ptr, 0x7210_0100, shell_fail);
    unsafe {
        execute_indirect(list_ptr, sig_dispatch, 1, 0, 0, 0, 0);
    }
    assert_eq!(
        fake.execute_indirect_calls.load(Ordering::Relaxed),
        1,
        "native PC pipeline at a released shell's address must still reach PC ExecuteIndirect"
    );

    forget(list_ptr);
    note_indirect_signature(sig_dispatch, IndirectSignatureInfo::default());
    list_x::on_release(list_ptr as usize);
    let real_ok_owner = pso_async::released(shell_ok);
    real::forget_pso_for_test(shell_ok);
    real::forget_pso_for_test(real_ok);
    assert_eq!(real_ok_owner, real_ok);
    assert_eq!(unsafe { resolution_release(real_ok_owner as *mut c_void) }, 0);
}

#[test]
fn two_pass_pso_skips_direct_draw_and_unmatched_execute_indirect() {
    #[repr(C)]
    struct FakeTwoPassList {
        vt: *const usize,
        refs: AtomicUsize,
        set_graphics_rs_calls: AtomicUsize,
        execute_indirect_calls: AtomicUsize,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakeTwoPassList)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*(this as *const FakeTwoPassList)).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
    }
    unsafe extern "system" fn set_graphics_rs(this: *mut c_void, _rs: *mut c_void) {
        (*(this as *const FakeTwoPassList)).set_graphics_rs_calls.fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "system" fn exec_indirect(
        this: *mut c_void,
        _sig: usize,
        _max: u32,
        _args: usize,
        _args_off: u64,
        _count_buf: usize,
        _count_off: u64,
    ) {
        (*(this as *const FakeTwoPassList)).execute_indirect_calls.fetch_add(1, Ordering::Relaxed);
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[1] = add_ref as usize;
    orig_vt[2] = release as usize;
    orig_vt[30] = set_graphics_rs as usize;
    orig_vt[59] = exec_indirect as usize;

    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let fake = Box::new(FakeTwoPassList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        refs: AtomicUsize::new(1),
        set_graphics_rs_calls: AtomicUsize::new(0),
        execute_indirect_calls: AtomicUsize::new(0),
    });
    let list_ptr = &*fake as *const FakeTwoPassList as *mut c_void;

    // Register a finished two-pass GS/MS PSO behind an async stand-in (registered in TWO_PASS,
    // not TRANSLATED_GRAPHICS).
    let standin_tp = 0x7250_0001usize;
    let pso_vtable = [0usize, resolution_add_ref as usize, resolution_release as usize];
    let mut real_tp_pso = ResolutionPso { vtable: pso_vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let real_tp = &mut real_tp_pso as *mut ResolutionPso as usize;
    pso_async::submit(
        standin_tp,
        false,
        Box::new(move || {
            real::register_two_pass_for_test(real_tp, "GS");
            real_tp
        }),
    );
    assert_eq!(pso_async::resolve_wait(standin_tp), real_tp);
    assert!(real::two_pass_of(real_tp).is_some());
    assert!(!real::is_translated_graphics(real_tp));

    reset(list_ptr, 0x7250_0100, standin_tp);
    unsafe {
        // Seed a non-null title graphics RS so a fallthrough would visibly call SetGraphicsRootSignature.
        set_graphics_root_signature(list_ptr, list_ptr);
    }

    // 1. Direct draw (`graphics_bound`) must return None without binding the title's RS.
    let before = counts_snapshot();
    let bound = unsafe { graphics_bound(list_ptr) };
    let after = counts_snapshot();
    assert!(bound.is_none(), "two-pass MS/GS PSO must not fall through to PC DrawInstanced");
    assert!(after[DRAWS_SKIPPED] > before[DRAWS_SKIPPED]);
    assert_eq!(after[DRAWS_PC], before[DRAWS_PC]);
    assert_eq!(fake.set_graphics_rs_calls.load(Ordering::Relaxed), 0);

    // 2. Unmatched `ExecuteIndirect` must skip without binding the title's RS or calling PC ExecuteIndirect.
    let before = counts_snapshot();
    unsafe {
        execute_indirect(list_ptr, 0x7250_00F0, 1, 0, 0, 0, 0);
    }
    let after = counts_snapshot();
    assert!(after[DRAWS_SKIPPED] > before[DRAWS_SKIPPED]);
    assert_eq!(fake.set_graphics_rs_calls.load(Ordering::Relaxed), 0);
    assert_eq!(fake.execute_indirect_calls.load(Ordering::Relaxed), 0);

    forget(list_ptr);
    list_x::clear_segment_state(list_ptr as usize);
    let real_tp_owner = pso_async::released(standin_tp);
    real::forget_pso_for_test(real_tp);
    assert_eq!(real_tp_owner, real_tp);
    assert_eq!(unsafe { resolution_release(real_tp_owner as *mut c_void) }, 0);
    assert!(real::two_pass_of(real_tp).is_none());
}

#[test]
fn create_list_reset_and_clear_state_track_initial_pso_on_d3d12() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    if console_list::enabled() {
        return;
    }
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
        }
        let dev = dev.expect("D3D12 device");
        real::adopt(dev.as_raw(), real::Kind::Device);

        // Build two real PC compute PSOs from the inbox dummy CS bytecode.
        let mut ser = None;
        D3D12SerializeRootSignature(&D3D12_ROOT_SIGNATURE_DESC::default(), D3D_ROOT_SIGNATURE_VERSION_1, &mut ser, None).expect("serialize RS");
        let ser = ser.unwrap();
        let rs: ID3D12RootSignature = dev
            .CreateRootSignature(0, std::slice::from_raw_parts(ser.GetBufferPointer() as *const u8, ser.GetBufferSize()))
            .expect("CreateRootSignature");
        let cs = real::dummy_cs_bytecode();
        let make_pso = || -> ID3D12PipelineState {
            let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const c_void, BytecodeLength: cs.len() },
                ..Default::default()
            };
            let pso = dev.CreateComputePipelineState(&desc).expect("CreateComputePipelineState");
            std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
            pso
        };
        let pso1 = make_pso();
        let pso2 = make_pso();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");

        // Stand-in synthetic key backed by real `pso1` in pso_async: CreateCommandList must
        // resolve it via resolve_for_bind for PC D3D12 while tracking `standin` in `bind`.
        let standin = 0x7300_0001usize;
        let pso1_raw = pso1.as_raw() as usize;
        pso_async::submit(standin, true, Box::new(move || pso1_raw));
        assert_eq!(pso_async::resolve_wait(standin), pso1_raw);

        let mut raw_list: *mut c_void = std::ptr::null_mut();
        let iid = windows_sys::core::GUID::from_u128(0x5b160d0f_ac1b_4185_8ba8_b3ae42a5a455);
        let hr = device_x::create_command_list_pc(
            dev.as_raw(),
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT.0 as u32,
            alloc.as_raw() as usize,
            standin,
            &iid,
            &mut raw_list,
        );
        assert!(hr >= 0 && !raw_list.is_null(), "create_command_list_pc failed: {hr:#x}");
        let backing = title_list::backing(raw_list).expect("wrapped in title_list");
        assert_eq!(tracked_pso(backing), standin, "CreateCommandList must seed bind::State.pso");

        // ClearState(pso2) updates bind::State.pso to pso2 and clears root args.
        let rs_key = 0x7300_0010usize;
        console_list::note_root_signature(rs_key, &test_rts0_blob());
        set_compute_root_signature(backing, rs_key as *mut c_void);
        set_compute_root_constant(backing, 0, 0xABCD, 0);
        let cl = ID3D12GraphicsCommandList::from_raw_borrowed(&backing).unwrap();
        cl.ClearState(&pso2);
        assert_eq!(tracked_pso(backing), pso2.as_raw() as usize, "ClearState must update bind::State.pso");
        with(backing, |s| assert!(s.layout.is_none() && s.args.is_empty()));

        // ClearState(None) clears bind::State.pso to 0.
        cl.ClearState(None);
        assert_eq!(tracked_pso(backing), 0, "ClearState(None) must clear bind::State.pso");

        // Close + reset_x(alloc, pso2) updates bind::State.pso to pso2 and clears root args.
        set_graphics_root_signature(backing, rs_key as *mut c_void);
        set_graphics_root_constant(backing, 0, 0x1111, 0);
        cl.Close().expect("Close");
        let hr = list_x::reset_x(backing, alloc.as_raw() as usize, pso2.as_raw() as usize);
        assert!(hr >= 0, "reset_x failed: {hr:#x}");
        assert_eq!(tracked_pso(backing), pso2.as_raw() as usize, "Reset must update bind::State.pso");
        with(backing, |s| assert!(s.layout_gfx.is_none() && s.args_gfx.is_empty()));

        // Release the wrapped title list cleanly (calls bind::forget + list_x::on_release).
        let release_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(raw_list as *const *const usize)).add(2));
        assert_eq!(release_fn(raw_list), 0);
        let _ = pso_async::released(standin);
    }
}

#[test]
fn dispatch_mesh_signature_tracking_returns_companion_and_layout() {
    let sig = 0x7400_0001usize;
    let companion = 0x7400_0002usize;
    assert_eq!(dispatch_mesh_sig_of(sig), None);
    note_dispatch_mesh_signature(sig, companion, 28, 16);
    assert_eq!(
        dispatch_mesh_sig_of(sig),
        Some(DispatchMeshSig { companion_dispatch: companion, byte_stride: 28, mesh_offset: 16 })
    );
    DISPATCH_MESH_SIGS.lock().unwrap().as_mut().unwrap().remove(&sig);
    assert_eq!(dispatch_mesh_sig_of(sig), None);
}

/// A signature made at a freed mesh dispatch signature's address (`create_command_signature_x`
/// forgets every new one first) is not taken for a mesh dispatch with the old companion.
#[test]
fn a_signature_at_a_freed_mesh_signatures_address_has_no_companion() {
    let sig = 0x7400_0011usize;
    note_dispatch_mesh_signature(sig, 0x7400_0012, 16, 0);
    assert!(dispatch_mesh_sig_of(sig).is_some());
    forget_dispatch_mesh_signature(sig);
    assert_eq!(dispatch_mesh_sig_of(sig), None);
    // nothing noted: nothing to forget
    forget_dispatch_mesh_signature(0x7400_0013);
}

#[test]
fn two_pass_io_carries_the_unified_memory_base() {
    use crate::gpu::recomp::{IO_UMA_BASE_HI, KERNEL_SGPRS};
    let base = 0x4_0000_0000usize;
    for compute_pass in [true, false] {
        let io = two_pass_io(None, &[], 0x4_1234_5600, compute_pass, base, [0; 2]);
        assert_eq!(io.len(), KERNEL_SGPRS);
        assert_eq!(io[IO_UMA_BASE_HI], 4, "compute pass {compute_pass}");
    }
    let io = two_pass_io(None, &[], 0x4_1234_5600, true, base, [0; 2]);
    assert_eq!((io[8], io[9]), (0x1234_5600, 4));
}

/// The root views of a bind that lie in a GPU view are asked for with `ROOT_VIEW_BYTES` each
/// (their size is not known); constants that look like such an address, tables, null and
/// addresses elsewhere are not, and nothing is without view windows.
#[test]
fn root_views_in_a_gpu_view_are_wanted_with_their_bytes() {
    use crate::gpu::uma::{Uma, MAX_HEAP_WINDOWS, MAX_WINDOWS, VIEW_WINDOWS, WINDOW};
    let u = Uma::for_runtime_windows(16 << 20, 16 << 20, MAX_HEAP_WINDOWS).expect("16-window aperture");
    let span = view_span_of(&u);
    assert_eq!(span.1, (VIEW_WINDOWS * WINDOW) as u64);
    let g = u.view_reserve(1 << 20).expect("a GPU view") as u64;
    assert!(in_span(span, g) && in_span(span, span.0 + span.1 - 1));
    assert!(!in_span(span, span.0 - 1) && !in_span(span, span.0 + span.1) && !in_span(span, 0));
    let layout = Layout {
        params: vec![Param::Constants { at: 0, count: 2 }, Param::Descriptor { at: 8 }, Param::Table { at: 16 }, Param::Descriptor { at: 20 }, Param::Descriptor { at: 28 }, Param::Descriptor { at: 36 }],
        size: 44,
        ..Default::default()
    };
    let mut args = Vec::new();
    for q in [g + 0x200, g + 0x100] {
        args.extend_from_slice(&q.to_le_bytes());
    }
    args.extend_from_slice(&(g as u32).to_le_bytes());
    for q in [0x7_1234_0000u64, 0, g + 0x3_0000] {
        args.extend_from_slice(&q.to_le_bytes());
    }
    let wanted: Vec<(u64, u64)> = root_views_wanted(&layout, &args, span).collect();
    assert_eq!(wanted, vec![(g + 0x100, ROOT_VIEW_BYTES), (g + 0x3_0000, ROOT_VIEW_BYTES)]);
    assert_eq!(ROOT_VIEW_BYTES, 64 << 10);
    assert_eq!(root_views_wanted(&layout, &args, (0, 0)).count(), 0, "no view windows");
    let four = Uma::for_runtime_windows(16 << 20, 16 << 20, MAX_WINDOWS).expect("4-window aperture");
    assert_eq!(view_span_of(&four), (0, 0));
    assert_eq!(u.view_release(g as usize), Some(1 << 20));
}

/// A list a deferred split records into next (`inherit_for_split`) leaves the two-pass record
/// buffers and argument scratch of its previous recording to that recording's allocator, as
/// `reset` does: the GPU may still read them. (Buffers of a software device: no GPU work.)
#[test]
fn a_split_holds_the_previous_record_buffers_for_their_allocator() {
    let _warp_guard = lock_warp_tests();
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    let dev = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        dev.unwrap()
    };
    let (from, to) = (0x7600_0001usize as *mut c_void, 0x7600_0002usize as *mut c_void);
    let (old, new) = (0x7600_0010usize, 0x7600_0020usize);
    let record = unsafe { TwoPassBuf::make(&dev, 1 << 16, "record buffer") }.unwrap();
    let block = unsafe { TwoPassBuf::make(&dev, 1 << 16, "argument scratch") }.unwrap();
    let (buf, scratch) = (record.res.clone(), block.res.clone());
    with(to, |s| {
        s.allocator = old;
        s.res_buf = Some(record);
        s.scratch = Some((scratch.clone(), 1 << 16));
        s.res_retired.push(block);
        (s.scratch_used, s.scratch_taken) = (256, 1 << 16);
    });
    inherit_for_split(from, to, new);
    with(to, |s| {
        assert_eq!(s.allocator, new);
        assert!(s.res_buf.is_none() && s.res_retired.is_empty() && s.scratch.is_none(), "fresh buffers for the new recording");
        assert_eq!((s.scratch_used, s.scratch_taken), (0, 0));
    });
    let held: Vec<usize> = ALLOC_RES.lock().unwrap().as_mut().and_then(|m| m.remove(&old)).unwrap_or_default().iter().map(|b| b.res.as_raw() as usize).collect();
    assert_eq!(held.len(), 2, "the record buffer and the scratch block wait for the old allocator");
    assert!(held.contains(&(buf.as_raw() as usize)) && held.contains(&(scratch.as_raw() as usize)));
    forget(from);
    forget(to);
}

/// The title's last Release of an allocator gives back the two-pass buffers ended recordings
/// on it left (`alloc_pool::forget`), when nothing records on it and the GPU is done with it:
/// no Reset of it comes any more, and they stayed counted against `two_pass_cap`. Those of an
/// allocator a list still records on stay. (Buffers of a software device: no GPU work.)
#[test]
fn a_released_allocator_gives_back_its_two_pass_buffers() {
    let _warp_guard = lock_warp_tests();
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    let dev = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        dev.unwrap()
    };
    let key = dev.as_raw() as usize;
    let ids = Box::new([0u8; 4]);
    let (done, busy) = (ids.as_ptr() as usize, ids.as_ptr() as usize + 1);
    let (ended, recording) = (done + 2, done + 3);
    let ty = D3D12_COMMAND_LIST_TYPE_DIRECT.0;
    // a list recorded on `done` and is gone (never submitted); one still records on `busy`
    super::super::super::alloc_pool::created_on(ended, done, ty);
    super::super::super::alloc_pool::forget_list(ended);
    super::super::super::alloc_pool::created_on(recording, busy, ty);
    let a = unsafe { TwoPassBuf::make(&dev, 1 << 16, "record buffer") }.unwrap();
    let b = unsafe { TwoPassBuf::make(&dev, 1 << 16, "record buffer") }.unwrap();
    let (a_raw, b_raw) = (a.res.as_raw() as usize, b.res.as_raw() as usize);
    hold_res_until_reset(done, vec![a]);
    hold_res_until_reset(busy, vec![b]);
    unsafe {
        super::super::super::alloc_pool::forget(done);
        super::super::super::alloc_pool::forget(busy);
    }
    let held = |alloc: usize| -> Vec<usize> {
        ALLOC_RES.lock().unwrap().as_ref().and_then(|m| m.get(&alloc)).map_or(Vec::new(), |v| v.iter().map(|b| b.res.as_raw() as usize).collect())
    };
    let (held_done, held_busy) = (held(done), held(busy));
    let mut freed = Vec::new();
    while let Some(f) = FREE_RES.lock().unwrap().take(key, 0, u64::MAX) {
        freed.push(f.res.as_raw() as usize);
    }
    // (before the assertions: nothing of this test stays)
    let left = ALLOC_RES.lock().unwrap().as_mut().and_then(|m| m.remove(&busy));
    drop(left);
    super::super::super::alloc_pool::remove_busy_for_test(recording, busy);
    assert!(held_done.is_empty(), "the released allocator's buffers do not wait for a Reset that never comes");
    assert_eq!(freed, vec![a_raw], "they are kept for reuse");
    assert_eq!(held_busy, vec![b_raw], "a list still records on the other: its buffers stay");
}

/// Binds on UCL's ABI (`bind_abi`, both two-pass stages) take window 0 the same way: not
/// open on the GPU is refused, and so is shadowed memory without a buffer there (a null root
/// descriptor); unshadowed memory with none keeps going as before.
#[test]
fn binds_refuse_shadowed_memory_without_window_0() {
    assert!(first_window(None, false).is_err());
    assert!(first_window(Some(0), true).is_err());
    assert_eq!(first_window(Some(0), false), Ok(0));
    assert_eq!(first_window(Some(0x7_0000_0000), true), Ok(0x7_0000_0000));
}

/// The two passes get the addresses of the heaps set after their arguments, the view heap's
/// first, as `bind_abi`'s stages do (`console_list::with_heaps`): for the console's most
/// common mesh layout (three tables, a root view, two constants) the compute pass's s23 /
/// s24, the pixel shader's right after its arguments from s8.
#[test]
fn two_pass_heap_addresses_follow_the_arguments() {
    use crate::gpu::recomp::IO_UMA_BASE_HI;
    // RTS0 v2: three tables, a root SRV, two constants; the root signature's flags at 20
    let layout = |flags: u32| {
        let params = [(0u32, 0u32), (0, 0), (0, 0), (3, 0), (1, 2)];
        let n = params.len() as u32;
        let mut r = vec![2u32, n, 24, 0, 0, flags];
        for (k, &(ty, _)) in params.iter().enumerate() {
            r.extend([ty, 0, 24 + 12 * n + 12 * k as u32]);
        }
        for &(_, count) in &params {
            r.extend([0, 0, count]);
        }
        let blob: Vec<u8> = r.iter().flat_map(|w| w.to_le_bytes()).collect();
        console_list::layout_from_blob(&blob).unwrap()
    };
    let words = [0x11u32, 0x22, 0x33, 0x5000_0000, 0x7, 5, 6];
    let args: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let heaps = [0x6000_0000, 0x6381_0000];
    let io = |flags: u32, compute_pass: bool| two_pass_io(Some(&layout(flags)), &args, 0x4_0000_0200, compute_pass, 0x4_0000_0000, heaps);
    // the compute pass: table at s[8:9], arguments from s16, the heaps at s23 / s24
    let cs = io(0xC00, true);
    assert_eq!((cs[8], cs[9]), (0x200, 4));
    assert_eq!(&cs[16..23], &words);
    assert_eq!(&cs[23..26], &[0x6000_0000, 0x6381_0000, 0]);
    assert_eq!(cs[IO_UMA_BASE_HI], 4);
    assert_eq!(&io(0x800, true)[23..25], &[0x6381_0000, 0], "the sampler heap's alone");
    assert_eq!(&io(0x400, true)[23..25], &[0x6000_0000, 0], "the view heap's alone");
    assert_eq!(io(0, true)[23], 0, "no flags: no addresses");
    // the pixel shader: table at s[0:1], arguments from s8, the heaps after them
    let ps = io(0xC00, false);
    assert_eq!((ps[0], ps[1]), (0x200, 4));
    assert_eq!(&ps[8..15], &words);
    assert_eq!(&ps[15..18], &[0x6000_0000, 0x6381_0000, 0]);
    assert_eq!(io(0, false)[15], 0, "no flags: no addresses");
}

#[test]
fn two_pass_groups_stay_inside_the_record_buffer() {
    // #304's transform record: 11 908 dwords
    let record = 11_908 * 4;
    assert_eq!(record_groups(32 << 20, record, 1), 704);
    assert_eq!(record_groups(128 << 20, record, 1), 2817);
    // the mesh pass's groups, `split` a record, all in X
    assert_eq!(record_groups(1 << 30, 64, 7), 65_535 / 7);
    assert_eq!(record_groups(1 << 20, 2 << 20, 1), 0);
}

/// Every root view the argument pass's program declares (u0..u4) gets an address, even when
/// feedback or count is absent: missing slots fall back to the constants buffer rather than 0.
#[test]
fn the_argument_pass_names_a_buffer_in_every_view_it_declares() {
    for register in ["u0", "u1", "u2", "u3", "u4"] {
        assert!(SCALE_ARGS_HLSL.contains(&format!("register({register})")), "{register}");
    }
    assert!(!SCALE_ARGS_HLSL.contains("register(u5)"));
    let with_both = scale_views(0x1000, Some(0x5000), 0x2000, 0x3000, Some(0x4000));
    assert_eq!(with_both, [(0, 0x1000), (1, 0x5000), (2, 0x2000), (3, 0x3000), (4, 0x4000)]);
    let without = scale_views(0x1000, None, 0x2000, 0x3000, None);
    assert_eq!(without, [(0, 0x1000), (1, 0x1000), (2, 0x2000), (3, 0x3000), (4, 0x1000)]);
    assert!(without.iter().all(|&(_, va)| va != 0));
}

/// `SCALE_ARGS_HLSL` on `commands` (dwords each, the DispatchMesh argument at dword 1):
/// the compute pass's and the mesh pass's commands.
fn scale_args(commands: &[[u32; 4]], split: u32, cap: u32) -> Option<(Vec<[u32; 4]>, Vec<[u32; 4]>)> {
    scale_args_counted(commands, split, cap, None)
}

/// `scale_args` with a count buffer holding `count`
fn scale_args_counted(commands: &[[u32; 4]], split: u32, cap: u32, count: Option<u32>) -> Option<(Vec<[u32; 4]>, Vec<[u32; 4]>)> {
    use crate::gpu::recomp::runner;
    if runner::adapter().is_err() {
        runner::skip_test("no GPU");
        return None;
    }
    let (compute, mesh, draws) = scale_args_drawn(commands, split, cap, count, 0);
    assert!(draws.iter().all(|d| *d == [0xDEAD; 4]), "no Draws without vertices: {draws:?}");
    Some((compute, mesh))
}

/// `scale_args_counted` with the `vertices` of a record: the Draws too.
#[allow(clippy::type_complexity)]
fn scale_args_drawn(commands: &[[u32; 4]], split: u32, cap: u32, count: Option<u32>, vertices: u32) -> (Vec<[u32; 4]>, Vec<[u32; 4]>, Vec<[u32; 4]>) {
    use crate::gpu::recomp::runner;
    let dxil = crate::gpu::recomp::dxc::compile(SCALE_ARGS_HLSL, "main", "cs_6_6", &[]).unwrap();
    let n = commands.len();
    let (src, dst) = (0u32, 256u32);
    let mut mem: Vec<u32> = commands.iter().flatten().copied().collect();
    mem.resize(64 + 3 * 4 * n, 0xDEAD);
    // the count at dword 60 (u4 is the same memory in the runner)
    assert!(4 * n <= 60);
    mem[60] = count.unwrap_or(0);
    let io = [n as u32, 16, 4, split, cap, src, dst, count.is_some() as u32, 240, 0, vertices];
    let out = runner::dispatch(&dxil, [(n as u32).div_ceil(64), 1, 1], &io, &mem).unwrap();
    let cmd = |k: usize| [out[64 + 4 * k], out[65 + 4 * k], out[66 + 4 * k], out[67 + 4 * k]];
    ((0..n).map(cmd).collect(), (n..2 * n).map(cmd).collect(), (2 * n..3 * n).map(cmd).collect())
}

/// `TwoPassDraw::Vertices`: each command's Draw has an instance a group with a record, none
/// past the count or with a zero dimension, and the compute pass's commands are as without.
#[test]
fn gpu_indirect_two_pass_draws_have_an_instance_a_record() {
    use crate::gpu::recomp::runner;
    if runner::adapter().is_err() {
        runner::skip_test("no GPU");
        return;
    }
    let commands = [[1, 3, 1, 1], [2, 100, 100, 1], [3, 2, 3, 4], [4, 5, 0, 2], [5, 4, 1, 1]];
    let (compute, mesh, draws) = scale_args_drawn(&commands, 1, 1000, Some(4), 384);
    assert_eq!(draws, [[384, 3, 0, 0], [384, 1000, 0, 0], [384, 24, 0, 0], [384, 0, 0, 0], [384, 0, 0, 0]]);
    assert_eq!(compute, [[1, 3, 1, 1], [2, 1000, 1, 1], [3, 24, 1, 1], [4, 0, 1, 1], [5, 0, 1, 1]]);
    assert_eq!(mesh, compute);
}

#[test]
fn gpu_indirect_two_pass_groups_stay_inside_the_record_buffer() {
    let Some((compute, mesh)) = scale_args(&[[7, 100, 1, 1], [8, 3, 1, 1], [9, 0, 1, 1]], 2, 10) else { return };
    assert_eq!(compute, [[7, 10, 1, 1], [8, 3, 1, 1], [9, 0, 1, 1]]);
    assert_eq!(mesh, [[7, 20, 1, 1], [8, 6, 1, 1], [9, 0, 1, 1]]);
}

#[test]
fn gpu_indirect_two_pass_groups_go_in_x() {
    let commands = [[1, 1, 2, 1], [2, 2, 3, 4], [3, 300, 300, 1], [4, 5, 0, 2], [5, 70_000, 70_000, 70_000], [6, 1000, 1, 1], [7, 5000, 1, 1], [8, 5000, 1, 0]];
    let Some((compute, mesh)) = scale_args(&commands, 3, 1000) else { return };
    assert_eq!(compute, [[1, 2, 1, 1], [2, 24, 1, 1], [3, 1000, 1, 1], [4, 0, 1, 1], [5, 1000, 1, 1], [6, 1000, 1, 1], [7, 1000, 1, 1], [8, 0, 1, 1]]);
    assert_eq!(mesh, [[1, 6, 1, 1], [2, 72, 1, 1], [3, 3000, 1, 1], [4, 0, 1, 1], [5, 3000, 1, 1], [6, 3000, 1, 1], [7, 3000, 1, 1], [8, 0, 1, 1]]);
}

/// Freed two-pass buffers are kept, many of one size too (a frame of recordings hands back
/// tens of 32 MiB ones, and the next takes them again), up to the cap in bytes, oldest let go
/// first; one no recording took for `FREE_RES_IDLE` goes.
#[test]
fn freed_two_pass_buffers_kept_for_reuse_are_capped() {
    use std::time::{Duration, Instant};
    let t = Instant::now();
    let mib = 1u64 << 20;
    let mut p: FreePool<u32> = FreePool::new(1 << 30);
    for k in 0..32 {
        assert!(p.put(t, 32 * mib, 7, k).is_empty(), "32 x 32 MiB fit 1 GiB");
    }
    assert_eq!(p.bytes, 1 << 30);
    assert_eq!(p.put(t, mib, 7, 99), vec![0], "past the cap the oldest goes");
    assert_eq!(p.bytes, (1 << 30) - 31 * mib);
    // nothing is idle yet; then all of them are
    assert!(p.take_idle(t + Duration::from_millis(1999), FREE_RES_IDLE).is_empty());
    assert_eq!(p.take_idle(t + FREE_RES_IDLE, FREE_RES_IDLE).len(), 32);
    assert_eq!((p.bytes, p.free.len()), (0, 0));

    // Pressure drain reclaims everything immediately regardless of age.
    assert!(p.put(t, 16 * mib, 7, 1).is_empty());
    assert!(p.put(t, 32 * mib, 7, 2).is_empty());
    let (drained, freed) = p.drain_all();
    assert_eq!(drained, vec![1, 2]);
    assert_eq!(freed, 48 * mib);
    assert_eq!((p.bytes, p.free.len()), (0, 0));
}

/// With `UCL_TWO_PASS_KEEP` an idle buffer outlives frames that take longer than
/// `FREE_RES_IDLE`: it goes once that many presents have passed as well, or after 30 s with none.
/// Without it (0) it goes after 2 s.
#[test]
fn idle_two_pass_buffers_are_kept_for_presents() {
    use std::time::{Duration, Instant};
    assert_eq!((keep_from(None), keep_from(Some("8")), keep_from(Some(" 3 ")), keep_from(Some("x"))), (0, 8, 3, 0));
    let t = Instant::now();
    let mut p: FreePool<u32> = FreePool::new(1 << 30);
    (p.presents, p.keep) = (100, 2);
    p.put(t, 1, 7, 1);
    p.presents = 101;
    p.put(t + Duration::from_secs(4), 1, 7, 2);
    let idle = |p: &mut FreePool<u32>, s: u64| p.take_idle(t + Duration::from_secs(s), FREE_RES_IDLE);
    assert!(idle(&mut p, 8).is_empty(), "8 s, one present");
    p.presents = 102;
    assert!(p.take_idle(t + Duration::from_millis(1999), FREE_RES_IDLE).is_empty(), "two presents, not 2 s");
    assert_eq!(idle(&mut p, 9), vec![1], "two presents and 2 s");
    assert!(idle(&mut p, 33).is_empty(), "29 s, one present");
    assert_eq!(idle(&mut p, 34), vec![2], "30 s");
    p.keep = 0;
    p.put(t, 1, 7, 3);
    assert_eq!(idle(&mut p, 2), vec![3], "no presents asked for: 2 s alone");
    // the byte cap does not wait for presents
    (p.keep, p.cap) = (8, 1);
    p.put(t, 1, 7, 4);
    assert_eq!(p.put(t, 1, 7, 5), vec![4]);
}

/// Buffers the pool lets go, idle ones and those that make room under the cap, count as gone at
/// once, and the late-release thread releases them, not the recording's; under memory pressure
/// (`drain_free_res`) they are gone on return, the idle ones too that go for a finished batch.
#[test]
fn two_pass_buffers_let_go_are_released_by_the_late_release_thread() {
    #[repr(C)]
    struct Fake {
        vt: *const usize,
        refs: std::sync::atomic::AtomicU32,
        by: Mutex<Option<std::thread::ThreadId>>,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const Fake)).refs.fetch_add(1, Ordering::SeqCst) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let f = &*(this as *const Fake);
        let mut by = f.by.lock().unwrap();
        let n = f.refs.fetch_sub(1, Ordering::SeqCst) - 1;
        if n == 0 {
            *by = Some(std::thread::current().id());
        }
        n
    }
    let _warp_guard = lock_warp_tests();
    let vt = [0usize, add_ref as usize, release as usize];
    let fake = || Box::new(Fake { vt: vt.as_ptr(), refs: std::sync::atomic::AtomicU32::new(1), by: Mutex::new(None) });
    let buf = |f: &Fake| {
        TWO_PASS[TP_ALIVE].fetch_add(4096, Ordering::Relaxed);
        TwoPassBuf { res: unsafe { ID3D12Resource::from_raw(f as *const Fake as *mut c_void) }, bytes: 4096, dev: f as *const Fake as usize, id: 0, path: None }
    };
    drop(FREE_RES.lock().unwrap().drain_all());
    let by_the_thread = |f: &Fake| {
        let start = std::time::Instant::now();
        while f.by.lock().unwrap().is_none() {
            assert!(start.elapsed() < std::time::Duration::from_secs(10));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_ne!(*f.by.lock().unwrap(), Some(std::thread::current().id()));
    };
    let put_idle = |f: &Fake| {
        let b = buf(f);
        let mut free = FREE_RES.lock().unwrap();
        free.put(std::time::Instant::now() - FREE_RES_LATEST, 4096, b.dev, b);
        free.free.sort_by_key(|e| e.0);
    };
    let gone = TWO_PASS[TP_GONE].load(Ordering::Relaxed);

    // idle in the pool: the next look at it lets it go
    let idle = fake();
    put_idle(&idle);
    assert!(take_free(&*idle as *const Fake as usize, 0, u64::MAX).is_none());
    assert!(TWO_PASS[TP_GONE].load(Ordering::Relaxed) > gone, "counted at once");
    by_the_thread(&idle);

    let (kept, idle, finished) = (fake(), fake(), fake());
    let b = buf(&kept);
    FREE_RES.lock().unwrap().put(std::time::Instant::now(), 4096, b.dev, b);
    put_idle(&idle);
    FENCED_RES.lock().unwrap().push_back(FencedBatch { marks: vec![(make_test_fence(1).0, 1)], bytes: 4096, bufs: vec![buf(&finished)] });
    FENCED_BYTES.fetch_add(4096, Ordering::Release);
    assert!(drain_free_res(None) >= 4096);
    for f in [&kept, &idle, &finished] {
        assert!(f.by.lock().unwrap().is_some(), "gone on return");
    }

    // at the cap: the oldest goes for a new one
    let Some(dev) = warp_device_for_test() else { return };
    let oldest = fake();
    let b = buf(&oldest);
    FREE_RES.lock().unwrap().put(std::time::Instant::now(), 4096, b.dev, b);
    let start = std::time::Instant::now();
    while !FREE_RES.lock().unwrap().free.is_empty() {
        // (again if another test made a buffer meanwhile: then that one takes the room)
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
        let cap = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed);
        unsafe { TwoPassBuf::try_make_with_cap(&dev, 4096, "record buffer", cap) }.unwrap();
    }
    by_the_thread(&oldest);
}

/// Two-pass buffers alive stay within the cap: one that would pass it is not counted (and not
/// made), and freed ones go first to make room for it, oldest first, as many as it takes –
/// none when all of them cannot make it (the draw is skipped anyway, and the next recordings
/// can still take them).
#[test]
fn two_pass_buffers_alive_stay_within_the_cap() {
    use std::time::Instant;
    let mib = 1u64 << 20;
    let alive = AtomicU64::new(0);
    assert!(reserve(&alive, 32 * mib, 64 * mib));
    assert!(reserve(&alive, 32 * mib, 64 * mib), "up to the cap itself");
    assert!(!reserve(&alive, mib, 64 * mib));
    assert_eq!(alive.load(Ordering::Relaxed), 64 * mib, "a refused one is not counted");
    assert!(!reserve(&AtomicU64::new(u64::MAX), 1, u64::MAX), "no wrap");
    // room from the free ones
    let t = Instant::now();
    let mut p: FreePool<&str> = FreePool::new(1 << 30);
    p.put(t, 4 * mib, 1, "4");
    p.put(t, 32 * mib, 2, "32");
    p.put(t, mib, 1, "1");
    assert_eq!(p.take_room(0), Some(vec![]));
    assert_eq!(p.take_room(5 * mib), Some(vec!["4", "32"]));
    assert_eq!(p.bytes, mib);
    assert_eq!(p.take_room(64 * mib), None, "they cannot make the room: none go");
    assert_eq!((p.bytes, p.free.len()), (mib, 1));
    assert_eq!(p.take_room(mib), Some(vec!["1"]), "all there are, when they make it");
    assert_eq!((p.bytes, p.free.len()), (0, 0));
    assert!(two_pass_cap() > 0);
}

/// A recording takes the smallest freed buffer that is large enough, of its device and within
/// its bound, the one handed back last of those: a large one stays for a large need, and the
/// spare ones of a size grow old.
#[test]
fn a_recording_takes_the_smallest_freed_buffer_that_fits() {
    use std::time::{Duration, Instant};
    let t = Instant::now();
    let mib = 1u64 << 20;
    let mut p: FreePool<&str> = FreePool::new(1 << 30);
    p.put(t, 32 * mib, 1, "32 a");
    p.put(t, 4 * mib, 1, "4 a");
    p.put(t + Duration::from_millis(10), 4 * mib, 1, "4 b");
    p.put(t, mib, 2, "1 other device");
    assert_eq!(p.take(1, mib, u64::MAX), Some("4 b"));
    assert_eq!(p.take(1, 8 * mib, 16 * mib), None, "the 32 MiB one is past the bound");
    assert_eq!(p.take(1, 8 * mib, u64::MAX), Some("32 a"));
    assert_eq!(p.take(1, mib, u64::MAX), Some("4 a"));
    assert_eq!(p.take(1, 0, u64::MAX), None);
    assert_eq!(p.take(2, 0, u64::MAX), Some("1 other device"));
    assert_eq!(p.bytes, 0);
}

/// Record buffers come in half-step sizes from 256 KiB, and a draw has at least as many
/// groups as before: none drops groups it drew under power-of-two MiB buckets. Cold
/// ExecuteIndirect starts at full `indirect_record_need` (no cold clamping) before shrinking
/// on feedback.
#[test]
fn two_pass_record_buffers_fit_what_their_draws_need() {
    let kib = 1u64 << 10;
    let mib = 1u64 << 20;
    assert_eq!(record_buffer_bytes(0), 256 * kib);
    assert_eq!(record_buffer_bytes(2 * 47_632), 256 * kib, "a DispatchMesh of two groups of #304's record");
    assert_eq!(record_buffer_bytes(256 * kib + 1), 384 * kib);
    assert_eq!(record_buffer_bytes(384 * kib + 1), 512 * kib);
    assert_eq!(record_buffer_bytes(mib + 1), 1536 * kib);
    assert_eq!(record_buffer_bytes(130 * 47_632), 6 * mib);
    assert_eq!(record_buffer_bytes(32 * mib), 32 * mib);
    assert_eq!(record_buffer_bytes(1 << 40), 128 * mib);
    let before = |need: u64| need.max(4 << 20).next_multiple_of(1 << 20).min(128 << 20);
    for record in [64u64, 500, 4_096, 47_632, 300_000, 3 << 20, 200 << 20] {
        for split in [1u32, 2, 4, 7] {
            for groups in [1u32, 2, 8, 52, 92, 130, 704, 2_817, 9_000, 65_535] {
                let need = groups as u64 * record;
                let old = groups.min(record_groups(before(need), record, split));
                let new = groups.min(record_groups(record_buffer_bytes(need), record, split));
                assert!(new >= old, "{groups} groups of {record} B, split {split}: {new} < {old}");
            }
            let ei = record_buffer_bytes(indirect_record_need(record, split));
            assert!(ei <= 32 * mib);
            assert_eq!(record_groups(ei, record, split), record_groups(32 * mib, record, split), "{record} B, split {split}");
        }
    }
    assert_eq!(indirect_record_need(64, 1), 65_535 * 64, "small records: their groups in X bound it");
    assert_eq!(record_buffer_bytes(indirect_record_need(64, 1)), 4 * mib);
    assert_eq!(indirect_record_need(47_632, 1), 32 * mib);
    assert_eq!(indirect_record_need_hint(47_632, 1, None), 32 * mib);
    assert_eq!(indirect_record_need_hint(64, 1, None), 65_535 * 64);
    assert_eq!(indirect_record_need_hint(6 * mib, 1, None), 32 * mib);
    assert_eq!(indirect_record_need_hint(47_632, 1, Some(0)), RECORD_MIN);
    assert_eq!(record_buffer_bytes(indirect_record_need_hint(47_632, 1, Some(1))), 256 * kib);
    assert_eq!(record_buffer_bytes(indirect_record_need_hint(47_632, 1, Some(10))), 1 * mib);
}

/// Without `UCL_TWO_PASS_BATCH` a two-pass draw records what it did before: each command's
/// compute pass and mesh pass (`two_pass_steps`), a UAV barrier on the records after each.
#[test]
fn whole_two_pass_records_keep_a_barrier_after_every_pass() {
    for commands in 1..5u32 {
        let before: Vec<TwoPassStep> = two_pass_steps(commands).flat_map(|(k, compute)| [TwoPassStep::Pass { k, compute, region: WHOLE }, TwoPassStep::Barrier]).collect();
        assert_eq!(two_pass_plan(commands, Records::Whole, None), before, "{commands} commands");
        // (after a batched draw left a mesh pass reading: a barrier first)
        assert_eq!(two_pass_plan(commands, Records::Whole, Some(HALF_1))[1..], before[..]);
        assert_eq!(two_pass_plan(commands, Records::Whole, Some(HALF_1))[0], TwoPassStep::Barrier);
    }
    // a whole draw leaves nothing open
    let open = two_pass_plan(3, Records::Whole, None).into_iter().fold(None, open_after);
    assert_eq!(open, None);
}

/// Consecutive draws with records in halves: every compute pass and the barrier after it,
/// then its mesh pass on the same region, and no barrier after a mesh pass – half the
/// barriers of whole records, for DispatchMesh (one command) and ExecuteIndirect alike.
#[test]
fn two_pass_records_in_halves_record_half_the_barriers() {
    let barriers = |plans: &[Vec<TwoPassStep>]| plans.iter().flatten().filter(|s| **s == TwoPassStep::Barrier).count();
    for (draws, commands) in [(8usize, 1u32), (5, 3), (1, 4)] {
        let mut open = None;
        let mut plans = Vec::new();
        for _ in 0..draws {
            let plan = two_pass_plan(commands, Records::Halves, open);
            open = plan.iter().copied().fold(open, open_after);
            plans.push(plan);
        }
        assert_eq!(barriers(&plans), draws * commands as usize, "{draws} draws of {commands}");
        let whole: Vec<_> = (0..draws).map(|_| two_pass_plan(commands, Records::Whole, None)).collect();
        assert_eq!(barriers(&whole), 2 * draws * commands as usize);
        // each command: its compute pass, a barrier, its mesh pass on the same region
        for plan in &plans {
            for k in 0..commands {
                let at = plan.iter().position(|s| matches!(s, TwoPassStep::Pass { k: c, compute: true, .. } if *c == k)).unwrap();
                let TwoPassStep::Pass { region, .. } = plan[at] else { unreachable!() };
                assert_eq!(plan[at + 1], TwoPassStep::Barrier);
                assert_eq!(plan[at + 2], TwoPassStep::Pass { k, compute: false, region });
                assert!(region == HALF_0 || region == HALF_1);
            }
        }
    }
}

/// Whatever the order of draws with records in halves or whole, of one or more commands, no
/// compute pass writes a region a mesh pass may still be reading (no barrier between), and
/// every mesh pass reads records its compute pass wrote before a barrier.
#[test]
fn two_pass_draws_never_write_records_a_mesh_pass_still_reads() {
    // (records, commands) of each draw: every sequence of three of these
    let kinds = [(Records::Halves, 1u32), (Records::Halves, 2), (Records::Halves, 3), (Records::Whole, 1), (Records::Whole, 2)];
    for a in kinds {
        for b in kinds {
            for c in kinds {
                let (mut reading, mut writing, mut open) = (0u8, 0u8, None);
                for (records, commands) in [a, b, c, a] {
                    let mut wrote = HashMap::new();
                    for step in two_pass_plan(commands, records, open) {
                        match step {
                            TwoPassStep::Barrier => (reading, writing) = (0, 0),
                            TwoPassStep::Pass { k, compute: true, region } => {
                                assert_eq!(region & reading, 0, "{a:?} {b:?} {c:?}: a compute pass writes records a mesh pass reads");
                                writing |= region;
                                wrote.insert(k, region);
                            }
                            TwoPassStep::Pass { k, compute: false, region } => {
                                assert_eq!(region & writing, 0, "{a:?} {b:?} {c:?}: a mesh pass reads records still being written");
                                assert_eq!(wrote.get(&k), Some(&region), "the mesh pass reads its own compute pass's records");
                                reading |= region;
                            }
                        }
                        open = open_after(open, step);
                        assert_eq!(open.unwrap_or(0), reading, "what is kept for the next draw");
                    }
                }
            }
        }
    }
}

/// A record buffer in halves is twice the one the draw would have had whole, so each half
/// has as many groups with a record; past `RECORD_MAX`, or without `UCL_TWO_PASS_BATCH`,
/// the draw takes the whole buffer as before.
#[test]
fn two_pass_record_halves_hold_what_the_whole_buffer_held() {
    let mib = 1u64 << 20;
    assert_eq!(halves_bytes(0, true), Some(2 * RECORD_MIN));
    assert_eq!(halves_bytes(32 * mib, true), Some(64 * mib));
    assert_eq!(halves_bytes(64 * mib, true), Some(128 * mib));
    assert_eq!(halves_bytes(64 * mib + 1, true), None);
    assert_eq!(halves_bytes(32 * mib, false), None);
    for record in [64u64, 500, 4_096, 47_632, 300_000] {
        for split in [1u32, 2, 7] {
            let need = indirect_record_need(record, split);
            let half = halves_bytes(need, true).unwrap() / 2;
            assert_eq!(record_groups(half, record, split), record_groups(record_buffer_bytes(need), record, split), "{record} B, split {split}");
            for groups in [1u64, 92, 2_817, 9_000] {
                let need = groups * record;
                if let Some(both) = halves_bytes(need, true) {
                    assert!(record_groups(both / 2, record, split) >= record_groups(record_buffer_bytes(need), record, split));
                }
            }
        }
    }
}

/// An ExecuteIndirect's argument block is in COMMON before its first rewrite; with
/// `UCL_TWO_PASS_BATCH` the next rewrite into it takes it from INDIRECT_ARGUMENT.
#[test]
fn the_argument_block_is_taken_from_the_state_it_was_left_in() {
    assert_eq!(scratch_state(false), D3D12_RESOURCE_STATE_COMMON);
    assert_eq!(scratch_state(true), D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    let list = 0x7500_0011usize as *mut c_void;
    assert!(!with(list, |s| s.scratch_in_args), "a new recording's block has not been used");
    with(list, |s| (s.scratch_in_args, s.record_open) = (true, Some(HALF_0)));
    reset(list, 0, 0);
    assert_eq!(with(list, |s| (s.scratch_in_args, s.record_open)), (false, None), "the next recording takes fresh buffers");
    forget(list);
}

#[test]
fn gpu_two_pass_argument_scratch_is_shared_and_capped() {
    let _warp_guard = lock_warp_tests();
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
        crate::gpu::recomp::runner::skip_test("no GPU");
        return;
    }
    let dev = dev.unwrap();
    let list = 0x7500_0001usize as *mut c_void;
    unsafe {
        // small rewrites share one block
        let (a, at_a) = scratch_args(list, &dev, 100).unwrap();
        // (a rewrite left it in INDIRECT_ARGUMENT, `two_pass_batch`)
        with(list, |s| s.scratch_in_args = true);
        let (b, at_b) = scratch_args(list, &dev, 300).unwrap();
        assert_eq!((a.as_raw(), at_a), (b.as_raw(), 0));
        assert_eq!(at_b, 256);
        assert!(with(list, |s| s.scratch_in_args), "the same block: in the state it was left in");
        // a recording takes at most SCRATCH_CAP of blocks
        let mut taken = 1;
        while scratch_args(list, &dev, SCRATCH_BLOCK).is_ok() {
            taken += 1;
            assert!(taken <= SCRATCH_CAP / SCRATCH_BLOCK, "past the cap");
            assert!(!with(list, |s| s.scratch_in_args), "a new block is in COMMON");
        }
        assert!(with(list, |s| s.scratch_taken) <= SCRATCH_CAP);
        // the next recording starts again
        reset(list, 0, 0);
        assert!(scratch_args(list, &dev, SCRATCH_BLOCK).is_ok());
    }
    forget(list);
}

#[test]
fn gpu_indirect_two_pass_commands_past_the_count_get_no_groups() {
    let commands = [[1, 3, 1, 1], [2, 2, 1, 1], [3, 4, 1, 1]];
    let Some((compute, mesh)) = scale_args_counted(&commands, 2, 1000, Some(2)) else { return };
    assert_eq!(compute, [[1, 3, 1, 1], [2, 2, 1, 1], [3, 0, 1, 1]]);
    assert_eq!(mesh, [[1, 6, 1, 1], [2, 4, 1, 1], [3, 0, 1, 1]]);
    let Some((compute, _)) = scale_args_counted(&commands, 2, 1000, Some(7)) else { return };
    assert_eq!(compute, [[1, 3, 1, 1], [2, 2, 1, 1], [3, 4, 1, 1]]);
}

/// Commands of two-pass draws run in `two_pass_plan` order on the GPU (`run_two_pass_plan`),
/// with records whole and in halves (`UCL_TWO_PASS_BATCH`), with stand-ins for the two passes:
/// the "compute pass" writes each group's record (from the start of its region) with its
/// command's constant, the "mesh pass" copies the records it reads out by command. One draw of
/// three commands, then three draws of one, each mesh pass with no barrier after it in halves.
#[test]
fn gpu_two_pass_indirect_commands_keep_their_own_records() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
        crate::gpu::recomp::runner::skip_test("no GPU");
        return;
    }
    let dev = dev.unwrap();
    gpu_two_pass_records(&dev, Records::Whole);
    gpu_two_pass_records(&dev, Records::Halves);
}

fn gpu_two_pass_records(dev: &ID3D12Device, records: Records) {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    let src = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint v; };
RWByteAddressBuffer rec : register(u0);
RWByteAddressBuffer o : register(u1);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void cs(uint3 g : SV_GroupID) { rec.Store(g.x * 4u, v); }
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void ms(uint3 g : SV_GroupID) { o.Store((v * 16u + g.x) * 4u, rec.Load(g.x * 4u)); }
"#;
    // (constant, groups) of each command
    let commands = [(1u32, 3u32), (2, 2), (3, 4), (4, 1), (5, 4), (6, 2)];
    unsafe {
        let cs = crate::gpu::recomp::dxc::compile(src, "cs", "cs_6_6", &[]).unwrap();
        let ms = crate::gpu::recomp::dxc::compile(src, "ms", "cs_6_6", &[]).unwrap();
        let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &cs).unwrap();
        let pso = |dxil: &[u8]| -> ID3D12PipelineState {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&rs),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
                ..Default::default()
            };
            dev.CreateComputePipelineState(&desc).unwrap()
        };
        let (pass1, pass2) = (pso(&cs), pso(&ms));
        let args = [
            D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 { Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 { RootParameterIndex: 0, DestOffsetIn32BitValues: 0, Num32BitValuesToSet: 1 } },
            },
            D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() },
        ];
        let mut sig: Option<ID3D12CommandSignature> = None;
        dev.CreateCommandSignature(&D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 16, NumArgumentDescs: 2, pArgumentDescs: args.as_ptr(), NodeMask: 0 }, &rs, &mut sig).unwrap();
        let sig = sig.unwrap();
        let buffer = |bytes: u64, cpu: bool| -> ID3D12Resource {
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
            let heap = if cpu {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() }
            } else {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
            };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            r.unwrap()
        };
        let (indirect, rec, out) = (buffer(256, true), buffer(256, false), buffer(1024, true));
        let map = |b: &ID3D12Resource| -> *mut u32 {
            let mut p = std::ptr::null_mut();
            b.Map(0, None, Some(&mut p)).unwrap();
            p as *mut u32
        };
        let (a, o) = (map(&indirect), map(&out));
        for (k, &(v, x)) in commands.iter().enumerate() {
            std::ptr::copy_nonoverlapping([v, x, 1, 1].as_ptr(), a.add(4 * k), 4);
        }
        std::ptr::write_bytes(o, 0, 256);
        let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
        let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, &pass1).unwrap();
        emit_transition(&list, &indirect, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        list.SetComputeRootSignature(&rs);
        list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
        // (the recording's state: a key of its own)
        let this = 0x7500_0021usize as *mut c_void;
        let draws: [&[u64]; 4] = [&[0, 1, 2], &[3], &[4], &[5]];
        for draw in draws {
            let plan = two_pass_plan(draw.len() as u32, records, with(this, |s| s.record_open));
            // (the 256 B of records in halves of 128 B: 4 groups at most)
            run_two_pass_plan(this, &list, &plan, &rec, rec.GetGPUVirtualAddress(), 128, |k, compute, va| {
                list.SetComputeRootUnorderedAccessView(1, va);
                list.SetPipelineState(if compute { &pass1 } else { &pass2 });
                list.ExecuteIndirect(&sig, 1, &indirect, draw[k as usize] * 16, None::<&ID3D12Resource>, 0);
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(with(this, |s| s.record_open).is_some(), records == Records::Halves, "a mesh pass left with no barrier after it");
        forget(this);
        emit_transition(&list, &indirect, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&done, 1).unwrap();
        crate::gpu::fence::wait(&done, 1, dev, None, 10_000).unwrap();
        for &(v, x) in &commands {
            let got: Vec<u32> = (0..x).map(|g| *o.add((v * 16 + g) as usize)).collect();
            assert_eq!(got, vec![v; x as usize], "the records the mesh pass of command {v} read ({records:?})");
        }
        indirect.Unmap(0, None);
        out.Unmap(0, None);
    }
}

/// With heap windows the two-pass programs read the memory windows from the shared heap
/// (`pso::mem_windows`): both passes' binds set it on a list that has none, as `bind_abi` does.
/// (Heap windows are opt-in: run with `UCL_HEAP_WINDOWS=1`, else skipped.)
#[test]
fn two_pass_binds_set_the_shared_view_heap() {
    use crate::gpu::recomp::runner::{child_skip, run_child_test, skip_test};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    if !crate::gpu::recomp::pso::heap_windows() {
        skip_test("no heap windows (opt-in: UCL_HEAP_WINDOWS=1)");
        return;
    }
    // set_window_views publishes a process-wide heap owned by this test's
    // device. A later real backend must never reuse it on a different device.
    const CHILD: &str = "UCL_TEST_TWO_PASS_VIEW_HEAP_CHILD";
    if std::env::var_os(CHILD).is_none() {
        run_child_test(
            "hle::d3d12x::bind::tests::two_pass::two_pass_binds_set_the_shared_view_heap",
            CHILD,
            "two-pass binds on a private D3D12 device",
        );
        return;
    }
    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        calls: Mutex<Vec<Vec<usize>>>,
    }
    unsafe extern "system" fn fake_set_heaps(this: *mut c_void, n: u32, heaps: *const usize) {
        let v = if heaps.is_null() { Vec::new() } else { std::slice::from_raw_parts(heaps, n as usize).to_vec() };
        (*(this as *const FakeList)).calls.lock().unwrap().push(v);
    }
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            child_skip("no GPU");
        }
        let dev = dev.unwrap();
        // the shared heap with a window view, unless the backend made it already
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1 << 16,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut window: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut window).unwrap();
        let window = window.unwrap();
        if super::super::super::console_heap::global_heap().is_none() && !super::super::super::console_heap::set_window_views(&dev, &[(window.as_raw() as usize, 1 << 16)]) {
            child_skip("no shared heap");
        }
        let g = super::super::super::console_heap::global_heap().unwrap().as_raw() as usize;
        let mut orig_vt = [0usize; 64];
        orig_vt[28] = fake_set_heaps as usize;
        let mut ext_vt = vec![0usize; 65];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let fake = Box::new(FakeList { vt: ext_vt.as_ptr().add(1), calls: Mutex::new(Vec::new()) });
        let this = &*fake as *const FakeList as *mut c_void;
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&this).unwrap();
        // no root signatures: the bind stops before it records anything else
        let tp = super::super::super::real::TwoPassPso { feedback_generation: Default::default(), compute: 0, compute_hash: 0, compute_rs: 0, mesh_rs: 0, record: Default::default(), mesh_groups_per_record: 1, draw: Default::default(), kind: "MS" };
        for compute_pass in [true, false] {
            super::super::super::list_x::set_descriptor_heaps_x(this, 0, std::ptr::null());
            assert!(super::super::super::list_x::bound_heaps(this, false).is_empty());
            assert!(bind_two_pass_stage(this, list, 0, &tp, 0, compute_pass).is_err());
            // (the shared sampler heap goes with it in the same call when there is one:
            // `list_x::ensure_view_heap`; the bind may have made it)
            let mut expected = vec![g];
            if let Some(s) = super::super::super::console_heap::global_sampler_heap() {
                expected.push(s.as_raw() as usize);
            }
            assert_eq!(super::super::super::list_x::bound_heaps(this, false), expected, "compute pass {compute_pass}: the shared heap is bound");
            assert_eq!(fake.calls.lock().unwrap().last(), Some(&expected), "compute pass {compute_pass}");
        }
        super::super::super::list_x::bound_heaps(this, true);
        forget(this);
    }
}


/// A reusable block must fit the recording's remaining budget, not just its request.
#[test]
fn gpu_two_pass_pooled_scratch_respects_remaining_budget() {
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_12_0, Dxgi::*};
    let _warp_guard = lock_warp_tests();
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory1().unwrap();
        let selector = crate::gpu::adapter::Selector::from_env_or("auto");
        let mut chosen: Option<(String, ID3D12Device)> = None;
        if selector == crate::gpu::adapter::Selector::Warp {
            if let Ok(adapter) = factory.EnumWarpAdapter::<IDXGIAdapter1>() {
                let mut dev: Option<ID3D12Device> = None;
                if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev).is_ok() {
                    chosen = Some(("WARP (software renderer)".into(), dev.unwrap()));
                }
            }
        } else {
            for (adapter, desc) in crate::gpu::adapter::candidates(&factory, &selector) {
                let mut dev: Option<ID3D12Device> = None;
                if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev).is_ok() {
                    chosen = Some((crate::gpu::adapter::name(&desc), dev.unwrap()));
                    break;
                }
            }
        }
        let Some((name, dev)) = chosen else {
            crate::gpu::recomp::runner::skip_test("no selected D3D12 adapter");
            return;
        };
        println!("POOLED_SCRATCH_ADAPTER={name}");
        let key = dev.as_raw() as usize;
        // These are state keys only; scratch_args does not call through a list pointer.
        let (consumer, producer, empty) = (0x7500_1011usize as *mut c_void, 0x7500_1012usize as *mut c_void, 0x7500_1013usize as *mut c_void);
        let allocator = 0x7500_1014usize;
        let first = scratch_args(consumer, &dev, SCRATCH_BLOCK).unwrap();
        assert_eq!(with(consumer, |s| s.scratch_taken), SCRATCH_BLOCK);
        reset(producer, allocator, 0);
        let large = scratch_args(producer, &dev, SCRATCH_CAP).unwrap();
        assert_eq!(large.0.GetDesc().Width, SCRATCH_CAP);
        reset(producer, 0, 0);
        release_allocator_res(allocator);
        let second = scratch_args(consumer, &dev, SCRATCH_BLOCK).unwrap();
        let taken = with(consumer, |s| s.scratch_taken);
        println!("POOLED_SCRATCH taken={taken} second_bytes={} cap={SCRATCH_CAP}", second.0.GetDesc().Width);
        // If it was too large for consumer, the cached block remains reusable by an empty recording.
        let reused = if taken <= SCRATCH_CAP {
            let r = scratch_args(empty, &dev, SCRATCH_CAP).unwrap();
            assert_eq!(r.0.as_raw(), large.0.as_raw());
            assert_eq!(with(empty, |s| s.scratch_taken), SCRATCH_CAP);
            assert!(scratch_args(empty, &dev, 256).is_err());
            Some(r)
        } else { None };
        drop((first, second, large, reused));
        for list in [consumer, producer, empty] { forget(list); }
        while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
        assert!(taken <= SCRATCH_CAP, "pooled block exceeds recording budget: {taken} > {SCRATCH_CAP}");
    }
}

/// Regression guard: Barrier 1 before a deferred two-pass indirect batch MUST fail closed to
/// global `UAV(NULL)` (`all: true`) whenever `uav_dirty` is true (even when
/// `UCL_SCOPED_BATCH_INDIRECT_BARRIERS=1` is enabled), preserving pre-batch skinning/vertex-gen
/// UAV flushes while keeping Barrier 2 (Pass 1 -> Pass 2) scoped to `records`.
#[test]
fn two_pass_barrier1_fails_closed_when_uav_dirty() {
    use super::super::super::barrier_stats;
    use D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT as ARGS;
    use D3D12_RESOURCE_STATE_UNORDERED_ACCESS as UAV;

    let _guard = barrier_stats::set_scoped_batch_indirect_barriers_for_test(true);
    let clean = plan_scaled_args_barriers(true, Some(0x10), false, Some(Ok(None)), false, None, false, None);
    assert_eq!(
        plan_batch_indirect_uavs(&[clean.clone()], 0x900, false, true),
        None,
        "uav_dirty=true must fail Barrier 1 planner closed even with switch enabled"
    );
    assert_eq!(
        plan_batch_indirect_uavs(&[clean], 0x900, false, false),
        Some(vec![0x10]),
        "uav_dirty=false allows scoped Barrier 1 when opted in"
    );

    let pass = StageBind { rs: 1, pso: 2, views: [0; 6] };
    let rewrite = Rewrite { rs: 3, pso: 4, views: [(0, 0x100); 5], groups: 1 };
    let draw = DrawSnap {
        compute: Some(pass),
        mesh: pass,
        work: DeferredWork::Indirect {
            rewrite,
            block: 0xB1,
            before: D3D12_RESOURCE_STATE_COMMON,
            companion: 0xC1,
            sig: 0xD1,
            compute_at: 0,
            mesh_at: 16,
        },
    };
    let steps = [Step::Draw(draw)];

    let cmds_dirty = batch_commands_with(&steps, 0x900, false, true, Some(&[0x10]));
    let barriers_dirty: Vec<&Cmd> = cmds_dirty.iter().filter(|c| matches!(c, Cmd::Barriers { .. })).collect();
    assert_eq!(
        barriers_dirty,
        [
            &Cmd::Barriers {
                all: true,
                uavs: vec![],
                transitions: vec![(0xB1, D3D12_RESOURCE_STATE_COMMON, UAV)],
            },
            &Cmd::Barriers {
                all: false,
                uavs: vec![],
                transitions: vec![(0xB1, UAV, ARGS)],
            },
            &Cmd::Barriers {
                all: false,
                uavs: vec![0x900],
                transitions: vec![],
            },
        ],
        "Barrier 1 must emit all:true when uav_dirty=true while preserving scoped Pass 1->Pass 2 Barrier 2"
    );
}

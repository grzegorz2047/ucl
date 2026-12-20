use super::*;

#[repr(C)]
struct TrackedDepthResource {
    vtable: *const usize,
    refs: AtomicUsize,
    release_outside_lists: *const AtomicBool,
}

unsafe extern "system" fn depth_res_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut TrackedDepthResource)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
}

unsafe extern "system" fn depth_res_release(this: *mut c_void) -> u32 {
    let n = (*(this as *mut TrackedDepthResource)).refs.fetch_sub(1, Ordering::Relaxed) - 1;
    let probe = (*(this as *mut TrackedDepthResource)).release_outside_lists;
    if n == 0 && !probe.is_null() {
        (*probe).store(lists_free_to_this_thread(), Ordering::Release);
    }
    n as u32
}

/// Whether this thread can take LISTS now (another parallel test may hold it briefly, whereas a
/// reentrant drop on this same thread can never acquire it).
fn lists_free_to_this_thread() -> bool {
    let start = std::time::Instant::now();
    loop {
        if LISTS.all_locks_available() {
            return true;
        }
        if start.elapsed() > std::time::Duration::from_secs(2) {
            return false;
        }
        std::thread::yield_now();
    }
}

fn make_tracked_resource(
    release_outside_lists: *const AtomicBool,
) -> (ID3D12Resource, &'static TrackedDepthResource) {
    let vtable = Box::leak(Box::new([0usize, depth_res_add_ref as usize, depth_res_release as usize]));
    let obj = Box::leak(Box::new(TrackedDepthResource {
        vtable: vtable.as_ptr(),
        refs: AtomicUsize::new(1),
        release_outside_lists,
    }));
    let raw = obj as *mut TrackedDepthResource as *mut c_void;
    (unsafe { ID3D12Resource::from_raw(raw) }, obj)
}

#[test]
fn resource_barrier_retains_depth_and_stencil_twins_across_early_release_and_submit() {
    // A concurrent sweep can remove our batch from the global retirement queue before it
    // drops the COM references outside the lock. Isolate the exact post-sweep refcounts.
    const CHILD: &str = "UCL_TEST_DEPTH_UAV_RETIREMENT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::list_x::tests::depth_uav_retention::resource_barrier_retains_depth_and_stencil_twins_across_early_release_and_submit",
            CHILD,
            "depth UAV submission retirement",
        );
        return;
    }

    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        barriers: AtomicUsize,
        copies: AtomicUsize,
    }
    unsafe extern "system" fn get_type(_: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        D3D12_COMMAND_LIST_TYPE_DIRECT
    }
    unsafe extern "system" fn record_barrier(this: *mut c_void, n: u32, _: *const [u32; 8]) {
        (*(this as *const FakeList)).barriers.fetch_add(n as usize, Ordering::Relaxed);
    }
    unsafe extern "system" fn record_copy(
        this: *mut c_void,
        _: *const D3D12_TEXTURE_COPY_LOCATION,
        _: u32,
        _: u32,
        _: u32,
        _: *const D3D12_TEXTURE_COPY_LOCATION,
        _: *const D3D12_BOX,
    ) {
        (*(this as *const FakeList)).copies.fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "system" fn get_desc(_: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        });
        out
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[PC_GET_TYPE] = get_type as usize;
    orig_vt[PC_COPY_TEXTURE_REGION] = record_copy as usize;
    orig_vt[PC_RESOURCE_BARRIER] = record_barrier as usize;
    let mut ext_vt = [0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let mut depth_vt = [0usize; 16];
    depth_vt[10] = get_desc as usize;
    let depth_obj = depth_vt.as_ptr();
    let depth_raw = (&depth_obj as *const *const usize) as usize;

    let depth_outside = Box::leak(Box::new(AtomicBool::new(false)));
    let stencil_outside = Box::leak(Box::new(AtomicBool::new(false)));
    let through_outside = Box::leak(Box::new(AtomicBool::new(false)));
    let (depth_twin, depth_twin_ref) = make_tracked_resource(depth_outside);
    let (stencil_twin, stencil_twin_ref) = make_tracked_resource(stencil_outside);
    let (through, through_ref) = make_tracked_resource(through_outside);

    let _vram_lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Console format 20 (D32S8, PC format 19) with DEPTH_WRITE (0x10) initial state.
    assert!(super::super::super::depth_uav::register_with_twins_for_test(
        depth_raw,
        64,
        64,
        20,
        0x10,
        Some(depth_twin),
        Some((stencil_twin, through)),
    ));

    let mut list = FakeList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        barriers: AtomicUsize::new(0),
        copies: AtomicUsize::new(0),
    };
    let list_ptr = (&mut list as *mut FakeList).cast::<c_void>();
    let list_raw = list_ptr as usize;

    // Transition DEPTH_WRITE (0x10) -> UNORDERED_ACCESS (0x8) across ALL subresources.
    let barrier = [
        0,
        0,
        depth_raw as u32,
        (depth_raw as u64 >> 32) as u32,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        0x10,
        0x8,
        0,
    ];
    unsafe { resource_barrier_x(list_ptr, 1, &barrier) };

    assert!(list.copies.load(Ordering::Relaxed) >= 3, "expected depth + stencil copies to be recorded");
    assert_eq!(depth_uav_retained_count_for_test(list_raw), 3, "depth twin, stencil twin, and staging buffer must be retained");
    assert_eq!(depth_twin_ref.refs.load(Ordering::Relaxed), 2);
    assert_eq!(stencil_twin_ref.refs.load(Ordering::Relaxed), 2);
    assert_eq!(through_ref.refs.load(Ordering::Relaxed), 2);

    // Simulate the title releasing the source depth buffer before submitting the command list.
    super::super::super::depth_uav::forget(depth_raw);
    assert_eq!(depth_twin_ref.refs.load(Ordering::Relaxed), 1, "depth twin was prematurely released before submit");
    assert_eq!(stencil_twin_ref.refs.load(Ordering::Relaxed), 1, "stencil twin was prematurely released before submit");
    assert_eq!(through_ref.refs.load(Ordering::Relaxed), 1, "stencil staging buffer was prematurely released before submit");

    // Capture submission plan and retire against an in-flight GPU receipt.
    let plan = submission_plan(&[list_ptr]);
    assert_eq!(plan.effects[0].depth_uav_retained.len(), 3);
    let (receipt, completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 1);
    assert!(finish_title_submission(
        super::super::super::alloc_pool::ReceiptedSubmission::Executed(receipt),
        None,
        false,
        false,
        std::iter::empty::<&super::super::super::pso_async::NativeGeneration>(),
        true,
        plan.effects[0].depth_uav_retained.iter(),
    ));
    drop(plan);

    // Resetting/clearing the recording while the GPU submission is still in flight must keep all three alive.
    clear_segment_state(list_raw);
    assert_eq!(depth_uav_retained_count_for_test(list_raw), 0);
    assert_eq!(depth_twin_ref.refs.load(Ordering::Relaxed), 1, "in-flight receipt released depth twin");
    assert_eq!(stencil_twin_ref.refs.load(Ordering::Relaxed), 1, "in-flight receipt released stencil twin");
    assert_eq!(through_ref.refs.load(Ordering::Relaxed), 1, "in-flight receipt released staging buffer");

    // Completing the GPU receipt and sweeping releases all three cleanly outside LISTS.
    completed.store(1, Ordering::Release);
    super::super::super::depth_uav::sweep_retained_for_test();
    assert_eq!(depth_twin_ref.refs.load(Ordering::Relaxed), 0);
    assert_eq!(stencil_twin_ref.refs.load(Ordering::Relaxed), 0);
    assert_eq!(through_ref.refs.load(Ordering::Relaxed), 0);
    assert!(depth_outside.load(Ordering::Acquire));
    assert!(stencil_outside.load(Ordering::Acquire));
    assert!(through_outside.load(Ordering::Acquire));

    on_release(list_raw);
}

#[test]
fn uav_clear_and_bundle_retain_depth_uav_twin_and_release_outside_lists() {
    let release_outside = Box::leak(Box::new(AtomicBool::new(false)));
    let (twin, twin_ref) = make_tracked_resource(release_outside);
    let twin_raw = twin.as_raw() as usize;
    let depth_raw = 0x7E57_D001usize;
    let bundle = 0x7E57_D002usize;
    let parent = 0x7E57_D003usize;

    let _vram_lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(super::super::super::depth_uav::register_with_twins_for_test(
        depth_raw,
        64,
        64,
        40,
        0x10,
        Some(twin),
        None,
    ));

    let super::super::super::depth_uav::ClearRetained::Twin(resolved) =
        super::super::super::depth_uav::clear_target_retained(depth_raw, Some(twin_raw))
    else {
        panic!("expected ClearRetained::Twin for matching twin slot");
    };
    assert_eq!(resolved.as_raw() as usize, twin_raw);
    retain_depth_uav_resource(bundle, resolved.clone());
    retain_depth_uav_resource(bundle, resolved);
    assert_eq!(depth_uav_retained_count_for_test(bundle), 1, "duplicate twin retention must deduplicate");
    assert_eq!(twin_ref.refs.load(Ordering::Relaxed), 2);

    on_execute_bundle(parent, bundle);
    on_execute_bundle(parent, bundle);
    assert_eq!(depth_uav_retained_count_for_test(parent), 1, "bundle twin retention must propagate to parent");
    assert_eq!(twin_ref.refs.load(Ordering::Relaxed), 3);

    super::super::super::depth_uav::forget(depth_raw);
    assert_eq!(twin_ref.refs.load(Ordering::Relaxed), 2);

    clear_segment_state(bundle);
    assert!(!release_outside.load(Ordering::Acquire), "clearing bundle must not release parent's twin");
    assert_eq!(twin_ref.refs.load(Ordering::Relaxed), 1);

    clear_segment_state(parent);
    assert!(release_outside.load(Ordering::Acquire), "final COM Release ran under LISTS");
    assert_eq!(twin_ref.refs.load(Ordering::Relaxed), 0);

    on_release(bundle);
    on_release(parent);
}

#[test]
fn kickoff_restore_and_untracked_submission_keep_depth_uav_twin_alive() {
    let (twin, twin_ref) = make_tracked_resource(std::ptr::null());
    let list = 0x7E57_D010usize;
    LISTS.replace(list, ListState::default());

    restore_kickoff_depth_uav_retained(list, vec![twin.clone(), twin.clone()]);
    assert_eq!(depth_uav_retained_count_for_test(list), 1);
    assert_eq!(twin_ref.refs.load(Ordering::Relaxed), 2);

    assert!(finish_title_submission(
        super::super::super::alloc_pool::ReceiptedSubmission::ExecutedUntracked,
        None,
        false,
        false,
        std::iter::empty::<&super::super::super::pso_async::NativeGeneration>(),
        true,
        std::iter::once(&twin),
    ));
    clear_segment_state(list);
    on_release(list);
    drop(twin);
    assert_eq!(twin_ref.refs.load(Ordering::Relaxed), 1, "untracked submission must retain twin permanently");
}

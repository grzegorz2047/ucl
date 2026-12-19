use super::*;

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn indirect_used_records_parse_unique_nonzero_hex() {
    assert_eq!(parse_used("1\n0000000000000002\ninvalid\n0\n1\n"), [1, 2].into());
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn lpt_piece_order_puts_largest_dxil_first_with_stable_ties() {
    assert_eq!(lpt_piece_order(&[10_000, 90_000, 20_000, 90_000, 5_000]), [1, 3, 2, 0, 4]);
    assert_eq!(lpt_piece_order(&[4096, 4096, 4096]), [0, 1, 2]);
    assert!(lpt_piece_order(&[]).is_empty());
}

#[cfg(feature = "t-d3d12x-real")]
const MB: u64 = 1 << 20;

#[cfg(feature = "t-d3d12x-real")]
/// Serializes GPU tests in this module that share Windows D3D12's process-wide singleton
/// `ID3D12Device` COM pointer (`dev_raw`) across `SHARED_SLOTS` / `FREE_SCRATCH` / `LEDGER`.
static GPU_SCRATCH_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn indirect_command_storage_covers_the_fixed_recording_at_64k_granularity() {
    assert_eq!(command_storage_bytes(12), 64 << 10);
    assert_eq!(command_storage_bytes((64 << 10) + 1), 128 << 10);
    assert!(command_storage_bytes(pso::chain_tail_offset(1024) + 12)
        >= pso::chain_tail_offset(1024) + 12);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn signature_identity_includes_sampler_words_order_and_comparison() {
    let a = ([1, 2, 3, 4], false);
    let b = ([5, 6, 7, 8], true);
    assert_eq!(sampler_key(&[a, b]), sampler_key(&[a, b]));
    assert_ne!(sampler_key(&[a, b]), sampler_key(&[b, a]));
    assert_ne!(sampler_key(&[a]), sampler_key(&[([1, 2, 3, 4], true)]));
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn remapped_grid_scales_only_its_dimension_and_refuses_overflow() {
    assert_eq!(remapped_grid([3, 5, 7], Some((4, 1))), Some([3, 20, 7]));
    assert_eq!(remapped_grid([3, 5, 7], None), Some([3, 5, 7]));
    assert_eq!(remapped_grid([65_535, 1, 1], None), Some([65_535, 1, 1]));
    assert_eq!(remapped_grid([65_536, 1, 1], None), None);
    assert_eq!(remapped_grid([1, 65_536, 1], None), None);
    assert_eq!(remapped_grid([1, 1, 65_536], None), None);
    assert_eq!(remapped_grid([32_768, 1, 1], Some((2, 0))), None);
    assert_eq!(remapped_grid([u32::MAX, 1, 1], Some((2, 0))), None);
    assert_eq!(remapped_grid([1, 1, 1], Some((2, 3))), None);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn released_pipeline_does_not_lend_its_remap_to_address_reuse() {
    let pso = 0x7E57_6400usize;
    super::super::note_pso_dispatch_remap(pso as *mut c_void, Some((4, 0)));
    assert_eq!(super::super::pso_dispatch_remap(pso), Some((4, 0)));
    super::super::forget_pso_for_test(pso);
    assert_eq!(super::super::pso_dispatch_remap(pso), None);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn a_list_recorded_after_another_goes_on_in_its_scratch() {
    let _gpu_lock = GPU_SCRATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
    use windows::Win32::Graphics::Dxgi::*;
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
        let warp = unsafe { CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) };
        if warp.and_then(|w| unsafe { D3D12CreateDevice(&w, D3D_FEATURE_LEVEL_11_0, &mut dev) }).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
    }
    let dev = dev.unwrap();
    let (a, b, c, alloc) = (0x7E57_5C01usize, 0x7E57_5C02usize, 0x7E57_5C03usize, 0x7E57_5CA0usize);
    let (first, used, _) = unsafe { super::scratch_for(&dev, a, alloc, MB, 4096) }.unwrap();
    assert!(!used);
    super::list_follows(a, b);
    let (second, used, _) = unsafe { super::scratch_for(&dev, b, alloc, MB, 4096) }.unwrap();
    assert!(used && std::sync::Arc::ptr_eq(&first, &second), "the list after it made a scratch of its own");
    let (third, _, _) = unsafe { super::scratch_for(&dev, c, alloc, MB, 4096) }.unwrap();
    assert!(!std::sync::Arc::ptr_eq(&first, &third));
    for list in [a, b, c] {
        super::list_reset(list);
    }
    // the device is not adopted: no hooked Release will clear a retired entry, so none is made
    use windows::core::Interface;
    let raws = [first.buffer.as_raw() as usize, third.buffer.as_raw() as usize];
    drop((first, second, third));
    for raw in raws {
        assert!(!super::retired_pending_for_test(raw), "an unadopted device's scratch was left waiting for late_release");
    }
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn a_chains_scratch_is_bounded_by_what_all_recordings_hold() {
    let group = 187 << 10;
    // the first of a recording: as much as it needs, up to the budget of one dispatch
    assert_eq!(scratch_bytes(15 * MB, group, 64 * MB, None, 0, 384 * MB), (15 * MB, true));
    assert_eq!(scratch_bytes(900 * MB, group, 64 * MB, None, 0, 384 * MB), (64 * MB, true));
    // the others hold nearly all: what is left, and at least LEAST
    assert_eq!(scratch_bytes(900 * MB, group, 64 * MB, None, 364 * MB, 384 * MB), (20 * MB, true));
    assert_eq!(scratch_bytes(900 * MB, group, 64 * MB, None, 1200 * MB, 384 * MB), (LEAST, true));
    // the list's own buffer: kept when big enough, or when no more may be made
    assert_eq!(scratch_bytes(8 * MB, group, 64 * MB, Some(16 * MB), 100 * MB, 384 * MB), (16 * MB, false));
    assert_eq!(scratch_bytes(60 * MB, group, 64 * MB, Some(16 * MB), 380 * MB, 384 * MB), (16 * MB, false));
    // … but made again, larger, while there is room
    assert_eq!(scratch_bytes(60 * MB, group, 64 * MB, Some(16 * MB), 100 * MB, 384 * MB), (60 * MB, true));
    // one group always fits, whatever the bounds say
    assert_eq!(scratch_bytes(9 * MB, 9 * MB, 4 * MB, None, 400 * MB, 384 * MB), (9 * MB, true));
    assert_eq!(scratch_bytes(9 * MB, 9 * MB, 4 * MB, Some(MB), 400 * MB, 384 * MB), (9 * MB, true));
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn a_non_oom_whole_failure_is_final_only_for_that_chain() {
    let at = std::time::Instant::now();
    let whole: WholeBuild<u32> = WholeBuild::new();
    let mut calls = 0;
    assert_eq!(whole.get_or_build(at, || { calls += 1; Err(crate::util::E_FAIL) }), Err(crate::util::E_FAIL));
    assert_eq!(whole.get_or_build(at + WHOLE_RETRY, || { calls += 1; Ok(7) }), Err(crate::util::E_FAIL));
    assert_eq!(calls, 1, "the same immutable chain does not repeat a deterministic driver failure");

    let rebuilt: WholeBuild<u32> = WholeBuild::new();
    assert_eq!(rebuilt.get_or_build(at, || Ok(7)), Ok(7), "a new chain after policy/cache changes still builds");
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn a_whole_oom_is_throttled_then_retried() {
    let at = std::time::Instant::now();
    let whole: WholeBuild<u32> = WholeBuild::new();
    let mut calls = 0;
    assert_eq!(whole.get_or_build(at, || { calls += 1; Err(crate::util::E_OUTOFMEMORY) }), Err(crate::util::E_OUTOFMEMORY));
    assert_eq!(whole.get_or_build(at + WHOLE_RETRY / 2, || { calls += 1; Ok(7) }), Err(crate::util::E_OUTOFMEMORY));
    assert_eq!(calls, 1, "calls during the cooldown do not enter the driver");
    assert_eq!(whole.get_or_build(at + WHOLE_RETRY, || { calls += 1; Ok(7) }), Ok(7));
    assert_eq!(whole.get_or_build(at + WHOLE_RETRY * 2, || { calls += 1; Ok(8) }), Ok(7));
    assert_eq!(calls, 2, "the successful retry is retained");
}

/// A split program of one empty piece, run twice, under the chain root signature: its first piece
/// (held, and the key of its chain until `forget`) and that root signature. `whole`: its whole
/// form is there; else it counts as queued (no whole-form job runs). None: no DXC.
pub(in crate::hle::d3d12x) unsafe fn chain_for_test(dev: &ID3D12Device, whole: bool) -> Option<(ID3D12PipelineState, ID3D12RootSignature)> {
    unsafe extern "system" fn never(_: *mut c_void, _: *const c_void, _: *const GUID, _: *mut *mut c_void) -> HRESULT { E_INVALIDARG }
    let dxil = crate::gpu::recomp::dxc::compile("[numthreads(1,1,1)] void main() {}", "main", "cs_6_0", &[]).ok()?;
    let rs = pso::dispatch_chain_root_signature(dev, &[]).unwrap();
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::transmute_copy(&rs),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() }, ..Default::default() };
    let first: ID3D12PipelineState = dev.CreateComputePipelineState(&desc).unwrap();
    let built = WholeBuild::new();
    if whole {
        built.get_or_build(std::time::Instant::now(), || Ok(first.clone())).unwrap();
    }
    let builder = Arc::new(PipelineBuilder { device: dev.clone(), create: never, signature: rs.clone(), samplers: Vec::new(),
        flags: D3D12_PIPELINE_STATE_FLAG_NONE, node: 0, record: 0, mode: ComputeBuild::DirectChain, scope: driver_cache_scope(dev.as_raw()) });
    CHAINS.lock().unwrap().insert(first.as_raw() as usize, Arc::new(Chain { builder, tail: Mutex::new(Some(Arc::new(vec![first.clone()]))), words: 4,
        whole_code_bytes: 0, whole_code: Mutex::new(Vec::new()), whole: built, indirect_noted: AtomicBool::new(false), whole_sent: AtomicBool::new(!whole),
        shrunk_hits: Arc::new(AtomicU32::new(0)), recipe: None }));
    Some((first, rs))
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn failed_binding_keeps_indirect_commands_until_allocator_reset() {
    let _gpu_lock = GPU_SCRATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    unsafe {
        let mut dev = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        }
        let dev = dev.unwrap();
        let Some((first, _)) = chain_for_test(&dev, false) else {
            return crate::gpu::recomp::runner::skip_test("no DXC");
        };
        let key = first.as_raw() as usize;
        let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
        // (a list as UCL has a title's: the slicer is bound through the PC call)
        super::super::adopt(list.as_raw(), Kind::CommandList);
        super::super::super::list_x::on_create(list.as_raw(), alloc.as_raw() as usize, 0, ty);
        let (raw_list, allocator) = (list.as_raw() as usize, alloc.as_raw() as usize);
        super::super::super::alloc_pool::created_on(raw_list, allocator, ty.0);
        let args = pso::chain_commands_buffer(&dev, 1).unwrap();
        assert_eq!(execute_indirect(&list, key, key, allocator, args.GetGPUVirtualAddress(), |_| Err("bind failed".into())), Err("bind failed".into()));
        let recorded = scratch_pool::list_commands_for_test(raw_list).unwrap();
        let reused = commands_for(&dev, raw_list, allocator, pso::chain_tail_offset(1) + 12).unwrap();
        assert!(Arc::ptr_eq(&recorded, &reused));
        list_reset(raw_list);
        assert!(has_recordings_entry_for_test(allocator), "unsubmitted list must hold recordings until allocator_reset");
        let next_recording = commands_for(&dev, raw_list, allocator, pso::chain_tail_offset(1) + 12).unwrap();
        assert!(!Arc::ptr_eq(&recorded, &next_recording));
        type Close = unsafe extern "system" fn(*mut c_void) -> HRESULT;
        let close: Close = std::mem::transmute(super::super::orig_fn(list.as_raw(), 9));
        assert!(close(list.as_raw()) >= 0);
        drop((recorded, reused, next_recording));
        allocator_reset(allocator);
        list_reset(raw_list);
        forget(key);
        super::super::super::alloc_pool::forget_list(raw_list);
        super::super::super::alloc_pool::remove_for_test(allocator);
        scratch_pool::remove_device_for_test(dev.as_raw() as usize);
    }
}

#[cfg(feature = "t-d3d12x-real")]
/// An indirect dispatch of a split program runs the chain's own pieces under its root signature
/// at once, with no other build and no whole form there: it never waits for the whole form
/// (only queues it, for the slicer's overflow tail).
#[test]
fn an_indirect_dispatch_runs_its_chain_without_any_whole_form() {
    let _gpu_lock = GPU_SCRATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    unsafe {
        let mut dev = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        }
        let dev = dev.unwrap();
        let Some((first, rs)) = chain_for_test(&dev, false) else {
            return crate::gpu::recomp::runner::skip_test("no DXC");
        };
        let key = first.as_raw() as usize;
        let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
        // (a list as UCL has a title's: the chain binds its pieces through the PC calls)
        super::super::adopt(list.as_raw(), Kind::CommandList);
        super::super::super::list_x::on_create(list.as_raw(), alloc.as_raw() as usize, 0, ty);
        let (raw_list, allocator) = (list.as_raw() as usize, alloc.as_raw() as usize);
        super::super::super::alloc_pool::created_on(raw_list, allocator, ty.0);
        let args = pso::chain_commands_buffer(&dev, 1).unwrap();
        // the chain's own root signature, which `bind` sets as the title's binding does
        let bind = |root: usize| {
            assert_eq!(root, rs.as_raw() as usize, "the chain's root signature, as for a direct dispatch");
            list.SetComputeRootSignature(&rs);
            Ok(())
        };
        assert_eq!(execute_indirect(&list, key, key, allocator, args.GetGPUVirtualAddress(), bind), Ok(Indirect::Ran));
        let ran = CHAINS.lock().unwrap().get(&key).cloned().unwrap();
        assert!(ran.whole.ready().is_none(), "the whole form was not built");
        type Close = unsafe extern "system" fn(*mut c_void) -> HRESULT;
        let close: Close = std::mem::transmute(super::super::orig_fn(list.as_raw(), 9));
        assert!(close(list.as_raw()) >= 0, "the recorded chain closes");
        allocator_reset(allocator);
        list_reset(raw_list);
        forget(key);
        super::super::super::alloc_pool::forget_list(raw_list);
        super::super::super::alloc_pool::remove_for_test(allocator);
        scratch_pool::remove_device_for_test(dev.as_raw() as usize);
    }
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn remap_compile_oom_retries_but_deterministic_failure_is_final() {
    let at = std::time::Instant::now();
    let oom = super::super::remap_fallback::compile_error_hr("DXC: E_OUTOFMEMORY (0x8007000E)");
    let whole: WholeBuild<u32> = WholeBuild::new();
    assert_eq!(whole.get_or_build(at, || Err(oom)), Err(crate::util::E_OUTOFMEMORY));
    assert_eq!(whole.get_or_build(at + WHOLE_RETRY, || Ok(7)), Ok(7));

    let compile = super::super::remap_fallback::compile_error_hr("dxc: invalid operation");
    let deterministic: WholeBuild<u32> = WholeBuild::new();
    assert_eq!(deterministic.get_or_build(at, || Err(compile)), Err(crate::util::E_INVALIDARG));
    assert_eq!(deterministic.get_or_build(at + WHOLE_RETRY, || Ok(8)), Err(crate::util::E_INVALIDARG));
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn whole_worker_runs_all_jobs_on_one_late_thread() {
    use std::collections::HashSet;
    use std::sync::{mpsc, Arc, Mutex};
    use std::thread::ThreadId;

    assert!(!super::super::super::pso_async::build_is_late());
    let seen = Arc::new(Mutex::new(Vec::<(ThreadId, Option<String>, bool)>::new()));
    let (done_tx, done_rx) = mpsc::channel();
    const N: usize = 16;
    for _ in 0..N {
        let seen = seen.clone();
        let done_tx = done_tx.clone();
        assert!(super::enqueue_whole(Box::new(move || {
            let id = std::thread::current().id();
            let name = std::thread::current().name().map(str::to_string);
            let late = super::super::super::pso_async::build_is_late();
            seen.lock().unwrap().push((id, name, late));
            let _ = done_tx.send(());
        })));
    }
    for _ in 0..N {
        done_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("whole worker job finished");
    }
    let rows = seen.lock().unwrap();
    assert_eq!(rows.len(), N);
    let threads: HashSet<ThreadId> = rows.iter().map(|(id, _, _)| *id).collect();
    assert_eq!(threads.len(), 1, "expected all whole-PSO jobs to run on a single worker thread");
    assert!(rows.iter().all(|(_, name, late)| name.as_deref() == Some("ucl-pso-whole") && *late));
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn with_late_build_resets_after_return_and_panic() {
    use super::super::super::pso_async::{build_is_late, with_late_build};

    assert!(!build_is_late());
    let inside = with_late_build(build_is_late);
    assert!(inside);
    assert!(!build_is_late());

    let panicked = std::panic::catch_unwind(|| {
        with_late_build(|| {
            assert!(build_is_late());
            panic!("unwind check");
        });
    });
    assert!(panicked.is_err());
    assert!(!build_is_late());
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn whole_worker_survives_a_panicking_job_and_runs_queued_work() {
    use std::sync::{mpsc, Arc};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let (done2_tx, done2_rx) = mpsc::channel();
    let (done3_tx, done3_rx) = mpsc::channel();

    // Simulate a pending flag cleared by a Drop guard if the first job panics.
    struct FlagGuard(Arc<AtomicBool>, bool);
    impl Drop for FlagGuard {
        fn drop(&mut self) {
            if !self.1 {
                self.0.store(false, Ordering::Release);
            }
        }
    }
    let sent1 = Arc::new(AtomicBool::new(true));
    let guard1 = FlagGuard(sent1.clone(), false);

    assert!(super::enqueue_whole(Box::new(move || {
        let _g = guard1;
        let _ = entered_tx.send(std::thread::current().id());
        let _ = release_rx.recv();
        panic!("injected whole-PSO worker panic");
    })));
    let worker_tid = entered_rx.recv_timeout(Duration::from_secs(5)).expect("job 1 entered worker");

    // Queue job 2 while job 1 is still active on the worker, then let job 1 panic.
    assert!(super::enqueue_whole(Box::new(move || {
        let late = super::super::super::pso_async::build_is_late();
        let _ = done2_tx.send((std::thread::current().id(), late));
    })));
    let _ = release_tx.send(());

    let (tid2, late2) = done2_rx.recv_timeout(Duration::from_secs(5)).expect("job 2 ran after job 1 panicked");
    assert_eq!(tid2, worker_tid, "job 2 should run on the same surviving worker");
    assert!(late2, "late-build flag should still be active for job 2");
    assert!(!sent1.load(Ordering::Acquire), "panicking job's pending flag should be cleared on unwind");

    // A third job submitted after the panic is also accepted and executed.
    assert!(super::enqueue_whole(Box::new(move || {
        let _ = done3_tx.send(std::thread::current().id());
    })));
    let tid3 = done3_rx.recv_timeout(Duration::from_secs(5)).expect("job 3 ran after panic");
    assert_eq!(tid3, worker_tid);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn whole_worker_runs_at_lowest_thread_priority() {
    use std::sync::mpsc;
    use std::time::Duration;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL,
    };

    let probe = |fast: bool, probe_fast: Option<FastProbe>, hits: u32| -> (i32, Option<String>) {
        let (tx, rx) = mpsc::channel();
        assert!(super::enqueue_whole_entry(WholeEntry {
            fast,
            probe_fast,
            shrunk_hits: Arc::new(AtomicU32::new(hits)),
            job: Box::new(move || {
                let priority = unsafe { GetThreadPriority(GetCurrentThread()) };
                let name = std::thread::current().name().map(str::to_string);
                let _ = tx.send((priority, name));
            }),
        }));
        rx.recv_timeout(Duration::from_secs(5))
            .expect("whole worker priority probe finished")
    };

    // Tier 2 (speculative, shrunk_hits == 0) runs on `ucl-pso-whole` at THREAD_PRIORITY_LOWEST.
    let (prio_spec, name_spec) = probe(false, None, 0);
    assert_eq!(name_spec.as_deref(), Some("ucl-pso-whole"));
    assert_eq!(
        prio_spec, THREAD_PRIORITY_LOWEST,
        "Tier-2 speculative work must run at THREAD_PRIORITY_LOWEST"
    );

    // Tier 0 (fast small) runs at THREAD_PRIORITY_NORMAL on `ucl-pso-whole-fast` (or on
    // `ucl-pso-whole` when the slow lane is empty and helps drain Tier 0).
    let (prio_fast, name_fast) = probe(true, None, 0);
    assert!(
        matches!(name_fast.as_deref(), Some("ucl-pso-whole-fast" | "ucl-pso-whole")),
        "unexpected Tier-0 worker: {name_fast:?}"
    );
    assert_eq!(
        prio_fast, THREAD_PRIORITY_NORMAL,
        "Tier-0 fast-lane work must run at THREAD_PRIORITY_NORMAL"
    );

    // Tier 0 (cached probe hit) also runs at THREAD_PRIORITY_NORMAL on either Tier-0 worker.
    let (prio_cached, name_cached) = probe(false, Some(Box::new(|| true)), 0);
    assert!(
        matches!(name_cached.as_deref(), Some("ucl-pso-whole-fast" | "ucl-pso-whole")),
        "unexpected probed Tier-0 worker: {name_cached:?}"
    );
    assert_eq!(
        prio_cached, THREAD_PRIORITY_NORMAL,
        "probed Tier-0 cached work must run at THREAD_PRIORITY_NORMAL"
    );

    // Tier 1 (actively shrinking, shrunk_hits > 0) boosts `ucl-pso-whole` from LOWEST to NORMAL.
    let (prio_shrunk, name_shrunk) = probe(false, None, 3);
    assert_eq!(name_shrunk.as_deref(), Some("ucl-pso-whole"));
    assert_eq!(
        prio_shrunk, THREAD_PRIORITY_NORMAL,
        "Tier-1 actively-shrinking work must run at THREAD_PRIORITY_NORMAL"
    );

    // Returning to Tier 2 drops `ucl-pso-whole` back to LOWEST, and a subsequent Tier 1 boosts
    // back to NORMAL (proving `cur_prio` tracks transitions in both directions).
    let (prio_spec2, name_spec2) = probe(false, None, 0);
    assert_eq!(name_spec2.as_deref(), Some("ucl-pso-whole"));
    assert_eq!(
        prio_spec2, THREAD_PRIORITY_LOWEST,
        "subsequent Tier-2 speculative work must return to THREAD_PRIORITY_LOWEST"
    );
    let (prio_shrunk2, name_shrunk2) = probe(false, None, 5);
    assert_eq!(name_shrunk2.as_deref(), Some("ucl-pso-whole"));
    assert_eq!(
        prio_shrunk2, THREAD_PRIORITY_NORMAL,
        "subsequent Tier-1 work after LOWEST must boost back to THREAD_PRIORITY_NORMAL"
    );
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn whole_fast_lane_finishes_tier0_while_tier2_blocks_slow_worker() {
    use std::sync::mpsc;
    use std::time::Duration;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL,
    };

    struct SendOnDrop(Option<mpsc::Sender<()>>);
    impl Drop for SendOnDrop {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    let (slow_entered_tx, slow_entered_rx) = mpsc::channel();
    let (slow_release_tx, slow_release_rx) = mpsc::channel();
    let (slow_done_tx, slow_done_rx) = mpsc::channel();
    let release_guard = SendOnDrop(Some(slow_release_tx));

    // Hold `ucl-pso-whole` blocked in flight on a Tier-2 job.
    assert!(super::enqueue_whole_entry(WholeEntry {
        fast: false,
        probe_fast: None,
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(move || {
            let tid = std::thread::current().id();
            let name = std::thread::current().name().map(str::to_string);
            let prio = unsafe { GetThreadPriority(GetCurrentThread()) };
            let _ = slow_entered_tx.send((tid, name, prio));
            let _ = slow_release_rx.recv();
            let _ = slow_done_tx.send(());
        }),
    }));
    let (slow_tid, slow_name, slow_prio) = slow_entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("blocking Tier-2 job entered ucl-pso-whole");
    assert_eq!(slow_name.as_deref(), Some("ucl-pso-whole"));
    assert_eq!(slow_prio, THREAD_PRIORITY_LOWEST);

    // While `ucl-pso-whole` is still blocked in flight, enqueue both a cached-probe Tier-0 job
    // and a small Tier-0 job. Both must classify and finish on `ucl-pso-whole-fast` without
    // waiting for Tier 2 to release.
    let (probe_tx, probe_rx) = mpsc::channel();
    let (cached_tx, cached_rx) = mpsc::channel();
    assert!(super::enqueue_whole_entry(WholeEntry {
        fast: false,
        probe_fast: Some(Box::new(move || {
            let tid = std::thread::current().id();
            let name = std::thread::current().name().map(str::to_string);
            let prio = unsafe { GetThreadPriority(GetCurrentThread()) };
            let _ = probe_tx.send((tid, name, prio));
            true
        })),
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(move || {
            let tid = std::thread::current().id();
            let name = std::thread::current().name().map(str::to_string);
            let prio = unsafe { GetThreadPriority(GetCurrentThread()) };
            let late = super::super::super::pso_async::build_is_late();
            let _ = cached_tx.send((tid, name, prio, late));
        }),
    }));

    let (small_tx, small_rx) = mpsc::channel();
    assert!(super::enqueue_whole_entry(WholeEntry {
        fast: true,
        probe_fast: None,
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(move || {
            let tid = std::thread::current().id();
            let name = std::thread::current().name().map(str::to_string);
            let prio = unsafe { GetThreadPriority(GetCurrentThread()) };
            let late = super::super::super::pso_async::build_is_late();
            let _ = small_tx.send((tid, name, prio, late));
        }),
    }));

    let (probe_tid, probe_name, probe_prio) = probe_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("Tier-0 cache probe must run while Tier-2 blocks ucl-pso-whole");
    let (cached_tid, cached_name, cached_prio, cached_late) = cached_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("Tier-0 cached job must complete while Tier-2 blocks ucl-pso-whole");
    let (small_tid, small_name, small_prio, small_late) = small_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("Tier-0 small job must complete while Tier-2 blocks ucl-pso-whole");

    // Tier-2 job must still be blocked when both Tier-0 jobs have completed.
    assert!(slow_done_rx.try_recv().is_err());

    assert_eq!(probe_name.as_deref(), Some("ucl-pso-whole-fast"));
    assert_eq!(probe_prio, THREAD_PRIORITY_NORMAL);
    assert_eq!(cached_name.as_deref(), Some("ucl-pso-whole-fast"));
    assert_eq!(cached_prio, THREAD_PRIORITY_NORMAL);
    assert!(cached_late);
    assert_eq!(small_name.as_deref(), Some("ucl-pso-whole-fast"));
    assert_eq!(small_prio, THREAD_PRIORITY_NORMAL);
    assert!(small_late);
    assert_eq!(probe_tid, cached_tid);
    assert_eq!(cached_tid, small_tid);
    assert_ne!(cached_tid, slow_tid);

    // Verify `ucl-pso-whole-fast` also survives a panicking Tier-0 job and runs follow-up work
    // while `ucl-pso-whole` is still occupied by Tier-2.
    assert!(super::enqueue_whole_entry(WholeEntry {
        fast: true,
        probe_fast: None,
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(|| panic!("injected fast whole-PSO worker panic")),
    }));
    let (after_tx, after_rx) = mpsc::channel();
    assert!(super::enqueue_whole_entry(WholeEntry {
        fast: true,
        probe_fast: None,
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(move || {
            let tid = std::thread::current().id();
            let prio = unsafe { GetThreadPriority(GetCurrentThread()) };
            let late = super::super::super::pso_async::build_is_late();
            let _ = after_tx.send((tid, prio, late));
        }),
    }));
    let (after_tid, after_prio, after_late) = after_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("follow-up Tier-0 job ran after fast-worker panic");
    assert_eq!(after_tid, cached_tid);
    assert_eq!(after_prio, THREAD_PRIORITY_NORMAL);
    assert!(after_late);

    // Release the Tier-2 job and confirm it exits cleanly.
    drop(release_guard);
    slow_done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("blocking Tier-2 job finished after release");
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn whole_queue_two_workers_classify_and_wake_idle_slow_worker() {
    use std::sync::mpsc;
    use std::time::Duration;

    struct CloseOnDrop(Arc<WholeQueue>);
    impl Drop for CloseOnDrop {
        fn drop(&mut self) {
            self.0.close();
        }
    }

    let queue = Arc::new(WholeQueue::new());
    let close_guard = CloseOnDrop(Arc::clone(&queue));
    let slow_tiers = Arc::new(Mutex::new(Vec::<WholeTier>::new()));

    let fast_q = Arc::clone(&queue);
    let fast_worker = std::thread::spawn(move || {
        while let Some(job) = fast_q.pop_fast() {
            job();
        }
    });
    let slow_q = Arc::clone(&queue);
    let slow_tiers_w = Arc::clone(&slow_tiers);
    let slow_worker = std::thread::spawn(move || {
        while let Some((job, tier)) = slow_q.pop_slow() {
            slow_tiers_w.lock().unwrap().push(tier);
            job();
        }
    });

    // Block the slow worker on an in-flight Tier-2 job.
    let (gate_in_tx, gate_in_rx) = mpsc::channel();
    let (gate_rel_tx, gate_rel_rx) = mpsc::channel();
    assert!(queue.push(WholeEntry {
        fast: false,
        probe_fast: None,
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(move || {
            let _ = gate_in_tx.send(());
            let _ = gate_rel_rx.recv();
        }),
    }));
    gate_in_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("gate entered slow worker");

    // Push a cached Tier-0 job and a probed Tier-1 job while the slow worker is held.
    let (t0_tx, t0_rx) = mpsc::channel();
    assert!(queue.push(WholeEntry {
        fast: false,
        probe_fast: Some(Box::new(|| true)),
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(move || {
            let _ = t0_tx.send(());
        }),
    }));
    let (t1_tx, t1_rx) = mpsc::channel();
    assert!(queue.push(WholeEntry {
        fast: false,
        probe_fast: Some(Box::new(|| false)),
        shrunk_hits: Arc::new(AtomicU32::new(5)),
        job: Box::new(move || {
            let _ = t1_tx.send(());
        }),
    }));

    t0_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("Tier-0 job must complete on fast worker while slow worker is blocked");
    assert!(t1_rx.try_recv().is_err());

    let _ = gate_rel_tx.send(());
    t1_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("probed Tier-1 job ran after slow worker released");

    // Now the slow worker is idle in `pop_slow()`. Push a probed Tier-2 job whose probe sleeps
    // briefly so `slow_worker` returns to `cv.wait` after `push()`'s notify, proving
    // `classify_incoming()` explicitly wakes `pop_slow()` when placing an item in `slow`.
    let (t2_tx, t2_rx) = mpsc::channel();
    assert!(queue.push(WholeEntry {
        fast: false,
        probe_fast: Some(Box::new(|| {
            std::thread::sleep(Duration::from_millis(20));
            false
        })),
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(move || {
            let _ = t2_tx.send(());
        }),
    }));
    t2_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("classify_incoming must wake idle pop_slow worker");

    drop(close_guard);
    fast_worker.join().expect("fast worker joined cleanly");
    slow_worker.join().expect("slow worker joined cleanly");
    assert_eq!(
        *slow_tiers.lock().unwrap(),
        vec![WholeTier::Speculative, WholeTier::Shrunk, WholeTier::Speculative]
    );
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn whole_queue_tier0_pops_highest_dynamic_shrunk_hits_first_and_slow_worker_helps() {
    let queue = WholeQueue::new();
    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

    let hits_a = Arc::new(AtomicU32::new(0));
    let hits_b = Arc::new(AtomicU32::new(0));
    let hits_c = Arc::new(AtomicU32::new(4));

    let push = |label: &'static str, hits: Arc<AtomicU32>, fast: bool| {
        let out = Arc::clone(&order);
        assert!(queue.push(WholeEntry {
            fast,
            probe_fast: (!fast).then(|| Box::new(|| true) as FastProbe),
            shrunk_hits: hits,
            job: Box::new(move || out.lock().unwrap().push(label)),
        }));
    };

    push("t0-a", Arc::clone(&hits_a), true);
    push("t0-b", Arc::clone(&hits_b), false);
    push("t0-c", Arc::clone(&hits_c), true);

    // Promote t0-b dynamically past t0-c before popping via pop_fast.
    hits_b.fetch_add(8, Ordering::Release);
    queue.close();

    // First pop_fast classifies t0-b (probed fast) and pops highest dynamic hits: t0-b (8).
    let j1 = queue.pop_fast().expect("j1");
    j1();
    // Next, an idle slow worker (`pop_slow`) with empty `slow` helps drain `tier0`: t0-c (4).
    let (j2, tier2) = queue.pop_slow().expect("j2");
    assert_eq!(tier2, WholeTier::Fast);
    j2();
    // Finally t0-a (0).
    let j3 = queue.pop_fast().expect("j3");
    j3();
    assert!(queue.pop_fast().is_none());
    assert!(queue.pop_slow().is_none());

    assert_eq!(*order.lock().unwrap(), vec!["t0-b", "t0-c", "t0-a"]);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn whole_queue_tier0_cached_and_small_overtake_tier1_and_tier2() {
    use std::sync::mpsc;
    use std::time::Duration;

    let queue = Arc::new(WholeQueue::new());
    let (gate_entered_tx, gate_entered_rx) = mpsc::channel();
    let (gate_release_tx, gate_release_rx) = mpsc::channel();
    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let tiers = Arc::new(Mutex::new(Vec::<WholeTier>::new()));
    let probe_thread = Arc::new(Mutex::new(None::<std::thread::ThreadId>));
    let caller_tid = std::thread::current().id();

    let worker_queue = Arc::clone(&queue);
    let worker_tiers = Arc::clone(&tiers);
    let worker = std::thread::spawn(move || {
        let worker_tid = std::thread::current().id();
        while let Some((job, tier)) = worker_queue.pop() {
            worker_tiers.lock().unwrap().push(tier);
            job();
        }
        worker_tid
    });

    // Hold the worker busy while we enqueue jobs across all three tiers.
    assert!(queue.push(WholeEntry {
        fast: true,
        probe_fast: None,
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(move || {
            let _ = gate_entered_tx.send(());
            let _ = gate_release_rx.recv();
        }),
    }));
    gate_entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("gate job entered worker");

    let push_label = |label: &'static str, fast: bool, probe_fast: Option<FastProbe>, hits: u32| {
        let order = Arc::clone(&order);
        assert!(queue.push(WholeEntry {
            fast,
            probe_fast,
            shrunk_hits: Arc::new(AtomicU32::new(hits)),
            job: Box::new(move || order.lock().unwrap().push(label)),
        }));
    };

    // Enqueue Tier 2 (speculative), then Tier 1 (actively shrinking), then Tier 0 (cached blob),
    // then Tier 0 (small PSO).
    push_label("tier2-cold", false, Some(Box::new(|| false)), 0);
    push_label("tier1-shrunk", false, Some(Box::new(|| false)), 42);
    let probe_thread_ref = Arc::clone(&probe_thread);
    push_label(
        "tier0-cached",
        false,
        Some(Box::new(move || {
            *probe_thread_ref.lock().unwrap() = Some(std::thread::current().id());
            true
        })),
        0,
    );
    push_label("tier0-small", true, None, 0);

    // Cache probe must not run synchronously on the enqueuing (title) thread.
    assert_eq!(*probe_thread.lock().unwrap(), None);

    let _ = gate_release_tx.send(());
    queue.close();
    let worker_tid = worker.join().expect("worker joined cleanly");

    assert_eq!(
        *probe_thread.lock().unwrap(),
        Some(worker_tid),
        "cache probe must run on the worker thread, not the caller thread"
    );
    assert_ne!(worker_tid, caller_tid);
    assert_eq!(
        *order.lock().unwrap(),
        vec!["tier0-cached", "tier0-small", "tier1-shrunk", "tier2-cold"]
    );
    assert_eq!(
        *tiers.lock().unwrap(),
        vec![
            WholeTier::Fast,
            WholeTier::Fast,
            WholeTier::Fast,
            WholeTier::Shrunk,
            WholeTier::Speculative,
        ]
    );
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn whole_queue_tier1_pops_highest_dynamic_shrunk_hits_first() {
    let queue = WholeQueue::new();
    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

    let hits_a = Arc::new(AtomicU32::new(5));
    let hits_b = Arc::new(AtomicU32::new(0));
    let hits_c = Arc::new(AtomicU32::new(1));
    let hits_d = Arc::new(AtomicU32::new(0));

    let push = |label: &'static str, hits: &Arc<AtomicU32>| {
        let order = Arc::clone(&order);
        assert!(queue.push(WholeEntry {
            fast: false,
            probe_fast: None,
            shrunk_hits: Arc::clone(hits),
            job: Box::new(move || order.lock().unwrap().push(label)),
        }));
    };

    push("a-started-5", &hits_a);
    push("b-promoted-10", &hits_b);
    push("c-later-25", &hits_c);
    push("d-stays-0", &hits_d);

    let run_next = |msg: &str, expected_tier: WholeTier| {
        let (job, tier) = queue.pop().expect(msg);
        assert_eq!(tier, expected_tier, "{msg}");
        job();
    };

    // Promote B from Tier 2 (0) to Tier 1 (10) AFTER enqueue -> B must overtake A (5).
    hits_b.fetch_add(10, Ordering::Release);
    run_next("first pop", WholeTier::Shrunk);

    // Surge C from 1 to 25 AFTER pop 1 -> C must overtake A (5).
    hits_c.fetch_add(24, Ordering::Release);
    run_next("second pop", WholeTier::Shrunk);
    run_next("third pop", WholeTier::Shrunk);
    run_next("fourth pop", WholeTier::Speculative);

    queue.close();
    assert!(queue.pop().is_none());
    assert_eq!(
        *order.lock().unwrap(),
        vec!["b-promoted-10", "c-later-25", "a-started-5", "d-stays-0"]
    );
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn whole_queue_preserves_fifo_within_each_priority_tier() {
    let queue = WholeQueue::new();
    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

    let push = |label: &'static str, fast: bool, probe_fast: Option<FastProbe>, hits: u32| {
        let order = Arc::clone(&order);
        assert!(queue.push(WholeEntry {
            fast,
            probe_fast,
            shrunk_hits: Arc::new(AtomicU32::new(hits)),
            job: Box::new(move || order.lock().unwrap().push(label)),
        }));
    };

    // Interleave >= 4 entries per tier so swap_remove shuffles the backing Vecs.
    push("t2-1", false, None, 0);
    push("t1-a-1", false, None, 7);
    push("t0-1", true, None, 0);
    push("t2-2", false, None, 0);
    push("t1-a-2", false, None, 7);
    push("t0-2", false, Some(Box::new(|| true)), 0);
    push("t2-3", false, None, 0);
    push("t1-a-3", false, None, 7);
    push("t0-3", true, None, 0);
    push("t2-4", false, None, 0);
    push("t1-a-4", false, None, 7);
    push("t0-4", false, Some(Box::new(|| true)), 0);

    queue.close();
    let mut tiers = Vec::new();
    while let Some((job, tier)) = queue.pop() {
        tiers.push(tier);
        job();
    }

    assert_eq!(
        *order.lock().unwrap(),
        vec![
            "t0-1", "t0-2", "t0-3", "t0-4",
            "t1-a-1", "t1-a-2", "t1-a-3", "t1-a-4",
            "t2-1", "t2-2", "t2-3", "t2-4",
        ]
    );
    assert_eq!(
        tiers,
        vec![
            WholeTier::Fast, WholeTier::Fast, WholeTier::Fast, WholeTier::Fast,
            WholeTier::Shrunk, WholeTier::Shrunk, WholeTier::Shrunk, WholeTier::Shrunk,
            WholeTier::Speculative, WholeTier::Speculative, WholeTier::Speculative, WholeTier::Speculative,
        ]
    );
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn whole_queue_survives_panicking_probe_and_rejects_push_after_close() {
    let queue = WholeQueue::new();
    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

    let o1 = Arc::clone(&order);
    assert!(queue.push(WholeEntry {
        fast: false,
        probe_fast: Some(Box::new(|| panic!("injected probe panic"))),
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(move || o1.lock().unwrap().push("after-panicking-probe")),
    }));
    let o2 = Arc::clone(&order);
    assert!(queue.push(WholeEntry {
        fast: true,
        probe_fast: Some(Box::new(|| panic!("fast=true must skip probe_fast"))),
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(move || o2.lock().unwrap().push("fast-job")),
    }));

    queue.close();
    assert!(!queue.push(WholeEntry {
        fast: true,
        probe_fast: None,
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job: Box::new(|| panic!("rejected job must not run")),
    }));

    let mut tiers = Vec::new();
    while let Some((job, tier)) = queue.pop() {
        tiers.push(tier);
        job();
    }
    assert_eq!(*order.lock().unwrap(), vec!["fast-job", "after-panicking-probe"]);
    assert_eq!(tiers, vec![WholeTier::Fast, WholeTier::Speculative]);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn compute_blob_cached_detects_ram_and_disk_blobs() {
    let dxil = b"ucl-whole-prio-ram-probe-unique-dxil-payload";
    let rs = 0x7E57_9100_0001usize;
    let flags = 0i32;
    let key = super::super::compute_blob_key_for(dxil, rs, flags, 0);

    struct ForgetBlob((u64, usize, i32));
    impl Drop for ForgetBlob {
        fn drop(&mut self) {
            super::super::COMPUTE_BLOBS.forget(self.0);
        }
    }

    assert!(!super::super::compute_blob_cached(
        rs,
        dxil,
        flags,
        0,
        &[],
        ComputeBuild::DirectChain,
        driver_cache::DriverCacheScope::Unknown,
    ));
    let _cleanup = ForgetBlob(key);
    assert!(super::super::COMPUTE_BLOBS.admit(
        key,
        Arc::new(vec![1, 2, 3, 4]),
        super::super::COMPUTE_BLOBS_MAX,
    ));
    assert!(super::super::compute_blob_cached(
        rs,
        dxil,
        flags,
        0,
        &[],
        ComputeBuild::DirectChain,
        driver_cache::DriverCacheScope::Unknown,
    ));
    // NodeMask = 1 canonicalizes to 0 just like `compute_container`.
    assert!(super::super::compute_blob_cached(
        rs,
        dxil,
        flags,
        1,
        &[],
        ComputeBuild::DirectChain,
        driver_cache::DriverCacheScope::Unknown,
    ));
    assert!(!super::super::compute_blob_cached(
        rs + 16,
        dxil,
        flags,
        0,
        &[],
        ComputeBuild::DirectChain,
        driver_cache::DriverCacheScope::Unknown,
    ));

    // Disk read-only metadata probe (`driver_cache::has_blob`).
    let dir = std::env::temp_dir().join(format!(
        "ucl-whole-prio-has-blob-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    struct RemoveDir(std::path::PathBuf);
    impl Drop for RemoveDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _dir_guard = RemoveDir(dir.clone());

    let missing = dir.join("missing.chain.pso");
    let empty = dir.join("empty.chain.pso");
    let populated = dir.join("populated.chain.pso");
    std::fs::write(&empty, b"").unwrap();
    std::fs::write(&populated, b"cached-driver-blob").unwrap();

    assert!(!driver_cache::has_blob(&missing));
    assert!(!driver_cache::has_blob(&dir));
    assert!(!driver_cache::has_blob(&empty));
    assert!(driver_cache::has_blob(&populated));
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn two_reservations_share_the_total() {
    let group = 187 << 10;
    let ledger = Ledger::new();
    let mut second_bytes = None;
    let first = ledger
        .create_with(256 * MB, group, 256 * MB, None, 384 * MB, |bytes| {
            // While the first buffer is still being created, a second thread sees its reservation
            // already charged and only receives the remaining room (128 MiB).
            let second = ledger
                .create_with(256 * MB, group, 256 * MB, None, 384 * MB, Some)
                .unwrap()
                .unwrap();
            second_bytes = Some(second.1);
            Some(bytes)
        })
        .unwrap()
        .unwrap();
    assert_eq!(first.1, 256 * MB);
    assert_eq!(second_bytes, Some(128 * MB));
    assert_eq!(ledger.charged_bytes(), 384 * MB);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn stale_plan_must_not_commit() {
    let group = 187 << 10;
    let ledger = Ledger::new();
    let mut raced = false;
    let res = ledger
        .reserve_hook(256 * MB, group, 256 * MB, None, 384 * MB, |planned| {
            if !raced {
                assert_eq!(planned, 256 * MB);
                raced = true;
                let other = ledger.reserve(256 * MB, group, 256 * MB, None, 384 * MB).unwrap();
                assert_eq!(other.bytes(), 256 * MB);
                other.commit();
            }
        })
        .unwrap();
    assert!(raced);
    assert_eq!(res.bytes(), 128 * MB, "raced reservation must replan instead of committing stale 256 MiB");
    assert_eq!(res.commit(), 384 * MB);
    assert_eq!(ledger.charged_bytes(), 384 * MB);

    // When a concurrent charge removes room while the caller already holds a small buffer,
    // replanning drops the make and keeps `had`.
    let ledger2 = Ledger::new();
    let mut raced2 = false;
    let kept = ledger2.reserve_hook(60 * MB, group, 64 * MB, Some(16 * MB), 384 * MB, |planned| {
        if !raced2 {
            assert_eq!(planned, 60 * MB);
            raced2 = true;
            ledger2.charged.store(380 * MB, Ordering::Release);
        }
    });
    assert!(raced2);
    assert!(kept.is_none(), "replan with no room must keep `had` without charging");
    assert_eq!(ledger2.charged_bytes(), 380 * MB);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn failed_create_rolls_back() {
    let group = 187 << 10;
    let ledger = Ledger::new();
    let failed = ledger.create_with(256 * MB, group, 256 * MB, None, 384 * MB, |bytes| {
        assert_eq!(bytes, 256 * MB);
        assert_eq!(ledger.charged_bytes(), 256 * MB);
        None::<()>
    });
    assert!(failed.is_err());
    assert_eq!(ledger.charged_bytes(), 0, "failed create must roll back reservation");

    // Dropping an uncommitted reservation directly also rolls back.
    {
        let res = ledger.reserve(64 * MB, group, 256 * MB, None, 384 * MB).unwrap();
        assert_eq!(res.bytes(), 64 * MB);
        assert_eq!(ledger.charged_bytes(), 64 * MB);
    }
    assert_eq!(ledger.charged_bytes(), 0);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn over_budget_returns_least_immediately() {
    use std::sync::mpsc;
    use std::time::Duration;

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let group = 187 << 10;
        let ledger = Ledger::new();
        ledger.charged.store(1000 * MB, Ordering::Release);
        let mut attempts = 0usize;
        let res = ledger
            .reserve_hook(256 * MB, group, 256 * MB, None, 384 * MB, |_| attempts += 1)
            .unwrap();
        let bytes = res.bytes();
        let charged = res.commit();
        let _ = tx.send((attempts, bytes, charged, ledger.charged_bytes()));
    });
    let (attempts, bytes, charged, final_charged) = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("over-budget reserve must return LEAST immediately without spinning");
    assert_eq!(attempts, 1);
    assert_eq!(bytes, LEAST);
    assert_eq!(charged, 1000 * MB + LEAST);
    assert_eq!(final_charged, 1000 * MB + LEAST);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn retired_scratch_stays_charged_until_freed() {
    let group = 187 << 10;
    let ledger = Ledger::new();
    let r1 = ledger.reserve(256 * MB, group, 256 * MB, None, 384 * MB).unwrap();
    assert_eq!(r1.bytes(), 256 * MB);
    r1.commit();

    // Retiring with deferral keeps the 256 MiB charged until late_release frees it.
    let raw = 0x7E57_9001usize;
    assert_eq!(ledger.retire(raw, 256 * MB, true), 256 * MB);
    assert_eq!(ledger.charged_bytes(), 256 * MB);
    assert_eq!(ledger.retired_bytes(), 256 * MB);

    // A new reservation while the retired scratch waits only sees the remaining 128 MiB room.
    let r2 = ledger.reserve(256 * MB, group, 256 * MB, None, 384 * MB).unwrap();
    assert_eq!(r2.bytes(), 128 * MB);
    drop(r2); // roll back r2 so only the retired 256 MiB remains charged

    // Removing before driver Release keeps charge until gone_after runs.
    let gone = ledger.gone_before(raw);
    assert_eq!(gone, Some(256 * MB));
    assert_eq!(ledger.charged_bytes(), 256 * MB);
    assert_eq!(ledger.retired_bytes(), 256 * MB);

    ledger.gone_after(gone.unwrap());
    assert_eq!(ledger.charged_bytes(), 0);
    assert_eq!(ledger.retired_bytes(), 0);

    // Full room is restored once the retired scratch is actually freed.
    let r3 = ledger.reserve(256 * MB, group, 256 * MB, None, 384 * MB).unwrap();
    assert_eq!(r3.bytes(), 256 * MB);
    r3.commit();
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn gone_once_only_known_addresses() {
    let group = 187 << 10;
    let ledger = Ledger::new();
    let raw = 0x7E57_9002usize;
    let unknown = 0x7E57_9999usize;

    // Fast path when retired == 0 returns None immediately.
    assert_eq!(ledger.gone_before(unknown), None);

    let r1 = ledger.reserve(128 * MB, group, 256 * MB, None, 384 * MB).unwrap();
    r1.commit();
    ledger.retire(raw, 128 * MB, true);

    // Unknown address does not affect pending, retired, or charged.
    assert_eq!(ledger.gone_before(unknown), None);
    assert_eq!(ledger.charged_bytes(), 128 * MB);
    assert_eq!(ledger.retired_bytes(), 128 * MB);

    // First gone_before claims the entry; a second call for the same address returns None
    // (no double-subtract / underflow).
    let first = ledger.gone_before(raw);
    assert_eq!(first, Some(128 * MB));
    assert_eq!(ledger.gone_before(raw), None);
    ledger.gone_after(first.unwrap());
    assert_eq!(ledger.charged_bytes(), 0);
    assert_eq!(ledger.retired_bytes(), 0);
    assert_eq!(ledger.gone_before(raw), None);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn synchronous_retire_frees_now() {
    let group = 187 << 10;
    let ledger = Ledger::new();
    let raw = 0x7E57_9003usize;

    let r1 = ledger.reserve(256 * MB, group, 256 * MB, None, 384 * MB).unwrap();
    r1.commit();
    assert_eq!(ledger.retire(raw, 256 * MB, false), 0);
    assert_eq!(ledger.charged_bytes(), 0, "synchronous retire must release charge immediately");
    assert_eq!(ledger.retired_bytes(), 0);
    assert_eq!(ledger.gone_before(raw), None);

    let r2 = ledger.reserve(256 * MB, group, 256 * MB, None, 384 * MB).unwrap();
    assert_eq!(r2.bytes(), 256 * MB);
    r2.commit();
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn retired_switch_parses() {
    assert!(!retired_on(Some("0")));
    assert!(!retired_on(Some(" 0 \n")));
    assert!(retired_on(None));
    assert!(retired_on(Some("1")));
    assert!(retired_on(Some("")));
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn plan_reports_shrink() {
    let group = 187 << 10;
    assert_eq!(
        scratch_plan(256 * MB, group, 256 * MB, None, 0, 384 * MB),
        ScratchPlan { bytes: 256 * MB, make: true, shrunk: false }
    );
    assert_eq!(
        scratch_plan(256 * MB, group, 256 * MB, None, 256 * MB, 384 * MB),
        ScratchPlan { bytes: 128 * MB, make: true, shrunk: true }
    );
    assert_eq!(
        scratch_plan(256 * MB, group, 256 * MB, None, 1000 * MB, 384 * MB),
        ScratchPlan { bytes: LEAST, make: true, shrunk: true }
    );
    // Single group exceeding budget/room still gets `want == group` (not shrunk).
    assert_eq!(
        scratch_plan(9 * MB, 9 * MB, 4 * MB, None, 400 * MB, 384 * MB),
        ScratchPlan { bytes: 9 * MB, make: true, shrunk: false }
    );
    // Reusing a smaller `had` because no room remains is still shrunk; reusing a sufficient one is not.
    assert_eq!(
        scratch_plan(60 * MB, group, 64 * MB, Some(16 * MB), 380 * MB, 384 * MB),
        ScratchPlan { bytes: 16 * MB, make: false, shrunk: true }
    );
    assert_eq!(
        scratch_plan(60 * MB, group, 64 * MB, Some(64 * MB), 380 * MB, 384 * MB),
        ScratchPlan { bytes: 64 * MB, make: false, shrunk: false }
    );

    // Ledger::create_with carries `shrunk` through to the caller.
    let ledger = Ledger::new();
    let first = ledger.create_with(256 * MB, group, 256 * MB, None, 384 * MB, Some).unwrap().unwrap();
    assert!(!first.3);
    let second = ledger.create_with(256 * MB, group, 256 * MB, None, 384 * MB, Some).unwrap().unwrap();
    assert_eq!(second.1, 128 * MB);
    assert!(second.3, "shrunk reservation must report shrunk = true");
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn inner_dispatch_chain_skips_signature_table_only_for_compute_pieces() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
    };
    let reads = std::cell::Cell::new(0);
    let classify = |mask: u16| {
        let kind = super::super::EI_NOTE_KIND.with(|k| k.get());
        super::super::pc_indirect_is_compute(super::super::suppresses_pc_ei_note(kind), || {
            reads.set(reads.get() + 1);
            mask
        })
    };
    let compute = 1u16 << D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0;
    let mesh = 1u16 << D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH.0;
    let indexed = 1u16 << D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED.0;
    super::super::with_ei_note_kind("dispatch chain", || {
        for _ in 0..16 {
            assert!(classify(0));
            assert!(classify(compute));
        }
    });
    assert_eq!(reads.get(), 0);
    assert!(!classify(0));
    assert!(!classify(mesh));
    assert!(!classify(indexed));
    assert!(classify(compute));
    assert!(classify(compute | indexed));
    assert_eq!(reads.get(), 5);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn inner_dispatch_chain_suppresses_pc_ei_notes_and_restores_kind_on_unwind() {
    assert!(super::super::suppresses_pc_ei_note("dispatch chain"));
    assert!(!super::super::suppresses_pc_ei_note("title PC call"));

    let before = super::super::EI_NOTE_KIND.with(|k| k.get());
    assert_eq!(before, "title PC call");
    let saw_suppressed = super::super::with_ei_note_kind("dispatch chain", || {
        super::super::suppresses_pc_ei_note(super::super::EI_NOTE_KIND.with(|k| k.get()))
    });
    assert!(saw_suppressed);
    assert_eq!(super::super::EI_NOTE_KIND.with(|k| k.get()), "title PC call");

    let panicked = std::panic::catch_unwind(|| {
        super::super::super::dred::without_pipeline_markers(|| {
            super::super::with_ei_note_kind("dispatch chain", || {
                panic!("unwind inner dispatch chain guard");
            });
        });
    });
    assert!(panicked.is_err());
    assert_eq!(super::super::EI_NOTE_KIND.with(|k| k.get()), "title PC call");
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn indirect_stats_switch_parses() {
    assert!(!indirect_stats_on(None));
    assert!(!indirect_stats_on(Some("")));
    assert!(!indirect_stats_on(Some("0")));
    assert!(!indirect_stats_on(Some("false")));
    assert!(!indirect_stats_on(Some("true")));
    assert!(!indirect_stats_on(Some("2")));
    assert!(indirect_stats_on(Some("1")));
    assert!(indirect_stats_on(Some(" 1 \n")));
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn indirect_stats_decode_and_format_cover_all_bins_and_overflows() {
    let empty = IndirectStats::decode(&[0u32; INDIRECT_STATS_WORDS]);
    assert!(empty.is_empty());
    assert_eq!(
        empty.format_line(16),
        "compute split indirect stats: calls=0 zero_grid=0 overflow_whole=0 overflow_no_whole=0 max_needed=0 (configured=16) rounds=[none]"
    );

    let mut raw = [0u32; INDIRECT_STATS_WORDS];
    raw[0] = 100; // calls
    raw[1] = 4; // zero_grid
    raw[2] = 3; // overflow_whole
    raw[3] = 2; // overflow_no_whole
    raw[4] = 48; // max_needed
    raw[5] = 4; // r = 0
    raw[6] = 50; // r = 1
    raw[7] = 20; // r = 2
    raw[21] = 10; // r = 16
    raw[22] = 7; // r = 17..=32
    raw[23] = 4; // r > 32
    let decoded = IndirectStats::decode(&raw);
    assert!(!decoded.is_empty());
    assert_eq!(decoded.calls, 100);
    assert_eq!(decoded.zero_grid, 4);
    assert_eq!(decoded.overflow_whole, 3);
    assert_eq!(decoded.overflow_dropped, 2);
    assert_eq!(decoded.max_needed, 48);
    assert_eq!(decoded.rounds[0], 4);
    assert_eq!(decoded.rounds[1], 50);
    assert_eq!(decoded.rounds[2], 20);
    assert_eq!(decoded.rounds[16], 10);
    assert_eq!(decoded.rounds_17_32, 7);
    assert_eq!(decoded.rounds_gt_32, 4);
    assert_eq!(
        decoded.format_line(16),
        "compute split indirect stats: calls=100 zero_grid=4 overflow_whole=3 overflow_no_whole=2 max_needed=48 (configured=16) rounds=[0=4 1=50 2=20 16=10 17..32=7 >32=4]"
    );

    let mut overflow_only = [0u32; INDIRECT_STATS_WORDS];
    overflow_only[0] = 5;
    overflow_only[2] = 2;
    overflow_only[3] = 3;
    overflow_only[4] = u32::MAX;
    let decoded_overflow = IndirectStats::decode(&overflow_only);
    assert!(!decoded_overflow.is_empty());
    assert_eq!(
        decoded_overflow.format_line(32),
        "compute split indirect stats: calls=5 zero_grid=0 overflow_whole=2 overflow_no_whole=3 max_needed=4294967295 (configured=32) rounds=[none]"
    );
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn counts_line_formats_indirect_and_live_buffer_metrics() {
    let base = [
        3,       // programs
        9,       // pieces
        10,      // direct dispatches
        25,      // slabs
        64 * MB, // live bytes
        128 * MB,// peak bytes
        256 * MB,// wanted bytes
        32 * MB, // retired bytes
        96 * MB, // retired peak bytes
        2,       // shrunk
        1,       // shrunk-without-whole
        17,      // longest create ms
        4,       // live bufs
        0,       // indirect dispatches
        0,       // indirect pieces
        0,       // indirect with-whole
        0,       // indirect shrunk
        14,      // scratch creates
        123_400, // scratch create total us (123.4 ms)
        0,       // direct whole fast-path
        0,       // indirect whole fast-path
        0,       // r1-whole-tail indirect calls
        0,       // shrunk-rounds-scaled indirect calls
        0,       // pieces released
        0,       // whole-dxil bytes freed
        0,       // shrunk-rounds-capped indirect calls
        0,       // max wanted scaled rounds before cap
        0,       // last applied round cap
        0,       // shrunk indirect dispatches resolved via bounded whole wait
    ];
    let mut with_indirect = base;
    with_indirect[13] = 12;
    with_indirect[14] = 36;
    with_indirect[15] = 8;
    with_indirect[16] = 5;
    with_indirect[19] = 3;
    with_indirect[20] = 7;
    with_indirect[21] = 4;
    with_indirect[22] = 2;
    assert_ne!(base, with_indirect, "indirect-only increments must change the logged snapshot");
    let mut with_more_creates = base;
    with_more_creates[17] = 15;
    with_more_creates[18] = 124_000;
    assert_ne!(base, with_more_creates, "create-only increments must change the logged snapshot");
    let mut with_fastpath = base;
    with_fastpath[19] = 1;
    assert_ne!(base, with_fastpath, "whole fast-path increments must change the logged snapshot");
    let mut with_r1 = base;
    with_r1[21] = 1;
    assert_ne!(base, with_r1, "r1-whole-tail increments must change the logged snapshot");
    let mut with_scaled = base;
    with_scaled[22] = 1;
    assert_ne!(base, with_scaled, "shrunk-scaled increments must change the logged snapshot");
    assert_eq!(
        format_counts_line(&with_indirect),
        "compute split: 3 programs split, 9 pieces built, 10 chained dispatches issued in 25 slabs, 10 whole fast-path (3 direct, 7 indirect); indirect 12 (36 pieces, 8 with-whole, 4 r1-whole-tail, 5 shrunk, 2 shrunk-scaled); scratch 64 MiB (4 live bufs, most 128, largest dispatch 256 in one slab), retired 32 MiB (most 96), shrunk 2, shrunk-without-whole 1, 14 creates (123.4 ms total, longest 17 ms)"
    );
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn scratch_create_window_formats_and_resets() {
    use std::time::Duration;

    let metrics = ScratchCreateMetrics::new();
    assert_eq!(metrics.cumulative(), (0, 0, 0));
    assert_eq!(metrics.take_status_line(), None);

    metrics.record(Duration::from_micros(500));
    metrics.record(Duration::from_micros(12_300));
    metrics.record(Duration::from_millis(472));
    assert_eq!(metrics.cumulative(), (3, 484_800, 472));
    assert_eq!(
        metrics.take_status_line().as_deref(),
        Some("split scratch creates (2 s): 3 creates, 484.8 ms total, 472 ms max (cum 3 creates, 484.8 ms total, 472 ms longest)")
    );
    assert_eq!(metrics.take_status_line(), None, "quiet follow-up window stays silent");

    metrics.record(Duration::from_micros(400));
    assert_eq!(metrics.cumulative(), (4, 485_200, 472));
    assert_eq!(
        metrics.take_status_line().as_deref(),
        Some("split scratch creates (2 s): 1 creates, 0.4 ms total, 0 ms max (cum 4 creates, 485.2 ms total, 472 ms longest)")
    );
    assert_eq!(metrics.take_status_line(), None, "second quiet follow-up window stays silent");
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn is_split_returns_false_for_unknown_pso() {
    assert!(!is_split(0x7E57_DEAD));
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn execute_indirect_with_brackets_only_split_recordings_and_updates_counters() {
    let _gpu_lock = GPU_SCRATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    let _off = TestPreferWholeGuard::disable();
    let _r1_off = R1WholeTailGuard::disable();
    unsafe {
        let mut dev = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        }
        let dev = dev.unwrap();
        let Some((first, rs)) = chain_for_test(&dev, true) else {
            return crate::gpu::recomp::runner::skip_test("no DXC");
        };
        let key = first.as_raw() as usize;
        let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
        super::super::adopt(list.as_raw(), Kind::CommandList);
        let allocator = alloc.as_raw() as usize;
        // Start without a backing allocator so the `allocator == 0` guard is exercised even when
        // `alloc_pool::enabled()` is true (`list_x::on_create` registers non-zero allocators with `alloc_pool`).
        super::super::super::alloc_pool::forget_list(list.as_raw() as usize);
        super::super::super::list_x::on_create(list.as_raw(), 0, 0, ty);
        let args = pso::chain_commands_buffer(&dev, 1).unwrap();

        struct Cleanup {
            dev_raw: usize,
            list_ptr: *mut c_void,
            allocator: usize,
            key: usize,
            closed: bool,
        }
        impl Cleanup {
            unsafe fn close(&mut self) -> HRESULT {
                self.closed = true;
                type Close = unsafe extern "system" fn(*mut c_void) -> HRESULT;
                let close: Close = std::mem::transmute(super::super::orig_fn(self.list_ptr, 9));
                close(self.list_ptr)
            }
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                unsafe {
                    if !self.closed {
                        let _ = self.close();
                    }
                    allocator_reset(self.allocator);
                    list_reset(self.list_ptr as usize);
                    forget(self.key);
                    super::super::super::alloc_pool::forget_list(self.list_ptr as usize);
                    super::super::super::alloc_pool::remove_for_test(self.allocator);
                    scratch_pool::remove_device_for_test(self.dev_raw);
                }
            }
        }
        let mut cleanup = Cleanup {
            dev_raw: dev.as_raw() as usize,
            list_ptr: list.as_raw(),
            allocator,
            key,
            closed: false,
        };
        assert!(is_split(key));

        // Unknown PSO returns Whole without invoking `on_record`.
        let mut recorded = 0u32;
        assert_eq!(
            execute_indirect_with(
                &list, 0x7E57_BEEF, 0x7E57_BEEF, allocator, args.GetGPUVirtualAddress(),
                || recorded += 1,
                |_| Err("unexpected bind for unknown PSO".into()),
            ),
            Ok(Indirect::Whole)
        );
        assert_eq!(recorded, 0);

        // Split PSO with no recording allocator returns Whole without invoking `on_record`.
        assert_eq!(
            execute_indirect_with(
                &list, key, key, 0, args.GetGPUVirtualAddress(),
                || recorded += 1,
                |_| Err("unexpected bind without allocator".into()),
            ),
            Ok(Indirect::Whole)
        );
        assert_eq!(recorded, 0);

        // Split PSO with valid allocator invokes `on_record` once and increments indirect counters.
        super::super::super::list_x::on_create(list.as_raw(), allocator, 0, ty);
        let before_ei = INDIRECT_DISPATCHES.load(Ordering::Relaxed);
        let before_pieces = INDIRECT_PIECES.load(Ordering::Relaxed);
        let before_whole = INDIRECT_WITH_WHOLE.load(Ordering::Relaxed);
        let bind = |root: usize| {
            assert_eq!(root, rs.as_raw() as usize);
            list.SetComputeRootSignature(&rs);
            Ok(())
        };
        assert_eq!(
            execute_indirect_with(
                &list, key, key, allocator, args.GetGPUVirtualAddress(),
                || recorded += 1,
                bind,
            ),
            Ok(Indirect::Ran)
        );
        assert_eq!(recorded, 1);
        assert!(INDIRECT_DISPATCHES.load(Ordering::Relaxed) >= before_ei + 1);
        assert!(INDIRECT_PIECES.load(Ordering::Relaxed) >= before_pieces + 2);
        assert!(INDIRECT_WITH_WHOLE.load(Ordering::Relaxed) >= before_whole + 1);

        assert!(cleanup.close() >= 0);
        drop(cleanup);
        assert!(!is_split(key));
    }
}

#[cfg(feature = "t-d3d12x-real")]
#[repr(C)]
struct FakeCom {
    _vt: *const usize,
}

#[cfg(feature = "t-d3d12x-real")]
#[repr(C)]
struct FakeAdoptedList {
    _vt: *const usize,
    get_type: D3D12_COMMAND_LIST_TYPE,
    get_type_calls: std::sync::atomic::AtomicUsize,
    set_pso_calls: Mutex<Vec<usize>>,
    dispatches: Mutex<Vec<[u32; 3]>>,
}

#[cfg(feature = "t-d3d12x-real")]
unsafe extern "system" fn fake_com_ref(_this: *mut c_void) -> u32 {
    1
}

#[cfg(feature = "t-d3d12x-real")]
unsafe extern "system" fn fake_list_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
    let list = &*(this as *const FakeAdoptedList);
    list.get_type_calls.fetch_add(1, Ordering::Relaxed);
    list.get_type
}

#[cfg(feature = "t-d3d12x-real")]
unsafe extern "system" fn fake_list_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    let list = &*(this as *const FakeAdoptedList);
    list.dispatches.lock().unwrap().push([x, y, z]);
}

#[cfg(feature = "t-d3d12x-real")]
unsafe extern "system" fn fake_list_set_pso(this: *mut c_void, pso: *mut c_void) {
    let list = &*(this as *const FakeAdoptedList);
    list.set_pso_calls.lock().unwrap().push(pso as usize);
}

#[cfg(feature = "t-d3d12x-real")]
unsafe extern "system" fn never_create_pso(
    _: *mut c_void,
    _: *const c_void,
    _: *const GUID,
    _: *mut *mut c_void,
) -> HRESULT {
    E_INVALIDARG
}

#[cfg(feature = "t-d3d12x-real")]
#[derive(Clone, Copy)]
enum FakeWholeState {
    Pending,
    Ready,
    Failed,
}

#[cfg(feature = "t-d3d12x-real")]
struct ChainCleanup {
    key: usize,
    list: usize,
    allocator: usize,
}

#[cfg(feature = "t-d3d12x-real")]
impl Drop for ChainCleanup {
    fn drop(&mut self) {
        forget(self.key);
        if self.list != 0 {
            list_reset(self.list);
            super::super::super::alloc_pool::forget_list(self.list);
        }
        if self.allocator != 0 {
            allocator_reset(self.allocator);
            super::super::super::alloc_pool::remove_for_test(self.allocator);
        }
    }
}

#[cfg(feature = "t-d3d12x-real")]
struct FakeChainFixture {
    // Dropped first so `Chain` releases its COM handles while fake objects and vtables are alive.
    _cleanup: ChainCleanup,
    _class: super::super::TestCommandListClass,
    list: Box<FakeAdoptedList>,
    first: Box<FakeCom>,
    _tail: Box<FakeCom>,
    whole: Box<FakeCom>,
    _rs: Box<FakeCom>,
    _dev: Box<FakeCom>,
    _ext_vt: Vec<usize>,
    _orig_vt: Box<[usize; 64]>,
    _com_vt: Box<[usize; 3]>,
}

#[cfg(feature = "t-d3d12x-real")]
impl FakeChainFixture {
    unsafe fn new(
        state: FakeWholeState,
        get_type: D3D12_COMMAND_LIST_TYPE,
        allocator: usize,
    ) -> Self {
        let com_vt = Box::new([0usize, fake_com_ref as usize, fake_com_ref as usize]);
        let mut orig_vt = Box::new([0usize; 64]);
        orig_vt[1] = fake_com_ref as usize;
        orig_vt[2] = fake_com_ref as usize;
        orig_vt[8] = fake_list_get_type as usize;
        orig_vt[14] = fake_list_dispatch as usize;
        orig_vt[25] = fake_list_set_pso as usize;
        let mut ext_vt = Vec::with_capacity(65);
        ext_vt.push(orig_vt.as_ptr() as usize);
        ext_vt.extend_from_slice(&*orig_vt);

        let dev = Box::new(FakeCom { _vt: com_vt.as_ptr() });
        let rs = Box::new(FakeCom { _vt: com_vt.as_ptr() });
        let first = Box::new(FakeCom { _vt: com_vt.as_ptr() });
        let tail = Box::new(FakeCom { _vt: com_vt.as_ptr() });
        let whole = Box::new(FakeCom { _vt: com_vt.as_ptr() });
        let list = Box::new(FakeAdoptedList {
            _vt: ext_vt.as_ptr().add(1),
            get_type,
            get_type_calls: std::sync::atomic::AtomicUsize::new(0),
            set_pso_calls: Mutex::new(Vec::new()),
            dispatches: Mutex::new(Vec::new()),
        });
        let class = super::super::test_command_list_class(
            orig_vt.as_ptr() as usize,
            ext_vt.as_ptr().add(1) as usize,
        );

        let dev_raw = &*dev as *const FakeCom as *mut c_void;
        let rs_raw = &*rs as *const FakeCom as *mut c_void;
        let first_raw = &*first as *const FakeCom as *mut c_void;
        let tail_raw = &*tail as *const FakeCom as *mut c_void;
        let whole_raw = &*whole as *const FakeCom as *mut c_void;
        let list_raw = &*list as *const FakeAdoptedList as *mut c_void;

        let dev_com = ID3D12Device::from_raw_borrowed(&dev_raw).unwrap().clone();
        let rs_com = ID3D12RootSignature::from_raw_borrowed(&rs_raw).unwrap().clone();
        let tail_com = ID3D12PipelineState::from_raw_borrowed(&tail_raw).unwrap().clone();

        let built = WholeBuild::new();
        let whole_sent = match state {
            FakeWholeState::Pending => true,
            FakeWholeState::Ready => {
                let whole_com = ID3D12PipelineState::from_raw_borrowed(&whole_raw).unwrap().clone();
                assert!(built.get_or_build(std::time::Instant::now(), || Ok(whole_com)).is_ok());
                false
            }
            FakeWholeState::Failed => {
                assert!(built.get_or_build(std::time::Instant::now(), || Err(crate::util::E_FAIL)).is_err());
                true
            }
        };

        let builder = Arc::new(PipelineBuilder {
            device: dev_com,
            create: never_create_pso,
            signature: rs_com,
            samplers: Vec::new(),
            flags: D3D12_PIPELINE_STATE_FLAG_NONE,
            node: 0,
            record: 0,
            mode: ComputeBuild::DirectChain,
            scope: driver_cache::DriverCacheScope::Unknown,
        });
        let key = first_raw as usize;
        CHAINS.lock().unwrap().insert(
            key,
            Arc::new(Chain {
                builder,
                tail: Mutex::new(Some(Arc::new(vec![tail_com]))),
                words: 4,
                whole_code_bytes: 0,
                whole_code: Mutex::new(Vec::new()),
                whole: built,
                indirect_noted: AtomicBool::new(false),
                whole_sent: AtomicBool::new(whole_sent),
                shrunk_hits: Arc::new(AtomicU32::new(0)),
                recipe: None,
            }),
        );
        if allocator != 0 {
            super::super::super::alloc_pool::created_on(
                list_raw as usize,
                allocator,
                D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
            );
        }

        Self {
            _cleanup: ChainCleanup { key, list: list_raw as usize, allocator },
            _class: class,
            list,
            first,
            _tail: tail,
            whole,
            _rs: rs,
            _dev: dev,
            _ext_vt: ext_vt,
            _orig_vt: orig_vt,
            _com_vt: com_vt,
        }
    }

    fn first_key(&self) -> usize {
        &*self.first as *const FakeCom as usize
    }

    fn whole_key(&self) -> usize {
        &*self.whole as *const FakeCom as usize
    }

    fn list_raw(&self) -> *mut c_void {
        &*self.list as *const FakeAdoptedList as *mut c_void
    }
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn prefer_whole_switch_parses_default_off_and_restores_on_unwind() {
    assert!(!prefer_whole_on(None));
    assert!(!prefer_whole_on(Some("0")));
    assert!(!prefer_whole_on(Some("")));
    assert!(!prefer_whole_on(Some("true")));
    assert!(prefer_whole_on(Some("1")));
    assert!(prefer_whole_on(Some(" 1 \n")));

    let _off = TestPreferWholeGuard::disable();
    assert!(!prefer_whole_enabled());
    {
        let _on = TestPreferWholeGuard::enable();
        assert!(prefer_whole_enabled());
    }
    assert!(!prefer_whole_enabled());

    let panicked = std::panic::catch_unwind(|| {
        let _on = TestPreferWholeGuard::enable();
        assert!(prefer_whole_enabled());
        panic!("unwind prefer-whole guard");
    });
    assert!(panicked.is_err());
    assert!(!prefer_whole_enabled());
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn execute_indirect_short_circuits_when_whole_is_ready() {
    // Default off (`UCL_SPLIT_PREFER_WHOLE=0`): even with a ready whole form, `execute_indirect`
    // stays on the split-chain path rather than short-circuiting.
    unsafe {
        let _off = TestPreferWholeGuard::disable();
        let off_alloc = 0x7E57_DC16usize;
        let fx_off = FakeChainFixture::new(
            FakeWholeState::Ready,
            D3D12_COMMAND_LIST_TYPE_BUNDLE,
            off_alloc,
        );
        let list_raw = fx_off.list_raw();
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let key = fx_off.first_key();
        assert_eq!(
            execute_indirect(list, key, key, off_alloc, 0x1000, |_| Ok(())),
            Ok(Indirect::Whole)
        );
        assert_eq!(
            fx_off.list.get_type_calls.load(Ordering::Relaxed),
            1,
            "with UCL_SPLIT_PREFER_WHOLE=0, ready whole must stay on the split-chain path"
        );
    }

    // Opt-in (`UCL_SPLIT_PREFER_WHOLE=1`): ready whole short-circuits immediately.
    let allocator = 0x7E57_DC11usize;
    unsafe {
        let _on = TestPreferWholeGuard::enable();
        let fx = FakeChainFixture::new(
            FakeWholeState::Ready,
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            allocator,
        );
        let list_raw = fx.list_raw();
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let key = fx.first_key();
        let whole_key = fx.whole_key();
        assert_ne!(key, whole_key);

        let before = INDIRECT_WHOLE.load(Ordering::Relaxed);
        let mut on_record_calls = 0u32;
        let res = execute_indirect_with(
            list,
            key,
            key,
            allocator,
            0x1000,
            || on_record_calls += 1,
            |_| {
                panic!("whole fast path must not invoke split-chain bind");
            },
        );
        assert_eq!(res, Ok(Indirect::Whole));
        assert_eq!(
            on_record_calls, 0,
            "ready whole fast path must not open a split-chain GPU profile span"
        );
        assert_eq!(
            fx.list.get_type_calls.load(Ordering::Relaxed),
            0,
            "ready whole must return before list inspection, scratch, or command storage"
        );
        assert!(
            !has_recordings_entry_for_test(allocator),
            "ready whole must not allocate scratch or indirect command recordings"
        );
        assert!(
            INDIRECT_WHOLE.load(Ordering::Relaxed) > before,
            "ready whole fast path must increment INDIRECT_WHOLE"
        );

        // Caller (`bind/indirect_executes.rs`) immediately queries `whole_ready(pso)` and binds it:
        // verify it receives the ready `whole` PSO rather than piece 0.
        match whole_ready(key) {
            Ok(Whole::Ready(w)) => {
                assert_eq!(w.as_raw() as usize, whole_key);
                assert_ne!(w.as_raw() as usize, key);
            }
            _ => panic!("expected Whole::Ready(whole) after execute_indirect short-circuit"),
        }
    }
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn execute_indirect_stays_on_chain_when_whole_is_pending_or_failed() {
    let _on = TestPreferWholeGuard::enable();
    for (state, allocator) in [
        (FakeWholeState::Pending, 0x7E57_DC12usize),
        (FakeWholeState::Failed, 0x7E57_DC13usize),
    ] {
        unsafe {
            // BUNDLE lets the split-chain eligibility check (`list.GetType()`) return cleanly
            // without requiring a real GPU device, while proving the whole fast path was NOT taken.
            let fx = FakeChainFixture::new(state, D3D12_COMMAND_LIST_TYPE_BUNDLE, allocator);
            let list_raw = fx.list_raw();
            let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
            let key = fx.first_key();
            let res = execute_indirect(list, key, key, allocator, 0x1000, |_| Ok(()));
            assert_eq!(res, Ok(Indirect::Whole));
            assert_eq!(
                fx.list.get_type_calls.load(Ordering::Relaxed),
                1,
                "pending/failed whole must bypass the whole fast path and enter split-chain checks"
            );
        }
    }
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn direct_dispatch_short_circuits_when_whole_is_ready() {
    // Default off (`UCL_SPLIT_PREFER_WHOLE=0`): a ready whole form does not short-circuit before
    // the split-chain scratch check (`list.GetType()` is still inspected).
    unsafe {
        let _off = TestPreferWholeGuard::disable();
        let off_alloc = 0x7E57_DC17usize;
        let fx_off = FakeChainFixture::new(
            FakeWholeState::Ready,
            D3D12_COMMAND_LIST_TYPE_BUNDLE,
            off_alloc,
        );
        let list_raw = fx_off.list_raw();
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let key = fx_off.first_key();
        assert_eq!(dispatch(list, key, key, off_alloc, [4, 3, 2]), Ok(()));
        assert_eq!(
            fx_off.list.get_type_calls.load(Ordering::Relaxed),
            1,
            "with UCL_SPLIT_PREFER_WHOLE=0, direct dispatch must not take the whole fast path"
        );
    }

    // Opt-in (`UCL_SPLIT_PREFER_WHOLE=1`): ready whole short-circuits directly to `whole`.
    unsafe {
        let _on = TestPreferWholeGuard::enable();
        let allocator = 0x7E57_DC14usize;
        let fx = FakeChainFixture::new(
            FakeWholeState::Ready,
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            allocator,
        );
        let list_raw = fx.list_raw();
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let key = fx.first_key();
        let whole_key = fx.whole_key();
        assert_ne!(key, whole_key);

        // Zero-axis grids remain a no-op before touching the pipeline or counters.
        assert_eq!(dispatch(list, key, key, allocator, [0, 3, 1]), Ok(()));
        assert!(fx.list.set_pso_calls.lock().unwrap().is_empty());
        assert!(fx.list.dispatches.lock().unwrap().is_empty());
        assert_eq!(fx.list.get_type_calls.load(Ordering::Relaxed), 0);

        let before = DIRECT_WHOLE.load(Ordering::Relaxed);
        assert_eq!(dispatch(list, key, key, allocator, [4, 3, 2]), Ok(()));
        assert_eq!(
            *fx.list.set_pso_calls.lock().unwrap(),
            vec![whole_key],
            "direct whole fast path must bind whole PSO, not piece 0"
        );
        assert_eq!(
            *fx.list.dispatches.lock().unwrap(),
            vec![[4, 3, 2]],
            "direct whole fast path must issue one full-grid dispatch"
        );
        assert_eq!(
            fx.list.get_type_calls.load(Ordering::Relaxed),
            0,
            "direct whole fast path must skip scratch allocation and slab splitting"
        );
        assert!(!has_recordings_entry_for_test(allocator));
        assert!(DIRECT_WHOLE.load(Ordering::Relaxed) > before);

        // A cached deterministic whole failure must NOT short-circuit; it proceeds to the split path.
        let fail_alloc = 0x7E57_DC15usize;
        let fx_fail = FakeChainFixture::new(
            FakeWholeState::Failed,
            D3D12_COMMAND_LIST_TYPE_BUNDLE,
            fail_alloc,
        );
        let fail_list_raw = fx_fail.list_raw();
        let fail_list = ID3D12GraphicsCommandList::from_raw_borrowed(&fail_list_raw).unwrap();
        let fail_key = fx_fail.first_key();
        assert!(dispatch(fail_list, fail_key, fail_key, fail_alloc, [4, 3, 2]).is_err());
        assert_eq!(fx_fail.list.get_type_calls.load(Ordering::Relaxed), 1);
        assert!(fx_fail.list.dispatches.lock().unwrap().is_empty());
    }
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn failed_whole_form_still_runs_indirect_chain() {
    let _gpu_lock = GPU_SCRATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    let _on = TestPreferWholeGuard::enable();
    unsafe {
        let mut dev = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        }
        let dev = dev.unwrap();
        let Some((first, rs)) = chain_for_test(&dev, false) else {
            return crate::gpu::recomp::runner::skip_test("no DXC");
        };
        let key = first.as_raw() as usize;
        {
            let chain = CHAINS.lock().unwrap().get(&key).cloned().unwrap();
            assert!(chain.whole.get_or_build(std::time::Instant::now(), || Err(crate::util::E_FAIL)).is_err());
        }
        let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
        super::super::adopt(list.as_raw(), Kind::CommandList);
        super::super::super::list_x::on_create(list.as_raw(), alloc.as_raw() as usize, 0, ty);
        let (raw_list, allocator) = (list.as_raw() as usize, alloc.as_raw() as usize);
        super::super::super::alloc_pool::created_on(raw_list, allocator, ty.0);
        let args = pso::chain_commands_buffer(&dev, 1).unwrap();
        let bind = |root: usize| {
            assert_eq!(root, rs.as_raw() as usize);
            list.SetComputeRootSignature(&rs);
            Ok(())
        };
        assert_eq!(
            execute_indirect(&list, key, key, allocator, args.GetGPUVirtualAddress(), bind),
            Ok(Indirect::Ran),
            "a failed whole build must keep running the split chain instead of skipping via Indirect::Whole"
        );
        assert!(whole_ready(key).is_err());
        type Close = unsafe extern "system" fn(*mut c_void) -> HRESULT;
        let close: Close = std::mem::transmute(super::super::orig_fn(list.as_raw(), 9));
        assert!(close(list.as_raw()) >= 0);
        allocator_reset(allocator);
        list_reset(raw_list);
        forget(key);
        super::super::super::alloc_pool::forget_list(raw_list);
        super::super::super::alloc_pool::remove_for_test(allocator);
        scratch_pool::remove_device_for_test(dev.as_raw() as usize);
    }
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn two_lists_sharing_tier1_scratch_match_unsplit_whole_on_gpu() {
    let _gpu_lock = GPU_SCRATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use crate::gpu::dxil::{
        kernel::{Entry, KernelOptions},
        lower::Lw,
        module::{BinOp, CastOp, Pred},
    };
    use crate::gpu::recomp::{runner, CsInterface};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    if runner::wave32_supported() != Ok(true) {
        runner::skip_test("no wave32 GPU");
        return;
    }
    let Ok(dev) = runner::device() else {
        runner::skip_test("no GPU");
        return;
    };
    if !super::super::super::alloc_pool::enabled() {
        runner::skip_test("alloc_pool disabled");
        return;
    }
    if scratch_pool::shared_scratch_bytes_for_device(dev.as_raw()).is_none() {
        runner::skip_test("shared scratch disabled");
        return;
    }
    // Clear only the DIRECT `SHARED_SLOTS` slot (e.g. stale `entry.off == true`) left on Windows'
    // singleton D3D12 device without disturbing Compute or private free pools.
    let dev_raw = dev.as_raw() as usize;
    scratch_pool::remove_shared_slot_for_test(dev_raw, scratch_pool::ShareListType::Direct);

    // Build a synthetic wave32 compute shader with a 16-round loop and live 64-bit state across
    // piece cuts so `split_compute` emits >= 3 real DXIL pieces transporting state via scratch.
    const THREADS: u32 = 32;
    let geometry = [THREADS, 1, 1];
    let cs = CsInterface { threads: geometry, ..Default::default() };
    let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
    let (tid, _) = lw.setup_lanes_compute(geometry, false);
    let mem = lw.mems[0];
    let group_id = lw.s.group_id(0);
    let count = lw.c(THREADS);
    let base = lw.mul(group_id, count);
    let index = lw.add(base, tid);
    let offset = lw.shlc(index, 2);
    let original = lw.s.raw_load(mem, offset, 1)[0];
    let i64_ty = lw.s.m.i64();
    let lo = lw.s.m.cast(CastOp::ZExt, original, i64_ty);
    let hi = lw.s.m.cast(CastOp::ZExt, tid, i64_ty);
    let shift = lw.s.m.const_int(i64_ty, 32);
    let hi = lw.s.m.bin(BinOp::Shl, hi, shift);
    let pair = lw.s.m.bin(BinOp::Or, lo, hi);
    let trips = lw.andc(tid, 3);
    let trips = lw.addc(trips, 1);
    let mut value = original;
    let i32_ty = lw.s.m.i32();
    let zero = lw.c(0);
    for round in 1..=16u32 {
        let pred = lw.cur();
        let body = lw.block(Some(2));
        let exit = lw.block(Some(1));
        lw.br(body);
        lw.s.m.set_block(body);
        let counter = lw.s.m.phi(i32_ty);
        let acc = lw.s.m.phi(i32_ty);
        lw.s.m.add_incoming(counter, zero, pred);
        lw.s.m.add_incoming(acc, value, pred);
        let next = lw.addc(counter, 1);
        value = lw.add(acc, original);
        value = lw.addc(value, round);
        lw.s.m.add_incoming(counter, next, body);
        lw.s.m.add_incoming(acc, value, body);
        let again = lw.cmp(Pred::ULt, next, trips);
        lw.cond_br(again, body, exit);
        lw.s.m.set_block(exit);
    }
    let pair_lo = lw.s.m.cast(CastOp::Trunc, pair, i32_ty);
    let high = lw.s.m.bin(BinOp::LShr, pair, shift);
    let pair_hi = lw.s.m.cast(CastOp::Trunc, high, i32_ty);
    let both = lw.xor(pair_lo, pair_hi);
    value = lw.add(value, both);
    lw.s.raw_store(mem, offset, &[value]);
    lw.s.m.ret();
    lw.s.m.optimize();

    let split_chain = lw.s.split_compute(geometry, None, 40).expect("split synthetic compute program");
    assert!(split_chain.pieces.len() >= 3, "expected >= 3 split pieces");
    let whole_dxil = lw.s.try_finish(geometry, Some(32)).expect("finish whole DXIL");

    // Two distinct datasets and dispatch grids; ground truth comes from the unsplit whole DXIL.
    let groups1 = [128u32, 1, 1];
    let groups2 = [160u32, 1, 1];
    let input1: Vec<u32> = (0..(groups1[0] * THREADS))
        .map(|i| i.wrapping_mul(0x9E37_79B1).wrapping_add(1))
        .collect();
    let input2: Vec<u32> = (0..(groups2[0] * THREADS))
        .map(|i| i.wrapping_mul(0x85EB_CA6B).wrapping_add(0x1234_5679))
        .collect();
    let expected1 = runner::dispatch(&whole_dxil, groups1, &[], &input1).expect("whole dispatch 1");
    let expected2 = runner::dispatch(&whole_dxil, groups2, &[], &input2).expect("whole dispatch 2");
    assert_eq!(expected1.len(), input1.len());
    assert_eq!(expected2.len(), input2.len());
    assert_ne!(expected1, input1);
    assert_ne!(expected2, input2);

    // Activate Tier 1 immediate single-queue sharing on this test thread only.
    struct QueuesOverrideGuard([Option<u32>; 2]);
    impl Drop for QueuesOverrideGuard {
        fn drop(&mut self) {
            scratch_pool::QUEUES_SEEN_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev_queues = scratch_pool::QUEUES_SEEN_OVERRIDE.with(|c| c.replace([Some(1), Some(1)]));
    let _queues_guard = QueuesOverrideGuard(prev_queues);

    let make_buf = |size: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool| -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        super::super::super::title_textures::own_work(|| unsafe {
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut r,
            )
            .expect("CreateCommittedResource");
        });
        r.expect("buffer resource")
    };
    let transition = |r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    };

    unsafe extern "system" fn never(_: *mut c_void, _: *const c_void, _: *const GUID, _: *mut *mut c_void) -> HRESULT {
        E_INVALIDARG
    }

    let (rs, pieces) = super::super::super::title_textures::own_work(|| {
        let rs = pso::dispatch_chain_root_signature(&dev, &[]).expect("dispatch chain root signature");
        let pieces: Vec<ID3D12PipelineState> = split_chain
            .pieces
            .iter()
            .map(|dxil| unsafe {
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&rs),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: dxil.as_ptr().cast(),
                        BytecodeLength: dxil.len(),
                    },
                    ..Default::default()
                };
                dev.CreateComputePipelineState(&desc).expect("split piece PSO")
            })
            .collect();
        (rs, pieces)
    });

    let builder = Arc::new(PipelineBuilder {
        device: dev.clone(),
        create: never,
        signature: rs.clone(),
        samplers: Vec::new(),
        flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        node: 0,
        record: 0,
        mode: ComputeBuild::DirectChain,
        scope: driver_cache_scope(dev.as_raw()),
    });
    let tail_pieces = Arc::new(pieces[1..].to_vec());
    let chain_rec = Arc::new(Chain {
        builder,
        tail: Mutex::new(Some(Arc::clone(&tail_pieces))),
        words: split_chain.dwords_per_group,
        whole_code_bytes: 0,
        whole_code: Mutex::new(Vec::new()),
        whole: WholeBuild::new(),
        indirect_noted: AtomicBool::new(false),
        whole_sent: AtomicBool::new(true),
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        recipe: None,
    });

    // Create private test COM objects under `own_work` so parallel tests adopting `runner::device()`
    // never enroll this test's lists, allocators, fence, resources, or queue count as title state.
    let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let (queue, fence, alloc1, alloc2, list1, list2, cbv_heap, samp_heap) =
        super::super::super::title_textures::own_work(|| unsafe {
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() })
                .expect("CreateCommandQueue");
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let alloc1: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).expect("alloc1");
            let alloc2: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).expect("alloc2");
            let list1: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc1, None).expect("list1");
            let list2: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc2, None).expect("list2");
            let cbv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("CBV heap");
            let samp_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("sampler heap");
            (queue, fence, alloc1, alloc2, list1, list2, cbv_heap, samp_heap)
        });

    let (raw_list1, raw_alloc1) = (list1.as_raw() as usize, alloc1.as_raw() as usize);
    let (raw_list2, raw_alloc2) = (list2.as_raw() as usize, alloc2.as_raw() as usize);

    let io_buf = make_buf(512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    let res_buf = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);

    let mem1_bytes = (input1.len() * 4) as u64;
    let mem2_bytes = (input2.len() * 4) as u64;
    let upload1 = make_buf(mem1_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let upload2 = make_buf(mem2_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let mem1 = make_buf(mem1_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    let mem2 = make_buf(mem2_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    let readback1 = make_buf(mem1_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
    let readback2 = make_buf(mem2_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);

    unsafe {
        for (upload, data) in [(&upload1, &input1), (&upload2, &input2)] {
            let mut p = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut p)).expect("Map upload");
            std::ptr::copy_nonoverlapping(data.as_ptr(), p.cast::<u32>(), data.len());
            upload.Unmap(0, None);
        }
    }

    // Register lists and arm the RAII cleanup guard AFTER all COM objects (dev, queue, fence,
    // allocators, lists, heaps, buffers) so on normal return or unwind it drains in-flight GPU
    // work and cleans global tracking BEFORE COM objects drop and BEFORE `_gpu_lock` unlocks.
    struct GpuTestCleanupGuard<'a> {
        dev: &'a ID3D12Device,
        fence: &'a ID3D12Fence,
        dev_raw: usize,
        raw_list1: usize,
        raw_list2: usize,
        raw_alloc1: usize,
        raw_alloc2: usize,
        last_signal: u64,
        waited: bool,
    }
    impl Drop for GpuTestCleanupGuard<'_> {
        fn drop(&mut self) {
            if self.last_signal > 0 && !self.waited {
                let _ = unsafe { crate::gpu::fence::wait(self.fence, self.last_signal, self.dev, None, 10_000) };
            }
            super::super::super::list_x::on_release(self.raw_list1);
            super::super::super::list_x::on_release(self.raw_list2);
            allocator_reset(self.raw_alloc1);
            allocator_reset(self.raw_alloc2);
            super::super::super::alloc_pool::remove_for_test(self.raw_alloc1);
            super::super::super::alloc_pool::remove_for_test(self.raw_alloc2);
            scratch_pool::remove_shared_slot_for_test(self.dev_raw, scratch_pool::ShareListType::Direct);
        }
    }
    unsafe {
        super::super::super::list_x::on_create(list1.as_raw(), raw_alloc1, 0, ty);
        super::super::super::list_x::on_create(list2.as_raw(), raw_alloc2, 0, ty);
    }
    let mut cleanup_guard = GpuTestCleanupGuard {
        dev: &dev,
        fence: &fence,
        dev_raw,
        raw_list1,
        raw_list2,
        raw_alloc1,
        raw_alloc2,
        last_signal: 0,
        waited: false,
    };

    let group_bytes = u64::from(split_chain.dwords_per_group) * 4;
    let needed1 = group_bytes * u64::from(groups1[0]);
    let needed2 = group_bytes * u64::from(groups2[0]);
    let hits_before = scratch_pool::shared_hits_for_test();
    let scratch_created_before = scratch_pool::scratch_created_for_test();
    let (creates_before, _, _) = SCRATCH_CREATES.cumulative();
    let c1 = unsafe { scratch_pool::scratch_for_list(&dev, raw_list1, raw_alloc1, needed1, group_bytes) }
        .expect("list1 scratch choice");
    let c2 = unsafe { scratch_pool::scratch_for_list(&dev, raw_list2, raw_alloc2, needed2, group_bytes) }
        .expect("list2 scratch choice");

    // Both lists MUST hit Tier 1 shared scratch on the exact same physical buffer with `used = true`:
    // list1 creates the Tier 1 shared buffer (`SCRATCH_CREATED += 1`, `SCRATCH_CREATES += 1`), and
    // list2 hits it (`SHARED_HITS += 1`).
    assert!(c1.shared.is_some(), "list1 must acquire Tier 1 shared scratch");
    assert!(c2.shared.is_some(), "list2 must acquire Tier 1 shared scratch");
    assert!(Arc::ptr_eq(&c1.scratch, &c2.scratch), "list1 and list2 must share one physical scratch buffer");
    assert!(c1.used && c2.used, "shared scratch must always set used = true for leading UAV barrier");
    assert!(scratch_pool::scratch_created_for_test() >= scratch_created_before + 1);
    assert!(scratch_pool::shared_hits_for_test() >= hits_before + 1);
    assert!(
        SCRATCH_CREATES.cumulative().0 >= creates_before + 1,
        "Tier 1 shared scratch create must record SCRATCH_CREATES"
    );

    // Cap slab width at 16 groups so BOTH lists hammer the exact same leading scratch region
    // across multiple slabs and multiple pieces back-to-back on the same queue.
    let most1 = (c1.scratch.bytes / group_bytes).max(1).min(16);
    let most2 = (c2.scratch.bytes / group_bytes).max(1).min(16);

    let record = |list: &ID3D12GraphicsCommandList,
                  groups: [u32; 3],
                  most: u64,
                  upload: &ID3D12Resource,
                  mem_buf: &ID3D12Resource,
                  readback: &ID3D12Resource,
                  bytes: u64,
                  choice: &scratch_pool::ScratchChoice| {
        unsafe {
            list.CopyBufferRegion(mem_buf, 0, upload, 0, bytes);
            list.ResourceBarrier(&[transition(
                mem_buf,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.SetDescriptorHeaps(&[Some(cbv_heap.clone()), Some(samp_heap.clone())]);
            list.SetComputeRootSignature(&rs);
            list.SetComputeRootUnorderedAccessView(0, io_buf.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, res_buf.GetGPUVirtualAddress());
            for k in 2..6 {
                list.SetComputeRootUnorderedAccessView(k, mem_buf.GetGPUVirtualAddress());
            }
            pso::record_dispatch_chain(
                list,
                groups,
                most,
                &choice.scratch.buffer,
                choice.used,
                pieces.as_slice(),
                |piece| list.SetPipelineState(piece),
            );
            list.ResourceBarrier(&[transition(
                mem_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(readback, 0, mem_buf, 0, bytes);
            list.Close().expect("Close command list");
        }
    };

    record(&list1, groups1, most1, &upload1, &mem1, &readback1, mem1_bytes, &c1);
    record(&list2, groups2, most2, &upload2, &mem2, &readback2, mem2_bytes, &c2);

    let shared_ref = Arc::clone(c1.shared.as_ref().unwrap());
    scratch_pool::record_list_use(
        raw_list1,
        raw_alloc1,
        dev_raw,
        c1.list_type,
        c1.shared,
        c1.shared_refused,
        c1.scratch,
        pieces[0].clone(),
        Arc::clone(&chain_rec),
        Some(Arc::clone(&tail_pieces)),
        None,
        None,
    );
    scratch_pool::record_list_use(
        raw_list2,
        raw_alloc2,
        dev_raw,
        c2.list_type,
        c2.shared,
        c2.shared_refused,
        c2.scratch,
        pieces[0].clone(),
        chain_rec,
        Some(tail_pieces),
        None,
        None,
    );

    // Execute list1 then immediately list2 on the SAME queue with NO CPU wait between them so
    // only list2's leading `used = true` UAV barrier serializes shared scratch access on the GPU.
    // Hold `queue_submit::with` OUTSIDE `with_shared_scratch_submit` (matching production's exact
    // `queue lease -> SharedScratch::marks` lock order) and dispatch via `raw_native_queue_*` so
    // an adopted singleton device never re-enters `q_execute_command_lists` -> `with_shared_scratch_submit`.
    let cl1: ID3D12CommandList = list1.cast().expect("cast list1");
    let cl2: ID3D12CommandList = list2.cast().expect("cast list2");
    unsafe {
        let lists1 = [list1.as_raw()];
        let r1 = super::super::super::queue_submit::with(queue.as_raw() as usize, || {
            scratch_pool::with_shared_scratch_submit(queue.as_raw(), &lists1, || {
                super::super::raw_native_queue_execute_unlocked(&queue, &[cl1.as_raw()]);
                super::super::raw_native_queue_signal_unlocked(&queue, &fence, 1).map_err(|_| ())?;
                Ok(Some((fence.clone(), 1)))
            })
        });
        if r1.is_ok() {
            cleanup_guard.last_signal = 1;
        }
        assert!(r1.is_ok(), "submit 1 failed");
        scratch_pool::submitted(queue.as_raw(), Some(&fence), 1, &lists1);

        let lists2 = [list2.as_raw()];
        let r2 = super::super::super::queue_submit::with(queue.as_raw() as usize, || {
            scratch_pool::with_shared_scratch_submit(queue.as_raw(), &lists2, || {
                super::super::raw_native_queue_execute_unlocked(&queue, &[cl2.as_raw()]);
                super::super::raw_native_queue_signal_unlocked(&queue, &fence, 2).map_err(|_| ())?;
                Ok(Some((fence.clone(), 2)))
            })
        });
        if r2.is_ok() {
            cleanup_guard.last_signal = 2;
        }
        assert!(r2.is_ok(), "submit 2 failed");
        scratch_pool::submitted(queue.as_raw(), Some(&fence), 2, &lists2);

        crate::gpu::fence::wait(&fence, 2, &dev, None, 10_000).expect("GPU wait for both lists");
        cleanup_guard.waited = true;
    }

    assert!(!shared_ref.off.load(Ordering::Acquire), "single-queue execution must keep Tier 1 shared scratch enabled");

    let read_u32s = |rb: &ID3D12Resource, len: usize| -> Vec<u32> {
        unsafe {
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).expect("Map readback");
            let out = std::slice::from_raw_parts(p.cast::<u32>(), len).to_vec();
            rb.Unmap(0, None);
            out
        }
    };
    let out1 = read_u32s(&readback1, input1.len());
    let out2 = read_u32s(&readback2, input2.len());

    // Release local shared handle and run cleanup guard deterministically before asserting.
    drop(shared_ref);
    drop(cleanup_guard);

    assert_eq!(out1, expected1, "list1 shared-scratch split output differed from unsplit whole form");
    assert_eq!(out2, expected2, "list2 shared-scratch split output differed from unsplit whole form");
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn r1_whole_tail_switch_parses_default_on_gating_and_restores_on_unwind() {
    assert!(r1_whole_tail_on(None));
    assert!(r1_whole_tail_on(Some("")));
    assert!(r1_whole_tail_on(Some("1")));
    assert!(r1_whole_tail_on(Some(" 1 \n")));
    assert!(r1_whole_tail_on(Some("true")));
    assert!(r1_whole_tail_on(Some("2")));
    assert!(!r1_whole_tail_on(Some("0")));
    assert!(!r1_whole_tail_on(Some(" 0 \n")));
    assert!(!r1_whole_tail_on(Some("false")));
    assert!(!r1_whole_tail_on(Some("FALSE")));
    assert!(!r1_whole_tail_on(Some("off")));
    assert!(!r1_whole_tail_on(Some(" OFF ")));

    // Strict gating: r1-whole-tail requires BOTH the switch ON AND an already-ready whole PSO.
    assert!(!use_r1_whole_tail(false, false));
    assert!(!use_r1_whole_tail(false, true));
    assert!(!use_r1_whole_tail(true, false));
    assert!(use_r1_whole_tail(true, true));

    if std::env::var_os("UCL_SPLIT_INDIRECT_R1_WHOLE_TAIL").is_none() {
        assert!(r1_whole_tail_enabled(), "default without env must be enabled");
    }

    let _off = R1WholeTailGuard::disable();
    assert!(!r1_whole_tail_enabled());
    {
        let _on = R1WholeTailGuard::enable();
        assert!(r1_whole_tail_enabled());
    }
    assert!(!r1_whole_tail_enabled());

    let panicked = std::panic::catch_unwind(|| {
        let _on = R1WholeTailGuard::enable();
        assert!(r1_whole_tail_enabled());
        panic!("unwind r1-whole-tail guard");
    });
    assert!(panicked.is_err());
    assert!(!r1_whole_tail_enabled());
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn execute_indirect_r1_whole_tail_counts_only_when_whole_is_ready() {
    let _gpu_lock = GPU_SCRATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use crate::gpu::recomp::{dxc, runner};

    if dxc::location().is_err() {
        runner::skip_test("no DXC");
        return;
    }
    let Ok(dev) = runner::device() else {
        runner::skip_test("no GPU");
        return;
    };

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct SpyEi {
        max: u32,
        cmds: usize,
        arg_off: u64,
        count_buf: usize,
        count_off: u64,
    }

    #[repr(C)]
    struct SpyIndirectList {
        _vt: *const usize,
        dev: ID3D12Device,
        slicer_constants: Mutex<Vec<Vec<u32>>>,
        uav_null_barriers: std::sync::atomic::AtomicUsize,
        other_uav_barriers: std::sync::atomic::AtomicUsize,
        eis: Mutex<Vec<SpyEi>>,
    }

    unsafe extern "system" fn spy_qi(
        _this: *mut c_void,
        _riid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if !out.is_null() {
            *out = std::ptr::null_mut();
        }
        0x8000_4002u32 as i32
    }

    unsafe extern "system" fn spy_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
        0
    }

    unsafe extern "system" fn spy_get_device(
        this: *mut c_void,
        _riid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if !out.is_null() {
            let spy = &*(this as *const SpyIndirectList);
            *out = spy.dev.clone().into_raw();
        }
        0
    }

    unsafe extern "system" fn spy_get_type(_this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        D3D12_COMMAND_LIST_TYPE_COMPUTE
    }

    unsafe extern "system" fn spy_dispatch(_this: *mut c_void, _x: u32, _y: u32, _z: u32) {}

    unsafe extern "system" fn spy_set_pso(_this: *mut c_void, _pso: *mut c_void) {}

    unsafe extern "system" fn spy_barrier(
        this: *mut c_void,
        n: u32,
        barriers: *const D3D12_RESOURCE_BARRIER,
    ) {
        let spy = &*(this as *const SpyIndirectList);
        for k in 0..n as usize {
            let b = &*barriers.add(k);
            if b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV {
                if (*b.Anonymous.UAV).pResource.is_none() {
                    spy.uav_null_barriers.fetch_add(1, Ordering::Relaxed);
                } else {
                    spy.other_uav_barriers.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    unsafe extern "system" fn spy_set_root_sig(_this: *mut c_void, _rs: *mut c_void) {}

    unsafe extern "system" fn spy_set_constants(
        this: *mut c_void,
        slot: u32,
        n: u32,
        data: *const u32,
        dest_offset: u32,
    ) {
        if slot == 0 && dest_offset == 0 && n > 0 && !data.is_null() {
            let spy = &*(this as *const SpyIndirectList);
            spy.slicer_constants
                .lock()
                .unwrap()
                .push(std::slice::from_raw_parts(data, n as usize).to_vec());
        }
    }

    unsafe extern "system" fn spy_set_view(_this: *mut c_void, _slot: u32, _va: u64) {}

    unsafe extern "system" fn spy_set_marker(
        _this: *mut c_void,
        _meta: u32,
        _data: *const c_void,
        _size: u32,
    ) {
    }

    unsafe extern "system" fn spy_execute_indirect(
        this: *mut c_void,
        _sig: *mut c_void,
        max: u32,
        cmds: *mut c_void,
        arg_off: u64,
        count_buf: *mut c_void,
        count_off: u64,
    ) {
        let spy = &*(this as *const SpyIndirectList);
        spy.eis.lock().unwrap().push(SpyEi {
            max,
            cmds: cmds as usize,
            arg_off,
            count_buf: count_buf as usize,
            count_off,
        });
    }

    unsafe {
        let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let mut orig_vt = Box::new([0usize; 64]);
        orig_vt[0] = spy_qi as usize;
        orig_vt[1] = fake_com_ref as usize;
        orig_vt[2] = fake_com_ref as usize;
        orig_vt[6] = spy_set_name as usize;
        orig_vt[7] = spy_get_device as usize;
        orig_vt[8] = spy_get_type as usize;
        orig_vt[14] = spy_dispatch as usize;
        orig_vt[25] = spy_set_pso as usize;
        orig_vt[26] = spy_barrier as usize;
        orig_vt[29] = spy_set_root_sig as usize;
        orig_vt[35] = spy_set_constants as usize;
        orig_vt[39] = spy_set_view as usize;
        orig_vt[41] = spy_set_view as usize;
        orig_vt[56] = spy_set_marker as usize;
        orig_vt[59] = spy_execute_indirect as usize;
        let mut ext_vt = Vec::with_capacity(65);
        ext_vt.push(orig_vt.as_ptr() as usize);
        ext_vt.extend_from_slice(&*orig_vt);

        let spy = Box::new(SpyIndirectList {
            _vt: ext_vt.as_ptr().add(1),
            dev: dev.clone(),
            slicer_constants: Mutex::new(Vec::new()),
            uav_null_barriers: std::sync::atomic::AtomicUsize::new(0),
            other_uav_barriers: std::sync::atomic::AtomicUsize::new(0),
            eis: Mutex::new(Vec::new()),
        });
        let _class = super::super::test_command_list_class(
            orig_vt.as_ptr() as usize,
            ext_vt.as_ptr().add(1) as usize,
        );

        let (pending_pso, pending_rs, ready_pso, ready_rs, args) =
            super::super::super::title_textures::own_work(|| {
                let (p_pso, p_rs) = chain_for_test(&dev, false).expect("pending split chain");
                let (r_pso, r_rs) = chain_for_test(&dev, true).expect("ready split chain");
                let args = pso::chain_commands_buffer(&dev, 1).expect("args");
                (p_pso, p_rs, r_pso, r_rs, args)
            });

        let list_ptr = &*spy as *const SpyIndirectList as *mut c_void;
        let list_raw = list_ptr as usize;
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_ptr).unwrap();
        let allocator = 0x7E57_DC21usize;
        let key_pending = pending_pso.as_raw() as usize;
        let key_ready = ready_pso.as_raw() as usize;
        let dev_raw = dev.as_raw() as usize;
        super::super::super::alloc_pool::forget_list(list_raw);
        super::super::super::list_x::on_create(list_ptr, allocator, 0, ty);

        struct Cleanup {
            dev_raw: usize,
            list_raw: usize,
            allocator: usize,
            key_pending: usize,
            key_ready: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                super::super::super::list_x::on_release(self.list_raw);
                allocator_reset(self.allocator);
                list_reset(self.list_raw);
                forget(self.key_pending);
                forget(self.key_ready);
                super::super::super::alloc_pool::forget_list(self.list_raw);
                super::super::super::alloc_pool::remove_for_test(self.allocator);
                scratch_pool::remove_shared_slot_for_test(
                    self.dev_raw,
                    scratch_pool::ShareListType::Compute,
                );
            }
        }
        let cleanup = Cleanup { dev_raw, list_raw, allocator, key_pending, key_ready };

        let args_va = args.GetGPUVirtualAddress();
        let _r1_on = R1WholeTailGuard::enable();

        {
            let _pw_off = TestPreferWholeGuard::disable();
            let r1_before = R1_WHOLE_TAIL_CALLS.load(Ordering::Relaxed);
            let ei_before = INDIRECT_DISPATCHES.load(Ordering::Relaxed);
            let mut recorded = 0u32;

            // 1. With PREFER_WHOLE=0 and whole NOT ready: falls back to standard `indirect_rounds()`,
            // emits `rounds * P` piece EIs with NULL count buffer, and does not increment R1_WHOLE_TAIL_CALLS.
            let res = super::super::super::title_textures::own_work(|| {
                execute_indirect_with(
                    list,
                    key_pending,
                    key_pending,
                    allocator,
                    args_va,
                    || recorded += 1,
                    |root| {
                        assert_eq!(root, pending_rs.as_raw() as usize);
                        Ok(())
                    },
                )
            });
            assert_eq!(res, Ok(Indirect::Ran));
            assert_eq!(recorded, 1);
            assert!(INDIRECT_DISPATCHES.load(Ordering::Relaxed) >= ei_before + 1);
            assert_eq!(
                R1_WHOLE_TAIL_CALLS.load(Ordering::Relaxed),
                r1_before,
                "pending whole must never engage r1-whole-tail"
            );
            let pending_consts = std::mem::take(&mut *spy.slicer_constants.lock().unwrap());
            let pending_eis = std::mem::take(&mut *spy.eis.lock().unwrap());
            let std_rounds = indirect_rounds();
            assert_eq!(pending_consts.len(), 1);
            assert_eq!(
                pending_consts[0][0], std_rounds,
                "pending whole must run slicer with standard indirect_rounds()"
            );
            assert_eq!(
                pending_eis.len(),
                std_rounds as usize * 2,
                "pending whole must record rounds * P piece EIs"
            );
            assert!(
                pending_eis.iter().all(|e| {
                    e.count_buf != 0
                        && e.count_buf == e.cmds
                        && e.count_off == e.arg_off + pso::CHAIN_ROUND_COUNT_AT
                }),
                "pending whole fallback must use per-round count buffer at arg_off + CHAIN_ROUND_COUNT_AT (not r1-whole-tail)"
            );
            spy.uav_null_barriers.store(0, Ordering::Relaxed);
            spy.other_uav_barriers.store(0, Ordering::Relaxed);

            // 2. With PREFER_WHOLE=0 and whole READY: engages r1-whole-tail (`rounds == 1`),
            // records 1 conditional whole-tail EI at (tail_offset=256, whole_count_offset=276)
            // + P=2 conditional piece EIs at (offset=0, r0_count_offset=272) with P-1=1 piece
            // UAV(NULL) barrier (plus 1 slicer leading UAV(NULL) = 2 total, 0 non-null UAV barriers).
            let res_ready = super::super::super::title_textures::own_work(|| {
                execute_indirect_with(
                    list,
                    key_ready,
                    key_ready,
                    allocator,
                    args_va,
                    || recorded += 1,
                    |root| {
                        assert_eq!(root, ready_rs.as_raw() as usize);
                        Ok(())
                    },
                )
            });
            assert_eq!(res_ready, Ok(Indirect::Ran));
            assert_eq!(recorded, 2);
            assert_eq!(
                R1_WHOLE_TAIL_CALLS.load(Ordering::Relaxed),
                r1_before + 1,
                "ready whole with UCL_SPLIT_INDIRECT_R1_WHOLE_TAIL=1 must increment R1_WHOLE_TAIL_CALLS"
            );
            let r1_consts = std::mem::take(&mut *spy.slicer_constants.lock().unwrap());
            let r1_eis = std::mem::take(&mut *spy.eis.lock().unwrap());
            assert_eq!(r1_consts.len(), 1);
            assert_eq!(r1_consts[0][0], 1, "r1-whole-tail must pass rounds == 1 to slicer");
            assert_eq!(r1_eis.len(), 3, "r1-whole-tail must record 1 whole-tail + P=2 piece EIs");
            let cmds_ptr = r1_eis[0].cmds;
            assert_ne!(cmds_ptr, 0);
            assert_eq!(
                r1_eis[0],
                SpyEi {
                    max: 1,
                    cmds: cmds_ptr,
                    arg_off: pso::chain_tail_offset(1),
                    count_buf: cmds_ptr,
                    count_off: pso::chain_whole_count_offset(1),
                },
                "whole-tail EI must read args at tail_offset(1)=256 and count at whole_count_offset(1)=276"
            );
            let expected_piece_ei = SpyEi {
                max: 1,
                cmds: cmds_ptr,
                arg_off: 0,
                count_buf: cmds_ptr,
                count_off: pso::chain_r0_count_offset(1),
            };
            assert_eq!(r1_eis[1], expected_piece_ei, "piece 0 EI must use r0_count_offset(1)=272");
            assert_eq!(r1_eis[2], expected_piece_ei, "piece 1 EI must use r0_count_offset(1)=272");
            assert_eq!(
                spy.uav_null_barriers.load(Ordering::Relaxed),
                3,
                "r1-whole-tail must emit 1 slicer UAV(NULL) + P-1=1 inter-piece UAV(NULL) + 1 trailing UAV(NULL) = 3 total"
            );
            assert_eq!(
                spy.other_uav_barriers.load(Ordering::Relaxed),
                0,
                "r1-whole-tail must emit zero redundant resource-specific UAV barriers"
            );

            // 3. With kill switch UCL_SPLIT_INDIRECT_R1_WHOLE_TAIL=0 and ready whole (PREFER_WHOLE=0):
            //    reverts cleanly to standard `indirect_rounds()` with NULL count buffer.
            {
                let _r1_off = R1WholeTailGuard::disable();
                let res_off = super::super::super::title_textures::own_work(|| {
                    execute_indirect_with(
                        list,
                        key_ready,
                        key_ready,
                        allocator,
                        args_va,
                        || recorded += 1,
                        |root| {
                            assert_eq!(root, ready_rs.as_raw() as usize);
                            Ok(())
                        },
                    )
                });
                assert_eq!(res_off, Ok(Indirect::Ran));
                assert_eq!(recorded, 3);
                assert_eq!(
                    R1_WHOLE_TAIL_CALLS.load(Ordering::Relaxed),
                    r1_before + 1,
                    "kill switch =0 must not increment R1_WHOLE_TAIL_CALLS even with ready whole"
                );
                let off_consts = std::mem::take(&mut *spy.slicer_constants.lock().unwrap());
                let off_eis = std::mem::take(&mut *spy.eis.lock().unwrap());
                assert_eq!(off_consts.len(), 1);
                assert_eq!(off_consts[0][0], std_rounds, "kill switch =0 must use standard indirect_rounds()");
                assert_eq!(
                    off_eis.len(),
                    1 + std_rounds as usize * 2,
                    "kill switch =0 with ready whole must record 1 whole-tail + rounds * P piece EIs"
                );
                assert_eq!(
                    (off_eis[0].arg_off, off_eis[0].count_buf, off_eis[0].count_off),
                    (pso::chain_tail_offset(std_rounds), 0, 0),
                    "kill switch =0 whole-tail EI must keep NULL count buffer at chain_tail_offset"
                );
                assert!(
                    off_eis[1..].iter().all(|e| {
                        e.count_buf != 0
                            && e.count_buf == e.cmds
                            && e.count_off == e.arg_off + pso::CHAIN_ROUND_COUNT_AT
                    }),
                    "kill switch =0 piece EIs must use per-round count buffer at arg_off + CHAIN_ROUND_COUNT_AT"
                );
            }

            // 4. When UCL_SPLIT_PREFER_WHOLE=1 is also set, PREFER_WHOLE takes precedence directly.
            let _pw_on = TestPreferWholeGuard::enable();
            let whole_before = INDIRECT_WHOLE.load(Ordering::Relaxed);
            let res_prefer = execute_indirect_with(
                list,
                key_ready,
                key_ready,
                allocator,
                args_va,
                || recorded += 1,
                |_| Err("PREFER_WHOLE must take precedence over r1-whole-tail".into()),
            );
            assert_eq!(res_prefer, Ok(Indirect::Whole));
            assert_eq!(recorded, 3, "PREFER_WHOLE must not invoke on_record");
            assert!(spy.eis.lock().unwrap().is_empty());
            assert_eq!(
                R1_WHOLE_TAIL_CALLS.load(Ordering::Relaxed),
                r1_before + 1,
                "PREFER_WHOLE precedence must not increment R1_WHOLE_TAIL_CALLS"
            );
            assert!(INDIRECT_WHOLE.load(Ordering::Relaxed) > whole_before);
        }

        drop(cleanup);
    }
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn r1_whole_tail_matches_unsplit_whole_on_gpu() {
    let _gpu_lock = GPU_SCRATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use crate::gpu::dxil::{
        kernel::{Entry, KernelOptions},
        lower::Lw,
        module::{BinOp, CastOp, Pred},
    };
    use crate::gpu::recomp::{dxc, runner, CsInterface};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    if runner::wave32_supported() != Ok(true) {
        runner::skip_test("no wave32 GPU");
        return;
    }
    if dxc::location().is_err() {
        runner::skip_test("no DXC");
        return;
    }
    let Ok(dev) = runner::device() else {
        runner::skip_test("no GPU");
        return;
    };

    // Synthetic wave32 compute shader with a 16-round loop and live 64-bit state across piece
    // cuts so `split_compute` emits >= 3 real DXIL pieces transporting state via scratch.
    const THREADS: u32 = 32;
    const MOST_GROUPS: u64 = 16;
    let geometry = [THREADS, 1, 1];
    let cs = CsInterface { threads: geometry, ..Default::default() };
    let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
    let (tid, _) = lw.setup_lanes_compute(geometry, false);
    let mem = lw.mems[0];
    let group_id = lw.s.group_id(0);
    let count = lw.c(THREADS);
    let base = lw.mul(group_id, count);
    let index = lw.add(base, tid);
    let offset = lw.shlc(index, 2);
    let original = lw.s.raw_load(mem, offset, 1)[0];
    let i64_ty = lw.s.m.i64();
    let lo = lw.s.m.cast(CastOp::ZExt, original, i64_ty);
    let hi = lw.s.m.cast(CastOp::ZExt, tid, i64_ty);
    let shift = lw.s.m.const_int(i64_ty, 32);
    let hi = lw.s.m.bin(BinOp::Shl, hi, shift);
    let pair = lw.s.m.bin(BinOp::Or, lo, hi);
    let trips = lw.andc(tid, 3);
    let trips = lw.addc(trips, 1);
    let mut value = original;
    let i32_ty = lw.s.m.i32();
    let zero = lw.c(0);
    for round in 1..=16u32 {
        let pred = lw.cur();
        let body = lw.block(Some(2));
        let exit = lw.block(Some(1));
        lw.br(body);
        lw.s.m.set_block(body);
        let counter = lw.s.m.phi(i32_ty);
        let acc = lw.s.m.phi(i32_ty);
        lw.s.m.add_incoming(counter, zero, pred);
        lw.s.m.add_incoming(acc, value, pred);
        let next = lw.addc(counter, 1);
        value = lw.add(acc, original);
        value = lw.addc(value, round);
        lw.s.m.add_incoming(counter, next, body);
        lw.s.m.add_incoming(acc, value, body);
        let again = lw.cmp(Pred::ULt, next, trips);
        lw.cond_br(again, body, exit);
        lw.s.m.set_block(exit);
    }
    let pair_lo = lw.s.m.cast(CastOp::Trunc, pair, i32_ty);
    let high = lw.s.m.bin(BinOp::LShr, pair, shift);
    let pair_hi = lw.s.m.cast(CastOp::Trunc, high, i32_ty);
    let both = lw.xor(pair_lo, pair_hi);
    value = lw.add(value, both);
    lw.s.raw_store(mem, offset, &[value]);
    lw.s.m.ret();
    lw.s.m.optimize();

    let split_chain = lw.s.split_compute(geometry, None, 40).expect("split synthetic compute program");
    assert!(split_chain.pieces.len() >= 3, "expected >= 3 split pieces");
    let whole_dxil = lw.s.try_finish(geometry, Some(32)).expect("finish whole DXIL");

    // 4 regimes with `most = 16` groups/round:
    //   0: [0, 1, 1]  -> active=0 (zero_grid, both whole-tail & pieces skipped)
    //   1: [16, 1, 1] -> active=1 (1-round split pieces via r0_active=1, whole_tail_active=0)
    //   2: [48, 1, 1] -> active=3 >= 2 (whole-tail via whole_tail_active=1, r0_active=0)
    //   3: [16, 1, 1] -> active=1 with stats=None (exercises INDIRECT_SLICER_COUNT without stats)
    let groups1 = [16u32, 1, 1];
    let groups2 = [48u32, 1, 1];
    let groups3 = [16u32, 1, 1];
    let input0: Vec<u32> = (0..(16 * THREADS)).map(|i| 0xDEAD_0000 | i).collect();
    let input1: Vec<u32> = (0..(groups1[0] * THREADS))
        .map(|i| i.wrapping_mul(0x9E37_79B1).wrapping_add(1))
        .collect();
    let input2: Vec<u32> = (0..(groups2[0] * THREADS))
        .map(|i| i.wrapping_mul(0x85EB_CA6B).wrapping_add(0x1234_5679))
        .collect();
    let input3: Vec<u32> = (0..(groups3[0] * THREADS))
        .map(|i| i.wrapping_mul(0x27D4_EB2D).wrapping_add(0x55AA_1122))
        .collect();
    let expected1 = runner::dispatch(&whole_dxil, groups1, &[], &input1).expect("whole dispatch 1");
    let expected2 = runner::dispatch(&whole_dxil, groups2, &[], &input2).expect("whole dispatch 2");
    let expected3 = runner::dispatch(&whole_dxil, groups3, &[], &input3).expect("whole dispatch 3");
    assert_ne!(expected1, input1);
    assert_ne!(expected2, input2);
    assert_ne!(expected3, input3);

    let make_buf = |size: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool| -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        super::super::super::title_textures::own_work(|| unsafe {
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut r,
            )
            .expect("CreateCommittedResource");
        });
        r.expect("buffer resource")
    };
    let transition = |r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    };

    let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let (rs, chain_sig, tail_sig, pieces, whole_pso, queue, fence, _alloc, list, cbv_heap, samp_heap, commands) =
        super::super::super::title_textures::own_work(|| unsafe {
            let rs = pso::dispatch_chain_root_signature(&dev, &[]).expect("chain root signature");
            let chain_sig = pso::chain_command_signature(&dev, &rs).expect("chain command signature");
            let tail_sig = pso::dispatch_command_signature(&dev).expect("tail command signature");
            let pieces: Vec<ID3D12PipelineState> = split_chain
                .pieces
                .iter()
                .map(|dxil| {
                    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&rs),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: dxil.as_ptr().cast(),
                            BytecodeLength: dxil.len(),
                        },
                        ..Default::default()
                    };
                    dev.CreateComputePipelineState(&desc).expect("split piece PSO")
                })
                .collect();
            let whole_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&rs),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: whole_dxil.as_ptr().cast(),
                    BytecodeLength: whole_dxil.len(),
                },
                ..Default::default()
            };
            let whole_pso: ID3D12PipelineState =
                dev.CreateComputePipelineState(&whole_desc).expect("whole PSO");
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() })
                .expect("CreateCommandQueue");
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).expect("alloc");
            let list: ID3D12GraphicsCommandList =
                dev.CreateCommandList(0, ty, &alloc, None).expect("list");
            let cbv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("CBV heap");
            let samp_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("sampler heap");
            let commands = pso::chain_commands_storage(&dev, pso::chain_commands_bytes(1, true).max(256))
                .expect("commands buffer");
            (rs, chain_sig, tail_sig, pieces, whole_pso, queue, fence, alloc, list, cbv_heap, samp_heap, commands)
        });

    let scratch_bytes = (u64::from(split_chain.dwords_per_group) * 4 * MOST_GROUPS).max(64 << 10);
    let scratch = make_buf(
        scratch_bytes,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        true,
    );
    let io_buf = make_buf(512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    let res_buf = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);

    let args_upload = make_buf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let stats_zero = make_buf(
        INDIRECT_STATS_BUFFER_BYTES,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        false,
    );
    let stats_uav = make_buf(
        INDIRECT_STATS_BUFFER_BYTES,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COMMON,
        true,
    );
    let stats_rb = make_buf(
        INDIRECT_STATS_BUFFER_BYTES,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_STATE_COPY_DEST,
        false,
    );
    let cmds_rb = make_buf(256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);

    let bytes0 = (input0.len() * 4) as u64;
    let bytes1 = (input1.len() * 4) as u64;
    let bytes2 = (input2.len() * 4) as u64;
    let bytes3 = (input3.len() * 4) as u64;
    let up0 = make_buf(bytes0, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let up1 = make_buf(bytes1, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let up2 = make_buf(bytes2, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let up3 = make_buf(bytes3, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let mem0 = make_buf(bytes0, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    let mem1 = make_buf(bytes1, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    let mem2 = make_buf(bytes2, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    let mem3 = make_buf(bytes3, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    let rb0 = make_buf(bytes0, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
    let rb1 = make_buf(bytes1, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
    let rb2 = make_buf(bytes2, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
    let rb3 = make_buf(bytes3, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);

    unsafe {
        // 4 dispatch arg triples spaced 16 bytes apart: zero_grid, active=1, active=3, active=1(no-stats).
        let args_words: [u32; 16] = [
            0, 1, 1, 0,
            groups1[0], groups1[1], groups1[2], 0,
            groups2[0], groups2[1], groups2[2], 0,
            groups3[0], groups3[1], groups3[2], 0,
        ];
        let mut p = std::ptr::null_mut();
        args_upload.Map(0, None, Some(&mut p)).expect("Map args_upload");
        std::ptr::copy_nonoverlapping(args_words.as_ptr(), p.cast::<u32>(), args_words.len());
        args_upload.Unmap(0, None);

        let mut p_zero = std::ptr::null_mut();
        stats_zero.Map(0, None, Some(&mut p_zero)).expect("Map stats_zero");
        std::ptr::write_bytes(p_zero.cast::<u8>(), 0, INDIRECT_STATS_BUFFER_BYTES as usize);
        stats_zero.Unmap(0, None);

        for (upload, data) in [(&up0, &input0), (&up1, &input1), (&up2, &input2), (&up3, &input3)] {
            let mut dst = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut dst)).expect("Map upload");
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst.cast::<u32>(), data.len());
            upload.Unmap(0, None);
        }
    }

    // Drain in-flight GPU work on unwind before COM buffers/allocators drop.
    struct GpuFenceGuard<'a> {
        dev: &'a ID3D12Device,
        fence: &'a ID3D12Fence,
        signaled: bool,
        waited: bool,
    }
    impl Drop for GpuFenceGuard<'_> {
        fn drop(&mut self) {
            if self.signaled && !self.waited {
                let _ = unsafe { crate::gpu::fence::wait(self.fence, 1, self.dev, None, 10_000) };
            }
        }
    }
    let mut fence_guard = GpuFenceGuard { dev: &dev, fence: &fence, signaled: false, waited: false };

    super::super::super::title_textures::own_work(|| unsafe {
        list.CopyBufferRegion(&mem0, 0, &up0, 0, bytes0);
        list.CopyBufferRegion(&mem1, 0, &up1, 0, bytes1);
        list.CopyBufferRegion(&mem2, 0, &up2, 0, bytes2);
        list.CopyBufferRegion(&mem3, 0, &up3, 0, bytes3);
        list.CopyBufferRegion(&stats_uav, 0, &stats_zero, 0, INDIRECT_STATS_BUFFER_BYTES);
        list.ResourceBarrier(&[
            transition(&mem0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&mem1, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&mem2, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&mem3, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&stats_uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);

        let args_va = args_upload.GetGPUVirtualAddress();
        let stats_va = stats_uav.GetGPUVirtualAddress();
        let tail_off = pso::chain_tail_offset(1);
        let r0_cnt_off = pso::chain_r0_count_offset(1);
        let whole_cnt_off = pso::chain_whole_count_offset(1);
        let zeros = [0u32; 8];

        for (arg_off, mem_buf, stats_opt) in [
            (0u64, &mem0, Some((stats_va, true))),
            (16u64, &mem1, Some((stats_va, true))),
            (32u64, &mem2, Some((stats_va, true))),
            (48u64, &mem3, None),
        ] {
            pso::record_indirect_slicer_count_with(
                &list,
                args_va + arg_off,
                1,
                MOST_GROUPS,
                &commands,
                stats_opt,
                |slicer| list.SetPipelineState(slicer),
            )
            .expect("record count-buffer indirect slicer");
            list.SetDescriptorHeaps(&[Some(cbv_heap.clone()), Some(samp_heap.clone())]);
            list.SetComputeRootSignature(&rs);
            list.SetComputeRootUnorderedAccessView(0, io_buf.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, res_buf.GetGPUVirtualAddress());
            for k in 2..6 {
                list.SetComputeRootUnorderedAccessView(k, mem_buf.GetGPUVirtualAddress());
            }
            // Match `set_unused_roots`: valid scratch VA + zeroed slab constants before whole-tail EI.
            list.SetComputeRootUnorderedAccessView(6, scratch.GetGPUVirtualAddress());
            list.SetComputeRoot32BitConstants(7, 8, zeros.as_ptr().cast(), 0);

            list.SetPipelineState(&whole_pso);
            list.ExecuteIndirect(&tail_sig, 1, &commands, tail_off, &commands, whole_cnt_off);
            pso::record_dispatch_chain_indirect_r1(
                &list,
                &chain_sig,
                &commands,
                r0_cnt_off,
                &scratch,
                pieces.as_slice(),
                |piece| list.SetPipelineState(piece),
            );
            pso::restore_indirect_commands(&list, &commands);
        }

        list.ResourceBarrier(&[
            transition(&mem0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&mem1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&mem2, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&mem3, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&stats_uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&commands, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
        ]);
        list.CopyBufferRegion(&rb0, 0, &mem0, 0, bytes0);
        list.CopyBufferRegion(&rb1, 0, &mem1, 0, bytes1);
        list.CopyBufferRegion(&rb2, 0, &mem2, 0, bytes2);
        list.CopyBufferRegion(&rb3, 0, &mem3, 0, bytes3);
        list.CopyBufferRegion(&stats_rb, 0, &stats_uav, 0, INDIRECT_STATS_BUFFER_BYTES);
        list.CopyBufferRegion(&cmds_rb, 0, &commands, tail_off, pso::CHAIN_COUNT_TAIL_BYTES);
        list.Close().expect("Close r1-whole-tail command list");
    });

    let cl: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
    unsafe {
        let submitted = super::super::super::queue_submit::with(queue.as_raw() as usize, || {
            super::super::raw_native_queue_execute_unlocked(&queue, &[cl.as_raw()]);
            super::super::raw_native_queue_signal_unlocked(&queue, &fence, 1).map_err(|_| ())?;
            Ok::<(), ()>(())
        });
        if submitted.is_ok() {
            fence_guard.signaled = true;
        }
        assert!(submitted.is_ok(), "submit r1-whole-tail command list");
        crate::gpu::fence::wait(&fence, 1, &dev, None, 10_000).expect("GPU wait for r1-whole-tail");
        fence_guard.waited = true;
    }

    let read_u32s = |rb: &ID3D12Resource, len: usize| -> Vec<u32> {
        unsafe {
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).expect("Map readback");
            let out = std::slice::from_raw_parts(p.cast::<u32>(), len).to_vec();
            rb.Unmap(0, None);
            out
        }
    };
    let out0 = read_u32s(&rb0, input0.len());
    let out1 = read_u32s(&rb1, input1.len());
    let out2 = read_u32s(&rb2, input2.len());
    let out3 = read_u32s(&rb3, input3.len());
    let stats_vec = read_u32s(&stats_rb, INDIRECT_STATS_WORDS);
    let stats_raw: [u32; INDIRECT_STATS_WORDS] = stats_vec.try_into().expect("32 stats words");
    let cmds_tail = read_u32s(&cmds_rb, 6);

    drop(fence_guard);

    assert_eq!(out0, input0, "active=0 (zero_grid) must skip both whole-tail and pieces");
    assert_eq!(out1, expected1, "active=1 (single-round split pieces) must match unsplit whole");
    assert_eq!(out2, expected2, "active>=2 (conditional whole-tail) must match unsplit whole");
    assert_eq!(out3, expected3, "active=1 with INDIRECT_SLICER_COUNT (stats=None) must match unsplit whole");

    let stats = IndirectStats::decode(&stats_raw);
    assert_eq!(stats.calls, 3, "3 stats-enabled count-buffer slicer dispatches");
    assert_eq!(stats.zero_grid, 1, "active=0 must increment zero_grid");
    assert_eq!(&stats_raw[24..], &[2, 1, 0, 0, 0, 0, 0, 0], "normal and overflow grids both have no zero axes");
    assert_eq!(stats.overflow_whole, 1, "active=3 must route to overflow_whole");
    assert_eq!(stats.overflow_dropped, 0, "ready whole must never drop overflow");
    assert_eq!(stats.max_needed, 3, "48 groups / 16 per round = 3 rounds needed");
    assert_eq!(stats.rounds[0], 1, "zero_grid increments rounds[0]");
    assert_eq!(stats.rounds[1], 1, "active=1 increments rounds[1]");

    assert_eq!(&cmds_tail[0..3], &[0, 0, 0], "active=1 must zero whole-tail dispatch args");
    assert_eq!(cmds_tail[4], 1, "active=1 must store r0_active=1 at tail+16");
    assert_eq!(cmds_tail[5], 0, "active=1 must store whole_tail_active=0 at tail+20");
}

#[cfg(feature = "t-d3d12x-real")]
/// GPU stress test at `rounds == 8` with `used == rounds` (zero trailing empty rounds) and no DRED:
/// runs the real indirect split chain (`record_indirect_slicer` + `record_dispatch_chain_indirect` +
/// `restore_indirect_commands`) immediately followed by a consumer compute dispatch reading the
/// output UAV in reverse order (so threadgroup 0 hits round 7's final writes first) with zero
/// extra barrier emitted by the caller, repeated 100x.
#[test]
fn indirect_r8_used_eq_rounds_trailing_uav_consumer_stress() {
    let _gpu_lock = GPU_SCRATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use crate::gpu::dxil::{
        kernel::{Entry, KernelOptions},
        lower::Lw,
        module::{BinOp, CastOp, Pred},
    };
    use crate::gpu::recomp::{dxc, runner, CsInterface};
    use windows::Win32::Graphics::Direct3D12::{
        ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12DescriptorHeap,
        ID3D12Fence, ID3D12GraphicsCommandList, ID3D12PipelineState, ID3D12Resource,
        ID3D12RootSignature, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE,
        D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_BARRIER,
        D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_TRANSITION_BARRIER,
        D3D12_RESOURCE_UAV_BARRIER, D3D12_SHADER_BYTECODE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    if runner::wave32_supported() != Ok(true) {
        return runner::skip_test("no wave32 GPU");
    }
    if dxc::location().is_err() {
        return runner::skip_test("DXC unavailable");
    }
    let Ok(dev) = runner::device() else {
        return runner::skip_test("no GPU");
    };

    const THREADS: u32 = 32;
    const ROUNDS: u32 = 8;
    const MOST_GROUPS: u64 = 1024;
    const GROUPS: u32 = (ROUNDS as u64 * MOST_GROUPS) as u32; // 8192 groups -> used == 8 == ROUNDS
    const TOTAL_WORDS: u32 = GROUPS * THREADS;
    const ITERATIONS: u32 = 64;

    let geometry = [THREADS, 1, 1];
    let cs = CsInterface { threads: geometry, ..Default::default() };
    let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
    let (tid, _) = lw.setup_lanes_compute(geometry, false);
    let mem = lw.mems[0];
    let group_id = lw.s.group_id(0);
    let count = lw.c(THREADS);
    let base = lw.mul(group_id, count);
    let index = lw.add(base, tid);
    let offset = lw.shlc(index, 2);
    let original = lw.s.raw_load(mem, offset, 1)[0];
    let i64_ty = lw.s.m.i64();
    let lo = lw.s.m.cast(CastOp::ZExt, original, i64_ty);
    let hi = lw.s.m.cast(CastOp::ZExt, tid, i64_ty);
    let shift = lw.s.m.const_int(i64_ty, 32);
    let hi = lw.s.m.bin(BinOp::Shl, hi, shift);
    let pair = lw.s.m.bin(BinOp::Or, lo, hi);
    let trips = lw.andc(tid, 3);
    let trips = lw.addc(trips, 1);
    let mut value = original;
    let i32_ty = lw.s.m.i32();
    let zero = lw.c(0);
    for round in 1..=16u32 {
        let pred = lw.cur();
        let body = lw.block(Some(2));
        let exit = lw.block(Some(1));
        lw.br(body);
        lw.s.m.set_block(body);
        let counter = lw.s.m.phi(i32_ty);
        let acc = lw.s.m.phi(i32_ty);
        lw.s.m.add_incoming(counter, zero, pred);
        lw.s.m.add_incoming(acc, value, pred);
        let next = lw.addc(counter, 1);
        value = lw.add(acc, original);
        value = lw.addc(value, round);
        lw.s.m.add_incoming(counter, next, body);
        lw.s.m.add_incoming(acc, value, body);
        let again = lw.cmp(Pred::ULt, next, trips);
        lw.cond_br(again, body, exit);
        lw.s.m.set_block(exit);
    }
    let pair_lo = lw.s.m.cast(CastOp::Trunc, pair, i32_ty);
    let high = lw.s.m.bin(BinOp::LShr, pair, shift);
    let pair_hi = lw.s.m.cast(CastOp::Trunc, high, i32_ty);
    let both = lw.xor(pair_lo, pair_hi);
    value = lw.add(value, both);
    // Stretch the final piece so round 7 stays active across SMs when the consumer launches.
    let spin_pred = lw.cur();
    let spin_body = lw.block(Some(2));
    let spin_exit = lw.block(Some(1));
    let spin_limit = lw.c(256);
    lw.br(spin_body);
    lw.s.m.set_block(spin_body);
    let spin_i = lw.s.m.phi(i32_ty);
    let spin_acc = lw.s.m.phi(i32_ty);
    lw.s.m.add_incoming(spin_i, zero, spin_pred);
    lw.s.m.add_incoming(spin_acc, value, spin_pred);
    let spin_next = lw.addc(spin_i, 1);
    let spin_rot = lw.xor(spin_acc, spin_next);
    value = lw.add(spin_rot, original);
    lw.s.m.add_incoming(spin_i, spin_next, spin_body);
    lw.s.m.add_incoming(spin_acc, value, spin_body);
    let spin_more = lw.cmp(Pred::ULt, spin_next, spin_limit);
    lw.cond_br(spin_more, spin_body, spin_exit);
    lw.s.m.set_block(spin_exit);
    lw.s.raw_store(mem, offset, &[value]);
    lw.s.m.ret();
    lw.s.m.optimize();

    let split_chain = lw.s.split_compute(geometry, None, 40).expect("split synthetic compute");
    assert!(split_chain.pieces.len() >= 3, "expected >= 3 split pieces");
    let whole_dxil = lw.s.try_finish(geometry, Some(32)).expect("finish whole DXIL");

    let input: Vec<u32> = (0..TOTAL_WORDS)
        .map(|i| i.wrapping_mul(0x9E37_79B1).wrapping_add(0x1357_9BDF))
        .collect();
    let expected = runner::dispatch(&whole_dxil, [GROUPS, 1, 1], &[], &input)
        .expect("whole reference dispatch");
    assert_ne!(expected, input);

    const SEED_HLSL: &str = r#"
#define RS "SRV(t0), UAV(u0)"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint off = dtid.x * 4u;
    dst.Store(off, src.Load(off));
}
"#;
    const CONSUMER_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint iter; uint total; };
ByteAddressBuffer expected : register(t0);
RWByteAddressBuffer mem : register(u0);
RWByteAddressBuffer report : register(u1);
[RootSignature(RS)]
[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint idx = total - 1u - dtid.x;
    uint off = idx * 4u;
    uint got = mem.Load(off);
    uint want = expected.Load(off);
    if (got != want) {
        uint prev;
        report.InterlockedAdd(0u, 1u, prev);
        if (prev == 0u) {
            report.Store(4u, iter);
            report.Store(8u, idx);
            report.Store(12u, got);
            report.Store(16u, want);
        }
    }
}
"#;

    let seed_dxil = dxc::compile(SEED_HLSL, "main", "cs_6_0", &[]).expect("compile seed CS");
    let cons_dxil = dxc::compile(CONSUMER_HLSL, "main", "cs_6_0", &[]).expect("compile consumer CS");

    let make_buf = |size: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool| -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        super::super::super::title_textures::own_work(|| unsafe {
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut r,
            )
            .expect("CreateCommittedResource");
        });
        r.expect("buffer resource")
    };
    let transition = |r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    };
    let uav_barrier = || D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };

    let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let (
        rs,
        chain_sig,
        pieces,
        seed_rs,
        seed_pso,
        cons_rs,
        cons_pso,
        queue,
        fence,
        _alloc,
        list,
        cbv_heap,
        samp_heap,
        commands,
    ) = super::super::super::title_textures::own_work(|| unsafe {
        let rs = pso::dispatch_chain_root_signature(&dev, &[]).expect("chain root signature");
        let chain_sig = pso::chain_command_signature(&dev, &rs).expect("chain command signature");
        let pieces: Vec<ID3D12PipelineState> = split_chain
            .pieces
            .iter()
            .map(|dxil| {
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&rs),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: dxil.as_ptr().cast(),
                        BytecodeLength: dxil.len(),
                    },
                    ..Default::default()
                };
                dev.CreateComputePipelineState(&desc).expect("split piece PSO")
            })
            .collect();
        let make_cs = |dxil: &[u8]| -> (ID3D12RootSignature, ID3D12PipelineState) {
            let cs_rs: ID3D12RootSignature = dev.CreateRootSignature(0, dxil).expect("CS root sig");
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&cs_rs),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr().cast(),
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            };
            let cs_pso: ID3D12PipelineState = dev.CreateComputePipelineState(&desc).expect("CS PSO");
            (cs_rs, cs_pso)
        };
        let (seed_rs, seed_pso) = make_cs(&seed_dxil);
        let (cons_rs, cons_pso) = make_cs(&cons_dxil);
        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() })
            .expect("CreateCommandQueue");
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).expect("alloc");
        let list: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, ty, &alloc, None).expect("list");
        let cbv_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("CBV heap");
        let samp_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("sampler heap");
        let commands = pso::chain_commands_storage(&dev, pso::chain_commands_bytes(ROUNDS, false).max(256))
            .expect("commands buffer");
        (
            rs, chain_sig, pieces, seed_rs, seed_pso, cons_rs, cons_pso, queue, fence, alloc, list,
            cbv_heap, samp_heap, commands,
        )
    });

    let bytes = (input.len() * 4) as u64;
    let scratch_bytes = (u64::from(split_chain.dwords_per_group) * 4 * MOST_GROUPS).max(64 << 10);
    let scratch = make_buf(scratch_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
    let io_buf = make_buf(512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    let res_buf = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    let args_upload = make_buf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let src_upload = make_buf(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let exp_upload = make_buf(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let rep_zero = make_buf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let src_buf = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false);
    let exp_buf = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false);
    let mem_buf = make_buf(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
    let report_buf = make_buf(256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    let report_rb = make_buf(256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);

    unsafe {
        let mut p = std::ptr::null_mut();
        args_upload.Map(0, None, Some(&mut p)).expect("Map args_upload");
        let args_words = [GROUPS, 1u32, 1u32, 0u32];
        std::ptr::copy_nonoverlapping(args_words.as_ptr(), p.cast::<u32>(), args_words.len());
        args_upload.Unmap(0, None);

        for (up, data) in [(&src_upload, &input), (&exp_upload, &expected)] {
            let mut dst = std::ptr::null_mut();
            up.Map(0, None, Some(&mut dst)).expect("Map upload");
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst.cast::<u32>(), data.len());
            up.Unmap(0, None);
        }
        let mut pz = std::ptr::null_mut();
        rep_zero.Map(0, None, Some(&mut pz)).expect("Map rep_zero");
        std::ptr::write_bytes(pz.cast::<u8>(), 0, 256);
        rep_zero.Unmap(0, None);
    }

    struct GpuFenceGuard<'a> {
        dev: &'a ID3D12Device,
        fence: &'a ID3D12Fence,
        signaled: bool,
        waited: bool,
    }
    impl Drop for GpuFenceGuard<'_> {
        fn drop(&mut self) {
            if self.signaled && !self.waited {
                let _ = unsafe { crate::gpu::fence::wait(self.fence, 1, self.dev, None, 10_000) };
            }
        }
    }
    let mut fence_guard = GpuFenceGuard { dev: &dev, fence: &fence, signaled: false, waited: false };

    super::super::super::title_textures::own_work(|| unsafe {
        list.CopyBufferRegion(&src_buf, 0, &src_upload, 0, bytes);
        list.CopyBufferRegion(&exp_buf, 0, &exp_upload, 0, bytes);
        list.CopyBufferRegion(&report_buf, 0, &rep_zero, 0, 256);
        list.ResourceBarrier(&[
            transition(&src_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ),
            transition(&exp_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ),
            transition(&report_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);

        let args_va = args_upload.GetGPUVirtualAddress();
        let src_va = src_buf.GetGPUVirtualAddress();
        let exp_va = exp_buf.GetGPUVirtualAddress();
        let mem_va = mem_buf.GetGPUVirtualAddress();
        let rep_va = report_buf.GetGPUVirtualAddress();
        let io_va = io_buf.GetGPUVirtualAddress();
        let res_va = res_buf.GetGPUVirtualAddress();

        for iter in 0..ITERATIONS {
            // 1. Re-seed `mem_buf` with pre-chain input and drain with UAV(NULL).
            list.SetComputeRootSignature(&seed_rs);
            list.SetPipelineState(&seed_pso);
            list.SetComputeRootShaderResourceView(0, src_va);
            list.SetComputeRootUnorderedAccessView(1, mem_va);
            list.Dispatch(GROUPS, 1, 1);
            list.ResourceBarrier(&[uav_barrier()]);

            // 2. Run the real split indirect chain at r=8 with used==8 (zero trailing empty rounds).
            pso::record_indirect_slicer(
                &list,
                args_va,
                ROUNDS,
                MOST_GROUPS,
                &commands,
                |slicer| list.SetPipelineState(slicer),
            )
            .expect("record indirect slicer");
            list.SetDescriptorHeaps(&[Some(cbv_heap.clone()), Some(samp_heap.clone())]);
            list.SetComputeRootSignature(&rs);
            list.SetComputeRootUnorderedAccessView(0, io_va);
            list.SetComputeRootUnorderedAccessView(1, res_va);
            for k in 2..6 {
                list.SetComputeRootUnorderedAccessView(k, mem_va);
            }
            pso::record_dispatch_chain_indirect(
                &list,
                &chain_sig,
                &commands,
                ROUNDS,
                &scratch,
                pieces.as_slice(),
                |piece| list.SetPipelineState(piece),
            );
            pso::restore_indirect_commands(&list, &commands);

            // 3. Immediately consume `mem_buf` with ZERO caller UAV barrier after the chain.
            list.SetComputeRootSignature(&cons_rs);
            list.SetPipelineState(&cons_pso);
            let cons_consts = [iter, TOTAL_WORDS];
            list.SetComputeRoot32BitConstants(0, 2, cons_consts.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, exp_va);
            list.SetComputeRootUnorderedAccessView(2, mem_va);
            list.SetComputeRootUnorderedAccessView(3, rep_va);
            list.Dispatch(GROUPS, 1, 1);
            list.ResourceBarrier(&[uav_barrier()]);
        }

        list.ResourceBarrier(&[transition(
            &report_buf,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&report_rb, 0, &report_buf, 0, 256);
        list.Close().expect("Close r8 trailing-uav stress list");
    });

    let cl: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
    unsafe {
        let submitted = super::super::super::queue_submit::with(queue.as_raw() as usize, || {
            super::super::raw_native_queue_execute_unlocked(&queue, &[cl.as_raw()]);
            super::super::raw_native_queue_signal_unlocked(&queue, &fence, 1).map_err(|_| ())?;
            Ok::<(), ()>(())
        });
        if submitted.is_ok() {
            fence_guard.signaled = true;
        }
        assert!(submitted.is_ok(), "submit r8 trailing-uav stress list");
        crate::gpu::fence::wait(&fence, 1, &dev, None, 20_000).expect("GPU wait for r8 stress");
        fence_guard.waited = true;
    }

    let report = unsafe {
        let mut p = std::ptr::null_mut();
        report_rb.Map(0, None, Some(&mut p)).expect("Map report_rb");
        let out = std::slice::from_raw_parts(p.cast::<u32>(), 5).to_vec();
        report_rb.Unmap(0, None);
        out
    };
    drop(fence_guard);

    assert_eq!(
        report[0], 0,
        "consumer read {} stale output word(s) after r=8 used==rounds chain (first: iter={} idx={} got={:#x} want={:#x})",
        report[0], report[1], report[2], report[3], report[4]
    );
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn shrunk_indirect_round_scaling_policy_and_nominal_bytes() {
    // Kill switch parser: default ON, explicit 0/false/off disables.
    assert!(parse_scale_shrunk_rounds_enabled(None));
    assert!(parse_scale_shrunk_rounds_enabled(Some("")));
    assert!(parse_scale_shrunk_rounds_enabled(Some("1")));
    assert!(parse_scale_shrunk_rounds_enabled(Some("true")));
    assert!(!parse_scale_shrunk_rounds_enabled(Some("0")));
    assert!(!parse_scale_shrunk_rounds_enabled(Some(" 0 ")));
    assert!(!parse_scale_shrunk_rounds_enabled(Some("FALSE")));
    assert!(!parse_scale_shrunk_rounds_enabled(Some(" off ")));

    {
        let _off = ScaleShrunkGuard::disable();
        assert!(!scale_shrunk_rounds_enabled());
        {
            let _on = ScaleShrunkGuard::enable();
            assert!(scale_shrunk_rounds_enabled());
        }
        assert!(!scale_shrunk_rounds_enabled());
    }

    // Retired-drain trigger: only when room < want AND retired > 0.
    assert!(!scratch_pool::should_drain_retired_for_room(64 * MB, 64 * MB, 32 * MB));
    assert!(!scratch_pool::should_drain_retired_for_room(32 * MB, 64 * MB, 0));
    assert!(scratch_pool::should_drain_retired_for_room(32 * MB, 64 * MB, 1));
    assert!(scratch_pool::should_drain_retired_for_room(0, 32 * MB, 38 * MB));

    // Nominal per-recording scratch tracks shared target when enabled, or capped budget/total otherwise.
    assert_eq!(nominal_indirect_scratch_bytes(256 * MB, 64 * MB, Some(32 * MB), 256 << 10), 32 * MB);
    assert_eq!(nominal_indirect_scratch_bytes(256 * MB, 384 * MB, Some(64 * MB), 256 << 10), 64 * MB);
    assert_eq!(nominal_indirect_scratch_bytes(256 * MB, 384 * MB, None, 256 << 10), 64 * MB);
    assert_eq!(nominal_indirect_scratch_bytes(256 * MB, 32 * MB, None, 256 << 10), 32 * MB);
    assert_eq!(nominal_indirect_scratch_bytes(16 * MB, 384 * MB, None, 256 << 10), 16 * MB);
    assert_eq!(nominal_indirect_scratch_bytes(256 * MB, 64 * MB, Some(32 * MB), 40 * MB), 40 * MB);

    let g = 200 << 10; // ~200 KiB per group (typical retail split program)
    // r1-whole-tail always uses 1 round.
    assert_eq!(indirect_rounds_for_scratch(16, true, true, true, 2 * MB, 32 * MB, g), 1);
    // Ready whole never scales rounds (whole tail handles overflow).
    assert_eq!(indirect_rounds_for_scratch(16, false, true, true, 2 * MB, 32 * MB, g), 16);
    assert_eq!(indirect_rounds_for_scratch(8, false, true, true, 2 * MB, 32 * MB, g), 8);
    // Kill switch OFF keeps base_rounds unchanged.
    assert_eq!(indirect_rounds_for_scratch(8, false, false, false, 2 * MB, 32 * MB, g), 8);
    // Un-shrunk scratch (>= nominal) never scales rounds.
    assert_eq!(indirect_rounds_for_scratch(16, false, false, true, 32 * MB, 32 * MB, g), 16);
    assert_eq!(indirect_rounds_for_scratch(16, false, false, true, 64 * MB, 32 * MB, g), 16);
    // Shrunk without whole: 32 MiB -> 2 MiB (full_most=163, actual_most=10 -> denom=5 -> factor=33).
    assert_eq!(indirect_rounds_for_scratch(8, false, false, true, 2 * MB, 32 * MB, g), 264);
    assert_eq!(indirect_rounds_for_scratch(16, false, false, true, 2 * MB, 32 * MB, g), 528);
    // Worst-case 2D floor rounding: full_most=60, actual_most=7 (g=(4,15,8) needs 120 rounds vs 8 full).
    let r2d = indirect_rounds_for_scratch(8, false, false, true, 7 * 1024, 60 * 1024, 1024);
    assert!(r2d >= 120 && r2d == 160, "expected 160 rounds for 2D worst-case floor rounding, got {r2d}");
    // Large group where actual_most == 1 (denom clamps to 1, not 0): full_most=16, actual_most=1 -> factor=16.
    assert_eq!(indirect_rounds_for_scratch(8, false, false, true, 2 * MB, 32 * MB, 2 * MB), 128);
    // Equal integer group capacities despite slight byte difference: no scaling.
    assert_eq!(indirect_rounds_for_scratch(16, false, false, true, 3000, 3500, 1000), 16);
    // Clamped at MAX_INDIRECT_ROUNDS (1024).
    assert_eq!(indirect_rounds_for_scratch(16, false, false, true, 1024, 128 * MB, 1024), MAX_INDIRECT_ROUNDS);
    // Zero group_bytes does not divide by zero.
    assert_eq!(indirect_rounds_for_scratch(8, false, false, true, 2 * MB, 32 * MB, 0), 256);
}

#[cfg(feature = "t-d3d12x-real")]
/// Real GPU end-to-end regression test for forced `room == 0` (`LEAST = 2 MiB` shrunk scratch)
/// without a ready whole PSO (`has_whole == false`) on a big indirect grid (`needed > base_rounds`):
/// - With `UCL_SPLIT_INDIRECT_SCALE_SHRUNK=0`, reproduces the silent-skip bug (`0` groups written).
/// - With scaling enabled (default), `execute_indirect_with` scales rounds to match nominal scratch
///   and every group writes its exact expected result.
#[test]
fn execute_indirect_room_zero_without_whole_scales_rounds_and_writes_every_group() {
    let _gpu_lock = GPU_SCRATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use crate::gpu::recomp::{dxc, runner};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    if dxc::location().is_err() {
        return runner::skip_test("DXC unavailable");
    }
    let Ok(dev) = runner::device() else {
        return runner::skip_test("no GPU");
    };

    const GROUPS: u32 = 96; // 96 groups * 512 KiB = 48 MiB (> 16 * 2 MiB = 32 MiB -> 24 rounds > 16!)
    const GROUP_WORDS: u32 = 131_072; // 512 KiB per group -> 4 groups per 2 MiB LEAST scratch
    const OUT_BYTES: u64 = (GROUPS as u64) * 4;

    let piece0_hlsl = "
        cbuffer ChainSlab : register(b0, space2) { uint4 slab_size; uint4 slab_origin; };
        RWByteAddressBuffer scratch : register(u0, space2);
        [numthreads(1, 1, 1)]
        void main(uint3 gid : SV_GroupID) {
            uint g = slab_origin.x + gid.x;
            scratch.Store(gid.x * 4u, g ^ 0x5A5A0001u);
        }
    ";
    let piece1_hlsl = "
        cbuffer ChainSlab : register(b0, space2) { uint4 slab_size; uint4 slab_origin; };
        RWByteAddressBuffer scratch : register(u0, space2);
        RWByteAddressBuffer res : register(u1, space0);
        [numthreads(1, 1, 1)]
        void main(uint3 gid : SV_GroupID) {
            uint g = slab_origin.x + gid.x;
            uint v = scratch.Load(gid.x * 4u);
            res.Store(g * 4u, v ^ 0xA5A50002u);
        }
    ";
    let dxil0 = dxc::compile(piece0_hlsl, "main", "cs_6_0", &[]).expect("compile piece 0");
    let dxil1 = dxc::compile(piece1_hlsl, "main", "cs_6_0", &[]).expect("compile piece 1");

    let make_buf = |bytes: u64, heap_ty: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool| -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap_ty, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut r,
            )
            .expect("CreateCommittedResource")
        };
        r.unwrap()
    };
    let transition = |res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };

    let (rs, pso0, pso1, queue, fence, args_buf, zero_buf, res_buf, rb_buf) =
        super::super::super::title_textures::own_work(|| unsafe {
            let rs = pso::dispatch_chain_root_signature(&dev, &[]).expect("chain rs");
            let build_pso = |dxil: &[u8]| -> ID3D12PipelineState {
                dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&rs),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
                    ..Default::default()
                })
                .expect("CreateComputePipelineState")
            };
            let pso0 = build_pso(&dxil0);
            let pso1 = build_pso(&dxil1);
            let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() })
                .expect("CreateCommandQueue");
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let args_buf = make_buf(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
            let zero_buf = make_buf(OUT_BYTES, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
            let res_buf = make_buf(OUT_BYTES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
            let rb_buf = make_buf(OUT_BYTES, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
            let mut p = std::ptr::null_mut();
            args_buf.Map(0, None, Some(&mut p)).expect("Map args");
            std::ptr::copy_nonoverlapping([GROUPS, 1u32, 1u32].as_ptr(), p.cast::<u32>(), 3);
            args_buf.Unmap(0, None);
            let mut zp = std::ptr::null_mut();
            zero_buf.Map(0, None, Some(&mut zp)).expect("Map zero");
            std::ptr::write_bytes(zp.cast::<u8>(), 0, OUT_BYTES as usize);
            zero_buf.Unmap(0, None);
            (rs, pso0, pso1, queue, fence, args_buf, zero_buf, res_buf, rb_buf)
        });

    unsafe extern "system" fn never(_: *mut c_void, _: *const c_void, _: *const GUID, _: *mut *mut c_void) -> HRESULT {
        E_INVALIDARG
    }
    let key = pso0.as_raw() as usize;
    let dev_raw = dev.as_raw() as usize;
    let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;

    let builder = Arc::new(PipelineBuilder {
        device: dev.clone(),
        create: never,
        signature: rs.clone(),
        samplers: Vec::new(),
        flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        node: 0,
        record: 0x0000_0000_DEAD_C0DE,
        mode: ComputeBuild::DirectChain,
        scope: driver_cache_scope(dev.as_raw()),
    });
    CHAINS.lock().unwrap().insert(
        key,
        Arc::new(Chain {
            builder,
            tail: Mutex::new(Some(Arc::new(vec![pso1.clone()]))),
            words: GROUP_WORDS,
            whole_code_bytes: 0,
            whole_code: Mutex::new(Vec::new()),
            whole: WholeBuild::new(),
            indirect_noted: AtomicBool::new(false),
            // Suppress background whole compilation so `has_whole` remains deterministically false.
            whole_sent: AtomicBool::new(true),
            shrunk_hits: Arc::new(AtomicU32::new(0)),
            recipe: None,
        }),
    );

    // Saturate LEDGER (`room == 0`), drain any idle recycled buffers left by earlier tests in the
    // same test process, and remove any pre-existing COMPUTE shared slot so `scratch_for_list` is
    // forced to create a shrunk `LEAST = 2 MiB` private buffer.
    scratch_pool::reclaim_fenced();
    scratch_pool::drain_free_scratch();
    scratch_pool::remove_shared_slot_for_test(dev_raw, scratch_pool::ShareListType::Compute);
    let fill_bytes = scratch_total();
    LEDGER.charged.fetch_add(fill_bytes, Ordering::AcqRel);

    struct ChainCleanup {
        dev_raw: usize,
        key: usize,
        fill_bytes: u64,
    }
    impl Drop for ChainCleanup {
        fn drop(&mut self) {
            forget(self.key);
            scratch_pool::remove_shared_slot_for_test(
                self.dev_raw,
                scratch_pool::ShareListType::Compute,
            );
            LEDGER.charged.fetch_sub(self.fill_bytes, Ordering::AcqRel);
        }
    }
    let _chain_cleanup = ChainCleanup { dev_raw, key, fill_bytes };

    let args_va = unsafe { args_buf.GetGPUVirtualAddress() };
    let res_va = unsafe { res_buf.GetGPUVirtualAddress() };
    let mut fence_val = 0u64;

    let mut run_pass = |scale_on: bool| -> Vec<u32> {
        let _guard = ScaleShrunkGuard::set(scale_on);
        let _pw_off = TestPreferWholeGuard::disable();
        scratch_pool::reclaim_fenced();
        scratch_pool::drain_free_scratch();
        scratch_pool::remove_shared_slot_for_test(dev_raw, scratch_pool::ShareListType::Compute);
        let (alloc, list): (ID3D12CommandAllocator, ID3D12GraphicsCommandList) =
            super::super::super::title_textures::own_work(|| unsafe {
                let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).expect("CreateCommandAllocator");
                let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).expect("CreateCommandList");
                (alloc, list)
            });
        let list_ptr = list.as_raw();
        let list_raw = list_ptr as usize;
        let alloc_raw = alloc.as_raw() as usize;
        unsafe {
            if !super::super::is_adopted(list_ptr) {
                super::super::adopt(list_ptr, Kind::CommandList);
            }
            super::super::super::list_x::on_create(list_ptr, alloc_raw, 0, ty);
            super::super::super::alloc_pool::created_on(list_raw, alloc_raw, ty.0);
        }
        struct PassCleanup {
            list_raw: usize,
            alloc_raw: usize,
        }
        impl Drop for PassCleanup {
            fn drop(&mut self) {
                super::super::super::list_x::on_release(self.list_raw);
                allocator_reset(self.alloc_raw);
                list_reset(self.list_raw);
                super::super::super::alloc_pool::forget_list(self.list_raw);
                super::super::super::alloc_pool::remove_for_test(self.alloc_raw);
            }
        }
        let _pass_cleanup = PassCleanup { list_raw, alloc_raw };

        unsafe {
            list.ResourceBarrier(&[transition(&res_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyBufferRegion(&res_buf, 0, &zero_buf, 0, OUT_BYTES);
            list.ResourceBarrier(&[transition(&res_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);

            let res = super::super::super::title_textures::own_work(|| {
                execute_indirect_with(
                    &list,
                    key,
                    key,
                    alloc_raw,
                    args_va,
                    || {},
                    |_root| {
                        list.SetComputeRootSignature(&rs);
                        list.SetComputeRootUnorderedAccessView(0, res_va);
                        list.SetComputeRootUnorderedAccessView(1, res_va);
                        for k in 2..6 {
                            list.SetComputeRootUnorderedAccessView(k, res_va);
                        }
                        Ok(())
                    },
                )
            });
            assert_eq!(res, Ok(Indirect::Ran));

            list.ResourceBarrier(&[transition(&res_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&rb_buf, 0, &res_buf, 0, OUT_BYTES);
            list.ResourceBarrier(&[transition(&res_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            list.Close().expect("list.Close");

            let cl: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
            fence_val += 1;
            let submitted = super::super::super::queue_submit::with(queue.as_raw() as usize, || {
                super::super::raw_native_queue_execute_unlocked(&queue, &[cl.as_raw()]);
                super::super::raw_native_queue_signal_unlocked(&queue, &fence, fence_val).map_err(|_| ())?;
                Ok::<(), ()>(())
            });
            assert!(submitted.is_ok(), "submit room-zero indirect test list");
            crate::gpu::fence::wait(&fence, fence_val, &dev, None, 15_000).expect("GPU wait");

            let mut p = std::ptr::null_mut();
            rb_buf.Map(0, None, Some(&mut p)).expect("Map rb");
            let out = std::slice::from_raw_parts(p.cast::<u32>(), GROUPS as usize).to_vec();
            rb_buf.Unmap(0, None);
            out
        }
    };

    // Pass 1 (scaling OFF): reproduces the silent-skip overflow bug at room == 0 without whole.
    let out_disabled = run_pass(false);
    assert_eq!(
        out_disabled,
        vec![0u32; GROUPS as usize],
        "with shrunk-round scaling disabled, 96 groups at 4/round (24 > 16) without whole must reproduce the silent skip"
    );

    // Pass 2 (scaling ON, default): every single group must execute and write its expected value.
    let scaled_before = SHRUNK_ROUNDS_SCALED.load(Ordering::Relaxed);
    let out_enabled = run_pass(true);
    let expected: Vec<u32> = (0..GROUPS).map(|g| (g ^ 0x5A5A_0001) ^ 0xA5A5_0002).collect();
    assert_eq!(
        out_enabled, expected,
        "with shrunk-round scaling enabled at room == 0 without whole, all {GROUPS} groups must write their expected values"
    );
    assert!(
        SHRUNK_ROUNDS_SCALED.load(Ordering::Relaxed) > scaled_before,
        "SHRUNK_ROUNDS_SCALED counter must increment when shrunk rounds scale up"
    );
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn direct_whole_and_release_pieces_switches_default_off() {
    assert!(!direct_whole_on(None));
    assert!(!direct_whole_on(Some("")));
    assert!(!direct_whole_on(Some("0")));
    assert!(!direct_whole_on(Some("false")));
    assert!(direct_whole_on(Some("1")));
    assert!(direct_whole_on(Some(" 1 ")));

    assert!(!release_pieces_on(None));
    assert!(!release_pieces_on(Some("")));
    assert!(!release_pieces_on(Some("0")));
    assert!(!release_pieces_on(Some("off")));
    assert!(release_pieces_on(Some("1")));
    assert!(release_pieces_on(Some(" 1 ")));

    let mut snap = [0u64; 29];
    snap[23] = 1403;
    snap[24] = 81 << 20;
    let line = format_counts_line(&snap);
    assert!(
        line.ends_with("; released 1403 pieces, 81 MiB whole-dxil"),
        "unexpected counts line: {line}"
    );
    snap[25] = 7;
    snap[26] = 1024;
    snap[27] = 64;
    snap[28] = 2;
    let line_capped = format_counts_line(&snap);
    assert!(
        line_capped.ends_with("; released 1403 pieces, 81 MiB whole-dxil; rounds_capped 7 (wanted_max=1024, capped_to=64, waited_whole=2)"),
        "unexpected capped counts line: {line_capped}"
    );
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn direct_dispatch_queues_whole_only_when_direct_whole_enabled() {
    unsafe {
        // 1. With UCL_SPLIT_PREFER_WHOLE=1 and UCL_SPLIT_DIRECT_WHOLE=0:
        //    direct dispatch must NOT queue whole onto the background worker.
        {
            let _pw = TestPreferWholeGuard::enable();
            let _dw = TestDirectWholeGuard::disable();
            let fx = FakeChainFixture::new(FakeWholeState::Pending, D3D12_COMMAND_LIST_TYPE_BUNDLE, 0);
            let key = fx.first_key();
            let chain = CHAINS.lock().unwrap().get(&key).cloned().unwrap();
            chain.whole_sent.store(false, Ordering::SeqCst);
            let list_raw = fx.list_raw();
            let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
            let _ = dispatch(list, list_raw as usize, key, 0, [1, 1, 1]);
            assert!(
                !chain.whole_sent.load(Ordering::Acquire),
                "direct dispatch must not queue whole when UCL_SPLIT_DIRECT_WHOLE=0"
            );
        }

        // 2. With UCL_SPLIT_DIRECT_WHOLE=1:
        //    direct dispatch queues background whole compilation (sets whole_sent=true).
        {
            let _pw = TestPreferWholeGuard::enable();
            let _dw = TestDirectWholeGuard::enable();
            let fx = FakeChainFixture::new(FakeWholeState::Pending, D3D12_COMMAND_LIST_TYPE_BUNDLE, 0);
            let key = fx.first_key();
            let chain = CHAINS.lock().unwrap().get(&key).cloned().unwrap();
            chain.whole_sent.store(false, Ordering::SeqCst);
            let list_raw = fx.list_raw();
            let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
            let _ = dispatch(list, list_raw as usize, key, 0, [1, 1, 1]);
            assert!(
                chain.whole_sent.load(Ordering::Acquire),
                "direct dispatch must queue whole when UCL_SPLIT_DIRECT_WHOLE=1"
            );
            // Wait until the background whole worker drops its `ChainRef` before `fx` drops its
            // fake COM structs.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while Arc::strong_count(&chain) > 2 && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(Arc::strong_count(&chain), 2, "background whole worker must finish and drop ChainRef");
        }
    }
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn settled_whole_frees_dxil_and_retires_tail_safely_with_arc_retention() {
    unsafe {
        let allocator = 0x7E57_DC99usize;
        let fx = FakeChainFixture::new(
            FakeWholeState::Ready,
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            allocator,
        );
        let key = fx.first_key();
        let whole_key = fx.whole_key();
        let chain = CHAINS.lock().unwrap().get(&key).cloned().unwrap();
        {
            let mut code = chain.whole_code.lock().unwrap();
            *code = vec![0xAAu8; 2 << 20];
        }

        // 1. With UCL_SPLIT_RELEASE_PIECES=0: nothing freed or retired.
        {
            let _pw = TestPreferWholeGuard::enable();
            let _rp = TestReleasePiecesGuard::disable();
            chain.maybe_release_after_whole_settled();
            assert!(chain.tail.lock().unwrap().is_some(), "tail must stay when UCL_SPLIT_RELEASE_PIECES=0");
            assert_eq!(chain.whole_code.lock().unwrap().len(), 2 << 20);
        }

        // 2. With UCL_SPLIT_RELEASE_PIECES=1 and UCL_SPLIT_PREFER_WHOLE=0:
        //    whole_code is freed, but tail MUST stay (indirect dispatches still need pieces).
        let freed_before = WHOLE_CODE_FREED_BYTES.load(Ordering::Relaxed);
        let rel_before = PIECES_RELEASED.load(Ordering::Relaxed);
        {
            let _pw = TestPreferWholeGuard::disable();
            let _rp = TestReleasePiecesGuard::enable();
            chain.maybe_release_after_whole_settled();
            assert!(chain.tail.lock().unwrap().is_some(), "tail must NOT retire when UCL_SPLIT_PREFER_WHOLE=0");
            assert_eq!(chain.whole_code.lock().unwrap().capacity(), 0, "whole_code must be freed once whole settles");
            assert!(WHOLE_CODE_FREED_BYTES.load(Ordering::Relaxed) >= freed_before + (2 << 20));
            assert_eq!(PIECES_RELEASED.load(Ordering::Relaxed), rel_before);
        }

        // 3. Simulate an in-flight command list holding a clone of `tail` via Arc before retiring `chain.tail`
        //    under UCL_SPLIT_PREFER_WHOLE=1 + UCL_SPLIT_RELEASE_PIECES=1.
        let in_flight_tail = chain.tail.lock().unwrap().clone().expect("tail still present");
        let weak_tail = Arc::downgrade(&in_flight_tail);
        {
            let _pw = TestPreferWholeGuard::enable();
            let _rp = TestReleasePiecesGuard::enable();
            chain.maybe_release_after_whole_settled();
            assert!(chain.tail.lock().unwrap().is_none(), "tail must retire from Chain when prefer_whole + release_pieces are on");
            assert_eq!(PIECES_RELEASED.load(Ordering::Relaxed), rel_before + 1);
            assert!(weak_tail.upgrade().is_some(), "in-flight Arc must keep tail alive until command list completes");
        }
        drop(in_flight_tail);
        assert!(weak_tail.upgrade().is_none(), "tail must drop once last in-flight Arc releases");

        // 4. Subsequent direct and indirect dispatches with retired `tail` cleanly take the `whole` fast-path.
        let list_raw = fx.list_raw();
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let dw_before = DIRECT_WHOLE.load(Ordering::Relaxed);
        let iw_before = INDIRECT_WHOLE.load(Ordering::Relaxed);
        {
            let _pw = TestPreferWholeGuard::enable();
            dispatch(list, list_raw as usize, key, allocator, [2, 3, 1]).unwrap();
            let ind = execute_indirect_with(list, list_raw as usize, key, allocator, 0x1000, || {}, |_| {
                panic!("retired-tail indirect dispatch must take whole fast-path");
            });
            assert_eq!(ind, Ok(Indirect::Whole));
        }
        assert_eq!(DIRECT_WHOLE.load(Ordering::Relaxed), dw_before + 1);
        assert_eq!(INDIRECT_WHOLE.load(Ordering::Relaxed), iw_before + 1);
        assert_eq!(*fx.list.set_pso_calls.lock().unwrap(), vec![whole_key]);
        assert_eq!(*fx.list.dispatches.lock().unwrap(), vec![[2, 3, 1]]);
    }
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn tiny_direct_scratch_reuse_trap_and_scaled_round_cap_policy() {
    let group = 209 << 10;

    // 1. Tiny direct-dispatch scratch (< LEAST = 2 MiB) on the same list must NOT trap a later
    //    indirect dispatch (want = 64 MiB >= LEAST) when room == 0; it must upgrade to LEAST.
    assert_eq!(
        scratch_plan(64 * MB, group, 64 * MB, Some(628 << 10), 64 * MB, 64 * MB),
        ScratchPlan { bytes: LEAST, make: true, shrunk: true }
    );
    // Once upgraded to >= LEAST, subsequent indirect dispatches reuse it without extra churn.
    assert_eq!(
        scratch_plan(64 * MB, group, 64 * MB, Some(LEAST), 64 * MB, 64 * MB),
        ScratchPlan { bytes: LEAST, make: false, shrunk: true }
    );
    // Small direct dispatches (want < LEAST) still reuse an existing >= group buffer when room == 0.
    assert_eq!(
        scratch_plan(800 << 10, group, 64 * MB, Some(400 << 10), 64 * MB, 64 * MB),
        ScratchPlan { bytes: 400 << 10, make: false, shrunk: true }
    );

    // 2. Scaled round-cap policy:
    //    - Ready whole never triggers wait/cap.
    assert_eq!(
        plan_scaled_indirect_rounds(16, 16, true, true, true),
        ScaledIndirectAction::RunPieces(16)
    );
    //    - Moderate scaling <= MAX_SAFE_SCALED_INDIRECT_ROUNDS runs directly when not under hard VRAM pressure.
    assert_eq!(
        plan_scaled_indirect_rounds(MAX_SAFE_SCALED_INDIRECT_ROUNDS, 16, false, false, true),
        ScaledIndirectAction::RunPieces(MAX_SAFE_SCALED_INDIRECT_ROUNDS)
    );
    //    - Runaway 528..1024 scaling prefers bounded whole wait when eligible, capped at 64 fallback.
    assert_eq!(
        plan_scaled_indirect_rounds(528, 16, false, false, true),
        ScaledIndirectAction::WaitWholeOrCap { fallback_rounds: MAX_SAFE_SCALED_INDIRECT_ROUNDS }
    );
    assert_eq!(
        plan_scaled_indirect_rounds(1024, 16, false, false, false),
        ScaledIndirectAction::RunPieces(MAX_SAFE_SCALED_INDIRECT_ROUNDS)
    );
    //    - Under hard VRAM pressure, any scaling above base_rounds triggers bounded wait / base_rounds cap.
    assert_eq!(
        plan_scaled_indirect_rounds(32, 16, false, true, true),
        ScaledIndirectAction::WaitWholeOrCap { fallback_rounds: 16 }
    );
    assert_eq!(
        plan_scaled_indirect_rounds(32, 16, false, true, false),
        ScaledIndirectAction::RunPieces(16)
    );

    // 3. WholeBuild bounded wait + per-chain cooldown:
    //    - Unqueued build returns immediately without blocking.
    let unqueued: WholeBuild<u32> = WholeBuild::new();
    let t0 = std::time::Instant::now();
    assert_eq!(unqueued.wait_ready(std::time::Duration::from_millis(200)), None);
    assert!(t0.elapsed() < std::time::Duration::from_millis(100));

    //    - Queued build woken promptly when worker publishes Ok(42).
    let finishing = Arc::new(WholeBuild::<u32>::new());
    finishing.set_queued(true);
    let finisher = Arc::clone(&finishing);
    let handle = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(10));
        let _ = finisher.get_or_build(std::time::Instant::now(), || Ok(42));
        finisher.set_queued(false);
    });
    assert_eq!(
        finishing.wait_ready(std::time::Duration::from_secs(2)),
        Some(Ok(42))
    );
    handle.join().unwrap();

    //    - Queued build whose worker releases ownership (e.g. transient OOM / panic) wakes early with None.
    let released = Arc::new(WholeBuild::<u32>::new());
    released.set_queued(true);
    let releaser = Arc::clone(&released);
    let handle2 = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(10));
        releaser.set_queued(false);
    });
    let t1 = std::time::Instant::now();
    assert_eq!(released.wait_ready(std::time::Duration::from_secs(2)), None);
    assert!(t1.elapsed() < std::time::Duration::from_secs(1));
    handle2.join().unwrap();

    //    - Slow queued cold compile strictly respects the short timeout (never blocks indefinitely).
    let slow: WholeBuild<u32> = WholeBuild::new();
    slow.set_queued(true);
    let t2 = std::time::Instant::now();
    assert_eq!(slow.wait_ready(std::time::Duration::from_millis(20)), None);
    assert!(t2.elapsed() < std::time::Duration::from_millis(500));

    //    - Per-chain wait cooldown allows first attempt, blocks repeats inside cooldown, then re-opens.
    let gated: WholeBuild<u32> = WholeBuild::new();
    assert!(gated.claim_wait_budget(100, WHOLE_WAIT_RETRY_COOLDOWN_MS));
    assert!(!gated.claim_wait_budget(100, WHOLE_WAIT_RETRY_COOLDOWN_MS));
    assert!(!gated.claim_wait_budget(100 + WHOLE_WAIT_RETRY_COOLDOWN_MS - 1, WHOLE_WAIT_RETRY_COOLDOWN_MS));
    assert!(gated.claim_wait_budget(100 + WHOLE_WAIT_RETRY_COOLDOWN_MS, WHOLE_WAIT_RETRY_COOLDOWN_MS));
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn scratch_total_scales_for_wine_tight_ram_and_env_override() {
    const GIB: u64 = 1 << 30;
    // Explicit env override wins everywhere (clamped at 4096 MiB).
    assert_eq!(resolve_scratch_total_bytes(Some("256"), true, Some(16 * GIB)), 256 << 20);
    assert_eq!(resolve_scratch_total_bytes(Some(" 64 "), false, Some(32 * GIB)), 64 << 20);
    assert_eq!(resolve_scratch_total_bytes(Some("9999"), false, Some(32 * GIB)), 4096 << 20);
    // Invalid / zero env values fall back to host defaults.
    assert_eq!(resolve_scratch_total_bytes(Some("0"), true, Some(32 * GIB)), 128 << 20);
    assert_eq!(resolve_scratch_total_bytes(Some("bad"), false, Some(16 * GIB)), 192 << 20);
    assert_eq!(resolve_scratch_total_bytes(Some("bad"), false, Some(32 * GIB)), 384 << 20);
    // Host-aware defaults.
    assert_eq!(resolve_scratch_total_bytes(None, true, Some(32 * GIB)), 128 << 20);
    assert_eq!(resolve_scratch_total_bytes(None, false, Some(16 * GIB)), 192 << 20);
    assert_eq!(resolve_scratch_total_bytes(None, false, Some(17 * GIB)), 192 << 20);
    assert_eq!(resolve_scratch_total_bytes(None, false, Some(17 * GIB + 1)), 384 << 20);
    assert_eq!(resolve_scratch_total_bytes(None, false, None), 384 << 20);
    assert_eq!(resolve_scratch_total_bytes(None, false, Some(0)), 384 << 20);
}

#[cfg(feature = "t-d3d12x-real")]
#[test]
fn scratch_pool_pressure_responds_to_host_ram_and_dmem_governor() {
    use crate::hle::d3d12x::governor::Level;
    assert!(!scratch_pool::scratch_pool_pressured(false, false, Level::Green));
    assert!(scratch_pool::scratch_pool_pressured(true, false, Level::Green));
    assert!(scratch_pool::scratch_pool_pressured(false, true, Level::Green));
    assert!(scratch_pool::scratch_pool_pressured(false, false, Level::Soft));
    assert!(scratch_pool::scratch_pool_pressured(false, false, Level::Hard));
    assert!(scratch_pool::scratch_pool_pressured(false, false, Level::Critical));
}

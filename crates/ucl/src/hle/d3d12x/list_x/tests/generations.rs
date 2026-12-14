use super::*;

#[repr(C)]
struct ReentrantGenerationPso {
    vtable: *const usize,
    refs: AtomicUsize,
    release_outside_lists: *const AtomicBool,
}

unsafe extern "system" fn generation_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut ReentrantGenerationPso)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
}

unsafe extern "system" fn generation_release(this: *mut c_void) -> u32 {
    let n = (*(this as *mut ReentrantGenerationPso)).refs.fetch_sub(1, Ordering::Relaxed) - 1;
    let probe = (*(this as *mut ReentrantGenerationPso)).release_outside_lists;
    if n == 0 && !probe.is_null() {
        (*probe).store(lists_free_to_this_thread(), Ordering::Release);
    }
    n as u32
}

/// Whether this thread could take LISTS now. Another test may hold it for a moment, so keep
/// trying for up to 2 s; held by this thread (the release ran under it), it never comes free.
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

fn test_generation(
    standin: usize,
) -> (super::super::super::pso_async::NativeGeneration, &'static ReentrantGenerationPso) {
    let vtable = Box::leak(Box::new([0usize, generation_add_ref as usize, generation_release as usize]));
    let native = Box::leak(Box::new(ReentrantGenerationPso {
        vtable: vtable.as_ptr(), refs: AtomicUsize::new(1), release_outside_lists: std::ptr::null(),
    }));
    let raw = native as *mut ReentrantGenerationPso as usize;
    super::super::super::pso_async::submit_lazy(standin, false, Box::new(move || raw), 0);
    assert_eq!(super::super::super::pso_async::resolve_wait(standin), raw);
    let resolution = super::super::super::pso_async::begin_pipeline_resolution(standin).unwrap();
    let super::super::super::pso_async::PipelineChoice::Available { generation, .. } = resolution.resolve_for_emission()
        else { panic!("completed one-shot generation unavailable") };
    (generation, native)
}

#[test]
fn bundle_generations_propagate_and_final_release_runs_outside_lists() {
    let release_outside_lists = Box::leak(Box::new(AtomicBool::new(false)));
    let standin = 0x7E57_B017usize;
    let bundle = 0x7E57_B018usize;
    let parent = 0x7E57_B019usize;
    let vtable = Box::leak(Box::new([0usize, generation_add_ref as usize, generation_release as usize]));
    let native = Box::leak(Box::new(ReentrantGenerationPso {
        vtable: vtable.as_ptr(), refs: AtomicUsize::new(1), release_outside_lists,
    }));
    let raw = native as *mut ReentrantGenerationPso as usize;
    super::super::super::pso_async::submit_lazy(standin, false, Box::new(move || raw), 0);
    assert_eq!(super::super::super::pso_async::resolve_wait(standin), raw);
    let resolution = super::super::super::pso_async::begin_pipeline_resolution(standin).unwrap();
    let super::super::super::pso_async::PipelineChoice::Available { generation, .. } = resolution.resolve_for_emission()
        else { panic!("completed one-shot generation unavailable") };
    record_native_generation(bundle, Some(generation.clone()));
    record_native_generation(bundle, Some(generation));
    LISTS.with_if_present(bundle, |state| {
        assert_eq!((state.native_generations.len(), state.native_generation_identities.len()), (1, 1));
    }).unwrap();
    drop(resolution);

    on_execute_bundle(parent, bundle);
    on_execute_bundle(parent, bundle);
    assert_eq!(native_generation_count_for_test(parent), 1, "bundle generation did not reach its parent");
    let raw_owner = super::super::super::pso_async::released(standin);
    assert_eq!(raw_owner, raw);
    super::super::super::pso_async::release(raw_owner);
    clear_segment_state(bundle);
    assert!(!release_outside_lists.load(Ordering::Acquire), "bundle clear released the parent's generation");
    clear_segment_state(parent);
    assert!(release_outside_lists.load(Ordering::Acquire), "final COM Release ran under LISTS");
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn title_submission_without_protected_state_uses_the_ordinary_fast_path() {
    let prepared = AtomicBool::new(false);
    let executed = AtomicBool::new(false);
    let mut gate = super::super::super::alloc_pool::SubmissionGate::default();
    assert!(unsafe {
        submit_title_chunk(
            &mut gate,
            std::ptr::null_mut(),
            &[],
            false,
            false,
            std::iter::empty::<&super::super::super::pso_async::NativeGeneration>(),
            false,
            std::iter::empty::<&ID3D12Resource>(),
            || prepared.store(true, Ordering::Release),
            |_| executed.store(true, Ordering::Release),
        )
    });
    assert!(prepared.load(Ordering::Acquire));
    assert!(executed.load(Ordering::Acquire));
    assert!(!gate.failed());
}

#[test]
fn receipted_title_submission_retires_the_exact_generation_on_completion() {
    let standin = 0x7E57_B027usize;
    let vtable = Box::leak(Box::new([0usize, generation_add_ref as usize, generation_release as usize]));
    let native = Box::leak(Box::new(ReentrantGenerationPso {
        vtable: vtable.as_ptr(), refs: AtomicUsize::new(1), release_outside_lists: std::ptr::null(),
    }));
    let raw = native as *mut ReentrantGenerationPso as usize;
    super::super::super::pso_async::submit_lazy(standin, false, Box::new(move || raw), 0);
    assert_eq!(super::super::super::pso_async::resolve_wait(standin), raw);
    let resolution = super::super::super::pso_async::begin_pipeline_resolution(standin).unwrap();
    let super::super::super::pso_async::PipelineChoice::Available { generation, .. } = resolution.resolve_for_emission()
        else { panic!("completed one-shot generation unavailable") };
    let (receipt, completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 1);
    assert!(finish_title_submission(
        super::super::super::alloc_pool::ReceiptedSubmission::Executed(receipt),
        None,
        false,
        true,
        std::iter::once(&generation),
        false,
        std::iter::empty::<&ID3D12Resource>(),
    ));
    drop(generation);
    drop(resolution);
    let raw_owner = super::super::super::pso_async::released(standin);
    super::super::super::pso_async::release(raw_owner);
    assert_eq!(native.refs.load(Ordering::Relaxed), 1, "in-flight receipt released its generation");

    completed.store(1, Ordering::Release);
    super::super::super::pso_async::sweep_native_generations_for_test();
    assert_eq!(native.refs.load(Ordering::Relaxed), 0, "completed receipt retained its generation");
}

#[test]
fn generation_capture_deduplicates_and_survives_recording_reset() {
    let (first, first_native) = test_generation(0x7E57_B037);
    let (second, second_native) = test_generation(0x7E57_B038);
    let mut state = ListState::default();
    assert!(state.pin_native_generation(first.clone()).is_none());
    assert!(state.pin_native_generation(first.clone()).is_some(), "last-generation fast path missed");
    assert!(state.pin_native_generation(second.clone()).is_none());
    assert!(state.pin_native_generation(first.clone()).is_some(), "identity index missed A/B/A duplicate");
    assert_eq!((state.native_generations.len(), state.native_generation_identities.len()), (2, 2));

    let submitted = state.take_native_generations();
    assert!(state.native_generations.is_empty());
    assert!(state.native_generation_identities.is_empty());
    assert!(state.pin_native_generation(first.clone()).is_none(), "new recording did not accept prior identity");
    assert_eq!((submitted.len(), state.native_generations.len()), (2, 1));

    let retry = 0x7E57_B039;
    LISTS.replace(retry, ListState::default());
    restore_kickoff_native_generations(retry, vec![first.clone(), second.clone(), first.clone()]);
    LISTS.with_if_present(retry, |restored| {
        assert_eq!((restored.native_generations.len(), restored.native_generation_identities.len()), (2, 2));
    }).unwrap();
    clear_segment_state(retry);
    LISTS.remove(retry);

    drop(state);
    drop(submitted);
    drop(first);
    drop(second);
    super::super::super::pso_async::release(super::super::super::pso_async::released(0x7E57_B037));
    super::super::super::pso_async::release(super::super::super::pso_async::released(0x7E57_B038));
    assert_eq!((first_native.refs.load(Ordering::Relaxed), second_native.refs.load(Ordering::Relaxed)), (0, 0));
}

#[test]
fn creation_keeps_logical_allocator_separate_from_recording_backing() {
    let list = 0x7e57_a101usize as *mut c_void;
    let (logical, backing) = (0x7e57_a110usize, 0x7e57_a120usize);
    unsafe { on_create_with_backing(list, logical, backing, 0, D3D12_COMMAND_LIST_TYPE_DIRECT) };

    let tracked = LISTS.with_if_present(list as usize, |s| s.allocator).unwrap();
    assert_eq!(tracked, logical);
    assert_eq!(super::super::super::alloc_pool::recording_backing_for_test(list as usize), Some(backing));

    on_allocator_release(logical);
    assert_eq!(LISTS.with_if_present(list as usize, |s| s.allocator).unwrap(), 0);
    assert_eq!(super::super::super::alloc_pool::recording_backing_for_test(list as usize), Some(backing));

    LISTS.remove(list as usize);
    super::super::super::alloc_pool::forget_list(list as usize);
}

#[test]
fn mirror_snapshot_keeps_order_and_refreshes_only_on_miss() {
    let first = (100, 100, 1_000);
    let second = (150, 100, 2_000);
    let mut cache = (0, Vec::new());
    assert_eq!(cached_mirror(&mut cache, 1, 220, 10, || vec![first, second]), Some(2_070));
    // The complete ordered snapshot was retained, not just the range found above: where the
    // ranges overlap, lookup still chooses the first global entry without refreshing.
    assert_eq!(cached_mirror(&mut cache, 1, 160, 10, || panic!("positive hit locked")), Some(1_060));
    assert_eq!(cached_mirror(&mut cache, 1, 400, 10, || panic!("unchanged miss locked")), None);

    let third = (500, 50, 3_000);
    assert_eq!(cached_mirror(&mut cache, 2, 510, 10, || vec![first, second, third]), Some(3_010));
    assert_eq!(mirror_in(&cache.1, 550, 1), None, "ranges are half-open");
}

#[test]
fn record_native_generation_skips_lists_lock_when_gen_matches_and_resets_on_take() {
    let (gen_a, native_a) = test_generation(0x7E57_C301);
    let (gen_b, native_b) = test_generation(0x7E57_C302);
    let list = 0x7E57_C30Ausize;
    LISTS.replace(list, ListState::default());

    record_native_generation(list, Some(gen_a.clone()));
    let entry = LISTS.entry_if_present(list).expect("list entry");
    assert_eq!(entry.last_recorded_gen.load(Ordering::Acquire), gen_a.identity());

    // Consecutive calls with the same generation must skip both shard and entry.state locks.
    {
        let _shard = LISTS.shards[list_shard_index(list)].lock().unwrap();
        let _state = entry.state.lock().unwrap();
        record_native_generation(list, Some(gen_a.clone()));
    }
    // Cross-thread lookup (cold TLS) must also skip entry.state lock when gen_id matches.
    {
        let _state = entry.state.lock().unwrap();
        let gen_worker = gen_a.clone();
        std::thread::spawn(move || record_native_generation(list, Some(gen_worker)))
            .join()
            .unwrap();
    }

    // Switching A -> B -> A -> A updates last_recorded_gen without duplicating pins.
    record_native_generation(list, Some(gen_b.clone()));
    assert_eq!(entry.last_recorded_gen.load(Ordering::Acquire), gen_b.identity());
    record_native_generation(list, Some(gen_a.clone()));
    assert_eq!(entry.last_recorded_gen.load(Ordering::Acquire), gen_a.identity());
    assert_eq!(native_generation_count_for_test(list), 2);
    {
        let _shard = LISTS.shards[list_shard_index(list)].lock().unwrap();
        let _state = entry.state.lock().unwrap();
        record_native_generation(list, Some(gen_a.clone()));
    }

    // Resetting/taking native generations clears last_recorded_gen back to 0 so the next
    // recording segment re-pins cleanly.
    let taken = LISTS.with_if_present(list, |s| s.take_native_generations()).unwrap();
    assert_eq!(entry.last_recorded_gen.load(Ordering::Acquire), 0);
    drop(taken);

    record_native_generation(list, Some(gen_a.clone()));
    assert_eq!(native_generation_count_for_test(list), 1);
    assert_eq!(entry.last_recorded_gen.load(Ordering::Acquire), gen_a.identity());

    clear_segment_state(list);
    LISTS.remove(list);
    drop(gen_a);
    drop(gen_b);
    super::super::super::pso_async::release(super::super::super::pso_async::released(0x7E57_C301));
    super::super::super::pso_async::release(super::super::super::pso_async::released(0x7E57_C302));
    assert_eq!((native_a.refs.load(Ordering::Relaxed), native_b.refs.load(Ordering::Relaxed)), (0, 0));
}

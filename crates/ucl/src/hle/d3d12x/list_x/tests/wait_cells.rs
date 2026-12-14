use super::*;

/// A wait that times out with no proven producer stops the title unless
/// `UCL_WAIT_TIMEOUT_CONTINUE` is exactly 1.
#[test]
fn an_unresolved_wait_stops_the_title_unless_told_to_continue() {
    assert!(!wait_timeout_continues_from(None), "default: the title stops");
    assert!(!wait_timeout_continues_from(Some("0")));
    assert!(!wait_timeout_continues_from(Some("yes")));
    assert!(wait_timeout_continues_from(Some("1")));
    assert!(wait_timeout_continues_from(Some(" 1 ")));
}

/// `UCL_WAIT_TIMEOUT_CONTINUE=1`: a GPU wait the watchdog releases counts as signalled on the
/// CPU at its value; GPU signals at or below it no longer stand, later ones do.
#[test]
fn a_wait_released_on_the_cpu_marks_its_cell_signalled_there() {
    let mut cell = SyncCell {
        cpu_signaled_max: 3,
        submitted_signals: vec![
            SubmittedSignal { val: 5, queue: 0xA, seq: 1 },
            SubmittedSignal { val: 9, queue: 0xA, seq: 2 },
        ],
        ..Default::default()
    };
    assert!(release_expired_on_cpu(&mut cell, 7).is_none(), "no fence: nothing to signal");
    assert_eq!(cell.cpu_signaled_max, 7);
    assert_eq!(cell.submitted_signals.iter().map(|s| s.val).collect::<Vec<_>>(), vec![9]);
    release_expired_on_cpu(&mut cell, 2);
    assert_eq!(cell.cpu_signaled_max, 7, "a lower release does not take it back");
}

/// A recorded `Wait64` cell whose page the title decommitted, or made inaccessible, is listed
/// as unreadable by the sync-state dump, which does not fault on it.
#[test]
fn the_cells_behind_summary_reads_a_decommitted_or_protected_cell_without_faulting() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
    unsafe {
        let mem = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert_ne!(mem, 0);
        let (decommitted, protected) = (mem as u64, (mem + 0x1000) as u64);
        *(decommitted as *mut u64) = 7;
        *(protected as *mut u64) = 7;
        {
            let mut g = SYNC_GRAPH.lock().unwrap();
            let gr = g.get_or_insert_with(Default::default);
            for va in [decommitted, protected] {
                gr.cells.insert(va, SyncCell { recorded_max: 9, ..Default::default() });
            }
        }
        assert_ne!(VirtualFree(mem as *mut c_void, 0x1000, MEM_DECOMMIT), 0);
        let mut old = 0;
        assert_ne!(VirtualProtect((mem + 0x1000) as *const c_void, 0x1000, PAGE_NOACCESS, &mut old), 0);
        // (other tests take the graph too: the summary only tries the lock)
        let mut s = cells_behind_summary();
        for _ in 0..200 {
            if !s.contains("(sync graph locked)") {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            s = cells_behind_summary();
        }
        if let Some(gr) = SYNC_GRAPH.lock().unwrap().as_mut() {
            gr.cells.remove(&decommitted);
            gr.cells.remove(&protected);
        }
        VirtualFree(mem as *mut c_void, 0, MEM_RELEASE);
        assert!(s.contains(&format!("{decommitted:#x}: mem unreadable done 0x0")), "{s}");
        assert!(s.contains(&format!("{protected:#x}: mem unreadable done 0x0")), "{s}");
    }
}

/// A cell recorded and never submitted names the list that recorded it, and what came to that
/// recording: here a Reset (which ends it: the Release after comes to none), and no execute.
/// A recording on the list after a Reset, or on a list made at its address after a Release,
/// is another one: its execute does not come to the cell.
#[test]
fn the_cells_behind_summary_names_the_recording_list_and_what_came_to_it() {
    enable_sync_state_tracing();
    let cell = Box::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let va = &cell[0] as *const AtomicU64 as u64;
    let other = &cell[1] as *const AtomicU64 as u64;
    // (an address no real list has: the box's own)
    let token = Box::new(0u64);
    let list = &*token as *const u64 as usize;
    let summary = || {
        // (other tests take the graph too: the summary only tries the lock)
        for _ in 0..200 {
            let s = cells_behind_summary();
            if !s.contains("(sync graph locked)") {
                return s;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("the sync graph stayed locked");
    };
    let entry_of = |va: u64, s: &str| s.split("; ").find(|p| p.starts_with(&format!("{va:#x}:"))).map(str::to_string).unwrap_or_else(|| panic!("{s}"));
    let entry = |s: &str| entry_of(va, s);

    note_write64_recorded(list as *mut c_void, va, 0x619);
    let s = entry(&summary());
    assert!(s.contains(&format!("rec 0x619 by {list:#x} ")), "{s}");
    assert!(s.contains("(executed no, reset no, released no)"), "{s}");
    trace_list(list, ListEvent::Reset);
    on_release(list);
    let s = entry(&summary());
    assert!(s.contains("(executed no, reset +"), "{s}");
    assert!(s.contains(", released no)"), "{s}");

    // a Reset, an unrelated recording on the list, and its execute
    note_write64_recorded(list as *mut c_void, va, 0x61a);
    trace_list(list, ListEvent::Reset);
    note_write64_recorded(list as *mut c_void, other, 1);
    let lists = [list as *mut c_void];
    let plan = submission_plan(&lists);
    unsafe { execute_submission_plan_on(std::ptr::null_mut(), &plan, |chunk| drop(chunk.submit_effects(std::ptr::null_mut()))) };
    let s = summary();
    assert!(entry(&s).contains("rec 0x61a by "), "{s}");
    assert!(entry(&s).contains("(executed no, reset +"), "{s}");
    assert!(entry_of(other, &s).contains("(executed +"), "{s}");

    // a new recording (after the Reset that ends the executed one), a Release, and a list at
    // the same address that records and is executed
    trace_list(list, ListEvent::Reset);
    note_write64_recorded(list as *mut c_void, va, 0x61b);
    on_release(list);
    note_write64_recorded(list as *mut c_void, other, 2);
    let plan = submission_plan(&lists);
    unsafe { execute_submission_plan_on(std::ptr::null_mut(), &plan, |chunk| drop(chunk.submit_effects(std::ptr::null_mut()))) };
    let s = summary();
    assert!(entry(&s).contains("rec 0x61b by "), "{s}");
    assert!(entry(&s).contains("(executed no, reset no, released +"), "{s}");
    assert!(entry_of(other, &s).contains("(executed +"), "{s}");

    // Planning snapshots the exact generation. A Reset and new recording before publication
    // must not redirect the old submission's Executed event to the new recording.
    trace_list(list, ListEvent::Reset);
    note_write64_recorded(list as *mut c_void, va, 0x61c);
    let captured = submission_plan(&lists);
    trace_list(list, ListEvent::Reset);
    note_write64_recorded(list as *mut c_void, other, 3);
    unsafe { execute_submission_plan_on(std::ptr::null_mut(), &captured, |chunk| drop(chunk.submit_effects(std::ptr::null_mut()))) };
    let s = summary();
    assert!(entry(&s).contains("rec 0x61c by "), "{s}");
    assert!(entry(&s).contains("(executed +") && entry(&s).contains(", reset +"), "{s}");
    assert!(entry_of(other, &s).contains("rec 0x3 by "), "{s}");
    assert!(entry_of(other, &s).contains("(executed no, reset no, released no)"), "{s}");

    if let Some(gr) = SYNC_GRAPH.lock().unwrap().as_mut() {
        gr.cells.remove(&va);
        gr.cells.remove(&other);
    }
    on_release(list);
}

#[test]
fn fill_patterns_repeat_the_value() {
    assert_eq!(pattern(&0x1122_3344u32.to_le_bytes())[..8], [0x44, 0x33, 0x22, 0x11, 0x44, 0x33, 0x22, 0x11]);
    assert_eq!(pattern(&[7u8; 16]), [7u8; 16]);
}

#[test]
fn wait_comparison_ops_cover_all_d3d12_funcs() {
    assert_eq!(compare_u64(0, 1, 1), None);
    assert_eq!(compare_u64(9, 1, 1), None);
    assert_eq!(compare_u64(1, 5, 5), Some(false)); // NEVER
    assert_eq!(compare_u64(2, 4, 5), Some(true));  // LESS
    assert_eq!(compare_u64(2, 5, 5), Some(false));
    assert_eq!(compare_u64(3, 5, 5), Some(true));  // EQUAL
    assert_eq!(compare_u64(3, 4, 5), Some(false));
    assert_eq!(compare_u64(4, 5, 5), Some(true));  // LESS_EQUAL
    assert_eq!(compare_u64(4, 6, 5), Some(false));
    assert_eq!(compare_u64(5, 6, 5), Some(true));  // GREATER
    assert_eq!(compare_u64(5, 5, 5), Some(false));
    assert_eq!(compare_u64(6, 4, 5), Some(true));  // NOT_EQUAL
    assert_eq!(compare_u64(6, 5, 5), Some(false));
    assert_eq!(compare_u64(7, 5, 5), Some(true));  // GREATER_EQUAL
    assert_eq!(compare_u64(7, 4, 5), Some(false));
    assert_eq!(compare_u64(8, 0, 1), Some(true));  // ALWAYS
}

#[test]
fn pending_wait_32_and_64_bit_with_mask_and_cross_thread_signal() {
    let cell32 = Arc::new(AtomicU32::new(0xDEAD_0000));
    let w32 = PendingWait {
        va: Arc::as_ptr(&cell32) as u64,
        width: 4,
        comparison: D3D12_COMPARISON_FUNC_EQUAL.0 as u32,
        value: 0x0000_005A,
        mask: 0x0000_00FF,
        after_write64: false,
    };
    unsafe {
        assert!(!w32.is_satisfied());
        let writer = cell32.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            writer.store(0xBEEF_005A, Ordering::Release);
        });
        assert!(w32.wait_until_satisfied(Duration::from_secs(1)));
        t.join().unwrap();
    }

    let cell64 = Arc::new(AtomicU64::new(0x0000_0001_0000_0000));
    let w64 = PendingWait {
        va: Arc::as_ptr(&cell64) as u64,
        width: 8,
        comparison: D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32,
        value: 0x0000_0002_0000_0000,
        mask: u64::MAX,
        after_write64: false,
    };
    unsafe {
        assert!(!w64.is_satisfied());
        // bounded timeout returns false without hanging
        assert!(!w64.wait_until_satisfied(Duration::from_millis(5)));
        cell64.store(0x0000_0002_0000_0001, Ordering::Release);
        assert!(w64.is_satisfied());
    }
}

#[test]
fn committed_uma_wait_uses_coherent_atomic_observation() {
    let uma = crate::gpu::uma::Uma::for_runtime(16 << 20).expect("runtime UMA");
    let va = uma.alloc(0x1000, 8).expect("coherent wait cell") as usize;
    unsafe {
        (*(va as *const AtomicU64)).store(0x1234_5678_9abc_def0, Ordering::Release);
        let wait = PendingWait {
            va: va as u64,
            width: 8,
            comparison: D3D12_COMPARISON_FUNC_EQUAL.0 as u32,
            value: 0,
            mask: u64::MAX,
            after_write64: false,
        };
        assert_eq!(wait.read_value_with_uma(Some(&uma)), Some(0x1234_5678_9abc_def0));
    }
    assert!(uma.free(va));
}

#[test]
fn wait_needs_sparse_settle_respects_shadowed_and_unshadowed_uma() {
    let uma = crate::gpu::uma::Uma::for_runtime(16 << 20).expect("runtime UMA");
    let va = uma.alloc(0x1000, 8).expect("coherent wait cell") as usize;

    // Unshadowed committed UMA is directly coherent with GPU writes (no sparse readback needed).
    assert!(!uma.shadowed());
    assert!(!wait_needs_sparse_settle(va as u64, 4, Some(&uma)));
    assert!(!wait_needs_sparse_settle(va as u64, 8, Some(&uma)));

    // Missing UMA or non-UMA addresses conservatively settle readbacks.
    assert!(wait_needs_sparse_settle(va as u64, 8, None));
    assert!(wait_needs_sparse_settle(0x1234_0000, 8, Some(&uma)));

    // On shadowed UMA, committed windows are backed by GPU copies and require sparse readbacks.
    uma.set_shadowed();
    assert!(uma.shadowed());
    assert!(wait_needs_sparse_settle(va as u64, 4, Some(&uma)));
    assert!(wait_needs_sparse_settle(va as u64, 8, Some(&uma)));

    assert!(uma.free(va));
}

#[test]
fn an_unreadable_wait_cell_is_not_completion() {
    let wait = PendingWait {
        va: 0x10,
        width: 8,
        comparison: D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32,
        value: 1,
        mask: u64::MAX,
        after_write64: false,
    };
    unsafe {
        assert_eq!(wait.observe(), PendingWaitObservation::Unreadable);
        assert!(!wait.is_satisfied(), "an unmapped address is not proof of completion");
        assert!(!wait_all_on_with_timeout(
            std::ptr::null_mut(),
            &[wait],
            &[],
            Duration::ZERO,
        ), "an unreadable CPU fallback must fail closed");
    }
}

#[test]
fn a_decommitted_wait_cell_is_observed_without_faulting() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE,
        PAGE_READWRITE,
    };

    unsafe {
        let page = VirtualAlloc(
            std::ptr::null(),
            0x1000,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        );
        assert!(!page.is_null());
        let value = page.cast::<AtomicU64>();
        (*value).store(7, Ordering::Release);
        let wait = PendingWait {
            va: value as u64,
            width: 8,
            comparison: D3D12_COMPARISON_FUNC_EQUAL.0 as u32,
            value: 7,
            mask: u64::MAX,
            after_write64: false,
        };
        assert_eq!(wait.observe(), PendingWaitObservation::Satisfied);

        assert_ne!(VirtualFree(page, 0x1000, MEM_DECOMMIT), 0);
        assert_eq!(wait.observe(), PendingWaitObservation::Unreadable);
        assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
    }
}

#[test]
fn only_proven_gpu_resolution_or_a_satisfied_cpu_wait_allows_submission() {
    assert!(wait_is_resolved(GpuWaitOutcome::Handled, false));
    assert!(wait_is_resolved(GpuWaitOutcome::CycleSkip, false),
        "an exact graph-proven cycle break remains accepted");
    assert!(wait_is_resolved(GpuWaitOutcome::FallbackCpu, true),
        "a delayed producer that satisfies the CPU poll remains accepted");
    assert!(!wait_is_resolved(GpuWaitOutcome::FallbackCpu, false),
        "elapsed time alone must not make an unresolved dependency executable");

    let cell = AtomicU64::new(0);
    let missing = PendingWait {
        va: &cell as *const AtomicU64 as u64,
        width: 8,
        comparison: D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32,
        value: 1,
        mask: u64::MAX,
        after_write64: false,
    };
    assert!(!unsafe {
        wait_all_on_with_timeout(std::ptr::null_mut(), &[missing], &[], Duration::from_millis(1))
    });
}

/// `wait_all_on` says whether it waited on the CPU: not for waits that held already, yes for
/// one it had to wait for there (no queue: no GPU wait); the split's sparse update defaults to
/// CPU-only (`UCL_SPLIT_SPARSE=cpu`, with lock-free pending check) and stays overridable via `=all`.
#[test]
fn a_split_brings_the_sparse_windows_up_to_date_after_a_cpu_wait() {
    let cell = Arc::new(AtomicU64::new(7));
    let w = |value: u64| PendingWait {
        va: Arc::as_ptr(&cell) as u64,
        width: 8,
        comparison: D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32,
        value,
        mask: u64::MAX,
        after_write64: false,
    };
    unsafe {
        assert!(!wait_all_on(std::ptr::null_mut(), &[w(5), w(7)], &[]), "held already: no CPU wait");
        let writer = cell.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            writer.store(9, Ordering::Release);
        });
        assert!(wait_all_on(std::ptr::null_mut(), &[w(5), w(9)], &[]), "waited on the CPU");
        t.join().unwrap();
    }
    assert!(sparse_again_after_split(true, true));
    assert!(!sparse_again_after_split(false, true));
    assert!(sparse_again_after_split(false, false) && sparse_again_after_split(true, false), "as before with UCL_SPLIT_SPARSE=all");
    assert!(!should_remap_sparse_after_split(false, true, false));
    assert!(should_remap_sparse_after_split(false, true, true));
    assert!(should_remap_sparse_after_split(true, true, false));
    assert!(split_sparse_after_cpu_waits_only_for(None));
    assert!(split_sparse_after_cpu_waits_only_for(Some("")));
    assert!(split_sparse_after_cpu_waits_only_for(Some("cpu")));
    assert!(!split_sparse_after_cpu_waits_only_for(Some("all")));
    assert!(!split_sparse_after_cpu_waits_only_for(Some("ALL")));
    assert!(!split_sparse_after_cpu_waits_only_for(Some("0")));
}

#[test]
fn wait64_flags_do_not_mask_the_recorded_counter() {
    let mut token = 0usize;
    let list = (&mut token as *mut usize).cast::<c_void>();
    let cell = AtomicU64::new(0);
    let va = &cell as *const AtomicU64 as u64;
    for (current, wanted, flags) in [
        (2, 1, 0x231_0000_0001),
        (4, 2, 0x270_0000_0001),
        (5, 3, 1),
        (0x1_0000_0004, 0x1_0000_0002, 0xFFFF_FFFF_0000_0001),
    ] {
        cell.store(current, Ordering::Release);
        unsafe { wait64_x(list, va, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, wanted, flags, 0) };
        let waits = LISTS.with_if_present(list as usize, |s| s.pending_waits.clone()).unwrap();
        on_release(list as usize);
        assert_eq!(waits.len(), 1);
        let w = waits[0];
        assert_eq!((w.width, w.value, w.mask), (8, wanted, u64::MAX));
        unsafe {
            assert!(w.is_satisfied(), "{current:#x} >= {wanted:#x}; flags {flags:#x}");
            cell.store(wanted - 1, Ordering::Release);
            assert!(!w.is_satisfied(), "a genuinely earlier counter must still wait");
            cell.store(wanted, Ordering::Release);
            assert!(w.is_satisfied(), "equality satisfies GREATER_EQUAL");
        }
    }
}

#[test]
fn wait64_satisfied_counter_keeps_submission_together_and_wait32_keeps_its_mask() {
    let mut tokens = [0usize; 2];
    let lists = [tokens.as_mut_ptr().cast::<c_void>(), unsafe { tokens.as_mut_ptr().add(1).cast::<c_void>() }];
    let cell64 = AtomicU64::new(4);
    let cell32 = AtomicU32::new(0xDEAD_005A);
    unsafe {
        wait64_x(lists[1], &cell64 as *const AtomicU64 as u64, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, 2, 0x270_0000_0001, 0);
    }
    let mut batches = Vec::new();
    unsafe { execute_with_waits(&lists, |chunk| batches.push(chunk.to_vec())) };
    on_release(lists[1] as usize);
    assert_eq!(batches, vec![lists.to_vec()], "an already satisfied counter must not split the batch");

    unsafe {
        wait32_x(lists[0], &cell32 as *const AtomicU32 as u64, D3D12_COMPARISON_FUNC_EQUAL.0 as u32, 0x5A, 0xFF, 0);
    }
    let waits = LISTS.with_if_present(lists[0] as usize, |s| s.pending_waits.clone()).unwrap();
    on_release(lists[0] as usize);
    assert_eq!(waits.len(), 1);
    assert_eq!((waits[0].width, waits[0].mask), (4, 0xFF));
    assert!(unsafe { waits[0].is_satisfied() });
}

#[test]
fn written_ranges_detect_same_list_overlap() {
    let mut s = ListState::default();
    s.note_write(WriteProducer::InSegmentGpu, 0x1000, 8);
    assert!(s.has_prior_write(0x1000, 4));
    assert!(s.has_prior_write(0x1004, 4));
    assert!(s.has_prior_write(0x0FFC, 8));
    assert!(!s.has_prior_write(0x1008, 4));
    assert!(!s.has_prior_write(0x0FF8, 8));
}

#[test]
fn write_producer_ranges_keep_overlapping_kinds_separate() {
    let mut s = ListState::default();
    s.note_write(WriteProducer::InSegmentGpu, 0x1000, 0x10);
    s.note_write(WriteProducer::CpuAfterSegment, 0x1008, 0x10);

    assert!(s.written_ranges.overlaps(WriteProducer::InSegmentGpu, 0x1008, 8));
    assert!(!s.written_ranges.overlaps(WriteProducer::InSegmentGpu, 0x1010, 8));
    assert!(s.written_ranges.overlaps(WriteProducer::CpuAfterSegment, 0x1010, 8));
    assert!(!s.written_ranges.overlaps(WriteProducer::CpuAfterSegment, 0x1000, 8));
    assert!(s.has_prior_write(0x1008, 8));
    assert!(!s.has_prior_write(0x1010, 8), "deferred CPU writes do not change wait policy in this wave");
}

#[test]
fn wait_placement_distinguishes_cpu_gpu_and_write64_producers() {
    let mut s = ListState::default();
    assert_eq!(s.wait_placement(0x1000, 8), WaitPlacement::RecordHere);

    s.note_write(WriteProducer::CpuAfterSegment, 0x2000, 8);
    assert_eq!(s.wait_placement(0x1000, 8), WaitPlacement::RecordHere, "an unrelated CPU write does not split");
    assert_eq!(s.wait_placement(0x2000, 8), WaitPlacement::SplitAfterCpuWrite);

    s.note_write(WriteProducer::InSegmentGpu, 0x3000, 8);
    assert_eq!(s.wait_placement(0x3000, 8), WaitPlacement::OrderedInSegment);
    s.note_write(WriteProducer::CpuAfterSegment, 0x3004, 4);
    assert_eq!(s.wait_placement(0x3000, 8), WaitPlacement::SplitAfterCpuWrite, "CPU completion wins for mixed overlapping producers");

    s.write64_signals.push((0x4000, 1));
    assert_eq!(s.wait_placement(0x5000, 8), WaitPlacement::SplitAfterWrite64);
    assert_eq!(s.wait_placement(0x3000, 4), WaitPlacement::OrderedInSegment, "GPU overlap keeps the existing Write64 behavior");
}

#[test]
fn a_gpu_wait_does_not_expire_while_the_title_is_held_for_a_build() {
    let old = Instant::now() - gpu_wait_watchdog_timeout() * 2;
    let mut aw = ArmedGpuWait::new(1, 0, 0, 1, old, false);
    assert!(!wait_expired(&mut aw, true));
    assert!(!wait_expired(&mut aw, false), "its clock starts again when the hold ends");
    aw.armed_at = old;
    assert!(wait_expired(&mut aw, false));
}

#[test]
fn expired_waits_keep_their_own_signal_and_one_maximum_release_target() {
    let now = Instant::now();
    let timeout = Duration::from_secs(5);
    let old = now - timeout * 2;
    let mut cell = SyncCell {
        submitted_max: 12,
        submitted_signals: vec![
            SubmittedSignal { val: 11, queue: 3, seq: 17 },
            SubmittedSignal { val: 12, queue: 4, seq: 20 },
        ],
        armed_waits: vec![
            ArmedGpuWait::new(10, 1, 0, 7, old, false),
            ArmedGpuWait::new(12, 2, 0, 8, old, false),
            ArmedGpuWait::new(13, 1, 0, 9, now, false),
        ],
        ..Default::default()
    };
    let mut rows = Vec::new();
    let (release, _) = visit_expired_gpu_waits(&mut cell, false, now, timeout, timeout, timeout, 0,
        |w, s| rows.push((w.wait_seq, s.map(|s| (s.queue, s.seq)))));
    assert_eq!(rows, vec![(7, Some((3, 17))), (8, Some((4, 20)))]);
    assert_eq!(release.unwrap().val, 12);
    assert_eq!(cell.cpu_signaled_max, 0);
    assert_eq!(cell.submitted_signals.len(), 2);
    assert_eq!(cell.armed_waits.len(), 1);
    assert_eq!(cell.armed_waits[0].val, 13);
}

#[test]
fn an_elapsed_gpu_wait_does_not_synthesize_fence_completion() {
    let old = Instant::now() - gpu_wait_watchdog_timeout() * 2;
    let mut cell = SyncCell {
        cpu_signaled_max: 3,
        submitted_max: 9,
        armed_waits: vec![ArmedGpuWait::new(
            9,
            0x7000,
            D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
            2,
            old,
            false,
        )],
        submitted_signals: vec![SubmittedSignal { val: 9, queue: 0x7100, seq: 1 }],
        ..Default::default()
    };

    let expired = take_expired_gpu_wait(&mut cell, false).expect("the elapsed wait");
    assert_eq!(expired, ExpiredGpuWait {
        val: 9,
        waiting_queue: 0x7000,
        waiting_queue_ty: D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
    });
    assert!(cell.armed_waits.is_empty());
    assert_eq!(cell.cpu_signaled_max, 3, "watchdog expiry is not a CPU signal");
    assert_eq!(cell.submitted_signals.len(), 1, "the real producer remains authoritative");
    assert_eq!(cell.submitted_signals[0].val, 9);
}

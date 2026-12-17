#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn a_fault_in_an_earlier_recording_finds_that_recording() {
    // the list was Reset and recorded again while its first submission (2 markers) ran
    let recordings = vec![
        vec![Mark::Pipeline("cs old".to_string()), Mark::Pipeline("ms old".to_string())],
        vec![Mark::Pipeline("cs new".to_string())],
    ];
    let old_history = [46, 0, 6, 0, 6];
    assert!(matches!(recording_of(&recordings, &old_history).unwrap()[1], Mark::Pipeline(ref s) if s == "ms old"));
    let new_history = [46, 0, 6];
    assert!(matches!(recording_of(&recordings, &new_history).unwrap()[0], Mark::Pipeline(ref s) if s == "cs new"));
    // no recording with that many markers: the newest
    assert!(matches!(recording_of(&recordings, &[46, 0, 0, 0, 6]).unwrap()[0], Mark::Pipeline(ref s) if s == "cs new"));
}

#[test]
fn node_list_takes_the_pointer_or_the_name_ucl_gave() {
    assert_eq!(node_list(0x1000, Some("ucl list 0x2000")), 0x1000);
    assert_eq!(node_list(0, Some("ucl list 0x2c234208c30")), 0x2c2_3420_8c30);
    assert_eq!(node_list(0, Some("the title's list")), 0);
    assert_eq!(node_list(0, None), 0);
}

#[test]
fn markers_before_counts_only_markers_ahead_of_the_failing_op() {
    // BEGIN_COMMAND_LIST, SETPIPELINESTATE-like ops, markers, a dispatch
    let h = [46, 0, 6, 1, 0, 2, 6, 0, 6];
    assert_eq!(markers_before(&h, 0), 0);
    assert_eq!(markers_before(&h, 2), 1);
    assert_eq!(markers_before(&h, 6), 2);
    assert_eq!(markers_before(&h, 8), 3);
    assert_eq!(markers_before(&h, 100), 3);
}

#[test]
fn bound_at_skips_the_titles_markers() {
    let list = 0x1234_5670usize;
    let ei_note = Arc::new(EiNote { kind: "two-pass compute", serial: 4, ..Default::default() });
    {
        let mut g = MARKS.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        m.insert(
            list,
            vec![vec![
                Mark::Pipeline("cs a".into()),
                Mark::Title,
                Mark::Indirect(ei_note),
                Mark::Pipeline("ms b ps c".into()),
            ]],
        );
    }
    // ops: begin, our marker (cs a), dispatch, the title's marker, dispatch, EI note, ExecuteIndirect, our marker (ms b), dispatch
    let h = [46, 0, 6, 0, 6, 0, 5, 0, 6];
    assert_eq!(bound_at(list, &h, 2).as_deref(), Some("cs a"));
    // after the title's marker and after an indirect note the last pipeline label is still cs a
    assert_eq!(bound_at(list, &h, 4).as_deref(), Some("cs a"));
    assert_eq!(bound_at(list, &h, 6).as_deref(), Some("cs a"));
    assert_eq!(bound_at(list, &h, 8).as_deref(), Some("ms b ps c"));
    assert_eq!(bound_at(list, &h, 1), None);
    assert_eq!(bound_at(0xdead, &h, 8), None);
    assert_eq!(bound_after(list, &h, 2), vec!["ms b ps c".to_string()]);
    assert_eq!(bound_after(list, &h, 8), Vec::<String>::new());
    // from the first dispatch on: names, UCL's pipeline markers as [label], indirect notes as {ei}, title markers as "marker"
    assert_eq!(ops(list, &h, 2, 16), "Dispatch marker Dispatch {ei} ExecuteIndirect [ms b ps c] Dispatch");
    assert_eq!(ops(list, &h, 0, 3), "Begin [cs a] Dispatch");
    assert_eq!(ops(0xdead, &[46, 0, 42, 99], 0, 16), "Begin marker DispatchMesh op99");
    MARKS.lock().unwrap().as_mut().unwrap().remove(&list);
}

#[test]
fn an_indirect_note_belongs_to_the_next_execute_indirect() {
    let list = 0x1234_5680usize;
    let n1 = Arc::new(EiNote { kind: "two-pass compute", serial: 11, k: 0, ..Default::default() });
    let n2 = Arc::new(EiNote { kind: "two-pass mesh", serial: 11, k: 1, ..Default::default() });
    {
        let mut g = MARKS.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        m.insert(
            list,
            vec![vec![
                Mark::Pipeline("ms a".into()),
                Mark::Indirect(Arc::clone(&n1)),
                Mark::Indirect(Arc::clone(&n2)),
            ]],
        );
    }
    let h = [0, 6, 0, 5, 15, 0, 5, 5];
    let notes = indirect_notes_r(list, &h, 5, 8);
    assert_eq!(notes.len(), 3);
    assert_eq!(notes[0], (3, Some(Arc::clone(&n1))));
    assert_eq!(notes[1], (6, Some(Arc::clone(&n2))));
    assert_eq!(notes[2], (7, None));
    // Narrow radius filters to ops inside [done - radius, done + radius] while preserving matching.
    let near = indirect_notes_r(list, &h, 6, 1);
    assert_eq!(near, vec![(6, Some(n2)), (7, None)]);
    MARKS.lock().unwrap().as_mut().unwrap().remove(&list);
}

#[test]
fn an_ei_radius_reaches_the_compute_pass_of_a_probed_mesh_ei() {
    let list = 0x1234_5690usize;
    let c = Arc::new(EiNote { kind: "two-pass compute", serial: 21, k: 0, ..Default::default() });
    let m = Arc::new(EiNote { kind: "two-pass mesh", serial: 21, k: 0, ..Default::default() });
    {
        let mut g = MARKS.lock().unwrap();
        let map = g.get_or_insert_with(HashMap::new);
        map.insert(
            list,
            vec![vec![
                Mark::Indirect(Arc::clone(&c)),
                Mark::Pipeline("ms probed".into()),
                Mark::Indirect(Arc::clone(&m)),
            ]],
        );
    }
    let h = [0, 5, 15, 7, 7, 7, 7, 15, 26, 15, 0, 0, 5];
    let notes = indirect_notes(list, &h, 12);
    assert_eq!(notes, vec![(1, Some(Arc::clone(&c))), (12, Some(Arc::clone(&m)))]);

    // Pin the exact EI_RADIUS boundary (24 included, 25 excluded).
    let mut h24 = vec![0, 5];
    h24.extend(std::iter::repeat_n(15, 21));
    h24.extend_from_slice(&[0, 0, 5]); // indices: compute at 1, mesh at 25 (distance 24)
    assert_eq!(indirect_notes(list, &h24, 25), vec![(1, Some(Arc::clone(&c))), (25, Some(Arc::clone(&m)))]);

    let mut h25 = vec![0, 5];
    h25.extend(std::iter::repeat_n(15, 22));
    h25.extend_from_slice(&[0, 0, 5]); // indices: compute at 1, mesh at 26 (distance 25)
    assert_eq!(indirect_notes(list, &h25, 26), vec![(26, Some(m))]);

    MARKS.lock().unwrap().as_mut().unwrap().remove(&list);
}

/// `UCL_DRED=pagefault` asks for the faulting address only: no marker goes into a list (a
/// `SetMarker` can make the driver allocate, and a run stood there), the labels stay.
/// (In a process of its own: the switch is read once.)
#[test]
fn pagefault_records_no_markers() {
    const CHILD: &str = "UCL_TEST_DRED_PAGEFAULT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test("hle::d3d12x::dred::tests::pagefault_records_no_markers", CHILD, "page fault child failed");
    }
    std::env::set_var("UCL_DRED", "pagefault");
    // not a list: a marker recorded into it would end the child
    let list = 8 as *mut c_void;
    reset(list);
    title_marker(list);
    unsafe { mark_pipeline(list, 0x10, 0x10) };
    assert!(MARKS.lock().unwrap().is_none());
    label(0x10, &[("cs", Some(b"code"))]);
    assert!(on() && label_of(0x10).is_some());
}

#[test]
fn dred_ei_requires_markers_and_env() {
    assert!(ei_enabled(true, Some("1")));
    assert!(ei_enabled(true, Some(" 1 ")));
    assert!(ei_enabled(true, Some("true")));
    assert!(!ei_enabled(false, Some("1")));
    assert!(!ei_enabled(true, None));
    assert!(!ei_enabled(true, Some("0")));
    assert!(!ei_enabled(true, Some("false")));
}

#[test]
fn ucl_named_pipelines_show_by_name() {
    const CHILD: &str = "UCL_TEST_DRED_NAMED_PSO_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // Without UCL_DRED_EI=1, naming is a no-op so plain runs stay unchanged.
        name(0x21, "ignored without gate");
        assert_eq!(label_of(0x21), None);
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::dred::tests::ucl_named_pipelines_show_by_name",
            CHILD,
            "named pipeline child failed",
        );
    }
    std::env::set_var("UCL_DRED", "1");
    std::env::set_var("UCL_DRED_EI", "1");
    name(0x20, "ucl scale-args");
    let got = label_of(0x20);
    assert_eq!(got.as_deref(), Some("ucl scale-args"));
    let list = 0x9000_0020usize;
    {
        let mut g = MARKS.lock().unwrap();
        g.get_or_insert_with(HashMap::new).insert(list, vec![vec![Mark::Pipeline(got.unwrap())]]);
    }
    assert_eq!(bound_at(list, &[46, 0, 6], 2).as_deref(), Some("ucl scale-args"));
    MARKS.lock().unwrap().as_mut().unwrap().remove(&list);
    forget_pso(0x20);
    assert_eq!(label_of(0x20), None);
}

#[test]
fn without_pipeline_markers_suppresses_nested_and_restores_on_panic() {
    assert!(!SUPPRESS_PIPELINE_MARKERS.with(|c| c.get()));
    let inner = without_pipeline_markers(|| {
        assert!(SUPPRESS_PIPELINE_MARKERS.with(|c| c.get()));
        without_pipeline_markers(|| assert!(SUPPRESS_PIPELINE_MARKERS.with(|c| c.get())));
        SUPPRESS_PIPELINE_MARKERS.with(|c| c.get())
    });
    assert!(inner);
    assert!(!SUPPRESS_PIPELINE_MARKERS.with(|c| c.get()));

    let res = std::panic::catch_unwind(|| {
        without_pipeline_markers(|| {
            assert!(SUPPRESS_PIPELINE_MARKERS.with(|c| c.get()));
            panic!("unwind suppression guard");
        });
    });
    assert!(res.is_err());
    assert!(!SUPPRESS_PIPELINE_MARKERS.with(|c| c.get()));
}

#[test]
fn split_chain_decodes_slicer_whole_rounds_pieces_and_restore_without_inner_markers() {
    let meta_no_whole = SplitChainMeta {
        cs_hash: 0xdead_beef,
        pieces: 2,
        rounds: 2,
        has_whole: false,
        ei_ord: 7,
    };
    assert_eq!(decode_split_chain_step(&SplitChainMeta::default(), 0), None);
    assert_eq!(decode_split_chain_step(&meta_no_whole, 0), Some(SplitChainStep::Piece { round: 0, piece: 0 }));
    assert_eq!(decode_split_chain_step(&meta_no_whole, 1), Some(SplitChainStep::Piece { round: 0, piece: 1 }));
    assert_eq!(decode_split_chain_step(&meta_no_whole, 2), Some(SplitChainStep::Piece { round: 1, piece: 0 }));
    assert_eq!(decode_split_chain_step(&meta_no_whole, 3), Some(SplitChainStep::Piece { round: 1, piece: 1 }));
    assert_eq!(decode_split_chain_step(&meta_no_whole, 4), None);

    // Full UCL_DRED=1 + UCL_DRED_EI=1 sequence: 1 SplitPipeline + slicer + 1 Indirect(split) + 2x2 (Barrier, EI) + Restore + Dispatch.
    let split_note = Arc::new(EiNote {
        kind: "dispatch chain",
        split_chain: Some(meta_no_whole),
        ..Default::default()
    });
    let marks = vec![
        Mark::SplitPipeline {
            label: "cs 00000000deadbeef (split 2p x 2r ei#7)".to_string(),
            meta: meta_no_whole,
        },
        Mark::Indirect(Arc::clone(&split_note)),
    ];
    let history = [46, 0, 15, 6, 15, 0, 15, 5, 15, 5, 15, 5, 15, 5, 15, 15, 6];
    assert_eq!(split_chain_at_in(Some(&marks), &history, 0), None);
    for slicer_idx in [1, 2, 3, 4, 5] {
        assert_eq!(
            split_chain_at_in(Some(&marks), &history, slicer_idx),
            Some((meta_no_whole, SplitChainAt::Slicer)),
            "index {slicer_idx}"
        );
    }
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 6),
        Some((meta_no_whole, SplitChainAt::Piece { round: 0, piece: 0, on_barrier: true })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 7),
        Some((meta_no_whole, SplitChainAt::Piece { round: 0, piece: 0, on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 10),
        Some((meta_no_whole, SplitChainAt::Piece { round: 1, piece: 0, on_barrier: true })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 11),
        Some((meta_no_whole, SplitChainAt::Piece { round: 1, piece: 0, on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 13),
        Some((meta_no_whole, SplitChainAt::Piece { round: 1, piece: 1, on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 14),
        Some((meta_no_whole, SplitChainAt::TrailingBarrier)),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 15),
        Some((meta_no_whole, SplitChainAt::Restore)),
    );
    assert_eq!(split_chain_at_in(Some(&marks), &history, 16), None);

    assert_eq!(
        ops_in(Some(&marks), &history, 1, history.len()),
        "[cs 00000000deadbeef (split 2p x 2r ei#7)] Barrier Dispatch Barrier {ei} Barrier ExecuteIndirect(r0p0) Barrier ExecuteIndirect(r0p1) Barrier ExecuteIndirect(r1p0) Barrier ExecuteIndirect(r1p1) Barrier Barrier Dispatch"
    );

    let matched = indirect_notes_with_steps_in(Some(&marks), &history, 11, 24);
    assert_eq!(
        matched,
        vec![
            (7, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 0, piece: 0 })),
            (9, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 0, piece: 1 })),
            (11, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 1, piece: 0 })),
            (13, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 1, piece: 1 })),
        ]
    );

    // Plain UCL_DRED=1 (no Mark::Indirect) WITH has_whole=true, followed by an unrelated EI after Restore.
    let meta_whole = SplitChainMeta {
        cs_hash: 0xcafe_babe,
        pieces: 2,
        rounds: 2,
        has_whole: true,
        ei_ord: 0,
    };
    let marks_whole = vec![Mark::SplitPipeline {
        label: "cs 00000000cafebabe (split 2p x 2r+whole)".to_string(),
        meta: meta_whole,
    }];
    let history_whole = [0, 15, 6, 15, 5, 15, 5, 15, 5, 15, 5, 15, 5, 15, 15, 15, 5];
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 4),
        Some((meta_whole, SplitChainAt::Whole { on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 5),
        Some((meta_whole, SplitChainAt::Piece { round: 0, piece: 0, on_barrier: true })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 12),
        Some((meta_whole, SplitChainAt::Piece { round: 1, piece: 1, on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 13),
        Some((meta_whole, SplitChainAt::TrailingBarrier)),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 14),
        Some((meta_whole, SplitChainAt::Restore)),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 15),
        None,
        "title barrier immediately after restore barrier must not inherit split chain"
    );
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 16),
        None,
        "unrelated EI after restore barrier must not inherit split chain"
    );
    assert_eq!(
        ops_in(Some(&marks_whole), &history_whole, 4, history_whole.len()),
        "ExecuteIndirect(whole) Barrier ExecuteIndirect(r0p0) Barrier ExecuteIndirect(r0p1) Barrier ExecuteIndirect(r1p0) Barrier ExecuteIndirect(r1p1) Barrier Barrier Barrier ExecuteIndirect"
    );

    // Disarmed split pipeline (pieces == 0 after failed bind) never attributes a subsequent EI.
    let disarmed = vec![Mark::SplitPipeline {
        label: "cs failed".to_string(),
        meta: SplitChainMeta { pieces: 0, ..meta_no_whole },
    }];
    assert_eq!(split_chain_at_in(Some(&disarmed), &[0, 15, 6, 15, 15, 5], 5), None);
}

#[test]
fn split_chain_decodes_barrierless_r0p0_for_both_plain_and_whole() {
    // Sequence emitted by `record_dispatch_chain_indirect` with the redundant (r=0, p=0)
    // leading UAV(NULL) barrier omitted: 1 SplitPipeline + slicer + 1 Indirect(split) +
    // r0p0 (no leading barrier) + remaining (Barrier, EI) pairs + Restore + Dispatch.
    let meta_no_whole = SplitChainMeta {
        cs_hash: 0xdead_beef,
        pieces: 2,
        rounds: 2,
        has_whole: false,
        ei_ord: 7,
    };
    let split_note = Arc::new(EiNote {
        kind: "dispatch chain",
        split_chain: Some(meta_no_whole),
        ..Default::default()
    });
    let marks = vec![
        Mark::SplitPipeline {
            label: "cs 00000000deadbeef (split 2p x 2r ei#7)".to_string(),
            meta: meta_no_whole,
        },
        Mark::Indirect(Arc::clone(&split_note)),
    ];
    let history = [46, 0, 15, 6, 15, 0, 5, 15, 5, 15, 5, 15, 5, 15, 15, 6];
    assert_eq!(split_chain_at_in(Some(&marks), &history, 0), None);
    for slicer_idx in [1, 2, 3, 4, 5] {
        assert_eq!(
            split_chain_at_in(Some(&marks), &history, slicer_idx),
            Some((meta_no_whole, SplitChainAt::Slicer)),
            "index {slicer_idx}"
        );
    }
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 6),
        Some((meta_no_whole, SplitChainAt::Piece { round: 0, piece: 0, on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 7),
        Some((meta_no_whole, SplitChainAt::Piece { round: 0, piece: 1, on_barrier: true })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 8),
        Some((meta_no_whole, SplitChainAt::Piece { round: 0, piece: 1, on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 9),
        Some((meta_no_whole, SplitChainAt::Piece { round: 1, piece: 0, on_barrier: true })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 10),
        Some((meta_no_whole, SplitChainAt::Piece { round: 1, piece: 0, on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 12),
        Some((meta_no_whole, SplitChainAt::Piece { round: 1, piece: 1, on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 13),
        Some((meta_no_whole, SplitChainAt::TrailingBarrier)),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks), &history, 14),
        Some((meta_no_whole, SplitChainAt::Restore)),
    );
    assert_eq!(split_chain_at_in(Some(&marks), &history, 15), None);
    assert_eq!(
        ops_in(Some(&marks), &history, 1, history.len()),
        "[cs 00000000deadbeef (split 2p x 2r ei#7)] Barrier Dispatch Barrier {ei} ExecuteIndirect(r0p0) Barrier ExecuteIndirect(r0p1) Barrier ExecuteIndirect(r1p0) Barrier ExecuteIndirect(r1p1) Barrier Barrier Dispatch"
    );
    let matched = indirect_notes_with_steps_in(Some(&marks), &history, 10, 24);
    assert_eq!(
        matched,
        vec![
            (6, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 0, piece: 0 })),
            (8, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 0, piece: 1 })),
            (10, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 1, piece: 0 })),
            (12, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 1, piece: 1 })),
        ]
    );

    // Plain UCL_DRED=1 WITH has_whole=true and no barrier before r0p0, plus unrelated EI after Restore.
    let meta_whole = SplitChainMeta {
        cs_hash: 0xcafe_babe,
        pieces: 2,
        rounds: 2,
        has_whole: true,
        ei_ord: 0,
    };
    let marks_whole = vec![Mark::SplitPipeline {
        label: "cs 00000000cafebabe (split 2p x 2r+whole)".to_string(),
        meta: meta_whole,
    }];
    let history_whole = [0, 15, 6, 15, 5, 5, 15, 5, 15, 5, 15, 5, 15, 15, 5];
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 4),
        Some((meta_whole, SplitChainAt::Whole { on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 5),
        Some((meta_whole, SplitChainAt::Piece { round: 0, piece: 0, on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 6),
        Some((meta_whole, SplitChainAt::Piece { round: 0, piece: 1, on_barrier: true })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 11),
        Some((meta_whole, SplitChainAt::Piece { round: 1, piece: 1, on_barrier: false })),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 12),
        Some((meta_whole, SplitChainAt::TrailingBarrier)),
    );
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &history_whole, 13),
        Some((meta_whole, SplitChainAt::Restore)),
    );
    assert_eq!(split_chain_at_in(Some(&marks_whole), &history_whole, 14), None);
    assert_eq!(
        ops_in(Some(&marks_whole), &history_whole, 4, history_whole.len()),
        "ExecuteIndirect(whole) ExecuteIndirect(r0p0) Barrier ExecuteIndirect(r0p1) Barrier ExecuteIndirect(r1p0) Barrier ExecuteIndirect(r1p1) Barrier Barrier ExecuteIndirect"
    );

    // Non-barrier op after TrailingBarrier exits the split chain rather than mislabeling as Restore.
    let truncated_no_restore = [0, 15, 6, 15, 5, 5, 15, 5, 15, 5, 15, 5, 15, 6];
    assert_eq!(
        split_chain_at_in(Some(&marks_whole), &truncated_no_restore, 12),
        Some((meta_whole, SplitChainAt::TrailingBarrier)),
    );
    assert_eq!(split_chain_at_in(Some(&marks_whole), &truncated_no_restore, 13), None);
}

#[test]
fn freeze_after_removal_preserves_marks_across_reset_and_forget() {
    let marks: Mutex<Option<HashMap<usize, Vec<Vec<Mark>>>>> = Mutex::new(None);
    let frozen = AtomicBool::new(false);
    let list = 0x55e8_29d0usize;
    {
        let mut g = marks.lock().unwrap();
        g.get_or_insert_with(HashMap::new)
            .insert(list, vec![vec![Mark::Pipeline("cs faulting".to_string())]]);
    }

    // Before freeze, reset pushes a fresh empty recording as normal.
    reset_list_in(&marks, &frozen, list);
    {
        let mut g = marks.lock().unwrap();
        let recs = g.as_mut().unwrap().get_mut(&list).unwrap();
        assert_eq!(recs.len(), 2);
        assert!(recs.last().unwrap().is_empty());
        recs.pop();
    }

    // Once device removal freezes MARKS, both reset and forget_list become no-ops.
    frozen.store(true, Ordering::Release);
    reset_list_in(&marks, &frozen, list);
    forget_list_in(&marks, &frozen, list);
    let g = marks.lock().unwrap();
    let recs = g.as_ref().unwrap().get(&list).expect("frozen marks must not be erased");
    assert_eq!(recs.len(), 1, "frozen reset must not push an empty recording");
    assert!(matches!(recs[0].as_slice(), [Mark::Pipeline(s)] if s == "cs faulting"));
}

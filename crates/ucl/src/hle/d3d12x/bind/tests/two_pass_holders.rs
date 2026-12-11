use super::*;

fn sample_holder(id: u64, list: usize, serial: u64, state: PureHolderState) -> PureHolder {
    PureHolder { id, bytes: 256 << 10, va: 0x1_0000_0000, list, serial, state }
}

fn mark(state: FenceState, completed: u64, value: u64) -> MarkProbe {
    MarkProbe { queue_id: 0, fence_raw: 0xF000, value, completed, state }
}

#[test]
fn let_go_of_a_held_buffer_is_reported() {
    let key = 0x7E57_1001usize;
    let prev = swap_hold(key, 42, 256 << 10, 0x2000_0000, 0x100, 7);
    assert!(prev.is_none());
    let held = sample_holder(42, 0x100, 7, PureHolderState::InState);
    match verdict_on_let_go(&held, "VRAM drain", &[]) {
        Some(LetGoVerdict::WhileHeld(msg)) => {
            assert!(msg.contains("still holds it"), "{msg}");
            assert!(msg.contains("VRAM drain"), "{msg}");
            assert!(msg.contains("#42"), "{msg}");
        }
        other => panic!("expected WhileHeld verdict, got {other:?}"),
    }
}

#[test]
fn let_go_after_retire_with_done_marks_is_quiet() {
    let retired = sample_holder(
        77,
        0x200,
        11,
        PureHolderState::Retired {
            rule: "marks complete",
            allocator: 0,
            at: 10.0,
            in_flight_at_retire: false,
        },
    );
    assert_eq!(verdict_on_let_go(&retired, "take_free: idle", &[mark(FenceState::Completed, 5, 5)]), None);
    // Removed device sentinel must not trigger false Pending alerts.
    assert_eq!(verdict_on_let_go(&retired, "VRAM drain", &[mark(FenceState::Removed, u64::MAX, 5)]), None);
    // Pending mark reports "not done".
    match verdict_on_let_go(&retired, "VRAM drain", &[mark(FenceState::Pending, 4, 5)]) {
        Some(LetGoVerdict::BeforeDone(msg)) => assert!(msg.contains("not done"), "{msg}"),
        other => panic!("expected BeforeDone verdict, got {other:?}"),
    }
    // Retired while in_flight_at_retire=true (carried into Free) must report at let-go even when marks look Completed.
    let retired_in_flight = sample_holder(
        78,
        0x200,
        12,
        PureHolderState::Free {
            at: 11.0,
            retired_rule: "marks complete",
            allocator: 0,
            in_flight_at_retire: true,
        },
    );
    match verdict_on_let_go(&retired_in_flight, "VRAM drain", &[mark(FenceState::Completed, 5, 5)]) {
        Some(LetGoVerdict::BeforeDone(msg)) => {
            assert!(msg.contains("in_flight (submit pin, address generation or fence)"), "{msg}");
        }
        other => panic!("expected in_flight_at_retire verdict, got {other:?}"),
    }
    // Aging::hold over-cap "dropped in place" of a "no allocator" buffer must be logged.
    let no_alloc = sample_holder(
        79,
        0x200,
        13,
        PureHolderState::Retired {
            rule: "no allocator",
            allocator: 0,
            at: 12.0,
            in_flight_at_retire: false,
        },
    );
    match verdict_on_let_go(&no_alloc, "dropped in place", &[]) {
        Some(LetGoVerdict::BeforeDone(msg)) => assert!(msg.contains("dropped in place") && msg.contains("no allocator"), "{msg}"),
        other => panic!("expected dropped-in-place no-allocator verdict, got {other:?}"),
    }
}

#[test]
fn submit_of_a_buffer_held_by_another_recording_is_reported() {
    let held_by_other = sample_holder(91, 0x2, 9, PureHolderState::InState);
    let msg = verdict_on_submit(0x1, 7, 0, 123, Some(&held_by_other)).expect("must flag buffer held by another list");
    assert!(msg.contains("held by list 0x2"), "{msg}");
    assert!(msg.contains("recording 9"), "{msg}");

    let held_by_self = sample_holder(91, 0x1, 7, PureHolderState::InState);
    assert_eq!(verdict_on_submit(0x1, 7, 0, 123, Some(&held_by_self)), None);
    // Missing HOLDERS entry (shared record buffer) must be quiet.
    assert_eq!(verdict_on_submit(0x1, 7, 0, 123, None), None);
    // Taking a buffer still held by another recording must also be flagged.
    let take_msg = verdict_on_take(&held_by_self, 0x2, 9, &[]).expect("take while held must be flagged");
    assert!(take_msg.contains("taken by list 0x2 recording 9") && take_msg.contains("still holds it"), "{take_msg}");
}

#[test]
fn push_ei_ref_skips_consecutive_duplicates() {
    let mut refs = Vec::new();
    push_ei_ref(&mut refs, 0);
    assert!(refs.is_empty());
    for _ in 0..8 {
        push_ei_ref(&mut refs, 0x1000);
    }
    assert_eq!(refs, vec![0x1000]);
    for _ in 0..8 {
        push_ei_ref(&mut refs, 0x1000);
        push_ei_ref(&mut refs, 0x2000);
    }
    assert_eq!(refs, vec![0x1000, 0x2000]);
    push_ei_ref(&mut refs, 0x3000);
    push_ei_ref(&mut refs, 0x2000);
    assert_eq!(refs, vec![0x1000, 0x2000, 0x3000]);
}

#[test]
fn verdict_on_submit_and_take_require_matching_list_and_serial() {
    let held = sample_holder(92, 0x10, 7, PureHolderState::InState);
    // Exact (list, serial) match is quiet for both submit and take.
    assert_eq!(verdict_on_submit(0x10, 7, 0, 10, Some(&held)), None);
    assert_eq!(verdict_on_take(&held, 0x10, 7, &[]), None);

    // Same list, different serial must be reported (catches dropping the serial check).
    let same_list_diff_serial_submit = verdict_on_submit(0x10, 8, 0, 11, Some(&held))
        .expect("submit with same list and different serial must be reported");
    assert!(same_list_diff_serial_submit.contains("held by list 0x10 recording 7"), "{same_list_diff_serial_submit}");
    let same_list_diff_serial_take = verdict_on_take(&held, 0x10, 8, &[])
        .expect("take with same list and different serial must be reported");
    assert!(same_list_diff_serial_take.contains("list 0x10 recording 7 still holds it"), "{same_list_diff_serial_take}");

    // Different list, same serial must also be reported (catches dropping the list check).
    let diff_list_same_serial_submit = verdict_on_submit(0x11, 7, 0, 12, Some(&held))
        .expect("submit with different list and same serial must be reported");
    assert!(diff_list_same_serial_submit.contains("held by list 0x10 recording 7"), "{diff_list_same_serial_submit}");
    let diff_list_same_serial_take = verdict_on_take(&held, 0x11, 7, &[])
        .expect("take with different list and same serial must be reported");
    assert!(diff_list_same_serial_take.contains("list 0x10 recording 7 still holds it"), "{diff_list_same_serial_take}");
}

#[test]
fn stateful_holders_paths_update_entries_and_counts() {
    let k_take = 0x7E57_9101usize;
    let k_letgo = 0x7E57_9102usize;
    let dummy_queue = 0x7E57_9100usize;
    remove_holder_for_test(k_take);
    remove_holder_for_test(k_letgo);

    // 1. swap_hold + finish_take while held by another recording bumps taken_while_in_use and updates HOLDERS.
    let before = check_counts();
    assert!(swap_hold(k_take, 101, 256 << 10, 0x1000, 0xA1, 1).is_none());
    assert_eq!(holder_id(k_take), 101);
    assert_eq!(report_for(k_take), Some(HolderReport::InState { list: 0xA1, serial: 1 }));
    let prev = swap_hold(k_take, 101, 256 << 10, 0x1000, 0xA2, 2);
    assert!(prev.is_some());
    assert_eq!(report_for(k_take), Some(HolderReport::InState { list: 0xA2, serial: 2 }));
    unsafe { finish_take(prev, 0xA2, 2) };
    let after_take = check_counts();
    assert!(after_take.taken_while_in_use > before.taken_while_in_use);

    // 2. check_submitted reports submits for both another list (0xA1, 1) and the same list with an
    //    old serial (0xA2, 1), and stays quiet for the current holder (0xA2, 2).
    check_submitted(dummy_queue, 55, &[(0xA1, 1, vec![k_take])]);
    let after_other_list_submit = check_counts();
    assert!(after_other_list_submit.submit_not_held > after_take.submit_not_held);
    check_submitted(dummy_queue, 56, &[(0xA2, 1, vec![k_take])]);
    let after_old_serial_submit = check_counts();
    assert!(after_old_serial_submit.submit_not_held > after_other_list_submit.submit_not_held);
    check_submitted(dummy_queue, 57, &[(0xA2, 2, vec![k_take])]);
    let after_good_submit = check_counts();
    assert_eq!(after_good_submit.submit_not_held, after_old_serial_submit.submit_not_held);

    // 3. on_let_go while InState transitions HOLDERS to LetGo, bumps let_go_while_held, and causes a later submit to report.
    assert!(swap_hold(k_letgo, 102, 256 << 10, 0x2000, 0xB1, 3).is_none());
    unsafe { on_let_go(k_letgo, "VRAM drain") };
    assert!(matches!(report_for(k_letgo), Some(HolderReport::LetGo { path: "VRAM drain", .. })));
    let after_letgo = check_counts();
    assert!(after_letgo.let_go_while_held > after_good_submit.let_go_while_held);
    check_submitted(dummy_queue, 57, &[(0xB1, 3, vec![k_letgo])]);
    let after_letgo_submit = check_counts();
    assert!(after_letgo_submit.submit_not_held > after_letgo.submit_not_held);

    remove_holder_for_test(k_take);
    remove_holder_for_test(k_letgo);
    assert_eq!(report_for(k_take), None);
    assert_eq!(report_for(k_letgo), None);
}

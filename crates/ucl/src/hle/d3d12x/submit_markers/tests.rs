#![cfg(feature = "t-d3d12x-misc")]
use super::*;

fn mk_slots(pairs: &[(u32, (u32, u32))]) -> HashMap<u32, (u32, u32)> {
    pairs.iter().copied().collect()
}

fn begin_rec(tr: &mut Tracker, serial: u32, list: usize, ty: QueueKind, origin: Origin) -> Arc<OpCounters> {
    let c = Arc::new(OpCounters::default());
    tr.begin_recording(serial, list, ty, origin, Arc::clone(&c));
    tr.set_marker_in(serial);
    tr.set_marker_out(serial);
    c
}

fn submit(
    tr: &mut Tracker,
    queue: usize,
    lists: &[usize],
    at: f64,
    thread: u32,
    completed: &HashMap<usize, u64>,
    arm_slot: impl FnMut(u32),
) -> Vec<u32> {
    let tagged = tr.tag_completed_snapshot(completed);
    tr.record_submit(queue, lists, at, thread, &tagged, arm_slot)
}

fn signal(tr: &mut Tracker, queue: usize, fence: usize, value: u64) {
    tr.note_queue_signal(queue, fence, value, Some(0));
}

#[test]
fn watchdog_cap_still_includes_a_suspect_after_the_first_eight_lists() {
    let mut tr = Tracker::default();
    let lists: Vec<usize> = (1..=12).collect();
    for &list in &lists {
        begin_rec(&mut tr, list as u32, list, QueueKind::Direct, Origin::Title);
    }
    submit(&mut tr, 0x100, &lists, 1.0, 1, &HashMap::new(), |_| {});
    let lines = format_removal_report(&tr, &HashMap::new(), "test",
        |s| Some((s, if s == 12 { 0 } else { s })), WATCHDOG_LISTS_PER_QUEUE);
    let text = lines.join("\n");
    assert!(text.contains("serial #12 ") && text.contains("IN=yes OUT=no <-- SUSPECT"), "{text}");
}

#[test]
fn switch_off_parses_only_explicit_on_values_and_records_nothing() {
    assert!(!parse_switch(None));
    assert!(!parse_switch(Some("")));
    assert!(!parse_switch(Some("0")));
    assert!(!parse_switch(Some("false")));
    assert!(parse_switch(Some("1")));
    assert!(parse_switch(Some(" 1 ")));
    assert!(parse_switch(Some("true")));
    assert!(parse_switch(Some("on")));

    // Default test process has UCL_SUBMIT_MARKERS unset: public entry points must record nothing.
    if !on() {
        let before = STATE.lock().unwrap().is_some();
        unsafe {
            begin_list(0x1000 as *mut c_void, D3D12_COMMAND_LIST_TYPE_DIRECT, Origin::Title);
            note_op(0x1000 as *mut c_void, OpKind::Draw);
            end_list(0x1000 as *mut c_void);
            let serials = before_execute(0x2000, &[0x1000], 1.0, 1);
            assert!(serials.is_empty());
            note_queue_signal(0x2000, 0x3000 as *mut c_void, 1);
            note_cpu_signal(0x3000, 2);
            forget_list(0x1000 as *mut c_void);
        }
        assert_eq!(STATE.lock().unwrap().is_some(), before);
        assert!(RING.get().is_none());
        assert!(ACTIVE_COUNTERS.get().is_none());
    }
}

#[test]
fn slot_bookkeeping_summary_and_wrap_around() {
    let mut tr = Tracker::default();
    let list_a = 0x100usize;
    let list_b = 0x200usize;
    let s1 = 10u32;
    let s2 = s1 + RING_SLOTS as u32; // collides on the exact same ring slot

    let ca = begin_rec(&mut tr, s1, list_a, QueueKind::Direct, Origin::Title);
    ca.note(OpKind::Draw);
    ca.note(OpKind::DispatchMesh);
    ca.note(OpKind::Dispatch);
    ca.note(OpKind::ExecuteIndirect);
    ca.note(OpKind::Copy);

    let sum = &tr.recordings.get(&s1).unwrap().summary;
    assert_eq!(sum.counters.snapshot(), (2, 1, 1, 1, OpKind::Copy));
    assert!(sum.marker_in_emitted && sum.marker_out_emitted);

    let mut armed = Vec::new();
    let completed = HashMap::new();
    assert_eq!(submit(&mut tr, 0xA, &[list_a], 1.0, 1, &completed, |s| armed.push(s)), vec![s1]);
    assert_eq!(armed, vec![s1]);

    // Later recording collides on the same slot and is submitted -> slot_owner moves to s2.
    let cb = begin_rec(&mut tr, s2, list_b, QueueKind::Copy, Origin::Ucl("sparse-upload"));
    cb.note(OpKind::Copy);
    assert_eq!(submit(&mut tr, 0xB, &[list_b], 2.0, 2, &completed, |s| armed.push(s)), vec![s2]);
    assert_eq!(slot_of(s1), slot_of(s2));
    assert_eq!(tr.slot_owner[slot_of(s1)], s2);

    // Even if slot bytes are zeroed (from s2 arming), s1 must report slot reused by s2, not IN=no.
    let slots = mk_slots(&[(s1, (0, 0)), (s2, (s2, 0))]);
    let lines = format_removal_report(&tr, &completed, "test", |s| slots.get(&s).copied(), 64);
    let text = lines.join("\n");
    assert!(text.contains(&format!("serial #{s1}")), "{text}");
    assert!(text.contains(&format!("slot reused by #{s2}")), "{text}");
    assert!(
        text.contains(&format!(
            "serial #{s2} (sparse-upload, copy, draws=0 dispatches=0 ei=0 copies=1 last=copy): IN=yes OUT=no <-- SUSPECT (IN without OUT)"
        )),
        "{text}"
    );
}

#[test]
fn selection_marks_in_without_out_and_no_in_after_done_and_respects_cap() {
    let mut tr = Tracker::default();
    let completed = HashMap::new();
    // Queue 1: list 1 done (IN+OUT), list 2 IN without OUT (suspect), list 3 neither.
    for (idx, s) in [1u32, 2, 3].into_iter().enumerate() {
        begin_rec(&mut tr, s, 0x1000 + idx * 0x10, QueueKind::Direct, Origin::Title);
    }
    submit(&mut tr, 0x1, &[0x1000, 0x1010, 0x1020], 10.0, 1, &completed, |_| {});

    // Queue 2: list 4 done, list 5 no IN (suspect: no IN after completed list), list 6 no IN.
    for (idx, s) in [4u32, 5, 6].into_iter().enumerate() {
        begin_rec(&mut tr, s, 0x2000 + idx * 0x10, QueueKind::Compute, Origin::Ucl("gpu-awake"));
    }
    submit(&mut tr, 0x2, &[0x2000, 0x2010, 0x2020], 11.0, 2, &completed, |_| {});

    let slots = mk_slots(&[
        (1, (1, 1)),
        (2, (2, 0)),
        (3, (0, 0)),
        (4, (4, 4)),
        (5, (0, 0)),
        (6, (0, 0)),
    ]);
    let lines = format_removal_report(&tr, &completed, "test", |s| slots.get(&s).copied(), 64);
    let text = lines.join("\n");
    assert!(text.contains("serial #1 (title, direct, draws=0 dispatches=0 ei=0 copies=0 last=none): IN=yes OUT=yes\n"), "{text}");
    assert!(text.contains("serial #2 (title, direct, draws=0 dispatches=0 ei=0 copies=0 last=none): IN=yes OUT=no <-- SUSPECT (IN without OUT)"), "{text}");
    assert!(text.contains("serial #5 (gpu-awake, compute, draws=0 dispatches=0 ei=0 copies=0 last=none): IN=no OUT=no <-- SUSPECT (no IN after completed list)"), "{text}");
    assert!(!text.contains("serial #6 (gpu-awake, compute, draws=0 dispatches=0 ei=0 copies=0 last=none): IN=no OUT=no <-- SUSPECT"), "{text}");

    // Cap test: 80 lists on queue 3, suspect at index 70 -> capped at 64 + suspect still surfaced.
    let mut tr_cap = Tracker::default();
    let mut list_ptrs = Vec::new();
    let mut cap_slots = HashMap::new();
    for i in 0..80u32 {
        let s = 100 + i;
        let ptr = 0x3000 + (i as usize) * 0x10;
        begin_rec(&mut tr_cap, s, ptr, QueueKind::Direct, Origin::Title);
        list_ptrs.push(ptr);
        let words = if i < 70 { (s, s) } else if i == 70 { (s, 0) } else { (0, 0) };
        cap_slots.insert(s, words);
    }
    submit(&mut tr_cap, 0x3, &list_ptrs, 20.0, 3, &completed, |_| {});
    let cap_lines = format_removal_report(&tr_cap, &completed, "test", |s| cap_slots.get(&s).copied(), 64);
    let shown_entries = cap_lines.iter().filter(|l| l.starts_with("submit-markers:     [")).count();
    assert_eq!(shown_entries, 65, "expected 64 capped entries + 1 out-of-window suspect, got {shown_entries}");
    let cap_text = cap_lines.join("\n");
    assert!(cap_text.contains("[70] list 0x3460 serial #170"), "{cap_text}");
    assert!(cap_text.contains("<-- SUSPECT (IN without OUT)"), "{cap_text}");
    assert!(cap_text.contains("16 more unfinished list(s) on queue 0x3 omitted (cap 64)"), "{cap_text}");
}

#[test]
fn failed_read_reports_unreadable_and_non_observed_resets_suspect_chain() {
    // Findings #2/#9/#14: a failed ReadProcessMemory (read_slot -> None) must report
    // `marker ring unreadable` (never IN=no OUT=no) and any non-Observed entry (RingUnavailable,
    // Ambiguous, Unmarked, SlotReused) must reset `saw_done` so the following IN=no list is not
    // falsely blamed.
    let mut tr = Tracker::default();
    let completed = HashMap::new();
    begin_rec(&mut tr, 1, 0x1000, QueueKind::Direct, Origin::Title);
    begin_rec(&mut tr, 2, 0x1010, QueueKind::Direct, Origin::Title);
    begin_rec(&mut tr, 3, 0x1020, QueueKind::Direct, Origin::Title);
    // Queue 1: [Done (#1), RingUnavailable (#2 - read_slot returns None), IN=no/OUT=no (#3)]
    submit(&mut tr, 0x1, &[0x1000, 0x1010, 0x1020], 1.0, 1, &completed, |_| {});

    // Queue 2: [Done (#4), Unmarked (0x2999), IN=no/OUT=no (#5), Done (#6), IN=no/OUT=no (#7)]
    // #5 sits behind Unmarked -> NOT suspect; #7 sits immediately after Done (#6) -> SUSPECT.
    begin_rec(&mut tr, 4, 0x2000, QueueKind::Direct, Origin::Title);
    begin_rec(&mut tr, 5, 0x2010, QueueKind::Direct, Origin::Title);
    begin_rec(&mut tr, 6, 0x2020, QueueKind::Direct, Origin::Title);
    begin_rec(&mut tr, 7, 0x2030, QueueKind::Direct, Origin::Title);
    submit(&mut tr, 0x2, &[0x2000, 0x2999, 0x2010, 0x2020, 0x2030], 2.0, 1, &completed, |_| {});

    let slots = mk_slots(&[
        (1, (1, 1)),
        // 2 intentionally omitted -> read_slot returns None (failed ReadProcessMemory)
        (3, (0, 0)),
        (4, (4, 4)),
        (5, (0, 0)),
        (6, (6, 6)),
        (7, (0, 0)),
    ]);
    let lines = format_removal_report(&tr, &completed, "test", |s| slots.get(&s).copied(), 64);
    let text = lines.join("\n");
    assert!(text.contains("serial #2 (title, direct, draws=0 dispatches=0 ei=0 copies=0 last=none): marker ring unreadable"), "{text}");
    assert!(!text.contains("serial #2 (title, direct, draws=0 dispatches=0 ei=0 copies=0 last=none): IN=no"), "{text}");
    assert!(!text.contains("serial #3 (title, direct, draws=0 dispatches=0 ei=0 copies=0 last=none): IN=no OUT=no <-- SUSPECT"), "must not blame list queued behind unreadable list: {text}");
    assert!(!text.contains("serial #5 (title, direct, draws=0 dispatches=0 ei=0 copies=0 last=none): IN=no OUT=no <-- SUSPECT"), "must not blame list queued behind unmarked list: {text}");
    assert!(text.contains("serial #7 (title, direct, draws=0 dispatches=0 ei=0 copies=0 last=none): IN=no OUT=no <-- SUSPECT (no IN after completed list)"), "{text}");
}

#[test]
fn resubmitted_recording_armed_for_exec2_is_not_called_complete() {
    let mut tr = Tracker::default();
    let mut slot_mem: HashMap<usize, (u32, u32)> = HashMap::new();
    let list = 0x5c44_ab30usize;
    let serial = 42u32;
    let queue = 0x9000usize;
    let fence = 0xF000usize;

    begin_rec(&mut tr, serial, list, QueueKind::Direct, Origin::Title);

    let mut completed = HashMap::new();
    submit(&mut tr, queue, &[list], 1.0, 1, &completed, |s| {
        slot_mem.insert(slot_of(s), (0, 0));
    });
    signal(&mut tr, queue, fence, 1);

    // GPU runs execution 1 to completion and writes both IN and OUT words.
    slot_mem.insert(slot_of(serial), (serial, serial));
    completed.insert(fence, 1);

    // Execution 2 of the identical recording serial: arming clears (serial, serial) -> (0, 0).
    submit(&mut tr, queue, &[list], 2.0, 1, &completed, |s| {
        slot_mem.insert(slot_of(s), (0, 0));
    });
    signal(&mut tr, queue, fence, 2);

    let lines = format_removal_report(
        &tr,
        &completed,
        "test",
        |s| slot_mem.get(&slot_of(s)).copied(),
        64,
    );
    let text = lines.join("\n");
    assert!(text.contains("submit #2"), "{text}");
    assert!(!text.contains("submit #1"), "completed execution 1 must not be listed: {text}");
    assert!(text.contains("IN=no OUT=no"), "execution 2 must not be called complete: {text}");
    assert!(!text.contains("OUT=yes"), "stale execution 1 words must not leak into execution 2: {text}");
}

#[test]
fn overlapped_rearm_latches_ambiguous_even_after_exec1_retires_and_on_unknown_fence() {
    let mut tr = Tracker::default();
    let mut slot_mem: HashMap<usize, (u32, u32)> = HashMap::new();
    let list = 0x5c44_ab30usize;
    let serial = 77u32;
    let queue = 0x9000usize;
    let fence = 0xF000usize;
    let completed = HashMap::new();

    begin_rec(&mut tr, serial, list, QueueKind::Direct, Origin::Title);

    submit(&mut tr, queue, &[list], 1.0, 1, &completed, |s| {
        slot_mem.insert(slot_of(s), (0, 0));
    });
    signal(&mut tr, queue, fence, 1);

    // Arm exec 2 while exec 1 is still outstanding on GPU.
    submit(&mut tr, queue, &[list], 1.5, 1, &completed, |s| {
        slot_mem.insert(slot_of(s), (0, 0));
    });
    signal(&mut tr, queue, fence, 2);

    // Exec 1 writes IN and OUT after exec 2 was submitted.
    slot_mem.insert(slot_of(serial), (serial, serial));

    // Case A: both unfinished at removal.
    let lines = format_removal_report(
        &tr,
        &completed,
        "test",
        |s| slot_mem.get(&slot_of(s)).copied(),
        64,
    );
    let text = lines.join("\n");
    let ambig_count = text.matches("ambiguous (re-armed while an earlier execution was in flight)").count();
    assert_eq!(ambig_count, 2, "both unfinished executions must report ambiguous: {text}");
    assert!(!text.contains("IN="), "{text}");
    assert!(!text.contains("OUT="), "{text}");

    // Case B: exec 1 retires by fence after writing (serial, serial); exec 2 stays untouched.
    let mut completed_after = HashMap::new();
    completed_after.insert(fence, 1);
    let lines2 = format_removal_report(
        &tr,
        &completed_after,
        "test",
        |s| slot_mem.get(&slot_of(s)).copied(),
        64,
    );
    let text2 = lines2.join("\n");
    assert!(text2.contains("submit #2"), "{text2}");
    assert!(!text2.contains("submit #1"), "{text2}");
    assert!(text2.contains("ambiguous (re-armed while an earlier execution was in flight)"), "{text2}");
    assert!(!text2.contains("IN="), "{text2}");
    assert!(!text2.contains("OUT="), "{text2}");

    // Case C (Finding #15): unknown prior fence at exec 2's submit MUST latch on its own even when
    // exec 1 later gets a signal and completes before removal (so unfinished_counts == 1).
    let mut tr_unk = Tracker::default();
    let serial_u = 88u32;
    let list_u = 0x6000usize;
    let queue_a = 0xA000usize;
    let queue_b = 0xB000usize;
    let fence_a = 0xFA00usize;
    begin_rec(&mut tr_unk, serial_u, list_u, QueueKind::Compute, Origin::Title);
    let mut armed_on_exec2 = false;
    submit(&mut tr_unk, queue_a, &[list_u], 1.0, 1, &completed, |_| {});
    // No signal on queue_a yet -> exec 1's fence is unknown when exec 2 submits on queue_b!
    submit(&mut tr_unk, queue_b, &[list_u], 2.0, 1, &completed, |_| {
        armed_on_exec2 = true;
    });
    assert!(!armed_on_exec2, "unknown prior fence must suppress re-arming");
    // Now queue_a signals and completes before removal so ONLY exec 2 on queue_b is unfinished.
    signal(&mut tr_unk, queue_a, fence_a, 1);
    let mut done_a = HashMap::new();
    done_a.insert(fence_a, 1);
    let unk_lines = format_removal_report(
        &tr_unk,
        &done_a,
        "test",
        |_| Some((serial_u, serial_u)),
        64,
    );
    let unk_text = unk_lines.join("\n");
    assert!(unk_text.contains("queue 0xb000"), "{unk_text}");
    assert!(!unk_text.contains("queue 0xa000"), "exec 1 must be completed so only the latch triggers: {unk_text}");
    assert!(
        unk_text.contains("ambiguous (re-armed while an earlier execution was in flight)"),
        "unknown prior fence must latch ambiguous even after exec 1 completes: {unk_text}"
    );
    assert!(!unk_text.contains("OUT="), "{unk_text}");
}

#[test]
fn long_lived_active_recording_survives_eviction_and_unknown_serial_latches_ambiguous() {
    // Fix 1 (Findings #1/#5/#7):
    // 1. A static list recorded once and still in `active` must NOT be evicted past MAX_RECORDINGS.
    let mut tr = Tracker::default();
    let completed = HashMap::new();
    let queue = 0x9000usize;
    let fence = 0xF000usize;
    let static_list = 0x100usize;
    let static_serial = 1u32;
    begin_rec(&mut tr, static_serial, static_list, QueueKind::Direct, Origin::Title);
    submit(&mut tr, queue, &[static_list], 1.0, 1, &completed, |_| {});
    signal(&mut tr, queue, fence, 1);

    // Churn MAX_RECORDINGS + 64 newer recordings on another list (each replaces & makes prior evictable).
    let churn_list = 0x200usize;
    for s in 2..(MAX_RECORDINGS as u32 + 66) {
        begin_rec(&mut tr, s, churn_list, QueueKind::Direct, Origin::Title);
    }
    assert!(
        tr.recordings.contains_key(&static_serial),
        "active long-lived recording must remain pinned past MAX_RECORDINGS"
    );

    // Re-executing static_list while exec 1 is still unfinished must still latch ambiguous (and not arm).
    let mut armed = false;
    submit(&mut tr, queue, &[static_list], 2.0, 1, &completed, |_| armed = true);
    assert!(!armed, "overlapped re-exec of long-lived recording must not arm");

    let mut after = HashMap::new();
    after.insert(fence, 1);
    let text = format_removal_report(&tr, &after, "test", |_| Some((static_serial, static_serial)), 64).join("\n");
    assert!(text.contains("ambiguous (re-armed while an earlier execution was in flight)"), "{text}");
    assert!(!text.contains("IN="), "{text}");

    // 2. Defense in depth: if a non-zero serial is somehow missing from `recordings`, record_submit
    // treats its history as unknown -> latches ambiguous and never arms the slot.
    let mut tr2 = Tracker::default();
    tr2.active.insert(0x300, 999);
    let mut armed2 = false;
    submit(&mut tr2, queue, &[0x300], 3.0, 1, &completed, |_| armed2 = true);
    assert!(!armed2, "unknown/evicted serial must not arm");
    let text2 = format_removal_report(&tr2, &completed, "test", |_| Some((999, 999)), 64).join("\n");
    assert!(text2.contains("ambiguous (re-armed while an earlier execution was in flight)"), "{text2}");
}

#[test]
fn forget_list_prevents_address_reuse_from_inheriting_dead_serial() {
    // Fix 4 (Findings #3/#8): releasing an unadopted UCL list clears `active[ptr]`, so a later
    // unmarked list at the same heap address gets serial=0 (`unmarked`) and never re-arms the dead slot.
    let mut tr = Tracker::default();
    let queue = 0x9000usize;
    let fence = 0xF000usize;
    let addr = 0xDEAD_BEEFusize;
    begin_rec(&mut tr, 50, addr, QueueKind::Direct, Origin::Ucl("tex-probe"));

    let mut completed = HashMap::new();
    submit(&mut tr, queue, &[addr], 1.0, 1, &completed, |_| {});
    signal(&mut tr, queue, fence, 1);
    completed.insert(fence, 1);

    // Simulate list Drop calling forget_list(addr) before COM Release.
    tr.forget_list(addr);

    // A later unmarked list (e.g. gpu::texture::upload) lands at the same address and submits.
    let mut armed_reused = false;
    let serials = submit(&mut tr, queue, &[addr], 2.0, 1, &completed, |_| armed_reused = true);
    assert_eq!(serials, vec![0], "reused address must be unmarked (serial=0)");
    assert!(!armed_reused, "unmarked list at reused address must not arm old serial");

    let text = format_removal_report(&tr, &completed, "test", |_| Some((0, 0)), 64).join("\n");
    assert!(text.contains("unmarked (serial=0)"), "{text}");
    assert!(!text.contains("tex-probe"), "dead UCL recording must not label reused address: {text}");
}

#[test]
fn shared_and_cpu_fences_never_prove_completion_while_fifo_queue_propagates() {
    // Fix 6 (Findings #6 & #11):
    // 1. A shared fence signalled by queue_b to a higher value must NOT mark queue_a complete.
    let mut tr = Tracker::default();
    let q_direct = 0x1000usize;
    let q_compute = 0x2000usize;
    let shared_fence = 0xF100usize;
    begin_rec(&mut tr, 1, 0xA1, QueueKind::Direct, Origin::Title);
    begin_rec(&mut tr, 2, 0xB1, QueueKind::Compute, Origin::Title);

    let mut completed = HashMap::new();
    submit(&mut tr, q_direct, &[0xA1], 1.0, 1, &completed, |_| {});
    signal(&mut tr, q_direct, shared_fence, 10);
    submit(&mut tr, q_compute, &[0xB1], 1.1, 2, &completed, |_| {});
    signal(&mut tr, q_compute, shared_fence, 11);

    // Compute reaches 11 while Direct is still running/hung!
    completed.insert(shared_fence, 11);
    let text = format_removal_report(&tr, &completed, "test", |s| Some((s, 0)), 64).join("\n");
    assert!(text.contains("queue 0x1000"), "shared fence must not hide direct queue's hung submit: {text}");
    assert!(text.contains("serial #1"), "{text}");

    // 2. A CPU signal on an otherwise single-queue fence also disqualifies it from proving GPU completion.
    let mut tr_cpu = Tracker::default();
    let cpu_fence = 0xF200usize;
    begin_rec(&mut tr_cpu, 10, 0xC1, QueueKind::Direct, Origin::Title);
    submit(&mut tr_cpu, q_direct, &[0xC1], 1.0, 1, &HashMap::new(), |_| {});
    signal(&mut tr_cpu, q_direct, cpu_fence, 5);
    tr_cpu.note_cpu_signal(cpu_fence, 5);
    let mut done_cpu = HashMap::new();
    done_cpu.insert(cpu_fence, 5);
    let text_cpu = format_removal_report(&tr_cpu, &done_cpu, "test", |s| Some((s, 0)), 64).join("\n");
    assert!(text_cpu.contains("serial #10"), "CPU-signalled fence must not prove GPU queue done: {text_cpu}");

    // 2b. A first signal of value 0 on a fence must not prove completion (fences start at 0).
    let mut tr_zero = Tracker::default();
    let zero_fence = 0xF250usize;
    begin_rec(&mut tr_zero, 11, 0xC2, QueueKind::Direct, Origin::Title);
    submit(&mut tr_zero, q_direct, &[0xC2], 1.0, 1, &HashMap::new(), |_| {});
    signal(&mut tr_zero, q_direct, zero_fence, 0);
    let mut done_zero = HashMap::new();
    done_zero.insert(zero_fence, 0);
    let text_zero = format_removal_report(&tr_zero, &done_zero, "test", |s| Some((s, 0)), 64).join("\n");
    assert!(text_zero.contains("serial #11"), "Signal(F, 0) must not prove GPU queue done: {text_zero}");

    // 3. FIFO propagation (Finding #11): submit #1's first 4 transient fences are evicted from
    // `completed`, but submit #2 on the SAME queue completes via an exclusive frame fence ->
    // submit #1 MUST also be proven complete!
    let mut tr_fifo = Tracker::default();
    begin_rec(&mut tr_fifo, 20, 0xD1, QueueKind::Direct, Origin::Title);
    begin_rec(&mut tr_fifo, 21, 0xD2, QueueKind::Direct, Origin::Title);
    submit(&mut tr_fifo, q_direct, &[0xD1], 1.0, 1, &HashMap::new(), |_| {});
    for i in 0..4usize {
        signal(&mut tr_fifo, q_direct, 0xE000 + i, 1);
    }
    submit(&mut tr_fifo, q_direct, &[0xD2], 2.0, 1, &HashMap::new(), |_| {});
    let frame_fence = 0xF999usize;
    signal(&mut tr_fifo, q_direct, frame_fence, 1);

    // Only frame_fence is present in `completed` (all 4 transient fences evicted).
    let mut done_fifo = HashMap::new();
    done_fifo.insert(frame_fence, 1);
    let text_fifo = format_removal_report(&tr_fifo, &done_fifo, "test", |_| Some((20, 20)), 64).join("\n");
    assert!(text_fifo.contains("no unfinished submits"), "later completed FIFO submit must retire earlier submit: {text_fifo}");

    // And re-submitting list 0xD1 now must NOT look overlapped!
    let mut armed = false;
    submit(&mut tr_fifo, q_direct, &[0xD1], 3.0, 1, &done_fifo, |_| armed = true);
    assert!(armed, "FIFO-retired earlier submit must allow clean re-arming");
}

#[test]
fn pending_end_serial_is_idempotent_and_ucl_lifecycle_flag_nests() {
    let mut tr = Tracker::default();
    let c = Arc::new(OpCounters::default());
    tr.begin_recording(12, 0x400, QueueKind::Direct, Origin::Ucl("present"), c);
    assert_eq!(tr.pending_end_serial(0x400), Some(12));
    tr.set_marker_out(12);
    assert_eq!(tr.pending_end_serial(0x400), None, "second end_list must be a no-op");

    assert!(!in_ucl_lifecycle());
    with_ucl_lifecycle(|| {
        assert!(in_ucl_lifecycle());
        with_ucl_lifecycle(|| assert!(in_ucl_lifecycle()));
        assert!(in_ucl_lifecycle());
    });
    assert!(!in_ucl_lifecycle());
}

#[test]
fn resubmit_path_queries_only_owning_queue_and_collects_same_submit_signal() {
    // Round 3 items A, E, F & Round 4 item L: non-vacuous test of `execute_submit_with`
    // (`fences_to_check_for_resubmit` -> unlocked fence query -> `record_submit`):
    // - Same serial (#2) appears in q_title's submit log (already retired on q_title, with a newer
    //   uncompleted fence f_title2 behind it) AND on q_hb at submit #2 (after submit #1 with
    //   f_hb_old). So `pos = target_seq - first_seq = 1` (> 0) and a cross-queue scan would query
    //   f_title/f_title2, while `pos = 0` would query f_hb_old, and `skip(pos + 1)` would miss f_hb.
    let state: Mutex<Option<Tracker>> = Mutex::new(Some(Tracker::default()));
    let q_title = 0x1000usize;
    let q_hb = 0x2000usize;
    let f_title = 0xF100usize;
    let f_title2 = 0xF101usize;
    let f_hb_old = 0xF199usize;
    let f_hb = 0xF200usize;
    let title_list = 0xA001usize;
    let other_hb_list = 0xB000usize;
    let hb_list = 0xB001usize;

    {
        let mut g = state.lock().unwrap();
        let tr = g.as_mut().unwrap();
        begin_rec(tr, 1, title_list, QueueKind::Direct, Origin::Title);
        begin_rec(tr, 99, other_hb_list, QueueKind::Compute, Origin::Ucl("gpu-awake"));
        begin_rec(tr, 2, hb_list, QueueKind::Compute, Origin::Ucl("gpu-awake"));
    }

    // 1. Run hb_list (#2) on q_title first, signal f_title=1, then submit another list + f_title2.
    execute_submit_with(&state, q_title, &[hb_list], 0.5, 1, |_| None, |_| {});
    signal(state.lock().unwrap().as_mut().unwrap(), q_title, f_title, 1);
    execute_submit_with(&state, q_title, &[title_list], 0.6, 1, |_| None, |_| {});
    signal(state.lock().unwrap().as_mut().unwrap(), q_title, f_title2, 1);

    // 2. On q_hb, put an earlier submit #1 (other_hb_list + f_hb_old) BEFORE hb_list's submit #2
    // so `first_seq = 1` and hb_list sits at `submit_seq = 2` (`pos = 1`, not 0!).
    execute_submit_with(&state, q_hb, &[other_hb_list], 1.0, 2, |_| None, |_| {});
    signal(state.lock().unwrap().as_mut().unwrap(), q_hb, f_hb_old, 1);

    // Executing hb_list on q_hb retires its earlier q_title execution (f_title=1), removing
    // q_title from hb_list's `unretired_execs` even though serial #2 stays in q_title.submits!
    let mut armed1 = false;
    execute_submit_with(
        &state,
        q_hb,
        &[hb_list],
        1.1,
        2,
        |f| (f == f_title).then_some(1),
        |_| armed1 = true,
    );
    assert!(armed1);
    signal(state.lock().unwrap().as_mut().unwrap(), q_hb, f_hb, 1);

    // 3. Resubmit hb_list on q_hb after f_hb=1 completes:
    // - Must NOT query f_title / f_title2 (proves q_title is not scanned despite holding serial #2).
    // - Must NOT query f_hb_old (proves `pos = target_seq - first_seq = 1`, not `pos = 0`).
    // - Must query f_hb (proves `skip(pos)`, not `skip(pos + 1)`).
    let mut queried = Vec::new();
    let mut armed2 = false;
    execute_submit_with(
        &state,
        q_hb,
        &[hb_list],
        2.0,
        2,
        |f| {
            queried.push(f);
            (f == f_hb).then_some(1)
        },
        |_| armed2 = true,
    );
    assert_eq!(queried, vec![f_hb], "must query only owning queue's fence at/after target submit");
    assert!(armed2, "completed prior execution must allow clean re-arm");

    // Once q_hb's `retired_up_to` already covers another slot's prior execution, resubmitting
    // that slot must skip fence queries completely (single STATE lock fast path).
    let hb_list2 = 0xB002usize;
    {
        let mut g = state.lock().unwrap();
        begin_rec(g.as_mut().unwrap(), 20, hb_list2, QueueKind::Compute, Origin::Ucl("gpu-awake"));
    }
    execute_submit_with(&state, q_hb, &[hb_list2], 2.1, 2, |_| None, |_| {});
    signal(state.lock().unwrap().as_mut().unwrap(), q_hb, f_hb, 2);
    // Resubmitting hb_list queries f_hb=2 and advances q_hb.retired_up_to past hb_list2's submit.
    execute_submit_with(&state, q_hb, &[hb_list], 2.2, 2, |f| (f == f_hb).then_some(2), |_| {});
    let mut queries_after_retired = 0usize;
    let mut armed_fast = false;
    execute_submit_with(
        &state,
        q_hb,
        &[hb_list2],
        2.3,
        2,
        |_| {
            queries_after_retired += 1;
            None
        },
        |_| armed_fast = true,
    );
    assert_eq!(queries_after_retired, 0, "already-retired prior exec must skip fence query");
    assert!(armed_fast, "already-retired prior exec must arm cleanly");

    {
        let g = state.lock().unwrap();
        let tr = g.as_ref().unwrap();
        let mut done = HashMap::new();
        done.insert(f_hb, 2);
        let text = format_removal_report(tr, &done, "test", |s| Some((s, 0)), 64).join("\n");
        assert!(text.contains("IN=yes OUT=no"), "{text}");
        assert!(!text.contains("ambiguous"), "clean resubmit must not be ambiguous: {text}");
    }

    // Multi-queue overlap safety: if a recording ran on q_a (still unfinished) and q_b (finished),
    // submitting a 3rd time must still detect the unretired execution on q_a.
    let q_a = 0x3000usize;
    let q_b = 0x4000usize;
    let f_b = 0xF400usize;
    let multi_list = 0xC001usize;
    {
        let mut g = state.lock().unwrap();
        let tr = g.as_mut().unwrap();
        begin_rec(tr, 3, multi_list, QueueKind::Direct, Origin::Title);
    }
    execute_submit_with(&state, q_a, &[multi_list], 3.0, 1, |_| None, |_| {});
    execute_submit_with(&state, q_b, &[multi_list], 3.1, 1, |_| None, |_| {});
    signal(state.lock().unwrap().as_mut().unwrap(), q_b, f_b, 1);

    let mut armed3 = false;
    execute_submit_with(
        &state,
        q_b,
        &[multi_list],
        3.2,
        1,
        |f| (f == f_b).then_some(1),
        |_| armed3 = true,
    );
    assert!(!armed3, "unretired execution on q_a must still prevent arming even after q_b retires");
}

#[test]
fn zero_and_equal_signals_do_not_prove_completion_but_keep_fence_eligible() {
    // Round 3 item C: Signal(F, 0), equal re-signal, and decreasing signal must not prove
    // completion, but must keep the single-queue fence eligible for later strictly higher values.
    let mut tr = Tracker::default();
    let q = 0x1000usize;
    let fence = 0xF300usize;
    begin_rec(&mut tr, 1, 0xA1, QueueKind::Direct, Origin::Title);
    begin_rec(&mut tr, 2, 0xA2, QueueKind::Direct, Origin::Title);
    begin_rec(&mut tr, 3, 0xA3, QueueKind::Direct, Origin::Title);

    let mut completed = HashMap::new();
    submit(&mut tr, q, &[0xA1], 1.0, 1, &completed, |_| {});
    signal(&mut tr, q, fence, 0);
    completed.insert(fence, 0);
    let t0 = format_removal_report(&tr, &completed, "test", |s| Some((s, 0)), 64).join("\n");
    assert!(t0.contains("serial #1"), "first Signal(F, 0) must not prove completion: {t0}");

    // Later strictly higher signal (1 > 0) on the same queue MUST prove completion.
    signal(&mut tr, q, fence, 1);
    completed.insert(fence, 1);
    let t1 = format_removal_report(&tr, &completed, "test", |s| Some((s, 0)), 64).join("\n");
    assert!(t1.contains("no unfinished submits"), "Signal(F, 1) after Signal(F, 0) must still work: {t1}");

    // Submit #2 followed by equal re-signal (1 == max 1): must NOT prove submit #2 done.
    submit(&mut tr, q, &[0xA2], 2.0, 1, &completed, |_| {});
    signal(&mut tr, q, fence, 1);
    let t2 = format_removal_report(&tr, &completed, "test", |s| Some((s, 0)), 64).join("\n");
    assert!(t2.contains("serial #2"), "equal re-signal must not prove new submit done: {t2}");

    // Later strictly higher signal (2 > 1) MUST prove submit #2 done.
    signal(&mut tr, q, fence, 2);
    completed.insert(fence, 2);
    let t3 = format_removal_report(&tr, &completed, "test", |s| Some((s, 0)), 64).join("\n");
    assert!(t3.contains("no unfinished submits"), "Signal(F, 2) after equal re-signal must prove done: {t3}");

    // Submit #3 followed by decreasing signal (1 < max 2): must NOT prove done; 3 > 2 MUST.
    submit(&mut tr, q, &[0xA3], 3.0, 1, &completed, |_| {});
    signal(&mut tr, q, fence, 1);
    let t4 = format_removal_report(&tr, &completed, "test", |s| Some((s, 0)), 64).join("\n");
    assert!(t4.contains("serial #3"), "decreasing signal must not prove done: {t4}");

    signal(&mut tr, q, fence, 3);
    completed.insert(fence, 3);
    let t5 = format_removal_report(&tr, &completed, "test", |s| Some((s, 0)), 64).join("\n");
    assert!(t5.contains("no unfinished submits"), "Signal(F, 3) above prior max 2 must prove done: {t5}");
}

#[test]
fn forget_fence_allows_clean_address_reuse_and_isolates_old_submit_generation() {
    // Round 3 item D: pruning `fence_signallers` when a fence is evicted/freed lets a newly
    // allocated fence at the same address start clean while isolating old submits by generation.
    let mut tr = Tracker::default();
    let q_a = 0x1000usize;
    let q_b = 0x2000usize;
    let reused_fence = 0xF500usize;
    begin_rec(&mut tr, 1, 0xA1, QueueKind::Direct, Origin::Title);
    begin_rec(&mut tr, 2, 0xB1, QueueKind::Compute, Origin::Title);

    // Old fence on q_a signalled to 5, then disqualified by CPU signal, then evicted/forgotten.
    submit(&mut tr, q_a, &[0xA1], 1.0, 1, &HashMap::new(), |_| {});
    signal(&mut tr, q_a, reused_fence, 5);
    tr.note_cpu_signal(reused_fence, 5);
    tr.forget_fence(reused_fence);

    // A brand-new fence allocated at the same address is signalled on q_b to 1 and completes:
    // - q_b's submit MUST be proven complete (not poisoned by old q_a / max=5 / cpu-signal).
    // - q_a's older submit (holding the old fence generation) MUST NOT be proven complete.
    submit(&mut tr, q_b, &[0xB1], 2.0, 2, &HashMap::new(), |_| {});
    signal(&mut tr, q_b, reused_fence, 1);
    let mut completed = HashMap::new();
    completed.insert(reused_fence, 1);

    let text = format_removal_report(&tr, &completed, "test", |s| Some((s, 0)), 64).join("\n");
    assert!(!text.contains("serial #2"), "new fence at reused address must prove q_b done: {text}");
    assert!(text.contains("serial #1"), "old submit must not match new fence generation: {text}");

    // Same-queue address reuse also isolates old submits by generation:
    let mut tr2 = Tracker::default();
    begin_rec(&mut tr2, 10, 0xC1, QueueKind::Direct, Origin::Title);
    submit(&mut tr2, q_a, &[0xC1], 1.0, 1, &HashMap::new(), |_| {});
    signal(&mut tr2, q_a, reused_fence, 1);
    tr2.forget_fence(reused_fence);
    signal(&mut tr2, q_a, reused_fence, 0);
    let text2 = format_removal_report(&tr2, &completed, "test", |s| Some((s, 0)), 64).join("\n");
    assert!(text2.contains("serial #10"), "old generation must not match new fence at same address on same queue: {text2}");

    // Bound check: inserting more than MAX_FENCE_SIGNALLERS distinct fences stays bounded.
    let mut tr_cap = Tracker::default();
    for i in 1..=(MAX_FENCE_SIGNALLERS + 64) {
        signal(&mut tr_cap, q_a, 0x10_0000 + i * 8, 1);
    }
    assert!(tr_cap.fence_signallers.len() <= MAX_FENCE_SIGNALLERS);
    assert!(tr_cap.fence_signaller_order.len() <= MAX_FENCE_SIGNALLERS * 2);
}

#[test]
fn completed_map_keyed_by_fence_and_gen_rejects_recycled_address() {
    // Round 4 item I: a completed value read for `(fence, g1)` before the address was recycled
    // must NOT satisfy a newer fence `(fence, g2)` at the same pointer address.
    let mut tr = Tracker::default();
    let q = 0x1000usize;
    let fence = 0xF600usize;
    let list_a = 0xA010usize;
    let list_b = 0xA020usize;
    begin_rec(&mut tr, 1, list_a, QueueKind::Direct, Origin::Title);
    begin_rec(&mut tr, 2, list_b, QueueKind::Direct, Origin::Title);

    let empty: HashMap<(usize, u64), u64> = HashMap::new();
    tr.record_submit(q, &[list_a], 1.0, 1, &empty, |_| {});
    signal(&mut tr, q, fence, 1);
    let pairs = tr.fences_to_check_for_resubmit(&[list_a]);
    assert_eq!(pairs.len(), 1);
    let (f_ptr, g1) = pairs[0];
    assert_eq!(f_ptr, fence);

    // While unlocked, old fence X is evicted and a brand-new fence Y lands at the same address.
    tr.forget_fence(fence);
    tr.record_submit(q, &[list_b], 2.0, 1, &empty, |_| {});
    signal(&mut tr, q, fence, 1);
    let g2 = tr.fence_signallers[&fence].gen;
    assert_ne!(g1, g2);

    // Passing X's stale completed value keyed by `(fence, g1)` must NOT prove Y (`g2`) done!
    let mut stale_completed: HashMap<(usize, u64), u64> = HashMap::new();
    stale_completed.insert((fence, g1), 10);
    let mut armed_with_stale = false;
    tr.record_submit(q, &[list_b], 3.0, 1, &stale_completed, |_| armed_with_stale = true);
    assert!(!armed_with_stale, "completed value for old gen g1 must not satisfy recycled fence gen g2");

    // Passing Y's own `(fence, g2) => 1` DOES prove Y's submits done.
    let mut fresh_completed: HashMap<(usize, u64), u64> = HashMap::new();
    fresh_completed.insert((fence, g2), 1);
    assert!(tr.queue_completed_up_to(q, &fresh_completed) >= 2);
}

#[test]
fn fences_eviction_forgets_fence_and_blocks_equal_or_lower_resignal_of_live_fence() {
    // Round 4 items K & H: run in an isolated child process with `UCL_SUBMIT_MARKERS=1` so the
    // real `gpu_history::fences::note_signal` eviction -> `submit_markers::forget_fence` wiring
    // and live `native_fence_completed` check run end to end.
    use std::mem::{offset_of, size_of};
    use super::super::gpu_history::fences;

    const CHILD: &str = "UCL_TEST_SUBMIT_MARKERS_FENCE_EVICTION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let exe = std::env::current_exe().expect("current_exe");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "hle::d3d12x::submit_markers::tests::fences_eviction_forgets_fence_and_blocks_equal_or_lower_resignal_of_live_fence",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_SUBMIT_MARKERS", "1")
            .output()
            .expect("spawn child test");
        assert!(
            out.status.success(),
            "child test failed ({}):\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        return;
    }

    assert!(on(), "child process must have UCL_SUBMIT_MARKERS=1 active");

    #[repr(C)]
    struct MockFence {
        vtable: *const usize,
        completed: AtomicU64,
    }
    static FORGOTTEN_BEFORE_RELEASE: AtomicBool = AtomicBool::new(false);
    static RELEASED_PTR: AtomicU64 = AtomicU64::new(0);
    unsafe extern "system" fn add_ref(_: *mut c_void) -> u32 { 2 }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let ptr = this as usize;
        RELEASED_PTR.store(ptr as u64, Ordering::Relaxed);
        let gone = with_state(|st| !st.fence_signallers.contains_key(&ptr));
        FORGOTTEN_BEFORE_RELEASE.store(gone, Ordering::Relaxed);
        1
    }
    unsafe extern "system" fn get_completed(this: *mut c_void) -> u64 {
        (*this.cast::<MockFence>()).completed.load(Ordering::Relaxed)
    }

    const SLOT: usize = offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / size_of::<usize>();
    let vtable = Box::leak(Box::new([0usize; SLOT + 1]));
    vtable[1] = add_ref as usize;
    vtable[2] = release as usize;
    vtable[SLOT] = get_completed as usize;
    let make_fence = |initial: u64| -> &'static MockFence {
        Box::leak(Box::new(MockFence {
            vtable: vtable.as_ptr(),
            completed: AtomicU64::new(initial),
        }))
    };

    let q = 0x7000usize;
    let list1 = 0xA100usize;
    let list2 = 0xA200usize;
    with_state(|st| {
        begin_rec(st, 1, list1, QueueKind::Direct, Origin::Title);
        begin_rec(st, 2, list2, QueueKind::Direct, Origin::Title);
    });

    // 1. Track `oldest` through both FENCES and submit_markers, then complete it at value 5.
    let oldest_obj = make_fence(0);
    let oldest = std::ptr::from_ref(oldest_obj) as *mut c_void;
    before_execute(q, &[list1], 1.0, 1);
    fences::note_signal(q, oldest, 5, 0.0);
    note_queue_signal(q, oldest, 5);
    assert!(with_state(|st| st.fence_signallers.contains_key(&(oldest as usize))));

    oldest_obj.completed.store(5, Ordering::Relaxed);
    fences::sample(1.0);

    // 2. Fill FENCES to MOST with completed fences and insert one more to evict `oldest`.
    for i in 1..fences::MOST {
        let f = make_fence(1);
        fences::note_signal(q, std::ptr::from_ref(f) as *mut c_void, 1, i as f64);
    }
    let now = fences::MOST as f64;
    fences::sample(now);
    let incoming = make_fence(0);
    fences::note_signal(q, std::ptr::from_ref(incoming) as *mut c_void, 1, now + 1.0);

    // Finding K: FENCES eviction must have called forget_fence(oldest) BEFORE releasing oldest.
    assert_eq!(RELEASED_PTR.load(Ordering::Relaxed), oldest as u64);
    assert!(FORGOTTEN_BEFORE_RELEASE.load(Ordering::Relaxed), "forget_fence must run before Release");
    assert!(with_state(|st| !st.fence_signallers.contains_key(&(oldest as usize))));

    // 3. Finding H: title still owns `oldest` (live completed value is ALREADY 5). Submitting
    // new unfinished work `list2` and re-signalling `oldest` at equal (5) or lower (3) must NOT
    // attach as a completion proof or advance `retired_up_to` past `list2`!
    before_execute(q, &[list2], now + 2.0, 1);
    fences::note_signal(q, oldest, 5, now + 2.1);
    note_queue_signal(q, oldest, 5);
    fences::note_signal(q, oldest, 3, now + 2.2);
    note_queue_signal(q, oldest, 3);

    // Resubmitting `list2` through `before_execute` must treat it as overlapped (not retired).
    before_execute(q, &[list2], now + 2.3, 1);
    let (retired_after_eq, text_after_eq) = with_state(|st| {
        let retired = st.queues[&q].retired_up_to;
        let done = fences::completed_snapshot();
        let text = format_removal_report(st, &done, "test", |s| Some((s, 0)), 64).join("\n");
        (retired, text)
    });
    assert!(retired_after_eq < 2, "equal/lower resignal of evicted live fence must not advance retired_up_to: {retired_after_eq}");
    assert!(
        text_after_eq.contains("serial #2") && text_after_eq.contains("ambiguous"),
        "list2 must stay unfinished/ambiguous after equal/lower resignal: {text_after_eq}"
    );

    // 4. A later strictly higher signal (6 > live 5) on `oldest` DOES prove completion once reached.
    fences::note_signal(q, oldest, 6, now + 3.0);
    note_queue_signal(q, oldest, 6);
    oldest_obj.completed.store(6, Ordering::Relaxed);
    fences::sample(now + 3.1);
    let text_after_higher = with_state(|st| {
        let done = fences::completed_snapshot();
        format_removal_report(st, &done, "test", |s| Some((s, 0)), 64).join("\n")
    });
    assert!(
        text_after_higher.contains("no unfinished submits"),
        "strictly higher signal (6 > 5) after eviction must prove completion: {text_after_higher}"
    );
}

#[test]
fn gpu_marker_in_and_out_write_both_words() {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory4, DXGI_ADAPTER_FLAG_SOFTWARE};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        let mut chosen: Option<ID3D12Device> = None;
        let mut idx = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(idx) {
            idx += 1;
            let Ok(desc) = adapter.GetDesc1() else { continue };
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                continue;
            }
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0, &mut dev).is_ok() {
                chosen = dev;
                break;
            }
        }
        let Some(dev) = chosen else {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };

        // Check whether this hardware device implements OpenExistingHeapFromAddress so a broken
        // CreatePlacedResource / missing ALLOW_CROSS_ADAPTER cannot silently pass via READBACK.
        let open_existing_supported = dev.cast::<ID3D12Device3>().ok().is_some_and(|dev3| {
            let page = VirtualAlloc(std::ptr::null(), RING_BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if page.is_null() {
                return false;
            }
            let res = dev3.OpenExistingHeapFromAddress::<ID3D12Heap>(page);
            let ok = res.is_ok();
            drop(res);
            let start = Instant::now();
            let mut freed = VirtualFree(page, 0, MEM_RELEASE);
            while freed == 0 && start.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(5));
                freed = VirtualFree(page, 0, MEM_RELEASE);
            }
            ok
        });

        let Some(ring) = MarkerRing::create(&dev, false) else {
            panic!("MarkerRing::create failed on hardware D3D12 device");
        };
        if open_existing_supported {
            assert_eq!(
                ring.backing,
                RingBacking::OpenExistingHeap,
                "OpenExistingHeapFromAddress is supported on this GPU, so MarkerRing must not silently fall back to READBACK",
            );
        }

        // Test DIRECT, COMPUTE, and COPY queues to verify IN/OUT marker writes with no explicit
        // barriers. Note: we intentionally do not call `ID3D12Debug::EnableDebugLayer()` here
        // because it is process-global in D3D12 and interferes with concurrent GPU tests running
        // in the same `--test-threads=8` test binary.
        for (k, ty) in [
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            D3D12_COMMAND_LIST_TYPE_COPY,
        ]
        .into_iter()
        .enumerate()
        {
            let serial = 0x1234_0001u32 + k as u32;
            ring.arm_slot(serial);
            assert_eq!(ring.read_slot_rpm(serial), Some((0, 0)));

            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() })
                .expect("CreateCommandQueue");
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).expect("CreateCommandList");

            let (in_va, out_va) = ring.slot_gpu_vas(serial);
            let ei_va = ring.slot_ei_ord_va(serial);
            assert!(
                super::super::list_x::write_marker_mode(
                    list.as_raw(),
                    in_va,
                    serial,
                    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
                ),
                "write_marker_mode IN failed for {ty:?}"
            );
            assert!(
                super::super::list_x::write_marker_mode(
                    list.as_raw(),
                    ei_va,
                    42,
                    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
                ),
                "write_marker_mode ei_ord failed for {ty:?}"
            );
            assert!(
                super::super::list_x::write_marker_mode(
                    list.as_raw(),
                    out_va,
                    serial,
                    D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
                ),
                "write_marker_mode OUT failed for {ty:?}"
            );
            list.Close().expect("Close");

            let cmd: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            queue.Signal(&fence, 1).expect("Signal");
            crate::gpu::fence::wait(&fence, 1, &dev, None, 5000).expect("fence wait");

            assert_eq!(
                ring.read_slot_full_rpm(serial),
                Some((serial, serial, 42)),
                "expected IN, OUT, and ei_ord words written for {ty:?} (backing: {:?})",
                ring.backing
            );

            // Re-arming for a second execution must reset IN, OUT, and ei_ord back to 0.
            ring.arm_slot(serial);
            assert_eq!(ring.read_slot_full_rpm(serial), Some((0, 0, 0)));
        }

        ring.destroy();
    }
}

fn poke_u32(slot: &mut [u8; super::super::dred::probe::SLOT_BYTES], off: usize, v: u32) {
    slot[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn poke_u32s(slot: &mut [u8; super::super::dred::probe::SLOT_BYTES], off: usize, vals: &[u32]) {
    for (i, &v) in vals.iter().enumerate() {
        poke_u32(slot, off + 4 * i, v);
    }
}

fn test_ei_note(seq: u64) -> Arc<super::super::dred::EiNote> {
    let p = super::super::dred::probe::Probe {
        seq,
        cmds: [0, u32::MAX, u32::MAX, u32::MAX],
        max: 1,
        cap: 100,
        split: 1,
        region: 1024 * 100,
        record_bytes: 1024,
        max_vertices: 128,
        vert_dwords: 20,
        max_primitives: 128,
        vertices: 0,
        last: 0,
        cpu_groups: Some([1, 1, 1]),
        cpu_stale: false,
        has_count: false,
        predicated: false,
        arg_ops: 6,
        rec_ops: 7,
    };
    Arc::new(super::super::dred::EiNote {
        kind: "two-pass compute",
        k: 0,
        max: 1,
        probe: Some(p),
        ..Default::default()
    })
}

fn sane_probe_slot(seq: u64) -> [u8; super::super::dred::probe::SLOT_BYTES] {
    use super::super::dred::probe::*;
    let mut slot = slot_image();
    poke_u32(
        &mut slot,
        RECORDED_AT,
        R_TITLE | R_COMPUTE | R_MESH | R_ARGS_STAMP | R_REC0 | R_PRIMS | R_RECL | R_RECCAP | R_RECS_STAMP,
    );
    slot[SEQ_AT..SEQ_AT + 8].copy_from_slice(&seq.to_le_bytes());
    poke_u32(&mut slot, ARGS_DONE_AT, seq as u32);
    poke_u32(&mut slot, RECS_DONE_AT, seq as u32);
    poke_u32s(&mut slot, TITLE_AT, &[1, 1, 1]);
    poke_u32s(&mut slot, COMPUTE_AT, &[1, 1, 1]);
    poke_u32s(&mut slot, MESH_AT, &[1, 1, 1]);
    poke_u32s(&mut slot, REC0_AT, &[10, 4, 0, 0]);
    poke_u32s(&mut slot, PRIMS_AT, &[0 | (1 << 10) | (2 << 20), 0, 0, 0]);
    poke_u32s(&mut slot, RECL_AT, &[10, 4, 0, 0]);
    poke_u32s(&mut slot, RECCAP_AT, &[10, 4, 0, 0]);
    slot
}

#[test]
fn no_breadcrumb_ei_single_exec_verdicts_and_unstarted_list() {
    use super::super::dred::probe::*;
    let mut tr = Tracker::default();
    let completed = HashMap::new();
    let queue = 0x9000usize;

    // List A entered (IN=yes OUT=no) with 3 probed EIs:
    //  #1: args + records stamped and sane -> SANE
    //  #2: args stamped with compute groups > cap, recs not stamped -> bad args verdict (not SANE)
    //  #3: neither stamp written (GPU stopped before it) -> NO VERDICT
    let list_a = 0xA000usize;
    begin_rec(&mut tr, 10, list_a, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(10);
    tr.attach_ei_probe(list_a, test_ei_note(1));
    tr.attach_ei_probe(list_a, test_ei_note(2));
    tr.attach_ei_probe(list_a, test_ei_note(3));
    tr.set_marker_out(10);

    // List B never entered (IN=no OUT=no) -> must return NO VERDICT even if probe slot has bytes.
    let list_b = 0xB000usize;
    begin_rec(&mut tr, 11, list_b, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(11);
    tr.attach_ei_probe(list_b, test_ei_note(4));
    tr.set_marker_out(11);

    submit(&mut tr, queue, &[list_a, list_b], 1.0, 1, &completed, |_| {});

    let marker_slots = mk_slots(&[(10, (10, 0)), (11, (0, 0))]);
    let probes = collect_unfinished_ei_probes(
        &tr,
        &completed,
        |s| marker_slots.get(&s).copied(),
        64,
    );
    assert_eq!(probes.len(), 4);

    let slot1 = sane_probe_slot(1);
    let mut slot2 = sane_probe_slot(2);
    poke_u32(&mut slot2, RECS_DONE_AT, NOT_WRITTEN);
    poke_u32s(&mut slot2, TITLE_AT, &[200, 1, 1]);
    poke_u32s(&mut slot2, COMPUTE_AT, &[200, 1, 1]);
    poke_u32s(&mut slot2, MESH_AT, &[200, 1, 1]);
    let mut slot3 = slot_image();
    poke_u32(&mut slot3, RECORDED_AT, R_TITLE | R_COMPUTE | R_MESH | R_ARGS_STAMP | R_REC0 | R_RECS_STAMP);
    slot3[SEQ_AT..SEQ_AT + 8].copy_from_slice(&3u64.to_le_bytes());
    let slot4 = sane_probe_slot(4);

    let probe_slots: HashMap<u64, [u8; SLOT_BYTES]> =
        [(1, slot1), (2, slot2), (3, slot3), (4, slot4)].into_iter().collect();
    let lines = super::super::real::format_no_breadcrumb_ei_probes(
        &probes,
        |seq| SlotRead::Bytes(Box::new(probe_slots[&seq])),
        4,
    );
    assert_eq!(lines.len(), 8, "{lines:#?}");
    assert!(lines[1].contains("EI probe #1 EI 1/3") && lines[1].contains("verdict: SANE"), "{}", lines[1]);
    assert!(
        lines[2].contains("EI probe #2 EI 2/3")
            && !lines[2].contains("verdict: SANE")
            && !lines[2].contains("NO VERDICT"),
        "{}",
        lines[2]
    );
    assert!(lines[3].contains("EI probe #3 EI 3/3") && lines[3].contains("NO VERDICT"), "{}", lines[3]);
    assert!(lines[4].contains("EI probe #4 EI 1/1") && lines[4].contains("NO VERDICT"), "{}", lines[4]);
    assert!(!lines[4].contains("verdict: SANE"), "{}", lines[4]);
    assert!(lines[5].contains("IN-without-OUT boundary") && lines[5].contains("serial #10"), "{}", lines[5]);
    assert!(lines[6].contains("last stamped: none"), "{}", lines[6]);
    assert!(lines[7].contains("first unstamped: EI 1/3"), "{}", lines[7]);

    // If the marker ring slot read fails (`None`), `marker_state` stays `RingUnavailable` rather
    // than turning into `IN=no OUT=no`, so a stamped probe on list A is still judged (`SANE`).
    let probes_unreadable = collect_unfinished_ei_probes(&tr, &completed, |_| None, 64);
    assert_eq!(probes_unreadable[0].marker_state, MarkerState::RingUnavailable);
    let lines_unreadable = super::super::real::format_no_breadcrumb_ei_probes(
        &probes_unreadable[..1],
        |seq| SlotRead::Bytes(Box::new(probe_slots[&seq])),
        4,
    );
    assert!(lines_unreadable[1].contains("verdict: SANE"), "{}", lines_unreadable[1]);
}

#[test]
fn no_breadcrumb_ei_resubmitted_earlier_execution_is_ambiguous() {
    // Deterministic no-GPU test required by 0590/0591 item 2:
    // Execution 1 wrote the EI probe and retired by fence.
    // Execution 2 of the identical recording entered (IN=yes OUT=no) but did not reach the EI.
    // Report must NOT present execution 1's bytes as execution 2's; must report ambiguous.
    use super::super::dred::probe::SlotRead;
    let mut tr = Tracker::default();
    let mut slot_mem: HashMap<usize, (u32, u32)> = HashMap::new();
    let mut completed = HashMap::new();
    let queue = 0x9000usize;
    let fence = 0xF000usize;
    let list = 0x5c44_ab30usize;
    let serial = 55u32;

    begin_rec(&mut tr, serial, list, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(serial);
    tr.attach_ei_probe(list, test_ei_note(7));
    tr.set_marker_out(serial);

    // Execution 1 submits, writes both list markers AND probe slot #7, then retires by fence.
    submit(&mut tr, queue, &[list], 1.0, 1, &completed, |s| {
        slot_mem.insert(slot_of(s), (0, 0));
    });
    signal(&mut tr, queue, fence, 1);
    slot_mem.insert(slot_of(serial), (serial, serial));
    let exec1_probe_bytes = sane_probe_slot(7);
    completed.insert(fence, 1);

    // Execution 2 submits, arms list markers to (0, 0), enters list (IN=yes, OUT=no), stops
    // before reaching the EI (probe slot #7 still contains execution 1's valid bytes).
    submit(&mut tr, queue, &[list], 2.0, 1, &completed, |s| {
        slot_mem.insert(slot_of(s), (0, 0));
    });
    signal(&mut tr, queue, fence, 2);
    slot_mem.insert(slot_of(serial), (serial, 0));

    let probes = collect_unfinished_ei_probes(
        &tr,
        &completed,
        |s| slot_mem.get(&slot_of(s)).copied(),
        64,
    );
    assert_eq!(probes.len(), 1);
    assert_eq!(probes[0].ambiguous, Some("ambiguous (earlier execution)"));

    let lines = super::super::real::format_no_breadcrumb_ei_probes(
        &probes,
        |_| SlotRead::Bytes(Box::new(exec1_probe_bytes)),
        7,
    );
    let text = lines.join("\n");
    assert!(text.contains("ambiguous (earlier execution)"), "{text}");
    assert!(!text.contains("verdict:"), "must not judge execution 1 bytes as execution 2: {text}");
    assert!(!text.contains("SANE"), "must not report SANE from execution 1: {text}");
    assert!(!text.contains("cmd 0:"), "must not present execution 1 bytes: {text}");
}

#[test]
fn no_breadcrumb_ei_overlapped_rearm_is_ambiguous() {
    // Two unfinished executions of the same recording (and after exec 1 retires) report ambiguous.
    use super::super::dred::probe::SlotRead;
    let mut tr = Tracker::default();
    let completed = HashMap::new();
    let queue = 0x9000usize;
    let fence = 0xF000usize;
    let list = 0x5c44_ab30usize;
    let serial = 66u32;

    begin_rec(&mut tr, serial, list, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(serial);
    tr.attach_ei_probe(list, test_ei_note(9));
    tr.set_marker_out(serial);

    submit(&mut tr, queue, &[list], 1.0, 1, &completed, |_| {});
    signal(&mut tr, queue, fence, 1);
    submit(&mut tr, queue, &[list], 1.5, 1, &completed, |_| {});
    signal(&mut tr, queue, fence, 2);

    let probes = collect_unfinished_ei_probes(&tr, &completed, |_| Some((serial, serial)), 64);
    assert_eq!(probes.len(), 2);
    let lines = super::super::real::format_no_breadcrumb_ei_probes(
        &probes,
        |_| SlotRead::Bytes(Box::new(sane_probe_slot(9))),
        9,
    );
    let text = lines.join("\n");
    assert_eq!(
        text.matches("ambiguous (re-armed while an earlier execution was in flight)").count(),
        2,
        "{text}"
    );
    assert!(!text.contains("verdict:"), "{text}");

    // After exec 1 retires, exec 2 still reports ambiguous (latched at re-arm).
    let mut after = HashMap::new();
    after.insert(fence, 1);
    let probes2 = collect_unfinished_ei_probes(&tr, &after, |_| Some((serial, serial)), 64);
    assert_eq!(probes2.len(), 1);
    let lines2 = super::super::real::format_no_breadcrumb_ei_probes(
        &probes2,
        |_| SlotRead::Bytes(Box::new(sane_probe_slot(9))),
        9,
    );
    let text2 = lines2.join("\n");
    assert!(text2.contains("ambiguous (re-armed while an earlier execution was in flight)"), "{text2}");
    assert!(!text2.contains("verdict:"), "{text2}");
}

#[test]
fn in_without_out_list_is_uncapped_past_64_and_names_boundary_pass_pso_root_args() {
    use super::super::dred::probe::*;
    let mut tr = Tracker::default();
    let completed = HashMap::new();
    let q_other = 0x1000usize;
    let q_suspect = 0x5565_50e0usize;

    // An earlier queue (lower address in BTreeMap) has 10 IN=no OUT=no probes; must NOT starve the
    // IN=yes OUT=no suspect list on q_suspect.
    let list_other = 0x1111usize;
    begin_rec(&mut tr, 5, list_other, QueueKind::Compute, Origin::Title);
    tr.set_marker_in(5);
    for seq in 1..=10u64 {
        tr.attach_ei_probe(list_other, test_ei_note(seq));
    }
    tr.set_marker_out(5);
    submit(&mut tr, q_other, &[list_other], 1.0, 1, &completed, |_| {});

    // Suspect list has 85 probes (> MAX_UNFINISHED_EI_PROBES = 64).
    let list_s = 0x8bf1_499f0usize;
    let serial_s = 73746u32;
    begin_rec(&mut tr, serial_s, list_s, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(serial_s);
    for i in 1..=85u64 {
        let seq = 100 + i;
        let mut note = (*test_ei_note(seq)).clone();
        note.title_pso = 0xA000 + i as usize;
        note.mesh_pso = 0xB000 + i as usize;
        note.compute_pso = 0xC000 + i as usize;
        note.pso_label = Some(format!("ms {:016x} ps {:016x}", i, i + 1000));
        note.root_args = Some(format!("p0:tbl={:#x} p1:va={:#x}", i * 16, 0x1300_0000 + i * 256));
        tr.attach_ei_probe(list_s, Arc::new(note));
    }
    tr.set_marker_out(serial_s);
    submit(&mut tr, q_suspect, &[list_s], 2.0, 1, &completed, |_| {});

    let marker_slots = mk_slots(&[(5, (0, 0)), (serial_s, (serial_s, 0))]);
    let probes = collect_unfinished_ei_probes(
        &tr,
        &completed,
        |s| marker_slots.get(&s).copied(),
        64,
    );
    assert_eq!(probes.len(), 85, "IN=yes OUT=no list with 85 probes must not be capped at 64");
    assert_eq!(probes[0].ordinal, 1);
    assert_eq!(probes[0].total_in_list, 85);
    assert_eq!(probes[84].ordinal, 85);
    assert_eq!(probes[84].total_in_list, 85);

    // Probes 1..=68 completed mesh; probe 69 completed records but stalled in pass-through mesh;
    // probes 70..=85 never reached args stamp.
    let mut slots: HashMap<u64, [u8; SLOT_BYTES]> = HashMap::new();
    for i in 1..=85u64 {
        let seq = 100 + i;
        let mut s = sane_probe_slot(seq);
        let rec = u32::from_le_bytes(s[RECORDED_AT..RECORDED_AT + 4].try_into().unwrap()) | R_MESH_STAMP;
        poke_u32(&mut s, RECORDED_AT, rec);
        if i <= 68 {
            poke_u32(&mut s, MESH_DONE_AT, seq as u32);
        } else if i == 69 {
            poke_u32(&mut s, MESH_DONE_AT, NOT_WRITTEN);
        } else {
            poke_u32(&mut s, ARGS_DONE_AT, NOT_WRITTEN);
            poke_u32(&mut s, RECS_DONE_AT, NOT_WRITTEN);
            poke_u32(&mut s, MESH_DONE_AT, NOT_WRITTEN);
        }
        slots.insert(seq, s);
    }

    let lines = super::super::real::format_no_breadcrumb_ei_probes(
        &probes,
        |seq| SlotRead::Bytes(Box::new(slots[&seq])),
        185,
    );
    let text = lines.join("\n");
    assert!(text.contains("EI probe #168 EI 68/85") && text.contains("; mesh done;"), "{text}");
    assert!(text.contains("EI probe #169 EI 69/85") && text.contains("; mesh not done;"), "{text}");
    assert!(text.contains("EI probe #185 EI 85/85"), "{text}");
    assert!(text.contains("68/85 mesh-stamped"), "{text}");
    assert!(
        text.contains("last stamped: EI 68/85 (probe #168) pass=two-pass mesh done; pso title=0xa044 mesh=0xb044 compute=0xc044"),
        "{text}"
    );
    assert!(
        text.contains("first unstamped: EI 69/85 (probe #169) pass=two-pass mesh [args done, recs done, mesh not done]; pso title=0xa045 mesh=0xb045 compute=0xc045 (ms 0000000000000045 ps 000000000000042d); root_args=[p0:tbl=0x450 p1:va=0x13004500]"),
        "{text}"
    );
}

#[test]
fn sampler_picks_oldest_unfinished_list_and_respects_repeated_exec_ambiguity() {
    let mut tr = Tracker::default();
    let mut completed = HashMap::new();
    let q = 0x5565_50e0usize;
    let fence = 0xF001usize;

    // Multi-list submit: list0 completed (IN=yes OUT=yes), list1 active (IN=yes OUT=no, 4 probes, 2 stamped).
    let l0 = 0xA000usize;
    let l1 = 0xA010usize;
    begin_rec(&mut tr, 10, l0, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(10);
    tr.set_marker_out(10);
    begin_rec(&mut tr, 11, l1, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(11);
    for seq in 1..=4u64 {
        tr.attach_ei_probe(l1, test_ei_note(seq));
    }
    tr.set_marker_out(11);
    submit(&mut tr, q, &[l0, l1], 1.0, 1, &completed, |_| {});
    signal(&mut tr, q, fence, 1);

    let markers = mk_slots(&[(10, (10, 10)), (11, (11, 0))]);
    let samples = sample_oldest_unfinished_with(
        &tr,
        &completed,
        |s| markers.get(&s).copied(),
        |seq| seq <= 2,
    );
    assert_eq!(
        samples,
        vec![QueueProgressSample {
            queue: q,
            submit_seq: 1,
            serial: 11,
            in_seen: true,
            ei_stamped: 2,
            ei_total: 4,
            ei_seen_total: 4,
            ei_ambiguous: false,
        }]
    );

    // Retire submit 1 and resubmit list1 (multi_exec): sampler must NOT count exec 1's EI stamps.
    completed.insert(fence, 1);
    submit(&mut tr, q, &[l1], 2.0, 1, &completed, |_| {});
    let samples2 = sample_oldest_unfinished_with(
        &tr,
        &completed,
        |s| markers.get(&s).copied(),
        |_| true,
    );
    assert_eq!(
        samples2,
        vec![QueueProgressSample {
            queue: q,
            submit_seq: 2,
            serial: 11,
            in_seen: true,
            ei_stamped: 0,
            ei_total: 4,
            ei_seen_total: 4,
            ei_ambiguous: true,
        }]
    );
}

#[test]
fn attach_ei_probe_dedups_per_seq_and_reports_tail_truncation_past_cap() {
    use super::super::dred::probe::*;
    let mut tr = Tracker::default();
    let completed = HashMap::new();
    let q = 0x5565_50e0usize;
    let list = 0x8bf1_499f0usize;
    let serial = 73750u32;

    begin_rec(&mut tr, serial, list, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(serial);
    // Attach 270 distinct two-pass EIs, each emitting 4 notes (compute k=0, mesh k=0, compute k=1,
    // mesh k=1) sharing the same probe seq (1080 notes total). Dedup at attach time must retain
    // all 256 distinct EIs up to MAX_EI_PROBES_PER_LIST and report 270 seen (14 tail EIs dropped).
    let total_eis = MAX_EI_PROBES_PER_LIST + 14;
    for i in 1..=(total_eis as u64) {
        for (kind, k) in [
            ("two-pass compute", 0u32),
            ("two-pass mesh", 0u32),
            ("two-pass compute", 1u32),
            ("two-pass mesh", 1u32),
        ] {
            let mut note = (*test_ei_note(i)).clone();
            note.kind = kind;
            note.k = k;
            note.max = 2;
            tr.attach_ei_probe(list, Arc::new(note));
        }
    }
    tr.set_marker_out(serial);
    submit(&mut tr, q, &[list], 1.0, 1, &completed, |_| {});

    let markers = mk_slots(&[(serial, (serial, 0))]);
    let probes = collect_unfinished_ei_probes(&tr, &completed, |s| markers.get(&s).copied(), 64);
    assert_eq!(probes.len(), MAX_EI_PROBES_PER_LIST);
    assert_eq!(probes[0].total_in_list, MAX_EI_PROBES_PER_LIST);
    assert_eq!(probes[0].probes_seen_in_list, total_eis);

    // Every retained probe (1..=256) is mesh-stamped; boundary MUST NOT falsely say
    // "first unstamped: none (all 256/256 ...)" because 14 tail EIs were dropped.
    let mut slots: HashMap<u64, [u8; SLOT_BYTES]> = HashMap::new();
    for i in 1..=(MAX_EI_PROBES_PER_LIST as u64) {
        let mut s = sane_probe_slot(i);
        let rec = u32::from_le_bytes(s[RECORDED_AT..RECORDED_AT + 4].try_into().unwrap()) | R_MESH_STAMP;
        poke_u32(&mut s, RECORDED_AT, rec);
        poke_u32(&mut s, MESH_DONE_AT, i as u32);
        slots.insert(i, s);
    }
    let lines = super::super::real::format_no_breadcrumb_ei_probes(
        &probes,
        |seq| SlotRead::Bytes(Box::new(slots[&seq])),
        total_eis as u64,
    );
    let text = lines.join("\n");
    assert!(
        text.contains("256/256 mesh-stamped (256 of 270 EIs probed (tail dropped))"),
        "{text}"
    );
    assert!(
        text.contains("first unstamped: unknown (256 of 270 EIs probed (tail dropped): GPU may be in dropped EIs 257..=270)"),
        "{text}"
    );
    assert!(!text.contains("first unstamped: none"), "{text}");

    // Sampler also reports ei_total=256 and ei_seen_total=270 so gpu-history prints tail dropped.
    let samples = sample_oldest_unfinished_with(
        &tr,
        &completed,
        |s| markers.get(&s).copied(),
        |_| true,
    );
    assert_eq!(
        samples,
        vec![QueueProgressSample {
            queue: q,
            submit_seq: 1,
            serial,
            in_seen: true,
            ei_stamped: MAX_EI_PROBES_PER_LIST as u32,
            ei_total: MAX_EI_PROBES_PER_LIST as u32,
            ei_seen_total: total_eis as u32,
            ei_ambiguous: false,
        }]
    );
}

#[test]
fn sampler_skips_ambiguous_slot_reused_and_unreadable_entries_to_find_active_in_without_out() {
    let mut tr = Tracker::default();
    let completed = HashMap::new();
    let q = 0x5565_50e0usize;

    // 1. Ambiguous (overlapped duplicate serial) entry before an IN=yes OUT=no list.
    let l_amb = 0xA001usize;
    let l_reused = 0xA002usize;
    let l_unavail = 0xA003usize;
    let l_active = 0xA004usize;
    begin_rec(&mut tr, 20, l_amb, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(20);
    tr.set_marker_out(20);
    begin_rec(&mut tr, 21, l_reused, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(21);
    tr.set_marker_out(21);
    begin_rec(&mut tr, 22, l_unavail, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(22);
    tr.set_marker_out(22);
    begin_rec(&mut tr, 23, l_active, QueueKind::Direct, Origin::Title);
    tr.set_marker_in(23);
    for seq in 1..=3u64 {
        tr.attach_ei_probe(l_active, test_ei_note(seq));
    }
    tr.set_marker_out(23);

    // Submit l_amb twice (makes serial #20 Ambiguous via unfinished_counts > 1), followed by
    // l_reused (#21 -> SlotReused via foreign marker word), l_unavail (#22 -> RingUnavailable via
    // None), and l_active (#23 -> IN=yes OUT=no with 2/3 stamped).
    submit(&mut tr, q, &[l_amb, l_amb, l_reused, l_unavail, l_active], 1.0, 1, &completed, |_| {});

    let samples = sample_oldest_unfinished_with(
        &tr,
        &completed,
        |s| match s {
            21 => Some((999, 0)), // SlotReused
            22 => None,           // RingUnavailable
            23 => Some((23, 0)),  // IN=yes OUT=no
            _ => Some((s, 0)),
        },
        |seq| seq <= 2,
    );
    assert_eq!(
        samples,
        vec![QueueProgressSample {
            queue: q,
            submit_seq: 1,
            serial: 23,
            in_seen: true,
            ei_stamped: 2,
            ei_total: 3,
            ei_seen_total: 3,
            ei_ambiguous: false,
        }]
    );
}

#[test]
fn compute_ei_stamp_tracks_in_without_out_resubmit_and_cap() {
    let mut tr = Tracker::default();
    let mut completed = HashMap::new();
    let q = 0x5565_50e0usize;
    let fence = 0xF700usize;

    let meta = |kind: &'static str, pso: usize, cs_hash: u64, pieces: u32, rounds: u32, args_va: u64| ComputeEiMeta {
        kind,
        pso,
        cs_hash,
        pieces,
        rounds,
        has_whole: false,
        max_count: 1,
        has_count_buf: false,
        args_va,
    };

    // List A (IN=yes OUT=no): 3 compute EIs, GPU stamped ei_ord=2 -> current=#2, next=#3.
    let list_a = 0x55e8_29d0usize;
    begin_rec(&mut tr, 30, list_a, QueueKind::Direct, Origin::Title);
    assert_eq!(tr.record_compute_ei(list_a, meta("dispatch chain", 0x100, 0xaaa, 7, 16, 0x1000)), Some((30, 1)));
    assert_eq!(tr.record_compute_ei(list_a, meta("dispatch chain", 0x200, 0xbbb, 5, 16, 0x2000)), Some((30, 2)));
    assert_eq!(tr.record_compute_ei(list_a, meta("translated", 0x300, 0xccc, 0, 0, 0x3000)), Some((30, 3)));

    // List B (IN=yes OUT=no): 2 compute EIs, GPU stamped ei_ord=0 (before EI #1).
    let list_b = 0x55e8_29e0usize;
    begin_rec(&mut tr, 31, list_b, QueueKind::Compute, Origin::Title);
    assert_eq!(tr.record_compute_ei(list_b, meta("translated", 0x400, 0xddd, 0, 0, 0x4000)), Some((31, 1)));
    assert_eq!(tr.record_compute_ei(list_b, meta("clamped", 0x500, 0xeee, 0, 0, 0x5000)), Some((31, 2)));

    // List C (IN=yes OUT=yes -> completed), List D (IN=no OUT=no -> not started), and List F
    // (overlapped duplicate serial in same batch -> ambiguous) must be excluded.
    let list_c = 0x55e8_29f0usize;
    let list_d = 0x55e8_2a00usize;
    let list_f = 0x55e8_2a20usize;
    begin_rec(&mut tr, 32, list_c, QueueKind::Direct, Origin::Title);
    assert_eq!(tr.record_compute_ei(list_c, meta("translated", 0x600, 0xfff, 0, 0, 0x6000)), Some((32, 1)));
    begin_rec(&mut tr, 33, list_d, QueueKind::Direct, Origin::Title);
    assert_eq!(tr.record_compute_ei(list_d, meta("translated", 0x700, 0x111, 0, 0, 0x7000)), Some((33, 1)));
    begin_rec(&mut tr, 35, list_f, QueueKind::Direct, Origin::Title);
    assert_eq!(tr.record_compute_ei(list_f, meta("translated", 0x900, 0x222, 0, 0, 0x9000)), Some((35, 1)));

    // List E (IN=yes OUT=no): exceeds MAX_COMPUTE_EIS_PER_LIST cap by 5 entries.
    let list_e = 0x55e8_2a10usize;
    begin_rec(&mut tr, 34, list_e, QueueKind::Direct, Origin::Title);
    for i in 1..=(MAX_COMPUTE_EIS_PER_LIST as u32 + 5) {
        assert_eq!(
            tr.record_compute_ei(list_e, meta("dispatch chain", 0x800, u64::from(i), 3, 16, u64::from(i) * 16)),
            Some((34, i)),
        );
    }

    submit(&mut tr, q, &[list_c, list_a, list_b, list_d, list_e, list_f, list_f], 1.0, 1, &completed, |_| {});
    signal(&mut tr, q, fence, 1);

    let got = collect_unfinished_compute_eis(&tr, &completed, |s| match s {
        30 => Some((30, 0, 2)),
        31 => Some((31, 0, 0)),
        32 => Some((32, 32, 1)),
        33 => Some((0, 0, 0)),
        34 => Some((34, 0, MAX_COMPUTE_EIS_PER_LIST as u32 + 2)),
        35 => Some((35, 0, 1)),
        _ => None,
    });
    assert_eq!(got.len(), 3, "only IN=yes OUT=no lists with compute EIs: {got:#?}");

    assert_eq!(got[0].serial, 30);
    assert_eq!(got[0].stamped_ord, 2);
    assert_eq!(got[0].total_recorded, 3);
    assert_eq!(got[0].current.unwrap().cs_hash, 0xbbb);
    assert_eq!(got[0].current.unwrap().pieces, 5);
    assert_eq!(got[0].next.unwrap().ord, 3);
    assert_eq!(got[0].next.unwrap().kind, "translated");

    assert_eq!(got[1].serial, 31);
    assert_eq!(got[1].stamped_ord, 0);
    assert_eq!(got[1].current, None);
    assert_eq!(got[1].next.unwrap().ord, 1);

    assert_eq!(got[2].serial, 34);
    assert_eq!(got[2].retained_count, MAX_COMPUTE_EIS_PER_LIST);
    assert_eq!(got[2].total_recorded, MAX_COMPUTE_EIS_PER_LIST as u32 + 5);
    assert_eq!(got[2].current, None);
    assert_eq!(got[2].next, None);

    // Clean resubmit after fence retirement re-arms ei_ord cleanly and stays observable.
    completed.insert(fence, 1);
    submit(&mut tr, q, &[list_a], 2.0, 1, &completed, |_| {});
    let got2 = collect_unfinished_compute_eis(&tr, &completed, |s| (s == 30).then_some((30, 0, 3)));
    assert_eq!(got2.len(), 1);
    assert_eq!(got2[0].submit_seq, 2);
    assert_eq!(got2[0].stamped_ord, 3);
    assert_eq!(got2[0].current.unwrap().ord, 3);
    assert_eq!(got2[0].next, None);
}

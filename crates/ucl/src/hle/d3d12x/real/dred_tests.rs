#![cfg(feature = "t-d3d12x-real")]
use super::*;

#[test]
fn a_dred_fault_only_names_a_materialized_window() {
    const WINDOW: u64 = 0x1_0000_0000;
    let mut windows = [0; 11];
    windows[3] = 2 * WINDOW;
    let lookup = |va| super::device_removed::fault_window(va, &windows);
    assert_eq!(lookup(0), None);
    assert_eq!(lookup(WINDOW - 1), None);
    assert_eq!(lookup(2 * WINDOW), Some((3, 0)));
    assert_eq!(lookup(3 * WINDOW - 1), Some((3, WINDOW - 1)));
    assert_eq!(lookup(3 * WINDOW), None);
}

#[test]
fn video_memory_is_over_its_budget_only_past_a_known_one() {
    assert_eq!(over_video_budget(30 << 30, 28 << 30), Some(2 << 30));
    assert_eq!(over_video_budget(28 << 30, 28 << 30), None);
    assert_eq!(over_video_budget(1 << 30, 28 << 30), None);
    assert_eq!(over_video_budget(30 << 30, 0), None, "no budget known (the query failed)");
}

#[test]
fn a_late_partially_executed_list_is_reported_before_unstarted_lists() {
    let progress = [0u32, 1, 2];
    let mut nodes = vec![D3D12_AUTO_BREADCRUMB_NODE::default(); 606];
    for (i, node) in nodes.iter_mut().enumerate() {
        node.BreadcrumbCount = 2;
        node.pLastBreadcrumbValue = if i < 193 { &progress[0] } else { &progress[2] };
    }
    nodes[605].pLastBreadcrumbValue = &progress[1];
    for i in 1..nodes.len() {
        nodes[i - 1].pNext = &nodes[i];
    }
    let mut reported = Vec::new();
    unsafe { report_dred_lists(nodes.as_ptr(), |node, done| reported.push((std::ptr::from_ref(node), done))) };
    assert_eq!(reported.first(), Some(&(std::ptr::from_ref(&nodes[605]), 1)));
    assert_eq!(reported.len(), 64);
    for (i, &(node, done)) in reported[1..].iter().enumerate() {
        assert_eq!((node, done), (std::ptr::from_ref(&nodes[i]), 0));
    }
}

#[test]
fn ei_line_says_gone_after_let_go() {
    use super::device_removed::{ei_line, ResolvedBuf, ResolvedEiNote, VaCover};
    use crate::hle::d3d12x::dred::{AddrClass, BufRef, EiNote};
    use crate::hle::d3d12x::gpu_history::{Fate, GoneLetGo};

    let note = EiNote {
        kind: "two-pass compute",
        at: 702.5,
        serial: 42,
        sig: 0x5000,
        stride: 12,
        types: 1 << 10,
        max: 4,
        k: 1,
        args: BufRef { ptr: 0x1000, id: 0, va: 0x1_0000, len: 64, shared: false },
        count: BufRef::default(),
        scratch: BufRef { ptr: 0x2000, id: 99, va: 0x2_0000, len: 12, shared: false },
        records: BufRef { ptr: 0x3000, id: 12, va: 0x3_0000, len: 32 << 20, shared: true },
        src_va: 0x4_0000,
        count_va: 0,
        consts_va: 0x5_0000,
        fb_va: 0x6_0000,
        addr: vec![(0x7_0000, AddrClass::TitleVa(Some(0x8_0000)))],
        cpu_stale: true,
        probe: None,
        ..Default::default()
    };
    let resolved = ResolvedEiNote {
        list: 0x9000,
        args: ResolvedBuf {
            id: 5,
            fate: Fate::Gone { at: 703.0, after_let_go: GoneLetGo::UnknownOlderThanRing },
            holder: None,
        },
        count: ResolvedBuf::none(),
        scratch: ResolvedBuf {
            id: 99,
            fate: Fate::Gone { at: 704.5, after_let_go: GoneLetGo::By { at: 702.8, path: "VRAM drain" } },
            holder: None,
        },
        records: ResolvedBuf {
            id: 12,
            fate: Fate::Live { va: 0x3_0000, size: 32 << 20 },
            holder: None,
        },
        va_covers: vec![VaCover {
            label: "src",
            va: 0x4_0000,
            hits: vec![(7, "UMA window 0".to_string(), 0x4_0000, 0x1000_0000, Fate::Live { va: 0x4_0000, size: 0x1000_0000 })],
        }],
    };
    let line = ei_line(2288, 2288, &note, &resolved);
    assert!(line.contains("EI op 2288 (at DRED's position)"), "line={line}");
    assert!(line.contains("recording 42"), "line={line}");
    assert!(line.contains("gone at 703.000 (let-go unknown (older than the ring))"), "line={line}");
    assert!(!line.contains("(no let-go)"), "line={line}");
    assert!(line.contains("gone at 704.500"), "line={line}");
    assert!(line.contains("VRAM drain"), "line={line}");
    assert!(line.contains("live, shared record buffer"), "line={line}");
    assert!(line.contains("title-va->0x80000"), "line={line}");
    assert!(line.contains("(CPU copy may be stale)"), "line={line}");
    assert!(line.contains("UMA window 0"), "line={line}");
}

#[test]
fn va_cover_formats_short_fate_for_unknown_older_than_ring() {
    use super::device_removed::{ei_line, ResolvedBuf, ResolvedEiNote, VaCover};
    use crate::hle::d3d12x::dred::{BufRef, EiNote};
    use crate::hle::d3d12x::gpu_history::{Fate, GoneLetGo};

    let note = EiNote {
        kind: "two-pass compute",
        at: 705.0,
        serial: 7,
        sig: 0x5000,
        stride: 12,
        types: 1 << 10,
        max: 1,
        k: 1,
        args: BufRef::default(),
        count: BufRef::default(),
        scratch: BufRef::default(),
        records: BufRef::default(),
        src_va: 0x4_0000,
        count_va: 0,
        consts_va: 0x5_0000,
        fb_va: 0x6_0000,
        addr: Vec::new(),
        cpu_stale: false,
        probe: None,
        ..Default::default()
    };
    let resolved = ResolvedEiNote {
        list: 0x9000,
        args: ResolvedBuf::none(),
        count: ResolvedBuf::none(),
        scratch: ResolvedBuf::none(),
        records: ResolvedBuf::none(),
        va_covers: vec![
            VaCover {
                label: "src",
                va: 0x4_0000,
                hits: vec![(
                    17,
                    "buffer".to_string(),
                    0x4_0000,
                    0x4_0000,
                    Fate::Gone { at: 705.25, after_let_go: GoneLetGo::UnknownOlderThanRing },
                )],
            },
            VaCover {
                label: "consts",
                va: 0x5_0000,
                hits: vec![(
                    18,
                    "buffer".to_string(),
                    0x5_0000,
                    0x1_0000,
                    Fate::Gone { at: 706.0, after_let_go: GoneLetGo::None },
                )],
            },
            VaCover {
                label: "fb",
                va: 0x6_0000,
                hits: vec![(
                    19,
                    "buffer".to_string(),
                    0x6_0000,
                    0x1_0000,
                    Fate::Gone { at: 707.0, after_let_go: GoneLetGo::By { at: 706.5, path: "VRAM drain" } },
                )],
            },
        ],
    };
    let line = ei_line(10, 10, &note, &resolved);
    assert!(
        line.contains(
            "va_cover [src 0x40000: [#17 buffer 0x40000..0x80000 gone at 705.250 (let-go unknown (older than the ring))]; consts 0x50000: [#18 buffer 0x50000..0x60000 gone at 706.000]; fb 0x60000: [#19 buffer 0x60000..0x70000 gone at 707.000 (let go by VRAM drain at 706.500)]]"
        ),
        "line={line}",
    );
}

fn poke_u32(slot: &mut [u8; crate::hle::d3d12x::dred::probe::SLOT_BYTES], off: usize, v: u32) {
    slot[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn poke_u32s(slot: &mut [u8; crate::hle::d3d12x::dred::probe::SLOT_BYTES], off: usize, vals: &[u32]) {
    for (i, &v) in vals.iter().enumerate() {
        poke_u32(slot, off + 4 * i, v);
    }
}

fn base_probe() -> crate::hle::d3d12x::dred::probe::Probe {
    crate::hle::d3d12x::dred::probe::Probe {
        seq: 7,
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
    }
}

fn base_note() -> crate::hle::d3d12x::dred::EiNote {
    crate::hle::d3d12x::dred::EiNote {
        kind: "two-pass compute",
        k: 0,
        max: 1,
        ..Default::default()
    }
}

fn base_slot(seq: u64) -> [u8; crate::hle::d3d12x::dred::probe::SLOT_BYTES] {
    use crate::hle::d3d12x::dred::probe::*;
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
fn probe_line_flags_scaled_groups_past_cap() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let p = base_probe();
    let note = base_note();
    let mut slot = base_slot(p.seq);
    poke_u32s(&mut slot, TITLE_AT, &[101, 1, 1]);
    poke_u32s(&mut slot, COMPUTE_AT, &[101, 1, 1]);
    poke_u32s(&mut slot, MESH_AT, &[101, 1, 1]);
    let line = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(line.contains("ARGS OUT OF BOUNDS"), "line={line}");
    assert!(!line.contains("SANE"), "line={line}");

    poke_u32s(&mut slot, TITLE_AT, &[100, 1, 1]);
    poke_u32s(&mut slot, COMPUTE_AT, &[100, 1, 1]);
    poke_u32s(&mut slot, MESH_AT, &[100, 1, 1]);
    let ok = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(ok.contains("SANE (groups within cap"), "ok={ok}");
    assert!(!ok.contains("OUT OF BOUNDS"), "ok={ok}");
}

#[test]
fn probe_line_flags_mesh_not_split_times_compute() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let mut p = base_probe();
    p.split = 2;
    let note = base_note();
    let mut slot = base_slot(p.seq);
    poke_u32s(&mut slot, TITLE_AT, &[10, 1, 1]);
    poke_u32s(&mut slot, COMPUTE_AT, &[10, 1, 1]);
    poke_u32s(&mut slot, MESH_AT, &[21, 1, 1]);
    let line = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(line.contains("ARGS OUT OF BOUNDS"), "line={line}");
}

#[test]
fn probe_line_flags_scale_mismatch() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let p = base_probe();
    let note = base_note();
    let mut slot = base_slot(p.seq);
    poke_u32s(&mut slot, TITLE_AT, &[2, 3, 4]);
    poke_u32s(&mut slot, COMPUTE_AT, &[25, 1, 1]);
    poke_u32s(&mut slot, MESH_AT, &[25, 1, 1]);
    let line = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(line.contains("SCALE MISMATCH (scaled 25, the shader's formula gives 24)"), "line={line}");
}

#[test]
fn probe_line_skips_mismatch_without_the_count() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let mut p = base_probe();
    p.has_count = true;
    let note = base_note();
    let mut slot = base_slot(p.seq);
    let rec = u32::from_le_bytes(slot[RECORDED_AT..RECORDED_AT + 4].try_into().unwrap()) | R_COUNT;
    poke_u32(&mut slot, RECORDED_AT, rec);
    poke_u32(&mut slot, COUNT_AT, NOT_WRITTEN);
    poke_u32s(&mut slot, TITLE_AT, &[2, 3, 4]);
    poke_u32s(&mut slot, COMPUTE_AT, &[25, 1, 1]);
    poke_u32s(&mut slot, MESH_AT, &[25, 1, 1]);
    let line = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(line.contains("count not seen"), "line={line}");
    assert!(!line.contains("SCALE MISMATCH"), "line={line}");
}

#[test]
fn header_over_limits_is_information_not_h1() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let p = base_probe();
    let note = base_note();
    let mut slot = base_slot(p.seq);
    poke_u32s(&mut slot, REC0_AT, &[129, 10, 0, 0]);
    let line = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(line.contains("HEADER OVER DECLARED LIMITS"), "line={line}");
    assert!(line.contains("SANE (groups within cap"), "line={line}");

    poke_u32s(&mut slot, REC0_AT, &[10, 4, 0, 0]);
    poke_u32s(&mut slot, RECCAP_AT, &[900, 10, 0, 0]);
    let other = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(!other.contains("HEADER OVER"), "other={other}");
    assert!(other.contains("record 99 (not this draw's)"), "other={other}");
    assert!(other.contains("SANE (groups within cap"), "other={other}");
}

#[test]
fn sane_needs_record_zero() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let p = base_probe();
    let note = base_note();
    let slot = base_slot(p.seq);
    let line = probe_line(7, 7, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::NotDone));
    assert!(line.contains("ARGS SANE, RECORDS NOT SEEN"), "line={line}");
    assert!(!line.contains("SANE (groups within cap"), "line={line}");
}

#[test]
fn sane_rejects_unwritten_or_partly_written_record_zero() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let p = base_probe();
    let note = base_note();

    // Records group is Done and stamped (recs_j == Judged), prims written, but rec0 is still sentinels.
    let mut slot = base_slot(p.seq);
    poke_u32s(&mut slot, REC0_AT, &[NOT_WRITTEN; 4]);
    let unwritten = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(unwritten.contains("ARGS SANE, RECORDS NOT SEEN (record 0 not written)"), "unwritten={unwritten}");
    assert!(!unwritten.contains("SANE (groups within cap"), "unwritten={unwritten}");

    // Partly written rec0 (one word written, rest sentinels) also must not print SANE.
    poke_u32(&mut slot, REC0_AT, 10);
    let partly = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(partly.contains("ARGS SANE, RECORDS NOT SEEN (record 0 partly written)"), "partly={partly}");
    assert!(!partly.contains("SANE (groups within cap"), "partly={partly}");
}

#[test]
fn probe_line_checks_vertex_draw_arguments() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let mut p = base_probe();
    p.vertices = 128;
    p.max = 2;
    p.cmds = [0, 1, u32::MAX, u32::MAX];
    let note = base_note();
    let mut slot = base_slot(p.seq);
    poke_u32(
        &mut slot,
        RECORDED_AT,
        R_TITLE
            | (R_TITLE << 1)
            | R_COMPUTE
            | (R_COMPUTE << 1)
            | R_MESH
            | (R_MESH << 1)
            | R_ARGS_STAMP
            | R_REC0
            | R_PRIMS
            | R_RECS_STAMP,
    );
    poke_u32s(&mut slot, TITLE_AT, &[5, 1, 1]);
    poke_u32s(&mut slot, COMPUTE_AT, &[5, 1, 1]);
    poke_u32s(&mut slot, MESH_AT, &[128, 5, 0, 0]);
    poke_u32s(&mut slot, TITLE_AT + 12, &[3, 1, 1]);
    poke_u32s(&mut slot, COMPUTE_AT + 12, &[3, 1, 1]);
    poke_u32s(&mut slot, MESH_AT + 16, &[128, 3, 0, 0]);

    let ok = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(ok.contains("draw (128,5,0,0)"), "ok={ok}");
    assert!(ok.contains("draw (128,3,0,0)"), "ok={ok}");
    assert!(ok.contains("SANE (groups within cap"), "ok={ok}");
    assert!(!ok.contains("ARGS OUT OF BOUNDS"), "ok={ok}");

    // Bad instance count in command 1's Draw (4 != compute X 3) triggers ARGS OUT OF BOUNDS (draw ...).
    poke_u32s(&mut slot, MESH_AT + 16, &[128, 4, 0, 0]);
    let bad = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(bad.contains("ARGS OUT OF BOUNDS (cmd 1: draw (128,4,0,0) != (128,3,0,0))"), "bad={bad}");
    assert!(!bad.contains("SANE"), "bad={bad}");
}

#[test]
fn sane_requires_at_least_one_argument_value() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let p = base_probe();
    let note = base_note();
    let mut slot = base_slot(p.seq);
    // Matching args stamp and valid rec0, but every argument field is still NOT_WRITTEN.
    poke_u32s(&mut slot, TITLE_AT, &[NOT_WRITTEN; 3]);
    poke_u32s(&mut slot, COMPUTE_AT, &[NOT_WRITTEN; 3]);
    poke_u32s(&mut slot, MESH_AT, &[NOT_WRITTEN; 4]);
    let line = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(line.contains("NO VERDICT"), "line={line}");
    assert!(!line.contains("SANE"), "line={line}");
}

#[test]
fn probe_line_says_not_written_for_sentinels() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let mut p = base_probe();
    let note = base_note();
    let mut slot = slot_image();
    poke_u32(&mut slot, RECORDED_AT, R_TITLE | R_COMPUTE | R_MESH | R_ARGS_STAMP | R_REC0 | R_RECS_STAMP);
    slot[SEQ_AT..SEQ_AT + 8].copy_from_slice(&p.seq.to_le_bytes());

    let line = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(line.contains("NOT WRITTEN"), "line={line}");
    assert!(!line.contains("SANE"), "line={line}");

    p.predicated = true;
    let pred = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(pred.contains("PREDICATED"), "pred={pred}");
    assert!(!pred.contains("SANE"), "pred={pred}");

    // Even if WriteBufferImmediate is not predicated, a matching stamp with all NotWritten fields
    // under a predicate still reports PREDICATED.
    poke_u32(&mut slot, ARGS_DONE_AT, p.seq as u32);
    let pred_stamped = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(pred_stamped.contains("PREDICATED"), "pred_stamped={pred_stamped}");
}

#[test]
fn a_foreign_stamp_is_overwritten() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let mut p = base_probe();
    p.seq = 16391;
    let note = base_note();
    let mut slot = base_slot(p.seq);
    poke_u32(&mut slot, ARGS_DONE_AT, 7);
    let line = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 16391, (GroupDone::Done, GroupDone::Done));
    assert!(line.contains("OVERWRITTEN (stamp 0x7"), "line={line}");
    assert!(!line.contains("SANE"), "line={line}");
}

#[test]
fn zero_group_verdict_does_not_claim_records_written_by_this_draw() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let p = base_probe();
    let note = base_note();
    let mut slot = base_slot(p.seq);
    poke_u32s(&mut slot, TITLE_AT, &[0, 1, 1]);
    poke_u32s(&mut slot, COMPUTE_AT, &[0, 1, 1]);
    poke_u32s(&mut slot, MESH_AT, &[0, 1, 1]);
    let zero = probe_line(7, 18, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::Done, GroupDone::Done));
    assert!(zero.contains("no groups; SANE (0 groups:"), "zero={zero}");
    assert!(
        !zero.contains("records written by this draw"),
        "zero-group draw must not claim records were written by this draw: {zero}"
    );
}

#[test]
fn probe_stage_and_ei_boundary_selection() {
    use super::device_removed::{classify_probe_stage, select_ei_boundary, ProbeStage};
    use crate::hle::d3d12x::dred::probe::*;

    let p = base_probe();
    let mut mesh_done = base_slot(p.seq);
    let rec = u32::from_le_bytes(mesh_done[RECORDED_AT..RECORDED_AT + 4].try_into().unwrap()) | R_MESH_STAMP;
    poke_u32(&mut mesh_done, RECORDED_AT, rec);
    poke_u32(&mut mesh_done, MESH_DONE_AT, p.seq as u32);
    assert_eq!(classify_probe_stage(&p, &SlotRead::Bytes(Box::new(mesh_done))), ProbeStage::MeshDone);
    assert!(is_mesh_stamped_bytes(&mesh_done, p.seq));

    let mut mesh_pending = mesh_done;
    poke_u32(&mut mesh_pending, MESH_DONE_AT, NOT_WRITTEN);
    assert_eq!(
        classify_probe_stage(&p, &SlotRead::Bytes(Box::new(mesh_pending))),
        ProbeStage::MeshPending { mesh_stamp_recorded: true }
    );
    assert!(!is_mesh_stamped_bytes(&mesh_pending, p.seq));

    let mut compute_pending = mesh_pending;
    poke_u32(&mut compute_pending, RECS_DONE_AT, NOT_WRITTEN);
    assert_eq!(
        classify_probe_stage(&p, &SlotRead::Bytes(Box::new(compute_pending))),
        ProbeStage::ComputePending
    );

    let mut args_pending = compute_pending;
    poke_u32(&mut args_pending, ARGS_DONE_AT, NOT_WRITTEN);
    assert_eq!(
        classify_probe_stage(&p, &SlotRead::Bytes(Box::new(args_pending))),
        ProbeStage::ArgsPending
    );

    // Foreign stamp in args_done disqualifies mesh_done too.
    let mut foreign = mesh_done;
    poke_u32(&mut foreign, ARGS_DONE_AT, 999);
    assert_eq!(
        classify_probe_stage(&p, &SlotRead::Bytes(Box::new(foreign))),
        ProbeStage::Overwritten(999)
    );
    assert!(!is_mesh_stamped_bytes(&foreign, p.seq));

    assert_eq!(
        select_ei_boundary(&[
            ProbeStage::MeshDone,
            ProbeStage::MeshDone,
            ProbeStage::MeshPending { mesh_stamp_recorded: true },
            ProbeStage::ArgsPending,
        ]),
        (Some(1), Some(2))
    );
    assert_eq!(
        select_ei_boundary(&[ProbeStage::ComputePending, ProbeStage::ArgsPending]),
        (None, Some(0))
    );
    assert_eq!(
        select_ei_boundary(&[ProbeStage::MeshDone, ProbeStage::MeshDone]),
        (Some(1), None)
    );
    assert_eq!(
        select_ei_boundary(&[
            ProbeStage::MeshDone,
            ProbeStage::Unavailable("slot reused"),
            ProbeStage::MeshDone,
        ]),
        (Some(2), Some(1))
    );
}

#[test]
fn args_not_done_give_no_verdict() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let p = base_probe();
    let note = base_note();
    let slot = base_slot(p.seq);
    let line = probe_line(7, 2, &note, &p, &SlotRead::Bytes(Box::new(slot)), 7, (GroupDone::NotDone, GroupDone::Unknown));
    assert!(line.contains("NO VERDICT"), "line={line}");
    assert!(!line.contains("SANE"), "line={line}");
}

#[test]
fn probe_line_says_reused() {
    use super::device_removed::{probe_line, GroupDone};
    use crate::hle::d3d12x::dred::probe::*;
    let p = base_probe();
    let note = base_note();
    let line = probe_line(7, 18, &note, &p, &SlotRead::Reused { seq_now: 99 }, 100, (GroupDone::Done, GroupDone::Done));
    assert!(line.contains("slot reused by probe #99"), "line={line}");
}

#[test]
fn probe_groups_follow_the_stamps() {
    use super::device_removed::{probe_groups, GroupDone};
    let p = base_probe();
    let h = [15, 7, 7, 7, 15, 26, 0, 5, 15, 7, 7, 7, 7, 15, 26, 15, 0, 0, 5];
    assert_eq!(probe_groups(&h, 7, true, 0, &p, 18), (GroupDone::Done, GroupDone::Done));
    assert_eq!(probe_groups(&h, 7, true, 0, &p, 7), (GroupDone::Done, GroupDone::NotDone));
    assert_eq!(probe_groups(&h, 7, true, 0, &p, 10), (GroupDone::Done, GroupDone::Inside));
    assert_eq!(probe_groups(&h, 7, true, 0, &p, 2), (GroupDone::Inside, GroupDone::NotDone));
    // Stamp boundary: `done == stamp` is still Inside (stamp not yet completed); `done == stamp + 1` is Done.
    assert_eq!(probe_groups(&h, 7, true, 0, &p, 14), (GroupDone::Done, GroupDone::Inside));
    assert_eq!(probe_groups(&h, 7, true, 0, &p, 15), (GroupDone::Done, GroupDone::Done));
    assert_eq!(probe_groups(&h, 7, true, 0, &p, 5), (GroupDone::Inside, GroupDone::NotDone));
    assert_eq!(probe_groups(&h, 7, true, 0, &p, 6), (GroupDone::Done, GroupDone::NotDone));
    assert_eq!(probe_groups(&h, 18, false, 0, &p, 18), (GroupDone::Done, GroupDone::Done));
    assert_eq!(probe_groups(&h, 18, false, 1, &p, 18), (GroupDone::Done, GroupDone::Unknown));
    assert_eq!(probe_groups(&h, 18, false, 1, &p, 17), (GroupDone::Unknown, GroupDone::Unknown));
}

#[test]
fn unfinished_ei_report_prints_boundary_only_when_breadcrumbs_present() {
    use super::device_removed::format_unfinished_ei_report;
    use crate::hle::d3d12x::dred::probe::*;
    use crate::hle::d3d12x::dred::EiNote;
    use crate::hle::d3d12x::submit_markers::{MarkerState, UnfinishedEiProbe};
    use std::sync::Arc;

    let make_probe = |seq: u64| {
        let mut p = base_probe();
        p.seq = seq;
        p
    };
    let make_item = |queue: usize, submit_seq: u64, list: usize, serial: u32, marker_state: MarkerState, ordinal: usize, total_in_list: usize, probes_seen_in_list: usize, seq: u64, root_args: &str, heaps: [u32; 2], ambiguous: Option<&'static str>| {
        UnfinishedEiProbe {
            queue,
            submit_seq,
            list,
            serial,
            marker_state,
            ordinal,
            total_in_list,
            probes_seen_in_list,
            ambiguous,
            note: Arc::new(EiNote {
                kind: "two-pass compute",
                k: 0,
                max: 1,
                probe: Some(make_probe(seq)),
                title_pso: 0x1111,
                mesh_pso: 0x2222,
                compute_pso: 0x3333,
                pso_label: Some("ms cd9c ps 8ea4".to_string()),
                root_args: Some(root_args.to_string()),
                heaps,
                ..Default::default()
            }),
        }
    };

    let probes = vec![
        make_item(
            0x100,
            10,
            0x200,
            1,
            MarkerState::Observed { in_seen: true, out_seen: true },
            1,
            1,
            1,
            100,
            "p0:tbl=0x1000",
            [0x1000, 0x2000],
            None,
        ),
        make_item(
            0x100,
            11,
            0x201,
            2,
            MarkerState::Observed { in_seen: true, out_seen: false },
            1,
            2,
            319,
            101,
            "p0:tbl=0x1020",
            [0x1000, 0x2000],
            None,
        ),
        make_item(
            0x100,
            11,
            0x201,
            2,
            MarkerState::Observed { in_seen: true, out_seen: false },
            2,
            2,
            319,
            102,
            "p0:tbl=0x1040 p1:va=0x80000000",
            [0x1000, 0x2000],
            None,
        ),
    ];

    let mut slot_done = base_slot(101);
    let rec = u32::from_le_bytes(slot_done[RECORDED_AT..RECORDED_AT + 4].try_into().unwrap()) | R_MESH_STAMP;
    poke_u32(&mut slot_done, RECORDED_AT, rec);
    poke_u32(&mut slot_done, MESH_DONE_AT, 101);

    let mut slot_pending = base_slot(102);
    poke_u32(&mut slot_pending, RECORDED_AT, rec);
    poke_u32(&mut slot_pending, MESH_DONE_AT, NOT_WRITTEN);

    let mut reads_with_bc = Vec::new();
    let with_bc = format_unfinished_ei_report(
        &probes,
        |seq| {
            reads_with_bc.push(seq);
            match seq {
                101 => SlotRead::Bytes(Box::new(slot_done)),
                102 => SlotRead::Bytes(Box::new(slot_pending)),
                _ => SlotRead::NoRing,
            }
        },
        102,
        true,
    );
    assert_eq!(reads_with_bc, vec![101, 102], "must skip non-suspect IN=yes OUT=yes probes");
    assert_eq!(with_bc.len(), 3, "with_bc={with_bc:#?}");
    assert!(with_bc.iter().all(|l| !l.contains("no breadcrumbs")), "with_bc={with_bc:#?}");
    assert!(with_bc[0].contains("IN-without-OUT boundary on queue 0x100 submit #11 list 0x201 serial #2: 1/2 mesh-stamped (2 of 319 EIs probed (tail dropped))"), "hdr={}", with_bc[0]);
    assert!(with_bc[1].contains("last stamped: EI 1/2 (probe #101) pass=two-pass mesh done"), "last={}", with_bc[1]);
    assert!(with_bc[1].contains("root_args=[p0:tbl=0x1020]; heaps=[view=0x1000, sampler=0x2000]"), "last={}", with_bc[1]);
    assert!(with_bc[2].contains("first unstamped: EI 2/2 (probe #102) pass=two-pass mesh [args done, recs done, mesh not done]"), "first={}", with_bc[2]);
    assert!(with_bc[2].contains("root_args=[p0:tbl=0x1040 p1:va=0x80000000]"), "first={}", with_bc[2]);

    // Without breadcrumbs: emits the no-breadcrumb header, per-probe lines, and the same 3 boundary lines.
    let without_bc = format_unfinished_ei_report(
        &probes,
        |seq| match seq {
            100 => SlotRead::Bytes(Box::new(base_slot(100))),
            101 => SlotRead::Bytes(Box::new(slot_done)),
            102 => SlotRead::Bytes(Box::new(slot_pending)),
            _ => SlotRead::NoRing,
        },
        102,
        false,
    );
    assert!(without_bc[0].contains("DRED: no breadcrumbs; checking 3 probed EI(s)"), "without_bc={without_bc:#?}");
    assert_eq!(&without_bc[without_bc.len() - 3..], &with_bc[..]);

    // Ambiguous suspect list under breadcrumbs reports ambiguity without reading slots.
    let ambig_probes = vec![make_item(
        0x100,
        12,
        0x202,
        3,
        MarkerState::Observed { in_seen: true, out_seen: false },
        1,
        1,
        1,
        103,
        "p0:tbl=0x1060",
        [0, 0],
        Some("ambiguous (resubmitted recording)"),
    )];
    let mut ambig_reads = 0usize;
    let ambig = format_unfinished_ei_report(
        &ambig_probes,
        |_| {
            ambig_reads += 1;
            SlotRead::NoRing
        },
        103,
        true,
    );
    assert_eq!(ambig_reads, 0);
    assert_eq!(ambig.len(), 1);
    assert!(ambig[0].contains("IN-without-OUT boundary on queue 0x100 submit #12 list 0x202 serial #3: ambiguous (resubmitted recording)"), "ambig={ambig:#?}");
}

#[test]
fn ei_roots_and_descriptors_at_dred_position() {
    use super::device_removed::{format_ei_roots_lines, resolve_ei_roots_with};
    use crate::gpu::desc::{buffer_words, ucl_image_for_view, ucl_sampler_words, ImageType};
    use crate::hle::d3d12x::console_heap::{HeapPeekResult, HeapTablePeek, GONE};
    use crate::hle::d3d12x::console_list::{Layout, Param};
    use crate::hle::d3d12x::dred::{AddrClass, EiNote};
    use std::sync::Arc;

    let layout = Arc::new(Layout {
        params: vec![
            Param::Constants { at: 0, count: 2 },
            Param::Descriptor { at: 8 },
            Param::Descriptor { at: 16 },
            Param::Table { at: 24 },
            Param::Table { at: 28 },
            Param::Table { at: 32 },
            Param::Table { at: 36 },
        ],
        size: 40,
        inline: 40,
        inline_gfx: 40,
        heaps: [true, false],
        inline_ms: 40,
        remap_tables: None,
        uav_tables: None,
    });
    let mut root_bytes = vec![0u8; 40];
    root_bytes[0..4].copy_from_slice(&0x11u32.to_le_bytes());
    root_bytes[4..8].copy_from_slice(&0x22u32.to_le_bytes());
    root_bytes[8..16].copy_from_slice(&0x1_0000_0040u64.to_le_bytes());
    root_bytes[16..24].copy_from_slice(&0x2_0000_0080u64.to_le_bytes());
    root_bytes[24..28].copy_from_slice(&0x4000u32.to_le_bytes());
    root_bytes[28..32].copy_from_slice(&0x8000u32.to_le_bytes());
    root_bytes[32..36].copy_from_slice(&0x9999u32.to_le_bytes());
    root_bytes[36..40].copy_from_slice(&0u32.to_le_bytes());

    let note = EiNote {
        kind: "two-pass mesh",
        title_pso: 0xAAA0,
        mesh_pso: 0xBBB0,
        compute_pso: 0xCCC0,
        pso_label: Some("ms cd9c81b8 ps 8ea486e8".to_string()),
        root_args: Some("p0:c[2]=[0x11,0x22] p1:va=0x100000040 p2:va=0x200000080 p3:tbl=0x4000 p4:tbl=0x8000 p5:tbl=0x9999 p6:tbl=0x0".to_string()),
        roots_captured: true,
        root_layout: Some(layout),
        root_bytes,
        heaps: [0x1000, 0x2000],
        heap_ids: [Some((0x5555, 11)), Some((0x6666, 22))],
        table_heap_ids: vec![(3, Some((0x5555, 11))), (4, Some((0x6666, 22))), (5, None), (6, None)],
        abi_views: [0x100, 0x200, 0x300, 0x400, 0x500, 0x600],
        ..Default::default()
    };

    let t_gone = ucl_image_for_view(42, 56, ImageType::D2, 512, 256, 1, 1);
    let t_live = ucl_image_for_view(44, 71, ImageType::D2, 64, 64, 1, 1);
    let v_raw = buffer_words(0x2_5000_0000, 16, 100, 77);
    let v_words = [v_raw[0], v_raw[1], v_raw[2], v_raw[3], 0, 0, 0, 0];
    let s_raw = ucl_sampler_words(&[0; 4], 7);
    let s_words = [s_raw[0], s_raw[1], s_raw[2], s_raw[3], 0, 0, 0, 0];

    let resolved = resolve_ei_roots_with(
        &note,
        None,
        |va| match va {
            0x1_0000_0040 => AddrClass::TitleVa(Some(0x3_0000_0040)),
            0x2_0000_0080 => AddrClass::TitleVa(None),
            0x2_5000_0000 => AddrClass::TitleVa(None),
            0 => AddrClass::Zero,
            _ => AddrClass::Unknown,
        },
        |addr32, max_slots| match addr32 {
            0x1000 => HeapPeekResult::Found(HeapTablePeek {
                obj: 0x5555,
                generation: 11,
                sampler: false,
                visible: true,
                shared: true,
                slot: 0,
                total: 73727,
                unreadable: false,
                words: Vec::new(),
            }),
            0x2000 => HeapPeekResult::Found(HeapTablePeek {
                obj: 0x6666,
                generation: 22,
                sampler: true,
                visible: true,
                shared: true,
                slot: 0,
                total: 2048,
                unreadable: false,
                words: Vec::new(),
            }),
            0x4000 => {
                let mut words = vec![(0, t_gone), (1, t_live), (2, v_words), (3, [0; 8])];
                words.truncate(max_slots);
                HeapPeekResult::Found(HeapTablePeek {
                    obj: 0x5555,
                    generation: 11,
                    sampler: false,
                    visible: true,
                    shared: true,
                    slot: 12,
                    total: 73727,
                    unreadable: false,
                    words,
                })
            }
            0x8000 => {
                let mut words = vec![(0, s_words)];
                words.truncate(max_slots);
                HeapPeekResult::Found(HeapTablePeek {
                    obj: 0x6666,
                    generation: 22,
                    sampler: true,
                    visible: true,
                    shared: true,
                    slot: 3,
                    total: 2048,
                    unreadable: false,
                    words,
                })
            }
            _ => HeapPeekResult::NotInHeap,
        },
        |idx| match idx {
            42 => GONE,
            44 => 0xDEAD_BEEF,
            _ => 0,
        },
    );

    let lines = format_ei_roots_lines(2760, &note, &resolved);
    assert_eq!(lines.len(), 7, "lines={lines:#?}");
    assert!(lines[0].contains("EI op 2760 (at DRED's position) roots: pso title=0xaaa0 mesh=0xbbb0 compute=0xccc0 (ms cd9c81b8 ps 8ea486e8)"), "l0={}", lines[0]);
    assert!(lines[0].contains("heaps (contents at removal): view=0x1000 (view heap 0x5555 gen 11 slot 0/73727 (shared, visible)) sampler=0x2000 (sampler heap 0x6666 gen 22 slot 0/2048 (shared, visible)) direct=[view=true, sampler=false]"), "l0={}", lines[0]);
    assert!(!lines[0].contains("heap replaced since the EI"), "matching heap gen must not flag replacement: {}", lines[0]);
    assert!(lines[0].contains("abi_views=[io=0x100, res=0x200, w0=0x300, w1=0x400, w2=0x500, w3=0x600]"), "l0={}", lines[0]);
    assert!(lines[1].contains("p1 root-desc: va=0x100000040 (title-va->0x300000040; cover=[none])"), "l1={}", lines[1]);
    assert!(lines[2].contains("p2 root-desc: va=0x200000080 (title-va->unmapped)"), "l2={}", lines[2]);
    assert!(lines[3].contains("p3 table (contents at removal): addr32=0x4000 -> view heap 0x5555 gen 11 slot 12/73727 (shared, visible)"), "l3={}", lines[3]);
    assert!(lines[3].contains("+0:T# idx=42 ty=9 512x256 fmt=56 res=GONE (destroyed)"), "l3={}", lines[3]);
    assert!(lines[3].contains("+1:T# idx=44 ty=9 64x64 fmt=71 res=0xdeadbeef (not kept)"), "l3={}", lines[3]);
    assert!(lines[3].contains("+2:V# va=0x250000000 (title-va->unmapped) stride=16 n=100 fmt=77"), "l3={}", lines[3]);
    assert!(lines[3].contains("; 1 empty]"), "l3={}", lines[3]);
    assert!(lines[4].contains("p4 table (contents at removal): addr32=0x8000 -> sampler heap 0x6666 gen 22 slot 3/2048 (shared, visible); slots=[+0:S# idx=7]"), "l4={}", lines[4]);
    assert!(lines[5].contains("p5 table (contents at removal): addr32=0x9999 -> not in any console heap"), "l5={}", lines[5]);
    assert!(lines[6].contains("p6 table: addr32=0x0 (null)"), "l6={}", lines[6]);
}

#[test]
fn ei_roots_handles_bvh_short_bytes_unreadable_table_and_param_cap() {
    use super::device_removed::{format_ei_roots_lines, resolve_ei_roots_with};
    use crate::gpu::desc::bvh_words;
    use crate::hle::d3d12x::console_heap::{HeapPeekResult, HeapTablePeek};
    use crate::hle::d3d12x::console_list::{Layout, Param};
    use crate::hle::d3d12x::dred::{AddrClass, EiNote};
    use std::sync::Arc;

    let mut params = vec![
        Param::Table { at: 0 },
        Param::Table { at: 4 },
        Param::Descriptor { at: 8 },
        Param::Table { at: 16 },
    ];
    for i in 0..14 {
        params.push(Param::Constants { at: 20 + i * 4, count: 1 });
    }
    let layout = Arc::new(Layout {
        params,
        size: 76,
        inline: 48,
        inline_gfx: 76,
        heaps: [false, false],
        inline_ms: 64,
        remap_tables: None,
        uav_tables: None,
    });
    // Truncated after 8 bytes so p2 (Descriptor at 8) and p3 (Table at 16) are `<short>`.
    let mut root_bytes = vec![0u8; 8];
    root_bytes[0..4].copy_from_slice(&0x5000u32.to_le_bytes());
    root_bytes[4..8].copy_from_slice(&0x6000u32.to_le_bytes());

    let note = EiNote {
        kind: "translated",
        roots_captured: true,
        root_layout: Some(layout),
        root_bytes,
        ..Default::default()
    };

    let bvh = bvh_words(0x1_2345_6700, true);
    let bvh_slot = [bvh[0], bvh[1], bvh[2], bvh[3], 0, 0, 0, 0];

    let resolved = resolve_ei_roots_with(
        &note,
        None,
        |va| {
            if va == 0x1_2345_6700 {
                AddrClass::PcLive
            } else {
                AddrClass::Unknown
            }
        },
        |addr32, _| match addr32 {
            0x5000 => HeapPeekResult::Found(HeapTablePeek {
                obj: 0x7777,
                generation: 3,
                sampler: false,
                visible: true,
                shared: false,
                slot: 0,
                total: 16,
                unreadable: false,
                words: vec![(0, bvh_slot)],
            }),
            0x6000 => HeapPeekResult::Found(HeapTablePeek {
                obj: 0x8888,
                generation: 4,
                sampler: false,
                visible: false,
                shared: false,
                slot: 1,
                total: 16,
                unreadable: true,
                words: Vec::new(),
            }),
            _ => HeapPeekResult::NotInHeap,
        },
        |_| 0,
    );

    let lines = format_ei_roots_lines(12, &note, &resolved);
    assert!(lines.iter().any(|l| l.contains("+0:BVH va=0x123456700 (pc-live)")), "lines={lines:#?}");
    assert!(lines.iter().any(|l| l.contains("p1 table (contents at removal): addr32=0x6000") && l.contains("slots=[unreadable]")), "lines={lines:#?}");
    assert!(lines.iter().any(|l| l.contains("p2 root-desc: va=<short>")), "lines={lines:#?}");
    assert!(lines.iter().any(|l| l.contains("p3 table: addr32=<short>")), "lines={lines:#?}");
    assert!(lines.iter().any(|l| l.contains("+2 more root param(s) omitted (cap 16)")), "lines={lines:#?}");
}

#[test]
fn ei_roots_distinguishes_locked_replaced_and_uncaptured_heaps() {
    use super::device_removed::{format_ei_roots_lines, resolve_ei_roots_with};
    use crate::hle::d3d12x::console_heap::{HeapPeekResult, HeapTablePeek};
    use crate::hle::d3d12x::console_list::{Layout, Param};
    use crate::hle::d3d12x::dred::{AddrClass, EiNote};
    use std::sync::Arc;

    // 1. Uncaptured note (e.g. deferred) must never pretend "nothing bound".
    let deferred = EiNote {
        kind: "deferred",
        ..Default::default()
    };
    let mut peek_calls = 0usize;
    let res_def = resolve_ei_roots_with(
        &deferred,
        None,
        |_| AddrClass::Unknown,
        |_, _| {
            peek_calls += 1;
            HeapPeekResult::NotInHeap
        },
        |_| 0,
    );
    assert_eq!(peek_calls, 0);
    let def_lines = format_ei_roots_lines(42, &deferred, &res_def);
    assert_eq!(def_lines.len(), 1, "def_lines={def_lines:#?}");
    assert!(
        def_lines[0].contains("roots not captured for deferred EIs"),
        "def_lines={def_lines:#?}"
    );
    assert!(!def_lines[0].contains("heaps"), "def_lines={def_lines:#?}");

    // 2. Locked / poisoned HEAPS mutex prints "heaps locked (not read)", not "not in any console heap".
    let layout = Arc::new(Layout {
        params: vec![
            Param::Table { at: 0 },
            Param::Table { at: 4 },
            Param::Table { at: 8 },
            Param::Table { at: 12 },
        ],
        size: 16,
        inline: 16,
        inline_gfx: 16,
        heaps: [true, true],
        inline_ms: 16,
        remap_tables: None,
        uav_tables: None,
    });
    let mut root_bytes = vec![0u8; 16];
    root_bytes[0..4].copy_from_slice(&0x1000u32.to_le_bytes());
    root_bytes[4..8].copy_from_slice(&0x2000u32.to_le_bytes());
    root_bytes[8..12].copy_from_slice(&0x3000u32.to_le_bytes());
    root_bytes[12..16].copy_from_slice(&0x4000u32.to_le_bytes());

    let note = EiNote {
        kind: "two-pass mesh",
        roots_captured: true,
        root_layout: Some(layout),
        root_bytes,
        heaps: [0x1000, 0x2000],
        heap_ids: [Some((0xA000, 1)), Some((0xB000, 2))],
        table_heap_ids: vec![
            (0, Some((0xA000, 1))),
            (1, Some((0xB000, 2))),
            (2, Some((0xC000, 3))),
            (3, Some((0xD000, 4))),
        ],
        ..Default::default()
    };

    let resolved = resolve_ei_roots_with(
        &note,
        None,
        |_| AddrClass::Unknown,
        |addr32, _| match addr32 {
            0x1000 => HeapPeekResult::Locked,
            0x2000 => HeapPeekResult::Poisoned,
            // Same obj 0xC000 but newer generation 99 -> replaced over the same shadow range.
            0x3000 => HeapPeekResult::Found(HeapTablePeek {
                obj: 0xC000,
                generation: 99,
                sampler: false,
                visible: true,
                shared: true,
                slot: 0,
                total: 64,
                unreadable: false,
                words: vec![(0, [0; 8])],
            }),
            // Previously in heap 0xD000 gen 4, now unmapped -> freed/replaced since the EI.
            0x4000 => HeapPeekResult::NotInHeap,
            _ => HeapPeekResult::NotInHeap,
        },
        |_| 0,
    );

    let lines = format_ei_roots_lines(2760, &note, &resolved);
    assert_eq!(lines.len(), 5, "lines={lines:#?}");
    assert!(lines[0].contains("view=0x1000 (heaps locked (not read))"), "l0={}", lines[0]);
    assert!(lines[0].contains("sampler=0x2000 (heaps locked (poisoned, not read))"), "l0={}", lines[0]);
    assert!(!lines[0].contains("not in any console heap"), "l0={}", lines[0]);
    assert!(lines[1].contains("p0 table (contents at removal): addr32=0x1000 -> heaps locked (not read)"), "l1={}", lines[1]);
    assert!(lines[2].contains("p1 table (contents at removal): addr32=0x2000 -> heaps locked (poisoned, not read)"), "l2={}", lines[2]);
    assert!(lines[3].contains("heap replaced since the EI (was heap 0xc000 gen 3, now heap 0xc000 gen 99)"), "l3={}", lines[3]);
    assert!(lines[4].contains("not in any console heap (heap replaced since the EI: was heap 0xd000 gen 4)"), "l4={}", lines[4]);
}

#[test]
fn dred_history_bounds_past_65536_and_preserves_raw_counters() {
    use super::device_removed::{bound_dred_history, bounded_history_len, DRED_HISTORY_CAP};

    assert_eq!(bounded_history_len(70_101, true), DRED_HISTORY_CAP);
    assert_eq!(bounded_history_len(70_101, false), 0);
    assert_eq!(bounded_history_len(200, true), 200);

    let mut hist_cap = vec![15i32; DRED_HISTORY_CAP];
    hist_cap[65_533] = 15;
    hist_cap[65_534] = 5;
    hist_cap[65_535] = 15;

    // Overflow shape where BreadcrumbCount and *pLastBreadcrumbValue exceed the 65,536 buffer.
    let past = bound_dred_history(67_848, 70_101, &hist_cap);
    assert_eq!(past.raw_done, 67_848);
    assert_eq!(past.raw_count, 70_101);
    assert!(past.done_past_cap);
    assert_eq!(past.clamped_done, DRED_HISTORY_CAP);
    assert_eq!(past.around, "<past 65536 cap>");
    assert_eq!(
        past.cap_note,
        " (pCommandHistory capped at 65536; raw done=67848, raw count=70101)"
    );
    assert_eq!(past.before_range, (DRED_HISTORY_CAP - 16, DRED_HISTORY_CAP));
    assert_eq!(past.not_done_range, (DRED_HISTORY_CAP, DRED_HISTORY_CAP));
    assert_eq!(past.more_after_not_done, 70_101 - 67_848);

    // Done exactly at 65536 boundary shows the last 3 valid ops + ">cap" without indexing 65536.
    let at_cap = bound_dred_history(DRED_HISTORY_CAP, 70_101, &hist_cap);
    assert!(at_cap.done_past_cap);
    assert_eq!(at_cap.around, "15 5 15 >cap");
    assert!(at_cap.cap_note.contains("raw done=65536, raw count=70101"), "cap_note={}", at_cap.cap_note);

    // Count > 65536 while done < 65536 still decodes ops up to 65536 and logs raw counters.
    let before_cap = bound_dred_history(65_500, 70_101, &hist_cap);
    assert!(!before_cap.done_past_cap);
    assert_eq!(before_cap.clamped_done, 65_500);
    assert_eq!(before_cap.not_done_range, (65_500, DRED_HISTORY_CAP));
    assert_eq!(before_cap.more_after_not_done, 70_101 - DRED_HISTORY_CAP);
    assert!(before_cap.cap_note.contains("raw done=65500, raw count=70101"), "cap_note={}", before_cap.cap_note);

    // Normal in-bounds history keeps cap_note empty.
    let small = vec![46, 0, 15, 5, 15, 6];
    let normal = bound_dred_history(3, 6, &small);
    assert!(!normal.done_past_cap);
    assert!(normal.cap_note.is_empty());
    assert_eq!(normal.around, "46 0 15 >5 15 6");
    assert_eq!(normal.before_range, (0, 3));
    assert_eq!(normal.not_done_range, (3, 6));
    assert_eq!(normal.more_after_not_done, 0);

    // Null pCommandHistory (empty slice) never panics and reports truncation cleanly.
    let null_hist = bound_dred_history(12, 40, &[]);
    assert!(null_hist.done_past_cap);
    assert_eq!(null_hist.clamped_done, 0);
    assert_eq!(null_hist.around, "");
    assert!(null_hist.cap_note.contains("truncated at 0; raw done=12, raw count=40"), "cap_note={}", null_hist.cap_note);
}

#[test]
fn split_chain_notes_collapse_and_compute_ei_report_correlates_dred_round_piece() {
    use super::device_removed::{
        collapse_split_chain_notes, format_split_chain_at, format_unfinished_compute_ei_report,
    };
    use crate::hle::d3d12x::dred::{EiNote, SplitChainAt, SplitChainMeta, SplitChainStep};
    use crate::hle::d3d12x::submit_markers::{
        ComputeEiEntry, UnfinishedComputeEiList, MAX_COMPUTE_EIS_PER_LIST,
    };
    use std::collections::HashMap;
    use std::sync::Arc;

    let meta = SplitChainMeta {
        cs_hash: 0x1234_5678_9abc_def0,
        pieces: 7,
        rounds: 16,
        has_whole: false,
        ei_ord: 142,
    };
    let split_note = Arc::new(EiNote {
        kind: "dispatch chain",
        split_chain: Some(meta),
        ..Default::default()
    });
    let plain_note = Arc::new(EiNote { kind: "translated", ..Default::default() });
    let entries = vec![
        (98, Some(Arc::clone(&plain_note)), None),
        (100, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 10, piece: 2 })),
        (102, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 10, piece: 3 })),
        (104, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 10, piece: 4 })),
        (106, Some(Arc::clone(&split_note)), Some(SplitChainStep::Piece { round: 10, piece: 5 })),
    ];

    let at_ei = collapse_split_chain_notes(entries.clone(), 104);
    assert_eq!(at_ei.len(), 2);
    assert_eq!(at_ei[0].0, 98);
    assert_eq!(at_ei[1].0, 104);
    assert_eq!(at_ei[1].2, Some(SplitChainStep::Piece { round: 10, piece: 4 }));

    let at_barrier = collapse_split_chain_notes(entries.clone(), 103);
    assert_eq!(at_barrier[1].0, 104, "barrier before op 104 must select op 104");

    let at_restore = collapse_split_chain_notes(entries, 107);
    assert_eq!(at_restore[1].0, 106, "restore barrier after last op must select op 106");

    let at = SplitChainAt::Piece { round: 10, piece: 4, on_barrier: false };
    assert_eq!(
        format_split_chain_at(&meta, at),
        "ei_ord=142 cs 123456789abcdef0 pieces=7 rounds=16 has_whole=false step=round 10/16 piece 4/7"
    );
    assert_eq!(
        format_split_chain_at(&meta, SplitChainAt::TrailingBarrier),
        "ei_ord=142 cs 123456789abcdef0 pieces=7 rounds=16 has_whole=false step=trailing UAV barrier"
    );

    let list = 0x55e8_29d0usize;
    let cur_entry = ComputeEiEntry {
        ord: 142,
        kind: "dispatch chain",
        pso: 0xaaaa,
        cs_hash: meta.cs_hash,
        pieces: 7,
        rounds: 16,
        has_whole: false,
        max_count: 1,
        has_count_buf: false,
        args_va: 0x7_0000_1000,
    };
    let next_entry = ComputeEiEntry {
        ord: 143,
        kind: "dispatch chain",
        pso: 0xbbbb,
        cs_hash: 0xfedc_ba98_7654_3210,
        pieces: 5,
        rounds: 16,
        has_whole: true,
        max_count: 1,
        has_count_buf: false,
        args_va: 0x7_0000_2000,
    };
    let mut dred_splits = HashMap::new();
    dred_splits.insert(list, (meta, at));
    let report = format_unfinished_compute_ei_report(
        &[
            UnfinishedComputeEiList {
                queue: 0x9000,
                submit_seq: 13294,
                list,
                serial: 39123,
                stamped_ord: 142,
                total_recorded: 213,
                retained_count: 213,
                current: Some(cur_entry),
                next: Some(next_entry),
            },
            UnfinishedComputeEiList {
                queue: 0x9000,
                submit_seq: 13295,
                list: 0x1111,
                serial: 39124,
                stamped_ord: 0,
                total_recorded: 4,
                retained_count: 4,
                current: None,
                next: Some(ComputeEiEntry { ord: 1, ..cur_entry }),
            },
            UnfinishedComputeEiList {
                queue: 0x9000,
                submit_seq: 13296,
                list: 0x2222,
                serial: 39125,
                stamped_ord: MAX_COMPUTE_EIS_PER_LIST as u32 + 3,
                total_recorded: MAX_COMPUTE_EIS_PER_LIST as u32 + 6,
                retained_count: MAX_COMPUTE_EIS_PER_LIST,
                current: None,
                next: None,
            },
        ],
        &dred_splits,
    );
    assert_eq!(report.len(), 9, "report={report:#?}");
    assert!(report[0].contains("serial #39123: last stamped ei_ord=142/213"), "r0={}", report[0]);
    assert!(
        report[1].contains("stamped: EI #142/213: kind=dispatch chain pso=0xaaaa cs=123456789abcdef0 pieces=7 rounds=16 has_whole=false max=1 count_buf=false args_va=0x700001000; DRED breadcrumb: ei_ord=142 cs 123456789abcdef0 pieces=7 rounds=16 has_whole=false step=round 10/16 piece 4/7"),
        "r1={}",
        report[1]
    );
    assert!(report[2].contains("next: EI #143/213: kind=dispatch chain pso=0xbbbb"), "r2={}", report[2]);
    assert!(report[4].contains("stamped: none (stopped before EI #1)"), "r4={}", report[4]);
    assert!(report[5].contains("next: EI #1/4:"), "r5={}", report[5]);
    assert!(report[6].contains("(1024 of 1030 EIs retained, cap 1024)"), "r6={}", report[6]);
    assert!(report[7].contains("summary not retained (cap 1024)"), "r7={}", report[7]);
    assert!(report[8].contains("summary not retained (cap 1024)"), "r8={}", report[8]);
}

#[test]
fn dred_history_vm_probe_stops_at_uncommitted_64kib_boundary_and_formats_truncation() {
    use super::device_removed::{
        bound_dred_history, probed_history_len, protect_is_readable, readable_entries_from_regions,
        ReportWriterGuard, DRED_HISTORY_CAP,
    };
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use windows::Win32::Graphics::Direct3D12::D3D12_AUTO_BREADCRUMB_OP;
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE,
        PAGE_EXECUTE_READ, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    };

    // Protection predicate: committed readable pages pass; reserve/free/noaccess/guard/exec-only fail.
    assert!(protect_is_readable(MEM_COMMIT, PAGE_READONLY));
    assert!(protect_is_readable(MEM_COMMIT, PAGE_READWRITE));
    assert!(protect_is_readable(MEM_COMMIT, PAGE_EXECUTE_READ));
    assert!(!protect_is_readable(MEM_RESERVE, PAGE_READWRITE));
    assert!(!protect_is_readable(MEM_FREE, PAGE_READWRITE));
    assert!(!protect_is_readable(MEM_COMMIT, PAGE_NOACCESS));
    assert!(!protect_is_readable(MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD));
    assert!(!protect_is_readable(MEM_COMMIT, PAGE_EXECUTE));
    assert!(!protect_is_readable(MEM_COMMIT, 0));

    // Pure region walker: null/zero never queries; stops at 64 KiB boundary (S1 exact shape);
    // spans multiple contiguous readable regions; floors partial entry bytes; guards degenerate end.
    assert_eq!(readable_entries_from_regions(0, 100, |_| panic!("null must not query")), 0);
    assert_eq!(readable_entries_from_regions(0x1000, 0, |_| panic!("zero must not query")), 0);
    assert_eq!(
        readable_entries_from_regions(0xd703_1000, 68_182, |addr| {
            if addr < 0xd704_1000 {
                Some((0xd704_1000, true))
            } else {
                Some((0xd705_1000, false))
            }
        }),
        16_384,
        "S1 64 KiB committed + uncommitted tail must stop at 16,384 entries"
    );
    assert_eq!(
        readable_entries_from_regions(0x1000, 2_000, |addr| match addr {
            0x1000 => Some((0x2000, true)),
            0x2000 => Some((0x3000, true)),
            _ => None,
        }),
        2_000,
        "contiguous readable regions combine up to want"
    );
    assert_eq!(
        readable_entries_from_regions(0x1006, 10, |addr| {
            if addr == 0x1006 { Some((0x1010, true)) } else { Some((0x2000, false)) }
        }),
        2,
        "10 readable bytes hold 2 complete 4-byte ops"
    );
    assert_eq!(
        readable_entries_from_regions(0x1000, 10, |_| Some((0x1000, true))),
        0,
        "non-advancing region must terminate"
    );
    assert_eq!(
        readable_entries_from_regions(0x1000, DRED_HISTORY_CAP + 500, |addr| {
            Some((addr + 0x10_0000, true))
        }),
        DRED_HISTORY_CAP,
        "still capped at DRED_HISTORY_CAP even when more bytes are readable"
    );

    // Real Win32 VirtualAlloc repro of S1: reserve 256 KiB (65,536 ops), commit only first 64 KiB
    // (16,384 ops), then probe with BreadcrumbCount=68,182 and read every returned entry safely.
    unsafe {
        let total_bytes = DRED_HISTORY_CAP * std::mem::size_of::<D3D12_AUTO_BREADCRUMB_OP>();
        let commit_bytes = 16_384 * std::mem::size_of::<D3D12_AUTO_BREADCRUMB_OP>();
        let base = VirtualAlloc(std::ptr::null(), total_bytes, MEM_RESERVE, PAGE_READWRITE);
        assert!(!base.is_null(), "VirtualAlloc MEM_RESERVE failed");
        let committed = VirtualAlloc(base, commit_bytes, MEM_COMMIT, PAGE_READWRITE);
        assert_eq!(committed, base, "VirtualAlloc MEM_COMMIT failed");

        let ptr = base as *mut D3D12_AUTO_BREADCRUMB_OP;
        for i in 0..16_384 {
            ptr.add(i).write(D3D12_AUTO_BREADCRUMB_OP((i & 0x1f) as i32));
        }

        let len = probed_history_len(ptr as *const D3D12_AUTO_BREADCRUMB_OP, 68_182);
        assert_eq!(len, 16_384, "VirtualQuery probe must stop before the uncommitted guard tail");
        let slice = std::slice::from_raw_parts(ptr as *const D3D12_AUTO_BREADCRUMB_OP, len);
        assert_eq!(slice[0].0, 0);
        assert_eq!(slice[16_383].0, 31);
        assert_eq!(probed_history_len(std::ptr::null(), 68_182), 0);

        VirtualFree(base, 0, MEM_RELEASE);
    }

    // Truncated < DRED_HISTORY_CAP formatting (S1 exact counters: done=24,945, count=68,182, len=16,384).
    let mut hist_16k = vec![15i32; 16_384];
    hist_16k[16_381] = 15;
    hist_16k[16_382] = 5;
    hist_16k[16_383] = 15;
    let s1 = bound_dred_history(24_945, 68_182, &hist_16k);
    assert!(s1.done_past_cap);
    assert_eq!(s1.clamped_done, 16_384);
    assert_eq!(s1.around, "<past 16384 readable>");
    assert_eq!(
        s1.cap_note,
        " (pCommandHistory truncated at 16384; raw done=24945, raw count=68182)"
    );
    assert_eq!(s1.more_after_not_done, 68_182 - 24_945);

    let at_16k = bound_dred_history(16_384, 68_182, &hist_16k);
    assert!(at_16k.done_past_cap);
    assert_eq!(at_16k.around, "15 5 15 >cap");
    assert_eq!(
        at_16k.cap_note,
        " (pCommandHistory truncated at 16384; raw done=16384, raw count=68182)"
    );

    let before_16k = bound_dred_history(16_000, 68_182, &hist_16k);
    assert!(!before_16k.done_past_cap);
    assert_eq!(before_16k.clamped_done, 16_000);
    assert_eq!(before_16k.not_done_range, (16_000, 16_160));
    assert_eq!(
        before_16k.cap_note,
        " (pCommandHistory truncated at 16384; raw done=16000, raw count=68182)"
    );

    // Sub-cap truncation where hist_len < raw_count <= DRED_HISTORY_CAP (catches comparing against
    // DRED_HISTORY_CAP instead of hist_len).
    let subcap_trunc = bound_dred_history(16_000, 32_768, &hist_16k);
    assert!(!subcap_trunc.done_past_cap);
    assert_eq!(subcap_trunc.clamped_done, 16_000);
    assert_eq!(
        subcap_trunc.cap_note,
        " (pCommandHistory truncated at 16384; raw done=16000, raw count=32768)"
    );
    let subcap_at_edge = bound_dred_history(16_384, 32_768, &hist_16k);
    assert!(subcap_at_edge.done_past_cap);
    assert_eq!(subcap_at_edge.around, "15 5 15 >cap");
    assert_eq!(
        subcap_at_edge.cap_note,
        " (pCommandHistory truncated at 16384; raw done=16384, raw count=32768)"
    );

    // ReportWriterGuard clears writer TIDs on normal finish without aborting, and aborts on drop without finish.
    static TEST_WRITER: AtomicU32 = AtomicU32::new(0);
    static TEST_HIST_WRITER: AtomicU32 = AtomicU32::new(0);
    static TEST_ABORTED: AtomicBool = AtomicBool::new(false);
    fn set_hist(tid: u32) {
        TEST_HIST_WRITER.store(tid, Ordering::Release);
    }
    fn mark_abort() {
        TEST_ABORTED.store(true, Ordering::Release);
    }
    TEST_ABORTED.store(false, Ordering::Release);
    {
        let mut g = ReportWriterGuard::enter(42, &TEST_WRITER, set_hist, mark_abort);
        assert_eq!(TEST_WRITER.load(Ordering::Acquire), 42);
        assert_eq!(TEST_HIST_WRITER.load(Ordering::Acquire), 42);
        g.finish();
    }
    assert_eq!(TEST_WRITER.load(Ordering::Acquire), 0);
    assert_eq!(TEST_HIST_WRITER.load(Ordering::Acquire), 0);
    assert!(!TEST_ABORTED.load(Ordering::Acquire), "finished guard must not abort");

    {
        let _g = ReportWriterGuard::enter(99, &TEST_WRITER, set_hist, mark_abort);
        assert_eq!(TEST_WRITER.load(Ordering::Acquire), 99);
        assert_eq!(TEST_HIST_WRITER.load(Ordering::Acquire), 99);
    }
    assert_eq!(TEST_WRITER.load(Ordering::Acquire), 0);
    assert_eq!(TEST_HIST_WRITER.load(Ordering::Acquire), 0);
    assert!(TEST_ABORTED.load(Ordering::Acquire), "unwinding/unfinished guard must abort pending report");
}

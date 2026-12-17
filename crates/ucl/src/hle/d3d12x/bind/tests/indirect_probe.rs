use super::super::super::console_list::{Layout, Param};
use super::super::super::dred::probe::{
    Probe, Taken, ARGS_DONE_AT, COMPUTE_AT, COUNT_AT, MESH_AT, MESH_DONE_AT, PRIMS_AT, REC0_AT,
    RECCAP_AT, RECL_AT, RECS_DONE_AT, R_ARGS_STAMP, R_COMPUTE, R_COUNT, R_MESH, R_MESH_STAMP,
    R_PRIMS, R_REC0, R_RECCAP, R_RECL, R_RECS_STAMP, R_TITLE, SLOT_BYTES, TITLE_AT,
};
use super::super::indirect_probe::{
    build_record_seq, last_record, plan_arg_probe, plan_mesh_done_probe, plan_record_probe,
    probe_cmds, probe_op_counts, ArgProbe, ProbeCmd, RecordStep,
};
use super::super::indirect_executes::{format_root_args_summary, post_pass_stamp, PostPassStamp};
use super::super::two_pass_plans::{two_pass_plan, Records, TwoPassStep};
use windows::Win32::Graphics::Direct3D12::*;

fn base_arg_probe() -> ArgProbe {
    ArgProbe {
        at: 0x100,
        max: 10,
        stride: 16,
        mesh_offset: 4,
        vertices: 0,
        scaled: 0xA,
        src_buf: (0xB, 0x5000),
        count_buf: Some((0xC, 0x9000)),
        cap: 100,
        split: 1,
        region: 0x10_0000,
        record_bytes: 1024,
        max_vertices: 128,
        vert_dwords: 20,
        max_primitives: 128,
    }
}

fn sample_taken() -> Taken {
    Taken { seq: 3, ring_raw: 0xD, slot_off: 0x300, slot_va: 0x7000_0300 }
}

#[test]
fn probe_commands_are_first_three_and_last() {
    assert_eq!(probe_cmds(1), [0, u32::MAX, u32::MAX, u32::MAX]);
    assert_eq!(probe_cmds(2), [0, 1, u32::MAX, u32::MAX]);
    assert_eq!(probe_cmds(4), [0, 1, 2, 3]);
    assert_eq!(probe_cmds(100), [0, 1, 2, 99]);
}

#[test]
fn arg_probe_lands_at_its_fields() {
    let p = base_arg_probe();
    let t = sample_taken();
    let plan = plan_arg_probe(&p, &t);
    assert_eq!(plan.n, 16, "1 barrier + 13 copies + 1 barrier + 1 stamp");

    let ia = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
    let cm = D3D12_RESOURCE_STATE_COMMON;
    let cs = D3D12_RESOURCE_STATE_COPY_SOURCE;
    assert_eq!(
        plan.cmds[0],
        ProbeCmd::Barrier { n: 3, b: [(0xA, ia, cs), (0xB, cm, cs), (0xC, cm, cs)] }
    );
    assert_eq!(
        plan.cmds[14],
        ProbeCmd::Barrier { n: 3, b: [(0xA, cs, ia), (0xB, cs, cm), (0xC, cs, cm)] }
    );

    assert_eq!(
        plan.cmds[1],
        ProbeCmd::Copy {
            dst: 0xD,
            dst_off: 0x300 + COUNT_AT as u64,
            src: 0xC,
            src_off: 0x9000,
            bytes: 4,
            bit: R_COUNT,
        }
    );

    // Slot 3 holds k = 9: copies live at indices 11, 12, 13 (after count + slots 0..2).
    assert_eq!(
        plan.cmds[11],
        ProbeCmd::Copy {
            dst: 0xD,
            dst_off: 0x300 + TITLE_AT as u64 + 36,
            src: 0xB,
            src_off: 0x5000 + 9 * 16 + 4,
            bytes: 12,
            bit: R_TITLE << 3,
        }
    );
    assert_eq!(
        plan.cmds[12],
        ProbeCmd::Copy {
            dst: 0xD,
            dst_off: 0x300 + COMPUTE_AT as u64 + 36,
            src: 0xA,
            src_off: 0x100 + 9 * 16 + 4,
            bytes: 12,
            bit: R_COMPUTE << 3,
        }
    );
    assert_eq!(
        plan.cmds[13],
        ProbeCmd::Copy {
            dst: 0xD,
            dst_off: 0x300 + MESH_AT as u64 + 48,
            src: 0xA,
            src_off: 0x100 + 160 + 9 * 16 + 4,
            bytes: 12,
            bit: R_MESH << 3,
        }
    );

    assert_eq!(
        plan.cmds[15],
        ProbeCmd::Stamp {
            va: 0x7000_0300 + ARGS_DONE_AT as u64,
            value: 3,
            bit: R_ARGS_STAMP,
        }
    );
}

#[test]
fn count_in_the_src_window_is_transitioned_once() {
    let mut p = base_arg_probe();
    p.count_buf = Some((0xB, 0x9000));
    let plan = plan_arg_probe(&p, &sample_taken());
    match plan.cmds[0] {
        ProbeCmd::Barrier { n, b } => {
            assert_eq!(n, 2);
            assert_eq!(b[0].0, 0xA);
            assert_eq!(b[1].0, 0xB);
        }
        other => panic!("expected opening barrier, got {other:?}"),
    }
    match plan.cmds[plan.n - 2] {
        ProbeCmd::Barrier { n, b } => {
            assert_eq!(n, 2);
            assert_eq!(b[0].0, 0xA);
            assert_eq!(b[1].0, 0xB);
        }
        other => panic!("expected closing barrier, got {other:?}"),
    }
}

#[test]
fn vertex_variant_copies_the_draws() {
    let mut p = base_arg_probe();
    p.vertices = 128;
    p.max = 1;
    p.stride = 12;
    p.at = 0;
    p.mesh_offset = 0;
    p.count_buf = None;
    let plan = plan_arg_probe(&p, &sample_taken());
    let mesh_copy = plan.cmds[..plan.n]
        .iter()
        .find(|c| matches!(c, ProbeCmd::Copy { bit, .. } if *bit == R_MESH))
        .expect("mesh/draw copy missing");
    assert_eq!(
        *mesh_copy,
        ProbeCmd::Copy {
            dst: 0xD,
            dst_off: 0x300 + MESH_AT as u64,
            src: 0xA,
            src_off: 24,
            bytes: 16,
            bit: R_MESH,
        }
    );

    // Multi-command vertex variant with stride != 16: draws are packed by DRAW_COMMAND_BYTES (16),
    // not by the title's command stride (catches `k * DRAW_COMMAND_BYTES` mutated to `k_off`).
    let mut multi = base_arg_probe();
    multi.vertices = 128;
    multi.max = 5;
    multi.stride = 20;
    multi.mesh_offset = 4;
    multi.at = 0x100;
    multi.count_buf = None;
    let mplan = plan_arg_probe(&multi, &sample_taken());
    let commands = 5u64 * 20;
    for (i, k) in [0u64, 1, 2, 4].into_iter().enumerate() {
        let bit = R_MESH << i;
        let copy = mplan.cmds[..mplan.n]
            .iter()
            .find(|c| matches!(c, ProbeCmd::Copy { bit: b, .. } if *b == bit))
            .expect("vertex draw copy missing");
        assert_eq!(
            *copy,
            ProbeCmd::Copy {
                dst: 0xD,
                dst_off: 0x300 + (MESH_AT + 16 * i) as u64,
                src: 0xA,
                src_off: 0x100 + 2 * commands + k * 16,
                bytes: 16,
                bit,
            }
        );
    }
}

#[test]
fn no_count_buffer_no_count_copy() {
    let mut p = base_arg_probe();
    p.max = 1;
    p.count_buf = None;
    let plan = plan_arg_probe(&p, &sample_taken());
    assert_eq!(plan.n, 6, "3 copies + 2 barriers + 1 stamp for max 1 without count");
    assert!(
        !plan.cmds[..plan.n].iter().any(|c| matches!(c, ProbeCmd::Copy { bit, .. } if *bit == R_COUNT)),
        "unexpected R_COUNT copy when count_buf is None"
    );
}

fn base_record_probe() -> Probe {
    Probe {
        seq: 3,
        cap: 3115,
        region: 32 << 20,
        record_bytes: 10768,
        max_vertices: 128,
        vert_dwords: 20,
        max_primitives: 128,
        last: 41,
        ..Default::default()
    }
}

#[test]
fn record_copies_use_region_offset_and_record_size() {
    let p = base_record_probe();
    let slot_off = (3 * SLOT_BYTES) as u64;
    let slot_va = 0x7000_0000 + slot_off;
    let plan = plan_record_probe(0xE, 0x20_0000, &p, 0xD, slot_va);
    assert_eq!(plan.n, 5, "4 copies + 1 stamp");
    assert_eq!(
        plan.cmds[0],
        ProbeCmd::Copy {
            dst: 0xD,
            dst_off: slot_off + REC0_AT as u64,
            src: 0xE,
            src_off: 0x20_0000,
            bytes: 16,
            bit: R_REC0,
        }
    );
    assert_eq!(
        plan.cmds[1],
        ProbeCmd::Copy {
            dst: 0xD,
            dst_off: slot_off + PRIMS_AT as u64,
            src: 0xE,
            src_off: 0x20_0000 + (4 + 128 * 20) * 4,
            bytes: 16,
            bit: R_PRIMS,
        }
    );
    assert_eq!(
        plan.cmds[2],
        ProbeCmd::Copy {
            dst: 0xD,
            dst_off: slot_off + RECL_AT as u64,
            src: 0xE,
            src_off: 0x20_0000 + 41 * 10768,
            bytes: 16,
            bit: R_RECL,
        }
    );
    assert_eq!(
        plan.cmds[3],
        ProbeCmd::Copy {
            dst: 0xD,
            dst_off: slot_off + RECCAP_AT as u64,
            src: 0xE,
            src_off: 0x20_0000 + 3114 * 10768,
            bytes: 16,
            bit: R_RECCAP,
        }
    );
    assert_eq!(
        plan.cmds[4],
        ProbeCmd::Stamp {
            va: slot_va + RECS_DONE_AT as u64,
            value: 3,
            bit: R_RECS_STAMP,
        }
    );
}

#[test]
fn few_primitives_copy_fewer_bytes() {
    let mut p = base_record_probe();
    p.max_primitives = 2;
    let plan = plan_record_probe(0xE, 0x20_0000, &p, 0xD, 0x7000_0300);
    let prims = plan.cmds[..plan.n]
        .iter()
        .find(|c| matches!(c, ProbeCmd::Copy { bit, .. } if *bit == R_PRIMS))
        .expect("R_PRIMS copy missing");
    assert!(matches!(prims, ProbeCmd::Copy { bytes: 8, .. }), "got {prims:?}");
}

#[test]
fn no_primitives_no_primitive_copy() {
    let mut p = base_record_probe();
    p.max_primitives = 0;
    let plan = plan_record_probe(0xE, 0x20_0000, &p, 0xD, 0x7000_0300);
    assert_eq!(plan.n, 4, "3 copies + 1 stamp without primitives");
    assert!(
        !plan.cmds[..plan.n].iter().any(|c| matches!(c, ProbeCmd::Copy { bit, .. } if *bit == R_PRIMS)),
        "unexpected zero-byte R_PRIMS copy when max_primitives == 0"
    );
}

#[test]
fn last_record_comes_from_the_cpu_read() {
    assert_eq!(last_record(Some([2, 3, 1]), 100), 5);
    assert_eq!(last_record(Some([1000, 1, 1]), 100), 99);
    assert_eq!(last_record(Some([0, 1, 1]), 100), u32::MAX);
    assert_eq!(last_record(None, 100), u32::MAX);
}

#[test]
fn record_probe_op_order_and_counts_match_dred_ops() {
    let mut arg_p = base_arg_probe();
    arg_p.max = 1;
    arg_p.count_buf = None;
    let arg_plan = plan_arg_probe(&arg_p, &sample_taken());

    let p = base_record_probe();
    let rec_plan = plan_record_probe(0xE, 0x20_0000, &p, 0xD, 0x7000_0300);
    let seq = build_record_seq(&rec_plan);
    let (arg_ops, rec_ops) = probe_op_counts(&arg_plan, &p);

    assert_eq!(arg_ops, 6, "max-1 no-count args probe: 2 barriers + 3 copies + 1 stamp");
    assert_eq!(seq.n, 7, "open barrier + 4 copies + close barrier + 1 stamp");
    assert_eq!(rec_ops, seq.n as u8, "rec_ops must equal emitted DRED op count");

    // Pin exact DRED op order: OpenBarrier, Copy*, CloseBarrier, Stamp (stamp MUST follow CloseBarrier).
    let dred_ops: Vec<i32> = seq.steps[..seq.n]
        .iter()
        .map(|s| match s {
            RecordStep::OpenBarrier | RecordStep::CloseBarrier => {
                D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER.0
            }
            RecordStep::Copy(_) => D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION.0,
            RecordStep::Stamp(_) => D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE.0,
        })
        .collect();
    assert_eq!(dred_ops, vec![15, 7, 7, 7, 7, 15, 26]);
    assert_eq!(seq.steps[0], RecordStep::OpenBarrier);
    assert_eq!(seq.steps[seq.n - 2], RecordStep::CloseBarrier);
    assert!(matches!(seq.steps[seq.n - 1], RecordStep::Stamp(_)));

    // Without primitives (3 copies), rec_ops drops by 1 and still matches seq.n.
    let mut no_prims = base_record_probe();
    no_prims.max_primitives = 0;
    let no_prims_seq = build_record_seq(&plan_record_probe(0xE, 0x20_0000, &no_prims, 0xD, 0x7000_0300));
    let (_, no_prims_rec_ops) = probe_op_counts(&arg_plan, &no_prims);
    assert_eq!(no_prims_rec_ops, 6);
    assert_eq!(no_prims_rec_ops, no_prims_seq.n as u8);
}

#[test]
fn mesh_done_probe_targets_mesh_done_offset_and_bit() {
    let p = base_record_probe();
    let slot_va = 0x7000_0300u64;
    let cmd = plan_mesh_done_probe(&p, slot_va);
    assert_eq!(
        cmd,
        ProbeCmd::Stamp {
            va: slot_va + MESH_DONE_AT as u64,
            value: p.seq as u32,
            bit: R_MESH_STAMP,
        },
    );
    assert!(ARGS_DONE_AT < RECS_DONE_AT && RECS_DONE_AT < MESH_DONE_AT);

    // Ordering across a 1-command and 3-command two-pass plan: Records strictly after compute(0),
    // MeshDone strictly after the final pass-through (!compute, k == max - 1).
    for max in [1u32, 3] {
        let plan = two_pass_plan(max, Records::Whole, None);
        let emitted: Vec<(u32, bool, PostPassStamp)> = plan
            .iter()
            .filter_map(|&step| match step {
                TwoPassStep::Pass { k, compute, .. } => Some((k, compute, post_pass_stamp(compute, k, max))),
                TwoPassStep::Barrier => None,
            })
            .collect();
        let rec_idx = emitted.iter().position(|e| e.2 == PostPassStamp::Records).expect("Records stamp");
        let mesh_idx = emitted.iter().position(|e| e.2 == PostPassStamp::MeshDone).expect("MeshDone stamp");
        assert_eq!(emitted.iter().filter(|e| e.2 == PostPassStamp::Records).count(), 1);
        assert_eq!(emitted.iter().filter(|e| e.2 == PostPassStamp::MeshDone).count(), 1);
        assert!(rec_idx < mesh_idx, "MeshDone must follow Records: {emitted:?}");
        assert_eq!(emitted[rec_idx], (0, true, PostPassStamp::Records));
        assert_eq!(emitted[mesh_idx], (max - 1, false, PostPassStamp::MeshDone));
        assert_eq!(mesh_idx, emitted.len() - 1, "MeshDone must be on the final pass: {emitted:?}");
    }
}

#[test]
fn format_root_args_summary_covers_layout_and_raw_fallback() {
    let layout = Layout {
        params: vec![
            Param::Table { at: 0 },
            Param::Descriptor { at: 4 },
            Param::Constants { at: 12, count: 6 },
        ],
        size: 36,
        ..Default::default()
    };
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0x1234u32.to_le_bytes());
    bytes.extend_from_slice(&0x0000_0003_dead_beefu64.to_le_bytes());
    for v in 1u32..=6 {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let s = format_root_args_summary(Some(&layout), &bytes);
    assert_eq!(
        s,
        "p0:tbl=0x1234 p1:va=0x3deadbeef p2:c[6]=[0x1,0x2,0x3,0x4,..]"
    );

    let raw = format_root_args_summary(None, &bytes[..12]);
    assert!(raw.starts_with("raw(12B)=[0x1234,"), "{raw}");
    let short = format_root_args_summary(Some(&layout), &bytes[..2]);
    assert!(short.contains("p0:tbl=<short>") && short.contains("p1:va=<short>"), "{short}");
}

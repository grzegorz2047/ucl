use super::*;
use crate::gpu::rdna2::encode;

const V: u64 = 256;
type I = (&'static str, &'static str, Vec<(&'static str, u64)>);

/// The form of every compare in `prog` (`S_ENDPGM` appended), in order.
fn forms_of_width(prog: &[I], wave64: bool) -> Vec<Option<Form>> {
    let mut code: Vec<u8> = prog.iter().flat_map(|(n, e, f)| encode(n, e, f, None).unwrap_or_else(|err| panic!("{n}: {err}"))).collect();
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut insts = Vec::new();
    let mut off = 0;
    while off < code.len() {
        let d = rdna2::decode(&code[off..], off as u64).unwrap();
        off += d.len;
        insts.push(d);
    }
    rdna2::resolve_far_jumps(&mut insts);
    let f = forms(&insts, wave64);
    insts.iter().filter(|d| is_site(d)).map(|d| f.get(&d.pc).copied()).collect()
}
fn forms_of(prog: &[I]) -> Vec<Option<Form>> {
    forms_of_width(prog, true)
}
fn sop1(n: &'static str, d: u64, s: u64) -> I {
    (n, "ENC_SOP1", vec![("SDST", d), ("SSRC0", s)])
}
fn sop2(n: &'static str, d: u64, a: u64, b: u64) -> I {
    (n, "ENC_SOP2", vec![("SDST", d), ("SSRC0", a), ("SSRC1", b)])
}
fn cmp(src1: u64) -> I {
    ("V_CMP_LT_F32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", src1)])
}
fn dpp(dst: u64, src: u64) -> I {
    ("V_MOV_B32", "VOP1_VOP_DPP16", vec![("VDST", dst), ("SRC0", 0xFA), ("VSRC0", src), ("DPP_CTRL", 0xB1), ("ROW_MASK", 0xF), ("BANK_MASK", 0xF)])
}
fn branch(n: &'static str, words: u64) -> I {
    (n, "ENC_SOPP", vec![("SIMM16", words)])
}

#[test]
fn masks_read_lane_by_lane_or_restored_before_derivatives_take_the_cheap_forms() {
    let wqm = sop1("S_WQM_B64", 126, 126);
    // v_cndmask alone reads it: the own bit
    assert_eq!(forms_of(&[wqm.clone(), cmp(2), ("V_CNDMASK_B32", "ENC_VOP2", vec![("VDST", 4), ("SRC0", 128), ("VSRC1", 2)])]), [Some(Form::Own)]);
    // EXEC from it, restored before the DPP derivative: the local form
    let save = sop1("S_AND_SAVEEXEC_B64", 22, 106);
    let mov = ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 7), ("SRC0", V + 3)]);
    let restore = sop1("S_MOV_B64", 126, 22);
    assert_eq!(forms_of(&[wqm.clone(), cmp(3), save.clone(), mov.clone(), restore.clone(), dpp(8, 7)]), [Some(Form::Local)]);
    // the DPP under that EXEC reads the source lane's bit of the reader's copy: kept
    assert_eq!(forms_of(&[wqm.clone(), cmp(3), save, mov, dpp(8, 7), restore]), [None]);
    // scalar operands: cond ? EXEC : 0
    let ucmp = ("V_CMP_LT_F32", "ENC_VOP3", vec![("VDST", 106), ("SRC0", 4), ("SRC1", 128)]);
    assert_eq!(forms_of(&[wqm, ucmp, sop1("S_AND_SAVEEXEC_B64", 22, 106), dpp(8, 7)]), [Some(Form::Uniform)]);
}

#[test]
fn masks_read_across_lanes_keep_the_quad_form() {
    let wqm = sop1("S_WQM_B64", 126, 126);
    // s_cbranch_vccz: a helper lane's bit alone sends the live lanes into the block
    assert_eq!(forms_of(&[wqm.clone(), cmp(2), sop2("S_AND_B64", 106, 126, 106), branch("S_CBRANCH_VCCZ", 1), ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 7), ("SRC0", 128)])]), [None]);
    // waterfall loop: v_readfirstlane picks the first lane of an EXEC that carries the mask
    let body: Vec<I> = vec![
        ("V_READFIRSTLANE_B32", "ENC_VOP1", vec![("VDST", 4), ("SRC0", V + 2)]),
        ("V_CMP_EQ_F32", "ENC_VOPC", vec![("SRC0", 4), ("VSRC1", 2)]),
        sop1("S_AND_SAVEEXEC_B64", 26, 106),
        sop2("S_XOR_B64", 126, 26, 126),
    ];
    let mut prog = vec![wqm, sop1("S_MOV_B64", 24, 126)];
    prog.extend(body);
    prog.push(branch("S_CBRANCH_EXECNZ", (-5i64) as u16 as u64));
    prog.push(sop1("S_MOV_B64", 126, 24));
    assert_eq!(forms_of(&prog), [None]);
}

#[test]
fn a_kill_mask_of_live_lanes_stays_exact() {
    // s20 = the entry EXEC (live lanes only); a v_cmpx kill clears its lanes from it, and
    // the branch on SCC (any pixel left) sees no helper bit: the local form is enough
    let prog: Vec<I> = vec![
        sop1("S_MOV_B64", 20, 126),
        sop1("S_WQM_B64", 126, 126),
        ("V_CMPX_LT_F32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 2)]),
        sop2("S_ANDN2_B64", 20, 20, 126),
        branch("S_CBRANCH_SCC0", 2),
        sop1("S_WQM_B64", 2, 20),
        sop2("S_AND_B64", 126, 126, 2),
    ];
    assert_eq!(forms_of(&prog), [Some(Form::Local)]);
}

#[test]
fn wave32_compare_does_not_kill_neighbor_sgpr_in_liveness_or_taint() {
    // Wave32 PS: `v_cmp -> s21`, then `v_cmp -> s20`, then `s_bcnt1 s21` (CharlyRien's repro).
    // Under wave64 liveness/taint, `v_cmp -> s20` wrongly treated `s21` as killed and gave
    // the first compare `Form::Own` (or cleared its taint). Under wave32 it must keep the
    // per-quad form (`None`) because `s_bcnt1` reads `s21` whole.
    let prog: Vec<I> = vec![
        sop1("S_WQM_B32", 126, 126),
        ("V_CMP_LT_F32", "ENC_VOP3", vec![("VDST", 21), ("SRC0", 128), ("SRC1", V + 2)]),
        ("V_CMP_GT_F32", "ENC_VOP3", vec![("VDST", 20), ("SRC0", 128), ("SRC1", V + 3)]),
        sop1("S_BCNT1_I32_B32", 22, 21),
    ];
    assert_eq!(forms_of_width(&prog, false), [None, Some(Form::Own)]);

    // Same neighbor-write pattern, where `s21` is instead used by `s_and_saveexec_b32`:
    // it must get `Form::Local`, not `Form::Own`.
    let prog_local: Vec<I> = vec![
        sop1("S_WQM_B32", 126, 126),
        ("V_CMP_LT_F32", "ENC_VOP3", vec![("VDST", 21), ("SRC0", 128), ("SRC1", V + 2)]),
        ("V_CMP_GT_F32", "ENC_VOP3", vec![("VDST", 20), ("SRC0", 128), ("SRC1", V + 3)]),
        sop1("S_AND_SAVEEXEC_B32", 22, 21),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 7), ("SRC0", V + 3)]),
        sop1("S_MOV_B32", 126, 22),
    ];
    assert_eq!(forms_of_width(&prog_local, false), [Some(Form::Local), Some(Form::Own)]);
}

#[test]
fn mimg_quad_ops_in_conditional_branch_refuse_local_form() {
    let wqm = sop1("S_WQM_B64", 126, 126);
    let save = sop1("S_AND_SAVEEXEC_B64", 22, 106);
    // ENC_MIMG is 8 bytes (2 dwords), so SIMM16 = 2 jumps directly to the EXEC restore.
    let skip_mimg = branch("S_CBRANCH_EXECZ", 2);
    let restore = sop1("S_MOV_B64", 126, 22);
    let mimg = |name: &'static str, sampled: bool| -> I {
        let mut f = vec![("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("DMASK", 0xF), ("DIM", 1)];
        if sampled {
            f.push(("SSAMP", 6));
        }
        (name, "ENC_MIMG", f)
    };

    // Implicit-LOD samples, IMAGE_GET_LOD, and comparison-with-gradient/explicit-LOD samples
    // depend on 2x2 quad neighbors -> conditional branch around them must keep the per-quad form (`None`).
    for op in ["IMAGE_SAMPLE", "IMAGE_SAMPLE_B", "IMAGE_GET_LOD", "IMAGE_SAMPLE_C_D", "IMAGE_SAMPLE_C_CD", "IMAGE_SAMPLE_C_L"] {
        let p = [wqm.clone(), cmp(3), save.clone(), skip_mimg.clone(), mimg(op, true), restore.clone()];
        assert_eq!(forms_of(&p), [None], "{op} must refuse Form::Local in conditional branch");
    }

    // Explicit-LOD samples, non-comparison explicit-gradient samples, loads, stores, and gathers
    // do not need quad helper derivatives -> keep `Form::Local`.
    for (op, sampled) in [
        ("IMAGE_SAMPLE_LZ", true),
        ("IMAGE_SAMPLE_L", true),
        ("IMAGE_SAMPLE_D", true),
        ("IMAGE_GATHER4", true),
        ("IMAGE_LOAD", false),
        ("IMAGE_STORE", false),
    ] {
        let p = [wqm.clone(), cmp(3), save.clone(), skip_mimg.clone(), mimg(op, sampled), restore.clone()];
        assert_eq!(forms_of(&p), [Some(Form::Local)], "{op} should keep Form::Local in conditional branch");
    }
}

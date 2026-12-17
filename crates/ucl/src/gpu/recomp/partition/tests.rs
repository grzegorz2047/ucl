#![cfg(feature = "t-recomp")]
use super::*;
use crate::gpu::rdna2::encode;

const V: u64 = 256;
type I = (&'static str, &'static str, &'static [(&'static str, u64)], Option<u32>);

fn program(lines: &[I]) -> Vec<Decoded> {
    let mut bytes: Vec<u8> = lines.iter().flat_map(|(n, e, f, l)| encode(n, e, f, *l).unwrap_or_else(|x| panic!("{n}: {x}"))).collect();
    bytes.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        let d = rdna2::decode(&bytes[off..], off as u64).unwrap();
        off += d.len;
        out.push(d);
    }
    rdna2::resolve_far_jumps(&mut out);
    out
}

fn reasons(lines: &[I]) -> Vec<&'static str> {
    let p = classify(&program(lines));
    assert_eq!(p.tier == Tier::Exact, p.reasons.is_empty());
    p.reasons.into_iter().collect()
}

// export v0..v3 (a pixel's colour)
const EXP: I = ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None);
// vcc = v4 > v5 (per pixel)
const CMP: I = ("V_CMP_GT_F32", "ENC_VOPC", &[("SRC0", V + 4), ("VSRC1", 5)], None);
// s[10:11] = exec; exec &= vcc
const NARROW: I = ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", VCC as u64)], None);
const RESTORE: I = ("S_OR_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64), ("SSRC1", 10)], None);
// v0 = 1.0
const BODY: I = ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 242)], None);

#[test]
fn per_lane_code_is_exact() {
    assert_eq!(reasons(&[BODY, EXP]), Vec::<&str>::new());
}

#[test]
fn an_if_that_narrows_exec_and_skips_to_the_join_is_exact() {
    // 0 cmp, 1 saveexec, 2 execz → 4; 3 body; 4 restore, 5 exp
    let p: &[I] = &[CMP, NARROW, ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 1)], None), BODY, RESTORE, EXP];
    assert_eq!(reasons(&p), Vec::<&str>::new());
}

#[test]
fn a_vcc_vote_whose_side_runs_with_the_whole_exec_may_differ() {
    // 0 cmp, 1 vccz → 3; 2 body (every lane of the wave, whatever it voted); 3 exp
    let p: &[I] = &[CMP, ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)], None), BODY, EXP];
    assert_eq!(reasons(&p), vec!["vote-branch"]);
}

#[test]
fn a_vcc_vote_that_narrows_exec_first_is_exact() {
    // 0 cmp, 1 vccz → 5; 2 saveexec vcc, 3 body, 4 restore; 5 exp
    let p: &[I] = &[CMP, ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 3)], None), NARROW, BODY, RESTORE, EXP];
    assert_eq!(reasons(&p), Vec::<&str>::new());
}

#[test]
fn a_vote_on_a_compare_of_values_every_lane_has_is_exact() {
    // vcc = s2 > s3 for every lane, under the launch exec: each half votes as the wave does
    const UCMP: I = ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 2), ("VSRC1", 7)], None);
    const UV7: I = ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 3)], None);
    let p: &[I] = &[UV7, UCMP, ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)], None), BODY, EXP];
    assert_eq!(reasons(&p), Vec::<&str>::new());
}

#[test]
fn whole_quad_mode_at_the_start_keeps_the_launch_mask() {
    // s[88:89] = exec; exec = wqm(exec); a uniform compare then votes as the wave does
    const SAVE: I = ("S_MOV_B64", "ENC_SOP1", &[("SDST", 88), ("SSRC0", EXEC as u64)], None);
    const WQM: I = ("S_WQM_B64", "ENC_SOP1", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64)], None);
    const UCMP: I = ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 2), ("VSRC1", 7)], None);
    const UV7: I = ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 3)], None);
    let p: &[I] = &[SAVE, WQM, UV7, UCMP, ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)], None), BODY, EXP];
    assert_eq!(reasons(p), Vec::<&str>::new());
}

#[test]
fn an_scc_vote_on_a_mask_is_exact_when_its_side_narrows_exec_to_it() {
    // s[0:1] = vcc & exec (scc: not empty); scc0 → join; exec = s[0:1] (saved in s[2:3]); body; restore
    const AND: I = ("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", VCC as u64), ("SSRC1", EXEC as u64)], None);
    const SAVE: I = ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 0)], None);
    const BACK: I = ("S_OR_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64), ("SSRC1", 2)], None);
    let p: &[I] = &[CMP, AND, ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 3)], None), SAVE, BODY, BACK, EXP];
    assert_eq!(reasons(p), Vec::<&str>::new());
    // the same vote with the side running under the whole exec
    let q: &[I] = &[CMP, AND, ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)], None), BODY, EXP];
    assert_eq!(reasons(q), vec!["vote-branch"]);
}

#[test]
fn an_early_out_when_every_pixel_is_discarded_is_exact() {
    // 0 s[88:89] = exec, 1 cmp, 2 s[88:89] &= ~vcc (discard), 3 scc0 → 7; 4 exec = wqm(s[88:89]),
    // 5 exp (8 bytes), 6 end; 7 null export, 8 end
    const SAVE: I = ("S_MOV_B64", "ENC_SOP1", &[("SDST", 88), ("SSRC0", EXEC as u64)], None);
    const KILL: I = ("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 88), ("SSRC0", 88), ("SSRC1", VCC as u64)], None);
    const LIVE: I = ("S_WQM_B64", "ENC_SOP1", &[("SDST", EXEC as u64), ("SSRC0", 88)], None);
    const NULL: I = ("EXP", "ENC_EXP", &[("TGT", 9), ("EN", 0), ("VSRC0", 0), ("VSRC1", 0), ("VSRC2", 0), ("VSRC3", 0), ("DONE", 1), ("VM", 1)], None);
    let p: &[I] = &[SAVE, CMP, KILL, ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 4)], None), LIVE, EXP, ("S_ENDPGM", "ENC_SOPP", &[], None), NULL];
    assert_eq!(reasons(p), Vec::<&str>::new());
}

#[test]
fn a_discard_early_out_that_narrows_through_a_whole_quad_copy_is_exact() {
    // as above, with the compiler's form of the narrowing: s[90:91] = wqm(s[88:89]) (and a
    // scalar load), then exec &= s[90:91]
    const SAVE: I = ("S_MOV_B64", "ENC_SOP1", &[("SDST", 88), ("SSRC0", EXEC as u64)], None);
    const KILL: I = ("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 88), ("SSRC0", 88), ("SSRC1", VCC as u64)], None);
    const WQM: I = ("S_WQM_B64", "ENC_SOP1", &[("SDST", 90), ("SSRC0", 88)], None);
    const LOAD: I = ("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 2), ("OFFSET", 0), ("SOFFSET", 125)], None);
    const LIVE: I = ("S_AND_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64), ("SSRC1", 90)], None);
    const NULL: I = ("EXP", "ENC_EXP", &[("TGT", 9), ("EN", 0), ("VSRC0", 0), ("VSRC1", 0), ("VSRC2", 0), ("VSRC3", 0), ("DONE", 1), ("VM", 1)], None);
    const END: I = ("S_ENDPGM", "ENC_SOPP", &[], None);
    // (branch offsets in dwords: a scalar load, an export and an imm32 are two)
    let scc0 = |n: u64| -> I {
        ("S_CBRANCH_SCC0", "ENC_SOPP", match n { 7 => &[("SIMM16", 7)], 6 => &[("SIMM16", 6)], _ => &[("SIMM16", 5)] }, None)
    };
    let p: &[I] = &[SAVE, CMP, KILL, scc0(7), WQM, LOAD, LIVE, EXP, END, NULL];
    assert_eq!(reasons(p), Vec::<&str>::new());
    // lane work before the narrowing: the half whose pixels are all discarded would skip it
    let q: &[I] = &[SAVE, CMP, KILL, scc0(6), WQM, BODY, LIVE, EXP, END, NULL];
    assert_eq!(reasons(q), vec!["vote-branch"]);
    // a narrowing by a mask that is not the vote's (the compare's lanes: not empty in that half)
    const OTHER: I = ("S_WQM_B64", "ENC_SOP1", &[("SDST", 90), ("SSRC0", VCC as u64)], None);
    let r: &[I] = &[SAVE, CMP, KILL, scc0(5), OTHER, LIVE, EXP, END, NULL];
    assert_eq!(reasons(r), vec!["vote-branch"]);
    // a mode register written before the narrowing is the wave's, not the half's
    const MODE: I = ("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", 1), ("SDST", 0)], Some(0));
    let s: &[I] = &[SAVE, CMP, KILL, scc0(7), WQM, MODE, LIVE, EXP, END, NULL];
    assert_eq!(reasons(s), vec!["vote-branch"]);
}

#[test]
fn a_load_from_an_address_every_lane_has_gives_a_value_every_lane_has() {
    // v7 = buffer[s[4:7]] at offset 0 (no VGPR address); vcc = s2 > v7; vccz over code
    const LOAD: I = ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 7), ("SRSRC", 1), ("SOFFSET", 128)], None);
    const UCMP: I = ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 2), ("VSRC1", 7)], None);
    let p: &[I] = &[LOAD, UCMP, ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)], None), BODY, EXP];
    assert_eq!(reasons(p), Vec::<&str>::new());
}

#[test]
fn a_scalar_condition_selected_into_a_mask_is_a_vote_every_half_takes_as_the_wave() {
    // scc = s0 < s1; s[10:11] = scc ? exec : 0; vcc = exec & s[10:11]; vccnz → 6 over code on both sides
    const SCMP: I = ("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 1)], None);
    const SEL: I = ("S_CSELECT_B64", "ENC_SOP2", &[("SDST", 10), ("SSRC0", EXEC as u64), ("SSRC1", 128)], None);
    const VAND: I = ("S_AND_B64", "ENC_SOP2", &[("SDST", VCC as u64), ("SSRC0", EXEC as u64), ("SSRC1", 10)], None);
    const ELSE: I = ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 240)], None);
    let p: &[I] = &[SCMP, SEL, VAND, ("S_CBRANCH_VCCNZ", "ENC_SOPP", &[("SIMM16", 2)], None), ELSE, ("S_BRANCH", "ENC_SOPP", &[("SIMM16", 1)], None), BODY, EXP];
    assert_eq!(reasons(p), Vec::<&str>::new());
}

#[test]
fn a_scalar_written_behind_a_vote_and_read_after_the_join_may_differ() {
    // 0 cmp, 1 saveexec, 2 execz → 4; 3 s5 = 1 (only where some lane voted yes); 4 restore,
    // 5 v0 = s5, 6 exp
    const DEF: I = ("S_MOV_B32", "ENC_SOP1", &[("SDST", 5), ("SSRC0", 129)], None);
    const USE: I = ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 5)], None);
    let p: &[I] = &[CMP, NARROW, ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 1)], None), DEF, RESTORE, USE, EXP];
    assert_eq!(reasons(p), vec!["stale-scalar"]);
    // not read after the join: exact
    let q: &[I] = &[CMP, NARROW, ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 1)], None), DEF, RESTORE, EXP];
    assert_eq!(reasons(q), Vec::<&str>::new());
}

#[test]
fn a_scalar_behind_a_vote_every_half_takes_as_the_wave_is_exact() {
    // a compare of values every lane has, under the launch exec: every half takes the same side
    const UCMP: I = ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 2), ("VSRC1", 7)], None);
    const UV7: I = ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 3)], None);
    const DEF: I = ("S_MOV_B32", "ENC_SOP1", &[("SDST", 5), ("SSRC0", 129)], None);
    const USE: I = ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 5)], None);
    let p: &[I] = &[UV7, UCMP, ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)], None), DEF, USE, EXP];
    assert_eq!(reasons(p), Vec::<&str>::new());
}

// ----- counter-examples from the review of #517 (each was Exact and exports something else
// when the wave is cut)

#[test]
fn a_value_written_under_a_narrowed_exec_is_not_every_lanes() {
    // v6 = s5; if (v4 > v5) v6 = s6; s0 = first lane's v6; export it
    let p: &[I] = &[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 5)], None),
        CMP,
        NARROW,
        ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 1)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 6)], None),
        RESTORE,
        ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 6)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 0)], None),
        EXP,
    ];
    assert!(reasons(p).contains(&"cross-lane"));
}

#[test]
fn a_per_lane_select_is_not_every_lanes() {
    // v7 = s3; v6 = vcc ? v7 : 0 (vcc per pixel); s0 = first lane's v6; export it
    let p: &[I] = &[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 3)], None),
        CMP,
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 128), ("VSRC1", 7)], None),
        ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 6)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 0)], None),
        EXP,
    ];
    assert!(reasons(p).contains(&"cross-lane"));
}

#[test]
fn a_vote_read_as_a_number_may_differ() {
    // scc = (vcc != 0); s20 = scc ? s6 : s5; export s20
    let p: &[I] = &[
        CMP,
        ("S_CMP_LG_U64", "ENC_SOPC", &[("SSRC0", VCC as u64), ("SSRC1", 128)], None),
        ("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 20), ("SSRC0", 6), ("SSRC1", 5)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 20)], None),
        EXP,
    ];
    assert!(!reasons(p).is_empty());
}

#[test]
fn a_mask_word_moved_into_another_register_is_still_a_mask() {
    // s20 = exec_lo; v0 = s20; export
    let p: &[I] = &[("S_MOV_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", EXEC as u64)], None), ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 20)], None), EXP];
    assert_eq!(reasons(p), vec!["mask-data"]);
}

#[test]
fn a_write_that_keeps_the_old_value_keeps_its_taint() {
    // s20 = popcount(exec); s20 += 1 (s_addk); v0 = s20; export
    let p: &[I] = &[
        ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", EXEC as u64)], None),
        ("S_ADDK_I32", "ENC_SOPK", &[("SDST", 20), ("SIMM16", 1)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 20)], None),
        EXP,
    ];
    assert_eq!(reasons(p), vec!["lane-count"]);
}

#[test]
fn a_vote_whose_side_widens_exec_again_may_differ() {
    // 0 cmp, 1 vccz → 6; 2 exec &= vcc (saved in s[10:11]), 3 exec = s[10:11] (widened again),
    // 4 v0 = 1.0 under the whole exec, 5 s_nop; 6 exp
    const WIDEN: I = ("S_MOV_B64", "ENC_SOP1", &[("SDST", EXEC as u64), ("SSRC0", 10)], None);
    let p: &[I] = &[CMP, ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 4)], None), NARROW, WIDEN, BODY, ("S_NOP", "ENC_SOPP", &[("SIMM16", 0)], None), EXP];
    assert!(reasons(p).contains(&"vote-branch"));
}

#[test]
fn an_scc_vote_is_forgotten_when_its_mask_is_rewritten() {
    // 0 cmp, 1 s[0:1] = vcc & exec (scc), 2 s[0:1] = s[2:3] (scc is no longer about s[0:1]),
    // 3 scc0 → 6; 4 exec = s[0:1] & exec, 5 body; 6 exp
    const AND: I = ("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", VCC as u64), ("SSRC1", EXEC as u64)], None);
    const OTHER: I = ("S_MOV_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 2)], None);
    const RUN: I = ("S_AND_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", 0), ("SSRC1", EXEC as u64)], None);
    let p: &[I] = &[CMP, AND, OTHER, ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 2)], None), RUN, BODY, EXP];
    assert!(reasons(p).contains(&"vote-branch"));
}

#[test]
fn the_high_word_of_exec_and_a_number_in_exec_are_seen() {
    // exec_hi = 0: in a 32-lane half its lanes are not under exec_hi – a sink of its own
    let hi: &[I] = &[("S_MOV_B32", "ENC_SOP1", &[("SDST", EXEC as u64 + 1), ("SSRC0", 128)], None), BODY, EXP];
    assert!(!reasons(hi).is_empty());
    // exec = lane 0 only: lane 0 of each half is a different console lane
    let one: &[I] = &[("S_MOV_B64", "ENC_SOP1", &[("SDST", EXEC as u64), ("SSRC0", 129)], None), BODY, EXP];
    assert!(!reasons(one).is_empty());
}

#[test]
fn an_image_load_writes_only_the_registers_its_dmask_names() {
    // v3 = popcount(exec) (tainted); v0 = sample (DMASK 1: v0 only); export v0..v3 – v3 still tainted
    let p: &[I] = &[
        ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", EXEC as u64)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 20)], None),
        ("IMAGE_SAMPLE", "ENC_MIMG", &[("VDATA", 0), ("VADDR", 4), ("SRSRC", 2), ("SSAMP", 6), ("DMASK", 1), ("DIM", 1)], None),
        EXP,
    ];
    assert_eq!(reasons(p), vec!["lane-count"]);
}

#[test]
fn a_ds_write_is_a_store() {
    // m0 = popcount(exec); ds_write_b32 v4, v0 with v0 = m0
    let p: &[I] = &[
        ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", EXEC as u64)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 20)], None),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 4), ("DATA0", 0)], None),
    ];
    assert_eq!(reasons(p), vec!["lane-count"]);
    let q: &[I] = &[
        ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", EXEC as u64)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 20)], None),
        ("DS_MAX_U32", "ENC_DS", &[("ADDR", 4), ("DATA0", 0)], None),
    ];
    assert_eq!(reasons(q), vec!["lane-count"]);
}

#[test]
fn a_dpp_row_mask_names_rows_a_half_does_not_have() {
    // v0 = v6 in rows 2 and 3 only (quad_perm identity, row_mask 0xc); export
    let p: &[I] = &[("V_MOV_B32", "VOP1_VOP_DPP16", &[("VDST", 0), ("SRC0", 0xFA), ("VSRC0", 6), ("DPP_CTRL", 0xE4), ("ROW_MASK", 0xC), ("BANK_MASK", 0xF)], None), EXP];
    assert_eq!(reasons(p), vec!["lane-id"]);
}

#[test]
fn a_uniform_compare_under_a_narrowed_exec_needs_both_sides_to_keep_it() {
    // exec &= (v4 > v5); vcc = s2 > v7 (every lane's); vccz → join; exec = saved (wider again);
    // v0 = 1.0; join: exec = saved; export – a half with no lane left skips the body
    const UV7: I = ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 3)], None);
    const UCMP: I = ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 2), ("VSRC1", 7)], None);
    let p: &[I] = &[UV7, CMP, NARROW, UCMP, ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 2)], None), RESTORE, BODY, RESTORE, EXP];
    assert!(!reasons(p).is_empty());
    // the same without widening EXEC in the body: exact
    let q: &[I] = &[UV7, CMP, NARROW, UCMP, ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)], None), BODY, RESTORE, EXP];
    assert_eq!(reasons(q), Vec::<&str>::new());
}

#[test]
fn one_lane_written_is_a_different_console_lane_in_each_half() {
    // v0[lane 5] = s5; export v0
    let p: &[I] = &[("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 5), ("SRC1", 128 + 5)], None), EXP];
    assert_eq!(reasons(p), vec!["lane-id"]);
}

#[test]
fn a_mask_accumulated_behind_a_vote_is_not_stale() {
    // live = exec; if (v4 > v5) { live &= ~(2 > v9); exec &= live; v0 = 1.0 }; exec = saved & live
    let p: &[I] = &[
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 88), ("SSRC0", EXEC as u64)], None),
        CMP,
        NARROW,
        ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 4)], None),
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 130), ("VSRC1", 9)], None),
        ("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 88), ("SSRC0", 88), ("SSRC1", VCC as u64)], None),
        ("S_AND_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64), ("SSRC1", 88)], None),
        BODY,
        ("S_AND_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", 10), ("SSRC1", 88)], None),
        EXP,
    ];
    assert_eq!(reasons(p), Vec::<&str>::new());
}

// ----- a side of a vote may turn lanes on again only from a mask that is zero in a half that
// skipped it, on every way to that write (third review)

const SAVE20: I = ("S_MOV_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", EXEC as u64)], None);
const EXEC_S20: I = ("S_MOV_B64", "ENC_SOP1", &[("SDST", EXEC as u64), ("SSRC0", 20)], None);
const BODY1: I = ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 242)], None);
const fn execz(n: u64) -> I {
    ("S_CBRANCH_EXECZ", "ENC_SOPP", match n {
        1 => &[("SIMM16", 1)],
        2 => &[("SIMM16", 2)],
        4 => &[("SIMM16", 4)],
        _ => &[("SIMM16", 5)],
    }, None)
}

#[test]
fn the_first_write_of_an_exec_votes_side_is_looked_at() {
    let p: &[I] = &[CMP, SAVE20, NARROW, execz(2), EXEC_S20, BODY, RESTORE, EXP];
    assert!(reasons(p).contains(&"unsafe-execz-branch"));
    for first in [("S_ANDN2_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 20)][..], None), ("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 20)][..], None)] {
        let p: &[I] = &[CMP, SAVE20, NARROW, execz(2), first, BODY, EXEC_S20, EXP];
        assert!(reasons(p).contains(&"unsafe-execz-branch"), "{}", first.0);
    }
}

#[test]
fn a_votes_mask_rewritten_in_its_side_no_longer_bounds_it() {
    let p: &[I] = &[
        CMP,
        ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 5)], None),
        NARROW,
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", VCC as u64), ("SSRC0", 10)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", EXEC as u64), ("SSRC0", VCC as u64)], None),
        BODY,
        RESTORE,
        EXP,
    ];
    assert!(reasons(p).contains(&"vote-branch"));
}

#[test]
fn a_save_counts_only_until_it_is_overwritten_and_only_after_it_is_made() {
    const SAVE12: I = ("S_MOV_B64", "ENC_SOP1", &[("SDST", 12), ("SSRC0", EXEC as u64)], None);
    const EXEC_S12: I = ("S_MOV_B64", "ENC_SOP1", &[("SDST", EXEC as u64), ("SSRC0", 12)], None);
    let p: &[I] = &[CMP, SAVE20, NARROW, execz(5), BODY, SAVE12, ("S_MOV_B64", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 20)], None), EXEC_S12, BODY, RESTORE, EXP];
    assert!(reasons(p).contains(&"unsafe-execz-branch"));
    // without the rewrite: exact
    let q: &[I] = &[CMP, SAVE20, NARROW, execz(4), BODY, SAVE12, EXEC_S12, BODY, RESTORE, EXP];
    assert_eq!(reasons(q), Vec::<&str>::new());
    // a save after the write does not bound it
    let r: &[I] = &[CMP, SAVE20, NARROW, execz(4), BODY, EXEC_S20, BODY, SAVE20, RESTORE, EXP];
    assert!(reasons(r).contains(&"unsafe-execz-branch"));
}

#[test]
fn an_else_flip_of_the_exec_from_before_the_vote_turns_its_lanes_on() {
    const OR_SAVE: I = ("S_OR_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 10)], None);
    const FLIP: I = ("S_XOR_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64), ("SSRC1", 10)], None);
    let p: &[I] = &[CMP, SAVE20, NARROW, execz(4), BODY, OR_SAVE, FLIP, BODY1, EXEC_S20, EXP];
    assert!(reasons(p).contains(&"unsafe-execz-branch"));
    // the flip at the join, as compilers emit it: exact
    let q: &[I] = &[CMP, SAVE20, NARROW, execz(1), BODY, OR_SAVE, FLIP, BODY1, EXEC_S20, EXP];
    assert_eq!(reasons(q), Vec::<&str>::new());
}

#[test]
fn a_mask_accumulated_from_a_vcc_wider_than_exec_is_stale() {
    let p: &[I] = &[
        CMP,
        SAVE20,
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 88), ("SSRC0", EXEC as u64)], None),
        NARROW,
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", VCC as u64), ("SSRC0", 20)], None),
        execz(2),
        BODY,
        ("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 88), ("SSRC0", 88), ("SSRC1", VCC as u64)], None),
        EXEC_S20,
        ("S_AND_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64), ("SSRC1", 88)], None),
        BODY1,
        EXEC_S20,
        EXP,
    ];
    assert!(reasons(p).contains(&"stale-scalar"));
    // with VCC from a compare under the narrowed EXEC: exact
    let q: &[I] = &[
        CMP,
        SAVE20,
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 88), ("SSRC0", EXEC as u64)], None),
        NARROW,
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 130), ("VSRC1", 9)], None),
        execz(2),
        BODY,
        ("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 88), ("SSRC0", 88), ("SSRC1", VCC as u64)], None),
        EXEC_S20,
        ("S_AND_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64), ("SSRC1", 88)], None),
        BODY1,
        EXEC_S20,
        EXP,
    ];
    assert_eq!(reasons(q), Vec::<&str>::new());
}

// ----- fourth review

#[test]
fn a_vcc_votes_side_must_reach_the_join_with_the_votes_exec() {
    // vccz → join; exec &= vcc (saved in s10, never restored); body; join: exp
    let p: &[I] = &[CMP, ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 2)], None), NARROW, BODY, EXP];
    assert!(reasons(p).contains(&"vote-branch"));
    let q: &[I] = &[
        CMP,
        ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 2)], None),
        ("S_AND_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64), ("SSRC1", VCC as u64)], None),
        BODY,
        EXP,
    ];
    assert!(reasons(q).contains(&"vote-branch"));
}

#[test]
fn whole_quad_mode_after_a_write_turns_on_lanes_without_it() {
    // v4 = s3 (every launched lane); exec = wqm(exec); vcc = s2 > v4; vccz → exp; body; exp
    let p: &[I] = &[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 3)], None),
        ("S_WQM_B64", "ENC_SOP1", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64)], None),
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 2), ("VSRC1", 4)], None),
        ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)], None),
        BODY,
        EXP,
    ];
    assert!(reasons(p).contains(&"vote-branch"));
}

#[test]
fn a_number_combined_into_a_mask_is_mask_data() {
    // exec &= 1: lane 0 of the wave, lanes 0 and 32 of the halves
    let p: &[I] = &[("S_AND_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64), ("SSRC1", 129)], None), BODY, EXP];
    assert!(reasons(p).contains(&"mask-data"));
    // the same through s[20:21] = 1
    let q: &[I] = &[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 129)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 21), ("SSRC0", 128)], None),
        ("S_AND_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64), ("SSRC1", 20)], None),
        BODY,
        EXP,
    ];
    assert!(reasons(q).contains(&"mask-data"));
    // a uniform vcc &= 1, then a vote on it
    let r: &[I] = &[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 3)], None),
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 2), ("VSRC1", 7)], None),
        ("S_AND_B64", "ENC_SOP2", &[("SDST", VCC as u64), ("SSRC0", VCC as u64), ("SSRC1", 129)], None),
        ("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)], None),
        BODY,
        EXP,
    ];
    assert!(!reasons(r).is_empty());
    // a scalar condition as a mask (-1 / 0) is not a number
    let s: &[I] = &[
        ("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 2), ("SSRC1", 3)], None),
        ("S_CSELECT_B64", "ENC_SOP2", &[("SDST", 20), ("SSRC0", 193), ("SSRC1", 128)], None),
        ("S_AND_B64", "ENC_SOP2", &[("SDST", 22), ("SSRC0", EXEC as u64), ("SSRC1", 20)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 24), ("SSRC0", 22)], None),
        EXP,
    ];
    assert_eq!(reasons(s), Vec::<&str>::new());
}

// ----- every reason has a test

#[test]
fn a_first_lane_index_may_differ() {
    let p: &[I] = &[("S_FF1_I32_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", EXEC as u64)], None), ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 20)], None), EXP];
    assert_eq!(reasons(p), vec!["first-lane"]);
}

#[test]
fn work_under_an_exec_that_depends_on_the_cut_may_differ() {
    // s[20:21] = 1 << popcount(exec) → exec (a number, and a lane count); v0 = 1.0 under it
    let p: &[I] = &[
        ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", EXEC as u64)], None),
        ("S_LSHL_B64", "ENC_SOP2", &[("SDST", 22), ("SSRC0", 129), ("SSRC1", 20)], None),
        ("S_AND_B64", "ENC_SOP2", &[("SDST", EXEC as u64), ("SSRC0", EXEC as u64), ("SSRC1", 22)], None),
        BODY,
        EXP,
    ];
    assert!(reasons(p).contains(&"tainted-exec"));
}

#[test]
fn an_execz_that_does_not_skip_to_the_join_may_differ() {
    // 0 cmp, 1 saveexec, 2 execz → 5 (past the join's code); 3 body, 4 s_branch → 6; 5 v0 = 0; 6 exp
    let p: &[I] = &[
        CMP,
        NARROW,
        ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)], None),
        BODY,
        ("S_BRANCH", "ENC_SOPP", &[("SIMM16", 1)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 128)], None),
        EXP,
    ];
    assert!(reasons(p).contains(&"unsafe-execz-branch"));
}

#[test]
fn an_indirect_jump_is_not_classified() {
    let p: &[I] = &[("S_SETPC_B64", "ENC_SOP1", &[("SSRC0", 4)], None)];
    assert_eq!(reasons(p), vec!["no-graph"]);
}

#[test]
fn a_lane_count_that_reaches_an_export_may_differ() {
    // s0 = popcount(exec); v0 = s0; exp
    let p: &[I] = &[("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", EXEC as u64)], None), ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 0)], None), EXP];
    assert_eq!(reasons(&p), vec!["lane-count"]);
}

#[test]
fn a_lane_count_that_reaches_nothing_is_exact() {
    let p: &[I] = &[("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", EXEC as u64)], None), BODY, EXP];
    assert_eq!(reasons(&p), Vec::<&str>::new());
}

#[test]
fn the_lane_index_and_a_rank_may_differ() {
    let lane: &[I] = &[("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 193), ("SRC1", 128)], None), EXP];
    assert_eq!(reasons(&lane), vec!["lane-id"]);
    let rank: &[I] = &[("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 20), ("SRC1", 128)], None), EXP];
    // s20 is not known as a mask here, but mbcnt over it is still a rank
    assert_eq!(reasons(&rank), vec!["rank"]);
}

#[test]
fn reading_another_lanes_value_may_differ_unless_every_lane_has_it() {
    // s0 = v4 of the first active lane; v0 = s0; exp
    let varying: &[I] = &[("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None), ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 0)], None), EXP];
    assert_eq!(reasons(&varying), vec!["cross-lane"]);
    // v4 = s5 first: every lane has it
    let uniform: &[I] = &[("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 5)], None), varying[0], varying[1], EXP];
    assert_eq!(reasons(&uniform), Vec::<&str>::new());
}

#[test]
fn a_mask_used_as_a_number_may_differ() {
    // v0 = exec_lo
    let p: &[I] = &[("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", EXEC as u64)], None), EXP];
    assert_eq!(reasons(&p), vec!["mask-data"]);
}

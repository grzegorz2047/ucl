#![cfg(feature = "t-recomp")]
use super::*;
use crate::gpu::rdna2::{self, encode};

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

const CMP: I = ("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 1)], None);
const MOV2: I = ("S_MOV_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 129)], None);
const MOV3: I = ("S_MOV_B32", "ENC_SOP1", &[("SDST", 3), ("SSRC0", 130)], None);

#[test]
fn an_if_without_else() {
    // 0 cmp, 1 scc0 → 3; 2 skipped by it; 3 the join; 4 s_endpgm
    let p = program(&[CMP, ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)], None), MOV2, MOV3]);
    let g = Cfg::new(&p).unwrap();
    assert_eq!(g.start, vec![0, 2, 3]);
    assert_eq!(g.succ, vec![vec![2, 1], vec![2], vec![]]);
    let pd = g.post_dominators();
    assert_eq!(pd, vec![PostDom::Block(2), PostDom::Block(2), PostDom::Exit]);
    assert_eq!(g.control_dependence(&pd), vec![vec![], vec![0], vec![]]);
}

#[test]
fn an_if_with_else() {
    // 0 cmp, 1 scc0 → 4 (else); 2 then, 3 s_branch → 5; 4 else; 5 join
    let p = program(&[
        CMP,
        ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 2)], None),
        MOV2,
        ("S_BRANCH", "ENC_SOPP", &[("SIMM16", 1)], None),
        MOV3,
        MOV2,
    ]);
    let g = Cfg::new(&p).unwrap();
    assert_eq!(g.start, vec![0, 2, 4, 5]);
    let pd = g.post_dominators();
    assert_eq!(pd, vec![PostDom::Block(3), PostDom::Block(3), PostDom::Block(3), PostDom::Exit]);
    assert_eq!(g.control_dependence(&pd), vec![vec![], vec![0], vec![0], vec![]]);
}

#[test]
fn a_loop_depends_on_its_own_branch() {
    // 0 mov; 1 add, 2 cmp, 3 scc1 → 1; 4 s_endpgm
    let p = program(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 128)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)], None),
        ("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 132)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFFD)], None),
    ]);
    let g = Cfg::new(&p).unwrap();
    assert_eq!(g.start, vec![0, 1, 4]);
    assert_eq!(g.succ[1], vec![1, 2]);
    let pd = g.post_dominators();
    assert_eq!(pd, vec![PostDom::Block(1), PostDom::Block(2), PostDom::Exit]);
    assert_eq!(g.control_dependence(&pd), vec![vec![], vec![1], vec![]]);
}

#[test]
fn a_loop_with_no_way_out_has_no_post_dominator() {
    // 0 mov; 1 add, 2 s_branch → 1 (never ends); 3 s_endpgm, unreachable
    let p = program(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 128)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)], None),
        ("S_BRANCH", "ENC_SOPP", &[("SIMM16", 0xFFFE)], None),
    ]);
    let g = Cfg::new(&p).unwrap();
    assert_eq!(g.start, vec![0, 1, 3]);
    assert_eq!(g.post_dominators(), vec![PostDom::None, PostDom::None, PostDom::Exit]);
}

#[test]
fn a_branch_into_a_loop_with_no_way_out_decides_both_sides() {
    // 0 cmp, 1 scc0 → 4; 2 add, 3 s_branch → 2 (never ends); 4 s_endpgm
    let p = program(&[
        CMP,
        ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 2)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)], None),
        ("S_BRANCH", "ENC_SOPP", &[("SIMM16", 0xFFFE)], None),
    ]);
    let g = Cfg::new(&p).unwrap();
    assert_eq!(g.start, vec![0, 2, 4]);
    let pd = g.post_dominators();
    assert_eq!(pd, vec![PostDom::Exit, PostDom::None, PostDom::Exit]);
    assert_eq!(g.control_dependence(&pd), vec![vec![], vec![0], vec![0]]);
}

#[test]
fn every_block_of_a_side_with_no_way_out_depends_on_the_branch() {
    // 0 cmp, 1 scc0 → 5; 2 mov; 3 add, 4 s_branch → 3 (never ends); 5 s_endpgm
    let p = program(&[
        CMP,
        ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 3)], None),
        MOV2,
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)], None),
        ("S_BRANCH", "ENC_SOPP", &[("SIMM16", 0xFFFE)], None),
    ]);
    let g = Cfg::new(&p).unwrap();
    assert_eq!(g.start, vec![0, 2, 3, 5]);
    let pd = g.post_dominators();
    assert_eq!(pd, vec![PostDom::Exit, PostDom::None, PostDom::None, PostDom::Exit]);
    assert_eq!(g.control_dependence(&pd), vec![vec![], vec![0], vec![0], vec![0]]);
}

#[test]
fn an_indirect_jump_gives_no_graph() {
    let p = program(&[("S_SETPC_B64", "ENC_SOP1", &[("SSRC0", 4)], None)]);
    assert_eq!(Cfg::new(&p), None);
}

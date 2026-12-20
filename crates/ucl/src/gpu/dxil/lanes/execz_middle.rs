//! Remove only the middle EXECZ in a chain of three tests with a common skip.
//! The last test is retained, in particular before any stores. If the middle
//! test would skip, the extra region must have no observable effect with
//! empty EXEC. The mask planner then has a chance to keep one ballot local.
use super::{
    compute_sgpr_scc_liveness, field, region_exec_stays_zero, region_written_non_exec, valu_mask_dst, Cfg,
    CsInterface, Term,
};
use crate::gpu::dxil::{cfg, mask_exchange::Plan, waterfall::WaterfallSeeds};
use crate::gpu::rdna2::{Decoded, Variant};
use std::collections::{BTreeMap, BTreeSet};

const EXEC: u128 = 3 << 126;

fn edges(g: &Cfg, b: usize) -> Option<(usize, usize)> {
    let Term::Cond(i, t, f) = g.blocks[b].term else {
        return None;
    };
    (g.insts[i].inst.name == "S_CBRANCH_EXECZ" && g.blocks[b].pc < g.blocks[f].pc && g.blocks[f].pc < g.blocks[t].pc)
        .then_some((t, f))
}

fn plain_cmpx(d: &Decoded) -> bool {
    d.variant == Variant::Plain
        && d.enc.name == "ENC_VOPC"
        && matches!(d.inst.name, "V_CMPX_LT_F32" | "V_CMPX_LT_I32")
        && valu_mask_dst(d) == Some(EXEC)
}

// No explicit reads of a half-local mask as data. Inline numbers, literals
// and VGPRs are allowed. The lone scalar copy below must be dead on exit.
fn lane_inputs(d: &Decoded) -> bool {
    // VOP3 also has bits for unused operands. Only check fields the instruction reads.
    d.ienc
        .operands
        .iter()
        .filter(|o| !o.output)
        .filter_map(|o| o.field)
        .filter(|name| matches!(*name, "SRC0" | "SRC1" | "SRC2"))
        .all(|name| field(d, name).is_some_and(|v| matches!(v, 128..=208 | 240..=248 | 255..=511)))
}

fn candidate(g: &Cfg, b: usize, live: &[u128]) -> Option<(usize, usize)> {
    let (skip, body) = edges(g, b)?;
    let &[outer] = g.blocks[b].preds.as_slice() else {
        return None;
    };
    let (dest, next) = edges(g, body)?;
    if dest != skip
        || edges(g, outer)? != (skip, b)
        || g.blocks[body].preds != [b]
        || g.headers.contains(&b)
        || g.headers.contains(&body)
        || g.headers.contains(&skip)
    {
        return None;
    }
    let previous = &g.insts[*g.blocks[b].insts.last()?];
    let ops = &g.blocks[body].insts;
    let (&last, rest) = ops.split_last()?;
    let cmp = &g.insts[last];
    if ops.len() > 16 || !plain_cmpx(previous) || !plain_cmpx(cmp) || !lane_inputs(cmp) {
        return None;
    }
    let mut saved = 0u128;
    for &i in rest {
        let d = &g.insts[i];
        if d.variant != Variant::Plain {
            return None;
        }
        match d.inst.name {
            "S_NOP" => {}
            "V_CVT_F32_I32" | "V_MUL_LEGACY_F32" | "V_ADD_F32" | "V_FMAC_F32" | "V_RSQ_F32" if lane_inputs(d) => {}
            "S_MOV_B64" if d.enc.name == "ENC_SOP1" && field(d, "SSRC0") == Some(126) && saved == 0 => {
                let s = field(d, "SDST")?;
                if s >= 105 || s % 2 != 0 {
                    return None;
                }
                saved = 3u128 << s;
            }
            _ => return None,
        }
    }
    let mut region = vec![false; g.blocks.len()];
    region[body] = true;
    if !region_exec_stays_zero(g, body, &region)
        || region_written_non_exec(g, &region) != saved
        || saved & (live[skip] | live[next]) != 0
    {
        return None;
    }
    Some((body, skip))
}

// The proven shape already preserves reachability. Refuse changes to
// traversal order, loop membership, or the boundary of a divergent loop.
fn loops(g: &Cfg) -> BTreeMap<usize, Vec<bool>> {
    let mut pos = vec![usize::MAX; g.blocks.len()];
    for (i, &b) in g.rpo.iter().enumerate() {
        pos[b] = i;
    }
    g.headers
        .iter()
        .map(|&h| {
            let mut inside = vec![false; g.blocks.len()];
            inside[h] = true;
            let mut stack: Vec<_> = g.blocks[h]
                .preds
                .iter()
                .copied()
                .filter(|&p| pos[p] != usize::MAX && pos[p] >= pos[h])
                .collect();
            while let Some(p) = stack.pop() {
                if !inside[p] && pos[p] != usize::MAX {
                    inside[p] = true;
                    stack.extend(g.blocks[p].preds.iter().copied());
                }
            }
            (h, inside)
        })
        .collect()
}

fn direct(g: &Cfg, cs: &CsInterface, seeds: &WaterfallSeeds, masks: &Plan) -> bool {
    let mut whole = crate::gpu::recomp::x64_masks::by_pc(&g.insts, false);
    whole.extend(masks.demand.iter().map(|(&pc, &m)| (pc, m)));
    let spin = super::SpinExchangeCtx {
        uses_spin: true,
        track_global_order: false,
        whole_live: &whole,
        batch_end: &masks.batch_end,
    };
    matches!(super::cfg_compute_partner_present_safe(g,cs,seeds,&spin),
        Some(super::ComputePartnerPlan::Present(ref breaks)) if breaks.is_empty())
}

fn exact_plan(old: &Plan, new: &Plan, expected: &BTreeSet<u64>) -> bool {
    old.words == new.words
        && old.batch_end == new.batch_end
        && old.demand.len() == new.demand.len()
        && old.demand.iter().all(|(pc, x)| {
            if expected.contains(pc) {
                *x == EXEC && new.demand.get(pc) == Some(&0) && !old.batch_end.contains_key(pc)
            } else {
                new.demand.get(pc) == Some(x)
            }
        })
}

/// Called only on the ordinary precise LDS mask plan, with batching enabled.
/// Work is bounded even when the input contains many repeated diamonds.
pub(in crate::gpu::dxil) fn refine(g: &mut Cfg, cs: &CsInterface, seeds: &WaterfallSeeds, old: &mut Plan) -> usize {
    if !seeds.is_empty()
        || cs.threads.iter().try_fold(1u32, |n, &d| n.checked_mul(d)) != Some(64)
        || cs.threads.contains(&0)
        || g.blocks.len() > 512
        || g.headers.len() > 32
        || old.demand.len() < 2
        || super::x64_sync_diamond_elide_wanted()
    {
        return 0;
    }
    let tests: Vec<_> = g.rpo.iter().copied().filter(|&b| edges(g, b).is_some()).collect();
    if tests.len() < 3 || tests.len() > 96 {
        return 0;
    }
    // Split copies of an irreducible block could share the same mask-plan PC.
    let mut seen = BTreeSet::new();
    if g.rpo.iter().any(|&b| !seen.insert(g.blocks[b].pc)) {
        return 0;
    }
    let live = compute_sgpr_scc_liveness(g);
    let groups = loops(g);
    let mut edits = Vec::new();
    let mut expected = BTreeSet::new();
    for b in tests {
        let Some((body, skip)) = candidate(g, b, &live) else {
            continue;
        };
        if groups
            .values()
            .any(|m| m[b] != m[body] || m[b] != m[skip] || m[b] != m[g.blocks[b].preds[0]])
        {
            continue;
        }
        let pc = g.insts[*g.blocks[b].insts.last().unwrap()].pc;
        let end = g.insts[*g.blocks[body].insts.last().unwrap()].pc;
        if old.demand.get(&pc) != Some(&EXEC)
            || old.demand.get(&end) != Some(&EXEC)
            || old.batch_end.contains_key(&pc)
            || old.batch_end.contains_key(&end)
        {
            continue;
        }
        if edits.len() >= 16 || edits.iter().any(|&(from, to, _, _)| from == body || to == b) || !expected.insert(pc)
        {
            return 0;
        }
        edits.push((b, body, skip, g.blocks[b].term.clone()));
    }
    if edits.is_empty() || !direct(g, cs, seeds, old) {
        return 0;
    }

    // Preserve the original predecessor order, including for shared targets.
    let mut backups = BTreeMap::new();
    for &(b, body, skip, _) in &edits {
        backups.entry(skip).or_insert_with(|| g.blocks[skip].preds.clone());
        g.blocks[skip].preds.retain(|&p| p != b);
        g.blocks[b].term = Term::Jump(body);
    }
    let (post, headers) = cfg::order(&g.blocks);
    if post == g.rpo && headers == g.headers && loops(g) == groups {
        let new = crate::gpu::dxil::mask_exchange::plan_with(g, true, true);
        if exact_plan(old, &new, &expected) && direct(g, cs, seeds, &new) {
            *old = new;
            return edits.len();
        }
    }
    for (b, _, _, term) in edits {
        g.blocks[b].term = term;
    }
    for (b, preds) in backups {
        g.blocks[b].preds = preds;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::rdna2::encode;

    fn code(change: &str) -> Vec<u8> {
        let op = |name, enc, f: &[(&str, u64)]| encode(name, enc, f, None).unwrap();
        let mov = |d, s| op("S_MOV_B64", "ENC_SOP1", &[("SDST", d), ("SSRC0", s)]);
        let cmp = |s| op("V_CMPX_LT_I32", "ENC_VOPC", &[("SRC0", s), ("VSRC1", 7)]);
        let branch = |span| op("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", span)]);
        let add = |s| op("V_ADD_F32", "ENC_VOP2", &[("VDST", 8), ("SRC0", s), ("VSRC1", 8)]);
        let mut v = mov(8, 126);
        let start = v.len();
        if change == "carried" {
            v.extend(op("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 7)]));
        }
        v.extend(cmp(0));
        v.extend(branch(7));
        v.extend(cmp(1));
        v.extend(branch(5));
        v.extend(if change == "restore" { mov(126, 6) } else { mov(6, 126) });
        v.extend(add(if change == "maskdata" { 126 } else { 242 }));
        v.extend(cmp(if change == "scalar" { 2 } else { 256 + 12 }));
        v.extend(branch(1));
        v.extend(add(242));
        if change == "high" {
            v.extend(op("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 7)]));
        }
        v.extend(mov(126, if change == "saved" { 6 } else { 8 }));
        if change == "carried" || change == "loop" {
            v.extend(op("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)]));
            let offset = 65536 - (v.len() - start) / 4 - 1;
            v.extend(op("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", offset as u64)]));
        }
        v.extend(op("S_ENDPGM", "ENC_SOPP", &[]));
        v
    }

    fn middle(g: &Cfg) -> bool {
        let live = compute_sgpr_scc_liveness(g);
        g.rpo.iter().any(|&b| candidate(g, b, &live).is_some())
    }

    #[test]
    fn x64_execz_middle_dead_pair_and_loop() {
        for case in ["plain", "loop"] {
            let g = Cfg::build(&code(case)).unwrap();
            assert!(middle(&g), "{case}");
        }
        for case in ["high", "saved", "carried", "restore", "maskdata", "scalar"] {
            let g = Cfg::build(&code(case)).unwrap();
            assert!(!middle(&g), "{case}");
        }
    }

    #[test]
    fn x64_execz_middle_reject_unrelated_changes() {
        let mut a = Plan::default();
        a.demand = BTreeMap::from([(8, EXEC), (24, EXEC)]);
        let mut b = Plan::default();
        b.demand = BTreeMap::from([(8, 0), (24, EXEC)]);
        let expected = BTreeSet::from([8]);
        assert!(exact_plan(&a, &b, &expected));
        b.demand.insert(24, 0);
        assert!(!exact_plan(&a, &b, &expected));
        b.demand.insert(24, EXEC);
        b.batch_end.insert(8, true);
        assert!(!exact_plan(&a, &b, &expected));
        b.batch_end.clear();
        b.words = 1;
        assert!(!exact_plan(&a, &b, &expected));
    }

    #[test]
    fn x64_execz_middle_rollback_restores_predecessors_and_masks() {
        let mut g = Cfg::build(&code("plain")).unwrap();
        let cs = CsInterface {
            threads: [8, 8, 1],
            user_sgprs: 2,
            tid_components: 2,
            lds_bytes: Some(512),
            ..Default::default()
        };
        let snapshot = |g: &Cfg| {
            g.blocks
                .iter()
                .map(|b| (b.term.clone(), b.preds.clone()))
                .collect::<Vec<_>>()
        };
        let mut plan = crate::gpu::dxil::mask_exchange::plan_with(&g, true, true);
        let mut saved = plan.demand.clone();
        let initial = snapshot(&g);
        let seeds = WaterfallSeeds::new();
        let _no_diamond = super::super::set_x64_sync_diamond_elide_for_test(false);
        plan.words += 1;
        assert_eq!(refine(&mut g, &cs, &seeds, &mut plan), 0);
        assert_eq!(initial, snapshot(&g));
        assert_eq!(saved, plan.demand);
        plan.words -= 1;
        assert_eq!(refine(&mut g, &cs, &seeds, &mut plan), 1);
        assert_ne!(initial, snapshot(&g));
        assert_ne!(saved, plan.demand);
        saved = plan.demand.clone();
        assert_eq!(refine(&mut g, &cs, &seeds, &mut plan), 0);
        assert_eq!(saved, plan.demand);
    }
}

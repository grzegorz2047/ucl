//! Static CFG and instruction analyses for `lower`: coalesced guarded runs, EXEC triangles,
//! partial-lane blocks, and backward SCC liveness.

use super::*;

/// A vector memory store: a side effect inactive lanes must not have.
pub(super) fn is_store(d: &Decoded) -> bool {
    let n = d.inst.name;
    (n.starts_with("GLOBAL_STORE_") || n.starts_with("FLAT_STORE_")) && matches!(d.enc.name, "ENC_FLAT_GLBL" | "ENC_FLAT")
}

/// A PS instruction that needs all four lanes of each quad: an image sample or gather with an
/// implicit LOD (no `_L` / `_LZ`, no gradients `_D` / `_CD`), `image_get_lod`, `s_wqm`. The
/// console has them from whole-quad mode; DXIL leaves derivatives undefined where control flow is
/// not uniform over the quad.
pub(super) fn whole_quad(name: &str) -> bool {
    if name == "IMAGE_GET_LOD" || name.starts_with("S_WQM_") {
        return true;
    }
    match name.strip_prefix("IMAGE_SAMPLE").or_else(|| name.strip_prefix("IMAGE_GATHER4")) {
        Some(rest) => !rest.split('_').any(|t| matches!(t, "L" | "LZ" | "D" | "CD")),
        None => false,
    }
}

/// Cross-lane and wave-level ops stay out of coalesced guarded runs (they need the parent
/// block's lane participation, e.g. fetch-inactive or whole-wave mask reads).
fn is_cross_lane(d: &Decoded) -> bool {
    let n = d.inst.name;
    matches!(d.variant, Variant::Dpp16 | Variant::Dpp8)
        || n.starts_with("V_PERMLANE")
        || n.starts_with("V_MBCNT_")
        || n.starts_with("V_READLANE")
        || n.starts_with("V_READFIRSTLANE")
        || n.starts_with("V_WRITELANE")
        || n.starts_with("DS_SWIZZLE")
        || n.starts_with("DS_BPERMUTE")
        || n.starts_with("DS_PERMUTE")
}

/// Any write to an SGPR, mask (VCC / EXEC / M0), or SCC must run for all lanes outside a
/// coalesced run (inactive lanes clear their bit in a VALU mask write rather than keeping it).
fn writes_scalar_or_scc(d: &Decoded) -> bool {
    let (_, written) = super::super::x64_masks::uses(d);
    let (_, explicit_w) = rdna2::sgpr_uses(d);
    let writes = explicit_w.iter().fold(written, |m, &r| m | 1u128 << r) & !(1u128 << 125);
    writes != 0
        || d.inst.name.starts_with("V_CMPX")
        || d.ienc
            .operands
            .iter()
            .any(|o| o.output && matches!(o.ty, "OPR_VCC" | "OPR_EXEC" | "OPR_SDST_EXEC" | "OPR_SDST_M0" | "OPR_SSRC_SPECIAL_SCC"))
}

/// True when `S_WAITCNT_VSCNT null, 0` must emit a global UAV barrier under
/// `UCL_COHERENT_IMAGES=1`/`all`/`sync` rather than being treated as a pure no-op.
pub(super) fn is_coherent_vscnt0(d: &Decoded, coherent_vscnt_sync: bool) -> bool {
    coherent_vscnt_sync
        && d.inst.name == "S_WAITCNT_VSCNT"
        && (rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(1) & 0x3F) == 0
}

/// Pure no-ops in this lowering: allowed inside a coalesced run without breaking it.
fn is_run_noop(d: &Decoded, coherent_vscnt_sync: bool) -> bool {
    !is_coherent_vscnt0(d, coherent_vscnt_sync)
        && matches!(
            d.inst.name,
            "V_NOP" | "S_NOP" | "S_WAITCNT" | "S_WAITCNT_VSCNT" | "S_WAITCNT_VMCNT" | "S_WAITCNT_LGKMCNT" | "S_WAITCNT_EXPCNT" | "S_INST_PREFETCH" | "S_CLAUSE"
        )
}

/// Guarded instructions with side effects that inactive lanes must not execute even alone.
pub(super) fn must_branch(d: &Decoded) -> bool {
    let n = d.inst.name;
    is_store(d)
        || n.contains("_STORE_")
        || n.starts_with("IMAGE_STORE")
        || n.contains("_ATOMIC_")
        || (n.starts_with("DS_") && !n.starts_with("DS_READ") && !n.starts_with("DS_NOP"))
        || n == "EXP"
}

fn can_coalesce(d: &Decoded, guarded: &HashSet<u64>, coherent_vscnt_sync: bool) -> bool {
    guarded.contains(&d.pc)
        && !is_coherent_vscnt0(d, coherent_vscnt_sync)
        && !is_cross_lane(d)
        && !whole_quad(d.inst.name)
        && !writes_scalar_or_scc(d)
}

/// Exclusive end of a block's non-terminator instructions.
pub(super) fn block_body_end(insts: &[Decoded], range: &std::ops::Range<usize>) -> usize {
    let mut end = range.end;
    if end > range.start {
        let d = &insts[end - 1];
        let name = d.inst.name;
        if name.starts_with("S_CBRANCH") || name == "S_BRANCH" || name.starts_with("S_ENDPGM") || d.far_target.is_some() {
            end -= 1;
        }
    }
    end
}

/// Straight-line runs of guarded instructions in one console block that benefit from a single
/// per-lane EXEC branch instead of per-write `select`s (or per-store branches): any run with
/// a `must_branch` instruction or at least two guarded instructions.
#[cfg(test)]
pub(super) fn coalesced_runs(insts: &[Decoded], range: &std::ops::Range<usize>, guarded: &HashSet<u64>) -> Vec<std::ops::Range<usize>> {
    coalesced_runs_with(insts, range, guarded, false)
}

pub(super) fn coalesced_runs_with(
    insts: &[Decoded],
    range: &std::ops::Range<usize>,
    guarded: &HashSet<u64>,
    coherent_vscnt_sync: bool,
) -> Vec<std::ops::Range<usize>> {
    let end = block_body_end(insts, range);
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    let mut last_end = 0usize;
    let mut inst_count = 0usize;
    let mut branch = false;
    let mut flush = |start: &mut Option<usize>, last_end: usize, inst_count: &mut usize, branch: &mut bool| {
        if let Some(s) = start.take() {
            if *branch || *inst_count >= 2 {
                runs.push(s..last_end);
            }
            *inst_count = 0;
            *branch = false;
        }
    };
    for i in range.start..end {
        let d = &insts[i];
        if is_run_noop(d, coherent_vscnt_sync) {
            continue;
        }
        if can_coalesce(d, guarded, coherent_vscnt_sync) {
            if start.is_none() {
                start = Some(i);
            }
            last_end = i + 1;
            inst_count += 1;
            branch |= must_branch(d);
        } else {
            flush(&mut start, last_end, &mut inst_count, &mut branch);
        }
    }
    flush(&mut start, last_end, &mut inst_count, &mut branch);
    runs
}

/// An EXECZ/NZ triangle whose nonempty arm consists entirely of one existing
/// EXEC-guarded vector run. Thread the wave test directly to the lane test:
/// an inactive lane can go straight to the join. No scalar state, cross-lane
/// operation, or other path into the arm can observe that shortcut.
pub(super) fn exec_triangles(
    insts: &[Decoded],
    sum: &Summary,
    guarded: &HashSet<u64>,
    coherent_vscnt_sync: bool,
) -> (Vec<bool>, Vec<bool>) {
    let mut branches = vec![false; sum.blocks.len()];
    let mut arms = branches.clone();
    for &b in &sum.order {
        let block = &sum.blocks[b];
        let [(taken, Edge::Taken), (fall, Edge::NotTaken)] = block.succ.as_slice() else { continue };
        let (body, join) = match insts[block.insts.end - 1].inst.name {
            "S_CBRANCH_EXECZ" => (*fall, *taken),
            "S_CBRANCH_EXECNZ" => (*taken, *fall),
            _ => continue,
        };
        let arm = &sum.blocks[body];
        if body <= b || join <= b || body == join || arm.preds != [b] || arm.succ != [(join, Edge::Always)] {
            continue;
        }
        let end = block_body_end(insts, &arm.insts);
        let contents = &insts[arm.insts.start..end];
        if !contents.is_empty()
            && contents.iter().all(|d| is_run_noop(d, coherent_vscnt_sync) || can_coalesce(d, guarded, coherent_vscnt_sync))
        {
            branches[b] = true;
            arms[body] = true;
        }
    }
    (branches, arms)
}

/// Per analysis block: whether some lane that reached a lane branch may not pass through it
/// before the lanes meet again – it is reachable from the branch but does not post-dominate
/// both of its successors (lanes that take the other one never get there; a loop's own latch
/// counts: the lanes that leave do not come back to it).
pub(super) fn partial_blocks(sum: &Summary) -> Vec<bool> {
    let n = sum.blocks.len();
    if sum.lane_branches == 0 {
        return vec![false; n];
    }
    let words = (n + 1).div_ceil(64);
    // post-dominators over the blocks the entry reaches, with a virtual exit n
    let full = vec![!0u64; words];
    let mut pdom: Vec<Vec<u64>> = vec![full; n + 1];
    pdom[n] = vec![0u64; words];
    pdom[n][n / 64] |= 1 << (n % 64);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in sum.order.iter().rev() {
            let succ: Vec<usize> = if sum.blocks[b].succ.is_empty() { vec![n] } else { sum.blocks[b].succ.iter().map(|s| s.0).collect() };
            let mut new = vec![!0u64; words];
            for s in succ {
                for (w, x) in new.iter_mut().zip(&pdom[s]) {
                    *w &= x;
                }
            }
            new[b / 64] |= 1 << (b % 64);
            if new != pdom[b] {
                pdom[b] = new;
                changed = true;
            }
        }
    }
    let mut partial = vec![false; n];
    for &x in &sum.order {
        if !sum.blocks[x].lane_branch {
            continue;
        }
        let mut seen = vec![false; n];
        let mut work: Vec<usize> = sum.blocks[x].succ.iter().map(|s| s.0).collect();
        while let Some(b) = work.pop() {
            if std::mem::replace(&mut seen[b], true) {
                continue;
            }
            if sum.blocks[x].succ.iter().any(|&(s, _)| pdom[s][b / 64] >> (b % 64) & 1 == 0) {
                partial[b] = true;
            }
            work.extend(sum.blocks[b].succ.iter().map(|s| s.0));
        }
    }
    partial
}

/// Backward liveness of SCC over `sum.blocks`: `live_after[i]` is true when some path
/// from instruction `i` can read SCC before an unconditional scalar instruction overwrites it.
pub(super) fn compute_scc_liveness(insts: &[Decoded], sum: &Summary) -> Vec<bool> {
    let reads_scc = |d: &Decoded| -> bool {
        matches!(d.inst.name, "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1")
            || d.ienc.operands.iter().any(|o| o.input && o.ty == "OPR_SSRC_SPECIAL_SCC")
            || ["SSRC0", "SSRC1", "SRC0", "SRC1", "SRC2", "SOFFSET"]
                .iter()
                .any(|f| rdna2::field_value(d.enc, &d.words, f) == Some(253))
    };
    let writes_scc = |d: &Decoded| -> bool {
        d.inst.name.starts_with("S_")
            && d.ienc.operands.iter().any(|o| o.output && o.ty == "OPR_SSRC_SPECIAL_SCC")
    };
    let nb = sum.blocks.len();
    let mut live_in = vec![false; nb];
    let mut live_after = vec![false; insts.len()];
    loop {
        let mut changed = false;
        for &b in sum.order.iter().rev() {
            let block = &sum.blocks[b];
            let mut live = block.succ.iter().any(|&(s, _)| live_in[s]);
            for i in block.insts.clone().rev() {
                live_after[i] = live;
                let d = &insts[i];
                if writes_scc(d) {
                    live = false;
                }
                if reads_scc(d) {
                    live = true;
                }
            }
            if live_in[b] != live {
                live_in[b] = live;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    live_after
}

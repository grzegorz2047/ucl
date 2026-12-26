//! Program lowering entrypoints, stage prologues/epilogues, CFG lowering, and post-lowering validation.

use super::*;

/// IR block of analysis block b (block 0 is the prologue).
fn blk(b: usize) -> usize {
    b + 1
}

/// Lowers a kernel-mode program (far jumps resolved) into `ir`, which gets it complete, with
/// the mask registers whose value at the end may differ from the console's: written in a block
/// some lanes skipped, so those lanes still hold their own older bits (`stale`). Nothing reads
/// them in the program (that would be refused); only the kernel ABI's store of every register.
pub fn lower_kernel<I: Ir>(insts: &[Decoded], wave64: bool, ir: I) -> R<(I, Vec<u8>)> {
    lower(insts, Stage::Kernel, wave64, ir)
}

/// Lowers a compute program (far jumps resolved) into `ir`.
pub fn lower_compute<I: Ir>(insts: &[Decoded], cs: &super::super::CsInterface, wave64: bool, ir: I) -> R<I> {
    Ok(lower(insts, Stage::Compute(cs), wave64, ir)?.0)
}

/// Lowers a vertex or pixel shader (`pixel`; far jumps resolved) into `ir`. `lanes32`: a wave64
/// program runs in 32-lane hardware waves (NVIDIA), as the HLSL path runs it with `upper_lanes`;
/// the per-lane form takes such a program only where it reads no lane 32–63 that holds anything.
pub fn lower_graphics<I: Ir>(insts: &[Decoded], pixel: bool, wave64: bool, lanes32: bool, ir: I) -> R<I> {
    if wave64 && lanes32 && super::super::upper_lanes::analyze(insts).reads.values().any(|&r| r != super::super::upper_lanes::Read::Native) {
        return Err("wave64 VS / PS in 32-lane waves: a read of lanes 32–63".into());
    }
    Ok(lower(insts, if pixel { Stage::Pixel } else { Stage::Vertex }, wave64, ir)?.0)
}

fn lower<I: Ir>(insts: &[Decoded], stage: Stage, wave64: bool, ir: I) -> R<(I, Vec<u8>)> {
    lower_with(insts, stage, wave64, ir, false).map(|(ir, stale, _)| (ir, stale))
}

/// Survey: every reason the per-lane form refuses a compute program, not only the first. An
/// instruction it refuses is left out and the lowering goes on, so a later reason may follow
/// from an earlier one; a program the lane-mask analysis refuses gives that one reason.
pub fn survey_compute<I: Ir>(insts: &[Decoded], cs: &super::super::CsInterface, wave64: bool, ir: I) -> Vec<String> {
    match lower_with(insts, Stage::Compute(cs), wave64, ir, true) {
        Ok((_, _, noted)) => noted,
        Err(e) => vec![e],
    }
}

fn lower_with<I: Ir>(insts: &[Decoded], stage: Stage, wave64: bool, mut ir: I, survey: bool) -> R<(I, Vec<u8>, Vec<String>)> {
    // the lanes past a dispatch's thread limit leave at the start (`IO_THREAD_LIMIT`): a group
    // barrier would wait for them (#1426's form keeps them, out of EXEC, in such a program)
    if matches!(stage, Stage::Compute(_)) && insts.iter().any(|d| d.inst.name == "S_BARRIER") {
        return Err("s_barrier: the lanes past a dispatch's thread limit leave at the start".into());
    }
    // so would a whole-wave reduction read their registers
    if matches!(stage, Stage::Compute(_)) && super::super::lanes_on::turns_lanes_on(insts) {
        return Err("lanes turned on by the program: those past a dispatch's thread limit leave at the start".into());
    }
    let kernel = matches!(stage, Stage::Kernel);
    let graphics = matches!(stage, Stage::Vertex | Stage::Pixel);
    let coherent_vscnt_sync = !graphics
        && super::super::emit::coherent_images_for_insts(insts, graphics)
        && super::super::emit::has_global_uav_sync(insts);
    // a PS: lanes may run outside the launch EXEC (its helper lanes); a VS has none, each D3D
    // vertex invocation being one lane
    let pixel = matches!(stage, Stage::Pixel);
    let launch = if pixel { lane_masks::LaunchExec::Unknown } else { lane_masks::LaunchExec::All };
    // Ballots reconstruct every bit only when the entire console wave is present.
    let wave_branches = matches!(stage, Stage::Compute(cs) if cs.threads.iter().product::<u32>() % (if wave64 { 64 } else { 32 }) == 0)
        && ir.can_wave_branch();
    let sum = lane_masks::analyze_branches(insts, wave64, launch, wave_branches).map_err(|e| e.to_string())?;
    let scc_live_after = if wave_branches {
        compute_scc_liveness(insts, &sum)
    } else {
        vec![true; insts.len()]
    };
    let n = sum.blocks.len();
    if n == 0 {
        return Err("empty program".into());
    }
    // IR blocks: 0 prologue, 1..=n the program's, n + 1 exit, n + 2 lane 0's scalar stores,
    // n + 3 every lane's vector stores, n + 4 the way to the exit of lanes outside EXEC at launch,
    // then for every coalesced guarded run (only the lanes with their EXEC bit enter): the run's
    // block and the one the rest of its block continues in. `tail[b]`: the IR block the
    // program's block b ends in.
    let (exit, sstore, vstore, skip) = (n + 1, n + 2, n + 3, n + 4);
    let guarded: HashSet<u64> = sum.guarded.iter().copied().collect();
    let (lane_tests, lane_arms) = if wave_branches && !wave64 {
        exec_triangles(insts, &sum, &guarded, coherent_vscnt_sync)
    } else {
        (vec![false; n], vec![false; n])
    };
    let mut splits: Vec<Vec<(std::ops::Range<usize>, usize, usize)>> = vec![Vec::new(); n]; // (run, body, cont)
    let mut count = n + 5;
    for (b, block) in sum.blocks.iter().enumerate() {
        if lane_arms[b] { continue; }
        for run in coalesced_runs_with(insts, &block.insts, &guarded, coherent_vscnt_sync) {
            // Pure runs can select at the writes. Branching there pays for a
            // join phi for every live output and can create thousands of blocks.
            if wave_branches && !wave64 && !insts[run.clone()].iter().any(must_branch) {
                continue;
            }
            splits[b].push((run, count, count + 1));
            count += 2;
        }
    }
    let tail: Vec<usize> = (0..n).map(|b| splits[b].last().map_or(blk(b), |s| s.2)).collect();
    let mut partial = vec![false; count];
    let mut def_owner: Vec<usize> = (0..count).collect();
    let mut use_owner: Vec<usize> = (0..count).collect();
    for (b, p) in partial_blocks(&sum).into_iter().enumerate() {
        partial[blk(b)] = p || lane_arms[b];
        for &(_, s, c) in &splits[b] {
            partial[s] = true;
            partial[c] = p;
            def_owner[s] = s;
            use_owner[s] = blk(b);
            def_owner[c] = blk(b);
            use_owner[c] = blk(b);
        }
    }
    let ends: Vec<usize> = sum.order.iter().copied().filter(|&b| sum.blocks[b].succ.is_empty()).collect();
    let mut preds = vec![Vec::new(); count];
    preds[blk(0)] = vec![0];
    for &b in &sum.order {
        let mut seen = Vec::new();
        for &(s, _) in &sum.blocks[b].succ {
            if !seen.contains(&s) {
                seen.push(s);
                preds[blk(s)].push(tail[b]);
            }
        }
        let mut prev = blk(b);
        for &(_, s, c) in &splits[b] {
            preds[s] = vec![prev];
            preds[c] = vec![prev, s];
            prev = c;
        }
    }
    // compute: every lane that runs is in EXEC, and nothing is stored at the end – the store
    // blocks are left unreachable, and the skip block (a bare `ret`) takes the groups past a
    // folded dispatch's count
    if kernel {
        preds[skip] = vec![0];
        preds[sstore] = vec![exit];
        preds[vstore] = vec![exit, sstore];
    } else if matches!(stage, Stage::Compute(_)) {
        preds[skip] = vec![0];
    }
    preds[exit] = kernel.then_some(skip).into_iter().chain(ends.iter().map(|&b| tail[b])).collect();
    for i in 0..count {
        let id = ir.new_block();
        debug_assert_eq!(id, i);
    }
    let num_marker = ir.marker(Var::S(0));
    let bit_marker = ir.marker(Var::M(0));
    let mut l = Lower {
        ssa: Ssa::new(preds.clone()),
        ir,

        sum: &sum,
        guarded,
        wave_branches,
        scc_live_after,
        cur_inst: 0,
        wave64,
        num_marker,
        bit_marker,
        num_uses: Vec::new(),
        bit_uses: Vec::new(),
        lane: None,
        partial,
        track_frexp_denorm: super::super::emit::tracks_frexp_f32_denorm(insts),
        def_owner,
        use_owner,
        unguarded: false,
        def_block: std::collections::HashMap::new(),
        lane_uses: Vec::new(),
        dpp_src: None,
        dpp_en: None,
        noted: survey.then(Vec::new),
        graphics,
        coherent_vscnt_sync,
    };
    // the registers the program names, and the ones the runner reads back
    let mut sregs: Vec<u8> = vec![VCC, VCC + 1, 124, EXEC, EXEC + 1];
    let mut vregs: Vec<u16> = Vec::new();
    for d in insts {
        let (r, w) = rdna2::sgpr_uses(d);
        sregs.extend(r.iter().chain(&w).map(|&x| x as u8));
        let (r, w) = rdna2::vgpr_uses(d);
        vregs.extend(r.iter().chain(&w).map(|&x| x as u16));
    }
    sregs.retain(|&r| (r as usize) < KERNEL_SGPRS && r != 125);
    sregs.sort_unstable();
    sregs.dedup();
    vregs.sort_unstable();
    vregs.dedup();

    // prologue: the SGPRs from `io` (kernel: the whole register file; compute: the user data)
    l.ir.at(0);
    l.ssa.seal(&mut l.ir, 0);
    let lane = l.lane();
    for &r in &sregs {
        let a = l.ir.int(r as u32);
        let v = l.ir.io_load(a);
        l.write_num(0, r, v);
    }
    let mut row = None;
    match stage {
        Stage::Kernel => {
            let a = l.ir.int(KERNEL_SCC_SLOT as u32);
            let scc = l.ir.io_load(a);
            let z = l.ir.int(0);
            let scc = l.ir.icmp(Cmp::Ne, scc, z);
            l.ssa.write(0, Var::Scc, scc);
            let (base, stride) = (l.ir.int(KERNEL_SGPRS as u32), l.ir.int(KERNEL_VGPRS as u32));
            let r = l.ir.bin(Bin::Mul, lane, stride);
            let r = l.ir.bin(Bin::Add, base, r);
            for &v in &vregs {
                let o = l.ir.int(v as u32);
                let a = l.ir.bin(Bin::Add, r, o);
                let x = l.ir.io_load(a);
                l.ssa.write(0, Var::V(v), x);
            }
            row = Some(r);
            // lanes outside EXEC go straight to the end
            let active = l.read_bit(0, EXEC)?;
            l.write_bit(0, EXEC, active);
            l.ir.br_if(active, blk(0), skip);
            // … with their bits of every mask 0, as a whole-wave write leaves them
            l.ir.at(skip);
            l.ssa.seal(&mut l.ir, skip);
            let f = l.ir.boolean(false);
            for &r in &sregs {
                l.ssa.write(skip, Var::M(r), f);
            }
            l.ir.br(exit);
        }
        Stage::Compute(cs) => {
            let (flat, tid) = l.ir.compute_ids(cs.threads);
            // a dispatch folded into Y (`IO_GROUP_LIMIT` not 0: the console's group count in X):
            // the group in X from both ids, the groups past the count leave at once
            let a = l.ir.int(super::super::IO_GROUP_LIMIT as u32);
            let limit = l.ir.io_load(a);
            let (gx, gy) = (l.ir.group_id(0), l.ir.group_id(1));
            let k = l.ir.int(super::super::FOLD_X);
            let rows = l.ir.bin(Bin::Mul, gy, k);
            let group = l.ir.bin(Bin::Add, gx, rows);
            let z = l.ir.int(0);
            let folded = l.ir.icmp(Cmp::Ne, limit, z);
            let ids = [l.ir.select(folded, group, gx), l.ir.select(folded, z, gy)];
            let inside = l.ir.icmp(Cmp::Ult, group, limit);
            let t = l.ir.boolean(true);
            let runs = l.ir.select(folded, inside, t);
            // a dispatch with thread dimensions (`IO_THREAD_LIMIT`, 0: no limit): a lane whose
            // thread along an axis (the console's group, unfolded, times the group size plus
            // its thread in the group) is at or past the count leaves with the groups past a
            // folded count, as a thread the console never started: every lane that runs is
            // still in EXEC. (A count less 1 is the last thread that runs: 0 passes them all.)
            let groups = [ids[0], ids[1], l.ir.group_id(2)];
            let mut stays = t;
            let mut last = [z; 3];
            for k in 0..3 {
                let a = l.ir.int(super::super::IO_THREAD_LIMIT[k] as u32);
                let n = l.ir.io_load(a);
                let all = l.ir.int(u32::MAX);
                last[k] = l.ir.bin(Bin::Add, n, all);
                let size = l.ir.int(cs.threads[k]);
                let first = l.ir.bin(Bin::Mul, groups[k], size);
                let thread = l.ir.bin(Bin::Add, first, tid[k]);
                let ok = l.ir.icmp(Cmp::Ule, thread, last[k]);
                stays = l.ir.bin(Bin::And, stays, ok);
            }
            l.ir.before_lanes_leave(cs.threads, groups, last);
            let runs = l.ir.bin(Bin::And, runs, stays);
            // system SGPRs after the user data: the enabled group ids, then TG_SIZE
            let mut next = cs.user_sgprs as u8;
            for k in 0..3 {
                if cs.tgid[k as usize] {
                    let g = if k < 2 { ids[k as usize] } else { l.ir.group_id(k) };
                    l.write_num(0, next, g);
                    next += 1;
                }
            }
            if cs.tg_size {
                // waves in the group (a last partial one counts) | this wave's index << 6
                let lanes = if wave64 { 64 } else { 32 };
                let waves = l.ir.int(cs.threads.iter().product::<u32>().div_ceil(lanes));
                let sh = l.ir.int(lanes.trailing_zeros());
                let w = l.ir.bin(Bin::LShr, flat, sh);
                let six = l.ir.int(6);
                let w = l.ir.bin(Bin::Shl, w, six);
                let v = l.ir.bin(Bin::Or, waves, w);
                l.write_num(0, next, v);
            }
            let f = l.ir.boolean(false);
            l.ssa.write(0, Var::Scc, f);
            for &v in &vregs {
                let x = match v {
                    0 => tid[0],
                    1 if cs.tid_components >= 2 => tid[1],
                    2 if cs.tid_components >= 3 => tid[2],
                    _ => l.ir.int(0),
                };
                l.ssa.write(0, Var::V(v), x);
            }
            // every lane that runs is in EXEC
            let t = l.ir.boolean(true);
            if l.scalar_words() {
                let launch = l.ir.ballot(runs)[0];
                l.write_num(0, EXEC, launch);
            } else {
                l.write_bit(0, EXEC, t);
            }
            l.ir.br_if(runs, blk(0), skip);
            l.ir.at(skip);
            l.ssa.seal(&mut l.ir, skip);
            l.ir.ret();
        }
        Stage::Vertex | Stage::Pixel => {
            let Some(start) = l.ir.graphics_start(&vregs) else {
                return Err("VS / PS: this IR has no graphics entry".into());
            };
            for &(r, v) in &start.sgprs {
                l.write_num(0, r, v);
            }
            let f = l.ir.boolean(false);
            l.ssa.write(0, Var::Scc, f);
            for &v in &vregs {
                let x = match start.vgprs.iter().find(|x| x.0 == v) {
                    Some(&(_, x)) => x,
                    None => l.ir.int(0),
                };
                l.ssa.write(0, Var::V(v), x);
            }
            // every lane runs the program: a PS's helper lanes with their EXEC bit clear (the
            // kernel's way out for lanes outside EXEC would leave their quads short)
            l.write_bit(0, EXEC, start.exec);
            l.ir.br(blk(0));
            l.ir.at(skip);
            l.ssa.seal(&mut l.ir, skip);
            l.ir.ret();
        }
    }

    // the program, in reverse postorder; a block is sealed once all its predecessors are in
    let mut done = vec![false; count];
    done[0] = true;
    done[skip] = true;
    let seal_ready = |l: &mut Lower<I>, done: &[bool], b: usize| {
        if preds[b].iter().all(|&p| done[p]) {
            l.ssa.seal(&mut l.ir, b);
            true
        } else {
            false
        }
    };
    let mut sealed = vec![false; count];
    sealed[0] = true;
    for &b in &sum.order.clone() {
        let ib = blk(b);
        l.ir.at(ib);
        if !sealed[ib] {
            sealed[ib] = seal_ready(&mut l, &done, ib);
        }
        if b == 0 && !pixel && !l.scalar_words() {
            // the analysis takes the lanes that start the program as its EXEC (a PS keeps the
            // launch EXEC from its start: there the analysis does not know it)
            let t = l.ir.boolean(true);
            l.write_bit(ib, EXEC, t);
        }
        l.unguarded = lane_arms[b];
        let block = &sum.blocks[b];
        let last = block.insts.end - 1;
        let body_end = block_body_end(insts, &block.insts);
        let mut cur = ib;
        let mut split = splits[b].iter().peekable();
        let mut i = block.insts.start;
        while i < body_end {
            if let Some(&(ref run, s, c)) = split.next_if(|x| x.0.start == i) {
                // a coalesced guarded run: only the lanes with their EXEC bit enter `s`,
                // lowered unguarded; updated registers merge through SSA phis at `c`
                let e = l.read_bit(cur, EXEC)?;
                l.ir.br_if(e, s, c);
                done[cur] = true;
                l.ir.at(s);
                l.ssa.seal(&mut l.ir, s);
                l.unguarded = true;
                for j in run.clone() {
                    l.cur_inst = j;
                    let r = l.lower_inst(s, &insts[j]);
                    l.note_inst(r, s, &insts[j])?;
                }
                l.unguarded = false;
                l.ir.br(c);
                done[s] = true;
                l.ir.at(c);
                l.ssa.seal(&mut l.ir, c);
                cur = c;
                i = run.end;
            } else {
                let name = insts[i].inst.name;
                if matches!(stage, Stage::Pixel) && whole_quad(name) && l.partial[cur] {
                    l.note_inst(Err(format!("{name}: needs whole quads, in a block not every lane reaches")), cur, &insts[i])?;
                    i += 1;
                    continue;
                }
                l.cur_inst = i;
                let r = l.lower_inst(cur, &insts[i]);
                l.note_inst(r, cur, &insts[i])?;
                i += 1;
            }
        }
        l.unguarded = false;
        match block.succ.as_slice() {
            [(t, Edge::Taken), (f, Edge::NotTaken)] if lane_tests[b] => {
                let exec = l.read_bit(cur, EXEC)?;
                if insts[last].inst.name == "S_CBRANCH_EXECZ" {
                    l.ir.br_if(exec, blk(*f), blk(*t));
                } else {
                    l.ir.br_if(exec, blk(*t), blk(*f));
                }
            }
            [] => l.ir.br(exit),
            [(t, Edge::Always)] => l.ir.br(blk(*t)),
            [(t, _), (f, _)] if t == f => l.ir.br(blk(*t)),
            [(t, Edge::Taken), (f, Edge::NotTaken)] => match l.cond(cur, &insts[last]) {
                Ok(c) => l.ir.br_if(c, blk(*t), blk(*f)),
                Err(e) => {
                    l.note(Err(e))?;
                    let c = l.ir.boolean(true);
                    l.ir.br_if(c, blk(*t), blk(*f));
                }
            },
            s => {
                l.note(Err(format!("block {b}: successors {s:?}")))?;
                l.ir.br(blk(s[0].0));
            }
        }
        done[cur] = true;
        for &(s, _) in &block.succ {
            let is = blk(s);
            if !sealed[is] && l.sum.order.contains(&s) {
                // the successor's own code comes later; sealing it early is fine once its
                // predecessors are all in
                if preds[is].iter().all(|&p| done[p]) {
                    l.ssa.seal(&mut l.ir, is);
                    sealed[is] = true;
                }
            }
        }
    }
    for b in 1..=n {
        if !sealed[b] && preds[b].iter().all(|&p| done[p]) {
            l.ssa.seal(&mut l.ir, b);
            sealed[b] = true;
        }
    }

    l.ir.at(exit);
    l.ssa.seal(&mut l.ir, exit);
    let mut stale: Vec<u8> = Vec::new();
    let Some(row) = row else {
        // compute: nothing to store; a VS / PS: its end
        if graphics {
            l.ir.graphics_end();
        }
        l.ir.ret();
        for b in [sstore, vstore] {
            l.ir.at(b);
            l.ssa.seal(&mut l.ir, b);
            l.ir.ret();
        }
        return l.finish(stale);
    };
    // kernel exit: every lane is here; masks the runner reads as numbers are the wave's ballots
    let mut sval: Vec<(u8, I::V)> = Vec::new();
    let mut i = 0;
    while i < sregs.len() {
        let r = sregs[i];
        i += 1;
        let s = l.read(exit, Var::S(r));
        if l.ssa.resolve_value(s) != l.num_marker && !l.reaches(s, l.num_marker) {
            l.num_uses.push(s);
            if l.stale(exit, s) {
                stale.push(r);
            }
            sval.push((r, s));
            continue;
        }
        if !l.holds_mask(exit, r) {
            if l.wave64 && r > 0 && sval.iter().any(|&(x, _)| x == r) {
                continue; // the upper half of a mask stored with its pair
            }
            return Err(format!("s{r}: neither a number nor a mask at the end"));
        }
        // read directly: a stale bit here is reported, not refused (only the ABI's store sees it)
        let m = l.read(exit, Var::M(r));
        if r != EXEC && l.stale(exit, m) {
            stale.push(r);
            if l.wave64 {
                stale.push(r + 1); // the upper half comes from the same mask
            }
        }
        let [lo, hi] = l.ir.ballot(m);
        sval.push((r, lo));
        if l.wave64 {
            sval.retain(|&(x, _)| x != r + 1);
            sval.push((r + 1, hi));
            if sregs.get(i) == Some(&(r + 1)) {
                i += 1;
            }
        }
    }
    let scc = l.read(exit, Var::Scc);
    if l.stale(exit, scc) {
        stale.push(KERNEL_SCC_SLOT as u8);
    }
    let vval: Vec<(u16, I::V)> = vregs.iter().map(|&v| (v, l.read(exit, Var::V(v)))).collect();
    let z = l.ir.int(0);
    let first = l.ir.icmp(Cmp::Eq, lane, z);
    l.ir.br_if(first, sstore, vstore);
    l.ir.at(sstore);
    l.ssa.seal(&mut l.ir, sstore);
    for &(r, v) in &sval {
        let a = l.ir.int(r as u32);
        l.ir.res_store(a, v);
    }
    let a = l.ir.int(KERNEL_SCC_SLOT as u32);
    let s = l.ir.zext(scc);
    l.ir.res_store(a, s);
    l.ir.br(vstore);
    l.ir.at(vstore);
    l.ssa.seal(&mut l.ir, vstore);
    for &(v, x) in &vval {
        let o = l.ir.int(v as u32);
        let a = l.ir.bin(Bin::Add, row, o);
        l.ir.res_store(a, x);
    }
    l.ir.ret();
    l.finish(stale)
}

impl<I: Ir> Lower<'_, I> {
    /// The condition under which a lane takes the branch ending block b.
    fn cond(&mut self, b: usize, d: &Decoded) -> R<I::V> {
        if self.scalar_words() {
            let reg = match d.inst.name {
                "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" => Some(VCC),
                "S_CBRANCH_EXECZ" | "S_CBRANCH_EXECNZ" => Some(EXEC),
                _ => None,
            };
            if let Some(reg) = reg {
                let word = self.read_num(b, reg)?;
                let z = self.ir.int(0);
                let cmp = if d.inst.name.ends_with("NZ") { Cmp::Ne } else { Cmp::Eq };
                return Ok(self.ir.icmp(cmp, word, z));
            }
        }
        Ok(match d.inst.name {
            "S_CBRANCH_SCC1" => self.read_scc(b),
            "S_CBRANCH_SCC0" => {
                let s = self.read_scc(b);
                self.not(s)
            }
            n @ ("S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ") => {
                let v = self.read_bit(b, VCC)?;
                let c = if self.wave_branches { self.mask_nonzero(v) } else { v };
                if n == "S_CBRANCH_VCCZ" {
                    self.not(c)
                } else {
                    c
                }
            }
            "S_CBRANCH_EXECNZ" => {
                let e = self.read_bit(b, EXEC)?;
                self.mask_nonzero(e)
            }
            "S_CBRANCH_EXECZ" => {
                let e = self.read_bit(b, EXEC)?;
                let c = self.mask_nonzero(e);
                self.not(c)
            }
            n => return Err(format!("unsupported branch {n}")),
        })
    }

    /// Whether a lane reading mask bit v in block c may see its own stale bit: v (or a phi
    /// operand reaching it) was written in another block that not every lane passed through.
    /// The hardware's whole-wave write left the absent lanes' bits 0 there; this lane kept its
    /// own older one. EXEC is not concerned: an absent lane's bit is 0 in both.
    fn stale(&self, c: usize, v: I::V) -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            let v = self.ssa.resolve_value(v);
            if !seen.insert(v) {
                continue;
            }
            match self.ssa.phi_operands(v) {
                Some(ops) => work.extend_from_slice(ops),
                None => {
                    if let Some(&b) = self.def_block.get(&v) {
                        if self.def_owner[b] != self.use_owner[c] && self.partial[b] {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Whether v is (or is a phi reaching) `marker`.
    fn reaches(&self, v: I::V, marker: I::V) -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            let v = self.ssa.resolve_value(v);
            if v == marker {
                return true;
            }
            if seen.insert(v) {
                if let Some(ops) = self.ssa.phi_operands(v) {
                    work.extend_from_slice(ops);
                }
            }
        }
        false
    }

    /// Every phi is complete: no number may come from a mask, nor a mask bit from a number, nor
    /// a lane read a mask bit it kept from before a write it skipped.
    fn finish(mut self, mut stale: Vec<u8>) -> R<(I, Vec<u8>, Vec<String>)> {
        if self.num_uses.iter().any(|&v| self.reaches(v, self.num_marker)) {
            self.note(Err("a mask read as a number (through a join)".into()))?;
        }
        if self.bit_uses.iter().any(|&v| self.reaches(v, self.bit_marker)) {
            self.note(Err("a number read as a mask (through a join)".into()))?;
        }
        if self.lane_uses.iter().any(|&(c, v)| self.stale(c, v)) {
            self.note(Err("a value written while some lanes were elsewhere, read after they met again".into()))?;
        }
        stale.sort_unstable();
        stale.dedup();
        Ok((self.ir, stale, self.noted.unwrap_or_default()))
    }

    fn note_inst(&mut self, r: R<()>, b: usize, d: &Decoded) -> R<()> {
        if r.is_err() && self.noted.is_some() {
            let (z, f) = (self.ir.int(0), self.ir.boolean(false));
            for s in rdna2::sgpr_uses(d).1 {
                if s < KERNEL_SGPRS as u64 && s != 125 {
                    self.ssa.write(b, Var::S(s as u8), z);
                    self.ssa.write(b, Var::M(s as u8), f);
                }
            }
            if d.inst.name.starts_with("S_") {
                self.ssa.write(b, Var::Scc, f);
            }
        }
        self.note(r)
    }

    /// A refusal: the error, or in survey mode noted and passed over.
    fn note(&mut self, r: R<()>) -> R<()> {
        match (r, &mut self.noted) {
            (Err(e), Some(n)) => {
                n.push(e);
                Ok(())
            }
            (r, _) => r,
        }
    }
}

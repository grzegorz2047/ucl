//! Instruction dispatch and foreign-lowering bridge (`Ir::foreign`).

use super::*;

impl<I: Ir> Lower<'_, I> {
    /// A refused instruction in block b: as `note`, and in survey mode the SGPRs (and, for a
    /// scalar instruction, SCC) it writes are left as 0 in both views (number and mask bit),
    /// so that a later read does not report a refusal that only follows from this one.
    /// An instruction this lowering has no semantics of, through `Ir::foreign` (#1426's
    /// per-instruction lowering) with the lane-mask analysis's guard: `true` where EXEC is proven
    /// (or inside a coalesced guarded run's block, `in_guarded_run`), else the lane's EXEC bit. Its SGPR
    /// operands are read as numbers (a mask read whole is refused, as everywhere), the mask a
    /// VALU reads lane by lane (`v_cndmask_b32`'s selector, a carry-in) as a number holding only
    /// this lane's bit, and a mask it writes (a compare, a carry-out) comes back as this lane's
    /// bit of the ballot it makes. Of the instructions writing EXEC, only `v_cmpx_*` is taken.
    fn bridge(&mut self, b: usize, d: &Decoded, in_guarded_run: bool) -> R<()> {
        let name = d.inst.name;
        let (whole, written) = super::super::x64_masks::uses(d);
        let (_, explicit_w) = rdna2::sgpr_uses(d);
        let writes = explicit_w.iter().fold(written, |m, &r| m | 1u128 << r);
        // `v_cmpx_*`: EXEC goes in as this lane's bit and comes back as its bit of the result
        let cmpx = name.starts_with("V_CMPX");
        if writes & (3 << 126) != 0 && !cmpx {
            return Err("writes EXEC".into());
        }
        if name == "S_BARRIER" && self.partial[b] {
            return Err("a barrier where some lanes are elsewhere".into());
        }
        if self.track_frexp_denorm && self.partial[b] && super::super::emit::writes_frexp_f32_denorm(d) {
            return Err("a FREXP denormal mode write where some lanes are elsewhere".into());
        }
        let operand = |input: bool, ty: &str| d.ienc.operands.iter().any(|o| o.input == input && o.output != input && o.ty == ty);
        let mut inputs: Vec<(Var, I::V)> = Vec::new();
        // SGPRs read whole: numbers (EXEC included, which holds a mask here: refused)
        for r in (0..128u8).filter(|&r| whole >> r & 1 != 0 && r != 125 && !(cmpx && r >= EXEC)) {
            let v = self.read_num(b, r)?;
            inputs.push((Var::S(r), v));
        }
        // a mask read lane by lane: a number with only this lane's bit
        let vop3 = d.enc.name.starts_with("ENC_VOP3") || d.enc.name.starts_with("VOP3");
        let lane_mask = if cmpx {
            Some(EXEC as u64)
        } else if matches!(name, "V_CNDMASK_B32" | "V_ADD_CO_CI_U32" | "V_SUB_CO_CI_U32" | "V_SUBREV_CO_CI_U32") {
            Some(if vop3 { rdna2::field_value(d.enc, &d.words, "SRC2").unwrap_or(0) } else { VCC as u64 })
        } else {
            None
        };
        if let Some(m) = lane_mask {
            if self.scalar_words() && m <= 126 && m != 125 {
                // Pass the actual SGPRs. The neighbor can also be a numeric
                // operand of the same instruction.
                for r in [m as u8, m as u8 + 1] {
                    if !inputs.iter().any(|&(var, _)| var == Var::S(r)) {
                        let w = self.read_num(b, r)?;
                        inputs.push((Var::S(r), w));
                    }
                }
            } else if m <= 127 && m != 125 {
                let bit = self.src_bit(b, d, m)?;
                let lane = self.lane();
                let one = self.ir.zext(bit);
                let c31 = self.ir.int(31);
                let sh = self.ir.bin(Bin::And, lane, c31);
                let own = self.ir.bin(Bin::Shl, one, sh);
                if self.wave64 {
                    let (c32, z) = (self.ir.int(32), self.ir.int(0));
                    let upper = self.ir.icmp(Cmp::Uge, lane, c32);
                    let (lo, hi) = (self.ir.select(upper, z, own), self.ir.select(upper, own, z));
                    inputs.push((Var::S(m as u8), lo));
                    inputs.push((Var::S(m as u8 + 1), hi));
                } else {
                    // #1426 reads the mask as an SGPR pair in wave32 too: the upper one is 0
                    let z = self.ir.int(0);
                    inputs.push((Var::S(m as u8), own));
                    inputs.push((Var::S(m as u8 + 1), z));
                }
            }
        }
        if operand(true, "OPR_SSRC_SPECIAL_SCC") {
            let s = self.read_scc(b);
            let s = self.ir.zext(s);
            inputs.push((Var::Scc, s));
        }
        // VGPRs read, and the ones written (a write keeps the old value where the guard is off)
        let (vr, vw) = rdna2::vgpr_uses(d);
        let mut vregs: Vec<u16> = vr.iter().chain(&vw).map(|&v| v as u16).collect();
        vregs.sort_unstable();
        vregs.dedup();
        for &v in &vregs {
            let x = self.read(b, Var::V(v));
            inputs.push((Var::V(v), x));
        }
        // outputs: VGPRs, SGPRs (their current values seeded too, so an output the instruction
        // leaves alone reads back unchanged), SCC
        let sw: Vec<u8> = (0..128u8).filter(|&r| writes >> r & 1 != 0 && r != 125).collect();
        for &r in &sw {
            if !inputs.iter().any(|&(v, _)| v == Var::S(r)) {
                let x = self.read(b, Var::S(r));
                inputs.push((Var::S(r), x));
            }
        }
        let writes_scc = operand(false, "OPR_SSRC_SPECIAL_SCC");
        let mut outputs: Vec<Var> = vw.iter().map(|&v| Var::V(v as u16)).collect();
        outputs.extend(sw.iter().map(|&r| Var::S(r)));
        if writes_scc {
            outputs.push(Var::Scc);
        }
        let cmp = name.starts_with("V_CMP");
        let old_exec = if cmp && !in_guarded_run { Some(self.read_bit(b, EXEC)?) } else { None };
        let guard = if cmpx || in_guarded_run || !self.guarded.contains(&d.pc) { self.ir.boolean(true) } else { self.read_bit(b, EXEC)? };
        let mask = if matches!(d.variant, Variant::Dpp16 | Variant::Dpp8) {
            let fi = if d.variant == Variant::Dpp16 {
                let e = super::super::emit::ext_encoding(d).ok_or("DPP encoding")?;
                rdna2::field_value(e, &d.words, "FI").unwrap_or(0) == 1
            } else {
                rdna2::field_value(d.enc, &d.words, "SRC0").unwrap_or(0) == 0xEA
            };
            if fi {
                self.all_lanes(b, "DPP fetch-inactive")?;
            }
            let [el, eh] = self.exec_words(b, true)?;
            Some((el, eh))
        } else {
            None
        };
        let vals = self.ir.foreign(d, guard, mask, &inputs, &outputs)?;
        for (&var, &v) in outputs.iter().zip(&vals) {
            match var {
                Var::V(_) => self.ssa.write(b, var, v),
                Var::Scc => {
                    let z = self.ir.int(0);
                    let s = self.ir.icmp(Cmp::Ne, v, z);
                    self.write_scc(b, s);
                }
                Var::S(_) | Var::M(_) => {}
            }
        }
        if name.starts_with("V_") && !sw.is_empty() {
            // a mask (a compare, a carry-out): this lane's bit of the ballot the instruction made
            let base = sw[0];
            let lo = vals[outputs.iter().position(|&v| v == Var::S(base)).unwrap()];
            if self.scalar_words() && cmp && !self.partial[b] {
                // A native compare from the bridge has already balloted the
                // predicate. Keep its word and clear bits outside guest EXEC.
                let exec = self.read_num(b, EXEC)?;
                let word = self.ir.bin(Bin::And, lo, exec);
                self.write_num(b, base, word);
                return Ok(());
            }
            let word = match (self.wave64, outputs.iter().position(|&v| v == Var::S(base + 1))) {
                (true, Some(k)) => {
                    let lane = self.lane();
                    let c32 = self.ir.int(32);
                    let upper = self.ir.icmp(Cmp::Uge, lane, c32);
                    self.ir.select(upper, vals[k], lo)
                }
                _ => lo,
            };
            let lane = self.lane();
            let c31 = self.ir.int(31);
            let sh = self.ir.bin(Bin::And, lane, c31);
            let x = self.ir.bin(Bin::LShr, word, sh);
            let one = self.ir.int(1);
            let x = self.ir.bin(Bin::And, x, one);
            let z = self.ir.int(0);
            let bit = self.ir.icmp(Cmp::Ne, x, z);
            // `v_cmp*` / `v_cmpx*`: inactive lanes always clear their result bit (#1426's
            // lowering ran with the guard `true`, so its result is the compare alone)
            let bit = match old_exec {
                Some(e) => self.ir.bin(Bin::And, bit, e),
                None => bit,
            };
            self.write_bit(b, base, bit);
        } else {
            for (&var, &v) in outputs.iter().zip(&vals) {
                if let Var::S(r) = var {
                    self.write_num(b, r, v);
                }
            }
        }
        Ok(())
    }

    /// Lowers one non-terminator instruction in block `b`, falling back to `bridge`.
    pub(super) fn lower_inst(&mut self, b: usize, d: &Decoded) -> R<()> {
        let name = d.inst.name;
        let r = if name.starts_with("S_LOAD_") || name.starts_with("S_BUFFER_LOAD_") {
            self.smem(b, d)
        } else if name.starts_with("S_") {
            self.salu(b, d)
        } else if name.starts_with("V_") {
            self.valu(b, d)
        } else if name.starts_with("GLOBAL_") || name.starts_with("FLAT_") {
            self.vmem(b, d)
        } else if name == "DS_SWIZZLE_B32" {
            self.swizzle(b, d)
        } else {
            Err(format!("unsupported {name}"))
        };
        self.or_bridge(r, b, d, self.unguarded)
    }

    /// `r`, or an instruction it calls unsupported lowered through `bridge`.
    fn or_bridge(&mut self, r: R<()>, b: usize, d: &Decoded, in_guarded_run: bool) -> R<()> {
        match r {
            Err(e) if e.starts_with("unsupported ") => match self.bridge(b, d, in_guarded_run) {
                Ok(()) => Ok(()),
                Err(f) if f == "no foreign lowering" => Err(e),
                Err(f) => Err(format!("{e} ({f})")),
            },
            r => r,
        }
    }
}

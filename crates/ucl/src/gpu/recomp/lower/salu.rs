//! Scalar ALU lowering (`s_*` mask and numeric instructions).

use super::*;

impl<I: Ir> Lower<'_, I> {
    pub(super) fn salu(&mut self, b: usize, d: &Decoded) -> R<()> {
        let name = d.inst.name;
        let fv = |f: &str| rdna2::field_value(d.enc, &d.words, f);
        let (s0, s1, sd) = (fv("SSRC0").unwrap_or(0), fv("SSRC1").unwrap_or(0), fv("SDST").unwrap_or(0) as u8);
        // SALU transforms the entire word, including bits of lanes absent
        // at launch. Re-balloting WQM or NOT would lose those bits.
        if self.scalar_words() && name == "S_WQM_B32" {
            let a = self.src(b, d, s0)?;
            let one = self.ir.int(1);
            let two = self.ir.int(2);
            let shifted = self.ir.bin(Bin::LShr, a, one);
            let spread = self.ir.bin(Bin::Or, a, shifted);
            let shifted = self.ir.bin(Bin::LShr, spread, two);
            let spread = self.ir.bin(Bin::Or, spread, shifted);
            let starts = self.ir.int(0x1111_1111);
            let hits = self.ir.bin(Bin::And, spread, starts);
            let fifteen = self.ir.int(15);
            let v = self.ir.bin(Bin::Mul, hits, fifteen);
            self.write_num(b, sd, v);
            let z = self.ir.int(0);
            let scc = self.ir.icmp(Cmp::Ne, v, z);
            self.write_scc(b, scc);
            return Ok(());
        }
        if self.wave_salu(b, d)? {
            return Ok(());
        }
        if name == "S_GETPC_B64" {
            // the address after it, as the program's offset (#1426's `s_getpc_b64`): read only by
            // the far jump `resolve_far_jumps` resolved
            let (lo, hi) = (self.ir.int((d.pc + d.len as u64) as u32), self.ir.int(0));
            self.write_num(b, sd, lo);
            self.write_num(b, sd + 1, hi);
            return Ok(());
        }
        let width = if self.wave64 { "_B64" } else { "_B32" };
        // s_wqm: every lane where the analysis found it so (whole-quad mode of the launch EXEC);
        // any other mask would need the lanes of the quad
        if name.strip_prefix("S_WQM") == Some(width) {
            if !self.sum.wqm_all.contains(&d.pc) {
                return Err(format!("{name} of a mask other than the launch EXEC"));
            }
            let t = self.ir.boolean(true);
            self.write_bit(b, sd, t);
            self.write_scc(b, t);
            return Ok(());
        }
        // mask-width ops: on lane bits when they write EXEC, are a saveexec, or read a mask
        if let Some(base) = name.strip_suffix(width) {
            let op = base.trim_start_matches("S_");
            let saveexec = op.strip_suffix("_SAVEEXEC").or_else(|| op.strip_suffix("_WREXEC"));
            // SOP1 has no SSRC1: only the sources the encoding has
            let srcs: Vec<u64> = std::iter::once(s0).chain(d.enc.field("SSRC1").map(|_| s1)).collect();
            let words = self.scalar_words();
            let reads_mask = words || srcs.iter().any(|&c| c <= 127 && c != 124 && self.holds_mask(b, c as u8));
            let bitwise = matches!(op, "MOV" | "NOT" | "AND" | "OR" | "XOR" | "ANDN2" | "ORN2" | "ANDN1" | "ORN1" | "NAND" | "NOR" | "XNOR");
            let get = |l: &mut Self, code| if words { l.src(b, d, code) } else { l.src_bit(b, d, code) };
            let put = |l: &mut Self, reg, v| if words { l.write_num(b, reg, v) } else { l.write_bit(b, reg, v) };
            let set_scc = |l: &mut Self, v| {
                let scc = if words {
                    let z = l.ir.int(0);
                    l.ir.icmp(Cmp::Ne, v, z)
                } else { l.mask_nonzero_scc(v) };
                l.write_scc(b, scc);
            };
            if let Some(op) = saveexec {
                let a = get(self, s0)?;
                let old = get(self, EXEC as u64)?;
                let new = self.mask_logic(op, a, old)?;
                put(self, EXEC, new);
                if sd != 125 {
                    put(self, sd, if base.ends_with("_WREXEC") { new } else { old });
                }
                set_scc(self, new);
                return Ok(());
            }
            if op == "CSELECT" && (sd == EXEC || reads_mask) {
                // `s_cselect_b64 s, exec, 0`: the lane's bit of the source SCC picks
                let (a, c) = (get(self, s0)?, get(self, s1)?);
                let scc = self.read_scc(b);
                let v = self.ir.select(scc, a, c);
                put(self, sd, v);
                return Ok(());
            }
            if bitwise && (sd == EXEC || reads_mask) {
                let a = get(self, s0)?;
                let v = match op {
                    "MOV" => a,
                    "NOT" if words => {
                        let all = self.ir.int(u32::MAX);
                        self.ir.bin(Bin::Xor, a, all)
                    }
                    "NOT" => self.not(a),
                    _ => {
                        let c = get(self, s1)?;
                        self.mask_logic(op, a, c)?
                    }
                };
                put(self, sd, v);
                if op != "MOV" {
                    set_scc(self, v);
                }
                return Ok(());
            }
        }
        // mask compares (`s_cmp_lg_u64 exec, 0`): whether the lane's bits differ / agree
        let cmp64 = if self.wave64 { ["S_CMP_EQ_U64", "S_CMP_LG_U64"] } else { ["S_CMP_EQ_U32", "S_CMP_LG_U32"] };
        if cmp64.contains(&name) && [s0, s1].iter().any(|&c| c <= 127 && self.holds_mask(b, c as u8)) {
            let (a, c) = (self.src_bit(b, d, s0)?, self.src_bit(b, d, s1)?);
            let x = self.ir.bin(Bin::Xor, a, c);
            let x = self.mask_nonzero_scc(x);
            let v = if name == cmp64[0] { self.not(x) } else { x };
            self.write_scc(b, v);
            return Ok(());
        }
        // numbers
        let num2 = |l: &mut Self, op: Bin| -> R<I::V> {
            let (a, c) = (l.src(b, d, s0)?, l.src(b, d, s1)?);
            Ok(l.ir.bin(op, a, c))
        };
        let nonzero = |l: &mut Self, v: I::V| {
            let z = l.ir.int(0);
            l.ir.icmp(Cmp::Ne, v, z)
        };
        match name {
            "S_MOV_B32" => {
                let v = self.src(b, d, s0)?;
                self.write_num(b, sd, v);
            }
            "S_MOVK_I32" => {
                let v = self.ir.int(fv("SIMM16").unwrap_or(0) as u16 as i16 as i32 as u32);
                self.write_num(b, sd, v);
            }
            "S_MOV_B64" => {
                let (lo, hi) = self.src64(b, d, s0)?;
                self.write_num(b, sd, lo);
                self.write_num(b, sd + 1, hi);
            }
            "S_ADD_U32" | "S_SUB_U32" => {
                let (a, c) = (self.src(b, d, s0)?, self.src(b, d, s1)?);
                let (op, carry) = if name == "S_ADD_U32" { (Bin::Add, true) } else { (Bin::Sub, false) };
                let v = self.ir.bin(op, a, c);
                // carry out: the sum wrapped below a; borrow: a < b
                let scc = if carry { self.ir.icmp(Cmp::Ult, v, a) } else { self.ir.icmp(Cmp::Ult, a, c) };
                self.write_num(b, sd, v);
                self.write_scc(b, scc);
            }
            "S_CSELECT_B32" => {
                let (a, c) = (self.src(b, d, s0)?, self.src(b, d, s1)?);
                let scc = self.read_scc(b);
                let v = self.ir.select(scc, a, c);
                self.write_num(b, sd, v);
            }
            "S_CSELECT_B64" => {
                let ((al, ah), (cl, ch)) = (self.src64(b, d, s0)?, self.src64(b, d, s1)?);
                let scc = self.read_scc(b);
                let (lo, hi) = (self.ir.select(scc, al, cl), self.ir.select(scc, ah, ch));
                self.write_num(b, sd, lo);
                self.write_num(b, sd + 1, hi);
            }
            "S_ADDC_U32" | "S_SUBB_U32" => {
                // with SCC as the carry in / borrow in, and the carry / borrow out in SCC
                let (a, c) = (self.src(b, d, s0)?, self.src(b, d, s1)?);
                let cin = self.read_scc(b);
                let cin = self.ir.zext(cin);
                let (v, out) = if name == "S_ADDC_U32" {
                    let t = self.ir.bin(Bin::Add, a, c);
                    let v = self.ir.bin(Bin::Add, t, cin);
                    let (c1, c2) = (self.ir.icmp(Cmp::Ult, t, a), self.ir.icmp(Cmp::Ult, v, t));
                    (v, self.ir.bin(Bin::Or, c1, c2))
                } else {
                    let t = self.ir.bin(Bin::Sub, a, c);
                    let v = self.ir.bin(Bin::Sub, t, cin);
                    let (b1, b2) = (self.ir.icmp(Cmp::Ult, a, c), self.ir.icmp(Cmp::Ult, t, cin));
                    (v, self.ir.bin(Bin::Or, b1, b2))
                };
                self.write_num(b, sd, v);
                self.write_scc(b, out);
            }
            "S_ADD_I32" | "S_SUB_I32" => {
                let (a, c) = (self.src(b, d, s0)?, self.src(b, d, s1)?);
                let op = if name == "S_ADD_I32" { Bin::Add } else { Bin::Sub };
                let v = self.ir.bin(op, a, c);
                // signed overflow: the operands' signs agree (add) / differ (sub) and the result's differs
                let (av, cv) = (self.ir.bin(Bin::Xor, a, v), self.ir.bin(Bin::Xor, c, v));
                let both = if op == Bin::Add {
                    self.ir.bin(Bin::And, av, cv)
                } else {
                    let ac = self.ir.bin(Bin::Xor, a, c);
                    self.ir.bin(Bin::And, ac, av)
                };
                let z = self.ir.int(0);
                let scc = self.ir.icmp(Cmp::Slt, both, z);
                self.write_num(b, sd, v);
                self.write_scc(b, scc);
            }
            "S_MUL_I32" => {
                let v = num2(self, Bin::Mul)?;
                self.write_num(b, sd, v);
            }
            "S_AND_B32" | "S_OR_B32" | "S_XOR_B32" => {
                let op = match name {
                    "S_AND_B32" => Bin::And,
                    "S_OR_B32" => Bin::Or,
                    _ => Bin::Xor,
                };
                let v = num2(self, op)?;
                let scc = nonzero(self, v);
                self.write_num(b, sd, v);
                self.write_scc(b, scc);
            }
            "S_LSHL_B32" | "S_LSHR_B32" | "S_ASHR_I32" => {
                let (a, c) = (self.src(b, d, s0)?, self.src(b, d, s1)?);
                let c31 = self.ir.int(31);
                let sh = self.ir.bin(Bin::And, c, c31);
                let op = match name {
                    "S_LSHL_B32" => Bin::Shl,
                    "S_LSHR_B32" => Bin::LShr,
                    _ => Bin::AShr,
                };
                let v = self.ir.bin(op, a, sh);
                let scc = nonzero(self, v);
                self.write_num(b, sd, v);
                self.write_scc(b, scc);
            }
            n if n.starts_with("S_CMP_") && (n.ends_with("_U32") || n.ends_with("_I32")) => {
                let (a, c) = (self.src(b, d, s0)?, self.src(b, d, s1)?);
                let signed = n.ends_with("_I32");
                let p = match &n[6..8] {
                    "EQ" => Cmp::Eq,
                    "LG" => Cmp::Ne,
                    "GT" => if signed { Cmp::Sgt } else { Cmp::Ugt },
                    "GE" => if signed { Cmp::Sge } else { Cmp::Uge },
                    "LT" => if signed { Cmp::Slt } else { Cmp::Ult },
                    "LE" => if signed { Cmp::Sle } else { Cmp::Ule },
                    _ => return Err(format!("unsupported {n}")),
                };
                let v = self.ir.icmp(p, a, c);
                self.write_scc(b, v);
            }
            "S_WAITCNT_VSCNT" if is_coherent_vscnt0(d, self.coherent_vscnt_sync) => {
                return Err("unsupported S_WAITCNT_VSCNT".into());
            }
            "S_NOP" | "S_WAITCNT" | "S_WAITCNT_VSCNT" | "S_WAITCNT_VMCNT" | "S_WAITCNT_LGKMCNT" | "S_WAITCNT_EXPCNT" | "S_INST_PREFETCH" | "S_CLAUSE" => {}
            "S_SETREG_IMM32_B32" | "S_SETREG_B32" => {
                let s = fv("SIMM16").unwrap_or(0);
                return Err(format!("unsupported {name} hwreg {} offset {} size {}", s & 0x3F, (s >> 6) & 0x1F, ((s >> 11) & 0x1F) + 1));
            }
            n => return Err(format!("unsupported {n}")),
        }
        Ok(())
    }
}

//! Scalar ALU instruction emission (`s_*`, `s_setreg_*`, `s_movrel*`, 64-bit SALU).

use super::*;

impl Em {
    // ---------------------------------------------------------------- scalar ALU

    fn setreg(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let simm = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
        let denorm_shift = if self.track_frexp_denorm { frexp_f32_denorm_shift(simm) } else { None };
        if let Some(shift) = denorm_shift {
            if name == "s_setreg_imm32_b32" {
                let imm = d.literal.ok_or("literal")?;
                self.line(&format!("ucl_frexp_f32_denorm = {}u;", 1 + ((imm >> shift) & 1)));
            } else {
                let src = self.code32(Self::field(d, "SDST"), None, false).ok_or("register")?;
                self.line(&format!("ucl_frexp_f32_denorm = 1u + (({src} >> {shift}u) & 1u);"));
            }
        }
        let (sp_mask, dp_mask, off) = hwreg_mode_round_masks(simm);
        if sp_mask == 0 && dp_mask == 0 {
            if denorm_shift.is_none() {
                *self.ignored.entry(name.to_string()).or_default() += 1;
            }
            return Ok(());
        }
        if name == "s_setreg_imm32_b32" {
            let imm = d.literal.ok_or("literal")?;
            let sp = hwreg_imm_field(imm, off, 0, sp_mask);
            let dp = hwreg_imm_field(imm, off, 2, dp_mask);
            if sp != 0 {
                return Err("non-default f32 round mode");
            }
            if dp_mask != 0 && dp != 0 && self.has_f64_round_op {
                return Err("non-default f64 round mode");
            }
            if dp_mask != 0 && self.dynamic_f16_rm {
                if dp_mask == 3 {
                    self.line(&format!("ucl_fp16_rm = {dp}u;"));
                } else {
                    let keep = (!dp_mask) & 3;
                    self.line(&format!("ucl_fp16_rm = (ucl_fp16_rm & {keep}u) | {dp}u;"));
                }
            } else if denorm_shift.is_none() {
                *self.ignored.entry(name.to_string()).or_default() += 1;
            }
            return Ok(());
        }
        if sp_mask != 0 {
            return Err("dynamic f32 round mode");
        }
        if self.has_f64_round_op {
            return Err("dynamic f64 round mode");
        }
        if self.dynamic_f16_rm {
            let sd = Self::field(d, "SDST");
            let src = self.code32(sd, None, false).ok_or("register")?;
            let stmt = match dp_mask {
                3 => {
                    let sh = 2 - off;
                    let expr = if sh == 0 { format!("({src} & 3u)") } else { format!("(({src} >> {sh}u) & 3u)") };
                    format!("ucl_fp16_rm = {expr};")
                }
                1 => {
                    let sh = 2 - off;
                    let bit = if sh == 0 { format!("({src} & 1u)") } else { format!("(({src} >> {sh}u) & 1u)") };
                    format!("ucl_fp16_rm = (ucl_fp16_rm & 2u) | {bit};")
                }
                _ => format!("ucl_fp16_rm = (ucl_fp16_rm & 1u) | (({src} & 1u) << 1);"),
            };
            self.line(&stmt);
        } else if denorm_shift.is_none() {
            *self.ignored.entry(name.to_string()).or_default() += 1;
        }
        Ok(())
    }

    pub(super) fn salu(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if matches!(name, "s_setreg_imm32_b32" | "s_setreg_b32") {
            return self.setreg(d, name);
        }
        if matches!(name, "s_movrels_b32" | "s_movrels_b64" | "s_movreld_b32" | "s_movreld_b64" | "s_movrelsd_2_b32") {
            return self.smovrel(d, name);
        }
        let (outs, ins) = Self::ops(d);
        let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let simm = || rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) as u16;
        let base = name.trim_end_matches("_b32").trim_end_matches("_b64");
        // SOPK: SDST is also the first source
        if d.enc.name == "ENC_SOPK" {
            let k_s = simm() as i16 as i32 as u32;
            let k_u = simm() as u32;
            let sd = Self::field(d, "SDST");
            let cur = self.code32(sd, None, false).ok_or("register")?;
            let dst = Dst::S(sd);
            match name {
                "s_movk_i32" => self.write32(&dst, &hex(k_s)),
                "s_cmovk_i32" => self.write32(&dst, &format!("select(scc != 0u, {}, {cur})", hex(k_s))),
                "s_addk_i32" => {
                    let t = self.t();
                    self.line(&format!("uint {t} = {cur} + {};", hex(k_s)));
                    self.line(&format!("scc = ((({cur} ^ {t}) & ({} ^ {t})) >> 31);", hex(k_s)));
                    self.write32(&dst, &t);
                }
                "s_mulk_i32" => self.write32(&dst, &format!("(uint)((int){cur} * {})", k_s as i32)),
                _ if name.starts_with("s_cmpk_") => {
                    let (op, signed) = cmp_op(&name[7..]).ok_or("comparison")?;
                    let (a, b) = if signed { (format!("(int){cur}"), format!("{}", k_s as i32)) } else { (cur.clone(), format!("{k_u}u")) };
                    self.line(&format!("scc = (uint)({a} {op} {b});"));
                }
                _ => return Err("SOPK"),
            }
            return Ok(());
        }
        if d.enc.name == "ENC_SOPC" {
            if matches!(name, "s_bitcmp0_b64" | "s_bitcmp1_b64") {
                let (a0, a1) = self.read64(d, ins[0], false).ok_or("op")?;
                let b = self.read(d, ins[1], false).ok_or("op")?;
                let bit = format!("((select(({b} & 32u) == 0u, {a0}, {a1}) >> ({b} & 31u)) & 1u)");
                if name == "s_bitcmp0_b64" {
                    self.line(&format!("scc = (uint)({bit} == 0u);"));
                } else {
                    self.line(&format!("scc = {bit};"));
                }
                return Ok(());
            }
            let a64 = name.ends_with("_u64");
            if a64 {
                let (a, b) = (self.read64(d, ins[0], false).ok_or("op")?, self.read64(d, ins[1], false).ok_or("op")?);
                let op = match name {
                    "s_cmp_eq_u64" => "==",
                    "s_cmp_lg_u64" => "!=",
                    _ => return Err("SOPC"),
                };
                let j = if op == "==" { "&&" } else { "||" };
                self.line(&format!("scc = (uint)({} {op} {} {j} {} {op} {});", a.0, b.0, a.1, b.1));
                return Ok(());
            }
            let (a, b) = (self.read(d, ins[0], false).ok_or("op")?, self.read(d, ins[1], false).ok_or("op")?);
            if let Some(rest) = name.strip_prefix("s_cmp_") {
                let (op, signed) = cmp_op(rest).ok_or("comparison")?;
                let (a, b) = if signed { (format!("(int){a}"), format!("(int){b}")) } else { (a, b) };
                self.line(&format!("scc = (uint)({a} {op} {b});"));
                return Ok(());
            }
            match name {
                "s_bitcmp0_b32" => self.line(&format!("scc = (uint)((({a} >> ({b} & 31u)) & 1u) == 0u);")),
                "s_bitcmp1_b32" => self.line(&format!("scc = (({a} >> ({b} & 31u)) & 1u);")),
                _ => return Err("SOPC"),
            }
            return Ok(());
        }
        // SOP1 / SOP2
        let saveexec = name.contains("saveexec") || name.contains("wrexec");
        if saveexec {
            let op = |a: &str, e: &str| -> Option<String> {
                Some(match base.split('_').nth(1)? {
                    "and" => format!("{a} & {e}"),
                    "or" => format!("{a} | {e}"),
                    "xor" => format!("{a} ^ {e}"),
                    "andn2" => format!("{a} & ~{e}"),
                    "orn2" => format!("{a} | ~{e}"),
                    "nand" => format!("~({a} & {e})"),
                    "nor" => format!("~({a} | {e})"),
                    "xnor" => format!("~({a} ^ {e})"),
                    "andn1" => format!("~{a} & {e}"),
                    "orn1" => format!("~{a} | {e}"),
                    _ => return None,
                })
            };
            if !self.opt.wave64 || name.ends_with("_b32") {
                let s0 = self.read(d, ins[0], false).ok_or("op")?;
                let el = self.sreg(126);
                let nl = op(&s0, &el).ok_or("saveexec")?;
                let (t0, o0) = (self.t(), self.t());
                self.line(&format!("uint {o0} = {el};"));
                self.line(&format!("uint {t0} = {nl};"));
                self.line(&format!("{el} = {t0};"));
                self.line(&format!("scc = (uint)({t0} != 0u);"));
                let v = if name.contains("wrexec") { t0 } else { o0 };
                self.write32(&dst, &v);
            } else {
                let s0 = self.read64(d, ins[0], false).ok_or("op")?;
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let (nl, nh) = (op(&s0.0, &el).ok_or("saveexec")?, op(&s0.1, &eh).ok_or("saveexec")?);
                let (t0, t1, o0, o1) = (self.t(), self.t(), self.t(), self.t());
                self.line(&format!("uint {o0} = {el}; uint {o1} = {eh};"));
                self.line(&format!("uint {t0} = {nl}; uint {t1} = {nh};"));
                self.line(&format!("{el} = {t0}; {eh} = {t1};"));
                self.line(&format!("scc = (uint)(({t0} | {t1}) != 0u);"));
                let (a, b) = if name.contains("wrexec") { (t0, t1) } else { (o0, o1) };
                self.write64(&dst, &a, &b);
            }
            return Ok(());
        }
        if name == "s_swappc_b64" || name == "s_setpc_b64" {
            // s_swappc_b64 s[n:n+1], s[n:n+1] at the start of a VS: call of the fetch shader
            // the console driver builds from the input layout; here the attributes are
            // already in their VGPRs (kernel mode) – other indirect jumps are not supported
            let (sd, s0) = (Self::field(d, "SDST"), Self::field(d, "SSRC0"));
            if name == "s_swappc_b64" && sd == s0 {
                self.line("/* fetch shader call – the input attributes are already in VGPRs */");
                *self.ignored.entry("s_swappc_b64 (fetch shader)".into()).or_default() += 1;
                return Ok(());
            }
            return Err("indirect branch");
        }
        if name == "s_getpc_b64" {
            // the code region is addressed from 0 in this model – with constant data after the
            // program and several memory windows, above them all (`rodata_loader`)
            let pc = d.pc + d.len as u64;
            let hi = if self.opt.rodata.is_empty() || self.opt.mem_windows <= 1 { "0u".to_string() } else { hex(super::super::CODE_ADDRESS_HI) };
            self.write64(&dst, &hex(pc as u32), &hi);
            return Ok(());
        }
        if matches!(name, "s_bitset0_b64" | "s_bitset1_b64") {
            let i = self.read(d, ins[0], false).ok_or("op")?;
            let (lo, hi) = match &dst {
                Dst::S(n) => (self.sreg(*n), self.sreg(*n + 1)),
                _ => ("0u".into(), "0u".into()),
            };
            let mask = format!("(1u << ({i} & 31u))");
            let (nl, nh) = if name == "s_bitset1_b64" {
                (format!("{lo} | select(({i} & 32u) == 0u, {mask}, 0u)"), format!("{hi} | select(({i} & 32u) != 0u, {mask}, 0u)"))
            } else {
                (format!("{lo} & ~select(({i} & 32u) == 0u, {mask}, 0u)"), format!("{hi} & ~select(({i} & 32u) != 0u, {mask}, 0u)"))
            };
            self.write64(&dst, &nl, &nh);
            return Ok(());
        }
        if wide {
            return self.salu64(d, name, &dst, &ins);
        }
        let a = match ins.first() {
            Some(o) => self.read(d, o, false).ok_or("op")?,
            None => String::new(),
        };
        let b = match ins.get(1) {
            Some(o) => self.read(d, o, false).ok_or("op")?,
            None => String::new(),
        };
        let t = self.t();
        // (result expression, SCC expression over the result `t` or None)
        let (res, scc): (String, Option<String>) = match name {
            "s_mov_b32" => (a.clone(), None),
            "s_cmov_b32" => {
                let cur = match &dst {
                    Dst::S(n) => self.sreg(*n),
                    _ => "0u".into(),
                };
                (format!("select(scc != 0u, {a}, {cur})"), None)
            }
            "s_not_b32" => (format!("~{a}"), Some(format!("{t} != 0u"))),
            "s_brev_b32" => (format!("reversebits({a})"), None),
            "s_bcnt0_i32_b32" => (format!("32u - countbits({a})"), Some(format!("{t} != 0u"))),
            "s_bcnt1_i32_b32" => (format!("countbits({a})"), Some(format!("{t} != 0u"))),
            "s_ff0_i32_b32" => (format!("firstbitlow(~{a})"), None),
            "s_ff1_i32_b32" => (format!("firstbitlow({a})"), None),
            "s_flbit_i32_b32" => (format!("(({a}) == 0u ? 0xFFFFFFFFu : 31u - firstbithigh({a}))"), None),
            "s_flbit_i32" => (format!("ffbh_i({a})"), None),
            "s_abs_i32" => (format!("(uint)abs((int){a})"), Some(format!("{t} != 0u"))),
            "s_sext_i32_i8" => (format!("(uint)(((int)({a} << 24)) >> 24)"), None),
            "s_sext_i32_i16" => (format!("(uint)(((int)({a} << 16)) >> 16)"), None),
            "s_and_b32" => (format!("{a} & {b}"), Some(format!("{t} != 0u"))),
            "s_or_b32" => (format!("{a} | {b}"), Some(format!("{t} != 0u"))),
            "s_xor_b32" => (format!("{a} ^ {b}"), Some(format!("{t} != 0u"))),
            "s_andn2_b32" => (format!("{a} & ~{b}"), Some(format!("{t} != 0u"))),
            "s_orn2_b32" => (format!("{a} | ~{b}"), Some(format!("{t} != 0u"))),
            "s_nand_b32" => (format!("~({a} & {b})"), Some(format!("{t} != 0u"))),
            "s_nor_b32" => (format!("~({a} | {b})"), Some(format!("{t} != 0u"))),
            "s_xnor_b32" => (format!("~({a} ^ {b})"), Some(format!("{t} != 0u"))),
            "s_add_u32" => (format!("{a} + {b}"), Some(format!("{t} < {a}"))),
            "s_sub_u32" => (format!("{a} - {b}"), Some(format!("{b} > {a}"))),
            "s_addc_u32" => (format!("{a} + {b} + scc"), Some(format!("((uint64_t){a} + (uint64_t){b} + (uint64_t)scc) > 0xFFFFFFFFull"))),
            "s_subb_u32" => (format!("{a} - {b} - scc"), Some(format!("((uint64_t){b} + (uint64_t)scc) > (uint64_t){a}"))),
            "s_add_i32" => (format!("{a} + {b}"), Some(format!("((({a} ^ {t}) & ({b} ^ {t})) >> 31) != 0u"))),
            "s_sub_i32" => (format!("{a} - {b}"), Some(format!("((({a} ^ {b}) & ({a} ^ {t})) >> 31) != 0u"))),
            "s_mul_i32" => (format!("(uint)((int){a} * (int){b})"), None),
            "s_mul_hi_u32" => (format!("mul_hi_u32({a}, {b})"), None),
            "s_mul_hi_i32" => (format!("(uint)(((int64_t)(int){a} * (int64_t)(int){b}) >> 32)"), None),
            "s_lshl_b32" => (format!("{a} << ({b} & 31u)"), Some(format!("{t} != 0u"))),
            "s_lshr_b32" => (format!("{a} >> ({b} & 31u)"), Some(format!("{t} != 0u"))),
            "s_ashr_i32" => (format!("(uint)((int){a} >> ({b} & 31u))"), Some(format!("{t} != 0u"))),
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let k = &name[6..7];
                (format!("({a} << {k}u) + {b}"), Some(format!("((((uint64_t){a}) << {k}) + (uint64_t){b}) > 0xFFFFFFFFull")))
            }
            "s_bfm_b32" => (format!("((({a} & 31u) == 0u ? 0u : (0xFFFFFFFFu >> (32u - ({a} & 31u))))) << ({b} & 31u)"), None),
            "s_bfe_u32" => (format!("sbfe_u({a}, {b})"), Some(format!("{t} != 0u"))),
            "s_bfe_i32" => (format!("(uint)sbfe_i({a}, {b})"), Some(format!("{t} != 0u"))),
            "s_min_u32" => (format!("min({a}, {b})"), Some(format!("{a} < {b}"))),
            "s_max_u32" => (format!("max({a}, {b})"), Some(format!("{a} > {b}"))),
            "s_min_i32" => (format!("(uint)min((int){a}, (int){b})"), Some(format!("(int){a} < (int){b}"))),
            "s_max_i32" => (format!("(uint)max((int){a}, (int){b})"), Some(format!("(int){a} > (int){b}"))),
            "s_cselect_b32" => (format!("select(scc != 0u, {a}, {b})"), None),
            "s_wqm_b32" => (format!("wqm({a})"), Some(format!("{t} != 0u"))),
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let cur = match &dst {
                    Dst::S(n) => self.sreg(*n),
                    _ => "0u".into(),
                };
                if name == "s_bitset1_b32" {
                    (format!("{cur} | (1u << ({a} & 31u))"), None)
                } else {
                    (format!("{cur} & ~(1u << ({a} & 31u))"), None)
                }
            }
            "s_absdiff_i32" => (format!("(uint)abs((int){a} - (int){b})"), Some(format!("{t} != 0u"))),
            "s_pack_ll_b32_b16" => (format!("({a} & 0xFFFFu) | ({b} << 16)"), None),
            "s_pack_lh_b32_b16" => (format!("({a} & 0xFFFFu) | ({b} & 0xFFFF0000u)"), None),
            "s_pack_hh_b32_b16" => (format!("({a} >> 16) | ({b} & 0xFFFF0000u)"), None),
            _ => return Err("SALU"),
        };
        self.line(&format!("uint {t} = {res};"));
        // "is a lane left" of a lane mask (an AND with EXEC or VCC) in a pixel shader: over the
        // live lanes (`mask_live`)
        let lanes_left = matches!(name, "s_and_b32" | "s_andn2_b32")
            && matches!(self.opt.mode, Mode::Pixel(_))
            && d.enc.name == "ENC_SOP2"
            && ["SSRC0", "SSRC1", "SDST"].iter().any(|f| matches!(Self::field(d, f), 106 | 126));
        if lanes_left {
            self.line(&format!("scc = (uint)(mask_live({t}) != 0u);"));
        } else if let Some(c) = scc {
            self.line(&format!("scc = (uint)({c});"));
        }
        self.write32(&dst, &t);
        Ok(())
    }

    /// Scalar relative moves: uniform M0 selects an SGPR from the encoded base. HLSL has
    /// no dynamically indexed scalar locals, so use the same bounded switch representation
    /// as v_movrel. Reads are captured before writes to preserve overlapping moves.
    fn smovrel(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let dst = Self::field(d, "SDST");
        let src = Self::field(d, "SSRC0");
        if dst > 123 || src > 123 {
            return Err("scalar movrel register");
        }
        let m0 = self.sreg(124);
        let (rd, wr, wide) = match name {
            "s_movrels_b32" => (Some(m0.clone()), None, false),
            "s_movrels_b64" => (Some(m0.clone()), None, true),
            "s_movreld_b32" => (None, Some(m0.clone()), false),
            "s_movreld_b64" => (None, Some(m0.clone()), true),
            "s_movrelsd_2_b32" => (Some(format!("({m0} & 0x3FFu)")), Some(format!("(({m0} >> 16) & 0x3FFu)")), false),
            _ => return Err("scalar movrel"),
        };
        let words = if wide { 2 } else { 1 };
        let mut vals = Vec::new();
        for word in 0..words {
            let t = self.t();
            if let Some(idx) = &rd {
                let mut cases = String::new();
                for k in 0..=123u64.saturating_sub(src + word) {
                    cases.push_str(&format!(" case {k}u: {t} = {}; break;", self.sreg(src + word + k)));
                }
                self.line(&format!("uint {t} = 0u; switch ({idx}) {{{cases} default: break; }}"));
            } else {
                let v = self.sreg(src + word);
                self.line(&format!("uint {t} = {v};"));
            }
            vals.push(t);
        }
        if let Some(idx) = &wr {
            let mut cases = String::new();
            for k in 0..=123u64.saturating_sub(dst + words - 1) {
                let writes = (0..words).map(|w| format!("{} = {};", self.sreg(dst + k + w), vals[w as usize])).collect::<Vec<_>>().join(" ");
                cases.push_str(&format!(" case {k}u: {writes} break;"));
            }
            self.line(&format!("switch ({idx}) {{{cases} default: break; }}"));
        } else {
            for word in 0..words {
                let d = self.sreg(dst + word);
                self.line(&format!("{d} = {};", vals[word as usize]));
            }
        }
        Ok(())
    }

    fn salu64(&mut self, d: &Decoded, name: &str, dst: &Dst, ins: &[&Operand]) -> Result<(), &'static str> {
        let a = match ins.first() {
            Some(o) => Some(self.read64(d, o, false).ok_or("op")?),
            None => None,
        };
        let b = match ins.get(1) {
            Some(o) => {
                // shift amounts / bfe controls are 32-bit
                if o.size == 32 {
                    let v = self.read(d, o, false).ok_or("op")?;
                    Some((v, "0u".into()))
                } else {
                    Some(self.read64(d, o, false).ok_or("op")?)
                }
            }
            None => None,
        };
        let (al, ah) = a.clone().unwrap_or_default();
        let (bl, bh) = b.clone().unwrap_or_default();
        let (t0, t1) = (self.t(), self.t());
        let nz = format!("({t0} | {t1}) != 0u");
        let bitwise = |op: &str| -> Option<(String, String)> {
            Some(match op {
                "and" => (format!("{al} & {bl}"), format!("{ah} & {bh}")),
                "or" => (format!("{al} | {bl}"), format!("{ah} | {bh}")),
                "xor" => (format!("{al} ^ {bl}"), format!("{ah} ^ {bh}")),
                "andn2" => (format!("{al} & ~{bl}"), format!("{ah} & ~{bh}")),
                "orn2" => (format!("{al} | ~{bl}"), format!("{ah} | ~{bh}")),
                "nand" => (format!("~({al} & {bl})"), format!("~({ah} & {bh})")),
                "nor" => (format!("~({al} | {bl})"), format!("~({ah} | {bh})")),
                "xnor" => (format!("~({al} ^ {bl})"), format!("~({ah} ^ {bh})")),
                _ => return None,
            })
        };
        let (lo, hi, scc): (String, String, Option<String>) = match name {
            "s_mov_b64" => (al.clone(), ah.clone(), None),
            "s_cmov_b64" => {
                let cur = match dst {
                    Dst::S(n) => (self.sreg(*n), self.sreg(*n + 1)),
                    _ => ("0u".into(), "0u".into()),
                };
                (format!("select(scc != 0u, {al}, {})", cur.0), format!("select(scc != 0u, {ah}, {})", cur.1), None)
            }
            "s_not_b64" => (format!("~{al}"), format!("~{ah}"), Some(nz.clone())),
            "s_cselect_b64" => (format!("select(scc != 0u, {al}, {bl})"), format!("select(scc != 0u, {ah}, {bh})"), None),
            "s_wqm_b64" => (format!("wqm({al})"), format!("wqm({ah})"), Some(nz.clone())),
            "s_brev_b64" => (format!("reversebits({ah})"), format!("reversebits({al})"), None),
            "s_bcnt1_i32_b64" => (format!("countbits({al}) + countbits({ah})"), "0u".into(), Some(format!("{t0} != 0u"))),
            "s_bcnt0_i32_b64" => (format!("64u - countbits({al}) - countbits({ah})"), "0u".into(), Some(format!("{t0} != 0u"))),
            "s_ff1_i32_b64" => {
                (format!("select({al} != 0u, firstbitlow({al}), select({ah} != 0u, 32u + firstbitlow({ah}), 0xFFFFFFFFu))"), "0u".into(), None)
            }
            "s_ff0_i32_b64" => {
                (format!("select(~{al} != 0u, firstbitlow(~{al}), select(~{ah} != 0u, 32u + firstbitlow(~{ah}), 0xFFFFFFFFu))"), "0u".into(), None)
            }
            "s_flbit_i32_b64" => (
                format!("select({ah} != 0u, 31u - firstbithigh({ah}), select({al} != 0u, 63u - firstbithigh({al}), 0xFFFFFFFFu))"),
                "0u".into(),
                None,
            ),
            "s_flbit_i32_i64" => {
                // signed: invert both halves when the i64 sign is set, then count from bit 63
                let (nl, nh) = (self.t(), self.t());
                self.line(&format!("uint {nl} = select((int){ah} < 0, ~{al}, {al}); uint {nh} = select((int){ah} < 0, ~{ah}, {ah});"));
                (
                    format!("select({nh} != 0u, 31u - firstbithigh({nh}), select({nl} != 0u, 63u - firstbithigh({nl}), 0xFFFFFFFFu))"),
                    "0u".into(),
                    None,
                )
            }
            "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                let v = format!("(((uint64_t){ah} << 32) | (uint64_t){al})");
                let e = match name {
                    "s_lshl_b64" => format!("({v} << ({bl} & 63u))"),
                    "s_lshr_b64" => format!("({v} >> ({bl} & 63u))"),
                    _ => format!("(uint64_t)((int64_t){v} >> ({bl} & 63u))"),
                };
                let w = self.t();
                self.line(&format!("uint64_t {w} = {e};"));
                (format!("(uint){w}"), format!("(uint)({w} >> 32)"), Some(nz.clone()))
            }
            "s_bfm_b64" => {
                let w = self.t();
                self.line(&format!(
                    "uint64_t {w} = ((({al} & 63u) == 0u) ? 0ull : (0xFFFFFFFFFFFFFFFFull >> (64u - ({al} & 63u)))) << ({bl} & 63u);"
                ));
                (format!("(uint){w}"), format!("(uint)({w} >> 32)"), None)
            }
            "s_bfe_u64" | "s_bfe_i64" => {
                let v = format!("(((uint64_t){ah} << 32) | (uint64_t){al})");
                let w = self.t();
                let o = self.t();
                let x = self.t();
                let r = self.t();
                if name == "s_bfe_u64" {
                    self.line(&format!("uint {w} = ({bl} >> 16) & 0x7Fu; uint {o} = {bl} & 63u; uint64_t {x} = {v} >> {o};"));
                    self.line(&format!(
                        "uint64_t {r} = ({w} == 0u) ? 0ull : (({w} >= 64u) ? {x} : ({x} & (0xFFFFFFFFFFFFFFFFull >> (64u - {w}))));"
                    ));
                } else {
                    self.line(&format!("uint {w} = ({bl} >> 16) & 0x7Fu; uint {o} = {bl} & 63u; int64_t {x} = ((int64_t){v}) >> {o};"));
                    self.line(&format!(
                        "uint64_t {r} = ({w} == 0u) ? 0ull : (({w} >= 64u) ? (uint64_t){x} : (uint64_t)(((int64_t)({x} << ((64u - {w}) & 63u))) >> ((64u - {w}) & 63u)));"
                    ));
                }
                (format!("(uint){r}"), format!("(uint)({r} >> 32)"), Some(nz.clone()))
            }
            _ => {
                let op = name.trim_start_matches("s_").trim_end_matches("_b64");
                match bitwise(op) {
                    Some((l, h)) => (l, h, Some(nz.clone())),
                    None => return Err("SALU64"),
                }
            }
        };
        self.line(&format!("uint {t0} = {lo}; uint {t1} = {hi};"));
        if let Some(c) = scc {
            self.line(&format!("scc = (uint)({c});"));
        }
        if matches!(name, "s_bcnt0_i32_b64" | "s_bcnt1_i32_b64" | "s_ff0_i32_b64" | "s_ff1_i32_b64" | "s_flbit_i32_b64" | "s_flbit_i32_i64") {
            self.write32(dst, &t0);
        } else {
            self.write64(dst, &t0, &t1);
        }
        Ok(())
    }
}

/// `lt` → ("<", signed) for s_cmp_* / s_cmpk_* suffixes like "eq_i32".
fn cmp_op(rest: &str) -> Option<(&'static str, bool)> {
    let (op, ty) = rest.rsplit_once('_')?;
    let signed = ty == "i32";
    Some((
        match op {
            "eq" => "==",
            "lg" => "!=",
            "gt" => ">",
            "ge" => ">=",
            "lt" => "<",
            "le" => "<=",
            _ => return None,
        },
        signed,
    ))
}

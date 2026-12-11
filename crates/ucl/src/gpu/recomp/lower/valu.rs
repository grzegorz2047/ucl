//! Vector ALU lowering (`v_*` integer, compare, and DPP-dispatched instructions).

use super::*;

impl<I: Ir> Lower<'_, I> {
    pub(super) fn valu(&mut self, b: usize, d: &Decoded) -> R<()> {
        if d.inst.name == "V_NOP" {
            return Ok(());
        }
        if matches!(d.variant, Variant::Dpp16 | Variant::Dpp8) {
            if d.inst.name.starts_with("V_CMP") {
                return Err(format!("{}: DPP compare", d.inst.name));
            }
            if !Self::NATIVE_VALU.contains(&d.inst.name) {
                return Err(format!("unsupported {}", d.inst.name));
            }
            self.dpp(b, d)?;
        }
        let r = self.valu_op(b, d);
        (self.dpp_src, self.dpp_en) = (None, None);
        r
    }

    const NATIVE_VALU: &'static [&'static str] = &[
        "V_MOV_B32", "V_CNDMASK_B32",
        "V_ADD_NC_U32", "V_ADD_U32", "V_SUB_NC_U32", "V_SUB_U32", "V_SUBREV_NC_U32", "V_SUBREV_U32", "V_AND_B32", "V_OR_B32", "V_XOR_B32",
        "V_MUL_LO_U32", "V_LSHL_ADD_U32", "V_ADD_LSHL_U32", "V_LSHL_OR_B32", "V_AND_OR_B32", "V_OR3_B32", "V_XOR3_B32", "V_ADD3_U32",
        "V_LSHLREV_B32", "V_LSHRREV_B32", "V_ASHRREV_I32",
    ];

    fn valu_op(&mut self, b: usize, d: &Decoded) -> R<()> {
        let name = d.inst.name;
        if d.variant == Variant::Sdwa {
            return Err(format!("unsupported {name}: SDWA"));
        }
        if self.wave_valu(b, d)? {
            return Ok(());
        }
        let fv = |f: &str| rdna2::field_value(d.enc, &d.words, f);
        let vop3 = d.enc.name.starts_with("ENC_VOP3") || d.enc.name.starts_with("VOP3");
        if vop3 && ["ABS", "NEG", "CLAMP", "OMOD", "OP_SEL"].iter().any(|f| fv(f).unwrap_or(0) != 0) {
            return Err(format!("unsupported {name}: VOP3 modifiers"));
        }
        // sources: VOP1 / VOP2 / VOPC put src1 in VSRC1 (a VGPR); VOP3 in SRC1
        let s0 = fv("SRC0").unwrap_or(0);
        let s1 = if vop3 { fv("SRC1").unwrap_or(0) } else { fv("VSRC1").map(|v| v + 256).unwrap_or(0) };
        let vdst = fv("VDST").unwrap_or(0);
        if let Some(rest) = name.strip_prefix("V_CMP") {
            let (x, cond) = match rest.strip_prefix("X_") {
                Some(c) => (true, c),
                None => (false, rest.trim_start_matches('_')),
            };
            let (pred, ty) = cond.split_once('_').ok_or_else(|| format!("unsupported {name}"))?;
            let signed = match ty {
                "U32" => false,
                "I32" => true,
                _ => return Err(format!("unsupported {name}")),
            };
            let (a, c) = (self.src(b, d, s0)?, self.src(b, d, s1)?);
            let c = match pred {
                "EQ" => self.ir.icmp(Cmp::Eq, a, c),
                "NE" => self.ir.icmp(Cmp::Ne, a, c),
                "GT" => self.ir.icmp(if signed { Cmp::Sgt } else { Cmp::Ugt }, a, c),
                "GE" => self.ir.icmp(if signed { Cmp::Sge } else { Cmp::Uge }, a, c),
                "LT" => self.ir.icmp(if signed { Cmp::Slt } else { Cmp::Ult }, a, c),
                "LE" => self.ir.icmp(if signed { Cmp::Sle } else { Cmp::Ule }, a, c),
                "F" => self.ir.boolean(false),
                "T" => self.ir.boolean(true),
                _ => return Err(format!("unsupported {name}")),
            };
            // the lane's result, 0 in inactive lanes
            let e = self.read_bit(b, EXEC)?;
            let bit = self.ir.bin(Bin::And, c, e);
            let dst = if x { EXEC } else if vop3 { vdst as u8 } else { VCC };
            self.write_bit(b, dst, bit);
            return Ok(());
        }
        let v = match name {
            "V_MOV_B32" => self.src(b, d, s0)?,
            "V_CNDMASK_B32" => {
                let sel = if vop3 { fv("SRC2").unwrap_or(0) } else { VCC as u64 };
                let m = self.src_bit(b, d, sel)?;
                let (a, c) = (self.src(b, d, s0)?, self.src(b, d, s1)?);
                self.ir.select(m, c, a)
            }
            _ => {
                // the opcode first: an unsupported VOP1 has no SRC1, which would read as s0
                const TWO_SOURCE: &[&str] = &[
                    "V_ADD_NC_U32", "V_ADD_U32", "V_SUB_NC_U32", "V_SUB_U32", "V_SUBREV_NC_U32", "V_SUBREV_U32", "V_AND_B32", "V_OR_B32", "V_XOR_B32",
                    "V_MUL_LO_U32", "V_LSHL_ADD_U32", "V_ADD_LSHL_U32", "V_LSHL_OR_B32", "V_AND_OR_B32", "V_OR3_B32", "V_XOR3_B32", "V_ADD3_U32",
                    "V_LSHLREV_B32", "V_LSHRREV_B32", "V_ASHRREV_I32", "V_MIN_U32", "V_MAX_U32", "V_MIN_I32", "V_MAX_I32",
                ];
                if !TWO_SOURCE.contains(&name) {
                    return Err(format!("unsupported {name}"));
                }
                let (a, c) = (self.src(b, d, s0)?, self.src(b, d, s1)?);
                let c31 = self.ir.int(31);
                match name {
                    "V_ADD_NC_U32" | "V_ADD_U32" => self.ir.bin(Bin::Add, a, c),
                    "V_SUB_NC_U32" | "V_SUB_U32" => self.ir.bin(Bin::Sub, a, c),
                    "V_SUBREV_NC_U32" | "V_SUBREV_U32" => self.ir.bin(Bin::Sub, c, a),
                    "V_AND_B32" => self.ir.bin(Bin::And, a, c),
                    "V_OR_B32" => self.ir.bin(Bin::Or, a, c),
                    "V_XOR_B32" => self.ir.bin(Bin::Xor, a, c),
                    "V_MUL_LO_U32" => self.ir.bin(Bin::Mul, a, c),
                    // three-source integer ops (VOP3): shifts take the low 5 bits of their amount
                    "V_LSHL_ADD_U32" | "V_ADD_LSHL_U32" | "V_LSHL_OR_B32" | "V_AND_OR_B32" | "V_OR3_B32" | "V_XOR3_B32" | "V_ADD3_U32" => {
                        let e = self.src(b, d, fv("SRC2").unwrap_or(0))?;
                        match name {
                            "V_LSHL_ADD_U32" | "V_LSHL_OR_B32" => {
                                let sh = self.ir.bin(Bin::And, c, c31);
                                let x = self.ir.bin(Bin::Shl, a, sh);
                                self.ir.bin(if name == "V_LSHL_ADD_U32" { Bin::Add } else { Bin::Or }, x, e)
                            }
                            "V_ADD_LSHL_U32" => {
                                let x = self.ir.bin(Bin::Add, a, c);
                                let sh = self.ir.bin(Bin::And, e, c31);
                                self.ir.bin(Bin::Shl, x, sh)
                            }
                            "V_AND_OR_B32" => {
                                let x = self.ir.bin(Bin::And, a, c);
                                self.ir.bin(Bin::Or, x, e)
                            }
                            _ => {
                                let op = match name {
                                    "V_OR3_B32" => Bin::Or,
                                    "V_XOR3_B32" => Bin::Xor,
                                    _ => Bin::Add,
                                };
                                let x = self.ir.bin(op, a, c);
                                self.ir.bin(op, x, e)
                            }
                        }
                    }
                    "V_LSHLREV_B32" | "V_LSHRREV_B32" | "V_ASHRREV_I32" => {
                        let sh = self.ir.bin(Bin::And, a, c31);
                        let op = match name {
                            "V_LSHLREV_B32" => Bin::Shl,
                            "V_LSHRREV_B32" => Bin::LShr,
                            _ => Bin::AShr,
                        };
                        self.ir.bin(op, c, sh)
                    }
                    "V_MIN_U32" | "V_MAX_U32" | "V_MIN_I32" | "V_MAX_I32" => {
                        let pred = match name {
                            "V_MIN_U32" => Cmp::Ult,
                            "V_MAX_U32" => Cmp::Ugt,
                            "V_MIN_I32" => Cmp::Slt,
                            _ => Cmp::Sgt,
                        };
                        let cond = self.ir.icmp(pred, a, c);
                        self.ir.select(cond, a, c)
                    }
                    n => return Err(format!("unsupported {n}")),
                }
            }
        };
        self.write_v(b, d, vdst as u16, v)
    }
}

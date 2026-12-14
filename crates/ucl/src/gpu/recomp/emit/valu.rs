//! Vector ALU instruction emission (`v_*`, packed f16, DPP16, quad ops, `v_cmp*`).

use super::*;

#[derive(Default, Clone, Copy)]
pub(super) struct Mods {
    pub(super) abs: [bool; 3],
    pub(super) neg: [bool; 3],
    pub(super) omod: u64,
    pub(super) clamp: bool,
    pub(super) opsel: u64,
}

/// A float VOPC compare of `a` and `b`, f32 or f64, with NaN tested explicitly. `isnan` names
/// the NaN test for the type. The ordered compares lt, eq, le, gt, ge, lg and o are false and
/// the unordered ones, n… and u, are true when either operand is NaN.
/// The plain HLSL compare is not enough. After `!(a >= b)` in a shader, the AMD driver gave a
/// later `a < b` of the same operands that unordered result, which is true for a NaN. The
/// DXIL holds a correct `fcmp olt`, with or without -Gis. Seen with driver 32.0.32029.2010 on
/// an RX 7900 XTX and on an RDNA2 iGPU.
/// `and` and `or` replace `&&` and `||`, so the compare has no branches and DXC computes the
/// NaN tests of operands that several compares share only once.
fn float_compare(op: &str, a: &str, b: &str, isnan: &str) -> Option<String> {
    let rel = |r: &str| {
        Some(match r {
            "lt" => format!("{a} < {b}"),
            "eq" => format!("{a} == {b}"),
            "le" => format!("{a} <= {b}"),
            "gt" => format!("{a} > {b}"),
            "ge" => format!("{a} >= {b}"),
            "lg" => format!("or({a} < {b}, {a} > {b})"),
            _ => return None,
        })
    };
    let nan = format!("or({isnan}({a}), {isnan}({b}))");
    Some(match op {
        "f" => "false".to_string(),
        "t" | "tru" => "true".to_string(),
        "o" => format!("!{nan}"),
        "u" => nan,
        _ => match op.strip_prefix('n').and_then(rel) {
            Some(r) => format!("or({nan}, !({r}))"),
            None => format!("and(!{nan}, {})", rel(op)?),
        },
    })
}

/// A pixel shader's mask (#134): the quad's four bits (bit p: member p's
/// `act` and `cond`) for `ballot_px_quad`, every lane evaluating each member's condition with
/// that member's vector registers read through quad reads. `ballot_px` quad-reads the compare's
/// result instead, and AMD's RDNA2 compiler crashed in `CreateGraphicsPipelineState` on quad
/// reads of a value computed from a `WaveReadLaneAt` in a loop – the shape that gives every
/// `v_cmp` of a waterfall loop over `v_readfirstlane` (WarmMilkCodes on an RX 6600 XT, driver
/// 32.0.21045.29003: the loop's `ballot_px` replaced by `ballot` builds; `rla`'s quad reads of
/// the loop's vector operand did not crash it), and AMD's RDNA3 compiler on a `WaveReadLaneAt`
/// whose lane came from such a mask, with no loop (`s_ff1` of it → `v_readlane`; srcamarda on
/// an RX 7800 XT). The same bits as `ballot_px` as long as the
/// other terms are the same in every lane of a quad, which is all this accepts: scalar
/// registers, constants, pure functions and `lane_id` (rewritten per member). Anything else (a
/// temporary, a lane read, a derivative) gives `None`, and the mask keeps `ballot_px`. Returns
/// the quad reads (one per vector register and member, into `{tmp}_vN_p`) and the bits.
pub(super) fn quad_bits(act: &str, cond: &str, tmp: &str) -> Option<(String, String)> {
    let mut reads = std::collections::BTreeSet::new();
    let mut terms = Vec::with_capacity(4);
    for p in 0..4u32 {
        // the wave64 EXEC bit (`lanebit` reads `lane_id` inside); the wave32 one names it
        let a = if act == "lanebit(exec_lo, exec_hi)" { format!("lanebit_at(exec_lo, exec_hi, (lane_id & ~3u) | {p}u)") } else { quad_member(act, p, tmp, &mut reads)? };
        let c = quad_member(cond, p, tmp, &mut reads)?;
        terms.push(if p == 0 { format!("(uint)and({a}, ({c}))") } else { format!("((uint)and({a}, ({c})) << {p}u)") });
    }
    let reads: Vec<String> = reads.iter().map(|(v, p)| format!("uint {tmp}_{v}_{p} = QuadReadLaneAt({v}, {p}u);")).collect();
    Some((reads.join(" "), terms.join(" | ")))
}

/// `expr` as member `p` of the lane's quad evaluates it (`quad_bits`): vector registers through
/// `QuadReadLaneAt` (`{tmp}_vN_p`, noted in `reads`), `lane_id` as the member's; `None` for a
/// term that may differ between the lanes of a quad in another way.
fn quad_member(expr: &str, p: u32, tmp: &str, reads: &mut std::collections::BTreeSet<(String, u32)>) -> Option<String> {
    const PURE: &[&str] = &[
        "asfloat", "asuint", "asint", "asdouble", "isnan", "isnan_d", "isinf", "isfinite", "and", "or", "select", "abs", "min", "max",
        "fclass", "fclass16", "fclass64", "f16tof32", "f32tof16", "sdwa_sel", "firstbitlow", "firstbithigh", "countbits", "reversebits",
        "mul_hi_u32", "uint", "int", "float", "double",
    ];
    const SAME: &[&str] = &["vcc_lo", "vcc_hi", "exec_lo", "exec_hi", "m0", "scc", "true", "false", "uint", "int", "float", "bool", "double", "uint64_t", "int64_t"];
    let b = expr.as_bytes();
    let mut out = String::with_capacity(expr.len() * 2);
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() {
            // a literal (0x3F800000u, 1.0f, 1e-3f), copied as it is
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'.' || ((b[i] == b'-' || b[i] == b'+') && matches!(b[i - 1], b'e' | b'E') && !expr[s..].starts_with("0x"))) {
                i += 1;
            }
            out.push_str(&expr[s..i]);
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let id = &expr[s..i];
            let call = expr[i..].trim_start().starts_with('(');
            let reg = |prefix: &str| id.strip_prefix(prefix).is_some_and(|n| !n.is_empty() && n.bytes().all(|d| d.is_ascii_digit()));
            if reg("v") {
                out.push_str(&format!("{tmp}_{id}_{p}"));
                reads.insert((id.to_string(), p));
            } else if id == "lane_id" {
                out.push_str(&format!("((lane_id & ~3u) | {p}u)"));
            } else if reg("s") || reg("ttmp") || (call && PURE.contains(&id)) || (!call && SAME.contains(&id)) {
                out.push_str(id);
            } else {
                return None;
            }
        } else {
            out.push(c as char);
            i += 1;
        }
    }
    Some(out)
}

/// Source lane of a DPP16 control (−1: no source), as an HLSL expression.
fn dpp16_src(ctrl: u64) -> Option<String> {
    let n = ctrl & 15;
    Some(match ctrl {
        0x000..=0x0FF => format!("(int)((lane_id & ~3u) | (({ctrl}u >> (2u * (lane_id & 3u))) & 3u))"),
        0x101..=0x10F => format!("select((lane_id & 15u) + {n}u < 16u, (int)(lane_id + {n}u), -1)"),
        0x111..=0x11F => format!("select((lane_id & 15u) >= {n}u, (int)(lane_id - {n}u), -1)"),
        0x121..=0x12F => format!("(int)((lane_id & ~15u) | (((lane_id & 15u) - {n}u) & 15u))"),
        0x140 => "(int)((lane_id & ~15u) | (15u - (lane_id & 15u)))".into(),
        0x141 => "(int)((lane_id & ~15u) | (lane_id & 8u) | (7u - (lane_id & 7u)))".into(),
        0x150..=0x15F => format!("(int)((lane_id & ~15u) | {n}u)"),
        0x160..=0x16F => format!("(int)(lane_id ^ {n}u)"),
        _ => return None,
    })
}

impl Em {
    // ---------------------------------------------------------------- vector ALU

    /// Source/output modifiers of a VALU instruction, wherever the encoding keeps them.
    pub(super) fn mods(d: &Decoded) -> Mods {
        let fv = |e: &Encoding, n: &str| rdna2::field_value(e, &d.words, n).unwrap_or(0);
        let bit = |e: &Encoding, n: &str| fv(e, n) == 1;
        match d.variant {
            Variant::Sdwa => match ext_encoding(d) {
                Some(e) => Mods {
                    abs: [bit(e, "SRC0_ABS"), bit(e, "SRC1_ABS"), false],
                    neg: [bit(e, "SRC0_NEG"), bit(e, "SRC1_NEG"), false],
                    omod: fv(e, "OMOD"),
                    clamp: bit(e, "CLAMP"),
                    opsel: 0,
                },
                None => Mods::default(),
            },
            Variant::Dpp16 => match ext_encoding(d) {
                Some(e) => Mods {
                    abs: [bit(e, "SRC0_ABS"), bit(e, "SRC1_ABS"), false],
                    neg: [bit(e, "SRC0_NEG"), bit(e, "SRC1_NEG"), false],
                    ..Default::default()
                },
                None => Mods::default(),
            },
            Variant::Dpp8 => Mods::default(),
            Variant::Plain => {
                let e = d.enc;
                let (abs, neg) = (fv(e, "ABS"), fv(e, "NEG"));
                Mods {
                    abs: [abs & 1 == 1, abs >> 1 & 1 == 1, abs >> 2 & 1 == 1],
                    neg: [neg & 1 == 1, neg >> 1 & 1 == 1, neg >> 2 & 1 == 1],
                    omod: fv(e, "OMOD"),
                    clamp: bit(e, "CLAMP"),
                    opsel: fv(e, "OP_SEL"),
                }
            }
        }
    }

    /// Float view of source `i` with abs/neg.
    fn fsrc(m: &Mods, i: usize, u: &str) -> String {
        let mut s = format!("asfloat({u})");
        if m.abs[i] {
            s = format!("abs({s})");
        }
        if m.neg[i] {
            s = format!("(-{s})");
        }
        s
    }

    /// Float result with output modifiers, as u32.
    fn fres(m: &Mods, e: &str) -> String {
        format!("asuint({})", Self::out_mods(m, e))
    }

    /// The output modifiers on an f32 expression: omod, then clamp.
    fn out_mods(m: &Mods, e: &str) -> String {
        let s = match m.omod {
            1 => format!("(({e}) * 2.0f)"),
            2 => format!("(({e}) * 4.0f)"),
            3 => format!("(({e}) * 0.5f)"),
            _ => format!("({e})"),
        };
        if m.clamp {
            format!("saturate({s})")
        } else {
            s
        }
    }

    /// u32 source expressions in operand order; SGPR-pair masks come as "lo|hi".
    /// SDWA selects/extends its two sources, DPP reads src0 from another lane.
    fn sources(&mut self, d: &Decoded, ins: &[&Operand], src_f16: bool) -> Result<Vec<String>, &'static str> {
        let mut u = Vec::new();
        for o in ins {
            if (d.variant != Variant::Plain && o.field == Some("SRC0")) || (d.variant == Variant::Sdwa && o.field == Some("VSRC1")) {
                u.push("0u".into()); // replaced below
                continue;
            }
            match o.ty {
                "OPR_SREG" | "OPR_VCC" if o.size == 64 => {
                    let (l, h) = self.read64(d, o, false).ok_or("op")?;
                    u.push(format!("{l}|{h}"));
                }
                _ if o.size == 64 => return Err("operand 64-bit"),
                _ => u.push(self.read(d, o, src_f16).ok_or("op")?),
            }
        }
        match d.variant {
            Variant::Plain => {}
            Variant::Sdwa => {
                let e = ext_encoding(d).ok_or("SDWA")?;
                let fv = |n: &str| rdna2::field_value(e, &d.words, n).unwrap_or(0);
                let s0 = if fv("S0") == 1 { self.code32(fv("VSRC0"), None, src_f16).ok_or("op")? } else { self.vreg(fv("VSRC0")) };
                if !u.is_empty() {
                    u[0] = format!("sdwa_sel({s0}, {}u, {})", fv("SRC0_SEL"), fv("SRC0_SEXT") == 1);
                }
                if d.enc.field("VSRC1").is_some() && u.len() > 1 {
                    let v1 = fv("VSRC1");
                    let s1 = if fv("S1") == 1 { self.code32(v1, None, src_f16).ok_or("op")? } else { self.vreg(v1) };
                    u[1] = format!("sdwa_sel({s1}, {}u, {})", fv("SRC1_SEL"), fv("SRC1_SEXT") == 1);
                }
            }
            Variant::Dpp16 | Variant::Dpp8 => {
                let e = ext_encoding(d).ok_or("DPP")?;
                let fv = |n: &str| rdna2::field_value(e, &d.words, n).unwrap_or(0);
                let v = self.vreg(fv("VSRC0"));
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                let t = self.t();
                if d.variant == Variant::Dpp16 {
                    let ctrl = fv("DPP_CTRL");
                    let (fi, bound) = (fv("FI") == 1, fv("BOUND_CTRL") == 1);
                    let src = dpp16_src(ctrl).ok_or("DPP_CTRL")?;
                    self.line(&format!("int {t}_l = {src};"));
                    self.line(&format!(
                        "bool {t}_ok = and({t}_l >= 0, or({fi}, lanebit_at({el}, {eh}, (uint){t}_l)));"
                    ));
                    let rla = self.rla_half_fn();
                    self.line(&format!("uint {t} = {rla}({v}, (uint)max({t}_l, 0));"));
                    let (rm, bm) = (fv("ROW_MASK"), fv("BANK_MASK"));
                    // write enable: row/bank masks, and an invalid source either reads 0 (bound_ctrl) or disables
                    let mut en = format!("((({rm}u >> (lane_id >> 4)) & 1u) != 0u && (({bm}u >> ((lane_id >> 2) & 3u)) & 1u) != 0u)");
                    if bound {
                        self.line(&format!("{t} = select({t}_ok, {t}, 0u);"));
                    } else {
                        en = format!("({en} && {t}_ok)");
                    }
                    self.dpp_enable = Some(en);
                } else {
                    let sel: u64 = (0..8).map(|i| fv(&format!("LANE_SEL_{i}")) << (3 * i)).sum();
                    let fi = rdna2::field_value(d.enc, &d.words, "SRC0").unwrap_or(0) == 0xEA;
                    self.line(&format!("uint {t}_l = (lane_id & ~7u) | (({sel}u >> (3u * (lane_id & 7u))) & 7u);"));
                    let rla = self.rla_half_fn();
                    self.line(&format!("uint {t} = {rla}({v}, {t}_l);"));
                    if !fi {
                        self.line(&format!("{t} = select(lanebit_at({el}, {eh}, {t}_l), {t}, 0u);"));
                    }
                }
                if !u.is_empty() {
                    u[0] = t;
                }
            }
        }
        Ok(u)
    }

    /// Write a VALU result, honouring SDWA dst_sel/dst_unused and DPP write enables.
    fn vwrite(&mut self, d: &Decoded, dst: &Dst, val: &str) {
        let mut val = val.to_string();
        if d.variant == Variant::Sdwa {
            if let (Some(e), Dst::V(n)) = (ext_encoding(d), dst) {
                let fv = |k: &str| rdna2::field_value(e, &d.words, k).unwrap_or(0);
                if e.field("DST_SEL").is_some() {
                    let cur = self.vreg(*n);
                    val = format!("sdwa_dst({val}, {cur}, {}u, {}u)", fv("DST_SEL"), fv("DST_UNUSED"));
                }
            }
        }
        match (self.dpp_enable.take(), dst) {
            (Some(en), Dst::V(n)) => {
                let v = self.vreg(*n);
                let a = self.act();
                self.line(&format!("{v} = select(and({a}, {en}), {val}, {v});"));
            }
            _ => self.write32(dst, &val),
        }
    }

    /// VOP3P packed math (two 16-bit halves; op_sel picks the source half for the low result,
    /// op_sel_hi for the high one; neg / neg_hi per half), v_pk_fmac_f16 (VOP2) and the dots.
    fn valu_pk(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if d.variant != Variant::Plain {
            return Err("VOP3P SDWA/DPP");
        }
        let (outs, ins) = Self::ops(d);
        let vop3p = d.enc.name == "ENC_VOP3P";
        let fv = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (sel, sel_hi) = if vop3p { (fv("OP_SEL"), fv("OP_SEL_HI") | fv("OP_SEL_HI_2") << 2) } else { (0, 0b111) };
        let (neg, neg_hi) = if vop3p { (fv("NEG"), fv("NEG_HI")) } else { (0, 0) };
        let clamp = vop3p && fv("CLAMP") == 1;
        let u = self.sources(d, &ins, name.ends_with("_f16"))?;
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let cur = match &dst {
            Dst::V(n) => self.vreg(*n),
            _ => "0u".into(),
        };
        let src = |i: usize| u.get(i).cloned().unwrap_or_else(|| "0u".into());
        let h = |i: usize, hi: bool| -> String {
            let s = src(i);
            if (if hi { sel_hi } else { sel }) >> i & 1 == 1 {
                format!("(({s}) >> 16)")
            } else {
                format!("(({s}) & 0xFFFFu)")
            }
        };
        let fh = |i: usize, hi: bool| -> String {
            let v = format!("f16tof32({})", h(i, hi));
            if (if hi { neg_hi } else { neg }) >> i & 1 == 1 {
                format!("(-{v})")
            } else {
                v
            }
        };
        let si = |i: usize, hi: bool| format!("(((int)({} << 16)) >> 16)", h(i, hi));
        let dyn_rm = self.dynamic_f16_rm;
        let fr = |e: String| {
            let s = if clamp { format!("saturate({e})") } else { e };
            // Match the scalar half-add path on both halves of a packed register.
            if matches!(name, "v_pk_mul_f16" | "v_pk_add_f16") {
                to_f16_rounded_expr(dyn_rm, &s)
            } else {
                to_f16_expr(dyn_rm, &s)
            }
        };
        let t = self.t();
        // dot products: one 32-bit result
        let dot: Option<String> = match name {
            "v_dot2_f32_f16" => {
                let mut c = format!("asfloat({})", src(2));
                // SRC2 is f32: its NEG_HI bit is ABS (applied before NEG), as in v_fma_mix*
                if neg_hi >> 2 & 1 == 1 {
                    c = format!("abs({c})");
                }
                if neg >> 2 & 1 == 1 {
                    c = format!("(-{c})");
                }
                let e = format!("mad({}, {}, mad({}, {}, {c}))", fh(0, true), fh(1, true), fh(0, false), fh(1, false));
                Some(if clamp { format!("asuint(saturate({e}))") } else { format!("asuint({e})") })
            }
            "v_dot2c_f32_f16" => Some(format!("asuint(mad({}, {}, mad({}, {}, asfloat({cur}))))", fh(0, true), fh(1, true), fh(0, false), fh(1, false))),
            // the packed 8-bit dot products as SM 6.4's intrinsics (the GPU's own instruction): FSR4's
            // network passes are thousands of them, and the shift-and-multiply form made one pass
            // 1.5 MB of DXIL that the AMD driver could not compile (E_OUTOFMEMORY)
            "v_dot4c_i32_i8" => Some(format!("(uint)dot4add_i8packed({}, {}, (int){cur})", src(0), src(1))),
            // with clamp the sum saturates: the products alone stay in range (a 16-bit pair
            // product up to 2^31 is summed in 64 bits)
            "v_dot2_i32_i16" if clamp => Some(format!(
                "sat_i32((int64_t){} * (int64_t){} + (int64_t){} * (int64_t){} + (int64_t)(int){})",
                si(0, false),
                si(1, false),
                si(0, true),
                si(1, true),
                src(2)
            )),
            "v_dot2_u32_u16" if clamp => Some(format!(
                "sat_u32((uint64_t)({} * {}) + (uint64_t)({} * {}) + (uint64_t){})",
                h(0, false),
                h(1, false),
                h(0, true),
                h(1, true),
                src(2)
            )),
            "v_dot4_u32_u8" if clamp => Some(format!("sat_u32((uint64_t)dot4_u8({}, {}, 0u) + (uint64_t){})", src(0), src(1), src(2))),
            "v_dot4_i32_i8" if clamp => Some(format!("sat_i32((int64_t)(int)dot4_i8({}, {}, 0u) + (int64_t)(int){})", src(0), src(1), src(2))),
            "v_dot8_u32_u4" if clamp => Some(format!("sat_u32((uint64_t)dot8_u4({}, {}, 0u) + (uint64_t){})", src(0), src(1), src(2))),
            "v_dot8_i32_i4" if clamp => Some(format!("sat_i32((int64_t)(int)dot8_i4({}, {}, 0u) + (int64_t)(int){})", src(0), src(1), src(2))),
            "v_dot2_i32_i16" => Some(format!("(uint)({} * {} + {} * {} + (int){})", si(0, false), si(1, false), si(0, true), si(1, true), src(2))),
            "v_dot2_u32_u16" => Some(format!("({} * {} + {} * {} + {})", h(0, false), h(1, false), h(0, true), h(1, true), src(2))),
            "v_dot4_u32_u8" => Some(format!("dot4add_u8packed({}, {}, {})", src(0), src(1), src(2))),
            "v_dot4_i32_i8" => Some(format!("(uint)dot4add_i8packed({}, {}, (int){})", src(0), src(1), src(2))),
            "v_dot8_u32_u4" => Some(format!("dot8_u4({}, {}, {})", src(0), src(1), src(2))),
            "v_dot8_i32_i4" => Some(format!("dot8_i4({}, {}, {})", src(0), src(1), src(2))),
            _ => None,
        };
        if let Some(e) = dot {
            self.line(&format!("uint {t} = {e};"));
            self.write32(&dst, &t);
            return Ok(());
        }
        let half = |hi: bool| -> Option<String> {
            let (a, b, c) = (h(0, hi), h(1, hi), h(2, hi));
            let curh = if hi { format!("({cur} >> 16)") } else { format!("({cur} & 0xFFFFu)") };
            Some(match name {
                "v_pk_add_f16" => fr(format!("{} + {}", fh(0, hi), fh(1, hi))),
                "v_pk_mul_f16" => {
                    let r = fr(format!("{} * {}", fh(0, hi), fh(1, hi)));
                    if clamp {
                        r
                    } else {
                        let neg_bits = if hi { neg_hi } else { neg };
                        let flip = if (neg_bits & 1 != 0) ^ (neg_bits & 2 != 0) { "0x8000u" } else { "0u" };
                        format!("f16_mul_zero_sign({r}, {a}, {b}, {flip})")
                    }
                }
                "v_pk_fma_f16" => fr(format!("mad({}, {}, {})", fh(0, hi), fh(1, hi), fh(2, hi))),
                "v_pk_fmac_f16" => fr(format!("mad({}, {}, f16tof32({curh}))", fh(0, hi), fh(1, hi))),
                "v_pk_min_f16" => fr(format!("min({}, {})", fh(0, hi), fh(1, hi))),
                "v_pk_max_f16" => fr(format!("max({}, {})", fh(0, hi), fh(1, hi))),
                // integer clamp saturates each half
                "v_pk_add_u16" if clamp => format!("min({a} + {b}, 0xFFFFu)"),
                "v_pk_sub_u16" if clamp => format!("select({a} < {b}, 0u, {a} - {b})"),
                "v_pk_add_i16" if clamp => format!("((uint)clamp({} + {}, -32768, 32767) & 0xFFFFu)", si(0, hi), si(1, hi)),
                "v_pk_sub_i16" if clamp => format!("((uint)clamp({} - {}, -32768, 32767) & 0xFFFFu)", si(0, hi), si(1, hi)),
                "v_pk_mad_u16" if clamp => format!("min({a} * {b} + {c}, 0xFFFFu)"),
                "v_pk_mad_i16" if clamp => format!("((uint)clamp({} * {} + {}, -32768, 32767) & 0xFFFFu)", si(0, hi), si(1, hi), si(2, hi)),
                "v_pk_add_u16" => format!("(({a} + {b}) & 0xFFFFu)"),
                "v_pk_sub_u16" => format!("(({a} - {b}) & 0xFFFFu)"),
                "v_pk_add_i16" => format!("((uint)({} + {}) & 0xFFFFu)", si(0, hi), si(1, hi)),
                "v_pk_sub_i16" => format!("((uint)({} - {}) & 0xFFFFu)", si(0, hi), si(1, hi)),
                "v_pk_mul_lo_u16" => format!("(({a} * {b}) & 0xFFFFu)"),
                "v_pk_mad_u16" => format!("(({a} * {b} + {c}) & 0xFFFFu)"),
                "v_pk_mad_i16" => format!("((uint)({} * {} + {}) & 0xFFFFu)", si(0, hi), si(1, hi), si(2, hi)),
                "v_pk_lshlrev_b16" => format!("(({b} << ({a} & 15u)) & 0xFFFFu)"),
                "v_pk_lshrrev_b16" => format!("({b} >> ({a} & 15u))"),
                "v_pk_ashrrev_i16" => format!("((uint)({} >> ({a} & 15u)) & 0xFFFFu)", si(1, hi)),
                "v_pk_max_u16" => format!("max({a}, {b})"),
                "v_pk_min_u16" => format!("min({a}, {b})"),
                "v_pk_max_i16" => format!("((uint)max({}, {}) & 0xFFFFu)", si(0, hi), si(1, hi)),
                "v_pk_min_i16" => format!("((uint)min({}, {}) & 0xFFFFu)", si(0, hi), si(1, hi)),
                _ => return None,
            })
        };
        let (lo, hi) = (half(false).ok_or("VOP3P")?, half(true).ok_or("VOP3P")?);
        self.line(&format!("uint {t} = {lo} | ({hi} << 16);"));
        self.write32(&dst, &t);
        Ok(())
    }

    /// v_movrel*: VGPR indexing with the (uniform) M0 – a switch over the registers the
    /// program uses from the base upwards.
    fn movrel(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if d.variant != Variant::Plain {
            return Err("movrel SDWA/DPP");
        }
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let vop3 = d.enc.name == "ENC_VOP3";
        let src_code = f("SRC0");
        let vdst = f("VDST");
        let m0 = self.sreg(124);
        let act = self.act();
        let top = self.max_vgpr.max(vdst).max(src_code.saturating_sub(256));
        let _ = vop3;
        let t = self.t();
        let (rd_idx, wr_idx) = match name {
            "v_movrels_b32" => (Some(m0.clone()), None),
            "v_movreld_b32" => (None, Some(m0.clone())),
            "v_movrelsd_b32" => (Some(m0.clone()), Some(m0.clone())),
            "v_movrelsd_2_b32" => (Some(format!("({m0} & 0x3FFu)")), Some(format!("(({m0} >> 16) & 0x3FFu)"))),
            _ => return Err("movrel"),
        };
        let value = match &rd_idx {
            Some(idx) => {
                if src_code < 256 {
                    return Err("movrels: the source is not a VGPR");
                }
                let base = src_code - 256;
                let mut cases = String::new();
                for k in 0..=top.saturating_sub(base) {
                    let v = self.vreg(base + k);
                    cases.push_str(&format!(" case {k}u: {t} = {v}; break;"));
                }
                self.line(&format!("uint {t} = 0u; switch ({idx}) {{{cases} default: break; }}"));
                t.clone()
            }
            None => self.code32(src_code, d.literal, false).ok_or("op")?,
        };
        match &wr_idx {
            Some(idx) => {
                let mut cases = String::new();
                for k in 0..=top.saturating_sub(vdst) {
                    let v = self.vreg(vdst + k);
                    cases.push_str(&format!(" case {k}u: {v} = {value}; break;"));
                }
                self.line(&format!("if ({act}) {{ switch ({idx}) {{{cases} default: break; }} }}"));
            }
            None => {
                let v = self.vreg(vdst);
                self.line(&format!("if ({act}) {v} = {value};"));
            }
        }
        Ok(())
    }

    /// v_swaprel_b32: exchange the fixed VDST with the VGPR at SRC0 + M0. The spec marks
    /// both read-write, so both old values are captured before either write – an
    /// overlapping pair (VDST = SRC0 + M0) degenerates to a no-op. Writes honor EXEC.
    fn swaprel(&mut self, d: &Decoded) -> Result<(), &'static str> {
        if d.variant != Variant::Plain {
            return Err("swaprel SDWA/DPP");
        }
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let vdst = f("VDST");
        let src_code = f("SRC0");
        if src_code < 256 {
            return Err("swaprel: the source is not a VGPR");
        }
        let base = src_code - 256;
        let top = self.max_vgpr.max(vdst).max(base);
        let m0 = self.sreg(124);
        let act = self.act();
        let (td, ts) = (self.t(), self.t());
        let vd = self.vreg(vdst);
        self.line(&format!("uint {td} = {vd};"));
        let mut cases = String::new();
        for k in 0..=top.saturating_sub(base) {
            cases.push_str(&format!(" case {k}u: {ts} = {}; break;", self.vreg(base + k)));
        }
        self.line(&format!("uint {ts} = 0u; switch ({m0}) {{{cases} default: break; }}"));
        let mut cases = String::new();
        for k in 0..=top.saturating_sub(base) {
            let v = self.vreg(base + k);
            cases.push_str(&format!(" case {k}u: {v} = {td}; break;"));
        }
        self.line(&format!("if ({act}) {{ {vd} = {ts}; switch ({m0}) {{{cases} default: break; }} }}"));
        Ok(())
    }

    /// Quad-byte SAD (`v_qsad_pk_u16_u8`, `v_mqsad_pk_u16_u8`, `v_mqsad_u32_u8`): slides the
    /// 4-byte pattern in `SRC1` across bytes 0..3, 1..4, 2..5, 3..6 of `SRC0` (skipping bytes
    /// where `SRC1`'s byte is zero for `mqsad`) and adds into `SRC2`, saturating per element
    /// when `CLAMP` is set.
    fn valu_qsad(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if d.variant != Variant::Plain {
            return Err("quad-SAD SDWA/DPP");
        }
        let (outs, ins) = Self::ops(d);
        let clamp = Self::mods(d).clamp;
        let masked = name.starts_with("v_mqsad");
        let wide = name == "v_mqsad_u32_u8";
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let limit = if wide { 252 } else { 254 };
        if matches!(dst, Dst::V(n) if n > limit) {
            return Err("quad-SAD VDST out of range");
        }
        let (s0_lo, s0_hi) = self.read64(d, ins.first().ok_or("op")?, false).ok_or("op")?;
        let s1 = self.read(d, ins.get(1).ok_or("op")?, false).ok_or("op")?;
        let s2_op = ins.get(2).ok_or("op")?;
        let sad = if masked { "msad_u8" } else { "sad_u8" };
        let t = self.t();
        self.line(&format!("uint {t}_l = {s0_lo}; uint {t}_h = {s0_hi}; uint {t}_r = {s1};"));
        let wins = [
            format!("{t}_l"),
            format!("(({t}_l >> 8) | ({t}_h << 24))"),
            format!("(({t}_l >> 16) | ({t}_h << 16))"),
            format!("(({t}_l >> 24) | ({t}_h << 8))"),
        ];
        if wide {
            let f = s2_op.field.ok_or("op")?;
            let code = Self::field(d, f);
            if !(256..=508).contains(&code) {
                return Err("quad-SAD SRC2 not a 4-VGPR range");
            }
            let base = code - 256;
            for (i, w) in wins.iter().enumerate() {
                let acc = self.vreg(base + i as u64);
                let sum = format!("{sad}({w}, {t}_r)");
                let expr = if clamp { format!("sat_u32((uint64_t){sum} + (uint64_t){acc})") } else { format!("{sum} + {acc}") };
                self.line(&format!("uint {t}_{i} = {expr};"));
            }
            if let Dst::V(dn) = dst {
                let act = self.act();
                let writes: Vec<String> = (0..4)
                    .map(|i| {
                        let vd = self.vreg(dn + i as u64);
                        format!("{vd} = select({act}, {t}_{i}, {vd});")
                    })
                    .collect();
                self.line(&writes.join(" "));
            }
        } else {
            let (a_lo, a_hi) = self.read64(d, s2_op, false).ok_or("op")?;
            self.line(&format!(
                "uint {t}_0 = pk_sad_u16({sad}({}, {t}_r), {sad}({}, {t}_r), {a_lo}, {clamp});",
                wins[0], wins[1]
            ));
            self.line(&format!(
                "uint {t}_1 = pk_sad_u16({sad}({}, {t}_r), {sad}({}, {t}_r), {a_hi}, {clamp});",
                wins[2], wins[3]
            ));
            self.write64(&dst, &format!("{t}_0"), &format!("{t}_1"));
        }
        Ok(())
    }

    /// 16-bit VALU (f16 / u16 / i16 / b16): sources are the low halves (VOP3 op_sel picks the
    /// high half per source), results go to the low half (op_sel[3]: high half) and the other
    /// half is preserved, as AnyPS5's `write16Bits` describes it (reference only; no code taken).
    fn valu16(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let (outs, ins) = Self::ops(d);
        let m = Self::mods(d);
        let src_f16 = name.contains("f16") && !matches!(name, "v_cvt_f16_u16" | "v_cvt_f16_i16");
        let u = self.sources(d, &ins, src_f16)?;
        let plain = d.variant == Variant::Plain;
        let half = |i: usize| -> String {
            let s = u.get(i).map(String::as_str).unwrap_or("0u");
            if plain && m.opsel >> i & 1 == 1 {
                format!("(({s}) >> 16)")
            } else {
                format!("(({s}) & 0xFFFFu)")
            }
        };
        let fh = |i: usize| -> String {
            let mut s = format!("f16tof32({})", half(i));
            if m.abs[i.min(2)] {
                s = format!("abs({s})");
            }
            if m.neg[i.min(2)] {
                s = format!("(-{s})");
            }
            s
        };
        let hb = |i: usize| -> String {
            let mut s = half(i);
            if m.abs[i.min(2)] {
                s = format!("({s} & 0x7FFFu)");
            }
            if m.neg[i.min(2)] {
                s = format!("({s} ^ 0x8000u)");
            }
            s
        };
        let si = |i: usize| format!("(((int)({} << 16)) >> 16)", half(i));
        let dyn_rm = self.dynamic_f16_rm;
        let fr = |e: String| -> String {
            let mut s = match m.omod {
                1 => format!("(({e}) * 2.0f)"),
                2 => format!("(({e}) * 4.0f)"),
                3 => format!("(({e}) * 0.5f)"),
                _ => format!("({e})"),
            };
            if m.clamp {
                s = format!("saturate({s})");
            }
            if matches!(name, "v_mul_f16" | "v_add_f16" | "v_sub_f16" | "v_subrev_f16") {
                to_f16_rounded_expr(dyn_rm, &s)
            } else {
                to_f16_expr(dyn_rm, &s)
            }
        };
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let cur = match &dst {
            Dst::V(n) => self.vreg(*n),
            _ => "0u".into(),
        };
        let curh = if plain && m.opsel >> 3 & 1 == 1 { format!("({cur} >> 16)") } else { format!("({cur} & 0xFFFFu)") };
        let (a, b, c) = (half(0), half(1), half(2));
        let r: String = match name {
            "v_add_f16" => fr(format!("{} + {}", fh(0), fh(1))),
            "v_sub_f16" => fr(format!("{} - {}", fh(0), fh(1))),
            "v_subrev_f16" => fr(format!("{} - {}", fh(1), fh(0))),
            "v_mul_f16" => {
                let r = fr(format!("{} * {}", fh(0), fh(1)));
                if m.clamp { r } else { format!("f16_mul_zero_sign({r}, {}, {}, 0u)", hb(0), hb(1)) }
            }
            "v_min_f16" => fr(format!("min({}, {})", fh(0), fh(1))),
            "v_max_f16" => fr(format!("max({}, {})", fh(0), fh(1))),
            "v_fma_f16" => fr(format!("mad({}, {}, {})", fh(0), fh(1), fh(2))),
            "v_med3_f16" => fr(format!("med3f({}, {}, {})", fh(0), fh(1), fh(2))),
            "v_div_fixup_f16" => fr(format!("div_fixup({}, {}, {})", fh(0), fh(1), fh(2))),
            "v_min3_f16" => fr(format!("min(min({}, {}), {})", fh(0), fh(1), fh(2))),
            "v_max3_f16" => fr(format!("max(max({}, {}), {})", fh(0), fh(1), fh(2))),
            "v_med3_u16" => format!("med3u({a}, {b}, {c})"),
            "v_min3_u16" => format!("min(min({a}, {b}), {c})"),
            "v_max3_u16" => format!("max(max({a}, {b}), {c})"),
            "v_med3_i16" => format!("((uint)med3i({}, {}, {}) & 0xFFFFu)", si(0), si(1), si(2)),
            "v_min3_i16" => format!("((uint)min(min({}, {}), {}) & 0xFFFFu)", si(0), si(1), si(2)),
            "v_max3_i16" => format!("((uint)max(max({}, {}), {}) & 0xFFFFu)", si(0), si(1), si(2)),
            "v_frexp_mant_f16" => fr(format!("frexp_mant({})", fh(0))),
            "v_frexp_exp_i16_f16" => format!("((uint)frexp_exp({}) & 0xFFFFu)", fh(0)),
            "v_cndmask_b16" => return Err("VALU 16-bit"),
            "v_mad_f16" => {
                let rm = if dyn_rm { "ucl_fp16_rm" } else { "0u" };
                fr(format!("mad_nf_f16({}, {}, {}, {rm})", fh(0), fh(1), fh(2)))
            }
            "v_fmac_f16" => fr(format!("mad({}, {}, f16tof32({curh}))", fh(0), fh(1))),
            "v_fmamk_f16" => fr(format!("mad({}, f16tof32({} & 0xFFFFu), {})", fh(0), u[1], fh(2))),
            "v_fmaak_f16" => fr(format!("mad({}, {}, f16tof32({} & 0xFFFFu))", fh(0), fh(1), u[2])),
            "v_ldexp_f16" => fr(format!("ldexp_f({}, {})", fh(0), si(1))),
            "v_rcp_f16" => fr(format!("rcp({})", fh(0))),
            "v_rsq_f16" => fr(format!("rsqrt({})", fh(0))),
            "v_sqrt_f16" => fr(format!("sqrt({})", fh(0))),
            "v_log_f16" => fr(format!("log2({})", fh(0))),
            "v_exp_f16" => fr(format!("exp2({})", fh(0))),
            "v_sin_f16" => fr(format!("sin({} * 6.2831853f)", fh(0))),
            "v_cos_f16" => fr(format!("cos({} * 6.2831853f)", fh(0))),
            "v_fract_f16" => fr(format!("fract_f({})", fh(0))),
            "v_floor_f16" => fr(format!("floor({})", fh(0))),
            "v_ceil_f16" => fr(format!("ceil({})", fh(0))),
            "v_trunc_f16" => fr(format!("trunc({})", fh(0))),
            "v_rndne_f16" => fr(format!("round({})", fh(0))),
            "v_cvt_f16_u16" => fr(format!("(float){a}")),
            "v_cvt_f16_i16" => fr(format!("(float){}", si(0))),
            "v_cvt_u16_f16" => format!("(cvt_u32({}) > 0xFFFFu ? 0xFFFFu : cvt_u32({}))", fh(0), fh(0)),
            "v_cvt_i16_f16" => format!("((uint)clamp(cvt_i32({}), -32768, 32767) & 0xFFFFu)", fh(0)),
            // f16 → unorm16 / snorm16: exact RNE on raw binary16 bits (avoids fp32 double-rounding & clamp(NaN))
            "v_cvt_norm_u16_f16" => format!("cvt_norm_u16_f16({})", hb(0)),
            "v_cvt_norm_i16_f16" => format!("cvt_norm_i16_f16({})", hb(0)),
            "v_add_nc_u16" | "v_add_u16" => format!("(({a} + {b}) & 0xFFFFu)"),
            "v_sub_nc_u16" | "v_sub_u16" => format!("(({a} - {b}) & 0xFFFFu)"),
            "v_subrev_nc_u16" | "v_subrev_u16" => format!("(({b} - {a}) & 0xFFFFu)"),
            "v_add_nc_i16" => format!("((uint)({} + {}) & 0xFFFFu)", si(0), si(1)),
            "v_sub_nc_i16" => format!("((uint)({} - {}) & 0xFFFFu)", si(0), si(1)),
            "v_mul_lo_u16" => format!("(({a} * {b}) & 0xFFFFu)"),
            "v_lshlrev_b16" => format!("(({b} << ({a} & 15u)) & 0xFFFFu)"),
            "v_lshrrev_b16" => format!("({b} >> ({a} & 15u))"),
            "v_ashrrev_i16" => format!("((uint)({} >> ({a} & 15u)) & 0xFFFFu)", si(1)),
            "v_max_u16" => format!("max({a}, {b})"),
            "v_min_u16" => format!("min({a}, {b})"),
            "v_max_i16" => format!("((uint)max({}, {}) & 0xFFFFu)", si(0), si(1)),
            "v_min_i16" => format!("((uint)min({}, {}) & 0xFFFFu)", si(0), si(1)),
            "v_mad_u16" => format!("(({a} * {b} + {c}) & 0xFFFFu)"),
            "v_mad_i16" => format!("((uint)({} * {} + {}) & 0xFFFFu)", si(0), si(1), si(2)),
            _ => return Err("VALU 16-bit"),
        };
        let t = self.t();
        self.line(&format!("uint {t} = {r};"));
        if d.variant == Variant::Sdwa {
            self.vwrite(d, &dst, &t);
        } else {
            let merged = if m.opsel >> 3 & 1 == 1 { format!("({cur} & 0xFFFFu) | ({t} << 16)") } else { format!("({cur} & 0xFFFF0000u) | {t}") };
            self.vwrite(d, &dst, &merged);
        }
        Ok(())
    }

    /// 64-bit VALU: integer compares / shifts / v_mad_u64_u32 and the basic f64 operations.
    fn valu64(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let (outs, ins) = Self::ops(d);
        let m = Self::mods(d);
        if d.variant != Variant::Plain {
            return Err("64-bit SDWA/DPP");
        }
        let src_f64 = name.ends_with("_f64");
        let mut lo_hi: Vec<(String, String)> = Vec::new();
        for o in &ins {
            if o.size == 64 {
                lo_hi.push(self.read64(d, o, src_f64).ok_or("op")?);
            } else {
                let v = self.read(d, o, false).ok_or("op")?;
                lo_hi.push((v, "0u".into()));
            }
        }
        let u64v = |i: usize| format!("(((uint64_t){} << 32) | (uint64_t){})", lo_hi[i].1, lo_hi[i].0);
        // abs / neg on the sign bit, as the hardware applies them: `-x` is `fsub -0.0, x` in
        // DXIL, which leaves the sign of a NaN to the driver
        let f64v = |i: usize| {
            let mut hi = lo_hi[i].1.clone();
            if m.abs[i.min(2)] {
                hi = format!("({hi} & 0x7FFFFFFFu)");
            }
            if m.neg[i.min(2)] {
                hi = format!("({hi} ^ 0x80000000u)");
            }
            format!("asdouble({}, {hi})", lo_hi[i].0)
        };
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let t = self.t();
        if let Some(rest) = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")) {
            let (op, ty) = rest.rsplit_once('_').ok_or("VOPC")?;
            if op == "class" && ty == "f64" {
                let cond = format!("((({}) >> fclass64({})) & 1u) != 0u", lo_hi[1].0, f64v(0));
                let dst = if name.starts_with("v_cmpx_") { Dst::S(126) } else { dst };
                self.write_mask(&dst, &cond);
                return Ok(());
            }
            let cond = match ty {
                "f64" => float_compare(op, &f64v(0), &f64v(1), "isnan_d").ok_or("VOPC 64")?,
                "u64" | "i64" => {
                    // Lower 64-bit integer comparisons as 32-bit high/low dword comparisons so
                    // DXC never emits `icmp i64` (miscompiled by AMD's D3D12 compiler on RDNA
                    // when operands share a register/dword, e.g. `v[1:2]` vs `v[2:3]`).
                    let ((al, ah), (bl, bh)) = (&lo_hi[0], &lo_hi[1]);
                    let (ha, hb) = if ty == "i64" {
                        (format!("(int)({ah})"), format!("(int)({bh})"))
                    } else {
                        (ah.clone(), bh.clone())
                    };
                    match op {
                        "f" => "false".to_string(),
                        "t" | "tru" => "true".to_string(),
                        "eq" => format!("(({ah}) == ({bh}) && ({al}) == ({bl}))"),
                        "ne" | "lg" => format!("(({ah}) != ({bh}) || ({al}) != ({bl}))"),
                        "lt" => format!("({ha} < {hb} || (({ah}) == ({bh}) && ({al}) < ({bl})))"),
                        "le" => format!("({ha} < {hb} || (({ah}) == ({bh}) && ({al}) <= ({bl})))"),
                        "gt" => format!("({ha} > {hb} || (({ah}) == ({bh}) && ({al}) > ({bl})))"),
                        "ge" => format!("({ha} > {hb} || (({ah}) == ({bh}) && ({al}) >= ({bl})))"),
                        _ => return Err("VOPC 64"),
                    }
                }
                _ => return Err("VOPC 64"),
            };
            let dst = if name.starts_with("v_cmpx_") { Dst::S(126) } else { dst };
            self.write_mask(&dst, &cond);
            return Ok(());
        }
        let r64: String = match name {
            "v_lshlrev_b64" => format!("({} << ({} & 63u))", u64v(1), lo_hi[0].0),
            "v_lshrrev_b64" => format!("({} >> ({} & 63u))", u64v(1), lo_hi[0].0),
            "v_ashrrev_i64" => format!("(uint64_t)((int64_t){} >> ({} & 63u))", u64v(1), lo_hi[0].0),
            "v_mad_u64_u32" | "v_mad_i64_i32" => {
                let p = if name == "v_mad_u64_u32" {
                    format!("((uint64_t){} * (uint64_t){})", lo_hi[0].0, lo_hi[1].0)
                } else {
                    format!("(uint64_t)((int64_t)(int){} * (int64_t)(int){})", lo_hi[0].0, lo_hi[1].0)
                };
                self.line(&format!("uint64_t {t}_p = {p}; uint64_t {t}_c = {};", u64v(2)));
                self.line(&format!("uint64_t {t}_w = {t}_p + {t}_c; uint {t}_wl = (uint){t}_w, {t}_wh = (uint)({t}_w >> 32);"));
                let (cl, ch) = (&lo_hi[2].0, &lo_hi[2].1);
                let sdst = outs.get(1).map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
                self.write_mask(&sdst, &format!("({t}_wh < ({ch}) || ({t}_wh == ({ch}) && {t}_wl < ({cl})))"));
                self.write64(&dst, &format!("{t}_wl"), &format!("{t}_wh"));
                return Ok(());
            }
            _ => {
                // f64 results
                let e = match name {
                    "v_add_f64" => format!("{} + {}", f64v(0), f64v(1)),
                    "v_mul_f64" => format!("{} * {}", f64v(0), f64v(1)),
                    "v_fma_f64" => format!("fma({}, {}, {})", f64v(0), f64v(1), f64v(2)),
                    "v_min_f64" => format!("min({}, {})", f64v(0), f64v(1)),
                    "v_max_f64" => format!("max({}, {})", f64v(0), f64v(1)),
                    "v_rcp_f64" => format!("rcp_d({})", f64v(0)),
                    "v_cvt_f64_f32" => format!("(double)asfloat({})", lo_hi[0].0),
                    "v_cvt_f64_i32" => format!("(double)(int){}", lo_hi[0].0),
                    "v_cvt_f64_u32" => format!("(double){}", lo_hi[0].0),
                    "v_floor_f64" => format!("floor_d({})", f64v(0)),
                    "v_ceil_f64" => format!("ceil_d({})", f64v(0)),
                    "v_fract_f64" => format!("fract_d({})", f64v(0)),
                    "v_rndne_f64" => format!("round_ne_d({})", f64v(0)),
                    "v_frexp_mant_f64" => format!("frexp_mant_d({})", f64v(0)),
                    "v_sqrt_f64" => format!("sqrt_d({})", f64v(0)),
                    "v_rsq_f64" => format!("rcp_d(sqrt_d({}))", f64v(0)),
                    "v_trunc_f64" => format!("trunc_d({})", f64v(0)),
                    "v_ldexp_f64" => format!("ldexp_d({}, (int){})", f64v(0), lo_hi[1].0),
                    "v_cvt_f32_f64" => {
                        self.line(&format!("uint {t} = {};", Self::fres(&m, &format!("(float){}", f64v(0)))));
                        self.write32(&dst, &t);
                        return Ok(());
                    }
                    "v_cvt_i32_f64" => {
                        // saturating, and NaN gives 0 where clamp would give −2^31
                        self.line(&format!("double {t}_x = {};", f64v(0)));
                        self.line(&format!("uint {t} = isnan_d({t}_x) ? 0u : (uint)(int)clamp({t}_x, -2147483648.0, 2147483647.0);"));
                        self.write32(&dst, &t);
                        return Ok(());
                    }
                    "v_cvt_u32_f64" => {
                        self.line(&format!("double {t}_x = {};", f64v(0)));
                        self.line(&format!("uint {t} = isnan_d({t}_x) ? 0u : (uint)clamp({t}_x, 0.0, 4294967295.0);"));
                        self.write32(&dst, &t);
                        return Ok(());
                    }
                    "v_frexp_exp_i32_f64" => {
                        self.line(&format!("uint {t} = (uint)frexp_exp_d({});", f64v(0)));
                        self.write32(&dst, &t);
                        return Ok(());
                    }
                    _ => return Err("VALU 64-bit"),
                };
                // omod, then clamp (DXIL has a double saturate)
                let mut e = match m.omod {
                    1 => format!("(({e}) * 2.0)"),
                    2 => format!("(({e}) * 4.0)"),
                    3 => format!("(({e}) * 0.5)"),
                    _ => e,
                };
                if m.clamp {
                    e = format!("saturate({e})");
                }
                self.line(&format!("double {t}_d = {e}; uint {t}_l, {t}_h; asuint({t}_d, {t}_l, {t}_h);"));
                self.write64(&dst, &format!("{t}_l"), &format!("{t}_h"));
                return Ok(());
            }
        };
        self.line(&format!("uint64_t {t}_w = {r64};"));
        self.write64(&dst, &format!("(uint){t}_w"), &format!("(uint)({t}_w >> 32)"));
        Ok(())
    }

    pub(super) fn valu(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        if name.starts_with("v_interp_") {
            return self.interp(d, name);
        }
        let (outs, ins) = Self::ops(d);
        // 32-bit operations whose names mention 16-bit halves
        const WIDE16: &[&str] = &[
            "v_cvt_pknorm_i16_f32", "v_cvt_pknorm_u16_f32", "v_cvt_pknorm_i16_f16", "v_cvt_pknorm_u16_f16", "v_cvt_pk_u16_u32",
            "v_cvt_pk_i16_i32", "v_mad_u32_u16", "v_mad_i32_i16", "v_sad_u16", "v_sat_pk_u8_i16",
        ];
        let f16 = (name.contains("f16") || name.contains("_i16") || name.contains("_u16") || name.contains("_b16")) && !WIDE16.contains(&name);
        let cmp = name.starts_with("v_cmp");
        // inline constants are f16 patterns only where the source itself is 16-bit
        let src_f16 = matches!(name, "v_cvt_f32_f16" | "v_pack_b32_f16" | "v_cvt_pknorm_i16_f16" | "v_cvt_pknorm_u16_f16")
            || (cmp && name.ends_with("_f16"));
        let mix = name.starts_with("v_fma_mix");
        if name.starts_with("v_pk_") || name.starts_with("v_dot") {
            return self.valu_pk(d, name);
        }
        if matches!(name, "v_qsad_pk_u16_u8" | "v_mqsad_pk_u16_u8" | "v_mqsad_u32_u8") {
            return self.valu_qsad(d, name);
        }
        if name.starts_with("v_movrel") {
            return self.movrel(d, name);
        }
        if name == "v_swaprel_b32" {
            return self.swaprel(d);
        }
        if name == "v_swap_b32" && d.variant == Variant::Plain {
            let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
            let s0 = f("SRC0");
            if s0 < 256 {
                return Err("v_swap_b32: SRC0 is not a VGPR");
            }
            let (x, y) = (self.vreg(f("VDST")), self.vreg(s0 - 256));
            let (t, act) = (self.t(), self.act());
            self.line(&format!("uint {t} = {x}; {x} = select({act}, {y}, {x}); {y} = select({act}, {t}, {y});"));
            return Ok(());
        }
        if d.enc.name == "ENC_VOP3P" && !mix {
            return Err("VOP3P");
        }
        if d.variant != Variant::Plain && ext_encoding(d).is_none() {
            return Err("SDWA/DPP in this encoding");
        }
        self.dpp_enable = None;
        if name.contains("f64") || name.contains("_i64") || name.contains("_u64") || name.contains("_b64") {
            return self.valu64(d, name);
        }
        if f16 && !mix && !cmp && !matches!(name, "v_cvt_f32_f16" | "v_cvt_f16_f32" | "v_cvt_pkrtz_f16_f32" | "v_pack_b32_f16") {
            return self.valu16(d, name);
        }
        let m = Self::mods(d);
        let u = self.sources(d, &ins, src_f16)?;
        if let Some(rest) = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")) {
            return self.vopc(d, rest, name.starts_with("v_cmpx_"), &outs, &u, &m);
        }
        let dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::Null);
        let cur = match &dst {
            Dst::V(n) => self.vreg(*n),
            _ => "0u".into(),
        };
        let a = u.first().cloned().unwrap_or_default();
        let b = u.get(1).cloned().unwrap_or_default();
        let c = u.get(2).cloned().unwrap_or_default();
        let fs = |i: usize| Self::fsrc(&m, i, u.get(i).map(String::as_str).unwrap_or("0u"));
        let fr = |e: String| Self::fres(&m, &e);
        let wmask = if self.opt.wave64 { 63 } else { 31 };
        let res: String = match name {
            "v_mov_b32" | "v_mov_fed_b32" => a.clone(),
            "v_not_b32" => format!("~{a}"),
            "v_bfrev_b32" => format!("reversebits({a})"),
            "v_ffbh_u32" => format!("(({a}) == 0u ? 0xFFFFFFFFu : 31u - firstbithigh({a}))"),
            "v_ffbl_b32" => format!("(({a}) == 0u ? 0xFFFFFFFFu : firstbitlow({a}))"),
            "v_ffbh_i32" => format!("ffbh_i({a})"),
            "v_cvt_f32_i32" => fr(format!("(float)(int){a}")),
            "v_cvt_f32_u32" => fr(format!("(float){a}")),
            "v_cvt_u32_f32" => format!("cvt_u32({})", fs(0)),
            "v_cvt_i32_f32" => format!("(uint)cvt_i32({})", fs(0)),
            "v_cvt_rpi_i32_f32" => format!("(uint)cvt_i32(floor({} + 0.5f))", fs(0)),
            "v_cvt_flr_i32_f32" => format!("(uint)cvt_i32(floor({}))", fs(0)),
            // bits 3:0 as a signed 4-bit number, in sixteenths (-0.5 .. 0.4375); bits 31:4 ignored
            "v_cvt_off_f32_i4" => fr(format!("(float)((int)({a} << 28) >> 28) * 0.0625f")),
            "v_cvt_f32_ubyte0" => fr(format!("(float)({a} & 0xFFu)")),
            "v_cvt_f32_ubyte1" => fr(format!("(float)(({a} >> 8) & 0xFFu)")),
            "v_cvt_f32_ubyte2" => fr(format!("(float)(({a} >> 16) & 0xFFu)")),
            "v_cvt_f32_ubyte3" => fr(format!("(float)({a} >> 24)")),
            "v_cvt_f32_f16" => {
                let h = if m.opsel & 1 == 1 { format!("({a} >> 16)") } else { format!("({a} & 0xFFFFu)") };
                fr(format!("f16tof32({h})"))
            }
            "v_cvt_f16_f32" => {
                // the modifiers in f32 before the rounding: the same f16 (scaling by a power of
                // two is exact, and 0 and 1 are f16 values), except where the f16 is denormal
                let h = to_f16_rounded_expr(self.dynamic_f16_rm, &Self::out_mods(&m, &fs(0)));
                if m.opsel >> 3 & 1 == 1 {
                    format!("({cur} & 0xFFFFu) | ({h} << 16)")
                } else if d.variant == Variant::Sdwa {
                    h
                } else {
                    format!("({cur} & 0xFFFF0000u) | {h}")
                }
            }
            "v_cvt_pkrtz_f16_f32" => format!("f16_rtz({}) | (f16_rtz({}) << 16)", fs(0), fs(1)),
            "v_pack_b32_f16" => {
                let mut lo = if m.opsel & 1 == 1 { format!("({a} >> 16)") } else { format!("({a} & 0xFFFFu)") };
                if m.abs[0] {
                    lo = format!("({lo} & 0x7FFFu)");
                }
                if m.neg[0] {
                    lo = format!("({lo} ^ 0x8000u)");
                }
                let mut hi = if m.opsel & 2 == 2 { format!("({b} >> 16)") } else { format!("({b} & 0xFFFFu)") };
                if m.abs[1] {
                    hi = format!("({hi} & 0x7FFFu)");
                }
                if m.neg[1] {
                    hi = format!("({hi} ^ 0x8000u)");
                }
                format!("{lo} | ({hi} << 16)")
            }
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                let fv = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
                let (sel, hi2) = (fv("OP_SEL"), fv("OP_SEL_HI") | fv("OP_SEL_HI_2") << 2);
                let (neg, abs) = (fv("NEG"), fv("NEG_HI"));
                let src = |i: usize| -> String {
                    let raw = &u[i];
                    let mut s = if hi2 >> i & 1 == 1 {
                        if sel >> i & 1 == 1 {
                            format!("f16tof32({raw} >> 16)")
                        } else {
                            format!("f16tof32({raw} & 0xFFFFu)")
                        }
                    } else {
                        format!("asfloat({raw})")
                    };
                    if abs >> i & 1 == 1 {
                        s = format!("abs({s})");
                    }
                    if neg >> i & 1 == 1 {
                        s = format!("(-{s})");
                    }
                    s
                };
                let mut e = format!("mad({}, {}, {})", src(0), src(1), src(2));
                if fv("CLAMP") == 1 {
                    e = format!("saturate({e})");
                }
                match name {
                    "v_fma_mix_f32" => format!("asuint({e})"),
                    "v_fma_mixlo_f16" => format!("({cur} & 0xFFFF0000u) | {}", to_f16_expr(self.dynamic_f16_rm, &e)),
                    _ => format!("({cur} & 0xFFFFu) | ({} << 16)", to_f16_expr(self.dynamic_f16_rm, &e)),
                }
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => fr(format!("rcp({})", fs(0))),
            "v_rsq_f32" => fr(format!("rsqrt({})", fs(0))),
            "v_sqrt_f32" => fr(format!("sqrt({})", fs(0))),
            "v_exp_f32" => fr(format!("exp2({})", fs(0))),
            "v_log_f32" => fr(format!("log2({})", fs(0))),
            "v_sin_f32" => fr(format!("sin({} * 6.2831853f)", fs(0))),
            "v_cos_f32" => fr(format!("cos({} * 6.2831853f)", fs(0))),
            "v_fract_f32" => fr(format!("fract_f({})", fs(0))),
            "v_trunc_f32" => fr(format!("trunc({})", fs(0))),
            "v_floor_f32" => fr(format!("floor({})", fs(0))),
            "v_ceil_f32" => fr(format!("ceil({})", fs(0))),
            "v_rndne_f32" => fr(format!("round({})", fs(0))),
            "v_frexp_mant_f32" => fr(format!("frexp_mant({})", fs(0))),
            "v_frexp_exp_i32_f32" if self.track_frexp_denorm => {
                format!("(uint)frexp_exp_f32({a}, {}, ucl_frexp_f32_denorm)", fs(0))
            }
            "v_frexp_exp_i32_f32" => format!("(uint)frexp_exp({})", fs(0)),
            "v_ldexp_f32" => fr(format!("ldexp_f({}, (int){b})", fs(0))),
            "v_add_f32" => fr(format!("{} + {}", fs(0), fs(1))),
            "v_sub_f32" => fr(format!("{} - {}", fs(0), fs(1))),
            "v_subrev_f32" => fr(format!("{} - {}", fs(1), fs(0))),
            "v_mul_f32" => fr(format!("{} * {}", fs(0), fs(1))),
            "v_mul_legacy_f32" => fr(format!("mul_legacy({}, {})", fs(0), fs(1))),
            "v_mullit_f32" => fr(format!("mullit({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_min_f32" => fr(format!("min({}, {})", fs(0), fs(1))),
            "v_max_f32" => fr(format!("max({}, {})", fs(0), fs(1))),
            "v_fmac_f32" => fr(format!("mad({}, {}, asfloat({cur}))", fs(0), fs(1))),
            "v_mac_f32" => fr(format!("mad_nf({}, {}, asfloat({cur}))", fs(0), fs(1))),
            "v_fmac_legacy_f32" => fr(format!("fma_legacy({}, {}, asfloat({cur}))", fs(0), fs(1))),
            "v_fma_f32" => fr(format!("mad({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_mad_f32" => fr(format!("mad_nf({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_fma_legacy_f32" => fr(format!("fma_legacy({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_fmamk_f32" => fr(format!("mad({}, asfloat({b}), {})", fs(0), fs(2))),
            "v_fmaak_f32" => fr(format!("mad({}, {}, asfloat({c}))", fs(0), fs(1))),
            "v_madmk_f32" => fr(format!("mad_nf({}, asfloat({b}), {})", fs(0), fs(2))),
            "v_madak_f32" => fr(format!("mad_nf({}, {}, asfloat({c}))", fs(0), fs(1))),
            "v_min3_f32" => fr(format!("min(min({}, {}), {})", fs(0), fs(1), fs(2))),
            "v_max3_f32" => fr(format!("max(max({}, {}), {})", fs(0), fs(1), fs(2))),
            "v_med3_f32" => fr(format!("med3f({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_cubeid_f32" => fr(format!("cube_id({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_cubesc_f32" => fr(format!("cube_sc({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_cubetc_f32" => fr(format!("cube_tc({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_cubema_f32" => fr(format!("cube_ma({}, {}, {})", fs(0), fs(1), fs(2))),
            // integer clamp saturates (VOP3 only)
            "v_add_nc_u32" if m.clamp => format!("sat_u32((uint64_t){a} + (uint64_t){b})"),
            "v_sub_nc_u32" if m.clamp => format!("select({a} < {b}, 0u, {a} - {b})"),
            "v_subrev_nc_u32" if m.clamp => format!("select({b} < {a}, 0u, {b} - {a})"),
            "v_add_nc_u32" => format!("{a} + {b}"),
            "v_sub_nc_u32" => format!("{a} - {b}"),
            "v_subrev_nc_u32" => format!("{b} - {a}"),
            "v_mul_lo_u32" => format!("{a} * {b}"),
            "v_mul_hi_u32" => format!("mul_hi_u32({a}, {b})"),
            "v_mul_hi_i32" => format!("(uint)(((int64_t)(int){a} * (int64_t)(int){b}) >> 32)"),
            "v_mul_u32_u24" => format!("({a} & 0xFFFFFFu) * ({b} & 0xFFFFFFu)"),
            "v_mul_hi_u32_u24" => format!("(uint)(((uint64_t)({a} & 0xFFFFFFu) * (uint64_t)({b} & 0xFFFFFFu)) >> 32)"),
            "v_mul_i32_i24" => format!("(uint)(i24({a}) * i24({b}))"),
            "v_mad_u32_u24" => format!("({a} & 0xFFFFFFu) * ({b} & 0xFFFFFFu) + {c}"),
            "v_mad_i32_i24" => format!("(uint)(i24({a}) * i24({b}) + (int){c})"),
            "v_and_b32" => format!("{a} & {b}"),
            "v_or_b32" => format!("{a} | {b}"),
            "v_xor_b32" => format!("{a} ^ {b}"),
            "v_xnor_b32" => format!("~({a} ^ {b})"),
            "v_lshlrev_b32" => format!("{b} << ({a} & 31u)"),
            "v_lshrrev_b32" => format!("{b} >> ({a} & 31u)"),
            "v_ashrrev_i32" => format!("(uint)((int){b} >> ({a} & 31u))"),
            // VOP3 abs / neg act on the sources' sign bit, as on a float (RDNA2, AnyPS5#25964)
            "v_lshl_add_u32" | "v_add_lshl_u32" => {
                let sb = |i: usize, x: &str| -> String {
                    let mut x = x.to_string();
                    if m.abs[i] {
                        x = format!("({x} & 0x7FFFFFFFu)");
                    }
                    if m.neg[i] {
                        x = format!("({x} ^ 0x80000000u)");
                    }
                    x
                };
                let (sa, sbv, sc) = (sb(0, &a), sb(1, &b), sb(2, &c));
                if name == "v_lshl_add_u32" {
                    format!("({sa} << ({sbv} & 31u)) + {sc}")
                } else {
                    format!("({sa} + {sbv}) << ({sc} & 31u)")
                }
            }
            "v_lshl_or_b32" => format!("({a} << ({b} & 31u)) | {c}"),
            "v_and_or_b32" => format!("({a} & {b}) | {c}"),
            "v_or3_b32" => format!("{a} | {b} | {c}"),
            "v_xor3_b32" => format!("{a} ^ {b} ^ {c}"),
            "v_add3_u32" if m.clamp => format!("sat_u32((uint64_t){a} + (uint64_t){b} + (uint64_t){c})"),
            "v_add3_u32" => format!("{a} + {b} + {c}"),
            "v_xad_u32" => format!("({a} ^ {b}) + {c}"),
            "v_bfe_u32" => format!("bfe_u({a}, {b}, {c})"),
            "v_bfe_i32" => format!("(uint)bfe_i({a}, {b}, {c})"),
            "v_bfi_b32" => format!("({a} & {b}) | (~{a} & {c})"),
            "v_bfm_b32" => format!("select(({a} & 31u) == 0u, 0u, 0xFFFFFFFFu >> (32u - ({a} & 31u))) << ({b} & 31u)"),
            "v_bcnt_u32_b32" => format!("countbits({a}) + {b}"),
            "v_perm_b32" => format!("perm_b32({a}, {b}, {c})"),
            // abs / neg on the sources' sign bit (RDNA2, AnyPS5#25799: on src1 it reaches the result)
            "v_alignbit_b32" | "v_alignbyte_b32" => {
                let sb = |i: usize, x: &str| -> String {
                    let mut x = x.to_string();
                    if m.abs[i] {
                        x = format!("({x} & 0x7FFFFFFFu)");
                    }
                    if m.neg[i] {
                        x = format!("({x} ^ 0x80000000u)");
                    }
                    x
                };
                let (sa, sbv, sc) = (sb(0, &a), sb(1, &b), sb(2, &c));
                if name == "v_alignbit_b32" {
                    format!("alignbit({sa}, {sbv}, {sc})")
                } else {
                    format!("alignbit({sa}, {sbv}, ({sc} & 3u) * 8u)")
                }
            }
            "v_min_u32" => format!("min({a}, {b})"),
            "v_max_u32" => format!("max({a}, {b})"),
            "v_min_i32" => format!("(uint)min((int){a}, (int){b})"),
            "v_max_i32" => format!("(uint)max((int){a}, (int){b})"),
            "v_min3_u32" => format!("min(min({a}, {b}), {c})"),
            "v_max3_u32" => format!("max(max({a}, {b}), {c})"),
            "v_med3_u32" => format!("med3u({a}, {b}, {c})"),
            "v_min3_i32" => format!("(uint)min(min((int){a}, (int){b}), (int){c})"),
            "v_max3_i32" => format!("(uint)max(max((int){a}, (int){b}), (int){c})"),
            "v_med3_i32" => format!("(uint)med3i((int){a}, (int){b}, (int){c})"),
            "v_sad_u32" => format!("(max({a}, {b}) - min({a}, {b})) + {c}"),
            "v_sad_u8" => format!("sad_u8({a}, {b}) + {c}"),
            "v_sad_hi_u8" => format!("(sad_u8({a}, {b}) << 16) + {c}"),
            "v_sad_u16" => format!("absd16({a}, {b}, 0u) + absd16({a}, {b}, 16u) + {c}"),
            "v_msad_u8" => format!("msad_u8({a}, {b}) + {c}"),
            "v_lerp_u8" => format!("lerp_u8({a}, {b}, {c})"),
            "v_add_nc_i32" if m.clamp => format!("sat_i32((int64_t)(int){a} + (int64_t)(int){b})"),
            "v_sub_nc_i32" if m.clamp => format!("sat_i32((int64_t)(int){a} - (int64_t)(int){b})"),
            "v_add_nc_i32" => format!("{a} + {b}"),
            "v_sub_nc_i32" => format!("{a} - {b}"),
            "v_mad_u32_u16" => format!("(({a} >> {}u) & 0xFFFFu) * (({b} >> {}u) & 0xFFFFu) + {c}", 16 * (m.opsel & 1), 8 * (m.opsel & 2)),
            "v_mad_i32_i16" => format!(
                "(uint)((((int)(({a} >> {}u) << 16)) >> 16) * (((int)(({b} >> {}u) << 16)) >> 16) + (int){c})",
                16 * (m.opsel & 1),
                8 * (m.opsel & 2)
            ),
            "v_cvt_pk_u16_u32" => format!("min({a}, 0xFFFFu) | (min({b}, 0xFFFFu) << 16)"),
            "v_cvt_pk_i16_i32" => format!("((uint)clamp((int){a}, -32768, 32767) & 0xFFFFu) | (((uint)clamp((int){b}, -32768, 32767) & 0xFFFFu) << 16)"),
            "v_cvt_pknorm_i16_f32" => format!("(cvt_norm_i16_f32({}) | (cvt_norm_i16_f32({}) << 16))", fs(0), fs(1)),
            "v_cvt_pknorm_u16_f32" => format!("(uint)round(saturate({}) * 65535.0f) | ((uint)round(saturate({}) * 65535.0f) << 16)", fs(0), fs(1)),
            // packed f16 sources: op_sel[0]/[1] pick each source's half; result fills all 32 bits
            "v_cvt_pknorm_i16_f16" | "v_cvt_pknorm_u16_f16" => {
                let hb = |i: usize| {
                    let s = u.get(i).map(String::as_str).unwrap_or("0u");
                    let mut s = if m.opsel >> i & 1 == 1 { format!("({s} >> 16)") } else { format!("({s} & 0xFFFFu)") };
                    if m.abs[i] {
                        s = format!("({s} & 0x7FFFu)");
                    }
                    if m.neg[i] {
                        s = format!("({s} ^ 0x8000u)");
                    }
                    s
                };
                if name == "v_cvt_pknorm_i16_f16" {
                    format!("(cvt_norm_i16_f16({}) | (cvt_norm_i16_f16({}) << 16))", hb(0), hb(1))
                } else {
                    format!("(cvt_norm_u16_f16({}) | (cvt_norm_u16_f16({}) << 16))", hb(0), hb(1))
                }
            }
            "v_mul_hi_i32_i24" => format!("(uint)(((int64_t)i24({a}) * (int64_t)i24({b})) >> 32)"),
            "v_sat_pk_u8_i16" => format!("(uint)clamp(((int)({a} << 16)) >> 16, 0, 255) | ((uint)clamp((int){a} >> 16, 0, 255) << 8)"),
            "v_div_fmas_f32" => fr(format!("mad({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_div_fixup_f32" => fr(format!("div_fixup({}, {}, {})", fs(0), fs(1), fs(2))),
            "v_cvt_pk_u8_f32" => format!(
                "({c} & ~(0xFFu << (8u * ({b} & 3u)))) | (((uint)clamp(round({}), 0.0f, 255.0f)) << (8u * ({b} & 3u)))",
                fs(0)
            ),
            "v_mbcnt_lo_u32_b32" => format!("countbits({a} & lanemask_lt_lo()) + {b}"),
            "v_mbcnt_hi_u32_b32" => format!("countbits({a} & lanemask_lt_hi()) + {b}"),
            "v_cndmask_b32" => {
                let (l, h) = u.get(2).ok_or("mask")?.split_once('|').ok_or("mask")?;
                let bit = self.lane_of(l, h);
                format!("select({bit}, {b}, {a})")
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                // lane i of each row reads lane sel[i] of the same / the other row (32-lane halves)
                let (fi, bound) = (m.opsel & 1 == 1, m.opsel & 2 == 2);
                let t = self.t();
                let other = if name == "v_permlanex16_b32" { "^ 16u" } else { "" };
                self.line(&format!(
                    "uint {t}_n = (select((lane_id & 15u) < 8u, {b}, {c}) >> (4u * (lane_id & 7u))) & 15u;"
                ));
                self.line(&format!("uint {t}_l = (lane_id & ~31u) | (((lane_id & 16u) {other}) & 16u) | {t}_n;"));
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                self.line(&format!("bool {t}_ok = or({fi}, lanebit_at({el}, {eh}, {t}_l));"));
                let rla = self.rla_half_fn();
                self.line(&format!("uint {t} = {rla}({a}, {t}_l);"));
                if bound {
                    format!("select({t}_ok, {t}, 0u)")
                } else {
                    format!("select({t}_ok, {t}, {cur})")
                }
            }
            "v_readfirstlane_b32" => {
                let (el, eh) = (self.sreg(126), self.sreg(127));
                let eh = if self.opt.wave64 { eh } else { "0u".into() };
                let t = self.t();
                let rla = self.rla_uniform_fn();
                // (a live lane of EXEC where there is one: `first_lane_live`)
                self.line(&format!("uint {t} = {rla}({a}, first_lane_live({el}, {eh}));"));
                self.write32(&dst, &t);
                return Ok(());
            }
            "v_readlane_b32" => {
                let t = self.t();
                // the end of a compiler whole-wave reduction (`graphics_reductions`)
                if let Some(red) = self.reductions.reads.get(&d.pc).copied() {
                    let scope = if red.scope == super::super::ReductionScope::Whole64 { "64" } else { "" };
                    self.line(&format!("uint {t} = ucl_red{scope}_{}(ucl_seed_{:x});", red.op, red.seed));
                    self.write32(&Dst::V(red.accum), &t);
                    self.write32(&dst, &t);
                    return Ok(());
                }
                let rla = self.rla_uniform_fn();
                let read = format!("{rla}({a}, {b} & {wmask}u)");
                // VS / PS (`upper_lanes`): replace absent upper lanes with known values (wave64);
                // read a spill slot from its shadow when its physical lane was not launched
                let slot = super::super::upper_lanes::slot_for(d, self.opt.wave64);
                match (self.upper.as_ref().and_then(|u| u.reads.get(&d.pc)).copied(), slot) {
                    (Some(Read::Const(c)), Some(_)) => self.line(&format!("uint {t} = {c:#010x}u; if (!ucl_hw32) {t} = {read};")),
                    (Some(Read::Const(c)), None) => {
                        self.line(&format!("uint {t} = {read};"));
                        self.line(&format!("{t} = select(and(ucl_hw32, ({b} & 63u) >= 32u), {c:#010x}u, {t});"));
                    }
                    (Some(Read::Shadow), Some((v, l))) if l < 32 => self.line(&format!("uint {t} = ucl_sh{v}_{l};")),
                    (Some(Read::Shadow), Some((v, l))) => {
                        self.line(&format!("uint {t} = ucl_sh{v}_{l};"));
                        self.line(&format!("if (lanebit_at(ucl_present.x, ucl_present.y, {l}u)) {t} = {read};"));
                    }
                    _ => self.line(&format!("uint {t} = {read};")),
                }
                self.write32(&dst, &t);
                return Ok(());
            }
            "v_writelane_b32" => {
                // ignores EXEC
                if let Dst::V(n) = &dst {
                    let v = self.vreg(*n);
                    self.line(&format!("if (lane_id == ({b} & {wmask}u)) {v} = {a};"));
                    // a spill slot some read takes from its shadow (`upper_lanes`)
                    let slot = super::super::upper_lanes::slot_for(d, self.opt.wave64).filter(|s| self.upper.as_ref().is_some_and(|u| u.shadows.contains(s)));
                    if let Some((v, l)) = slot {
                        self.line(&format!("ucl_sh{v}_{l} = {a};"));
                    }
                }
                return Ok(());
            }
            "v_div_scale_f32" => {
                // no pre-scaling (the quotient sequence still gives a/b; only extreme ranges lose
                // precision): src0 unchanged, VCC 0 = no post-scale in v_div_fmas
                let sdst = outs.get(1).map(|o| Self::dst_of(d, o)).unwrap_or(Dst::S(106));
                self.write_mask(&sdst, "false");
                let r = format!("asuint({})", fs(0));
                self.vwrite(d, &dst, &r);
                return Ok(());
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" => {
                let (x, y) = if name == "v_subrev_co_u32" { (b.clone(), a.clone()) } else { (a.clone(), b.clone()) };
                let t = self.t();
                let carry = if name == "v_add_co_u32" {
                    self.line(&format!("uint {t} = {x} + {y};"));
                    format!("{t} < {x}")
                } else {
                    self.line(&format!("uint {t} = {x} - {y};"));
                    format!("{y} > {x}")
                };
                let sdst = outs.get(1).map(|o| Self::dst_of(d, o)).unwrap_or(Dst::S(106));
                self.write_mask(&sdst, &carry);
                self.vwrite(d, &dst, &t);
                return Ok(());
            }
            "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                let (l, h) = u.get(2).ok_or("mask")?.split_once('|').ok_or("mask")?;
                let cin = format!("(uint)({})", self.lane_of(l, h));
                let (x, y) = if name == "v_subrev_co_ci_u32" { (b.clone(), a.clone()) } else { (a.clone(), b.clone()) };
                let t = self.t();
                if name == "v_add_co_ci_u32" {
                    self.line(&format!("uint64_t {t}w = (uint64_t){x} + (uint64_t){y} + (uint64_t){cin};"));
                } else {
                    self.line(&format!("uint64_t {t}w = (uint64_t){x} - (uint64_t){y} - (uint64_t){cin};"));
                }
                self.line(&format!("uint {t} = (uint){t}w;"));
                let sdst = outs.get(1).map(|o| Self::dst_of(d, o)).unwrap_or(Dst::S(106));
                self.write_mask(&sdst, &format!("({t}w >> 32) != 0ull"));
                self.vwrite(d, &dst, &t);
                return Ok(());
            }
            _ => return Err("VALU"),
        };
        // the value straight into the write (a named temporary is one more local per
        // instruction – tens of thousands on big programs at -O0)
        self.vwrite(d, &dst, &format!("({res})"));
        Ok(())
    }

    fn vopc(&mut self, d: &Decoded, rest: &str, cmpx: bool, outs: &[&Operand], u: &[String], m: &Mods) -> Result<(), &'static str> {
        let (op, ty) = rest.rsplit_once('_').ok_or("VOPC")?;
        if u.len() < 2 {
            return Err("VOPC");
        }
        let (mut ua, mut ub) = (u[0].clone(), u[1].clone());
        let half = |i: u64, s: &str| if m.opsel >> i & 1 == 1 { format!("(({s}) >> 16)") } else { format!("(({s}) & 0xFFFFu)") };
        let ty = match ty {
            "f16" => {
                // compare in f32: exact for every f16 value (class keeps the f16 view)
                if op == "class" {
                    let (mut h, c) = (half(0, &ua), ub.clone());
                    if m.abs[0] {
                        h = format!("({h} & 0x7FFFu)");
                    }
                    if m.neg[0] {
                        h = format!("({h} ^ 0x8000u)");
                    }
                    let cond = format!("((({c}) >> fclass16({h})) & 1u) != 0u");
                    return self.vopc_write(d, cmpx, outs, &cond);
                }
                ua = format!("asuint(f16tof32({}))", half(0, &ua));
                ub = format!("asuint(f16tof32({}))", half(1, &ub));
                "f32"
            }
            "u16" => {
                ua = half(0, &ua);
                ub = half(1, &ub);
                "u32"
            }
            "i16" => {
                ua = format!("(uint)(((int)({} << 16)) >> 16)", half(0, &ua));
                ub = format!("(uint)(((int)({} << 16)) >> 16)", half(1, &ub));
                "i32"
            }
            t => t,
        };
        let cond = match ty {
            "f32" => {
                let (a, b) = (Self::fsrc(m, 0, &ua), Self::fsrc(m, 1, &ub));
                match op {
                    "class" => format!("((({ub}) >> fclass({a})) & 1u) != 0u"),
                    _ => float_compare(op, &a, &b, "isnan").ok_or("VOPC f32")?,
                }
            }
            "i32" | "u32" => {
                let (a, b) = if ty == "i32" { (format!("(int){ua}"), format!("(int){ub}")) } else { (ua.clone(), ub.clone()) };
                match op {
                    "f" => "false".to_string(),
                    "lt" => format!("{a} < {b}"),
                    "eq" => format!("{a} == {b}"),
                    "le" => format!("{a} <= {b}"),
                    "gt" => format!("{a} > {b}"),
                    "ne" | "lg" => format!("{a} != {b}"),
                    "ge" => format!("{a} >= {b}"),
                    "t" | "tru" => "true".to_string(),
                    _ => return Err("VOPC int"),
                }
            }
            _ => return Err("VOPC type"),
        };
        self.vopc_write(d, cmpx, outs, &cond)
    }

    /// Destination of a compare: VCC / SDST (SDWA SD) / EXEC (cmpx).
    fn vopc_write(&mut self, d: &Decoded, cmpx: bool, outs: &[&Operand], cond: &str) -> Result<(), &'static str> {
        let mut dst = outs.first().map(|o| Self::dst_of(d, o)).unwrap_or(Dst::S(106));
        if d.variant == Variant::Sdwa {
            // SDWA compares write VCC unless SD selects SDST
            if let Some(e) = ext_encoding(d) {
                if rdna2::field_value(e, &d.words, "SD") == Some(1) {
                    let sd = rdna2::field_value(e, &d.words, "SDST").unwrap_or(106);
                    dst = if sd == 125 { Dst::Null } else { Dst::S(sd) };
                }
            }
        }
        if cmpx {
            dst = Dst::S(126);
        }
        self.write_mask(&dst, cond);
        Ok(())
    }
}

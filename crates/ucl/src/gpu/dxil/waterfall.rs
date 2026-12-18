//! De-scalarize RDNA2 bindless descriptor (`T#`, `S#`, `V#`, 64-bit address)
//! waterfall self-loops — including nested 2-level (`S# x T#`) waterfalls and
//! both Wave32 and Wave64 encodings — into single-pass SM 6.6
//! `NonUniformResourceIndex` lookups.
//!
//! RDNA2 hardware requires `SMEM` / `MIMG` / `MUBUF` SGPR descriptors and
//! offsets to be wave-uniform, so console shaders wrap per-lane VGPR indices or
//! descriptors in an equivalence-class partition loop:
//! ```text
//! loop:
//!   v_readfirstlane_b32 s[s0], v[v0]               ; 1, 2, or 4 dwords
//!   v_cmp_eq_u32        vcc, s[s0], v[v0]          ; (or v_cmp_eq_u64 + s_and)
//!   s_and_saveexec_b32  s[iter], vcc               ; (or _b64 in wave64)
//!   ... (pure address SALU + s_load* + image_*/buffer_load*/global_load*) ...
//!   s_andn2_b32         exec, s[iter], exec        ; (or s_xor_b32/b64)
//!   s_cbranch_execnz    loop
//! fallthrough:
//!   s_mov_b32           exec, s[save]              ; (or overwrites exec without reading it)
//! ```
//! Also recognizes RDNA2 `V_CMPX_EQ_{U32,I32,U64,I64}` waterfalls (common in Pixel Shaders),
//! where `V_CMPX` narrows `EXEC` in place with either an in-loop `s_mov s[iter], exec` +
//! `s_andn2/s_xor exec, s[iter], exec` footer, or a pre-loop `s_rem` proven equal to `EXEC`
//! on every non-backedge entry + 2-instruction `s_andn2/s_xor` + `s_mov` footer.
//! Because UCL's Direct DXIL backend represents SGPRs as per-lane SSA values and
//! already lowers heap memory windows, textures, and samplers with
//! `NonUniformResourceIndex`, a pure read-only waterfall loop whose seeded and
//! derived SGPRs are dead at `fallthrough` can be collapsed into straight-line
//! code by seeding `s[s_k] = select(act, v[v_k], 0)` before the body executes.
//! After collapsing an inner loop, trivial single-predecessor jump chains around
//! the collapsed block are merged so an enclosing outer waterfall loop becomes a
//! self-loop and collapses on the next pass.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::gpu::rdna2::{self, Decoded, Variant};

use super::cfg::{Cfg, Term};
use super::lower::ext_encoding;

const VCC_LO: u64 = 106;
const M0_REG: u64 = 124;
const EXEC_LO: u64 = 126;
const EXEC_HI: u64 = 127;
const SCC_REG: u64 = 200;

/// Per-PC SGPR seeds `(sgpr, vgpr)` injected right before the first body
/// instruction of a collapsed waterfall loop (`s[sgpr] = select(act, v[vgpr], 0)`).
pub type WaterfallSeeds = BTreeMap<u64, Vec<(u64, u64)>>;

#[cfg(test)]
std::thread_local! {
    /// Thread-local test switch for differential GPU tests (collapsed vs uncollapsed)
    /// without mutating process-global environment variables under `--test-threads`.
    pub(crate) static NO_WATERFALL_COLLAPSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn field(d: &Decoded, name: &str) -> Option<u64> {
    rdna2::field_value(d.enc, &d.words, name)
}

fn is_noop(name: &str, coherent_images: bool) -> bool {
    if name == "S_WAITCNT_VSCNT" && coherent_images {
        return false;
    }
    matches!(
        name,
        "S_NOP"
            | "V_NOP"
            | "S_WAITCNT"
            | "S_WAITCNT_VSCNT"
            | "S_WAITCNT_VMCNT"
            | "S_WAITCNT_LGKMCNT"
            | "S_WAITCNT_EXPCNT"
            | "S_WAITCNT_DEPCTR"
            | "S_CLAUSE"
    )
}

fn smem_load_dwords(name: &str) -> Option<u64> {
    match name {
        "S_LOAD_DWORD" | "S_BUFFER_LOAD_DWORD" => Some(1),
        "S_LOAD_DWORDX2" | "S_BUFFER_LOAD_DWORDX2" => Some(2),
        "S_LOAD_DWORDX4" | "S_BUFFER_LOAD_DWORDX4" => Some(4),
        "S_LOAD_DWORDX8" | "S_BUFFER_LOAD_DWORDX8" => Some(8),
        "S_LOAD_DWORDX16" | "S_BUFFER_LOAD_DWORDX16" => Some(16),
        _ => None,
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ScalarSet {
    regs: u128,
    scc: bool,
}

impl ScalarSet {
    fn insert(&mut self, r: u64) {
        if r == SCC_REG {
            self.scc = true;
        } else if r < 128 {
            self.regs |= 1u128 << r;
        }
    }

    fn contains(&self, r: u64) -> bool {
        if r == SCC_REG {
            self.scc
        } else if r < 128 {
            (self.regs >> r) & 1 != 0
        } else {
            false
        }
    }

    fn union_with(&mut self, other: ScalarSet) {
        self.regs |= other.regs;
        self.scc |= other.scc;
    }

    fn difference(self, kill: ScalarSet) -> ScalarSet {
        ScalarSet { regs: self.regs & !kill.regs, scc: self.scc && !kill.scc }
    }
}

fn push_special_src(r: &mut Vec<u64>, code: u64, wave64: bool) {
    match code {
        251 => {
            r.push(VCC_LO);
            if wave64 {
                r.push(VCC_LO + 1);
            }
        }
        252 => {
            r.push(EXEC_LO);
            if wave64 {
                r.push(EXEC_HI);
            }
        }
        253 => r.push(SCC_REG),
        _ => {}
    }
}

/// Conservative scalar register uses and unconditional kills `(uses, defs)` for `d`
/// over SGPRs (`0..128`) and `SCC` (`200`). Never under-approximates uses and never
/// over-approximates kills (e.g. wave32 VALU mask writers and `SAVEEXEC`/`WREXEC`
/// only kill the low SGPR; `S_CMOV_*` and RMW SALU do not unconditionally kill their
/// destination; `S_MOVREL*` conservatively reads all SGPRs `0..106` and kills none).
fn scalar_uses_defs(d: &Decoded, wave64: bool) -> (Vec<u64>, Vec<u64>) {
    let name = d.inst.name;
    if name.starts_with("S_MOVREL") {
        return ((0..106u64).collect(), Vec::new());
    }
    let (mut r, mut w) = (Vec::new(), Vec::new());

    if d.enc.name == "ENC_SMEM" {
        if let Some(n) = smem_load_dwords(name) {
            if let Some(sbase) = field(d, "SBASE") {
                let sb = sbase * rdna2::register_scale("SBASE");
                let base_w = if name.starts_with("S_BUFFER_") { 4 } else { 2 };
                r.extend(sb..(sb + base_w).min(128));
            }
            if let Some(soff) = field(d, "SOFFSET") {
                if soff < 128 && soff != 125 {
                    r.push(soff);
                } else {
                    push_special_src(&mut r, soff, wave64);
                }
            }
            if let Some(sdata) = field(d, "SDATA") {
                w.extend(sdata..(sdata + n).min(128));
            }
            return (r, w);
        }
    }

    let cond_write = name.starts_with("S_CMOV");
    let rmw_dst = matches!(
        name,
        "S_ADDK_I32" | "S_MULK_I32" | "S_BITSET0_B32" | "S_BITSET1_B32" | "S_BITSET0_B64" | "S_BITSET1_B64"
    );
    let sdwa_sdst = d.variant == Variant::Sdwa
        && !name.starts_with("V_CMPX_")
        && ext_encoding(d).is_some_and(|e| e.field("SD").is_some() && rdna2::field_value(e, &d.words, "SD").unwrap_or(0) == 1);

    for o in d.ienc.operands {
        if o.implicit || o.field.is_none() {
            if o.ty.contains("VCC") {
                // VOPC SDWA with SD=1 redirects the mask write to SDST instead of VCC.
                if o.output && sdwa_sdst {
                    continue;
                }
                let dst = if o.output { &mut w } else { &mut r };
                dst.push(VCC_LO);
                if wave64 || !o.output {
                    dst.push(VCC_LO + 1);
                }
            } else if o.ty.contains("SCC") {
                let dst = if o.output { &mut w } else { &mut r };
                dst.push(SCC_REG);
            } else if o.ty.contains("EXEC") {
                let dst = if o.output { &mut w } else { &mut r };
                dst.push(EXEC_LO);
                if wave64 || !o.output {
                    dst.push(EXEC_HI);
                }
            } else if o.ty.contains("M0") {
                // FLAT global/scratch instructions list implicit M0 only for direct-to-LDS (`LDS=1`).
                if matches!(d.enc.name, "ENC_FLAT_GLBL" | "ENC_FLAT_SCRATCH") && field(d, "LDS").unwrap_or(0) == 0 {
                    continue;
                }
                let dst = if o.output { &mut w } else { &mut r };
                dst.push(M0_REG);
            }
            continue;
        }
        let Some(f) = o.field else { continue };
        if f == "LITERAL" {
            continue;
        }
        if o.ty != "OPR_SMEM_OFFSET" && !["SREG", "SSRC", "SDST", "OPR_SRC"].iter().any(|k| o.ty.contains(k)) {
            continue;
        }
        if f == "SRC0" && d.variant != Variant::Plain {
            continue;
        }
        let Some(raw) = field(d, f) else { continue };
        let v = raw * rdna2::register_scale(f);
        if matches!(v, 251..=253) && o.input {
            push_special_src(&mut r, v, wave64);
            continue;
        }
        if v > 127 || v == 125 || (f == "SADDR" && v == 0x7F && matches!(d.enc.name, "ENC_FLAT_GLBL" | "ENC_FLAT_SCRATCH")) {
            continue;
        }
        let n = (o.size as u64).div_ceil(32).max(1);
        let wave32_low_only = !wave64
            && o.output
            && o.size == 64
            && (!name.starts_with("S_") || name.contains("SAVEEXEC") || name.contains("WREXEC"));
        let def_n = if wave32_low_only { 1 } else { n };
        if o.input || (o.output && (cond_write || rmw_dst)) {
            r.extend(v..(v + n).min(128));
        }
        if o.output && !cond_write {
            w.extend(v..(v + def_n).min(128));
        }
    }

    if d.variant == Variant::Sdwa {
        if let Some(e) = ext_encoding(d) {
            let fv = |n: &str| rdna2::field_value(e, &d.words, n).unwrap_or(0);
            for (s, src) in [("S0", "VSRC0"), ("S1", "VSRC1")] {
                if e.field(src).is_some() && fv(s) == 1 {
                    match fv(src) {
                        code @ 0..=127 if code != 125 => r.push(code),
                        code @ 251..=253 => push_special_src(&mut r, code, wave64),
                        _ => {}
                    }
                }
            }
            if sdwa_sdst {
                let sd = fv("SDST");
                if sd < 128 && sd != 125 {
                    w.push(sd);
                    if wave64 && sd + 1 < 128 {
                        w.push(sd + 1);
                    }
                }
            }
        }
    }

    match name {
        "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" => {
            r.push(VCC_LO);
            if wave64 {
                r.push(VCC_LO + 1);
            }
        }
        "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => r.push(SCC_REG),
        "S_CBRANCH_EXECZ" | "S_CBRANCH_EXECNZ" => {
            r.push(EXEC_LO);
            if wave64 {
                r.push(EXEC_HI);
            }
        }
        _ => {}
    }
    (r, w)
}

/// Backward dataflow liveness of scalar regs (`0..128`) + `SCC` (`200`) at each block's entry,
/// accounting for any pre-existing `seeds` attached to instructions in earlier collapse passes.
fn scalar_live_in(cfg: &Cfg, seeds: &WaterfallSeeds, wave64: bool) -> Vec<ScalarSet> {
    let n = cfg.blocks.len();
    let mut use_b = vec![ScalarSet::default(); n];
    let mut def_b = vec![ScalarSet::default(); n];
    for &b in &cfg.rpo {
        let blk = &cfg.blocks[b];
        for &idx in &blk.insts {
            let d = &cfg.insts[idx];
            if let Some(list) = seeds.get(&d.pc) {
                for &(sb, _) in list {
                    def_b[b].insert(sb);
                }
            }
            let (uses, defs) = scalar_uses_defs(d, wave64);
            for u in uses {
                if !def_b[b].contains(u) {
                    use_b[b].insert(u);
                }
            }
            for df in defs {
                def_b[b].insert(df);
            }
        }
        if let Term::Cond(br, _, _) = blk.term {
            let (uses, defs) = scalar_uses_defs(&cfg.insts[br], wave64);
            for u in uses {
                if !def_b[b].contains(u) {
                    use_b[b].insert(u);
                }
            }
            for df in defs {
                def_b[b].insert(df);
            }
        }
    }
    let mut live_in = vec![ScalarSet::default(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in cfg.rpo.iter().rev() {
            let mut out = ScalarSet::default();
            match cfg.blocks[b].term {
                Term::Jump(t) => out.union_with(live_in[t]),
                Term::Cond(_, t, f) => {
                    out.union_with(live_in[t]);
                    out.union_with(live_in[f]);
                }
                Term::End => {}
            }
            let mut new_in = use_b[b];
            new_in.union_with(out.difference(def_b[b]));
            if new_in != live_in[b] {
                live_in[b] = new_in;
                changed = true;
            }
        }
    }
    live_in
}

fn reg_span(base: u64, width: u64) -> impl Iterator<Item = u64> {
    base..(base + width)
}

fn is_valid_mask_reg(r: u64, wave64: bool) -> bool {
    r == VCC_LO || (r < 104 && (!wave64 || r + 1 < 104))
}

fn vop3_has_mods(d: &Decoded) -> bool {
    d.enc.name != "ENC_VOPC"
        && (field(d, "ABS").unwrap_or(0) != 0
            || field(d, "NEG").unwrap_or(0) != 0
            || field(d, "CLAMP").unwrap_or(0) != 0
            || field(d, "OMOD").unwrap_or(0) != 0)
}

/// Match `V_CMP_EQ_{U32,I32}` comparing 32-bit SGPR `s` and 32-bit VGPR `v`.
/// Returns destination mask register (`VCC_LO` for VOPC or `SDST`/`VDST` for VOP3).
fn match_vcmp_eq_32(d: &Decoded, s: u64, v: u64, wave64: bool) -> Option<u64> {
    if !matches!(d.inst.name, "V_CMP_EQ_U32" | "V_CMP_EQ_I32") || d.variant != Variant::Plain || vop3_has_mods(d) {
        return None;
    }
    let s0 = field(d, "SRC0")?;
    let is_vopc = d.enc.name == "ENC_VOPC";
    let s1 = if is_vopc { field(d, "VSRC1")? } else { field(d, "SRC1")? };
    let matched = if is_vopc {
        s0 == s && s1 == v
    } else {
        (s0 == s && s1 == 256 + v) || (s1 == s && s0 == 256 + v)
    };
    if !matched {
        return None;
    }
    let dst = if is_vopc { VCC_LO } else { field(d, "SDST").or_else(|| field(d, "VDST"))? };
    is_valid_mask_reg(dst, wave64).then_some(dst)
}

/// Match `V_CMP_EQ_{U64,I64}` comparing 64-bit SGPR pair `s_base..s_base+1` and
/// 64-bit VGPR pair `v_base..v_base+1`.
fn match_vcmp_eq_64(d: &Decoded, s_base: u64, v_base: u64, wave64: bool) -> Option<u64> {
    if !matches!(d.inst.name, "V_CMP_EQ_U64" | "V_CMP_EQ_I64") || d.variant != Variant::Plain || vop3_has_mods(d) {
        return None;
    }
    let s0 = field(d, "SRC0")?;
    let is_vopc = d.enc.name == "ENC_VOPC";
    let s1 = if is_vopc { field(d, "VSRC1")? } else { field(d, "SRC1")? };
    let matched = if is_vopc {
        s0 == s_base && s1 == v_base
    } else {
        (s0 == s_base && s1 == 256 + v_base) || (s1 == s_base && s0 == 256 + v_base)
    };
    if !matched {
        return None;
    }
    let dst = if is_vopc { VCC_LO } else { field(d, "SDST").or_else(|| field(d, "VDST"))? };
    is_valid_mask_reg(dst, wave64).then_some(dst)
}

/// Match `V_CMPX_EQ_{U32,I32}` comparing 32-bit SGPR `s` and 32-bit VGPR `v`
/// (writes `EXEC` directly without modifying any general SGPR or `VCC`).
fn match_vcmpx_eq_32(d: &Decoded, s: u64, v: u64) -> bool {
    if !matches!(d.inst.name, "V_CMPX_EQ_U32" | "V_CMPX_EQ_I32") || d.variant != Variant::Plain || vop3_has_mods(d) {
        return false;
    }
    let Some(s0) = field(d, "SRC0") else { return false };
    let is_vopc = d.enc.name == "ENC_VOPC";
    let Some(s1) = (if is_vopc { field(d, "VSRC1") } else { field(d, "SRC1") }) else { return false };
    if is_vopc {
        s0 == s && s1 == v
    } else {
        (s0 == s && s1 == 256 + v) || (s1 == s && s0 == 256 + v)
    }
}

/// Match `V_CMPX_EQ_{U64,I64}` comparing 64-bit SGPR pair `s_base..s_base+1` and
/// 64-bit VGPR pair `v_base..v_base+1`.
fn match_vcmpx_eq_64(d: &Decoded, s_base: u64, v_base: u64) -> bool {
    if !matches!(d.inst.name, "V_CMPX_EQ_U64" | "V_CMPX_EQ_I64") || d.variant != Variant::Plain || vop3_has_mods(d) {
        return false;
    }
    let Some(s0) = field(d, "SRC0") else { return false };
    let is_vopc = d.enc.name == "ENC_VOPC";
    let Some(s1) = (if is_vopc { field(d, "VSRC1") } else { field(d, "SRC1") }) else { return false };
    if is_vopc {
        s0 == s_base && s1 == v_base
    } else {
        (s0 == s_base && s1 == 256 + v_base) || (s1 == s_base && s0 == 256 + v_base)
    }
}

/// True when `fallthrough` unconditionally overwrites `EXEC` without reading `EXEC` before
/// any instruction that observes `EXEC` (e.g. `s_mov_b32/b64 exec, s[save]`, an enclosing
/// outer waterfall's `s_andn2_b32/b64 exec, s[iter1], s[mask1]`, or an `s_load_dword*`/pure
/// SALU scheduled ahead of `s_mov exec, s[save]`).
fn fallthrough_overwrites_exec(cfg: &Cfg, fallthrough: usize, wave64: bool, coherent_images: bool) -> bool {
    let is_exec = |r: Option<u64>| matches!(r, Some(EXEC_LO) | Some(EXEC_HI) | Some(252));
    for &idx in &cfg.blocks[fallthrough].insts {
        let d = &cfg.insts[idx];
        if is_noop(d.inst.name, coherent_images) {
            continue;
        }
        if field(d, "SDST") == Some(EXEC_LO) {
            let s0 = field(d, "SSRC0");
            let s1 = field(d, "SSRC1");
            let mov_ok = if wave64 {
                d.inst.name == "S_MOV_B64"
            } else {
                matches!(d.inst.name, "S_MOV_B32" | "S_MOV_B64")
            };
            if mov_ok {
                return !is_exec(s0);
            }
            let bin_ok = if wave64 {
                matches!(d.inst.name, "S_ANDN2_B64" | "S_AND_B64" | "S_OR_B64" | "S_XOR_B64")
            } else {
                matches!(
                    d.inst.name,
                    "S_ANDN2_B32" | "S_ANDN2_B64" | "S_AND_B32" | "S_AND_B64" | "S_OR_B32" | "S_OR_B64" | "S_XOR_B32" | "S_XOR_B64"
                )
            };
            return bin_ok && !is_exec(s0) && !is_exec(s1);
        }
        let exec_independent = (d.enc.name == "ENC_SMEM" && smem_load_dwords(d.inst.name).is_some())
            || is_pure_salu_for_body(d.inst.name);
        if !exec_independent {
            return false;
        }
        let (uses, defs) = scalar_uses_defs(d, wave64);
        if uses.iter().chain(&defs).any(|&r| r == EXEC_LO || r == EXEC_HI) {
            return false;
        }
    }
    false
}

enum HeaderKind {
    /// Classic `V_CMP_EQ_*` + optional `S_AND` + `S_AND_SAVEEXEC` waterfall header.
    SaveExec { mask_reg: u64, iter_reg: u64 },
    /// RDNA2 `V_CMPX_EQ_*` waterfall header (narrows `EXEC` in place without `S_AND_SAVEEXEC`).
    /// `saved_in_header` is `Some(s_iter)` when `S_MOV s_iter, exec` appears before the first
    /// `V_CMPX_EQ_*` inside the loop; `None` when a pre-loop `s_rem` tracks remaining lanes.
    Cmpx { saved_in_header: Option<u64> },
}

struct ParsedHeader {
    /// Index in `active` where the body begins.
    body_start: usize,
    /// `(sgpr, vgpr)` pairs read via `V_READFIRSTLANE_B32` and equality-checked.
    rfls: Vec<(u64, u64)>,
    /// Header variant (`S_AND_SAVEEXEC` vs `V_CMPX_EQ_*`).
    kind: HeaderKind,
    /// All scalar temp registers clobbered by header compares / `s_and` / `s_and_saveexec` /
    /// `s_mov s_iter, exec` (excluding `rfls` SGPRs, which are seeded).
    header_temps: HashSet<u64>,
}

fn spans_overlap(a: u64, wa: u64, b: u64, wb: u64) -> bool {
    a < b + wb && b < a + wa
}

fn parse_header(cfg: &Cfg, active: &[usize], wave64: bool) -> Option<ParsedHeader> {
    let mask_w = if wave64 { 2 } else { 1 };
    let mov_name = if wave64 { "S_MOV_B64" } else { "S_MOV_B32" };
    let s_and_name = if wave64 { "S_AND_B64" } else { "S_AND_B32" };
    let saveexec_name = if wave64 { "S_AND_SAVEEXEC_B64" } else { "S_AND_SAVEEXEC_B32" };

    let mut rfls: Vec<(u64, u64)> = Vec::new();
    let mut covered: Vec<bool> = Vec::new();
    let mut pending_masks: Vec<u64> = Vec::new();
    let mut header_temps: HashSet<u64> = HashSet::new();
    let mut used_vcmp = false;
    let mut used_cmpx = false;
    let mut saved_in_header: Option<u64> = None;
    let mut best_cmpx: Option<ParsedHeader> = None;

    let overlaps_rfls = |rfls: &[(u64, u64)], base: u64, w: u64| {
        rfls.iter().any(|&(s, _)| s >= base && s < base + w)
    };
    let overlaps_pending = |pending: &[u64], base: u64, w: u64| {
        pending.iter().any(|&p| spans_overlap(base, w, p, mask_w))
    };

    for (pos, &idx) in active.iter().enumerate() {
        let d = &cfg.insts[idx];
        if d.inst.name == "V_READFIRSTLANE_B32" && d.variant == Variant::Plain && !vop3_has_mods(d) {
            if rfls.len() >= 8 {
                return best_cmpx;
            }
            let Some((sd, src)) = field(d, "VDST").zip(field(d, "SRC0")) else { return best_cmpx };
            if sd >= 104 || src < 256 {
                return best_cmpx;
            }
            if rfls.iter().any(|&(s, _)| s == sd)
                || overlaps_pending(&pending_masks, sd, 1)
                || saved_in_header.is_some_and(|si| spans_overlap(sd, 1, si, mask_w))
            {
                return best_cmpx;
            }
            rfls.push((sd, src - 256));
            covered.push(false);
        } else if d.inst.name == mov_name && field(d, "SSRC0") == Some(EXEC_LO) && !used_vcmp && !used_cmpx && saved_in_header.is_none() {
            let Some(sd) = field(d, "SDST") else { return None };
            if sd >= 104 || (wave64 && sd + 1 >= 104) || overlaps_rfls(&rfls, sd, mask_w) {
                return None;
            }
            saved_in_header = Some(sd);
            header_temps.extend(reg_span(sd, mask_w));
        } else if matches!(d.inst.name, "V_CMPX_EQ_U32" | "V_CMPX_EQ_I32") && !used_vcmp {
            let mut matched = None;
            for (k, &(s, v)) in rfls.iter().enumerate() {
                if !covered[k] && match_vcmpx_eq_32(d, s, v) {
                    matched = Some(k);
                    break;
                }
            }
            let Some(k) = matched else { return best_cmpx };
            covered[k] = true;
            used_cmpx = true;
            if covered.iter().all(|&c| c) {
                best_cmpx = Some(ParsedHeader {
                    body_start: pos + 1,
                    rfls: rfls.clone(),
                    kind: HeaderKind::Cmpx { saved_in_header },
                    header_temps: header_temps.clone(),
                });
            }
        } else if matches!(d.inst.name, "V_CMPX_EQ_U64" | "V_CMPX_EQ_I64") && !used_vcmp {
            let mut matched = None;
            'outer_x: for (k0, &(s0, v0)) in rfls.iter().enumerate() {
                if covered[k0] {
                    continue;
                }
                for (k1, &(s1, v1)) in rfls.iter().enumerate() {
                    if k1 != k0 && !covered[k1] && s1 == s0 + 1 && v1 == v0 + 1 && match_vcmpx_eq_64(d, s0, v0) {
                        matched = Some((k0, k1));
                        break 'outer_x;
                    }
                }
            }
            let Some((k0, k1)) = matched else { return best_cmpx };
            covered[k0] = true;
            covered[k1] = true;
            used_cmpx = true;
            if covered.iter().all(|&c| c) {
                best_cmpx = Some(ParsedHeader {
                    body_start: pos + 1,
                    rfls: rfls.clone(),
                    kind: HeaderKind::Cmpx { saved_in_header },
                    header_temps: header_temps.clone(),
                });
            }
        } else if matches!(d.inst.name, "V_CMP_EQ_U32" | "V_CMP_EQ_I32") && !used_cmpx && saved_in_header.is_none() {
            let mut matched = None;
            for (k, &(s, v)) in rfls.iter().enumerate() {
                if !covered[k] {
                    if let Some(dst) = match_vcmp_eq_32(d, s, v, wave64) {
                        matched = Some((k, dst));
                        break;
                    }
                }
            }
            let (k, dst) = matched?;
            if overlaps_rfls(&rfls, dst, mask_w) || overlaps_pending(&pending_masks, dst, mask_w) {
                return None;
            }
            covered[k] = true;
            used_vcmp = true;
            pending_masks.push(dst);
            header_temps.extend(reg_span(dst, mask_w));
        } else if matches!(d.inst.name, "V_CMP_EQ_U64" | "V_CMP_EQ_I64") && !used_cmpx && saved_in_header.is_none() {
            let mut matched = None;
            'outer: for (k0, &(s0, v0)) in rfls.iter().enumerate() {
                if covered[k0] {
                    continue;
                }
                for (k1, &(s1, v1)) in rfls.iter().enumerate() {
                    if k1 != k0 && !covered[k1] && s1 == s0 + 1 && v1 == v0 + 1 {
                        if let Some(dst) = match_vcmp_eq_64(d, s0, v0, wave64) {
                            matched = Some((k0, k1, dst));
                            break 'outer;
                        }
                    }
                }
            }
            let (k0, k1, dst) = matched?;
            if overlaps_rfls(&rfls, dst, mask_w) || overlaps_pending(&pending_masks, dst, mask_w) {
                return None;
            }
            covered[k0] = true;
            covered[k1] = true;
            used_vcmp = true;
            pending_masks.push(dst);
            header_temps.extend(reg_span(dst, mask_w));
        } else if d.inst.name == s_and_name && !used_cmpx && saved_in_header.is_none() {
            let (dst, a0, a1) = (field(d, "SDST")?, field(d, "SSRC0")?, field(d, "SSRC1")?);
            if !is_valid_mask_reg(dst, wave64) || a0 == a1 {
                return None;
            }
            let p0 = pending_masks.iter().position(|&m| m == a0)?;
            let p1 = pending_masks.iter().position(|&m| m == a1)?;
            let (hi, lo) = if p0 > p1 { (p0, p1) } else { (p1, p0) };
            pending_masks.remove(hi);
            pending_masks.remove(lo);
            if overlaps_rfls(&rfls, dst, mask_w) || overlaps_pending(&pending_masks, dst, mask_w) {
                return None;
            }
            pending_masks.push(dst);
            header_temps.extend(reg_span(dst, mask_w));
        } else if d.inst.name == saveexec_name && !used_cmpx && saved_in_header.is_none() {
            if rfls.is_empty() || !covered.iter().all(|&c| c) || pending_masks.len() != 1 {
                return None;
            }
            let mask_reg = pending_masks[0];
            if field(d, "SSRC0") != Some(mask_reg) {
                return None;
            }
            let iter_reg = field(d, "SDST")?;
            if !is_valid_mask_reg(iter_reg, wave64) || overlaps_rfls(&rfls, iter_reg, mask_w) {
                return None;
            }
            header_temps.extend(reg_span(iter_reg, mask_w));
            return Some(ParsedHeader {
                body_start: pos + 1,
                rfls,
                kind: HeaderKind::SaveExec { mask_reg, iter_reg },
                header_temps,
            });
        } else {
            return best_cmpx;
        }
    }
    best_cmpx
}

struct MatchedFooter {
    /// Exclusive end index of the raw body in `active`.
    body_end: usize,
    /// SGPRs that `body` must not write (footer inputs).
    protected: HashSet<u64>,
    /// Additional SGPRs treated as unread header temps & clobbered live-outs (e.g. `s_rem`).
    extra_temps: Vec<u64>,
    /// For pre-loop `V_CMPX` (`saved_in_header == None`), the `s_rem` register that must be
    /// proven equal to `EXEC` on every non-backedge entry into the loop block.
    needs_entry_eq: Option<u64>,
}

/// Match `S_ANDN2 dst, rem, exec` or `S_XOR dst, rem, exec` (either operand order for `S_XOR`).
fn match_sub_exec(d: &Decoded, dst: u64, rem: u64, wave64: bool) -> bool {
    if field(d, "SDST") != Some(dst) {
        return false;
    }
    let Some((x0, x1)) = field(d, "SSRC0").zip(field(d, "SSRC1")) else { return false };
    let xor_name = if wave64 { "S_XOR_B64" } else { "S_XOR_B32" };
    let andn2_name = if wave64 { "S_ANDN2_B64" } else { "S_ANDN2_B32" };
    if d.inst.name == xor_name {
        (x0 == EXEC_LO && x1 == rem) || (x1 == EXEC_LO && x0 == rem)
    } else {
        d.inst.name == andn2_name && x0 == rem && x1 == EXEC_LO
    }
}

/// Match loop footer clearing completed lanes from `EXEC` for either `SaveExec` or `Cmpx` headers.
fn match_loop_footer(cfg: &Cfg, active: &[usize], hdr: &ParsedHeader, rfl_sgprs: &HashSet<u64>, wave64: bool) -> Option<MatchedFooter> {
    let mask_w = if wave64 { 2 } else { 1 };
    let mov_name = if wave64 { "S_MOV_B64" } else { "S_MOV_B32" };
    let andn2_name = if wave64 { "S_ANDN2_B64" } else { "S_ANDN2_B32" };
    match hdr.kind {
        HeaderKind::SaveExec { mask_reg, iter_reg } => {
            if hdr.body_start >= active.len() - 1 {
                return None;
            }
            let d = &cfg.insts[*active.last()?];
            let uses_mask = if match_sub_exec(d, EXEC_LO, iter_reg, wave64) {
                false
            } else if d.inst.name == andn2_name
                && field(d, "SDST") == Some(EXEC_LO)
                && field(d, "SSRC0") == Some(iter_reg)
                && field(d, "SSRC1") == Some(mask_reg)
                && !spans_overlap(iter_reg, mask_w, mask_reg, mask_w)
            {
                true
            } else {
                return None;
            };
            let mut protected: HashSet<u64> = reg_span(iter_reg, mask_w).collect();
            if uses_mask {
                protected.extend(reg_span(mask_reg, mask_w));
            }
            Some(MatchedFooter {
                body_end: active.len() - 1,
                protected,
                extra_temps: Vec::new(),
                needs_entry_eq: None,
            })
        }
        HeaderKind::Cmpx { saved_in_header: Some(s_iter) } => {
            if hdr.body_start >= active.len() - 1 {
                return None;
            }
            let d = &cfg.insts[*active.last()?];
            if !match_sub_exec(d, EXEC_LO, s_iter, wave64) {
                return None;
            }
            Some(MatchedFooter {
                body_end: active.len() - 1,
                protected: reg_span(s_iter, mask_w).collect(),
                extra_temps: Vec::new(),
                needs_entry_eq: None,
            })
        }
        HeaderKind::Cmpx { saved_in_header: None } => {
            // Two-instruction footer:
            //   Form 2a: `s_andn2/s_xor s_rem, s_rem, exec; s_mov exec, s_rem`
            //   Form 2b: `s_andn2/s_xor exec, s_rem, exec; s_mov s_rem, exec`
            if active.len() < hdr.body_start + 3 {
                return None;
            }
            let f0 = &cfg.insts[active[active.len() - 2]];
            let f1 = &cfg.insts[active[active.len() - 1]];
            if f1.inst.name != mov_name {
                return None;
            }
            let (m_dst, m_src) = (field(f1, "SDST")?, field(f1, "SSRC0")?);
            let s_rem = if m_dst == EXEC_LO && m_src < 104 && (!wave64 || m_src + 1 < 104) && match_sub_exec(f0, m_src, m_src, wave64) {
                m_src
            } else if m_src == EXEC_LO && m_dst < 104 && (!wave64 || m_dst + 1 < 104) && match_sub_exec(f0, EXEC_LO, m_dst, wave64) {
                m_dst
            } else {
                return None;
            };
            if reg_span(s_rem, mask_w).any(|r| rfl_sgprs.contains(&r)) {
                return None;
            }
            let span: Vec<u64> = reg_span(s_rem, mask_w).collect();
            Some(MatchedFooter {
                body_end: active.len() - 2,
                protected: span.iter().copied().collect(),
                extra_temps: span,
                needs_entry_eq: Some(s_rem),
            })
        }
    }
}

/// Conservatively prove that `s_rem == EXEC` on every non-backedge entry into loop block `b`
/// by tracking `(rem_cur, exec_cur)` backward through `S_MOV_{B32,B64}` copy chains across
/// predecessor blocks (bounded worklist; handles linear chains and `if/else` diamonds).
fn entry_reg_equals_exec(
    cfg: &Cfg,
    seeds: &WaterfallSeeds,
    b: usize,
    s_rem: u64,
    wave64: bool,
    coherent_images: bool,
) -> bool {
    let Some(&entry) = cfg.rpo.first() else {
        return false;
    };
    if b == entry {
        return false;
    }
    let ext_preds: Vec<usize> = cfg.blocks[b].preds.iter().copied().filter(|&p| p != b).collect();
    if ext_preds.is_empty() {
        return false;
    }
    let mask_w = if wave64 { 2 } else { 1 };
    let mov_name = if wave64 { "S_MOV_B64" } else { "S_MOV_B32" };
    let is_copy_reg = |r: u64| r == EXEC_LO || (r < 104 && (!wave64 || r + 1 < 104));

    let mut seen: HashSet<(usize, u64, u64)> = HashSet::new();
    let mut work: Vec<(usize, u64, u64)> = Vec::new();
    for p in ext_preds {
        let st = (p, s_rem, EXEC_LO);
        if seen.insert(st) {
            work.push(st);
        }
    }

    let mut visits = 0usize;
    'work: while let Some((cur, mut rem_cur, mut exec_cur)) = work.pop() {
        visits += 1;
        if visits > 16 {
            return false;
        }
        for &idx in cfg.blocks[cur].insts.iter().rev() {
            let d = &cfg.insts[idx];
            if !is_noop(d.inst.name, coherent_images) {
                if d.inst.name == mov_name {
                    let dst = field(d, "SDST");
                    let src = field(d, "SSRC0");
                    if dst == Some(rem_cur) {
                        if spans_overlap(rem_cur, mask_w, exec_cur, mask_w) {
                            return false;
                        }
                        match src {
                            Some(s) if is_copy_reg(s) => {
                                rem_cur = s;
                                if rem_cur == exec_cur {
                                    continue 'work;
                                }
                            }
                            _ => return false,
                        }
                    } else if dst == Some(exec_cur) {
                        if spans_overlap(exec_cur, mask_w, rem_cur, mask_w) {
                            return false;
                        }
                        match src {
                            Some(s) if is_copy_reg(s) => {
                                exec_cur = s;
                                if rem_cur == exec_cur {
                                    continue 'work;
                                }
                            }
                            _ => return false,
                        }
                    } else if let Some(dw) = dst {
                        if spans_overlap(dw, mask_w, rem_cur, mask_w) || spans_overlap(dw, mask_w, exec_cur, mask_w) {
                            return false;
                        }
                    }
                } else {
                    if d.inst.name.starts_with("S_MOVREL") {
                        return false;
                    }
                    if d.inst.name.starts_with("S_CMOV") {
                        let w = if d.inst.name.ends_with("B64") { 2 } else { 1 };
                        if let Some(dw) = field(d, "SDST") {
                            if spans_overlap(dw, w, rem_cur, mask_w) || spans_overlap(dw, w, exec_cur, mask_w) {
                                return false;
                            }
                        }
                    }
                    let (_, defs) = scalar_uses_defs(d, wave64);
                    if defs
                        .iter()
                        .any(|&w| spans_overlap(w, 1, rem_cur, mask_w) || spans_overlap(w, 1, exec_cur, mask_w))
                    {
                        return false;
                    }
                }
            }
            // `seeds` attached to `d.pc` execute immediately BEFORE `d`.
            if let Some(list) = seeds.get(&d.pc) {
                if list
                    .iter()
                    .any(|&(sb, _)| spans_overlap(sb, 1, rem_cur, mask_w) || spans_overlap(sb, 1, exec_cur, mask_w))
                {
                    return false;
                }
            }
        }
        if cur == entry || cfg.blocks[cur].preds.is_empty() {
            return false;
        }
        for &prev in &cfg.blocks[cur].preds {
            if prev == b {
                return false;
            }
            let st = (prev, rem_cur, exec_cur);
            if seen.insert(st) {
                work.push(st);
            }
        }
    }
    true
}

fn is_pure_salu_for_body(name: &str) -> bool {
    matches!(
        name,
        "S_MOV_B32"
            | "S_MOV_B64"
            | "S_MOVK_I32"
            | "S_ADD_U32"
            | "S_ADD_I32"
            | "S_ADDC_U32"
            | "S_SUB_U32"
            | "S_SUB_I32"
            | "S_SUBB_U32"
            | "S_LSHL_B32"
            | "S_LSHR_B32"
            | "S_ASHR_I32"
            | "S_LSHL_B64"
            | "S_LSHR_B64"
            | "S_ASHR_I64"
            | "S_AND_B32"
            | "S_ANDN2_B32"
            | "S_OR_B32"
            | "S_XOR_B32"
            | "S_AND_B64"
            | "S_ANDN2_B64"
            | "S_OR_B64"
            | "S_XOR_B64"
            | "S_MUL_I32"
            | "S_MUL_HI_U32"
            | "S_MUL_HI_I32"
            | "S_BFE_U32"
            | "S_BFE_I32"
            | "S_LSHL1_ADD_U32"
            | "S_LSHL2_ADD_U32"
            | "S_LSHL3_ADD_U32"
            | "S_LSHL4_ADD_U32"
            | "S_PACK_LL_B32_B16"
            | "S_PACK_LH_B32_B16"
            | "S_PACK_HH_B32_B16"
            | "S_BFM_B32"
            | "S_MIN_U32"
            | "S_MAX_U32"
            | "S_MIN_I32"
            | "S_MAX_I32"
    )
}

fn is_pure_lane_local_valu(d: &Decoded, sdefs: &[u64]) -> bool {
    if d.variant != Variant::Plain || !sdefs.is_empty() {
        return false;
    }
    if !matches!(d.enc.name, "ENC_VOP1" | "ENC_VOP2" | "ENC_VOP3" | "ENC_VOP3P") {
        return false;
    }
    let n = d.inst.name;
    !n.starts_with("V_READ")
        && !n.starts_with("V_WRITE")
        && !n.starts_with("V_PERMLANE")
        && !n.starts_with("V_MBCNT")
        && !n.starts_with("V_MOVREL")
        && !n.starts_with("V_SWAPREL")
        && !n.starts_with("V_CMP")
        && !n.starts_with("V_CNDMASK")
        && !n.starts_with("V_ADD_CO")
        && !n.starts_with("V_SUB_CO")
        && !n.starts_with("V_SUBREV_CO")
        && !n.starts_with("V_ADDC_CO")
        && !n.starts_with("V_SUBB_CO")
        && !n.starts_with("V_DIV_SCALE")
}

/// Strip a matched pair `(s_mov s[tmp], exec; ...; s_mov exec, s[tmp])` left behind
/// when an inner waterfall loop with its own save/restore was merged into an outer loop.
/// Returns `(emitted_body, stripped_regs)` if safe, or `(body.to_vec(), empty)`.
fn strip_noop_exec_save_restore(
    cfg: &Cfg,
    body: &[usize],
    seeds: &WaterfallSeeds,
    wave64: bool,
    forbidden: &HashSet<u64>,
    live_out: ScalarSet,
) -> (Vec<usize>, Vec<u64>) {
    let mov_name = if wave64 { "S_MOV_B64" } else { "S_MOV_B32" };
    let w = if wave64 { 2 } else { 1 };
    let mut skip = vec![false; body.len()];
    let mut stripped_regs = Vec::new();
    for i in 0..body.len() {
        if skip[i] {
            continue;
        }
        let d = &cfg.insts[body[i]];
        if seeds.contains_key(&d.pc) || d.inst.name != mov_name || field(d, "SSRC0") != Some(EXEC_LO) {
            continue;
        }
        let Some(tmp) = field(d, "SDST") else { continue };
        if tmp >= 104 || (wave64 && tmp + 1 >= 104) {
            continue;
        }
        if reg_span(tmp, w).any(|r| forbidden.contains(&r) || live_out.contains(r)) {
            continue;
        }
        // Find a matching `s_mov exec, s[tmp]` later in `body` with no other use/def of
        // `s[tmp]` and no intervening write to `exec`.
        let mut match_j = None;
        for j in (i + 1)..body.len() {
            let dj = &cfg.insts[body[j]];
            if !seeds.contains_key(&dj.pc)
                && dj.inst.name == mov_name
                && field(dj, "SDST") == Some(EXEC_LO)
                && field(dj, "SSRC0") == Some(tmp)
            {
                match_j = Some(j);
                break;
            }
            let (u, df) = scalar_uses_defs(dj, wave64);
            if u.iter().chain(&df).any(|&r| r >= tmp && r < tmp + w) || df.iter().any(|&r| r == EXEC_LO || r == EXEC_HI) {
                break;
            }
        }
        let Some(j) = match_j else { continue };
        // Also ensure nothing after `j` in `body` reads `s[tmp]` before overwriting it.
        let mut used_after = false;
        for &idx in &body[(j + 1)..] {
            let (u, _) = scalar_uses_defs(&cfg.insts[idx], wave64);
            if u.iter().any(|&r| r >= tmp && r < tmp + w) {
                used_after = true;
                break;
            }
        }
        if !used_after {
            skip[i] = true;
            skip[j] = true;
            stripped_regs.extend(reg_span(tmp, w));
        }
    }
    let out = body.iter().enumerate().filter_map(|(k, &idx)| (!skip[k]).then_some(idx)).collect();
    (out, stripped_regs)
}

fn collapse_self_loops_once(cfg: &mut Cfg, seeds: &mut WaterfallSeeds, wave64: bool, coherent_images: bool) -> HashSet<usize> {
    // Fast path: skip scalar liveness analysis when no reachable block is an
    // `S_CBRANCH_EXECNZ` self-loop.
    let has_candidate = cfg.rpo.iter().any(|&b| {
        matches!(cfg.blocks[b].term, Term::Cond(br, taken, fall) if taken == b && fall != b && cfg.insts[br].inst.name == "S_CBRANCH_EXECNZ")
    });
    if !has_candidate {
        return HashSet::new();
    }

    // Count PC occurrences across reachable blocks so blocks duplicated by
    // `Cfg::make_reducible` never share a `WaterfallSeeds` entry keyed by raw `d.pc`.
    let mut pc_counts: HashMap<u64, usize> = HashMap::new();
    for &b in &cfg.rpo {
        for &idx in &cfg.blocks[b].insts {
            *pc_counts.entry(cfg.insts[idx].pc).or_insert(0) += 1;
        }
    }

    let live_in = scalar_live_in(cfg, seeds, wave64);
    let mut collapsed_blocks: Vec<(usize, usize, Vec<usize>, Vec<(u64, u64)>, Option<usize>)> = Vec::new();

    for &b in &cfg.rpo {
        let Term::Cond(br_idx, taken, fallthrough) = cfg.blocks[b].term else { continue };
        if taken != b || fallthrough == b {
            continue;
        }
        if cfg.insts[br_idx].inst.name != "S_CBRANCH_EXECNZ" {
            continue;
        }
        if !fallthrough_overwrites_exec(cfg, fallthrough, wave64, coherent_images) {
            continue;
        }

        let active: Vec<usize> = cfg.blocks[b]
            .insts
            .iter()
            .copied()
            .filter(|&i| !is_noop(cfg.insts[i].inst.name, coherent_images))
            .collect();
        // Minimum: 1 rfl + 1 v_cmpx + 1 body op + 2 footer ops (or +1 in-header save +1 footer) >= 5.
        if active.len() < 5 {
            continue;
        }

        let Some(hdr) = parse_header(cfg, &active, wave64) else { continue };
        let rfl_sgprs: HashSet<u64> = hdr.rfls.iter().map(|&(s, _)| s).collect();
        let Some(ftr) = match_loop_footer(cfg, &active, &hdr, &rfl_sgprs, wave64) else {
            continue;
        };
        if let Some(s_rem) = ftr.needs_entry_eq {
            if !entry_reg_equals_exec(cfg, seeds, b, s_rem, wave64, coherent_images) {
                continue;
            }
        }
        let raw_body = &active[hdr.body_start..ftr.body_end];

        let mut header_forbidden = hdr.header_temps.clone();
        header_forbidden.extend(&ftr.extra_temps);
        header_forbidden.extend(&rfl_sgprs);
        let out_live = live_in[fallthrough];
        let (body, stripped_exec_saves) = strip_noop_exec_save_restore(cfg, raw_body, seeds, wave64, &header_forbidden, out_live);
        if body.is_empty() {
            continue;
        }
        // Refuse collapsing if `body[0].pc` (or any already-seeded PC in `body`) appears in
        // more than one reachable block (e.g. cloned by `Cfg::make_reducible`).
        let first_pc = cfg.insts[body[0]].pc;
        if pc_counts.get(&first_pc).copied().unwrap_or(0) != 1
            || body
                .iter()
                .any(|&idx| seeds.contains_key(&cfg.insts[idx].pc) && pc_counts.get(&cfg.insts[idx].pc).copied().unwrap_or(0) != 1)
        {
            continue;
        }

        // Validate every body instruction and track scalar liveness/taint/loop-carried state.
        let mut defined_in_iter: HashSet<u64> = rfl_sgprs.clone();
        let mut upward_exposed: HashSet<u64> = HashSet::new();
        let mut written_in_body: HashSet<u64> = stripped_exec_saves.iter().copied().collect();
        let mut tainted: HashSet<u64> = rfl_sgprs.clone();
        let mut scc_defined_in_body = false;
        let mut clobbered: HashSet<u64> = hdr.header_temps.clone();
        clobbered.extend(&ftr.extra_temps);
        clobbered.extend(&rfl_sgprs);
        clobbered.extend(&stripped_exec_saves);
        clobbered.insert(SCC_REG);
        let mut vgprs_written_in_body: HashSet<u64> = HashSet::new();
        // Registers still holding unread header-temp / `s_rem` values (cleared if overwritten in body).
        let mut live_header_temps: HashSet<u64> = hdr.header_temps.clone();
        live_header_temps.extend(&ftr.extra_temps);
        let protected_footer = ftr.protected;

        let mut has_mem_read = false;
        let mut body_ok = true;

        for &idx in &body {
            let d = &cfg.insts[idx];

            // Account for pre-existing inner-waterfall seeds attached to `d.pc`.
            if let Some(inner_list) = seeds.get(&d.pc) {
                for &(isb, ivb) in inner_list {
                    if rfl_sgprs.contains(&isb)
                        || protected_footer.contains(&isb)
                        || upward_exposed.contains(&isb)
                        || vgprs_written_in_body.contains(&ivb)
                    {
                        body_ok = false;
                        break;
                    }
                    defined_in_iter.insert(isb);
                    written_in_body.insert(isb);
                    tainted.insert(isb);
                    clobbered.insert(isb);
                    live_header_temps.remove(&isb);
                }
                if !body_ok {
                    break;
                }
            }

            let (suses, sdefs) = scalar_uses_defs(d, wave64);

            // Disallow reading unread header temps, EXEC, M0, or uninitialized SCC.
            if suses.iter().any(|&u| {
                live_header_temps.contains(&u)
                    || u == EXEC_LO
                    || u == EXEC_HI
                    || u == M0_REG
                    || (u == SCC_REG && !scc_defined_in_body)
            }) {
                body_ok = false;
                break;
            }
            // Disallow writing EXEC, M0, or footer-protected regs (`iter_reg` / `mask_reg`).
            if sdefs.iter().any(|&w| w == EXEC_LO || w == EXEC_HI || w == M0_REG || protected_footer.contains(&w)) {
                body_ok = false;
                break;
            }

            let inst_tainted = suses.iter().any(|u| tainted.contains(u));

            // Validate instruction kind (pure read-only mem/image, pure SALU, or lane-local VALU).
            if d.enc.name == "ENC_SMEM" && smem_load_dwords(d.inst.name).is_some() {
                // Coherent `s_load` (GLC/DLC) runs cross-half exchanges under split-wave64 and
                // queries volatile memory; keep those uncollapsed.
                if field(d, "GLC") == Some(1) || field(d, "DLC") == Some(1) {
                    body_ok = false;
                    break;
                }
                if inst_tainted {
                    has_mem_read = true;
                }
            } else if d.enc.name == "ENC_MIMG" {
                let n = d.inst.name;
                let ok_mimg = (n.starts_with("IMAGE_SAMPLE")
                    || n.starts_with("IMAGE_GATHER")
                    || n.starts_with("IMAGE_LOAD")
                    || n.starts_with("IMAGE_MSAA_LOAD")
                    || n == "IMAGE_GET_RESINFO"
                    || n == "IMAGE_GET_LOD")
                    && field(d, "TFE").unwrap_or(0) == 0
                    && field(d, "LWE").unwrap_or(0) == 0;
                if !ok_mimg {
                    body_ok = false;
                    break;
                }
                has_mem_read = true;
            } else if matches!(d.enc.name, "ENC_MUBUF" | "ENC_MTBUF") {
                let n = d.inst.name;
                let ok_buf = (n.starts_with("BUFFER_LOAD_") || n.starts_with("TBUFFER_LOAD_"))
                    && field(d, "LDS").unwrap_or(0) == 0
                    && field(d, "TFE").unwrap_or(0) == 0;
                if !ok_buf {
                    body_ok = false;
                    break;
                }
                has_mem_read = true;
            } else if matches!(d.enc.name, "ENC_FLAT_GLBL" | "ENC_FLAT") {
                let n = d.inst.name;
                let ok_flat = (n.starts_with("GLOBAL_LOAD_") || n.starts_with("FLAT_LOAD_"))
                    && field(d, "LDS").unwrap_or(0) == 0
                    && field(d, "TFE").unwrap_or(0) == 0;
                if !ok_flat {
                    body_ok = false;
                    break;
                }
                has_mem_read = true;
            } else if is_pure_salu_for_body(d.inst.name) {
                if suses.iter().any(|&u| u >= 104 && u != SCC_REG)
                    || sdefs.iter().any(|&w| w >= 104 && w != SCC_REG)
                {
                    body_ok = false;
                    break;
                }
            } else if is_pure_lane_local_valu(d, &sdefs) {
                if suses.iter().any(|&u| u >= 104) {
                    body_ok = false;
                    break;
                }
            } else {
                body_ok = false;
                break;
            }

            // Update scalar dataflow / taint / loop-carried tracking.
            for &u in &suses {
                if u != SCC_REG && !defined_in_iter.contains(&u) {
                    upward_exposed.insert(u);
                }
            }
            for &w in &sdefs {
                if w == SCC_REG {
                    scc_defined_in_body = true;
                    if inst_tainted {
                        tainted.insert(SCC_REG);
                    } else {
                        tainted.remove(&SCC_REG);
                    }
                    continue;
                }
                defined_in_iter.insert(w);
                written_in_body.insert(w);
                live_header_temps.remove(&w);
                if inst_tainted {
                    tainted.insert(w);
                } else {
                    tainted.remove(&w);
                }
            }

            // Track VGPRs overwritten by `body` (for nested inner-seed collision checks).
            let (_, vdefs) = rdna2::vgpr_uses(d);
            vgprs_written_in_body.extend(vdefs);
        }

        if !body_ok || !has_mem_read {
            continue;
        }
        // Reject any loop-carried scalar state (an SGPR read before being defined in `body`
        // and also written in `body`).
        if written_in_body.iter().any(|r| upward_exposed.contains(r)) {
            continue;
        }
        // None of the header temps, seeded SGPRs, tainted SGPRs, stripped exec saves, or SCC
        // may be live into `fallthrough`.
        clobbered.extend(&tainted);
        if clobbered.iter().any(|&r| out_live.contains(r)) {
            continue;
        }

        // Preserve one zero-count global wait (`s_waitcnt vmcnt(0)` / `s_waitcnt_vscnt 0` /
        // `s_waitcnt_vmcnt 0`) if the original loop contained one, so `global_waitcnt_order`
        // under `UCL_X64_GLOBAL_WAITCNT_ORDER=1` still fences any preceding global store/atomic
        // before the collapsed waterfall reads execute (zero cost when `track_global_order`
        // is off, since `s_waitcnt*` is a no-op during lowering).
        let wait_idx = cfg.blocks[b]
            .insts
            .iter()
            .copied()
            .find(|&i| super::lanes::is_zero_global_waitcnt(&cfg.insts[i]));
        collapsed_blocks.push((b, fallthrough, body, hdr.rfls, wait_idx));
    }

    let mut collapsed_set = HashSet::new();
    for (b, fallthrough, body, rfls, wait_idx) in collapsed_blocks {
        let first_pc = cfg.insts[body[0]].pc;
        let entry = seeds.entry(first_pc).or_default();
        // Prepend outer seeds before any pre-existing inner seeds at the same PC.
        let mut combined = rfls;
        combined.extend(entry.iter().copied());
        *entry = combined;

        cfg.blocks[b].insts = match wait_idx {
            Some(wi) => {
                let mut v = Vec::with_capacity(body.len() + 1);
                v.push(wi);
                v.extend(body);
                v
            }
            None => body,
        };
        cfg.blocks[b].term = Term::Jump(fallthrough);
        cfg.blocks[b].preds.retain(|&p| p != b);
        cfg.headers.remove(&b);
        collapsed_set.insert(b);
    }
    collapsed_set
}

/// Merge trivial single-predecessor jump chains adjacent to blocks collapsed in the
/// previous pass (`outer_hdr -> collapsed_inner -> outer_latch`), turning an enclosing
/// outer waterfall loop into a single-block self-loop for the next pass.
/// Never merges across `no_merge_pc` (e.g. `gs_start` in two-phase split-Wave64 GS).
fn merge_trivial_jumps(cfg: &mut Cfg, touched: &mut HashSet<usize>, no_merge_pc: Option<u64>) {
    let Some(&entry) = cfg.rpo.first() else { return };
    let mut removed = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        let rpo = cfg.rpo.clone();
        for a in rpo {
            if removed.contains(&a) {
                continue;
            }
            let Term::Jump(b) = cfg.blocks[a].term else { continue };
            if b == a || b == entry || removed.contains(&b) || cfg.headers.contains(&b) {
                continue;
            }
            if no_merge_pc == Some(cfg.blocks[b].pc) {
                continue;
            }
            if !touched.contains(&a) && !touched.contains(&b) {
                continue;
            }
            if cfg.blocks[b].preds.as_slice() != [a] {
                continue;
            }
            let b_insts = std::mem::take(&mut cfg.blocks[b].insts);
            let b_term = std::mem::replace(&mut cfg.blocks[b].term, Term::End);
            cfg.blocks[b].preds.clear();
            cfg.blocks[a].insts.extend(b_insts);
            cfg.blocks[a].term = b_term.clone();
            let succs: Vec<usize> = match b_term {
                Term::Jump(t) => vec![t],
                Term::Cond(_, t, f) => vec![t, f],
                Term::End => Vec::new(),
            };
            for s in succs {
                for p in &mut cfg.blocks[s].preds {
                    if *p == b {
                        *p = a;
                    }
                }
            }
            removed.insert(b);
            touched.insert(a);
            changed = true;
        }
    }
    if !removed.is_empty() {
        cfg.rpo.retain(|b| !removed.contains(b));
    }
}

/// Collapse read-only bindless waterfall self-loops (and nested waterfall loops) in `cfg`,
/// returning per-PC `(sgpr, vgpr)` seeds to inject right before each collapsed body's first
/// instruction. `no_merge_pc` pins a block boundary (such as split-Wave64 `gs_start`) that
/// `merge_trivial_jumps` must not merge across.
pub fn collapse(cfg: &mut Cfg, wave64: bool, split: bool, no_merge_pc: Option<u64>) -> WaterfallSeeds {
    let coherent_images = crate::gpu::recomp::emit::coherent_images_for_insts(&cfg.insts, false);
    collapse_for_stage(cfg, wave64, split, no_merge_pc, coherent_images)
}

pub fn collapse_for_stage(
    cfg: &mut Cfg,
    wave64: bool,
    _split: bool,
    no_merge_pc: Option<u64>,
    coherent_images: bool,
) -> WaterfallSeeds {
    #[cfg(test)]
    if NO_WATERFALL_COLLAPSE.with(|c| c.get()) {
        return BTreeMap::new();
    }
    if std::env::var("UCL_WATERFALL_COLLAPSE").is_ok_and(|v| v.trim() == "0") {
        return BTreeMap::new();
    }
    let mut seeds = BTreeMap::new();
    // Fixed-point over loop nesting depth (capped at 4 passes).
    for _ in 0..4 {
        let mut collapsed = collapse_self_loops_once(cfg, &mut seeds, wave64, coherent_images);
        if collapsed.is_empty() {
            break;
        }
        merge_trivial_jumps(cfg, &mut collapsed, no_merge_pc);
    }
    seeds
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-dxil")]
    use super::*;
    use crate::gpu::rdna2;

    fn enc(name: &str, enc_name: &str, fields: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(name, enc_name, fields, None).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    fn enc_lit(name: &str, enc_name: &str, fields: &[(&str, u64)], lit: u32) -> Vec<u8> {
        rdna2::encode(name, enc_name, fields, Some(lit)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    #[test]
    fn collapses_sampler_waterfall_self_loop_and_preserves_s3_vgpr() {
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 85 + k)]));
        }
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 85)]));
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 87)]));
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        let mimg_pc = code.len() as u64;
        // SRSRC=4 -> s[16:23] (disjoint from header temp s[0:1])
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 97), ("VADDR", 94), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        assert!(!cfg.headers.is_empty(), "self-loop should be a header before collapse");
        let seeds = collapse(&mut cfg, true, false, None);
        assert_eq!(
            seeds.get(&mimg_pc),
            Some(&vec![(8, 85), (9, 86), (10, 87), (11, 88)]),
            "mimg should seed s[8..11] from v[85..88]"
        );
        assert!(cfg.headers.is_empty(), "self-loop header should be removed");
    }

    #[test]
    fn refuses_collapse_when_waterfall_sgpr_is_live_out() {
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 85 + k)]));
        }
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 85)]));
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 87)]));
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 97), ("VADDR", 94), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 8)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        let seeds = collapse(&mut cfg, true, false, None);
        assert!(seeds.is_empty(), "must refuse collapse when s8 is live out of loop");
        assert!(!cfg.headers.is_empty(), "loop header must remain");
    }

    #[test]
    fn collapses_wave32_bindless_tsharp_and_vsharp_table_waterfalls() {
        // Wave32 bindless T# table-offset waterfall with `s_andn2_b32 exec, s[iter], exec` footer.
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let loop_pc = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 106)]));
        let load_pc = code.len() as u64;
        // s_load_dwordx8 s[16:23], s[2:3], s12
        code.extend(enc("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        // image_sample_lz v[10:13], v[0:1], s[16:23], s[8:11] dmask:0xf dim:1
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0xF), ("DIM", 1),
        ]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        let seeds = collapse(&mut cfg, false, false, None);
        assert_eq!(seeds.get(&load_pc), Some(&vec![(12, 4)]), "s12 should be seeded from v4 before s_load_dwordx8");
        assert!(cfg.headers.is_empty(), "wave32 bindless T# waterfall loop should collapse");
    }

    #[test]
    fn collapses_nested_two_level_sampler_and_texture_waterfall() {
        // Real compute shader pattern: outer S# table-offset loop directly enclosing an inner
        // T# table-offset loop whose fallthrough is the outer `s_andn2_b32 exec, s[iter1], s[m1]`.
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 40), ("SSRC0", 126)]));
        let outer_pc = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 42), ("SRC0", 12), ("SRC1", 256 + 4)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 41), ("SSRC0", 42)]));
        let inner_pc = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 256 + 5)]));
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 13), ("VSRC1", 5)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 43), ("SSRC0", 106)]));
        let first_body_pc = code.len() as u64;
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 8), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        code.extend(enc("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 2), ("SOFFSET", 13), ("OFFSET", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0xF), ("DIM", 1),
        ]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 43), ("SSRC1", 126)]));
        let br_inner = code.len();
        let rel_in = ((inner_pc as isize) - ((br_inner + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_in as i16) as u16 as u64)]));
        // Inner fallthrough = outer latch (`s_andn2_b32 exec, s41, s42`).
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 41), ("SSRC1", 42)]));
        let br_outer = code.len();
        let rel_out = ((outer_pc as isize) - ((br_outer + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_out as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 40)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        assert_eq!(cfg.headers.len(), 2, "expected 2 nested loop headers before collapse");
        let seeds = collapse(&mut cfg, false, false, None);
        assert!(cfg.headers.is_empty(), "both nested waterfall loops should collapse");
        assert_eq!(
            seeds.get(&first_body_pc),
            Some(&vec![(12, 4), (13, 5)]),
            "outer seed (s12<-v4) and inner seed (s13<-v5) should both attach before body"
        );
    }

    #[test]
    fn refuses_unsafe_waterfall_bodies() {
        // 1. Loop-carried scalar accumulator (`s_add_u32 s20, s20, 1`) even when dead out + memory read.
        let build_with_extra = |extra: Vec<u8>, post_use_s16: bool, read_vcc: bool| {
            let mut code = Vec::new();
            code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
            let loop_pc = code.len();
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
            code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
            code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 106)]));
            code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
            code.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
            code.extend(extra);
            if read_vcc {
                code.extend(enc("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 11), ("SRC0", 256 + 10), ("VSRC1", 10)]));
            }
            code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
            let br_pc = code.len();
            let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
            code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
            code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
            if post_use_s16 {
                // Tainted loaded descriptor word `s16` read after fallthrough!
                code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 16)]));
            }
            code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
            code
        };

        // (a) Loop-carried scalar counter `s20 = s20 + 1`
        let c_acc = build_with_extra(enc("S_ADD_U32", "ENC_SOP2", &[("SDST", 20), ("SSRC0", 20), ("SSRC1", 129)]), false, false);
        let mut cfg = Cfg::build(&c_acc).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse loop-carried scalar accumulator");

        // (b) Tainted `s_load` destination (`s16`) live into fallthrough
        let c_live = build_with_extra(Vec::new(), true, false);
        let mut cfg = Cfg::build(&c_live).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when tainted s_load result is live out");

        // (c) Body reading `vcc` (`v_cndmask_b32`) set by waterfall compare
        let c_vcc = build_with_extra(Vec::new(), false, true);
        let mut cfg = Cfg::build(&c_vcc).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when body reads header temp vcc");

        // (d) Body containing a store (`BUFFER_STORE_DWORD`)
        let c_store = build_with_extra(
            enc("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]),
            false,
            false,
        );
        let mut cfg = Cfg::build(&c_store).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when body contains buffer store");

        // (e) Pure lane-local VALU reading a general SGPR header temp (`s31` = `iter_reg`)
        let c_hdr = build_with_extra(
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 31)]),
            false,
            false,
        );
        let mut cfg = Cfg::build(&c_hdr).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when body reads SGPR header temp s31");
    }

    #[test]
    fn collapsed_waterfall_translates_and_validates_direct_dxil() {
        use super::super::{kernel, validate};
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 10 + k)]));
        }
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 10)]));
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 12)]));
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 20), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ko = kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil = kernel::translate(&code, ko).expect("direct translate with waterfall collapse");
        validate::validate(&dxil).expect("dxil validate");
        let dis = validate::disassemble(&dxil).expect("dxil disassemble");
        assert!(dis.contains("createHandleFromHeap"), "expected sampler heap handle:\n{dis}");
        assert!(!dis.contains("waveReadLaneFirst"), "collapsed waterfall should not emit waveReadLaneFirst:\n{dis}");
        assert!(!dis.contains("waveActiveBallot"), "collapsed waterfall should not emit waveActiveBallot:\n{dis}");

        let ko_split = kernel::KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let dxil_split = kernel::translate(&code, ko_split).expect("split-wave64 direct translate");
        validate::validate(&dxil_split).expect("split-wave64 dxil validate");
        let dis_split = validate::disassemble(&dxil_split).expect("split-wave64 disassemble");
        assert!(dis_split.contains("createHandleFromHeap"), "expected sampler heap handle in split-wave64:\n{dis_split}");
        assert!(!dis_split.contains("waveActiveBallot"), "collapsed split-wave64 waterfall should not emit waveActiveBallot:\n{dis_split}");
    }

    /// Live RTX GPU differential proof: two back-to-back wave32 bindless `V#` descriptor-table
    /// waterfall loops reusing the same index SGPR (`s12`, exercising `reload::analyze_with_seeds`),
    /// with divergent per-lane buffer descriptors and inactive lanes (`exec` partially masked).
    /// Asserts:
    /// 1. Collapsed DXIL eliminates both waterfall loops and all `waveReadLaneAt`/`waveActiveBallot`.
    /// 2. Collapsed and uncollapsed (`NO_WATERFALL_COLLAPSE`) shaders produce bit-identical results
    ///    on live GPU execution across all 32 lanes (including inactive lanes untouched).
    #[test]
    fn gpu_collapsed_bindless_vsharp_waterfall_matches_uncollapsed() {
        use super::super::{kernel, validate};
        use crate::gpu::recomp::runner;

        let mut code = Vec::new();
        // Mask out lanes where `v6 == 0` so both active and inactive lanes are exercised.
        code.extend(enc("V_CMP_NE_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 6)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 28), ("SSRC0", 106)]));

        // Two consecutive bindless V# table waterfall loops reusing `s12` & `s[16:19]`:
        //   loop 1: offset in `v4` -> loads V# from `[s[2:3] + s12]` -> `buffer_load_dword v10`
        //   loop 2: offset in `v5` -> loads V# from `[s[2:3] + s12]` -> `buffer_load_dword v11`
        for (v_off, v_dst) in [(4u64, 10u64), (5u64, 11u64)] {
            code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
            let loop_pc = code.len();
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + v_off)]));
            code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", v_off)]));
            code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 106)]));
            code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
            code.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[
                ("VDATA", v_dst), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("OFFEN", 1),
            ]));
            code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
            let br_pc = code.len();
            let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
            code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
            code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        }
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 28)]));
        // Zero `vcc` and `s12` before epilogue so wave-op DCE and live-out stay clean.
        code.extend(enc_lit("S_MOV_B32", "ENC_SOP1", &[("SDST", 106), ("SSRC0", 255)], 0));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil_fast = kernel::translate(&code, ko).expect("translate collapsed V# waterfall");
        validate::validate(&dxil_fast).expect("validate collapsed V# waterfall");
        let dis_fast = validate::disassemble(&dxil_fast).expect("disasm collapsed V# waterfall");
        assert!(!dis_fast.contains("dx.op.waveReadLaneAt"), "collapsed V# waterfall must not emit waveReadLaneAt:\n{dis_fast}");

        struct ResetFlag;
        impl Drop for ResetFlag {
            fn drop(&mut self) {
                NO_WATERFALL_COLLAPSE.with(|c| c.set(false));
            }
        }
        NO_WATERFALL_COLLAPSE.with(|c| c.set(true));
        let _guard = ResetFlag;
        let dxil_ref = kernel::translate(&code, ko).expect("translate uncollapsed V# waterfall");
        drop(_guard);
        validate::validate(&dxil_ref).expect("validate uncollapsed V# waterfall");
        let dis_ref = validate::disassemble(&dxil_ref).expect("disasm uncollapsed V# waterfall");
        assert!(dis_ref.contains("dx.op.waveReadLaneAt"), "uncollapsed reference must keep waterfall loop:\n{dis_ref}");

        if !matches!(runner::wave32_supported(), Ok(true)) {
            runner::skip_test("no wave32");
            return;
        }

        // Build flat guest memory (dword-addressed slice for `runner::run`):
        //   0x000..0x080: 8 buffer descriptors (V#, 16 bytes each), pointing at 0x100 + k*0x40 (64 bytes each).
        //   0x100..0x300: distinct payload dwords `0xA000_0000 | (k << 8) | word_idx`.
        let mut mem = vec![0u32; 0x100];
        for k in 0..8u32 {
            let desc_dw = (k * 4) as usize;
            let buf_base = 0x100u32 + k * 0x40;
            let buf_size = 64u32;
            mem[desc_dw] = buf_base;
            mem[desc_dw + 1] = 0;
            mem[desc_dw + 2] = buf_size;
            mem[desc_dw + 3] = 0;
            for w in 0..16u32 {
                let val = 0xA000_0000 | (k << 8) | w;
                mem[(buf_base / 4 + w) as usize] = val;
            }
        }

        let mut st = runner::KernelState::default();
        st.sgpr[2] = 0; // descriptor table base lo = 0x0
        st.sgpr[3] = 0; // descriptor table base hi = 0x0
        for l in 0..32usize {
            let active = (l % 5) != 0; // 7 inactive lanes (0, 5, 10, 15, 20, 25, 30)
            st.vgpr[l][6] = u32::from(active);
            st.vgpr[l][0] = ((l % 16) as u32) * 4; // byte offset inside buffer
            // Divergent per-lane V# table byte offsets (inactive lanes hold OOB garbage!)
            st.vgpr[l][4] = if active { ((l % 8) as u32) * 16 } else { 0xDEAD_BEE0 };
            st.vgpr[l][5] = if active { (((l * 3 + 5) % 8) as u32) * 16 } else { 0xBAD0_0000 };
            // Sentinel initial values in v10/v11 to verify inactive lanes remain untouched.
            st.vgpr[l][10] = 0x1111_0000 + l as u32;
            st.vgpr[l][11] = 0x2222_0000 + l as u32;
        }

        let r_fast = runner::run(&dxil_fast, &st, &mem).expect("GPU run collapsed V# waterfall");
        let r_ref = runner::run(&dxil_ref, &st, &mem).expect("GPU run uncollapsed V# waterfall");
        for l in 0..32usize {
            let active = (l % 5) != 0;
            let want10 = if active { 0xA000_0000 | (((l % 8) as u32) << 8) | (l % 16) as u32 } else { 0x1111_0000 + l as u32 };
            let want11 = if active { 0xA000_0000 | ((((l * 3 + 5) % 8) as u32) << 8) | (l % 16) as u32 } else { 0x2222_0000 + l as u32 };
            assert_eq!(r_fast.vgpr[l][10], want10, "collapsed loop1 mismatch lane {l}");
            assert_eq!(r_fast.vgpr[l][11], want11, "collapsed loop2 mismatch lane {l}");
            assert_eq!(r_fast.vgpr[l][10], r_ref.vgpr[l][10], "fast vs ref loop1 lane {l}");
            assert_eq!(r_fast.vgpr[l][11], r_ref.vgpr[l][11], "fast vs ref loop2 lane {l}");
        }
    }

    /// Live RTX GPU differential proof for a nested 2-level Wave32 waterfall where the outer
    /// loop selects a first descriptor table (`s_load_dwordx4 s[16:19]`), the inner loop selects
    /// a second descriptor (`s_load_dwordx4 s[20:23]`), both feed `buffer_load_dword`, and the
    /// outer fallthrough schedules a uniform `s_load_dword` ahead of `s_mov_b32 exec, s[save]`.
    #[test]
    fn gpu_collapsed_nested_two_level_waterfall_matches_uncollapsed() {
        use super::super::{kernel, validate};
        use crate::gpu::recomp::runner;

        let mut code = Vec::new();
        code.extend(enc("V_CMP_NE_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 6)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 28), ("SSRC0", 106)]));

        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 40), ("SSRC0", 126)]));
        let outer_pc = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 42), ("SRC0", 12), ("SRC1", 256 + 4)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 41), ("SSRC0", 42)]));
        // Outer body instruction before inner loop: loads V# A from table 0 (`s[2:3] + s12`).
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        let inner_pc = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 256 + 5)]));
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 13), ("VSRC1", 5)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 43), ("SSRC0", 106)]));
        // Inner body: loads V# B from table 0 (`s[2:3] + s13`), reads both buffers and adds them!
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 1), ("SOFFSET", 13), ("OFFSET", 0)]));
        code.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[
            ("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("OFFEN", 1),
        ]));
        code.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[
            ("VDATA", 11), ("VADDR", 0), ("SRSRC", 5), ("SOFFSET", 128), ("OFFEN", 1),
        ]));
        code.extend(enc("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 12), ("SRC0", 256 + 10), ("VSRC1", 11)]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 43), ("SSRC1", 126)]));
        let br_in = code.len();
        let rel_in = ((inner_pc as isize) - ((br_in + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_in as i16) as u16 as u64)]));
        // Inner fallthrough = outer latch
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 41), ("SSRC1", 42)]));
        let br_out = code.len();
        let rel_out = ((outer_pc as isize) - ((br_out + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_out as i16) as u16 as u64)]));
        // Outer fallthrough: compiler schedules a uniform `s_load_dword` AHEAD of `s_mov_b32 exec, s40`!
        code.extend(enc("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 44), ("SBASE", 1), ("SOFFSET", 125), ("OFFSET", 0x80)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 40)]));
        code.extend(enc("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 13), ("SRC0", 44), ("VSRC1", 12)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 28)]));
        code.extend(enc_lit("S_MOV_B32", "ENC_SOP1", &[("SDST", 106), ("SSRC0", 255)], 0));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil_fast = kernel::translate(&code, ko).expect("translate collapsed nested waterfall");
        validate::validate(&dxil_fast).expect("validate collapsed nested waterfall");
        let dis_fast = validate::disassemble(&dxil_fast).expect("disasm collapsed nested waterfall");
        assert!(!dis_fast.contains("dx.op.waveReadLaneAt"), "collapsed nested waterfall must not emit waveReadLaneAt:\n{dis_fast}");

        struct ResetFlag;
        impl Drop for ResetFlag {
            fn drop(&mut self) {
                NO_WATERFALL_COLLAPSE.with(|c| c.set(false));
            }
        }
        NO_WATERFALL_COLLAPSE.with(|c| c.set(true));
        let _guard = ResetFlag;
        let dxil_ref = kernel::translate(&code, ko).expect("translate uncollapsed nested waterfall");
        drop(_guard);
        validate::validate(&dxil_ref).expect("validate uncollapsed nested waterfall");
        let dis_ref = validate::disassemble(&dxil_ref).expect("disasm uncollapsed nested waterfall");
        assert_eq!(dis_ref.matches("call i32 @dx.op.waveReadLaneAt.i32(").count(), 2, "uncollapsed nested reference must have 2 waveReadLaneAt calls:\n{dis_ref}");

        if !matches!(runner::wave32_supported(), Ok(true)) {
            runner::skip_test("no wave32");
            return;
        }

        let mut mem = vec![0u32; 0x100];
        for k in 0..8u32 {
            let desc_dw = (k * 4) as usize;
            let buf_base = 0x100u32 + k * 0x40;
            mem[desc_dw] = buf_base;
            mem[desc_dw + 1] = 0;
            mem[desc_dw + 2] = 64;
            mem[desc_dw + 3] = 0;
            for w in 0..16u32 {
                mem[(buf_base / 4 + w) as usize] = 0x0100_0000 + (k << 12) + w;
            }
        }
        mem[0x80 / 4] = 0x0000_0777; // uniform constant loaded at fallthrough before exec restore

        let mut st = runner::KernelState::default();
        st.sgpr[2] = 0;
        st.sgpr[3] = 0;
        for l in 0..32usize {
            let active = (l % 4) != 1;
            st.vgpr[l][6] = u32::from(active);
            st.vgpr[l][0] = ((l % 16) as u32) * 4;
            st.vgpr[l][4] = if active { ((l % 4) as u32) * 16 } else { 0xDEAD_0000 };
            st.vgpr[l][5] = if active { ((4 + (l % 4)) as u32) * 16 } else { 0xBEEF_0000 };
            st.vgpr[l][12] = 0x5555_0000 + l as u32;
            st.vgpr[l][13] = 0x6666_0000 + l as u32;
        }

        let r_fast = runner::run(&dxil_fast, &st, &mem).expect("GPU run collapsed nested waterfall");
        let r_ref = runner::run(&dxil_ref, &st, &mem).expect("GPU run uncollapsed nested waterfall");
        for l in 0..32usize {
            let active = (l % 4) != 1;
            let ka = (l % 4) as u32;
            let kb = (4 + (l % 4)) as u32;
            let w = (l % 16) as u32;
            let want12 = if active {
                (0x0100_0000 + (ka << 12) + w).wrapping_add(0x0100_0000 + (kb << 12) + w)
            } else {
                0x5555_0000 + l as u32
            };
            let want13 = if active { want12.wrapping_add(0x777) } else { 0x6666_0000 + l as u32 };
            assert_eq!(r_fast.vgpr[l][12], want12, "collapsed nested v12 lane {l}");
            assert_eq!(r_fast.vgpr[l][13], want13, "collapsed nested v13 lane {l}");
            assert_eq!(r_fast.vgpr[l][12], r_ref.vgpr[l][12], "fast vs ref nested v12 lane {l}");
            assert_eq!(r_fast.vgpr[l][13], r_ref.vgpr[l][13], "fast vs ref nested v13 lane {l}");
        }
    }

    #[test]
    fn collapsed_wave32_pixel_shader_waterfall_eliminates_wave_and_quad_ops() {
        use super::super::{kernel, validate};
        use crate::gpu::recomp::PsInterface;

        let mut code = Vec::new();
        // Realistic Wave32 PS bindless T# waterfall (`s_wqm_b32` + `s_load_dwordx8` + `image_sample` implicit LOD).
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        code.extend(enc("S_WQM_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 126)]));
        let loop_pc = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 106)]));
        code.extend(enc("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        code.extend(enc("IMAGE_SAMPLE", "ENC_MIMG", &[
            ("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0xF), ("DIM", 1),
        ]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 32), ("SSRC1", 126)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        code.extend(enc("EXP", "ENC_EXP", &[
            ("EN", 0xF), ("TGT", 0), ("COMPR", 0), ("DONE", 1), ("VM", 1),
            ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 12), ("VSRC3", 13),
        ]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let ps = PsInterface::default();
        let k = kernel::translate_pixel(&code, ko, &ps).expect("translate collapsed Wave32 PS waterfall");
        validate::validate(&k.dxil).expect("validate collapsed Wave32 PS waterfall");
        let dis = validate::disassemble(&k.dxil).expect("disasm collapsed Wave32 PS waterfall");
        assert!(dis.contains("createHandleFromHeap"), "expected bindless heap handle in PS:\n{dis}");
        assert!(dis.contains("dx.op.sample.f32("), "expected implicit-LOD sample in PS:\n{dis}");
        assert!(!dis.contains("dx.op.waveReadLaneAt"), "collapsed PS waterfall must not emit waveReadLaneAt:\n{dis}");
        assert!(!dis.contains("dx.op.waveActiveBallot"), "collapsed PS waterfall + wave-op DCE must drop waveActiveBallot:\n{dis}");
        assert!(!dis.contains("dx.op.quadOp"), "collapsed PS waterfall + wave-op DCE must drop quadOp:\n{dis}");
    }

    #[test]
    fn refuses_collapse_on_review_edge_cases() {
        let base_loop = |body_extra: Vec<u8>, pre_restore: Vec<u8>, post_restore: Vec<u8>| {
            let mut code = Vec::new();
            code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
            let loop_pc = code.len();
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
            code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
            code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 106)]));
            code.extend(body_extra);
            code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
            code.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
            code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
            let br_pc = code.len();
            let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
            code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
            code.extend(pre_restore);
            code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
            code.extend(post_restore);
            code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
            code
        };

        // (1) SCC carry-tainted SGPR (`s_add_u32 s14, s12, s2; s_addc_u32 s15, s3, 0`) live out.
        let mut scc_body = Vec::new();
        scc_body.extend(enc("S_ADD_U32", "ENC_SOP2", &[("SDST", 14), ("SSRC0", 12), ("SSRC1", 2)]));
        scc_body.extend(enc("S_ADDC_U32", "ENC_SOP2", &[("SDST", 15), ("SSRC0", 3), ("SSRC1", 128)]));
        let c_scc = base_loop(
            scc_body,
            Vec::new(),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 15)]),
        );
        let mut cfg = Cfg::build(&c_scc).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse carry-tainted s15 live out");

        // (2) VOP2 `V_CNDMASK_B32` (field: None OPR_VCC) reading VCC at fallthrough.
        let c_cndmask = base_loop(
            Vec::new(),
            Vec::new(),
            enc("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 15), ("SRC0", 256 + 10), ("VSRC1", 11)]),
        );
        let mut cfg = Cfg::build(&c_cndmask).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when VOP2 V_CNDMASK_B32 reads VCC after loop");

        // (3) V_CMPX_EQ_U32 before V_CNDMASK_B32 at fallthrough must NOT falsely kill VCC.
        let mut cmpx_post = Vec::new();
        cmpx_post.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 0)]));
        cmpx_post.extend(enc("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 15), ("SRC0", 256 + 10), ("VSRC1", 11)]));
        let c_cmpx = base_loop(Vec::new(), Vec::new(), cmpx_post);
        let mut cfg = Cfg::build(&c_cmpx).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "V_CMPX must not kill VCC in scalar_live_in");

        // (4) `src_execz` (252) read ahead of `s_mov exec, s30` in fallthrough.
        let c_execz = base_loop(
            Vec::new(),
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 252)]),
            Vec::new(),
        );
        let mut cfg = Cfg::build(&c_execz).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when fallthrough reads src_execz before exec restore");

        // (5) `src_vccz` (251) read at fallthrough.
        let c_vccz = base_loop(
            Vec::new(),
            Vec::new(),
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 251)]),
        );
        let mut cfg = Cfg::build(&c_vccz).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when fallthrough reads src_vccz");

        // (6) SMEM `SOFFSET=126` (EXEC_LO) ahead of `s_mov exec, s30` in fallthrough.
        let c_smem_exec = base_loop(
            Vec::new(),
            enc("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 22), ("SBASE", 1), ("SOFFSET", 126), ("OFFSET", 0)]),
            Vec::new(),
        );
        let mut cfg = Cfg::build(&c_smem_exec).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when fallthrough s_load uses SOFFSET=exec_lo");

        // (7) `strip_noop_exec_save_restore` must not hide upward-exposed read of `s20` earlier in body.
        let mut strip_bad = Vec::new();
        strip_bad.extend(enc("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 15), ("SRC0", 20), ("VSRC1", 0)]));
        strip_bad.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 126)]));
        strip_bad.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 20)]));
        let c_strip_bad = base_loop(strip_bad, Vec::new(), Vec::new());
        let mut cfg = Cfg::build(&c_strip_bad).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse loop-carried read of stripped exec-save reg");

        // (8) Overlapping `iter_reg == mask_reg` (`s_and_saveexec_b32 vcc, vcc; ...; s_andn2_b32 exec, vcc, vcc`).
        let mut c_overlap = Vec::new();
        c_overlap.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let lp = c_overlap.len();
        c_overlap.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c_overlap.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        c_overlap.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 106), ("SSRC0", 106)]));
        c_overlap.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c_overlap.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
        c_overlap.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 106), ("SSRC1", 106)]));
        let bp = c_overlap.len();
        let rel = ((lp as isize) - ((bp + 4) as isize)) / 4;
        c_overlap.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        c_overlap.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c_overlap.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c_overlap).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse S_ANDN2 with iter_reg == mask_reg");

        // (9) Irreducible CFG where `Cfg::make_reducible` clones the inner waterfall block:
        // `entry` branches `Cond(outer_pre, inner)` so `pos[outer] < pos[inner]`, making `h = outer`
        // and cloning `inner` (two reachable blocks share `inner_pc`).
        let mut c_irred = Vec::new();
        c_irred.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 40), ("SSRC0", 126)]));
        let entry_br_off = c_irred.len();
        c_irred.extend(enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0)]));
        // Fallthrough jumps straight into `inner_pc` (bypassing outer waterfall).
        let fall_jmp_off = c_irred.len();
        c_irred.extend(enc("S_BRANCH", "ENC_SOPP", &[("SIMM16", 0)]));
        // Taken target (`outer_pre`) enters `outer_pc`.
        let outer_pc = c_irred.len();
        let rel_outer = ((outer_pc as isize) - ((entry_br_off + 4) as isize)) / 4;
        let patched_entry = enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", (rel_outer as i16) as u16 as u64)]);
        c_irred[entry_br_off..entry_br_off + 4].copy_from_slice(&patched_entry);
        c_irred.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c_irred.extend(enc("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 42), ("SRC0", 12), ("SRC1", 256 + 4)]));
        c_irred.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 41), ("SSRC0", 42)]));
        let inner_pc = c_irred.len();
        let rel_inner = ((inner_pc as isize) - ((fall_jmp_off + 4) as isize)) / 4;
        let patched_fall = enc("S_BRANCH", "ENC_SOPP", &[("SIMM16", (rel_inner as i16) as u16 as u64)]);
        c_irred[fall_jmp_off..fall_jmp_off + 4].copy_from_slice(&patched_fall);
        c_irred.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 256 + 5)]));
        c_irred.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 13), ("VSRC1", 5)]));
        c_irred.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 43), ("SSRC0", 106)]));
        c_irred.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c_irred.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 2), ("SOFFSET", 13), ("OFFSET", 0)]));
        c_irred.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
        c_irred.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 11), ("VADDR", 0), ("SRSRC", 5), ("SOFFSET", 128)]));
        c_irred.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 43), ("SSRC1", 126)]));
        let br_in = c_irred.len();
        let rel_in = ((inner_pc as isize) - ((br_in + 4) as isize)) / 4;
        c_irred.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_in as i16) as u16 as u64)]));
        c_irred.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 41), ("SSRC1", 42)]));
        let br_out = c_irred.len();
        let rel_out = ((outer_pc as isize) - ((br_out + 4) as isize)) / 4;
        c_irred.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_out as i16) as u16 as u64)]));
        c_irred.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 40)]));
        c_irred.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c_irred).unwrap();
        let dup_inner = cfg.rpo.iter().filter(|&&b| cfg.blocks[b].pc == inner_pc as u64).count();
        assert_eq!(dup_inner, 2, "irreducible CFG must clone inner_pc to exercise pc_counts guard");
        let seeds = collapse(&mut cfg, false, false, None);
        assert!(seeds.is_empty(), "must refuse collapsing PC-duplicated irreducible waterfall blocks");

        // (10) `no_merge_pc` pins `gs_start` so `merge_trivial_jumps` never merges across it.
        let mut c_gs = Vec::new();
        c_gs.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let lp = c_gs.len();
        c_gs.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c_gs.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        c_gs.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 106)]));
        c_gs.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c_gs.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
        c_gs.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
        let bp = c_gs.len();
        let rel = ((lp as isize) - ((bp + 4) as isize)) / 4;
        c_gs.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        let gs_pc = c_gs.len() as u64;
        c_gs.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c_gs.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c_gs).unwrap();
        let seeds = collapse(&mut cfg, false, false, Some(gs_pc));
        assert!(!seeds.is_empty(), "ES waterfall loop itself should still collapse");
        assert!(
            cfg.rpo.iter().any(|&b| cfg.blocks[b].pc == gs_pc),
            "merge_trivial_jumps must preserve gs_start block at pc={gs_pc:#x}"
        );

        // (11) `V_CMPX_EQ_U32` SDWA with `SD=1, SDST=12` at fallthrough writes only EXEC, NOT `s12`,
        // so `s12` remains live out and the waterfall must NOT collapse.
        let mut cmpx_sdwa_post = Vec::new();
        // Raw 2-dword encoding of `V_CMPX_EQ_U32` (ENC_VOPC op=210, SRC0=0xF9 SDWA, VSRC1=0)
        // + SDWA word (SRC0=0, SD=1, SDST=12 -> bits [15]=1, [14:8]=12).
        let base_cmpx = enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 0xF9), ("VSRC1", 0)]);
        cmpx_sdwa_post.extend_from_slice(&base_cmpx);
        let sdwa_word: u32 = (1u32 << 15) | (12u32 << 8);
        cmpx_sdwa_post.extend_from_slice(&sdwa_word.to_le_bytes());
        cmpx_sdwa_post.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 12)]));
        let c_cmpx_sdwa = base_loop(Vec::new(), Vec::new(), cmpx_sdwa_post);
        let mut cfg = Cfg::build(&c_cmpx_sdwa).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "V_CMPX SDWA SD=1 must not kill s12 in scalar_live_in");

        // (12) Positive: bindless `GLOBAL_LOAD_DWORD` waterfall (with SADDR=s[12:13] and
        // a second `GLOBAL_LOAD_DWORD` with SADDR=0x7F OFF, LDS=0) MUST collapse.
        let mut c_glbl = Vec::new();
        c_glbl.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let lp = c_glbl.len();
        c_glbl.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c_glbl.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 256 + 5)]));
        c_glbl.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        c_glbl.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 106)]));
        let glbl_pc = c_glbl.len() as u64;
        c_glbl.extend(enc("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 10), ("ADDR", 0), ("SADDR", 12), ("OFFSET", 0)]));
        c_glbl.extend(enc("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 11), ("ADDR", 2), ("SADDR", 0x7F), ("OFFSET", 0)]));
        c_glbl.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
        let bp = c_glbl.len();
        let rel = ((lp as isize) - ((bp + 4) as isize)) / 4;
        c_glbl.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        c_glbl.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c_glbl.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c_glbl).unwrap();
        let seeds = collapse(&mut cfg, false, false, None);
        assert_eq!(seeds.get(&glbl_pc), Some(&vec![(12, 4), (13, 5)]), "GLOBAL_LOAD_DWORD waterfall (LDS=0, SADDR=12 / 0x7F) must collapse");
    }

    #[test]
    fn strip_noop_exec_save_restore_enables_nested_collapse_with_inner_save() {
        // Outer waterfall encloses an inner waterfall that has its own `s_mov s45, exec; ...; s_mov exec, s45`.
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 40), ("SSRC0", 126)]));
        let outer_pc = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 42), ("SRC0", 12), ("SRC1", 256 + 4)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 41), ("SSRC0", 42)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 45), ("SSRC0", 126)]));
        let inner_pc = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 256 + 5)]));
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 13), ("VSRC1", 5)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 43), ("SSRC0", 106)]));
        let first_body_pc = code.len() as u64;
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 8), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        code.extend(enc("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 2), ("SOFFSET", 13), ("OFFSET", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0xF), ("DIM", 1),
        ]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 43), ("SSRC1", 126)]));
        let br_in = code.len();
        let rel_in = ((inner_pc as isize) - ((br_in + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_in as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 45)]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 41), ("SSRC1", 42)]));
        let br_out = code.len();
        let rel_out = ((outer_pc as isize) - ((br_out + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_out as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 40)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        let seeds = collapse(&mut cfg, false, false, None);
        assert!(cfg.headers.is_empty(), "both outer and inner loops with inner exec save/restore should collapse");
        assert_eq!(seeds.get(&first_body_pc), Some(&vec![(12, 4), (13, 5)]));
    }

    #[test]
    fn gpu_collapsed_waterfall_works_in_compact_mode() {
        use super::super::{kernel, validate};
        use crate::gpu::recomp::runner;

        // Build two identical collapsed bindless V# waterfall bodies (both writing `v10`, using
        // identical `s_load_dwordx4 s[16:19], s[2:3], s12` + `buffer_load_dword v10`) separated
        // by a branch on `s0` so `merge_trivial_jumps` keeps them as distinct blocks and
        // `compact::plan` MUST keep their classes separate by `waterfall_seeds` (`v4` vs `v5`)!
        let mut code = Vec::new();
        code.extend(enc("V_CMP_NE_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 6)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 28), ("SSRC0", 106)]));
        code.extend(enc("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)]));
        let br_branch_off = code.len();
        code.extend(enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0)]));

        // Path A (`s0 != 0`): seeds `s12 <- v4`
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let lp_a = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 106)]));
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        code.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[
            ("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("OFFEN", 1),
        ]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
        let bp_a = code.len();
        let rel_a = ((lp_a as isize) - ((bp_a + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_a as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        let jmp_end_off = code.len();
        code.extend(enc("S_BRANCH", "ENC_SOPP", &[("SIMM16", 0)]));

        // Path B (`s0 == 0`): identical body bytes, but seeds `s12 <- v5`!
        let path_b_pc = code.len();
        let rel_b_entry = ((path_b_pc as isize) - ((br_branch_off + 4) as isize)) / 4;
        let patched_br = enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", (rel_b_entry as i16) as u16 as u64)]);
        code[br_branch_off..br_branch_off + 4].copy_from_slice(&patched_br);
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let lp_b = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 5)]));
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 5)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 106)]));
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        code.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[
            ("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("OFFEN", 1),
        ]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
        let bp_b = code.len();
        let rel_b = ((lp_b as isize) - ((bp_b + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_b as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));

        let join_pc = code.len();
        let rel_end = ((join_pc as isize) - ((jmp_end_off + 4) as isize)) / 4;
        let patched_jmp = enc("S_BRANCH", "ENC_SOPP", &[("SIMM16", (rel_end as i16) as u16 as u64)]);
        code[jmp_end_off..jmp_end_off + 4].copy_from_slice(&patched_jmp);
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 28)]));
        code.extend(enc_lit("S_MOV_B32", "ENC_SOP1", &[("SDST", 106), ("SSRC0", 255)], 0));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let k_compact = kernel::translate_full_as(&code, ko, true).expect("translate compact collapsed waterfall");
        validate::validate(&k_compact.dxil).expect("validate compact collapsed waterfall");
        let k_plain = kernel::translate_full_as(&code, ko, false).expect("translate plain collapsed waterfall");
        validate::validate(&k_plain.dxil).expect("validate plain collapsed waterfall");

        if !matches!(runner::wave32_supported(), Ok(true)) {
            runner::skip_test("no wave32");
            return;
        }

        let mut mem = vec![0u32; 0x100];
        for k in 0..8u32 {
            let desc_dw = (k * 4) as usize;
            let buf_base = 0x100u32 + k * 0x40;
            mem[desc_dw] = buf_base;
            mem[desc_dw + 2] = 64;
            for w in 0..16u32 {
                mem[(buf_base / 4 + w) as usize] = 0xC000_0000 | (k << 8) | w;
            }
        }
        for sel_path in [0u32, 1u32] {
            let mut st = runner::KernelState::default();
            st.sgpr[0] = sel_path;
            for l in 0..32usize {
                let active = (l % 3) != 0;
                st.vgpr[l][6] = u32::from(active);
                st.vgpr[l][0] = ((l % 16) as u32) * 4;
                st.vgpr[l][4] = if active { ((l % 8) as u32) * 16 } else { 0xDEAD_0000 };
                st.vgpr[l][5] = if active { (((l * 5 + 1) % 8) as u32) * 16 } else { 0xBEEF_0000 };
                st.vgpr[l][10] = 0x3333_0000 + l as u32;
            }
            let r_compact = runner::run(&k_compact.dxil, &st, &mem).expect("GPU run compact collapsed waterfall");
            let r_plain = runner::run(&k_plain.dxil, &st, &mem).expect("GPU run plain collapsed waterfall");
            for l in 0..32usize {
                assert_eq!(r_compact.vgpr[l][10], r_plain.vgpr[l][10], "compact vs plain v10 path={sel_path} lane={l}");
            }
        }
    }

    #[test]
    fn collapses_vcmpx_idiom_v1_and_v2_wave32_and_wave64() {
        use super::super::{kernel, validate};
        use crate::gpu::recomp::PsInterface;

        // 1. Idiom V1: `s_mov s_iter, exec` in header + `v_cmpx_eq_u32` + 1-inst `s_andn2 exec, s_iter, exec`.
        let mut c_v1 = Vec::new();
        c_v1.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let lp = c_v1.len();
        c_v1.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 126)]));
        c_v1.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c_v1.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        let body_pc = c_v1.len() as u64;
        c_v1.extend(enc("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c_v1.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0xF), ("DIM", 1),
        ]));
        c_v1.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
        let bp = c_v1.len();
        let rel = ((lp as isize) - ((bp + 4) as isize)) / 4;
        c_v1.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        c_v1.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c_v1.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c_v1).unwrap();
        let seeds = collapse(&mut cfg, false, false, None);
        assert_eq!(seeds.get(&body_pc), Some(&vec![(12, 4)]), "Idiom V1 V_CMPX should collapse");
        assert!(cfg.headers.is_empty());

        // 2. Idiom V2 Form 2a (`s_andn2 s_rem, s_rem, exec; s_mov exec, s_rem`) across a Wave32 PS
        //    with `s_wqm_b32`, transitive copy chain, and an `if/else` diamond before the loop!
        let mut c_ps = Vec::new();
        c_ps.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        c_ps.extend(enc("S_WQM_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)]));
        c_ps.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 126)]));
        c_ps.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 31)])); // transitive s_rem = s31 = exec
        // Diamond branch (`s_cbranch_scc1`) that does NOT modify s32 or exec.
        let br_dia = c_ps.len();
        c_ps.extend(enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0)]));
        c_ps.extend(enc("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 256 + 4), ("VSRC1", 5)]));
        let jmp_dia = c_ps.len();
        c_ps.extend(enc("S_BRANCH", "ENC_SOPP", &[("SIMM16", 0)]));
        let else_pc = c_ps.len();
        let rel_else = ((else_pc as isize) - ((br_dia + 4) as isize)) / 4;
        c_ps[br_dia..br_dia + 4].copy_from_slice(&enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", (rel_else as i16) as u16 as u64)]));
        c_ps.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 256 + 5)]));
        let join_pc = c_ps.len();
        let rel_join = ((join_pc as isize) - ((jmp_dia + 4) as isize)) / 4;
        c_ps[jmp_dia..jmp_dia + 4].copy_from_slice(&enc("S_BRANCH", "ENC_SOPP", &[("SIMM16", (rel_join as i16) as u16 as u64)]));
        let lp = c_ps.len();
        c_ps.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c_ps.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        c_ps.extend(enc("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c_ps.extend(enc("IMAGE_SAMPLE", "ENC_MIMG", &[
            ("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0xF), ("DIM", 1),
        ]));
        c_ps.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 32), ("SSRC0", 32), ("SSRC1", 126)]));
        c_ps.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        let bp = c_ps.len();
        let rel = ((lp as isize) - ((bp + 4) as isize)) / 4;
        c_ps.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        c_ps.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c_ps.extend(enc("EXP", "ENC_EXP", &[
            ("EN", 0xF), ("TGT", 0), ("COMPR", 0), ("DONE", 1), ("VM", 1),
            ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 12), ("VSRC3", 13),
        ]));
        c_ps.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let k = kernel::translate_pixel(&c_ps, ko, &PsInterface::default()).expect("translate Wave32 PS V_CMPX waterfall");
        validate::validate(&k.dxil).expect("validate Wave32 PS V_CMPX waterfall");
        let dis = validate::disassemble(&k.dxil).expect("disasm Wave32 PS V_CMPX waterfall");
        assert!(dis.contains("createHandleFromHeap"), "expected bindless heap handle:\n{dis}");
        assert!(dis.contains("dx.op.sample.f32("), "expected implicit-LOD sample:\n{dis}");
        assert!(!dis.contains("dx.op.waveReadLaneAt"), "collapsed V_CMPX PS must not emit waveReadLaneAt:\n{dis}");
        assert!(!dis.contains("dx.op.waveActiveBallot"), "collapsed V_CMPX PS must drop waveActiveBallot:\n{dis}");
        assert!(!dis.contains("dx.op.quadReadLaneAt"), "collapsed V_CMPX PS must drop quadReadLaneAt:\n{dis}");
        assert!(!dis.contains("dx.op.quadOp"), "collapsed V_CMPX PS must drop quadOp:\n{dis}");

        // 3. Wave64 Idiom V2 Form 2b (`s_andn2_b64 exec, s_rem, exec; s_mov_b64 s_rem, exec`)
        //    with `V_CMPX_EQ_U64` + multi-dword `V_CMPX_EQ_U32`.
        let mut c_w64 = Vec::new();
        c_w64.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        c_w64.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 30)]));
        c_w64.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        let lp64 = c_w64.len();
        c_w64.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256 + 4)]));
        c_w64.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 256 + 5)]));
        c_w64.extend(enc("V_CMPX_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 4)]));
        c_w64.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 256 + 6)]));
        c_w64.extend(enc("V_CMPX_EQ_U32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 256 + 6), ("SRC1", 10)]));
        let b64_pc = c_w64.len() as u64;
        c_w64.extend(enc("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 12), ("ADDR", 0), ("SADDR", 8), ("OFFSET", 0)]));
        c_w64.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 10), ("OFFSET", 0)]));
        c_w64.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 13), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
        c_w64.extend(enc("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 32), ("SSRC1", 126)]));
        c_w64.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let bp64 = c_w64.len();
        let rel64 = ((lp64 as isize) - ((bp64 + 4) as isize)) / 4;
        c_w64.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel64 as i16) as u16 as u64)]));
        c_w64.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c_w64.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg64 = Cfg::build(&c_w64).unwrap();
        let seeds64 = collapse(&mut cfg64, true, false, None);
        assert_eq!(seeds64.get(&b64_pc), Some(&vec![(8, 4), (9, 5), (10, 6)]), "Wave64 V_CMPX_EQ_U64 + VOP3 V_CMPX_EQ_U32 Form 2b should collapse");
        assert!(cfg64.headers.is_empty());
    }

    #[test]
    fn refuses_unsafe_vcmpx_waterfalls() {
        let build_v2 = |pre: Vec<u8>, body_extra: Vec<u8>, post_extra: Vec<u8>| {
            let mut code = Vec::new();
            code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
            code.extend(pre);
            let lp = code.len();
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
            code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
            code.extend(body_extra);
            code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
            code.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
            code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 32), ("SSRC0", 32), ("SSRC1", 126)]));
            code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
            let bp = code.len();
            let rel = ((lp as isize) - ((bp + 4) as isize)) / 4;
            code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
            code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
            code.extend(post_extra);
            code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
            code
        };

        // Sanity positive baseline: `s_mov s32, exec` collapses.
        let ok = build_v2(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]), Vec::new(), Vec::new());
        let mut cfg = Cfg::build(&ok).unwrap();
        assert!(!collapse(&mut cfg, false, false, None).is_empty(), "baseline V2 should collapse");

        // (1) Missing `s_rem = exec` initialization.
        let c1 = build_v2(Vec::new(), Vec::new(), Vec::new());
        let mut cfg = Cfg::build(&c1).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when s_rem not proven equal to exec");

        // (2) `s_rem` clobbered by `s_cmov_b32` after `s_mov s32, exec`.
        let mut pre2 = enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]);
        pre2.extend(enc("S_CMOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 128)]));
        let c2 = build_v2(pre2, Vec::new(), Vec::new());
        let mut cfg = Cfg::build(&c2).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when s_cmov may modify s_rem");

        // (2b) `s_movreld_b32` (indirect SGPR write via M0) after `s_mov s32, exec`.
        let mut pre2b = enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]);
        pre2b.extend(enc("S_MOVRELD_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 128)]));
        let c2b = build_v2(pre2b, Vec::new(), Vec::new());
        let mut cfg = Cfg::build(&c2b).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when s_movreld may clobber s_rem");

        // (3) `exec` narrowed by `v_cmpx_eq_u32` after `s_mov s32, exec`.
        let mut pre3 = enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]);
        pre3.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 6)]));
        let c3 = build_v2(pre3, Vec::new(), Vec::new());
        let mut cfg = Cfg::build(&c3).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when exec changes after s_mov s_rem, exec");

        // (4) `s_rem` initialized on only ONE of two diamond predecessors.
        let mut c4 = Vec::new();
        c4.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let br4 = c4.len();
        c4.extend(enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0)]));
        c4.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let lp4 = c4.len();
        let rel4 = ((lp4 as isize) - ((br4 + 4) as isize)) / 4;
        c4[br4..br4 + 4].copy_from_slice(&enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", (rel4 as i16) as u16 as u64)]));
        c4.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c4.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        c4.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c4.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
        c4.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 32), ("SSRC0", 32), ("SSRC1", 126)]));
        c4.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        let bp4 = c4.len();
        let rel_l4 = ((lp4 as isize) - ((bp4 + 4) as isize)) / 4;
        c4.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_l4 as i16) as u16 as u64)]));
        c4.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c4.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c4).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when s_rem = exec holds on only one predecessor");

        // (5) `s_rem` live out at fallthrough.
        let c5 = build_v2(
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]),
            Vec::new(),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 32)]),
        );
        let mut cfg = Cfg::build(&c5).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when s_rem is live out");

        // (6) Body reads `s_rem` or overwrites `s_rem`.
        let c6a = build_v2(
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 32)]),
            Vec::new(),
        );
        let mut cfg = Cfg::build(&c6a).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when body reads s_rem");
        let c6b = build_v2(
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]),
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 128)]),
            Vec::new(),
        );
        let mut cfg = Cfg::build(&c6b).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse when body writes s_rem");

        // (7) `s_mov s_iter, exec` AFTER `v_cmpx_eq_u32` (invalid Idiom V1).
        let mut c7 = Vec::new();
        c7.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let lp7 = c7.len();
        c7.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c7.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        c7.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 126)]));
        c7.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c7.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
        c7.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
        let bp7 = c7.len();
        let rel7 = ((lp7 as isize) - ((bp7 + 4) as isize)) / 4;
        c7.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel7 as i16) as u16 as u64)]));
        c7.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c7.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c7).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse s_mov s_iter, exec after v_cmpx");

        // (7b) `s_mov s_iter, exec` BETWEEN two `v_cmpx_eq_u32` compares (invalid Idiom V1:
        //      saves already-narrowed EXEC after first `v_cmpx`, then second `v_cmpx` finishes header).
        let mut c7b = Vec::new();
        c7b.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let lp7b = c7b.len();
        c7b.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c7b.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        c7b.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 126)]));
        c7b.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 256 + 5)]));
        c7b.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 13), ("VSRC1", 5)]));
        c7b.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c7b.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
        c7b.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
        let bp7b = c7b.len();
        let rel7b = ((lp7b as isize) - ((bp7b + 4) as isize)) / 4;
        c7b.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel7b as i16) as u16 as u64)]));
        c7b.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c7b.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c7b).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse s_mov s_iter, exec between two v_cmpx compares");

        // (8) Loop at shader entry block (even with an external backedge setting s_rem = exec).
        let mut c8 = Vec::new();
        c8.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c8.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        c8.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c8.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
        c8.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 32), ("SSRC0", 32), ("SSRC1", 126)]));
        c8.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        let bp8 = c8.len();
        let rel8 = (0isize - ((bp8 + 4) as isize)) / 4;
        c8.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel8 as i16) as u16 as u64)]));
        c8.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c8.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let back8 = c8.len();
        let rel_back8 = (0isize - ((back8 + 4) as isize)) / 4;
        c8.extend(enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", (rel_back8 as i16) as u16 as u64)]));
        c8.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c8).unwrap();
        assert!(collapse(&mut cfg, false, false, None).is_empty(), "must refuse V2 loop at shader entry block");

        // (9) Wave64 partial overlap in `entry_reg_equals_exec` (`s[10:11]` vs `s[11:12]`).
        let mut c9 = Vec::new();
        c9.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        c9.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 11), ("SSRC0", 20)]));
        c9.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 20)])); // clobbers s11!
        c9.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 10)]));
        c9.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 11)])); // exec = (s11=s21, s12=s21) != s[20:21]!
        let lp9 = c9.len();
        c9.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c9.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        c9.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c9.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
        c9.extend(enc("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 32), ("SSRC0", 32), ("SSRC1", 126)]));
        c9.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        let bp9 = c9.len();
        let rel9 = ((lp9 as isize) - ((bp9 + 4) as isize)) / 4;
        c9.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel9 as i16) as u16 as u64)]));
        c9.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c9.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c9).unwrap();
        assert!(collapse(&mut cfg, true, false, None).is_empty(), "must refuse Wave64 overlapping s[10:11]/s[11:12] copy chain");

        // (9b) Wave64 partial overlap on `dst == exec_cur` (`s[11:12]` clobbers `s11` of `s[10:11]`).
        let mut c9b = Vec::new();
        c9b.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        c9b.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 20)]));
        c9b.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 11), ("SSRC0", 20)])); // clobbers s11!
        c9b.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 10)]));
        c9b.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 11)]));
        let lp9b = c9b.len();
        c9b.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c9b.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        c9b.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c9b.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
        c9b.extend(enc("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 32), ("SSRC0", 32), ("SSRC1", 126)]));
        c9b.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        let bp9b = c9b.len();
        let rel9b = ((lp9b as isize) - ((bp9b + 4) as isize)) / 4;
        c9b.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel9b as i16) as u16 as u64)]));
        c9b.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c9b.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c9b).unwrap();
        assert!(collapse(&mut cfg, true, false, None).is_empty(), "must refuse Wave64 overlapping exec_cur copy chain");

        // (9c) Wave64 partial-overlap clobber of `s_rem` high half (`s[33:34]` overwrites `s33`).
        let mut c9c = Vec::new();
        c9c.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        c9c.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        c9c.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 33), ("SSRC0", 20)])); // clobbers s33!
        let lp9c = c9c.len();
        c9c.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        c9c.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        c9c.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        c9c.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128)]));
        c9c.extend(enc("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 32), ("SSRC0", 32), ("SSRC1", 126)]));
        c9c.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        let bp9c = c9c.len();
        let rel9c = ((lp9c as isize) - ((bp9c + 4) as isize)) / 4;
        c9c.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel9c as i16) as u16 as u64)]));
        c9c.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        c9c.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        let mut cfg = Cfg::build(&c9c).unwrap();
        assert!(collapse(&mut cfg, true, false, None).is_empty(), "must refuse Wave64 partial clobber of s_rem high half");
    }

    /// Live RTX GPU differential proof for all three `V_CMPX` waterfall idioms (Idiom V1,
    /// Idiom V2 Form 2a with transitive `s_mov` copy chain, and Idiom V2 Form 2b) executed
    /// back-to-back with inactive lanes and divergent per-lane bindless `V#` descriptors.
    #[test]
    fn gpu_collapsed_vcmpx_waterfalls_match_uncollapsed() {
        use super::super::{kernel, validate};
        use crate::gpu::recomp::runner;

        let mut code = Vec::new();
        code.extend(enc("V_CMP_NE_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 6)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 28), ("SSRC0", 106)]));

        // Loop 1 (Idiom V1): `s_mov s31, exec` in header + `v_cmpx_eq_u32` + `s_andn2 exec, s31, exec` -> `v10`.
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let lp1 = code.len();
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 126)]));
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 4)]));
        code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 4)]));
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        code.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[
            ("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("OFFEN", 1),
        ]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
        let bp1 = code.len();
        let rel1 = ((lp1 as isize) - ((bp1 + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel1 as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));

        // Loop 2 (Idiom V2 Form 2a): transitive `s_mov s32, s30` (where `exec = s30`) +
        // `v_cmpx_eq_u32` + `s_andn2 s32, s32, exec; s_mov exec, s32` -> `v11`.
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 30)]));
        let lp2 = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 5)]));
        code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 5)]));
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        code.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[
            ("VDATA", 11), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("OFFEN", 1),
        ]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 32), ("SSRC0", 32), ("SSRC1", 126)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        let bp2 = code.len();
        let rel2 = ((lp2 as isize) - ((bp2 + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel2 as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));

        // Loop 3 (Idiom V2 Form 2b): `s_mov s33, exec` + `v_cmpx_eq_u32` +
        // `s_andn2 exec, s33, exec; s_mov s33, exec` -> `v12`.
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 33), ("SSRC0", 126)]));
        let lp3 = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 7)]));
        code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 7)]));
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 1), ("SOFFSET", 12), ("OFFSET", 0)]));
        code.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[
            ("VDATA", 12), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("OFFEN", 1),
        ]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 33), ("SSRC1", 126)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 33), ("SSRC0", 126)]));
        let bp3 = code.len();
        let rel3 = ((lp3 as isize) - ((bp3 + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel3 as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 28)]));
        code.extend(enc_lit("S_MOV_B32", "ENC_SOP1", &[("SDST", 106), ("SSRC0", 255)], 0));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil_fast = kernel::translate(&code, ko).expect("translate collapsed V_CMPX waterfalls");
        validate::validate(&dxil_fast).expect("validate collapsed V_CMPX waterfalls");
        let dis_fast = validate::disassemble(&dxil_fast).expect("disasm collapsed V_CMPX waterfalls");
        assert!(!dis_fast.contains("dx.op.waveReadLaneAt"), "all 3 V_CMPX waterfalls must collapse:\n{dis_fast}");

        struct ResetFlag;
        impl Drop for ResetFlag {
            fn drop(&mut self) {
                NO_WATERFALL_COLLAPSE.with(|c| c.set(false));
            }
        }
        NO_WATERFALL_COLLAPSE.with(|c| c.set(true));
        let _guard = ResetFlag;
        let dxil_ref = kernel::translate(&code, ko).expect("translate uncollapsed V_CMPX waterfalls");
        drop(_guard);
        validate::validate(&dxil_ref).expect("validate uncollapsed V_CMPX waterfalls");
        let dis_ref = validate::disassemble(&dxil_ref).expect("disasm uncollapsed V_CMPX waterfalls");
        assert_eq!(
            dis_ref.matches("call i32 @dx.op.waveReadLaneAt.i32(").count(),
            3,
            "uncollapsed reference must keep all 3 V_CMPX loops:\n{dis_ref}"
        );

        if !matches!(runner::wave32_supported(), Ok(true)) {
            runner::skip_test("no wave32");
            return;
        }

        let mut mem = vec![0u32; 0x100];
        for k in 0..8u32 {
            let desc_dw = (k * 4) as usize;
            let buf_base = 0x100u32 + k * 0x40;
            mem[desc_dw] = buf_base;
            mem[desc_dw + 2] = 64;
            for w in 0..16u32 {
                mem[(buf_base / 4 + w) as usize] = 0xE000_0000 | (k << 8) | w;
            }
        }

        let mut st = runner::KernelState::default();
        for l in 0..32usize {
            let active = (l % 6) != 2;
            st.vgpr[l][6] = u32::from(active);
            st.vgpr[l][0] = ((l % 16) as u32) * 4;
            st.vgpr[l][4] = if active { ((l % 8) as u32) * 16 } else { 0xDEAD_0000 };
            st.vgpr[l][5] = if active { (((l * 3 + 1) % 8) as u32) * 16 } else { 0xBEEF_0000 };
            st.vgpr[l][7] = if active { (((l * 5 + 3) % 8) as u32) * 16 } else { 0xCAFE_0000 };
            st.vgpr[l][10] = 0x1010_0000 + l as u32;
            st.vgpr[l][11] = 0x2020_0000 + l as u32;
            st.vgpr[l][12] = 0x3030_0000 + l as u32;
        }

        let r_fast = runner::run(&dxil_fast, &st, &mem).expect("GPU run collapsed V_CMPX waterfalls");
        let r_ref = runner::run(&dxil_ref, &st, &mem).expect("GPU run uncollapsed V_CMPX waterfalls");
        for l in 0..32usize {
            let active = (l % 6) != 2;
            let w = (l % 16) as u32;
            let w10 = if active { 0xE000_0000 | (((l % 8) as u32) << 8) | w } else { 0x1010_0000 + l as u32 };
            let w11 = if active { 0xE000_0000 | ((((l * 3 + 1) % 8) as u32) << 8) | w } else { 0x2020_0000 + l as u32 };
            let w12 = if active { 0xE000_0000 | ((((l * 5 + 3) % 8) as u32) << 8) | w } else { 0x3030_0000 + l as u32 };
            assert_eq!(r_fast.vgpr[l][10], w10, "V1 v10 lane {l}");
            assert_eq!(r_fast.vgpr[l][11], w11, "V2a v11 lane {l}");
            assert_eq!(r_fast.vgpr[l][12], w12, "V2b v12 lane {l}");
            assert_eq!(r_fast.vgpr[l][10], r_ref.vgpr[l][10], "fast vs ref V1 lane {l}");
            assert_eq!(r_fast.vgpr[l][11], r_ref.vgpr[l][11], "fast vs ref V2a lane {l}");
            assert_eq!(r_fast.vgpr[l][12], r_ref.vgpr[l][12], "fast vs ref V2b lane {l}");
        }
    }

    #[test]
    fn collapsed_waterfall_smem_forces_nonuniform_heap_handles() {
        use super::super::{kernel, validate};
        use crate::gpu::recomp::{HEAP_FLAT, HEAP_WINDOWS};

        struct ResetFlag(bool);
        impl Drop for ResetFlag {
            fn drop(&mut self) {
                NO_WATERFALL_COLLAPSE.with(|c| c.set(self.0));
            }
        }

        let build = |smem_op: &str, sbase: u64| -> Vec<u8> {
            let mut code = Vec::new();
            code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
            let lp = code.len();
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 0)]));
            code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 0)]));
            code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 106)]));
            code.extend(enc(
                smem_op,
                "ENC_SMEM",
                &[("SDATA", 16), ("SBASE", sbase), ("SOFFSET", 12), ("OFFSET", 0)],
            ));
            code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 16)]));
            code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
            let bp = code.len();
            let rel = ((lp as isize) - ((bp + 4) as isize)) / 4;
            code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
            code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
            code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
            code
        };

        let s_load_code = build("S_LOAD_DWORD", 1);
        let s_buf_code = build("S_BUFFER_LOAD_DWORD", 0);
        let _unif = crate::gpu::recomp::emit::set_uniform_mem_handles_for_test(true);

        let count_handles = |dis: &str| -> (usize, usize) {
            let nonunif = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 true)"))
                .count();
            let unif = dis
                .lines()
                .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 false)"))
                .count();
            (nonunif, unif)
        };

        for (label, code, mem_windows) in [
            ("s_load_flat", &s_load_code, 4 | HEAP_WINDOWS | HEAP_FLAT),
            ("s_load_guarded", &s_load_code, 4 | HEAP_WINDOWS),
            ("s_buffer_load_flat", &s_buf_code, 4 | HEAP_WINDOWS | HEAP_FLAT),
            ("s_buffer_load_guarded", &s_buf_code, 4 | HEAP_WINDOWS),
        ] {
            let ko = kernel::KernelOptions { wave64: false, split: false, mem_windows, sampler_base: 0 };

            let prev = NO_WATERFALL_COLLAPSE.with(|c| c.replace(false));
            let _reset_c = ResetFlag(prev);
            let dxil_collapsed = kernel::translate(code, ko).expect("translate collapsed SMEM waterfall");
            drop(_reset_c);
            validate::validate(&dxil_collapsed).expect("validate collapsed SMEM waterfall");
            let dis_collapsed = validate::disassemble(&dxil_collapsed).expect("disasm collapsed SMEM waterfall");
            assert!(
                !dis_collapsed.contains("dx.op.waveReadLaneAt"),
                "{label}: expected waterfall loop to collapse:\n{dis_collapsed}"
            );
            let (nonunif_c, unif_c) = count_handles(&dis_collapsed);
            assert!(
                nonunif_c >= 1 && unif_c == 0,
                "{label}: collapsed waterfall SMEM must force nonUniform=true (nonunif={nonunif_c}, unif={unif_c}):\n{dis_collapsed}"
            );

            let prev = NO_WATERFALL_COLLAPSE.with(|c| c.replace(true));
            let _reset_r = ResetFlag(prev);
            let dxil_ref = kernel::translate(code, ko).expect("translate uncollapsed SMEM waterfall");
            drop(_reset_r);
            validate::validate(&dxil_ref).expect("validate uncollapsed SMEM waterfall");
            let dis_ref = validate::disassemble(&dxil_ref).expect("disasm uncollapsed SMEM waterfall");
            assert!(
                dis_ref.contains("dx.op.waveReadLaneAt"),
                "{label}: uncollapsed reference must keep waterfall loop:\n{dis_ref}"
            );
            let (nonunif_r, unif_r) = count_handles(&dis_ref);
            assert!(
                nonunif_r >= 1 && unif_r == 0,
                "{label}: uncollapsed SMEM with V_READFIRSTLANE must fail closed with nonUniform=true (nonunif={nonunif_r}, unif={unif_r}):\n{dis_ref}"
            );
        }
    }

    #[test]
    fn waterfall_with_s_waitcnt_still_collapses_under_x64_lds_mask_demand() {
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let lp = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 0)]));
        code.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 0)]));
        code.extend(enc("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 31), ("SSRC0", 106)]));
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 0), ("SOFFSET", 12), ("OFFSET", 0)]));
        code.extend(enc("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]));
        code.extend(enc("S_WAITCNT_VMCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]));
        code.extend(enc("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]));
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 16)]));
        code.extend(enc("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 31), ("SSRC1", 126)]));
        let bp = code.len();
        let rel = ((lp as isize) - ((bp + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let _lds = crate::gpu::recomp::emit::set_x64_lds_mask_demand_for_test(true);
        let mut cfg = Cfg::build(&code).expect("cfg");
        assert!(!cfg.headers.is_empty(), "expected waterfall loop header before collapse");
        let seeds = collapse_for_stage(&mut cfg, false, false, None, false);
        assert!(!seeds.is_empty(), "read-only waterfall containing S_WAITCNT* must still collapse with UCL_X64_LDS_MASK_DEMAND=1");
        assert!(cfg.headers.is_empty(), "collapsed waterfall must remove self-loop header");

        // End-to-end split-wave64 compute shader: GLOBAL_STORE_DWORD -> bindless read-only
        // waterfall loop containing S_WAITCNT vmcnt(0) -> BUFFER_LOAD_DWORD.
        // 1) Under UCL_X64_LDS_MASK_DEMAND=1 alone (`UCL_X64_GLOBAL_WAITCNT_ORDER` unset,
        //    defaulting OFF), the loop MUST collapse and omit `UAV_FENCE_GLOBAL` /
        //    `spin_exchange` barriers.
        // 2) Under explicit `UCL_X64_GLOBAL_WAITCNT_ORDER=0`, the loop collapses and omits
        //    `UAV_FENCE_GLOBAL` / `spin_exchange` barriers.
        // 3) Under explicit `UCL_X64_GLOBAL_WAITCNT_ORDER=1`, the loop collapses and preserves
        //    `barrier(UAV_FENCE_GLOBAL)` + `meet_only`.
        let mut gcode = Vec::new();
        gcode.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)]));
        gcode.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 128)]));
        gcode.extend(enc("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 2), ("DATA", 0), ("SADDR", 0x7D)]));
        gcode.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)]));
        let lp2 = gcode.len();
        gcode.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256 + 0)]));
        gcode.extend(enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 0)]));
        gcode.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 106)]));
        gcode.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 0), ("SOFFSET", 12), ("OFFSET", 0)]));
        gcode.extend(enc("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]));
        gcode.extend(enc("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 5), ("VADDR", 2), ("SRSRC", 16 / 4), ("SOFFSET", 128)]));
        gcode.extend(enc("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 32), ("SSRC1", 126)]));
        let bp2 = gcode.len();
        let rel2 = ((lp2 as isize) - ((bp2 + 4) as isize)) / 4;
        gcode.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel2 as i16) as u16 as u64)]));
        gcode.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)]));
        gcode.extend(enc("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 2), ("DATA", 5), ("SADDR", 0x7D), ("OFFSET", 4)]));
        gcode.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut gcfg = Cfg::build(&gcode).expect("gcfg");
        assert!(!gcfg.headers.is_empty(), "expected waterfall header in gcode before collapse");
        let gseeds = collapse_for_stage(&mut gcfg, true, true, None, false);
        assert!(!gseeds.is_empty() && gcfg.headers.is_empty(), "split-w64 global+waterfall loop must collapse");

        let cs = crate::gpu::recomp::CsInterface { threads: [64, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
        let ko = super::super::kernel::KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        {
            // Default: `_lds` is true and global waitcnt order defaults OFF when unset.
            if std::env::var_os("UCL_X64_GLOBAL_WAITCNT_ORDER").is_none() {
                let k_def = super::super::kernel::translate_compute(&gcode, ko, &cs).expect("translate split-w64 lds-demand default");
                super::super::validate::validate(&k_def.dxil).expect("validate split-w64 lds-demand default");
                let dis_def = super::super::validate::disassemble(&k_def.dxil).expect("disasm split-w64 lds-demand default");
                assert!(!dis_def.contains("@dx.op.waveReadLaneAt"), "waterfall loop must still collapse:\n{dis_def}");
                assert!(
                    !dis_def.contains("call void @dx.op.barrier(i32 80, i32 2)"),
                    "UCL_X64_LDS_MASK_DEMAND=1 default must not emit UAV_FENCE_GLOBAL on S_WAITCNT:\n{dis_def}"
                );
                assert!(
                    !dis_def.contains("call void @dx.op.barrier(i32 80, i32 8)"),
                    "UCL_X64_LDS_MASK_DEMAND=1 default must not emit spin_exchange TGSM_FENCE on S_WAITCNT:\n{dis_def}"
                );
            }
        }
        {
            let _gw_off = crate::gpu::recomp::emit::set_x64_global_waitcnt_order_for_test(false);
            let k_off = super::super::kernel::translate_compute(&gcode, ko, &cs).expect("translate split-w64 lds-demand gw=0");
            super::super::validate::validate(&k_off.dxil).expect("validate split-w64 lds-demand gw=0");
            let dis_off = super::super::validate::disassemble(&k_off.dxil).expect("disasm split-w64 lds-demand gw=0");
            assert!(!dis_off.contains("@dx.op.waveReadLaneAt"), "waterfall loop must still collapse:\n{dis_off}");
            assert!(
                !dis_off.contains("call void @dx.op.barrier(i32 80, i32 2)"),
                "explicit UCL_X64_GLOBAL_WAITCNT_ORDER=0 must not emit UAV_FENCE_GLOBAL on S_WAITCNT:\n{dis_off}"
            );
            assert!(
                !dis_off.contains("call void @dx.op.barrier(i32 80, i32 8)"),
                "explicit UCL_X64_GLOBAL_WAITCNT_ORDER=0 must not emit spin_exchange TGSM_FENCE on S_WAITCNT:\n{dis_off}"
            );
        }
        {
            let _gw_on = crate::gpu::recomp::emit::set_x64_global_waitcnt_order_for_test(true);
            let _pp_off = crate::gpu::recomp::emit::set_x64_partner_present_verified_for_test(false);
            let k = super::super::kernel::translate_compute(&gcode, ko, &cs).expect("translate split-w64 global+waterfall (spin)");
            super::super::validate::validate(&k.dxil).expect("validate split-w64 global+waterfall (spin)");
            let dis = super::super::validate::disassemble(&k.dxil).expect("disasm split-w64 global+waterfall (spin)");
            assert!(!dis.contains("@dx.op.waveReadLaneAt"), "waterfall loop must still collapse:\n{dis}");
            assert!(
                dis.contains("call void @dx.op.barrier(i32 80, i32 2)"),
                "collapsed waterfall S_WAITCNT vmcnt(0) must emit UAV_FENCE_GLOBAL under UCL_X64_GLOBAL_WAITCNT_ORDER=1:\n{dis}"
            );
            assert!(
                dis.contains("call void @dx.op.barrier(i32 80, i32 8)"),
                "collapsed waterfall S_WAITCNT vmcnt(0) must emit spin_exchange TGSM_FENCE under Partner::Spin:\n{dis}"
            );
        }
        {
            let _gw_on = crate::gpu::recomp::emit::set_x64_global_waitcnt_order_for_test(true);
            let _pp_on = crate::gpu::recomp::emit::set_x64_partner_present_verified_for_test(true);
            let k = super::super::kernel::translate_compute(&gcode, ko, &cs).expect("translate split-w64 global+waterfall (present)");
            super::super::validate::validate(&k.dxil).expect("validate split-w64 global+waterfall (present)");
            let dis = super::super::validate::disassemble(&k.dxil).expect("disasm split-w64 global+waterfall (present)");
            assert!(!dis.contains("@dx.op.waveReadLaneAt"), "waterfall loop must still collapse:\n{dis}");
            assert!(
                dis.contains("call void @dx.op.barrier(i32 80, i32 2)"),
                "collapsed waterfall S_WAITCNT vmcnt(0) must emit UAV_FENCE_GLOBAL under Partner::Present:\n{dis}"
            );
            assert!(
                dis.matches("call void @dx.op.barrier(i32 80, i32 9)").count() >= 2,
                "collapsed waterfall S_WAITCNT vmcnt(0) must emit GROUP_SYNC meet under Partner::Present:\n{dis}"
            );
        }
    }
}

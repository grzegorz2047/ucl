//! Sound eligibility analysis for `UCL_X64_PURE_LANE_W32=1`: executing
//! provably pure-per-lane split-wave64 compute shaders as independent hardware
//! wave32s (`Partner::Missing`, zero TGSM/barriers/spin-exchange atomics, direct
//! `SV_GroupThreadID`).
//!
//! A wave64 compute shader is eligible iff its observable memory writes are
//! provably identical when lanes `0..31` and `32..63` run as independent
//! 32-lane hardware waves with `(own_half_mask, 0)` in `EXEC` / mask SGPRs:
//! 1. No `cs.tg_size`, no `ENC_DS` (LDS / cross-lane DS), no `S_BARRIER`, no
//!    DPP (`Dpp8`/`Dpp16`), no cross-lane VALU (`v_readfirstlane`, `v_readlane`,
//!    `v_writelane`, `v_permlane*`, `v_mbcnt*`), no relative register indexing,
//!    no indirect jumps, no `s_sendmsg`/`s_memtime*`/system-reg ops.
//! 2. No scalar stores/atomics or coherent (`GLC`/`DLC`) SMEM, no coherent
//!    vector memory ping-pong, and no intra-wave `store -> s_waitcnt(0) -> load`
//!    visibility path in the CFG.
//! 3. Strict forward mask-taint and `hi == 0` preservation: `EXEC` and every
//!    `v_cmp*`/carry mask stays in even-aligned 64-bit pairs with `hi == 0`, is
//!    never observed as a scalar value (`s_bcnt*`, `s_ff*`, `s_flbit*`, `s_cmp*`,
//!    `s_not_b64`, `s_nand*`, `s_nor*`, `s_xnor*`, `s_orn*`, etc.), and never
//!    drives active-lane ballot branches (`s_cbranch_vccz/nz`, non-EXEC-zero
//!    `s_cbranch_scc0/1`).
//! 4. Scalar state non-divergence and `EXEC == 0` monotonicity on every
//!    `s_cbranch_execz`/`execnz` (or `s_cbranch_scc0/1` directly testing
//!    `EXEC != 0`): no non-EXEC SGPR or `SCC` written inside the branch region
//!    may be live at reconvergence, `EXEC` cannot become non-zero inside the
//!    `exec != 0` region when entered with `EXEC == 0`, and the `exec == 0` side
//!    has no active-lane work before reconvergence/exit.

use std::collections::VecDeque;

use super::cfg::{Cfg, Term};
use crate::gpu::rdna2::{self, Decoded, Variant};
use crate::gpu::recomp::{x64_masks, CsInterface};

const SCC: u128 = 1 << 125;
const VCC: u128 = 3 << 106;
const EXEC: u128 = 3 << 126;
const ALL_NON_EXEC: u128 = !EXEC;

/// Check whether a raw RDNA2 compute code slice + interface qualifies for
/// pure-lane wave32 execution (used for per-shader cache key salting).
/// Runs the exact same `waterfall::collapse` pass as `kernel.rs` so the cache
/// key and DXIL translator can never disagree on waterfall shaders.
pub(crate) fn code_is_pure_lane_split_eligible(code: &[u8], cs: &CsInterface) -> bool {
    Cfg::build(code).is_ok_and(|mut cfg| {
        super::waterfall::collapse(&mut cfg, true, true, None);
        is_eligible(&cfg, cs)
    })
}

/// Full CFG-level eligibility predicate for `UCL_X64_PURE_LANE_W32=1`.
pub(super) fn is_eligible(cfg: &Cfg, cs: &CsInterface) -> bool {
    if cs.tg_size || cfg.insts.is_empty() || cfg.blocks.is_empty() || cfg.rpo.is_empty() {
        return false;
    }

    // 1. Static per-instruction safety scan over live reachable CFG instructions
    // (skipping dead instructions stripped from blocks by `waterfall::collapse`).
    let mut has_vec_store = false;
    let mut has_vec_load = false;
    let mut has_coherent_vec = false;
    let mut has_cache_inv = false;
    for &b in &cfg.rpo {
        let term_idx = match cfg.blocks[b].term {
            Term::Cond(bi, _, _) => Some(bi),
            _ => None,
        };
        for idx in cfg.blocks[b].insts.iter().copied().chain(term_idx) {
            let d = &cfg.insts[idx];
            if !inst_statically_allowed(d) {
                return false;
            }
            let is_store = is_vec_store_or_atomic(d);
            let is_load = is_vec_load_or_atomic(d);
            if is_store {
                has_vec_store = true;
            }
            if is_load {
                has_vec_load = true;
            }
            if (is_store || is_load) && is_coherent_mem(d) {
                has_coherent_vec = true;
            }
            if matches!(
                d.inst.name,
                "BUFFER_GL0_INV" | "BUFFER_GL1_INV" | "S_DCACHE_INV" | "S_GL1_INV"
            ) {
                has_cache_inv = true;
            }
        }
    }
    if has_vec_store && (has_cache_inv || (has_vec_load && has_coherent_vec)) {
        return false;
    }

    // 2. Intra-wave global `store -> s_waitcnt(0) -> load` lockstep hazard check.
    if has_vec_store && has_vec_load && has_store_waitcnt_load_path(cfg) {
        return false;
    }

    // 3. Forward mask-taint, `hi == 0` invariant, and branch classification.
    let Some(exec_branches) = analyze_mask_taint_and_branches(cfg) else {
        return false;
    };
    if exec_branches.is_empty() {
        return true;
    }

    // 4. Scalar state non-divergence and `EXEC == 0` monotonicity on every exec branch.
    let live_in = compute_non_exec_liveness(cfg);
    let can_reach_exit = compute_can_reach_exit(cfg);
    let ipdom = compute_postdominators(cfg);
    for br in exec_branches {
        if !exec_branch_is_safe(cfg, br, &live_in, &ipdom, &can_reach_exit) {
            return false;
        }
    }
    true
}

pub(super) fn field(d: &Decoded, name: &str) -> Option<u64> {
    rdna2::field_value(d.enc, &d.words, name)
}

pub(super) fn is_coherent_mem(d: &Decoded) -> bool {
    field(d, "GLC") == Some(1) || field(d, "DLC") == Some(1)
}

fn is_vec_store_or_atomic(d: &Decoded) -> bool {
    matches!(
        d.enc.name,
        "ENC_MUBUF" | "ENC_MTBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_MIMG"
    ) && (d.inst.name.contains("_STORE") || d.inst.name.contains("_ATOMIC_"))
}

fn is_vec_load_or_atomic(d: &Decoded) -> bool {
    matches!(
        d.enc.name,
        "ENC_MUBUF" | "ENC_MTBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_MIMG"
    ) && (d.inst.name.contains("_LOAD")
        || d.inst.name.contains("_SAMPLE")
        || d.inst.name.contains("_GATHER")
        || d.inst.name.contains("_ATOMIC_"))
}

fn is_zero_waitcnt(d: &Decoded) -> bool {
    let simm16 = field(d, "SIMM16").unwrap_or(0);
    match d.inst.name {
        "S_WAITCNT_VSCNT" | "S_WAITCNT_VMCNT" => (simm16 & 0x3F) == 0,
        "S_WAITCNT" => ((simm16 & 0xF) | ((simm16 >> 10) & 0x30)) == 0,
        _ => false,
    }
}

fn inst_statically_allowed(d: &Decoded) -> bool {
    let n = d.inst.name;
    // Exclude all LDS / cross-lane DS instructions.
    if d.enc.name == "ENC_DS" || n.starts_with("DS_") {
        return false;
    }
    // Exclude cross-lane DPP variants; also exclude SDWA compares defensively.
    if matches!(d.variant, Variant::Dpp8 | Variant::Dpp16) {
        return false;
    }
    if d.variant == Variant::Sdwa && (n.starts_with("V_CMP") || n.starts_with("V_CLASS")) {
        return false;
    }
    // Exclude indirect control flow.
    if d.inst.flags & rdna2::F_INDIRECT != 0 {
        return false;
    }
    // Exclude scalar stores, scalar atomics, and coherent SMEM.
    if d.enc.name == "ENC_SMEM"
        && (n.contains("_STORE") || n.contains("_ATOMIC") || is_coherent_mem(d))
    {
        return false;
    }
    // Exclude barriers, messages, timing, system regs, wave-wide masks, cross-lane VALU,
    // relative register indexing, calls/jumps, and 64-bit bitwise inversions that set `hi != 0`.
    if matches!(
        n,
        "S_BARRIER"
            | "S_SENDMSG"
            | "S_SENDMSGHALT"
            | "S_MEMTIME"
            | "S_MEMREALTIME"
            | "S_TRAP"
            | "S_TTRACEDATA"
            | "S_TTRACEDATA_IMM"
            | "V_READLANE_B32"
            | "V_WRITELANE_B32"
            | "V_PERMLANE16_B32"
            | "V_PERMLANEX16_B32"
            | "V_MBCNT_LO_U32_B32"
            | "V_MBCNT_HI_U32_B32"
            | "S_NOT_B64"
            | "S_BITSET0_B64"
            | "S_BITSET1_B64"
    ) {
        return false;
    }
    if n.starts_with("S_GETREG")
        || n.starts_with("S_SETREG")
        || n.starts_with("S_WQM_")
        || n.starts_with("S_QUADMASK_")
        || n.starts_with("S_BITREPLICATE_")
        || n.starts_with("S_SETPC")
        || n.starts_with("S_SWAPPC")
        || n.starts_with("S_CALL")
        || n.starts_with("S_RFE")
        || n.starts_with("S_MOVREL")
        || n.starts_with("V_MOVREL")
        || n.starts_with("S_WREXEC")
        || n.starts_with("S_NAND_")
        || n.starts_with("S_NOR_")
        || n.starts_with("S_XNOR_")
        || n.starts_with("S_ORN1_")
        || n.starts_with("S_ORN2_")
        || n.starts_with("S_ANDN1_")
    {
        return false;
    }
    true
}

fn has_store_waitcnt_load_path(cfg: &Cfg) -> bool {
    const BIT_STORE: u8 = 1;
    const BIT_WAIT_AFTER_STORE: u8 = 2;

    let nb = cfg.blocks.len();
    let mut in_state = vec![0u8; nb];
    let mut out_state = vec![0u8; nb];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &cfg.rpo {
            let mut st = in_state[b];
            for &idx in &cfg.blocks[b].insts {
                let d = &cfg.insts[idx];
                if is_vec_load_or_atomic(d) && (st & BIT_WAIT_AFTER_STORE) != 0 {
                    return true;
                }
                if is_vec_store_or_atomic(d) {
                    st |= BIT_STORE;
                }
                if (st & BIT_STORE) != 0 && is_zero_waitcnt(d) {
                    st |= BIT_WAIT_AFTER_STORE;
                }
            }
            if st != out_state[b] {
                out_state[b] = st;
                for succ in block_succs(&cfg.blocks[b].term) {
                    let next = in_state[succ] | st;
                    if next != in_state[succ] {
                        in_state[succ] = next;
                        changed = true;
                    }
                }
            }
        }
    }
    false
}

pub(super) fn block_succs(term: &Term) -> impl Iterator<Item = usize> {
    let pair = match *term {
        Term::Jump(t) => [Some(t), None],
        Term::Cond(_, t, f) => [Some(t), Some(f)],
        Term::End => [None, None],
    };
    pair.into_iter().flatten()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src64 {
    Zero,
    AllOnes,
    TaintedPair,
    Clean,
    NonZeroConst,
    Mixed,
}

fn is_valid_lane_mask(s: Src64) -> bool {
    matches!(s, Src64::Zero | Src64::TaintedPair | Src64::AllOnes)
}

fn is_hi_zero_mask(s: Src64) -> bool {
    matches!(s, Src64::Zero | Src64::TaintedPair)
}

fn classify_src64(code: u64, lit: Option<u32>, taint: u128) -> Src64 {
    match code {
        128 => Src64::Zero,
        193 => Src64::AllOnes, // RDNA2 inline -1 -> (0xFFFF_FFFF, 0xFFFF_FFFF)
        255 if lit == Some(0) => Src64::Zero,
        125 => Src64::Clean,
        126 => Src64::TaintedPair,
        251 | 252 => Src64::Mixed, // SRC_VCCZ / SRC_EXECZ observe full 64-bit mask
        253 => {
            if taint & SCC != 0 {
                Src64::Mixed
            } else {
                Src64::Clean
            }
        }
        r if r < 126 && r % 2 == 0 => {
            let pair = 3u128 << r;
            let t = taint & pair;
            if t == pair {
                Src64::TaintedPair
            } else if t == 0 {
                Src64::Clean
            } else {
                Src64::Mixed
            }
        }
        r if r <= 127 => {
            let pair = if r == 127 { 1u128 << 127 } else { 3u128 << r };
            if taint & pair != 0 {
                Src64::Mixed
            } else {
                Src64::Clean
            }
        }
        _ => Src64::NonZeroConst,
    }
}

fn dst64_mask(sdst: u64) -> Option<u128> {
    match sdst {
        125 => Some(0), // NULL
        r if r <= 126 && r % 2 == 0 => Some(3u128 << r),
        _ => None,
    }
}

pub(super) fn is_valu_mask_producer(d: &Decoded) -> bool {
    let n = d.inst.name;
    n.starts_with("V_CMP")
        || n.starts_with("V_CLASS")
        || n.starts_with("V_ADD_CO")
        || n.starts_with("V_SUB_CO")
        || n.starts_with("V_SUBREV_CO")
        || n.starts_with("V_DIV_SCALE")
        || matches!(n, "V_MAD_U64_U32" | "V_MAD_I64_I32")
}

fn is_per_lane_mask_consumer(name: &str) -> bool {
    matches!(
        name,
        "V_CNDMASK_B32" | "V_ADD_CO_CI_U32" | "V_SUB_CO_CI_U32" | "V_SUBREV_CO_CI_U32"
    )
}

/// Mask source register/constant code for per-lane VALU mask consumers
/// (`SRC2` on `ENC_VOP3`/`VOP3_SDST_ENC`, implicit `VCC` = 106 on `ENC_VOP2`).
fn per_lane_mask_src_code(d: &Decoded) -> Option<u64> {
    if !is_per_lane_mask_consumer(d.inst.name) {
        return None;
    }
    Some(field(d, "SRC2").unwrap_or(106))
}

/// Non-EXEC SGPR register bits read as a per-lane mask (omitted by `x64_masks::uses`).
/// RDNA2 64-bit mask reads (`code64`) consume the consecutive pair `(r, r + 1)` even when `r`
/// is odd (excluding `NULL` = 125 and never polluting `SCC` bit 125 for `M0` = 124).
fn per_lane_mask_read_bits(d: &Decoded) -> u128 {
    match per_lane_mask_src_code(d) {
        Some(r) if r <= 126 && r != 125 => (3u128 << r) & !SCC,
        Some(127) => 1u128 << 127,
        _ => 0,
    }
}

pub(super) fn scc_reads_writes(d: &Decoded) -> (bool, bool) {
    let mut r = false;
    let mut w = false;
    let n = d.inst.name;
    for o in d.ienc.operands {
        if o.ty == "OPR_SSRC_SPECIAL_SCC" {
            if o.input {
                r = true;
            }
            if o.output {
                w = true;
            }
        }
        if o.input
            && !(d.variant == Variant::Sdwa && matches!(o.field, Some("SRC0" | "VSRC1")))
            && o.field.and_then(|f| field(d, f)) == Some(253)
        {
            r = true;
        }
    }
    if d.variant == Variant::Sdwa {
        if let Some(e) = crate::gpu::recomp::emit::ext_encoding(d) {
            let fv = |name: &str| rdna2::field_value(e, &d.words, name).unwrap_or(0);
            if (fv("S0") == 1 && fv("VSRC0") == 253)
                || (e.field("VSRC1").is_some() && fv("S1") == 1 && fv("VSRC1") == 253)
            {
                r = true;
            }
        } else {
            r = true;
        }
    }
    if n.starts_with("S_CBRANCH_SCC")
        || n.starts_with("S_CMOV")
        || matches!(n, "S_CSELECT_B32" | "S_CSELECT_B64" | "S_ADDC_U32" | "S_SUBB_U32")
    {
        r = true;
    }
    if n.starts_with("S_CMP_") || n.starts_with("S_CMPK_") || n == "S_ADDK_I32" {
        w = true;
    }
    (r, w)
}

/// Conservative `(reads, uncond_writes)` over `0..=127` including `SCC` (bit 125).
pub(super) fn inst_sgpr_scc_rw(d: &Decoded) -> (u128, u128) {
    let (mut r, mut w) = x64_masks::uses(d);
    // `x64_masks::uses` uses bit 125 for NULL (never written); remap bit 125 exclusively to SCC.
    r &= !SCC;
    w &= !SCC;
    if d.enc.name == "ENC_SOPK" {
        let sdst = field(d, "SDST")
            .filter(|&reg| reg <= 127 && reg != 125)
            .map_or(0u128, |reg| 1u128 << reg);
        match d.inst.name {
            "S_VERSION" => {}
            "S_WAITCNT_VSCNT" | "S_WAITCNT_VMCNT" | "S_WAITCNT_EXPCNT" | "S_WAITCNT_LGKMCNT" => {
                r |= sdst;
            }
            "S_MOVK_I32" => {
                w |= sdst;
            }
            "S_CMOVK_I32" => {
                r |= sdst | SCC;
            }
            "S_ADDK_I32" => {
                r |= sdst;
                w |= SCC;
            }
            "S_MULK_I32" => {
                r |= sdst;
            }
            n if n.starts_with("S_CMPK_") => {
                r |= sdst;
                w |= SCC;
            }
            _ => {
                r |= !0u128;
                w = 0;
            }
        }
    }
    let (sr, sw) = scc_reads_writes(d);
    if sr {
        r |= SCC;
    }
    if sw {
        w |= SCC;
    }
    (r, w)
}

#[derive(Clone, Copy, Debug)]
struct ExecBranch {
    block: usize,
    zero_target: usize,
    nonzero_target: usize,
}

type VgprSet = [u64; 4];

#[inline]
fn vgpr_get(set: VgprSet, v: u64) -> bool {
    v < 256 && ((set[(v >> 6) as usize] >> (v & 63)) & 1) != 0
}

#[inline]
fn vgpr_set(set: &mut VgprSet, v: u64) {
    if v < 256 {
        set[(v >> 6) as usize] |= 1u64 << (v & 63);
    }
}

#[inline]
fn vgpr_clear(set: &mut VgprSet, v: u64) {
    if v < 256 {
        set[(v >> 6) as usize] &= !(1u64 << (v & 63));
    }
}

#[inline]
fn vgpr_and(a: VgprSet, b: VgprSet) -> VgprSet {
    [a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3]]
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FlowState {
    taint: u128,
    scc_exec: bool,
    uniform_vgpr: VgprSet,
    /// Aligned 64-bit SGPR pairs (including `EXEC`) known to equal the entry launch `EXEC`.
    full_exec_copies: u128,
    /// True iff every reaching path guarantees this wave32 half has `EXEC != 0`.
    exec_nonempty: bool,
    /// True iff every reaching path set `VCC` via a plain `V_CMP_*` on wave-uniform operands
    /// under full launch `EXEC`, with no intervening write to `VCC`.
    vcc_uniform: bool,
}

impl FlowState {
    #[inline]
    fn exec_is_full(&self) -> bool {
        (self.full_exec_copies & EXEC) == EXEC
    }
}

/// True iff every explicit/implicit source operand of `d` is proven wave-uniform
/// (untainted SGPRs, inline constants/literals, or VGPRs currently in `u_vgpr`).
fn all_sources_wave_uniform(d: &Decoded, taint: u128, u_vgpr: VgprSet) -> bool {
    if d.variant != Variant::Plain {
        return false;
    }
    let (vreads, _) = rdna2::vgpr_uses(d);
    if !vreads.into_iter().all(|v| vgpr_get(u_vgpr, v)) {
        return false;
    }
    let (sreads, _) = inst_sgpr_scc_rw(d);
    if (sreads & taint) != 0 {
        return false;
    }
    for o in d.ienc.operands {
        if !o.input || o.implicit {
            continue;
        }
        let Some(f) = o.field else {
            return false;
        };
        if f == "LITERAL" {
            continue;
        }
        let Some(v) = field(d, f) else {
            return false;
        };
        let n = (o.size as u64).div_ceil(32).max(1);
        let width = d.enc.field_width(f);
        if o.ty.starts_with("OPR_VGPR") && width <= 8 {
            if !(v..v + n).all(|r| vgpr_get(u_vgpr, r)) {
                return false;
            }
        } else if o.ty.starts_with("OPR_SRC")
            || o.ty.starts_with("OPR_VGPR")
            || o.ty.starts_with("OPR_SSRC")
        {
            if (256..512).contains(&v) {
                let r0 = v - 256;
                if !(r0..r0 + n).all(|r| vgpr_get(u_vgpr, r)) {
                    return false;
                }
            } else if v <= 124 {
                if v + n > 125 {
                    return false;
                }
                let mask = ((1u128 << n) - 1) << v;
                if (taint & mask) != 0 {
                    return false;
                }
            } else if v == 125
                || (128..=208).contains(&v)
                || (240..=248).contains(&v)
                || v == 255
            {
                // NULL, inline integer/float constant, or 32-bit literal.
            } else {
                return false;
            }
        } else {
            return false;
        }
    }
    true
}

fn step_flow(d: &Decoded, mut st: FlowState) -> Option<FlowState> {
    let n = d.inst.name;

    // Wave-uniform `V_READFIRSTLANE_B32`: allowed ONLY when `SRC0` is a VGPR proven
    // wave-uniform across all lanes AND execution is either unmasked (`exec_is_full`) or
    // guaranteed non-empty (`exec_nonempty`, e.g. guarded by `s_cbranch_execz`).
    if n == "V_READFIRSTLANE_B32" {
        if d.variant != Variant::Plain || !(st.exec_is_full() || st.exec_nonempty) {
            return None;
        }
        let sdst = field(d, "VDST")?;
        if sdst >= 106 {
            return None;
        }
        let src0 = field(d, "SRC0")?;
        if !(256..512).contains(&src0) || !vgpr_get(st.uniform_vgpr, src0 - 256) {
            return None;
        }
        let bit = 1u128 << sdst;
        st.taint &= !bit;
        st.full_exec_copies &= !bit;
        return Some(st);
    }

    let (new_taint, new_scc_exec) = step_mask_taint(d, st.taint, st.scc_exec)?;

    // Track `vcc_uniform`: true iff `VCC` was just written by a plain `V_CMP_*` whose
    // operands are all wave-uniform under full launch `EXEC`.
    let (_, uncond_w) = inst_sgpr_scc_rw(d);
    if d.variant == Variant::Plain
        && n.starts_with("V_CMP_")
        && valu_mask_dst(d) == Some(VCC)
    {
        st.vcc_uniform = st.exec_is_full() && all_sources_wave_uniform(d, st.taint, st.uniform_vgpr);
    } else {
        let writes_vcc = (uncond_w & VCC) != 0
            || (is_valu_mask_producer(d) && valu_mask_dst(d).is_some_and(|m| (m & VCC) != 0))
            || field(d, "SDST").is_some_and(|r| r == 106 || r == 107);
        if writes_vcc {
            st.vcc_uniform = false;
        }
    }

    // Track `uniform_vgpr`: only pure unmasked VALU writes whose sources are all wave-uniform
    // produce a uniform VGPR; every other write (masked, memory, divergent, accumulator/D16)
    // invalidates the destination VGPR(s).
    let (_, vwrites) = rdna2::vgpr_uses(d);
    if !vwrites.is_empty() {
        let pure_uniform_valu = st.exec_is_full()
            && d.variant == Variant::Plain
            && matches!(d.enc.name, "ENC_VOP1" | "ENC_VOP2" | "ENC_VOP3" | "ENC_VOP3P")
            && !is_per_lane_mask_consumer(n)
            && !n.contains("INTERP")
            && !n.contains("_D16")
            && !n.contains("FMAC")
            && !n.contains("MAC_")
            && !n.contains("DOT2C")
            && !n.contains("DOT4C")
            && !n.contains("DOT8C")
            && all_sources_wave_uniform(d, st.taint, st.uniform_vgpr);
        if pure_uniform_valu {
            for v in vwrites {
                vgpr_set(&mut st.uniform_vgpr, v);
            }
        } else {
            for v in vwrites {
                vgpr_clear(&mut st.uniform_vgpr, v);
            }
        }
    }

    // Track `full_exec_copies` and `exec_nonempty`.
    match n {
        "S_MOV_B64" => {
            let dm = field(d, "SDST").and_then(dst64_mask).unwrap_or(0);
            let s0_full = field(d, "SSRC0").is_some_and(|c| {
                c <= 126 && c != 125 && c % 2 == 0 && (st.full_exec_copies & (3u128 << c)) == (3u128 << c)
            });
            if s0_full {
                st.full_exec_copies |= dm;
            } else {
                st.full_exec_copies &= !dm;
            }
            if dm == EXEC {
                st.exec_nonempty = s0_full;
            }
        }
        "S_AND_SAVEEXEC_B64" | "S_ANDN2_SAVEEXEC_B64" | "S_OR_SAVEEXEC_B64" | "S_XOR_SAVEEXEC_B64" => {
            let dm = field(d, "SDST").and_then(dst64_mask).unwrap_or(0);
            let was_full = st.exec_is_full();
            if was_full {
                st.full_exec_copies |= dm;
            } else {
                st.full_exec_copies &= !dm;
            }
            st.full_exec_copies &= !EXEC;
            st.exec_nonempty = false;
        }
        _ => {
            let mut killed = uncond_w;
            if is_valu_mask_producer(d) {
                killed |= valu_mask_dst(d).unwrap_or(0);
            }
            if let Some(sdst) = field(d, "SDST").filter(|&r| r <= 127 && r != 125) {
                killed |= 1u128 << sdst;
                if n.ends_with("_B64") && sdst + 1 <= 127 {
                    killed |= 1u128 << (sdst + 1);
                }
            }
            st.full_exec_copies &= !killed;
            if (killed & EXEC) != 0 {
                st.exec_nonempty = false;
            }
        }
    }

    st.taint = new_taint;
    st.scc_exec = new_scc_exec;
    Some(st)
}

fn analyze_mask_taint_and_branches(cfg: &Cfg) -> Option<Vec<ExecBranch>> {
    let nb = cfg.blocks.len();
    let mut visited = vec![false; nb];
    let mut in_st = vec![
        FlowState {
            taint: 0,
            scc_exec: false,
            uniform_vgpr: [0; 4],
            full_exec_copies: 0,
            exec_nonempty: false,
            vcc_uniform: false,
        };
        nb
    ];

    let entry = cfg.rpo[0];
    visited[entry] = true;
    in_st[entry] = FlowState {
        taint: EXEC,
        scc_exec: false,
        uniform_vgpr: [0; 4],
        full_exec_copies: EXEC,
        exec_nonempty: true,
        vcc_uniform: false,
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &cfg.rpo {
            if !visited[b] {
                continue;
            }
            let mut st = in_st[b];
            for &idx in &cfg.blocks[b].insts {
                st = step_flow(&cfg.insts[idx], st)?;
            }
            // Validate terminator branch against current taint, `scc_exec`, and `vcc_uniform`,
            // and compute per-successor `exec_nonempty` refinements.
            let mut edges: [(Option<usize>, FlowState); 2] = [(None, st), (None, st)];
            match cfg.blocks[b].term {
                Term::End => {}
                Term::Jump(t) => {
                    edges[0] = (Some(t), st);
                }
                Term::Cond(bi, taken, fallthrough) => {
                    let bn = cfg.insts[bi].inst.name;
                    let (mut st_t, mut st_f) = (st, st);
                    match bn {
                        "S_CBRANCH_EXECZ" => {
                            st_t.exec_nonempty = false;
                            st_f.exec_nonempty = true;
                        }
                        "S_CBRANCH_EXECNZ" => {
                            st_t.exec_nonempty = true;
                            st_f.exec_nonempty = false;
                        }
                        "S_CBRANCH_SCC0" => {
                            if (st.taint & SCC) != 0 {
                                if !st.scc_exec {
                                    return None;
                                }
                                st_t.exec_nonempty = false;
                                st_f.exec_nonempty = true;
                            }
                        }
                        "S_CBRANCH_SCC1" => {
                            if (st.taint & SCC) != 0 {
                                if !st.scc_exec {
                                    return None;
                                }
                                st_t.exec_nonempty = true;
                                st_f.exec_nonempty = false;
                            }
                        }
                        "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" => {
                            if !st.vcc_uniform {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                    edges[0] = (Some(taken), st_t);
                    edges[1] = (Some(fallthrough), st_f);
                }
            }
            for (succ_opt, edge_st) in edges {
                let Some(succ) = succ_opt else { continue };
                if !visited[succ] {
                    visited[succ] = true;
                    in_st[succ] = edge_st;
                    changed = true;
                } else {
                    let old = in_st[succ];
                    let merged = FlowState {
                        taint: old.taint | edge_st.taint,
                        scc_exec: old.scc_exec && edge_st.scc_exec,
                        uniform_vgpr: vgpr_and(old.uniform_vgpr, edge_st.uniform_vgpr),
                        full_exec_copies: old.full_exec_copies & edge_st.full_exec_copies,
                        exec_nonempty: old.exec_nonempty && edge_st.exec_nonempty,
                        vcc_uniform: old.vcc_uniform && edge_st.vcc_uniform,
                    };
                    if merged != old {
                        in_st[succ] = merged;
                        changed = true;
                    }
                }
            }
        }
    }

    // Collect all EXEC-dependent conditional branches in final converged state.
    let mut branches = Vec::new();
    for &b in &cfg.rpo {
        if !visited[b] {
            continue;
        }
        let mut st = in_st[b];
        for &idx in &cfg.blocks[b].insts {
            st = step_flow(&cfg.insts[idx], st)?;
        }
        if let Term::Cond(bi, taken, fallthrough) = cfg.blocks[b].term {
            let bn = cfg.insts[bi].inst.name;
            match bn {
                "S_CBRANCH_EXECZ" => branches.push(ExecBranch {
                    block: b,
                    zero_target: taken,
                    nonzero_target: fallthrough,
                }),
                "S_CBRANCH_EXECNZ" => branches.push(ExecBranch {
                    block: b,
                    zero_target: fallthrough,
                    nonzero_target: taken,
                }),
                "S_CBRANCH_SCC0" if (st.taint & SCC) != 0 => {
                    if !st.scc_exec {
                        return None;
                    }
                    branches.push(ExecBranch {
                        block: b,
                        zero_target: taken,
                        nonzero_target: fallthrough,
                    });
                }
                "S_CBRANCH_SCC1" if (st.taint & SCC) != 0 => {
                    if !st.scc_exec {
                        return None;
                    }
                    branches.push(ExecBranch {
                        block: b,
                        zero_target: fallthrough,
                        nonzero_target: taken,
                    });
                }
                "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => {}
                "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" => {
                    if !st.vcc_uniform {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }
    Some(branches)
}

fn step_mask_taint(d: &Decoded, mut taint: u128, mut scc_exec: bool) -> Option<(u128, bool)> {
    let n = d.inst.name;

    // Case 1: Allowed 64-bit mask-preserving SALU operations.
    if matches!(
        n,
        "S_MOV_B64"
            | "S_AND_B64"
            | "S_OR_B64"
            | "S_XOR_B64"
            | "S_ANDN2_B64"
            | "S_AND_SAVEEXEC_B64"
            | "S_ANDN2_SAVEEXEC_B64"
            | "S_OR_SAVEEXEC_B64"
            | "S_XOR_SAVEEXEC_B64"
            | "S_CSELECT_B64"
    ) {
        let sdst = field(d, "SDST")?;
        let dst_m = dst64_mask(sdst)?;
        let dst_is_exec = dst_m == EXEC;
        let s0 = classify_src64(field(d, "SSRC0")?, d.literal, taint);
        if s0 == Src64::Mixed {
            return None;
        }
        match n {
            "S_MOV_B64" => {
                if dst_is_exec {
                    if !is_hi_zero_mask(s0) {
                        return None;
                    }
                    taint |= EXEC;
                    scc_exec = false;
                } else if dst_m != 0 {
                    if s0 == Src64::TaintedPair {
                        taint |= dst_m;
                    } else {
                        taint &= !dst_m;
                    }
                }
            }
            "S_AND_B64" => {
                let s1 = classify_src64(field(d, "SSRC1")?, d.literal, taint);
                if s1 == Src64::Mixed {
                    return None;
                }
                let masked = dst_is_exec || s0 == Src64::TaintedPair || s1 == Src64::TaintedPair;
                if masked {
                    if !is_valid_lane_mask(s0)
                        || !is_valid_lane_mask(s1)
                        || (!is_hi_zero_mask(s0) && !is_hi_zero_mask(s1))
                    {
                        return None;
                    }
                    taint |= dst_m | SCC;
                    scc_exec = dst_is_exec;
                } else {
                    taint &= !(dst_m | SCC);
                    scc_exec = false;
                }
            }
            "S_ANDN2_B64" => {
                let s1 = classify_src64(field(d, "SSRC1")?, d.literal, taint);
                if s1 == Src64::Mixed {
                    return None;
                }
                let masked = dst_is_exec || s0 == Src64::TaintedPair || s1 == Src64::TaintedPair;
                if masked {
                    // `s0 & ~s1`: `hi` stays 0 iff `s0.hi == 0`, and `s1` must be a valid lane mask.
                    if !is_hi_zero_mask(s0) || !is_valid_lane_mask(s1) {
                        return None;
                    }
                    taint |= dst_m | SCC;
                    scc_exec = dst_is_exec;
                } else {
                    taint &= !(dst_m | SCC);
                    scc_exec = false;
                }
            }
            "S_OR_B64" | "S_XOR_B64" => {
                let s1 = classify_src64(field(d, "SSRC1")?, d.literal, taint);
                if s1 == Src64::Mixed {
                    return None;
                }
                let masked = dst_is_exec || s0 == Src64::TaintedPair || s1 == Src64::TaintedPair;
                if masked {
                    if !is_hi_zero_mask(s0) || !is_hi_zero_mask(s1) {
                        return None;
                    }
                    taint |= dst_m | SCC;
                    scc_exec = dst_is_exec;
                } else {
                    taint &= !(dst_m | SCC);
                    scc_exec = false;
                }
            }
            "S_AND_SAVEEXEC_B64" | "S_ANDN2_SAVEEXEC_B64" => {
                // `exec & s0` / `exec & ~s0` preserve `hi == 0` and per-half lane symmetry iff
                // `s0` is a ballot-derived mask pair, `0`, or `-1` (never an untainted SGPR bitmask).
                if !is_valid_lane_mask(s0) {
                    return None;
                }
                taint |= dst_m | EXEC | SCC;
                scc_exec = true;
            }
            "S_OR_SAVEEXEC_B64" | "S_XOR_SAVEEXEC_B64" => {
                if !is_hi_zero_mask(s0) {
                    return None;
                }
                taint |= dst_m | EXEC | SCC;
                scc_exec = true;
            }
            "S_CSELECT_B64" => {
                if taint & SCC != 0 {
                    return None;
                }
                let s1 = classify_src64(field(d, "SSRC1")?, d.literal, taint);
                if s1 == Src64::Mixed {
                    return None;
                }
                let masked = dst_is_exec || s0 == Src64::TaintedPair || s1 == Src64::TaintedPair;
                if masked {
                    if !is_hi_zero_mask(s0) || !is_hi_zero_mask(s1) {
                        return None;
                    }
                    taint |= dst_m;
                    if dst_is_exec {
                        scc_exec = false;
                    }
                } else {
                    taint &= !dst_m;
                }
            }
            _ => unreachable!(),
        }
        return Some((taint | EXEC, scc_exec));
    }

    // Case 2: Per-lane mask consumers and VALU mask producers.
    let (reads, uncond_writes) = inst_sgpr_scc_rw(d);
    if let Some(mask_code) = per_lane_mask_src_code(d) {
        let mask_src = classify_src64(mask_code, d.literal, taint);
        if !is_valid_lane_mask(mask_src) {
            return None;
        }
        if reads & taint != 0 {
            return None;
        }
        if is_valu_mask_producer(d) {
            let dst = valu_mask_dst(d)?;
            taint |= dst;
            if dst & EXEC != 0 {
                scc_exec = false;
            }
        }
        return Some((taint | EXEC, scc_exec));
    }
    if is_valu_mask_producer(d) {
        if reads & taint != 0 {
            return None;
        }
        let dst = valu_mask_dst(d)?;
        taint |= dst;
        if dst & EXEC != 0 {
            scc_exec = false;
        }
        return Some((taint | EXEC, scc_exec));
    }

    // Case 3: Any other instruction — must not read any tainted SGPR/SCC/EXEC and must not write EXEC.
    if (reads & taint) != 0 || (uncond_writes & EXEC) != 0 {
        return None;
    }
    // Also reject any partial/conditional write to EXEC (e.g. `s_cmov_b32 exec_lo`).
    if field(d, "SDST").is_some_and(|r| r == 126 || r == 127) {
        return None;
    }
    taint &= !uncond_writes;
    if uncond_writes & SCC != 0 {
        scc_exec = false;
    }
    Some((taint | EXEC, scc_exec))
}

pub(super) fn valu_mask_dst(d: &Decoded) -> Option<u128> {
    let mut dst = 0u128;
    if d.inst.name.starts_with("V_CMPX") {
        dst |= EXEC;
    }
    if d.variant == Variant::Sdwa && d.enc.name == "ENC_VOPC" && !d.inst.name.starts_with("V_CMPX") {
        let e = crate::gpu::recomp::emit::ext_encoding(d)?;
        if rdna2::field_value(e, &d.words, "SD") == Some(1) {
            let sd = rdna2::field_value(e, &d.words, "SDST").unwrap_or(106);
            if sd != 125 {
                dst |= dst64_mask(sd)?;
            }
            return Some(dst);
        }
    }
    if let Some(sdst) = field(d, "SDST") {
        dst |= dst64_mask(sdst)?;
    } else if d.enc.name == "ENC_VOP3"
        && (d.inst.name.starts_with("V_CMP") || d.inst.name.starts_with("V_CLASS"))
    {
        let vdst = field(d, "VDST")?;
        dst |= dst64_mask(vdst)?;
    } else if d.ienc.operands.iter().any(|o| o.output && o.ty == "OPR_VCC") {
        dst |= VCC;
    } else if !d.inst.name.starts_with("V_CMPX") {
        return None;
    }
    Some(dst)
}

/// Backward liveness of all non-EXEC SGPRs and SCC (`0..126`) at block entry.
fn compute_non_exec_liveness(cfg: &Cfg) -> Vec<u128> {
    let nb = cfg.blocks.len();
    let mut block_use = vec![0u128; nb];
    let mut block_def = vec![0u128; nb];
    for b in 0..nb {
        let mut u = 0u128;
        let mut def = 0u128;
        for &idx in &cfg.blocks[b].insts {
            let inst = &cfg.insts[idx];
            let (r, w) = inst_sgpr_scc_rw(inst);
            let r = r | per_lane_mask_read_bits(inst);
            let w = w | if is_valu_mask_producer(inst) {
                valu_mask_dst(inst).unwrap_or(0)
            } else {
                0
            };
            u |= (r & ALL_NON_EXEC) & !def;
            def |= w & ALL_NON_EXEC;
        }
        if let Term::Cond(bi, _, _) = cfg.blocks[b].term {
            let (r, _) = inst_sgpr_scc_rw(&cfg.insts[bi]);
            u |= (r & ALL_NON_EXEC) & !def;
        }
        block_use[b] = u;
        block_def[b] = def;
    }

    let mut live_in = vec![0u128; nb];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in cfg.rpo.iter().rev() {
            let mut out = 0u128;
            for succ in block_succs(&cfg.blocks[b].term) {
                out |= live_in[succ];
            }
            let lin = block_use[b] | (out & !block_def[b]);
            if lin != live_in[b] {
                live_in[b] = lin;
                changed = true;
            }
        }
    }
    live_in
}

/// Backward reachability from all `Term::End` blocks in `cfg.rpo`: true iff block `b`
/// has a directed path to program exit (false for blocks trapped in non-exiting cycles
/// or unreachable blocks).
pub(super) fn compute_can_reach_exit(cfg: &Cfg) -> Vec<bool> {
    let nb = cfg.blocks.len();
    let mut rev = vec![Vec::new(); nb];
    let mut can_reach = vec![false; nb];
    let mut q = VecDeque::new();
    for &b in &cfg.rpo {
        let mut has_succ = false;
        for succ in block_succs(&cfg.blocks[b].term) {
            has_succ = true;
            rev[succ].push(b);
        }
        if !has_succ {
            can_reach[b] = true;
            q.push_back(b);
        }
    }
    while let Some(u) = q.pop_front() {
        for &p in &rev[u] {
            if !can_reach[p] {
                can_reach[p] = true;
                q.push_back(p);
            }
        }
    }
    can_reach
}

/// Iterative immediate post-dominator (`None` means virtual EXIT node, unreachable, or a
/// block with no path to `Term::End` / a successor trapped in a non-exiting cycle).
/// Uses Cooper-Harvey-Kennedy iterative post-dominators (`O(V + E)` memory and time).
pub(super) fn compute_postdominators(cfg: &Cfg) -> Vec<Option<usize>> {
    let nb = cfg.blocks.len();
    let exit_node = nb;
    let can_reach_exit = compute_can_reach_exit(cfg);

    // Build reverse CFG adjacency over blocks that can reach `Term::End`, rooted at `exit_node`.
    let mut rev_succs = vec![Vec::new(); nb + 1];
    for &b in &cfg.rpo {
        if !can_reach_exit[b] {
            continue;
        }
        let mut has_succ = false;
        for succ in block_succs(&cfg.blocks[b].term) {
            has_succ = true;
            if can_reach_exit[succ] {
                rev_succs[succ].push(b);
            }
        }
        if !has_succ {
            rev_succs[exit_node].push(b);
        }
    }

    // Iterative DFS post-order from `exit_node` -> reverse post-order (`rev_rpo`).
    let mut seen = vec![false; nb + 1];
    let mut postorder = Vec::with_capacity(nb + 1);
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(nb + 1);
    seen[exit_node] = true;
    stack.push((exit_node, 0));
    while let Some((u, idx)) = stack.pop() {
        if idx < rev_succs[u].len() {
            stack.push((u, idx + 1));
            let v = rev_succs[u][idx];
            if !seen[v] {
                seen[v] = true;
                stack.push((v, 0));
            }
        } else {
            postorder.push(u);
        }
    }
    postorder.reverse();
    let rev_rpo = postorder;
    let mut rpo_num = vec![usize::MAX; nb + 1];
    for (pos, &node) in rev_rpo.iter().enumerate() {
        rpo_num[node] = pos;
    }

    const UNDEF: usize = usize::MAX;
    const NO_PDOM: usize = usize::MAX - 1;
    let mut idom = vec![UNDEF; nb + 1];
    idom[exit_node] = exit_node;

    let intersect = |idom: &[usize], rpo_num: &[usize], mut a: usize, mut b: usize| -> usize {
        if a == NO_PDOM || b == NO_PDOM {
            return NO_PDOM;
        }
        while a != b {
            while rpo_num[a] > rpo_num[b] {
                a = idom[a];
                if a == NO_PDOM || a == UNDEF {
                    return NO_PDOM;
                }
            }
            while rpo_num[b] > rpo_num[a] {
                b = idom[b];
                if b == NO_PDOM || b == UNDEF {
                    return NO_PDOM;
                }
            }
        }
        a
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in rev_rpo.iter().skip(1) {
            let mut new_idom = UNDEF;
            let mut has_succ = false;
            for succ in block_succs(&cfg.blocks[b].term) {
                has_succ = true;
                if !can_reach_exit[succ] {
                    // A successor trapped in a non-exiting cycle prevents any node from
                    // post-dominating `b`.
                    new_idom = NO_PDOM;
                    break;
                }
                if idom[succ] == UNDEF {
                    continue;
                }
                new_idom = if new_idom == UNDEF {
                    succ
                } else {
                    intersect(&idom, &rpo_num, new_idom, succ)
                };
            }
            if !has_succ {
                new_idom = exit_node;
            }
            if new_idom != UNDEF && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }

    let mut ipdom = vec![None; nb];
    for &b in &cfg.rpo {
        if can_reach_exit[b] && idom[b] < nb {
            ipdom[b] = Some(idom[b]);
        }
    }
    ipdom
}

pub(super) fn reach_stopping_at(cfg: &Cfg, start: usize, stop1: Option<usize>, stop2: Option<usize>) -> Vec<bool> {
    let nb = cfg.blocks.len();
    let mut seen = vec![false; nb];
    if Some(start) == stop1 || Some(start) == stop2 {
        return seen;
    }
    let mut q = VecDeque::new();
    seen[start] = true;
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        for v in block_succs(&cfg.blocks[u].term) {
            if Some(v) == stop1 || Some(v) == stop2 || seen[v] {
                continue;
            }
            seen[v] = true;
            q.push_back(v);
        }
    }
    seen
}

fn written_non_exec_in_region(cfg: &Cfg, region: &[bool]) -> u128 {
    let mut written = 0u128;
    for (b, &in_r) in region.iter().enumerate() {
        if !in_r {
            continue;
        }
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            let (_, w) = inst_sgpr_scc_rw(d);
            written |= w & ALL_NON_EXEC;
            if is_valu_mask_producer(d) {
                if let Some(dst) = valu_mask_dst(d) {
                    written |= dst & ALL_NON_EXEC;
                }
            }
            // Also include conditional/partial scalar writes (`s_cmov*`, `s_addk`, `s_mulk`, etc.).
            if let Some(sdst) = field(d, "SDST").filter(|&r| r < 125) {
                written |= 1u128 << sdst;
                if d.inst.name.ends_with("_B64") && sdst + 1 < 125 {
                    written |= 1u128 << (sdst + 1);
                }
            }
            if d.inst.name == "V_READFIRSTLANE_B32" {
                if let Some(vdst) = field(d, "VDST").filter(|&r| r < 125) {
                    written |= 1u128 << vdst;
                }
            }
        }
    }
    written
}

/// Prove that if `EXEC == 0` on entry to `start`, then `EXEC` stays `0` at every
/// instruction in `region` (so skipping `region` when `EXEC == 0` performs identical
/// vector/memory effects).
fn exec_stays_zero_in_region(cfg: &Cfg, start: usize, region: &[bool]) -> bool {
    if !region[start] {
        return true;
    }
    let nb = cfg.blocks.len();
    let mut visited = vec![false; nb];
    // Bits known to be guaranteed `0` whenever `EXEC` entered `start` as `0`.
    let mut in_zero = vec![0u128; nb];
    visited[start] = true;
    in_zero[start] = EXEC;

    let mut changed = true;
    while changed {
        changed = false;
        for (b, &in_r) in region.iter().enumerate() {
            if !in_r || !visited[b] {
                continue;
            }
            let mut z = in_zero[b];
            for &idx in &cfg.blocks[b].insts {
                let d = &cfg.insts[idx];
                let n = d.inst.name;
                let s0_zero = field(d, "SSRC0").is_some_and(|c| {
                    c == 128 || (c <= 126 && c != 125 && c % 2 == 0 && (z & (3u128 << c)) == (3u128 << c))
                });
                let s1_zero = field(d, "SSRC1").is_some_and(|c| {
                    c == 128 || (c <= 126 && c != 125 && c % 2 == 0 && (z & (3u128 << c)) == (3u128 << c))
                });
                match n {
                    "S_MOV_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask) else {
                            return false;
                        };
                        if dm == EXEC && !s0_zero {
                            return false;
                        }
                        if s0_zero {
                            z |= dm;
                        } else {
                            z &= !dm;
                        }
                    }
                    "S_AND_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask) else {
                            return false;
                        };
                        let out_zero = s0_zero || s1_zero;
                        if dm == EXEC && !out_zero {
                            return false;
                        }
                        if out_zero {
                            z |= dm;
                        } else {
                            z &= !dm;
                        }
                    }
                    "S_ANDN2_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask) else {
                            return false;
                        };
                        if dm == EXEC && !s0_zero {
                            return false;
                        }
                        if s0_zero {
                            z |= dm;
                        } else {
                            z &= !dm;
                        }
                    }
                    "S_OR_B64" | "S_XOR_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask) else {
                            return false;
                        };
                        let out_zero = s0_zero && s1_zero;
                        if dm == EXEC && !out_zero {
                            return false;
                        }
                        if out_zero {
                            z |= dm;
                        } else {
                            z &= !dm;
                        }
                    }
                    "S_AND_SAVEEXEC_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask) else {
                            return false;
                        };
                        // `EXEC` is guaranteed 0, so both saved `dst` and new `EXEC` are 0.
                        z |= dm | EXEC;
                    }
                    "S_ANDN2_SAVEEXEC_B64" | "S_OR_SAVEEXEC_B64" | "S_XOR_SAVEEXEC_B64" => {
                        let Some(dm) = field(d, "SDST").and_then(dst64_mask) else {
                            return false;
                        };
                        if !s0_zero {
                            return false;
                        }
                        z |= dm | EXEC;
                    }
                    _ if is_valu_mask_producer(d) => {
                        // With `EXEC == 0`, every VALU compare/carry ballot produces 0!
                        if let Some(dm) = valu_mask_dst(d) {
                            z |= dm;
                        }
                    }
                    _ => {
                        let (_, w) = inst_sgpr_scc_rw(d);
                        if w & EXEC != 0 {
                            return false;
                        }
                        z &= !w;
                        if let Some(sdst) = field(d, "SDST").filter(|&r| r < 125) {
                            z &= !(1u128 << sdst);
                            if n.ends_with("_B64") && sdst + 1 < 125 {
                                z &= !(1u128 << (sdst + 1));
                            }
                        }
                    }
                }
            }
            for succ in block_succs(&cfg.blocks[b].term) {
                if !region[succ] {
                    continue;
                }
                if !visited[succ] {
                    visited[succ] = true;
                    in_zero[succ] = z;
                    changed = true;
                } else {
                    let nz = in_zero[succ] & z;
                    if nz != in_zero[succ] {
                        in_zero[succ] = nz;
                        changed = true;
                    }
                }
            }
        }
    }
    true
}

fn exec_branch_is_safe(
    cfg: &Cfg,
    br: ExecBranch,
    live_in: &[u128],
    ipdom: &[Option<usize>],
    can_reach_exit: &[bool],
) -> bool {
    // Fail closed if the branch or either target cannot reach `Term::End` (non-exiting cycle),
    // or if the `exec == 0` edge loops directly back to `br.block` (would spin forever when one
    // wave32 half hits `EXEC == 0` while the full wave64 could still exit).
    if !can_reach_exit[br.block]
        || !can_reach_exit[br.zero_target]
        || !can_reach_exit[br.nonzero_target]
        || br.zero_target == br.block
    {
        return false;
    }
    let nb = cfg.blocks.len();
    if let Some(j) = ipdom[br.block] {
        let s_nz = reach_stopping_at(cfg, br.nonzero_target, Some(j), None);
        let s_z = reach_stopping_at(cfg, br.zero_target, Some(j), None);
        // Any `exec == 0` path that cycles back to `br.block` before reconverging at `j` would
        // hang an `EXEC == 0` wave32 half forever; any reachable side-branch into a non-exiting
        // cycle can also hang one half while wave64 avoids it.
        if s_z[br.block] || (0..nb).any(|b| (s_nz[b] || s_z[b]) && !can_reach_exit[b]) {
            return false;
        }
        // The `exec == 0` side must not restore `EXEC` or perform vector/memory work before `j`.
        if !exec_stays_zero_in_region(cfg, br.zero_target, &s_z) {
            return false;
        }
        // The `exec != 0` side must stay `EXEC == 0` throughout if entered with `EXEC == 0`.
        if !exec_stays_zero_in_region(cfg, br.nonzero_target, &s_nz) {
            return false;
        }
        // No non-EXEC SGPR or SCC written on either side may stay live at reconvergence `j`.
        let mut both = vec![false; nb];
        for i in 0..nb {
            both[i] = s_nz[i] || s_z[i];
        }
        let written = written_non_exec_in_region(cfg, &both);
        if (written & live_in[j]) != 0 {
            return false;
        }
        true
    } else {
        // No common post-dominator (e.g. one side reaches `s_endpgm`).
        // Self-looping branch targets must fail closed: `reach_stopping_at(..., Some(br.block), None)`
        // returns an empty set when `start == br.block` and would otherwise skip checking `br.block`.
        if br.nonzero_target == br.block || br.zero_target == br.block {
            return false;
        }
        let r_nz = reach_stopping_at(cfg, br.nonzero_target, Some(br.block), None);
        let r_z = reach_stopping_at(cfg, br.zero_target, Some(br.block), None);
        // If either side can loop back to `br.block` (omitting `br.block` from `common`) or
        // reach a side-branched non-exiting cycle (`!can_reach_exit[b]`), fail closed.
        for b in 0..nb {
            if (r_nz[b] || r_z[b])
                && (!can_reach_exit[b] || block_succs(&cfg.blocks[b].term).any(|s| s == br.block))
            {
                return false;
            }
        }
        let mut common = vec![false; nb];
        let mut only_nz = vec![false; nb];
        let mut only_z = vec![false; nb];
        let mut has_common = false;
        for i in 0..nb {
            common[i] = r_nz[i] && r_z[i];
            only_nz[i] = r_nz[i] && !common[i];
            only_z[i] = r_z[i] && !common[i];
            has_common |= common[i];
        }
        // When `ipdom[br.block] == None`, no block in `common` post-dominates `br.block`: one arm
        // can exit early while the other enters `common` and restores `EXEC`. Check full `r_z`
        // and `r_nz` rather than only `only_z` / `only_nz`.
        if !exec_stays_zero_in_region(cfg, br.zero_target, &r_z) {
            return false;
        }
        if !exec_stays_zero_in_region(cfg, br.nonzero_target, &r_nz) {
            return false;
        }
        if has_common {
            let mut sides = vec![false; nb];
            for i in 0..nb {
                sides[i] = only_nz[i] || only_z[i];
            }
            let written = written_non_exec_in_region(cfg, &sides);
            for j in 0..nb {
                if !common[j] {
                    continue;
                }
                let is_entry = cfg.blocks[j].preds.iter().any(|&p| !common[p]);
                if is_entry && (written & live_in[j]) != 0 {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-dxil")]
    use super::*;
    use crate::gpu::dxil::kernel::{self, KernelOptions};
    use crate::gpu::recomp::{emit, runner, KERNEL_SGPRS};

    fn ins(name: &str, enc: &str, f: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(name, enc, f, None).unwrap_or_else(|e| panic!("{name}/{enc}: {e}"))
    }

    fn ins_lit(name: &str, enc: &str, f: &[(&str, u64)], lit: u32) -> Vec<u8> {
        rdna2::encode(name, enc, f, Some(lit)).unwrap_or_else(|e| panic!("{name}/{enc}: {e}"))
    }

    fn assemble(parts: &[Vec<u8>]) -> Vec<u8> {
        parts.iter().flatten().copied().collect()
    }

    fn cs(threads: [u32; 3], tid_components: u32) -> CsInterface {
        CsInterface {
            threads,
            tid_components,
            ..Default::default()
        }
    }

    #[test]
    fn predicate_accepts_pure_per_lane_and_rejects_hazards() {
        let base_cs = cs([64, 1, 1], 1);

        // 1. Pure-per-lane shader with divergent `if`/`else` (`s_and_saveexec_b64` + `s_cbranch_execz`
        // + `s_andn2_b64`), dead-at-join SALU inside `if`, `v_cndmask_b32`, and global store -> ELIGIBLE.
        let good = assemble(&[
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]), // v0 < 32 (inline 32 = 160)
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)]),
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 135)]), // dead at join!
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 8), ("VSRC1", 0)]),
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)]),
            ins("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 256), ("VSRC1", 1)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(code_is_pure_lane_split_eligible(&good, &base_cs));

        // 2. Rejects `cs.tg_size == true`.
        let mut tg_cs = base_cs.clone();
        tg_cs.tg_size = true;
        assert!(!code_is_pure_lane_split_eligible(&good, &tg_cs));

        // 3. Rejects LDS (`DS_WRITE_B32`).
        let with_lds = assemble(&[
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 0)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&with_lds, &base_cs));

        // 4. Rejects `S_BARRIER`.
        let with_bar = assemble(&[
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&with_bar, &base_cs));

        // 5. Rejects `V_READFIRSTLANE_B32`.
        let with_rfl = assemble(&[
            ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 256)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&with_rfl, &base_cs));

        // 6. Rejects ballot-as-value (`S_BCNT1_I32_B64` on VCC).
        let with_bcnt = assemble(&[
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]),
            ins("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 106)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&with_bcnt, &base_cs));

        // 7. Rejects `S_CBRANCH_VCCZ` (ballot controlling active lanes).
        let with_vccz = assemble(&[
            ins("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 128)]),
            ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 129)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&with_vccz, &base_cs));

        // 8. Rejects `S_NOT_B64` (sets `hi = 0xFFFF_FFFF`).
        let with_not = assemble(&[
            ins("S_NOT_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 126)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&with_not, &base_cs));

        // 9. Rejects SALU write inside `s_cbranch_execz` whose SGPR stays live after join!
        let live_salu = assemble(&[
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 129)]),
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 138)]), // live after join!
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 8), ("VSRC1", 0)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&live_salu, &base_cs));

        // 10. Rejects intra-wave `store -> s_waitcnt vscnt(0) -> load` hazard!
        let waitcnt_hazard = assemble(&[
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 0), ("SADDR", 125)]),
            ins("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]),
            ins("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 2), ("ADDR", 8), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&waitcnt_hazard, &base_cs));

        // 11. Rejects coherent SMEM (`GLC=1`).
        let coh_smem = assemble(&[
            ins("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 2), ("SBASE", 0), ("GLC", 1)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&coh_smem, &base_cs));
    }

    #[test]
    fn gpu_x64_pure_lane_w32_matches_split_wave64_bit_for_bit() {
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }

        let verify_both = |label: &str, code: &[u8], iface: &CsInterface, init: &[u32]| {
            assert!(
                code_is_pure_lane_split_eligible(code, iface),
                "{label}: expected shader to be pure-lane eligible"
            );
            let o = KernelOptions {
                wave64: true,
                split: true,
                mem_windows: 1,
                sampler_base: 0,
            };
            // Verify off-path is byte-identical to default (unset).
            let k_default = kernel::translate_compute(code, o, iface).unwrap();
            let k_off = {
                let _g = emit::set_x64_pure_lane_w32_for_test(false);
                kernel::translate_compute(code, o, iface).unwrap()
            };
            assert_eq!(k_default.dxil, k_off.dxil, "{label}: off-path must be byte-identical");

            let k_on = {
                let _g = emit::set_x64_pure_lane_w32_for_test(true);
                kernel::translate_compute(code, o, iface).unwrap()
            };
            assert_ne!(k_off.dxil, k_on.dxil, "{label}: on-path must emit pure-lane DXIL");
            super::super::validate::validate(&k_off.dxil).expect("off DXIL valid");
            super::super::validate::validate(&k_on.dxil).expect("on DXIL valid");
            let dis_on = super::super::validate::disassemble(&k_on.dxil).unwrap();
            assert!(
                !dis_on.contains("ucl_xw") && !dis_on.contains("ucl_xs") && !dis_on.contains("ucl_xc"),
                "{label}: pure-lane DXIL must not declare split TGSM arrays"
            );

            let out_off = runner::dispatch(&k_off.dxil, [1; 3], &[0; KERNEL_SGPRS], init).unwrap();
            let out_on = runner::dispatch(&k_on.dxil, [1; 3], &[0; KERNEL_SGPRS], init).unwrap();
            assert_eq!(out_off, out_on, "{label}: pure-lane output differed from split-wave64");
        };

        // Program A (1D [64,1,1]): loads input[v0], executes divergent if/else with `s_and_saveexec_b64`
        // + `s_cbranch_execz` + `s_andn2_b64` + `v_cndmask_b32`, stores result to mem[v0].
        // v0 = tid (0..63), addr = v0 * 4.
        let prog_1d = assemble(&[
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 130), ("VSRC1", 0)]), // v8 = v0 << 2
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),                   // v9 = 0
            ins("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 1), ("ADDR", 8), ("SADDR", 125)]),
            // Divergent branch: lanes where v0 < 37 take then-branch (spans both halves!), others else.
            ins("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 256), ("SRC1", 165)]), // v0 < 37
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)]),
            // then: v1 = v1 * 3 + 7
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 257), ("VSRC1", 1)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 135), ("VSRC1", 2)]), // + 7
            // else: `exec = saved & ~exec`
            ins("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 4), ("SSRC1", 126)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)]), // skips 8-byte V_XOR_B32 + literal
            ins_lit("V_XOR_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 255), ("VSRC1", 1)], 0x5A5A_1234),
            // join
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)]),
            // Also test `v_cndmask_b32`: pick v1+100 if (v0 & 1) == 0 else v1
            ins("V_AND_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 129), ("VSRC1", 0)]),
            ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 259), ("SRC1", 128)]),
            ins_lit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 255), ("VSRC1", 1)], 100),
            ins("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 257), ("VSRC1", 4)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 1), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        let init_64: Vec<u32> = (0..64u32).map(|i| i.wrapping_mul(17).wrapping_add(3)).collect();
        verify_both("1D_64x1x1_diverge", &prog_1d, &cs([64, 1, 1], 1), &init_64);

        // Program B (2D [8,8,1]): verifies direct `SV_GroupThreadID` (v0=x, v1=y) matches
        // split-wave64's remapped gtid across all 64 lanes!
        let prog_2d = assemble(&[
            // flat = v1 * 8 + v0
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 131), ("VSRC1", 1)]), // v2 = v1 << 3
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 258), ("VSRC1", 0)]),  // v2 = v1*8 + v0
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 130), ("VSRC1", 2)]), // v8 = flat * 4
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),
            // val = (v1 << 16) | (v0 << 8) | 0xA5
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 144), ("VSRC1", 1)]), // v1 << 16
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 136), ("VSRC1", 0)]), // v0 << 8
            ins("V_OR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 259), ("VSRC1", 4)]),
            ins_lit("V_OR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 255), ("VSRC1", 3)], 0xA5),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 3), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        verify_both("2D_8x8x1_gtid", &prog_2d, &cs([8, 8, 1], 2), &vec![0u32; 64]);

        // Program C (3D [4,4,4]): verifies direct `SV_GroupThreadID` (v0=x, v1=y, v2=z)
        // plus divergent per-lane loop (`s_cbranch_execnz`) where wave 0 and wave 1 exit
        // on different iteration counts!
        let prog_3d = assemble(&[
            // flat = (v2 << 4) | (v1 << 2) | v0
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 132), ("VSRC1", 2)]), // v2 << 4
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 130), ("VSRC1", 1)]), // v1 << 2
            ins("V_OR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 259), ("VSRC1", 4)]),
            ins("V_OR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 259), ("VSRC1", 0)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 130), ("VSRC1", 3)]), // addr = flat * 4
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),
            // Per-lane loop: count = (v2 + 1) * 2 (z=0..1 runs 2-4 iters, z=2..3 runs 6-8 iters!)
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 129), ("VSRC1", 2)]),  // v5 = v2 + 1
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 129), ("VSRC1", 5)]), // v5 = (v2+1)*2
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 128)]),                   // acc = 0
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 126)]),                  // save exec
            // loop body: 4 + 4 + 8 + 4 = 20 bytes (5 dwords); branch at +20, next pc = +24 => -6 dwords!
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 259), ("VSRC1", 6)]),  // 4B: acc += flat
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 193), ("VSRC1", 5)]),  // 4B: v5 += -1
            ins("V_CMP_GT_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 261), ("SRC1", 128)]), // 8B: v5 > 0
            ins("S_AND_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 106)]),  // 4B: exec &= vcc
            ins("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (-6i16) as u16 as u64)]),       // 4B -> back to acc += flat
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 6), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        verify_both("3D_4x4x4_divergent_loop", &prog_3d, &cs([4, 4, 4], 3), &vec![0u32; 64]);

        // Program D (non-multiple-of-32 threadgroup [48,1,1]): half 1 has 16 active lanes!
        verify_both("1D_48x1x1_partial_wave", &prog_1d, &cs([48, 1, 1], 1), &init_64);

        // Program E (ADD_TID across lanes 0..63): verifies `self.lane = tid & 63` so console
        // lanes 32..63 write indices 32..63 instead of aliasing lanes 0..31.
        let prog_addtid = assemble(&[
            ins_lit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 255), ("VSRC1", 0)], 0x100),
            ins("GLOBAL_STORE_DWORD_ADDTID", "ENC_FLAT_GLBL", &[("DATA", 1), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        verify_both("1D_64x1x1_addtid", &prog_addtid, &cs([64, 1, 1], 1), &vec![0u32; 64]);
    }

    #[test]
    fn rejects_untainted_sgpr_masks_and_vcc_liveness_across_execz() {
        let base_cs = cs([64, 1, 1], 1);

        // 1. Clean SGPR mask from `s_lshl_b64` fed to VOP3 `v_cndmask_b32` SRC2 -> must reject.
        let clean_cndmask_vop3 = assemble(&[
            ins("S_LSHL_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 129), ("SSRC1", 4)]),
            ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 256), ("SRC1", 257), ("SRC2", 0)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&clean_cndmask_vop3, &base_cs));

        // 2. Clean VCC from `s_lshl_b64` fed to VOP2 `v_cndmask_b32` (implicit VCC) -> must reject.
        let clean_cndmask_vop2 = assemble(&[
            ins("S_LSHL_B64", "ENC_SOP2", &[("SDST", 106), ("SSRC0", 129), ("SSRC1", 4)]),
            ins("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 256), ("VSRC1", 1)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&clean_cndmask_vop2, &base_cs));

        // 3. Clean SGPR mask fed to `s_and_saveexec_b64` -> must reject.
        let clean_saveexec = assemble(&[
            ins("S_LSHL_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 129), ("SSRC1", 4)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 0)]),
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 2)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&clean_saveexec, &base_cs));

        // 4. Clean SGPR mask fed to `s_and_b64 exec, exec, s[0:1]` -> must reject.
        let clean_and_exec = assemble(&[
            ins("S_LSHL_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 129), ("SSRC1", 4)]),
            ins("S_AND_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 0)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&clean_and_exec, &base_cs));

        // 5. Clean SGPR mask fed to `s_andn2_b64 exec, exec, s[0:1]` -> must reject.
        let clean_andn2_exec = assemble(&[
            ins("S_LSHL_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 129), ("SSRC1", 4)]),
            ins("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 0)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&clean_andn2_exec, &base_cs));

        // 6. Constant `-1` (inline 193) in `s_and_saveexec_b64` & `0` (inline 128) in `v_cndmask_b32` -> allowed.
        let const_masks = assemble(&[
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 193)]),
            ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 256), ("SRC1", 257), ("SRC2", 128)]),
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 2)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(code_is_pure_lane_split_eligible(&const_masks, &base_cs));

        // 7. VCC written inside an `execz`-skipped branch and read by `v_cndmask_b32` after join -> must reject.
        let vcc_across_execz = assemble(&[
            ins("V_CMP_GT_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 256), ("SRC1", 128)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)]), // skips 8-byte V_CMP_LT_U32
            ins("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 256), ("SRC1", 136)]),
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)]),
            ins("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 256), ("VSRC1", 1)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&vcc_across_execz, &base_cs));
    }

    #[test]
    fn waterfall_collapse_matches_between_key_and_translator() {
        // Wave64 bindless waterfall loop (`IMAGE_SAMPLE_LZ` over per-lane S# descriptor):
        // before `waterfall::collapse`, `V_READFIRSTLANE_B32` rejects it; after collapse,
        // both `code_is_pure_lane_split_eligible` (key side) and `kernel::translate_compute`
        // (DXIL side) must agree and emit pure-lane DXIL.
        let mut waterfall_prog = Vec::new();
        waterfall_prog.extend(ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = waterfall_prog.len();
        for k in 0..4u64 {
            waterfall_prog.extend(ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 10 + k)]));
        }
        waterfall_prog.extend(ins("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 10)]));
        waterfall_prog.extend(ins("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 12)]));
        waterfall_prog.extend(ins("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        waterfall_prog.extend(ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        waterfall_prog.extend(ins("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 20), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        waterfall_prog.extend(ins("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        let br_pc = waterfall_prog.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        waterfall_prog.extend(ins("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        waterfall_prog.extend(ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        waterfall_prog.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));

        let iface = cs([64, 1, 1], 1);
        let key_eligible = code_is_pure_lane_split_eligible(&waterfall_prog, &iface);
        let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let k_on = {
            let _g = emit::set_x64_pure_lane_w32_for_test(true);
            kernel::translate_compute(&waterfall_prog, o, &iface).unwrap()
        };
        let dis_on = super::super::validate::disassemble(&k_on.dxil).unwrap();
        let translated_pure_lane = !dis_on.contains("ucl_xw") && !dis_on.contains("ucl_xs");
        assert_eq!(
            key_eligible, translated_pure_lane,
            "cache-key predicate and translator pure_lane_split must agree on waterfall shaders"
        );
        assert!(key_eligible, "collapsed read-only waterfall shader should be pure-lane eligible");
    }

    #[test]
    fn pure_lane_64x1x1_keeps_dispatch_piece_splitting() {
        // Build a pure-lane [64,1,1] shader long enough to exceed a small split limit when
        // `split_tid` is enabled for pure-lane [64,1,1] shaders.
        let mut insts = vec![
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 256)]),
        ];
        // Chain enough basic blocks to create cut points past default/small limits.
        for _ in 0..80 {
            insts.push(ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 129), ("VSRC1", 1)]));
            insts.push(ins("V_XOR_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 131), ("VSRC1", 1)]));
        }
        insts.push(ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 1), ("SADDR", 125)]));
        insts.push(ins("S_ENDPGM", "ENC_SOPP", &[]));
        let code = assemble(&insts);
        let iface = cs([64, 1, 1], 1);
        assert!(code_is_pure_lane_split_eligible(&code, &iface));
        let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let k_on = {
            let _g = emit::set_x64_pure_lane_w32_for_test(true);
            kernel::translate_compute(&code, o, &iface).unwrap()
        };
        super::super::validate::validate(&k_on.dxil).expect("valid pure-lane DXIL");
    }

    #[test]
    fn non_exiting_cycles_and_self_looping_exec_branches_fail_closed() {
        let base_cs = cs([64, 1, 1], 1);

        // (a1) Non-exiting cycle without any path to `Term::End`:
        //   B0: s8 = 1; vcc = (v0 < 32); s_and_saveexec; s_cbranch_execz -> B2 (fallthrough B1)
        //   B1: s8 = 10; s_branch -> B2
        //   B2: v1 = s8 + v0; s_branch -> B2 (infinite loop, no S_ENDPGM!)
        // `compute_postdominators` must leave `ipdom[b] = None` for every non-exiting block
        // (never picking a bogus `ipdom` from all-true initialization), and eligibility must fail closed.
        let non_exiting_cycle = assemble(&[
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 129)]),
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)]),
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 138)]),
            ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 8), ("VSRC1", 0)]),
            ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", (-2i16) as u16 as u64)]),
        ]);
        let cfg_cycle = Cfg::build(&non_exiting_cycle).expect("cfg non_exiting_cycle");
        let ipdom_cycle = compute_postdominators(&cfg_cycle);
        assert!(
            ipdom_cycle.iter().all(|p| p.is_none()),
            "non-exiting cycle blocks must all have ipdom = None, got {ipdom_cycle:?}"
        );
        assert!(
            !code_is_pure_lane_split_eligible(&non_exiting_cycle, &base_cs),
            "non-exiting cycle must fail closed on pure-lane eligibility"
        );

        // (a2) Branch with one exiting arm (`S_ENDPGM`) and one non-exiting infinite loop arm:
        //   B0: vcc = (v0 < 32); s_and_saveexec; s_cbranch_execz -> B2 (fallthrough B1)
        //   B1: s_endpgm
        //   B2: s_nop; s_branch -> B2
        let one_arm_infinite = assemble(&[
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
            ins("S_NOP", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", (-2i16) as u16 as u64)]),
        ]);
        let cfg_one_arm = Cfg::build(&one_arm_infinite).expect("cfg one_arm_infinite");
        let ipdom_one_arm = compute_postdominators(&cfg_one_arm);
        assert_eq!(ipdom_one_arm[0], None, "branch with non-exiting arm must have ipdom = None");
        assert!(
            !code_is_pure_lane_split_eligible(&one_arm_infinite, &base_cs),
            "branch whose exec==0 arm cannot reach exit must fail closed"
        );

        // (b1) Self-looping `S_CBRANCH_EXECZ` targeting its own block (even when fallthrough exits):
        //   B0: vcc = (v0 < 32); s_and_saveexec
        //   B1: v1 = v0 + v0; s_cbranch_execz -> B1 (self-loop on EXEC == 0!)
        //   B2: s_endpgm
        let self_loop_execz = assemble(&[
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 256), ("VSRC1", 0)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", (-2i16) as u16 as u64)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(
            !code_is_pure_lane_split_eligible(&self_loop_execz, &base_cs),
            "self-looping S_CBRANCH_EXECZ targeting its own block must fail closed"
        );

        // (b2) Self-looping `S_CBRANCH_EXECNZ` targeting its own block with non-exiting fallthrough
        // (`ipdom == None`) — verifies both end-to-end rejection and that `exec_branch_is_safe`
        // directly rejects self-looping targets in the `ipdom == None` path rather than letting
        // `reach_stopping_at(..., Some(br.block), None)` return an empty set.
        let self_loop_execnz_no_exit = assemble(&[
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)]),
            ins("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (-2i16) as u16 as u64)]),
            ins("S_NOP", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", (-2i16) as u16 as u64)]),
        ]);
        let cfg_self_nz = Cfg::build(&self_loop_execnz_no_exit).expect("cfg self_loop_execnz_no_exit");
        assert!(
            !code_is_pure_lane_split_eligible(&self_loop_execnz_no_exit, &base_cs),
            "self-looping S_CBRANCH_EXECNZ with non-exiting fallthrough must fail closed"
        );
        let br_nz = analyze_mask_taint_and_branches(&cfg_self_nz).expect("branches");
        assert_eq!(br_nz.len(), 1);
        assert_eq!(br_nz[0].nonzero_target, br_nz[0].block);
        let live_in = compute_non_exec_liveness(&cfg_self_nz);
        let none_ipdom = vec![None; cfg_self_nz.blocks.len()];
        let all_exit = vec![true; cfg_self_nz.blocks.len()];
        assert!(
            !exec_branch_is_safe(&cfg_self_nz, br_nz[0], &live_in, &none_ipdom, &all_exit),
            "exec_branch_is_safe must directly fail closed on self-looping nonzero_target when ipdom is None"
        );

        // (c) `ipdom == None` where `nonzero_target` can exit early OR fall into `zero_target`
        // (`common`), and `zero_target` restores `EXEC` via `s_mov_b64 exec, s[4:5]`:
        //   B0: vcc = (v0 < 32); s_and_saveexec s[4:5]; s_cbranch_execz -> B3 (zero_target)
        //   B1 (nonzero_target): s_cmp_eq_u32 s0, 0; s_cbranch_scc0 -> B3 (common)
        //   B2: s_endpgm
        //   B3 (zero_target & common): s_mov_b64 exec, s[4:5]; s_endpgm
        let common_restores_exec = assemble(&[
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 3)]),
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)]),
            ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        let cfg_common_exec = Cfg::build(&common_restores_exec).expect("cfg common_restores_exec");
        assert_eq!(
            compute_postdominators(&cfg_common_exec)[0],
            None,
            "branch with early exit on one arm must have ipdom = None"
        );
        assert!(
            !code_is_pure_lane_split_eligible(&common_restores_exec, &base_cs),
            "ipdom == None branch where common restores EXEC must fail closed"
        );

        // (d) `ipdom == None` where `zero_target` can reach both `Term::End` (`can_reach_exit = true`)
        // AND a side-branched non-exiting infinite loop:
        //   B0: vcc = (v0 < 32); s_and_saveexec s[4:5]; s_cbranch_execz -> B2 (zero_target)
        //   B1 (nonzero_target): s_endpgm
        //   B2 (zero_target): s_cmp_eq_u32 s0, 0; s_cbranch_scc1 -> B4 (infinite loop)
        //   B3: s_endpgm
        //   B4: s_nop; s_branch -> B4
        let side_infinite_cycle = assemble(&[
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
            ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)]),
            ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
            ins("S_NOP", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", (-2i16) as u16 as u64)]),
        ]);
        let cfg_side_cycle = Cfg::build(&side_infinite_cycle).expect("cfg side_infinite_cycle");
        let reach_exit_side = compute_can_reach_exit(&cfg_side_cycle);
        assert!(
            reach_exit_side[0] && reach_exit_side[2] && !reach_exit_side[4],
            "zero_target reaches exit via B3 while side loop B4 cannot reach exit: {reach_exit_side:?}"
        );
        assert!(
            !code_is_pure_lane_split_eligible(&side_infinite_cycle, &base_cs),
            "side-branched non-exiting cycle reachable from zero_target must fail closed"
        );
    }

    #[test]
    fn gpu_w3_uniform_readfirstlane_and_vcc_branch_pure_lane() {
        let base_cs = cs([64, 1, 1], 1);
        let user_cs = CsInterface {
            threads: [64, 1, 1],
            user_sgprs: 4,
            tid_components: 1,
            ..Default::default()
        };

        // ---- Reject cases (must fail closed!) ----

        // 1. Divergent VGPR `v0` (tid.x) fed to `V_READFIRSTLANE_B32` -> REJECT.
        let rfl_divergent = assemble(&[
            ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&rfl_divergent, &user_cs));

        // 2. Unguarded masked `V_READFIRSTLANE_B32` (after `s_and_saveexec_b64` WITHOUT
        //    `s_cbranch_execz`, so an empty wave32 half could read an inactive lane!) -> REJECT.
        let rfl_unguarded_masked = assemble(&[
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 0)]), // uniform v2 = s0
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256 + 2)]),
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(
            !code_is_pure_lane_split_eligible(&rfl_unguarded_masked, &user_cs),
            "unguarded masked V_READFIRSTLANE_B32 must fail closed"
        );

        // 3. VGPR written under masked EXEC becomes non-uniform (inactive lanes keep old value)
        //    -> `V_READFIRSTLANE_B32` after restoring EXEC MUST reject.
        let rfl_masked_write = assemble(&[
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)]), // uniform 0
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 129)]), // masked write -> divergent!
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)]),
            ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256 + 2)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(
            !code_is_pure_lane_split_eligible(&rfl_masked_write, &user_cs),
            "VGPR written under masked EXEC must not be treated as uniform"
        );

        // 4. Divergent `V_CMP` -> `S_CBRANCH_VCCNZ` -> REJECT.
        let vccnz_divergent = assemble(&[
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 144)]),
            ins("S_CBRANCH_VCCNZ", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 129)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(!code_is_pure_lane_split_eligible(&vccnz_divergent, &base_cs));

        // 5. Uniform `V_CMP` under masked EXEC -> `S_CBRANCH_VCCNZ` -> REJECT (empty half yields VCC=0).
        let vccnz_masked_exec = assemble(&[
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 0)]),
            ins("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 256), ("VSRC1", 160)]),
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 1), ("VSRC1", 2)]),
            ins("S_CBRANCH_VCCNZ", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 130)]),
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(
            !code_is_pure_lane_split_eligible(&vccnz_masked_exec, &user_cs),
            "V_CMP under masked EXEC feeding S_CBRANCH_VCCNZ must fail closed"
        );

        // 6. Loop-carried non-uniform VGPR phi -> `V_READFIRSTLANE_B32` -> REJECT.
        let rfl_loop_phi = assemble(&[
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)]), // uniform init 0
            // loop header (2 instructions inside loop before branch):
            ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256 + 2)]), // 4B
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 256 + 0), ("VSRC1", 2)]), // 4B: becomes divergent!
            ins("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 132)]), // 4B
            ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", (-4i16) as u16 as u64)]), // 4B
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(
            !code_is_pure_lane_split_eligible(&rfl_loop_phi, &user_cs),
            "loop-carried non-uniform VGPR feeding V_READFIRSTLANE_B32 must fail closed"
        );

        // ---- Accept + live RTX 3060 GPU parity cases ----

        // A. Top-level uniform VGPR (`v2 = s0 + 7`) -> `V_READFIRSTLANE_B32 s8, v2` +
        //    `s_cbranch_execz`-guarded uniform `V_READFIRSTLANE_B32 s9, v3` (divergent EXEC where
        //    only lanes `v0 < 16` enter, so half 1 has EXEC == 0 and skips cleanly!) +
        //    uniform `V_CMP_EQ_U32 v2, s1` -> `S_CBRANCH_VCCNZ` / `S_CBRANCH_VCCZ`.
        let prog_w3 = assemble(&[
            // Uniform VGPRs derived purely from SGPRs/constants:
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 0)]),                         // v2 = s0
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 135), ("VSRC1", 2)]),      // v2 = s0 + 7
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 131), ("VSRC1", 2)]),      // v3 = s0 + 10
            // Top-level uniform V_READFIRSTLANE_B32:
            ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256 + 2)]),         // s8 = s0 + 7
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 8), ("VSRC1", 0)]),        // v4 = (s0 + 7) + v0
            // s_cbranch_execz-guarded uniform V_READFIRSTLANE_B32 (only lanes v0 < 16 active -> half 1 empty!):
            ins("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 256), ("SRC1", 144)]),   // v0 < 16
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 106)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)]),
            ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 256 + 3)]),         // s9 dead at join!
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 9), ("VSRC1", 4)]),        // v4 += s0 + 10 (lanes < 16)
            ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 10)]),
            // Uniform V_CMP_EQ_U32 (v2 == s1) -> S_CBRANCH_VCCNZ (branch on wave-uniform VCC):
            ins("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 1), ("VSRC1", 2)]),                     // vcc = (s1 == s0 + 7)
            ins("S_CBRANCH_VCCNZ", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 148), ("VSRC1", 4)]),      // if !=: v4 += 20
            // Uniform V_CMP_GT_U32 (s2 > v2) -> S_CBRANCH_VCCZ:
            ins("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 2), ("VSRC1", 2)]),                     // vcc = (s2 > s0 + 7)
            ins("S_CBRANCH_VCCZ", "ENC_SOPP", &[("SIMM16", 1)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 158), ("VSRC1", 4)]),      // if s2 > s0+7: v4 += 30
            // Store v4 to mem[v0]:
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        assert!(
            code_is_pure_lane_split_eligible(&prog_w3, &user_cs),
            "wave-uniform V_READFIRSTLANE_B32 + S_CBRANCH_VCCZ/VCCNZ must qualify for pure_lane"
        );

        let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let k_ref = {
            let _g = emit::set_x64_pure_lane_w32_for_test(false);
            kernel::translate_compute(&prog_w3, o, &user_cs).expect("translate ref")
        };
        let k_pl = {
            let _g = emit::set_x64_pure_lane_w32_for_test(true);
            kernel::translate_compute(&prog_w3, o, &user_cs).expect("translate pure_lane")
        };
        super::super::validate::validate(&k_ref.dxil).expect("ref DXIL valid");
        super::super::validate::validate(&k_pl.dxil).expect("pure_lane DXIL valid");
        if crate::gpu::recomp::dxc::location().is_ok() {
            let dis = super::super::validate::disassemble(&k_pl.dxil).expect("disasm");
            assert!(
                !dis.contains("ucl_xw") && !dis.contains("ucl_xs") && !dis.contains("ucl_xc"),
                "pure_lane W3 DXIL must not emit split TGSM arrays:\n{dis}"
            );
        }

        if runner::wave32_supported() != Ok(true) {
            return runner::skip_test("no wave32");
        }
        for (s0, s1, s2) in [(10u32, 17u32, 25u32), (10, 99, 5), (5, 12, 12)] {
            let mut io = [0u32; KERNEL_SGPRS];
            io[0] = s0;
            io[1] = s1;
            io[2] = s2;
            let out_ref = runner::dispatch(&k_ref.dxil, [1, 1, 1], &io, &[0u32; 64]).unwrap();
            let out_pl = runner::dispatch(&k_pl.dxil, [1, 1, 1], &io, &[0u32; 64]).unwrap();
            assert_eq!(
                &out_pl[..64],
                &out_ref[..64],
                "pure_lane W3 must match split-wave64 bit-for-bit for s0={s0}, s1={s1}, s2={s2}"
            );
        }
    }

    #[test]
    fn sdwa_src_scc_and_odd_src2_mask_read_bits_are_exact() {
        // 1. SDWA `S0=1, VSRC0=253` (VOP1) and `S0/S1=1, VSRC0/VSRC1=253` (VOP2) must mark SCC read.
        let vop1_s0_scc = rdna2::decode(
            &rdna2::encode(
                "V_MOV_B32",
                "VOP1_VOP_SDWA",
                &[("VDST", 1), ("SRC0", 0xF9), ("VSRC0", 253), ("S0", 1), ("SRC0_SEL", 6), ("DST_SEL", 6)],
                None,
            )
            .unwrap(),
            0,
        )
        .unwrap();
        assert_eq!(vop1_s0_scc.variant, Variant::Sdwa);
        assert!(scc_reads_writes(&vop1_s0_scc).0, "VOP1 SDWA S0=1 VSRC0=253 must read SCC");
        assert_ne!(inst_sgpr_scc_rw(&vop1_s0_scc).0 & SCC, 0);

        let vop2_s1_scc = rdna2::decode(
            &rdna2::encode(
                "V_ADD_NC_U32",
                "VOP2_VOP_SDWA",
                &[
                    ("VDST", 2),
                    ("SRC0", 0xF9),
                    ("VSRC0", 0),
                    ("VSRC1", 253),
                    ("S1", 1),
                    ("SRC0_SEL", 6),
                    ("SRC1_SEL", 6),
                    ("DST_SEL", 6),
                ],
                None,
            )
            .unwrap(),
            0,
        )
        .unwrap();
        assert_eq!(vop2_s1_scc.variant, Variant::Sdwa);
        assert!(scc_reads_writes(&vop2_s1_scc).0, "VOP2 SDWA S1=1 VSRC1=253 must read SCC");
        assert_ne!(inst_sgpr_scc_rw(&vop2_s1_scc).0 & SCC, 0);

        let vop2_s0_scc = rdna2::decode(
            &rdna2::encode(
                "V_ADD_NC_U32",
                "VOP2_VOP_SDWA",
                &[
                    ("VDST", 2),
                    ("SRC0", 0xF9),
                    ("VSRC0", 253),
                    ("S0", 1),
                    ("VSRC1", 3),
                    ("SRC0_SEL", 6),
                    ("SRC1_SEL", 6),
                    ("DST_SEL", 6),
                ],
                None,
            )
            .unwrap(),
            0,
        )
        .unwrap();
        assert!(scc_reads_writes(&vop2_s0_scc).0, "VOP2 SDWA S0=1 VSRC0=253 must read SCC");
        assert_ne!(inst_sgpr_scc_rw(&vop2_s0_scc).0 & SCC, 0);

        // Contrast: SDWA with S0=0, VSRC0=253 and S1=0, VSRC1=253 reads VGPR v253, NOT SCC.
        let vop2_vgpr253 = rdna2::decode(
            &rdna2::encode(
                "V_ADD_NC_U32",
                "VOP2_VOP_SDWA",
                &[
                    ("VDST", 2),
                    ("SRC0", 0xF9),
                    ("VSRC0", 253),
                    ("VSRC1", 253),
                    ("SRC0_SEL", 6),
                    ("SRC1_SEL", 6),
                    ("DST_SEL", 6),
                ],
                None,
            )
            .unwrap(),
            0,
        )
        .unwrap();
        assert!(!scc_reads_writes(&vop2_vgpr253).0, "SDWA VGPR v253 (S0=0, S1=0) must not read SCC");
        assert_eq!(inst_sgpr_scc_rw(&vop2_vgpr253).0 & SCC, 0);

        // 2. Odd SRC2 per-lane mask read must cover the full 2-SGPR pair `3u128 << code`.
        let cnd_odd = rdna2::decode(
            &rdna2::encode("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 256), ("SRC1", 257), ("SRC2", 3)], None).unwrap(),
            0,
        )
        .unwrap();
        assert_eq!(
            per_lane_mask_read_bits(&cnd_odd),
            3u128 << 3,
            "odd SRC2=3 must mark both s3 and s4"
        );
        let cnd_m0 = rdna2::decode(
            &rdna2::encode("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 256), ("SRC1", 257), ("SRC2", 124)], None).unwrap(),
            0,
        )
        .unwrap();
        assert_eq!(
            per_lane_mask_read_bits(&cnd_m0),
            1u128 << 124,
            "SRC2=124 (M0) must not pollute SCC bit 125"
        );
        let cnd_null = rdna2::decode(
            &rdna2::encode("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 256), ("SRC1", 257), ("SRC2", 125)], None).unwrap(),
            0,
        )
        .unwrap();
        assert_eq!(per_lane_mask_read_bits(&cnd_null), 0, "SRC2=125 (NULL) reads no SGPR");
        let cnd_exec_hi = rdna2::decode(
            &rdna2::encode("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 256), ("SRC1", 257), ("SRC2", 127)], None).unwrap(),
            0,
        )
        .unwrap();
        assert_eq!(per_lane_mask_read_bits(&cnd_exec_hi), 1u128 << 127, "SRC2=127 reads EXEC_HI");
    }
}

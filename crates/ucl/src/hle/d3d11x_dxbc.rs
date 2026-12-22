//! Sanitizer and opcode lowerer for Xbox One SM5.0 DXBC containers.
//!
//! Xbox One `d3d11_x` shaders may embed console-only DXBC chunks (`XHSH`, `XPDP`),
//! `CUSTOMDATA` class-2 blocks inside `SHDR`/`SHEX`, and extended GCN-intrinsic
//! SM5.0 opcodes (`>= 0xF0`). PC D3D11 drivers, the D3D11 debug layer, and WARP
//! reject or fault on these extensions.
//!
//! `sanitize_xbox_sm5_dxbc` detects whether a DXBC blob uses any of these
//! extensions (returning `None` on standard PC DXBC with minimal overhead) and,
//! when needed, strips console metadata, lowers extended opcodes into equivalent
//! standard SM5.0 instructions, updates `dcl_temps`, and recomputes the retail
//! DXBC MD5 digest.

use crate::gpu::dxil::container::hash as dxbc_hash;
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;
use windows_sys::Win32::Foundation::E_FAIL;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};

/// Result of inspecting and lowering an Xbox One SM5.0 DXBC container.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum SanitizeResult {
    /// Standard PC DXBC container; pass original bytes directly to host D3D11.
    Unchanged,
    /// Xbox One SM5.0 DXBC successfully stripped, lowered, and rehashed for PC D3D11.
    Patched(Vec<u8>),
    /// Precompiled console microcode shell with no executable SM5.0 instruction body.
    UnsupportedMicrocode,
}

const OP_AND: u32 = 0x01;
const OP_FTOI: u32 = 0x1B;
const OP_FTOU: u32 = 0x1C;
const OP_IADD: u32 = 0x1E;
const OP_IEQ: u32 = 0x20;
const OP_IMAD: u32 = 0x23;
const OP_IMUL: u32 = 0x26;
const OP_INE: u32 = 0x27;
const OP_ISHL: u32 = 0x29;
const OP_MIN: u32 = 0x33;
const OP_MAX: u32 = 0x34;
const OP_CUSTOMDATA: u32 = 0x35;
const OP_MOV: u32 = 0x36;
const OP_MUL: u32 = 0x38;
const OP_NOT: u32 = 0x3B;
const OP_OR: u32 = 0x3C;
const OP_ULT: u32 = 0x4F;
const OP_UMUL: u32 = 0x51;
const OP_DCL_TEMPS: u32 = 0x68;
const OP_BFI: u32 = 0x8C;
const OP_F32TOF16: u32 = 0xD1;

// Xbox One extended SM5.0 opcodes (>= 0xF0)
const XB_BALLOT64: u32 = 0x0F4;
const XB_IMUL24: u32 = 0x0F5;
const XB_UMUL24: u32 = 0x0F7;
const XB_IMAD24: u32 = 0x0F9;
const XB_UMAD24: u32 = 0x0FA;
const XB_PACK_F32_TO_U8: u32 = 0x14F;
const XB_BFI_B32: u32 = 0x150;
const XB_BFM_B32: u32 = 0x151;
const XB_GET_LANE_ID: u32 = 0x157;
const XB_DS_SWIZZLE: u32 = 0x15C;
const XB_PACK_I16: u32 = 0x15D;
const XB_PACK_F32_TO_SNORM16: u32 = 0x15F;
const XB_PACK_F32_TO_F16: u32 = 0x160;
const XB_ULT64: u32 = 0x1A5;

const CUSTOMDATA_XBOX_CLASS: u32 = 2;
const NULL_OPERAND_TOKEN: u32 = 0x0000_D000;

#[inline]
fn rd32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn parse_operand(toks: &[u32], mut pos: usize) -> Option<(&[u32], usize)> {
    let start = pos;
    let w = *toks.get(pos)?;
    pos += 1;
    let mut ext = (w & 0x8000_0000) != 0;
    while ext {
        let ew = *toks.get(pos)?;
        pos += 1;
        ext = (ew & 0x8000_0000) != 0;
    }
    let num_comp = w & 3;
    let op_type = (w >> 12) & 0xFF;
    let idx_dim = (w >> 20) & 3;
    match op_type {
        4 => {
            // IMMEDIATE32
            pos += if num_comp == 1 { 1 } else { 4 };
        }
        5 => {
            // IMMEDIATE64
            pos += if num_comp == 1 { 2 } else { 4 };
        }
        _ => {
            for d in 0..idx_dim {
                let rep = (w >> (22 + d * 3)) & 7;
                match rep {
                    0 => pos += 1,
                    1 => pos += 2,
                    2 => {
                        let (_, next) = parse_operand(toks, pos)?;
                        pos = next;
                    }
                    3 => {
                        pos += 1;
                        let (_, next) = parse_operand(toks, pos)?;
                        pos = next;
                    }
                    4 => {
                        pos += 2;
                        let (_, next) = parse_operand(toks, pos)?;
                        pos = next;
                    }
                    _ => return None,
                }
            }
        }
    }
    if pos > toks.len() {
        return None;
    }
    Some((&toks[start..pos], pos))
}

fn parse_operands(ins: &[u32]) -> Option<Vec<&[u32]>> {
    let mut pos = 1usize;
    let mut ext = (*ins.first()? & 0x8000_0000) != 0;
    while ext {
        let ew = *ins.get(pos)?;
        pos += 1;
        ext = (ew & 0x8000_0000) != 0;
    }
    let mut ops = Vec::with_capacity(4);
    while pos < ins.len() {
        let (op, next) = parse_operand(ins, pos)?;
        ops.push(op);
        pos = next;
    }
    Some(ops)
}

fn emit(out: &mut Vec<u32>, opcode: u32, operands: &[&[u32]]) {
    let body_len: usize = operands.iter().map(|o| o.len()).sum();
    let tok = (opcode & 0x7FF) | (((1 + body_len) as u32) << 24);
    out.push(tok);
    for o in operands {
        out.extend_from_slice(o);
    }
}

fn dst_mask_info(dst: &[u32]) -> (u32, bool, u32) {
    let w = dst.first().copied().unwrap_or(0);
    let mask = (w >> 4) & 0xF;
    let bits = mask.count_ones();
    let lo_lane = if mask == 0 { 0 } else { mask.trailing_zeros() };
    (mask, bits == 1, lo_lane)
}

#[inline]
fn temp_dst(reg: u32, mask: u32) -> [u32; 2] {
    [0x0010_0002 | ((mask & 0xF) << 4), reg]
}

#[inline]
fn temp_src_vec(reg: u32, swz: u32) -> [u32; 2] {
    [0x0010_0006 | ((swz & 0xFF) << 4), reg]
}

#[inline]
fn temp_src_sel(reg: u32, lane: u32) -> [u32; 2] {
    [0x0010_000A | ((lane & 3) << 4), reg]
}

#[inline]
fn temp_src_for_mask(reg: u32, is_scalar: bool, lane: u32) -> [u32; 2] {
    if is_scalar {
        temp_src_sel(reg, lane)
    } else {
        temp_src_vec(reg, 0xE4)
    }
}

enum ImmOp {
    Scalar([u32; 2]),
    Vec4([u32; 5]),
}

impl ImmOp {
    fn for_mask(val: u32, is_scalar: bool) -> Self {
        if is_scalar {
            Self::Scalar([0x0000_4001, val])
        } else {
            Self::Vec4([0x0000_4002, val, val, val, val])
        }
    }

    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Scalar(a) => a,
            Self::Vec4(a) => a,
        }
    }
}

fn op_sel_lane(src: &[u32], lane: u32) -> Vec<u32> {
    let Some(&w) = src.first() else {
        return Vec::new();
    };
    let op_type = (w >> 12) & 0xFF;
    let num_comp = w & 3;
    if op_type == 4 {
        // IMMEDIATE32
        if num_comp == 1 {
            return src.to_vec();
        }
        let val = src.get(1 + (lane as usize & 3)).copied().unwrap_or(0);
        return vec![0x0000_4001, val];
    }
    let sel_mode = (w >> 2) & 3;
    if sel_mode == 1 {
        // Swizzle -> select1
        let comp = (w >> (4 + (lane & 3) * 2)) & 3;
        let nw = (w & !0x0FFC) | 0x0008 | (comp << 4);
        let mut res = src.to_vec();
        res[0] = nw;
        return res;
    }
    src.to_vec()
}

fn is_dcl_opcode(op: u32) -> bool {
    matches!(op, 0x58..=0x6F | 0x93..=0xA8 | 0xD5..=0xD6)
}

enum RewriteShex {
    Unchanged,
    Patched(Vec<u8>),
    UnsupportedMicrocode,
    Invalid,
}

fn rewrite_shex(pay: &[u8]) -> RewriteShex {
    if pay.len() < 8 {
        return RewriteShex::Invalid;
    }
    let Some(ver) = rd32(pay, 0) else {
        return RewriteShex::Invalid;
    };
    let Some(dwords) = rd32(pay, 4).map(|v| v as usize) else {
        return RewriteShex::Invalid;
    };
    if dwords < 2 || dwords * 4 > pay.len() {
        return RewriteShex::Invalid;
    }
    let mut toks = Vec::with_capacity(dwords);
    for i in 0..dwords {
        let Some(w) = rd32(pay, i * 4) else {
            return RewriteShex::Invalid;
        };
        toks.push(w);
    }

    let mut has_xbox = false;
    let mut stripped_customdata = false;
    let mut insns: Vec<(u32, &[u32])> = Vec::new();
    let mut idx = 2usize;
    let mut temps_idx: Option<usize> = None;
    let mut orig_temps: u32 = 0;
    let mut need_temps = false;

    while idx < dwords {
        let tok = toks[idx];
        let op = tok & 0x7FF;
        if op == OP_CUSTOMDATA {
            let Some(&ln_u32) = toks.get(idx + 1) else {
                return RewriteShex::Invalid;
            };
            let ln = ln_u32 as usize;
            if ln < 2 || idx + ln > dwords {
                return RewriteShex::Invalid;
            }
            let cls = (tok >> 11) & 0x1FFF;
            if cls == CUSTOMDATA_XBOX_CLASS {
                has_xbox = true;
                stripped_customdata = true;
            } else {
                insns.push((op, &toks[idx..idx + ln]));
            }
            idx += ln;
        } else {
            let ln = ((tok >> 24) & 0x7F) as usize;
            let ln = if ln == 0 { 1 } else { ln };
            if idx + ln > dwords {
                return RewriteShex::Invalid;
            }
            if op == OP_DCL_TEMPS && ln == 2 {
                temps_idx = Some(insns.len());
                orig_temps = toks[idx + 1];
            }
            if op >= 0xF0 {
                has_xbox = true;
                if !matches!(
                    op,
                    XB_IMAD24
                        | XB_UMAD24
                        | XB_IMUL24
                        | XB_UMUL24
                        | XB_GET_LANE_ID
                        | XB_DS_SWIZZLE
                        | XB_PACK_I16
                ) {
                    need_temps = true;
                }
            }
            insns.push((op, &toks[idx..idx + ln]));
            idx += ln;
        }
    }

    if !has_xbox {
        return RewriteShex::Unchanged;
    }

    // A precompiled console microcode container embeds hardware ISA inside
    // CUSTOMDATA class 2 and leaves only SM5.0 declarations (zero executable
    // instructions). Forwarding a body-less shader crashes some PC IHV
    // compilers; reject it cleanly instead.
    let has_exec = insns
        .iter()
        .any(|&(op, _)| op != OP_CUSTOMDATA && !is_dcl_opcode(op));
    if stripped_customdata && !has_exec {
        return RewriteShex::UnsupportedMicrocode;
    }

    let t_a = orig_temps;
    let t_b = orig_temps + 1;
    let mut insert_temps_before = None;
    if need_temps && temps_idx.is_none() {
        let first_exec = insns
            .iter()
            .position(|&(op, _)| op != OP_CUSTOMDATA && !is_dcl_opcode(op))
            .unwrap_or(insns.len());
        insert_temps_before = Some(first_exec);
    }

    let mut out = Vec::with_capacity(dwords + 64);
    out.push(ver);
    out.push(0); // patched with final dword count

    for (k, &(op, raw)) in insns.iter().enumerate() {
        if insert_temps_before == Some(k) {
            out.push(0x0200_0000 | OP_DCL_TEMPS);
            out.push(2);
        }
        if temps_idx == Some(k) && need_temps {
            out.push(0x0200_0000 | OP_DCL_TEMPS);
            out.push(orig_temps + 2);
            continue;
        }
        if op < 0xF0 {
            out.extend_from_slice(raw);
            continue;
        }

        let Some(ops) = parse_operands(raw) else {
            return RewriteShex::Invalid;
        };
        match op {
            XB_IMAD24 | XB_UMAD24 => {
                let mut r = raw.to_vec();
                r[0] = (r[0] & !0x7FF) | OP_IMAD;
                out.extend_from_slice(&r);
            }
            XB_IMUL24 | XB_UMUL24 => {
                if ops.len() < 3 {
                    return RewriteShex::Invalid;
                }
                let sm5 = if op == XB_IMUL24 { OP_IMUL } else { OP_UMUL };
                let null_op = [NULL_OPERAND_TOKEN];
                emit(&mut out, sm5, &[&null_op, ops[0], ops[1], ops[2]]);
            }
            XB_BALLOT64 => {
                if ops.len() < 2 {
                    return RewriteShex::Invalid;
                }
                let (dst, s0) = (ops[0], ops[1]);
                let (_, _, lo_lane) = dst_mask_info(dst);
                let s0_x = op_sel_lane(s0, 0);
                let td = temp_dst(t_a, 1);
                let zero = [0x0000_4001, 0];
                emit(&mut out, OP_INE, &[&td, &s0_x, &zero]);
                let mut imm4 = [0x0000_4002, 0, 0, 0, 0];
                imm4[1 + (lo_lane as usize & 3)] = 1;
                let ts = temp_src_vec(t_a, 0x00);
                emit(&mut out, OP_AND, &[dst, &ts, &imm4]);
            }
            XB_PACK_F32_TO_U8 => {
                if ops.len() < 4 {
                    return RewriteShex::Invalid;
                }
                let (dst, s0, s1, s2) = (ops[0], ops[1], ops[2], ops[3]);
                let (m, sc, ln) = dst_mask_info(dst);
                let td_a = temp_dst(t_a, m);
                let ts_a = temp_src_for_mask(t_a, sc, ln);
                let td_b = temp_dst(t_b, m);
                let ts_b = temp_src_for_mask(t_b, sc, ln);
                let f0 = ImmOp::for_mask(0.0f32.to_bits(), sc);
                let f255 = ImmOp::for_mask(255.0f32.to_bits(), sc);
                let i3 = ImmOp::for_mask(3, sc);
                let i8 = ImmOp::for_mask(8, sc);
                emit(&mut out, OP_MAX, &[&td_a, s0, f0.as_slice()]);
                emit(&mut out, OP_MIN, &[&td_a, &ts_a, f255.as_slice()]);
                emit(&mut out, OP_FTOU, &[&td_a, &ts_a]);
                emit(&mut out, OP_ISHL, &[&td_b, s1, i3.as_slice()]);
                emit(&mut out, OP_BFI, &[dst, i8.as_slice(), &ts_b, &ts_a, s2]);
            }
            XB_BFI_B32 => {
                if ops.len() < 4 {
                    return RewriteShex::Invalid;
                }
                let (dst, mask_op, a, b) = (ops[0], ops[1], ops[2], ops[3]);
                let (m, sc, ln) = dst_mask_info(dst);
                let td_a = temp_dst(t_a, m);
                let ts_a = temp_src_for_mask(t_a, sc, ln);
                let td_b = temp_dst(t_b, m);
                let ts_b = temp_src_for_mask(t_b, sc, ln);
                emit(&mut out, OP_AND, &[&td_a, mask_op, a]);
                emit(&mut out, OP_NOT, &[&td_b, mask_op]);
                emit(&mut out, OP_AND, &[&td_b, &ts_b, b]);
                emit(&mut out, OP_OR, &[dst, &ts_a, &ts_b]);
            }
            XB_BFM_B32 => {
                if ops.len() < 3 {
                    return RewriteShex::Invalid;
                }
                let (dst, width, offset) = (ops[0], ops[1], ops[2]);
                let (m, sc, ln) = dst_mask_info(dst);
                let td_a = temp_dst(t_a, m);
                let ts_a = temp_src_for_mask(t_a, sc, ln);
                let i1 = ImmOp::for_mask(1, sc);
                let im1 = ImmOp::for_mask(u32::MAX, sc);
                emit(&mut out, OP_ISHL, &[&td_a, i1.as_slice(), width]);
                emit(&mut out, OP_IADD, &[&td_a, &ts_a, im1.as_slice()]);
                emit(&mut out, OP_ISHL, &[dst, &ts_a, offset]);
            }
            XB_GET_LANE_ID => {
                if ops.is_empty() {
                    return RewriteShex::Invalid;
                }
                let dst = ops[0];
                let (_, sc, _) = dst_mask_info(dst);
                let i0 = ImmOp::for_mask(0, sc);
                emit(&mut out, OP_MOV, &[dst, i0.as_slice()]);
            }
            XB_DS_SWIZZLE => {
                if ops.len() < 2 {
                    return RewriteShex::Invalid;
                }
                emit(&mut out, OP_MOV, &[ops[0], ops[1]]);
            }
            XB_PACK_I16 => {
                if ops.len() < 3 {
                    return RewriteShex::Invalid;
                }
                let (dst, s0, s1) = (ops[0], ops[1], ops[2]);
                let (_, sc, _) = dst_mask_info(dst);
                let i16_imm = ImmOp::for_mask(16, sc);
                emit(&mut out, OP_BFI, &[dst, i16_imm.as_slice(), i16_imm.as_slice(), s1, s0]);
            }
            XB_PACK_F32_TO_SNORM16 => {
                if ops.len() < 3 {
                    return RewriteShex::Invalid;
                }
                let (dst, s0, s1) = (ops[0], ops[1], ops[2]);
                let (m, sc, ln) = dst_mask_info(dst);
                let td_a = temp_dst(t_a, m);
                let ts_a = temp_src_for_mask(t_a, sc, ln);
                let td_b = temp_dst(t_b, m);
                let ts_b = temp_src_for_mask(t_b, sc, ln);
                let fm1 = ImmOp::for_mask((-1.0f32).to_bits(), sc);
                let fp1 = ImmOp::for_mask(1.0f32.to_bits(), sc);
                let fscale = ImmOp::for_mask(32767.0f32.to_bits(), sc);
                let i16_imm = ImmOp::for_mask(16, sc);
                emit(&mut out, OP_MAX, &[&td_a, s0, fm1.as_slice()]);
                emit(&mut out, OP_MIN, &[&td_a, &ts_a, fp1.as_slice()]);
                emit(&mut out, OP_MUL, &[&td_a, &ts_a, fscale.as_slice()]);
                emit(&mut out, OP_FTOI, &[&td_a, &ts_a]);
                emit(&mut out, OP_MAX, &[&td_b, s1, fm1.as_slice()]);
                emit(&mut out, OP_MIN, &[&td_b, &ts_b, fp1.as_slice()]);
                emit(&mut out, OP_MUL, &[&td_b, &ts_b, fscale.as_slice()]);
                emit(&mut out, OP_FTOI, &[&td_b, &ts_b]);
                emit(&mut out, OP_BFI, &[dst, i16_imm.as_slice(), i16_imm.as_slice(), &ts_b, &ts_a]);
            }
            XB_PACK_F32_TO_F16 => {
                if ops.len() < 3 {
                    return RewriteShex::Invalid;
                }
                let (dst, s0, s1) = (ops[0], ops[1], ops[2]);
                let (m, sc, ln) = dst_mask_info(dst);
                let td_a = temp_dst(t_a, m);
                let ts_a = temp_src_for_mask(t_a, sc, ln);
                let td_b = temp_dst(t_b, m);
                let ts_b = temp_src_for_mask(t_b, sc, ln);
                let i16_imm = ImmOp::for_mask(16, sc);
                emit(&mut out, OP_F32TOF16, &[&td_a, s0]);
                emit(&mut out, OP_F32TOF16, &[&td_b, s1]);
                emit(&mut out, OP_BFI, &[dst, i16_imm.as_slice(), i16_imm.as_slice(), &ts_b, &ts_a]);
            }
            XB_ULT64 => {
                if ops.len() < 3 {
                    return RewriteShex::Invalid;
                }
                let (dst, s0, s1) = (ops[0], ops[1], ops[2]);
                let s0_lo = op_sel_lane(s0, 0);
                let s0_hi = op_sel_lane(s0, 1);
                let s1_lo = op_sel_lane(s1, 0);
                let s1_hi = op_sel_lane(s1, 1);
                let td_ax = temp_dst(t_a, 1);
                let td_ay = temp_dst(t_a, 2);
                let td_bx = temp_dst(t_b, 1);
                let ts_ax = temp_src_sel(t_a, 0);
                let ts_ay = temp_src_sel(t_a, 1);
                let ts_bx = temp_src_sel(t_b, 0);
                emit(&mut out, OP_ULT, &[&td_ax, &s0_lo, &s1_lo]);
                emit(&mut out, OP_ULT, &[&td_ay, &s0_hi, &s1_hi]);
                emit(&mut out, OP_IEQ, &[&td_bx, &s0_hi, &s1_hi]);
                emit(&mut out, OP_AND, &[&td_ax, &ts_bx, &ts_ax]);
                emit(&mut out, OP_OR, &[dst, &ts_ay, &ts_ax]);
            }
            _ => {
                crate::xlog_warn!("d3d11x: unlowered extended DXBC opcode {op:#x}");
                return RewriteShex::Invalid;
            }
        }
    }

    if insert_temps_before == Some(insns.len()) {
        out.push(0x0200_0000 | OP_DCL_TEMPS);
        out.push(2);
    }

    out[1] = out.len() as u32;
    let mut bytes = Vec::with_capacity(out.len() * 4);
    for w in out {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    RewriteShex::Patched(bytes)
}

/// Inspects `blob` as a DXBC container with Xbox One SM5.0 extensions
/// (`XHSH`/`XPDP`, `CUSTOMDATA` class 2, or extended opcodes `>= 0xF0`).
pub(super) fn sanitize_xbox_sm5_dxbc(blob: &[u8]) -> SanitizeResult {
    if blob.len() < 32 || &blob[0..4] != b"DXBC" {
        return SanitizeResult::Unchanged;
    }
    let Some(total_sz) = rd32(blob, 24).map(|v| v as usize) else {
        return SanitizeResult::Unchanged;
    };
    let Some(n_chunks) = rd32(blob, 28).map(|v| v as usize) else {
        return SanitizeResult::Unchanged;
    };
    if total_sz > blob.len() || n_chunks == 0 || n_chunks > 64 || 32 + n_chunks * 4 > total_sz {
        return SanitizeResult::Unchanged;
    }

    let mut has_xbox = false;
    let mut kept: Vec<([u8; 4], Vec<u8>)> = Vec::with_capacity(n_chunks);

    for i in 0..n_chunks {
        let Some(co) = rd32(blob, 32 + i * 4).map(|v| v as usize) else {
            return SanitizeResult::Unchanged;
        };
        if co + 8 > total_sz {
            return SanitizeResult::Unchanged;
        }
        let tag = [blob[co], blob[co + 1], blob[co + 2], blob[co + 3]];
        let Some(csz) = rd32(blob, co + 4).map(|v| v as usize) else {
            return SanitizeResult::Unchanged;
        };
        let Some(pay) = blob.get(co + 8..co + 8 + csz) else {
            return SanitizeResult::Unchanged;
        };
        if &tag == b"XHSH" || &tag == b"XPDP" {
            has_xbox = true;
            continue;
        }
        if &tag == b"SHDR" || &tag == b"SHEX" {
            match rewrite_shex(pay) {
                RewriteShex::Patched(rewritten) => {
                    has_xbox = true;
                    kept.push((tag, rewritten));
                    continue;
                }
                RewriteShex::UnsupportedMicrocode => {
                    return SanitizeResult::UnsupportedMicrocode;
                }
                RewriteShex::Invalid => {
                    return SanitizeResult::Unchanged;
                }
                RewriteShex::Unchanged => {}
            }
        }
        kept.push((tag, pay.to_vec()));
    }

    if !has_xbox {
        return SanitizeResult::Unchanged;
    }

    let header_size = 32 + kept.len() * 4;
    let body_size: usize = kept.iter().map(|(_, p)| 8 + p.len()).sum();
    let new_total = header_size + body_size;

    let mut out = Vec::with_capacity(new_total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(new_total as u32).to_le_bytes());
    out.extend_from_slice(&(kept.len() as u32).to_le_bytes());

    let mut cur = header_size;
    for (_, pay) in &kept {
        out.extend_from_slice(&(cur as u32).to_le_bytes());
        cur += 8 + pay.len();
    }
    for (tag, pay) in &kept {
        out.extend_from_slice(tag);
        out.extend_from_slice(&(pay.len() as u32).to_le_bytes());
        out.extend_from_slice(pay);
    }

    let digest = dxbc_hash(&out[20..]);
    out[4..20].copy_from_slice(&digest);
    SanitizeResult::Patched(out)
}

/// Pure-HLSL polyfill for Xbox One `d3dcompiler_47` built-in intrinsics (`__XB_*`).
/// Prepended ahead of `#line 1` when guest HLSL references Xbox intrinsics or
/// includes a header that uses them.
const XBOX_HLSL_INTRINSICS_SHIM: &[u8] = b"\
#ifndef __UCL_XB_INTRINSICS_SHIM\n\
#define __UCL_XB_INTRINSICS_SHIM 1\n\
uint __XB_UBFE(uint width, uint offset, uint src) {\n\
    uint o = offset & 31u;\n\
    uint m = (width >= 32u) ? 0xffffffffu : ((1u << width) - 1u);\n\
    return (src >> o) & m;\n\
}\n\
int __XB_IBFE(uint width, uint offset, uint src) {\n\
    if (width == 0u) return 0;\n\
    uint w = min(width, 32u);\n\
    uint o = offset & 31u;\n\
    int s = asint(src << (32u - min(w + o, 32u)));\n\
    return s >> (32u - w);\n\
}\n\
uint2 __XB_Ballot64(uint p) {\n\
    return (p != 0u) ? uint2(0xffffffffu, 0xffffffffu) : uint2(0u, 0u);\n\
}\n\
int __XB_Min3_I32(int a, int b, int c) { return min(min(a, b), c); }\n\
int __XB_Max3_I32(int a, int b, int c) { return max(max(a, b), c); }\n\
int __XB_Med3_I32(int a, int b, int c) { return max(min(a, b), min(max(a, b), c)); }\n\
uint __XB_Min3_U32(uint a, uint b, uint c) { return min(min(a, b), c); }\n\
uint __XB_Max3_U32(uint a, uint b, uint c) { return max(max(a, b), c); }\n\
uint __XB_Med3_U32(uint a, uint b, uint c) { return max(min(a, b), min(max(a, b), c)); }\n\
float __XB_Min3_F32(float a, float b, float c) { return min(min(a, b), c); }\n\
float __XB_Max3_F32(float a, float b, float c) { return max(max(a, b), c); }\n\
float __XB_Med3_F32(float a, float b, float c) { return max(min(a, b), min(max(a, b), c)); }\n\
#define __XB_MakeUniform(x) (x)\n\
#endif\n\
#line 1\n";

fn inject_xbox_hlsl_shim(src: &[u8]) -> Option<Vec<u8>> {
    let needs_shim = src.windows(b"__XB_".len()).any(|w| w == b"__XB_")
        || src.windows(b"common_header.h".len()).any(|w| w == b"common_header.h");
    if !needs_shim {
        return None;
    }
    let mut out = Vec::with_capacity(XBOX_HLSL_INTRINSICS_SHIM.len() + src.len());
    out.extend_from_slice(XBOX_HLSL_INTRINSICS_SHIM);
    out.extend_from_slice(src);
    Some(out)
}

type D3DCompileFn = unsafe extern "system" fn(
    *const c_void,
    usize,
    *const c_char,
    *const c_void,
    *mut c_void,
    *const c_char,
    *const c_char,
    u32,
    u32,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

fn host_d3d_compile() -> Option<D3DCompileFn> {
    static FN: OnceLock<Option<D3DCompileFn>> = OnceLock::new();
    *FN.get_or_init(|| unsafe {
        let h = LoadLibraryA(c"d3dcompiler_47.dll".as_ptr().cast());
        if h.is_null() {
            return None;
        }
        let p = GetProcAddress(h, c"D3DCompile".as_ptr().cast())?;
        Some(std::mem::transmute::<_, D3DCompileFn>(p))
    })
}

unsafe extern "system" fn d3d_compile_xbox_hlsl(
    src_data: *const c_void,
    src_size: usize,
    source_name: *const c_char,
    defines: *const c_void,
    include: *mut c_void,
    entrypoint: *const c_char,
    target: *const c_char,
    flags1: u32,
    flags2: u32,
    pp_code: *mut *mut c_void,
    pp_errors: *mut *mut c_void,
) -> i32 {
    let Some(real_compile) = host_d3d_compile() else {
        return E_FAIL;
    };
    let shimmed = if !src_data.is_null() && src_size > 0 {
        let slice = std::slice::from_raw_parts(src_data as *const u8, src_size);
        inject_xbox_hlsl_shim(slice)
    } else {
        None
    };
    let (use_ptr, use_len) = match shimmed.as_deref() {
        Some(buf) => (buf.as_ptr() as *const c_void, buf.len()),
        None => (src_data, src_size),
    };
    let hr = real_compile(
        use_ptr,
        use_len,
        source_name,
        defines,
        include,
        entrypoint,
        target,
        flags1,
        flags2,
        pp_code,
        pp_errors,
    );
    if shimmed.is_some() {
        static OK_N: AtomicU32 = AtomicU32::new(0);
        static ERR_N: AtomicU32 = AtomicU32::new(0);
        if hr >= 0 {
            if OK_N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_info!("d3dcompiler: compiled shimmed Xbox HLSL ({src_size} bytes) -> S_OK");
            }
        } else if ERR_N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!(
                "d3dcompiler: shimmed Xbox HLSL compile failed ({src_size} bytes) -> hr={:#x}",
                hr as u32
            );
        }
    }
    hr
}

pub(crate) fn d3dcompiler_exports() -> Vec<(&'static str, usize)> {
    vec![("D3DCompile", d3d_compile_xbox_hlsl as usize)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_dxbc(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let hdr = 32 + chunks.len() * 4;
        let body: usize = chunks.iter().map(|(_, p)| 8 + p.len()).sum();
        let total = hdr + body;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        let mut cur = hdr;
        for (_, p) in chunks {
            out.extend_from_slice(&(cur as u32).to_le_bytes());
            cur += 8 + p.len();
        }
        for (tag, p) in chunks {
            out.extend_from_slice(*tag);
            out.extend_from_slice(&(p.len() as u32).to_le_bytes());
            out.extend_from_slice(p);
        }
        let d = dxbc_hash(&out[20..]);
        out[4..20].copy_from_slice(&d);
        out
    }

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(words.len() * 4);
        for &w in words {
            b.extend_from_slice(&w.to_le_bytes());
        }
        b
    }

    fn extract_shex_words(dxbc: &[u8]) -> Vec<u32> {
        let n = rd32(dxbc, 28).unwrap() as usize;
        for i in 0..n {
            let co = rd32(dxbc, 32 + i * 4).unwrap() as usize;
            if &dxbc[co..co + 4] == b"SHEX" {
                let sz = rd32(dxbc, co + 4).unwrap() as usize;
                let pay = &dxbc[co + 8..co + 8 + sz];
                return (0..sz / 4).map(|k| rd32(pay, k * 4).unwrap()).collect();
            }
        }
        panic!("SHEX chunk missing");
    }

    #[test]
    fn standard_pc_dxbc_returns_unchanged() {
        let shex = words_to_bytes(&[
            0x0000_0050, 5, // ps_5_0, 5 dwords
            0x0200_0068, 1, // dcl_temps 1
            0x0100_003E,    // ret
        ]);
        let dxbc = build_dxbc(&[(b"SHEX", &shex)]);
        assert_eq!(sanitize_xbox_sm5_dxbc(&dxbc), SanitizeResult::Unchanged);
    }

    #[test]
    fn rejects_gcn_microcode_only_shell_without_sm5_body() {
        let mut sw = vec![
            0x0001_0050, 0, // vs_5_0
            0x0000_1035, 5, 0x2B, 0x10050, 0x8000_0007, // CUSTOMDATA cls=2 header
            0x0100_086A, // dcl_globalFlags
            0x0400_00A2, 0x0010_7001, 0x41, 0x10, // dcl_resource_structured t65, 16
            0x0000_1035, 6, 0x50017, 0x100, 0x100, 0x17AA_CCFF, // CUSTOMDATA cls=2 microcode
        ];
        sw[1] = sw.len() as u32;
        let dxbc = build_dxbc(&[(b"SHEX", &words_to_bytes(&sw))]);
        assert_eq!(sanitize_xbox_sm5_dxbc(&dxbc), SanitizeResult::UnsupportedMicrocode);
    }

    #[test]
    fn hlsl_shim_only_prepends_when_xbox_intrinsics_or_header_referenced() {
        assert!(inject_xbox_hlsl_shim(b"float4 main() : SV_Target { return 1; }").is_none());
        let with_hdr = inject_xbox_hlsl_shim(b"#include \"common_header.h\"\nfloat4 main():SV_Target{return 0;}")
            .expect("common_header.h must trigger shim");
        assert!(with_hdr.starts_with(XBOX_HLSL_INTRINSICS_SHIM));
        assert!(with_hdr.ends_with(b"#include \"common_header.h\"\nfloat4 main():SV_Target{return 0;}"));
        let with_intr = inject_xbox_hlsl_shim(b"uint f(uint x) { return __XB_UBFE(8, 0, x); }")
            .expect("__XB_ must trigger shim");
        assert!(with_intr.starts_with(XBOX_HLSL_INTRINSICS_SHIM));
    }

    #[test]
    fn lowers_xbox_opcodes_strips_metadata_and_rehashes() {
        let shex_words = [
            0x0005_0050, 0, // cs_5_0, patched below
            // CUSTOMDATA class 2 (5 dwords)
            0x0000_1035, 5, 0x6E, 0x50, 0x69,
            // dcl_temps 2
            0x0200_0068, 2,
            // umad24 (0xFA) r0.x, r0.y, 80, r1.x
            0x0900_00FA, 0x0010_0012, 0, 0x0010_001A, 0, 0x0000_4001, 80, 0x0010_000A, 1,
            // pack_f32_to_u8 (0x14F) r0.y, r0.y, 0, r1.x
            0x0900_014F, 0x0010_0022, 0, 0x0010_001A, 0, 0x0000_4001, 0, 0x0010_000A, 1,
            // ballot64 (0xF4) r1.xy, r0.xxxx
            0x0500_00F4, 0x0010_0032, 1, 0x0010_0006, 0,
            // ult64 (0x1A5) r0.x, r1.xyxx, (1, 0, 0, 0)
            0x0A00_01A5, 0x0010_0012, 0, 0x0010_0046, 1, 0x0000_4002, 1, 0, 0, 0,
            // pack_f32_to_f16 (0x160) r0.z, r0.x, 0.0
            0x0700_0160, 0x0010_0042, 0, 0x0010_000A, 0, 0x0000_4001, 0,
            // ret
            0x0100_003E,
        ];
        let mut sw = shex_words.to_vec();
        sw[1] = sw.len() as u32;
        let shex = words_to_bytes(&sw);
        let dxbc = build_dxbc(&[(b"SHEX", &shex), (b"XHSH", &[1; 8]), (b"XPDP", &[2; 8])]);

        let SanitizeResult::Patched(patched) = sanitize_xbox_sm5_dxbc(&dxbc) else {
            panic!("must sanitize xbox dxbc");
        };
        assert_eq!(&patched[4..20], &dxbc_hash(&patched[20..]));
        // XHSH and XPDP must be stripped -> only SHEX remains.
        assert_eq!(rd32(&patched, 28).unwrap(), 1);

        let out = extract_shex_words(&patched);
        assert_eq!(out[1] as usize, out.len());
        // Walk every output instruction and verify no extended opcodes (>= 0xF0) or class-2 customdata remain.
        let mut idx = 2usize;
        let mut temps_seen = None;
        let mut imad_seen = false;
        let mut bfi_count = 0;
        let mut f32tof16_count = 0;
        while idx < out.len() {
            let tok = out[idx];
            let op = tok & 0x7FF;
            assert!(op < 0xF0, "unexpected extended opcode {op:#x}");
            assert_ne!(op, OP_CUSTOMDATA, "class-2 customdata must be stripped");
            let ln = ((tok >> 24) & 0x7F).max(1) as usize;
            if op == OP_DCL_TEMPS {
                temps_seen = Some(out[idx + 1]);
            } else if op == OP_IMAD {
                imad_seen = true;
            } else if op == OP_BFI {
                bfi_count += 1;
            } else if op == OP_F32TOF16 {
                f32tof16_count += 1;
            }
            idx += ln;
        }
        assert_eq!(idx, out.len());
        assert_eq!(temps_seen, Some(4)); // orig 2 + 2 scratch temps
        assert!(imad_seen);
        assert_eq!(bfi_count, 2); // pack_f32_to_u8 + pack_f32_to_f16
        assert_eq!(f32tof16_count, 2);
    }
}

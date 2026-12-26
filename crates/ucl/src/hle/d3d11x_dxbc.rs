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
const OP_DCL_RESOURCE: u32 = 0x58;
const OP_DCL_TEMPS: u32 = 0x68;
const OP_BFI: u32 = 0x8C;
const OP_DCL_UAV_TYPED: u32 = 0x9C;
const OP_DCL_RESOURCE_STRUCTURED: u32 = 0xA2;
const OP_STORE_UAV_TYPED: u32 = 0xA4;
const OP_F32TOF16: u32 = 0x82;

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
    matches!(op, 0x58..=0x6A | 0x8F..=0xA2 | 0xCE)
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
    SanitizeResult::Patched(build_container(kept))
}

/// Puts chunks into a new DXBC container with a valid digest.
fn build_container(kept: Vec<([u8; 4], Vec<u8>)>) -> Vec<u8> {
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
    out
}

/// `None` if the operand is no resource, `Some(None)` if its slot isn't a plain number.
fn resource_slot(operand: &[u32]) -> Option<Option<u32>> {
    let w = *operand.first()?;
    if (w >> 12) & 0xFF != 7 {
        return None;
    }
    let plain = (w >> 20) & 3 == 1 && (w >> 22) & 7 == 0;
    Some(if plain { operand.last().copied() } else { None })
}

/// Turns the texture at t64 into a typed buffer. `None` if any use of it has no equal form.
fn rewrite_table_shex(pay: &[u8]) -> Option<Vec<u8>> {
    const DIM_BUFFER: u32 = 1;
    const DIM_TEXTURE1D: u32 = 2;
    let dwords = rd32(pay, 4)? as usize;
    if dwords < 2 {
        return None;
    }
    let mut toks = (0..dwords).map(|i| rd32(pay, i * 4)).collect::<Option<Vec<u32>>>()?;
    let (mut table, mut ring) = (false, false);
    let mut idx = 2usize;
    while idx < dwords {
        let tok = toks[idx];
        let op = tok & 0x7FF;
        if op == OP_CUSTOMDATA {
            let ln = *toks.get(idx + 1)? as usize;
            if ln < 2 || idx + ln > dwords {
                return None;
            }
            idx += ln;
            continue;
        }
        let ln = ((tok >> 24) & 0x7F).max(1) as usize;
        let ins = toks.get(idx..idx + ln)?;
        if op == OP_DCL_RESOURCE || op == OP_DCL_RESOURCE_STRUCTURED {
            if tok & 0x8000_0000 != 0 {
                return None;
            }
            // The return type or the stride follows the operand.
            let (operand, _) = parse_operand(ins, 1)?;
            match (op, resource_slot(operand)??) {
                (OP_DCL_RESOURCE, TABLE_SLOT) => {
                    if table || (tok >> 11) & 0x1F != DIM_TEXTURE1D {
                        return None;
                    }
                    table = true;
                    toks[idx] = (tok & !(0x1F << 11)) | (DIM_BUFFER << 11);
                }
                (OP_DCL_RESOURCE_STRUCTURED, RING_SLOT) => ring = ins.last() == Some(&16),
                _ => {}
            }
        } else if !is_dcl_opcode(op) {
            let mut reads_table = false;
            for (n, operand) in parse_operands(ins)?.into_iter().enumerate() {
                match resource_slot(operand) {
                    Some(Some(TABLE_SLOT)) if op == OP_LD && n == 2 => reads_table = true,
                    // Another instruction (sample, resinfo) or an index known only at run time.
                    Some(Some(TABLE_SLOT)) | Some(None) => return None,
                    _ => {}
                }
            }
            // `ld_indexable` repeats the dimension in an extended token.
            let mut at = idx;
            while reads_table && toks[at] & 0x8000_0000 != 0 {
                at += 1;
                let ext = toks[at];
                match (ext & 0x3F, (ext >> 6) & 0x1F) {
                    (2, DIM_TEXTURE1D) => toks[at] = (ext & !(0x1F << 6)) | (DIM_BUFFER << 6),
                    (3, _) => {} // return type
                    _ => return None, // a texel offset, or a dimension unlike the declared one
                }
            }
        }
        idx += ln;
    }
    // Only this pair belongs to the constant ring. Other textures at t64 are the title's.
    (table && ring).then(|| toks.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// Variant of a converted shader that reads the constant ring's table at t64 from a typed
/// buffer and not from a 1D texture. `None` if there is no such table or it can't change.
pub(super) fn rewrite_table_to_buffer(blob: &[u8]) -> Option<Vec<u8>> {
    rewrite_code(blob, rewrite_table_shex)
}

/// Declares the typed 3D views (u#) of a shader as 2D textures. Returns the code and the views as
/// tokens with a bit for each. `None` if there are none, or if one is used for more than writes.
fn rewrite_volume_shex(pay: &[u8]) -> Option<(Vec<u8>, u8)> {
    const DIM_TEXTURE2D: u32 = 3;
    const DIM_TEXTURE3D: u32 = 5;
    const OPERAND_VIEW: u32 = 30;
    let dwords = rd32(pay, 4)? as usize;
    let mut toks = (0..dwords).map(|i| rd32(pay, i * 4)).collect::<Option<Vec<u32>>>()?;
    if toks.len() < 2 || toks[0] & 0xFF != 0x50 { return None; }
    let (mut views, mut at) = (0u8, 2);
    while at < toks.len() {
        let ins = instruction(&toks, at)?;
        let (len, op) = (ins.len(), ins[0] & 0x7FF);
        if op == OP_DCL_UAV_TYPED && (ins[0] >> 11) & 0x1F == DIM_TEXTURE3D {
            if ins[0] & 0x8000_0000 != 0 { return None; }
            views |= 1u8.checked_shl(*ins.get(2)?)?;
            toks[at] = (toks[at] & !(0x1F << 11)) | (DIM_TEXTURE2D << 11);
        } else if op != OP_CUSTOMDATA && op != OP_STORE_UAV_TYPED && !is_dcl_opcode(op) {
            // A 2D texture has the same coordinates for a write. Other uses may not be equal.
            for operand in parse_operands(ins)? {
                if (operand[0] >> 12) & 0xFF == OPERAND_VIEW
                    && 1u8.checked_shl(*operand.last()?).is_none_or(|slot| views & slot != 0)
                {
                    return None;
                }
            }
        }
        at += len;
    }
    (views != 0).then(|| (toks.iter().flat_map(|w| w.to_le_bytes()).collect(), views))
}

/// Variant of a compute shader for 2D textures in the slots (a bit for each) where it declares
/// 3D ones. `None` if it declares none or can't change.
pub(super) fn rewrite_volume_views(blob: &[u8]) -> Option<(Vec<u8>, u8)> {
    let mut views = 0;
    let code = rewrite_code(blob, |pay| {
        let (code, slots) = rewrite_volume_shex(pay)?;
        views = slots;
        Some(code)
    })?;
    Some((code, views))
}

/// Changes the code of a shader. Its reflection data, which would describe the old code, is left out.
fn rewrite_code(blob: &[u8], mut rewrite: impl FnMut(&[u8]) -> Option<Vec<u8>>) -> Option<Vec<u8>> {
    if blob.get(..4)? != b"DXBC" {
        return None;
    }
    let mut kept = Vec::new();
    let mut code = false;
    for i in 0..rd32(blob, 28)?.min(64) as usize {
        let co = rd32(blob, 32 + i * 4)? as usize;
        let tag: [u8; 4] = blob.get(co..co + 4)?.try_into().ok()?;
        let pay = blob.get(co + 8..co + 8 + rd32(blob, co + 4)? as usize)?;
        match &tag {
            b"SHDR" | b"SHEX" => {
                kept.push((tag, rewrite(pay)?));
                code = true;
            }
            // The host doesn't need it.
            b"RDEF" => {}
            _ => kept.push((tag, pay.to_vec())),
        }
    }
    code.then(|| build_container(kept))
}

/// What can change the bytes that a vertex shader writes through its views. Inputs that only
/// reach its outputs, like the position, are left out.
#[derive(Default)]
pub(super) struct ExportInputs {
    /// Vertex data, a sampler or a use of the guest constants that isn't followed. Another run
    /// can't be told to be the same then.
    pub unknown: bool,
    /// The results can differ with what the exchange of the note finds (see `Code::notes_once`).
    /// They are the same from the second run on.
    pub noted: bool,
    /// Resource slots without the constant table at t64 and its data at t65.
    pub srvs: u128,
    /// Constant buffer slots, their rows 0..127, and the slots that are also read elsewhere.
    pub cbs: u16,
    pub cb_rows: [u128; 16],
    pub cb_rest: u16,
    /// Guest constant registers c0..c255, unless the code computes their numbers.
    regs: [u128; 2],
    numbers: Option<Box<Numbers>>,
}

/// Reads four dwords of a constant buffer by slot and row.
type Rows<'a> = &'a dyn Fn(u32, u32) -> Option<[u32; 4]>;

impl ExportInputs {
    /// Registers that reach an export with these constant buffers. `None` if a number isn't found.
    pub(super) fn registers(&self, row: Rows) -> Option<[u128; 2]> {
        match &self.numbers {
            Some(n) => n.registers(row),
            None => Some(self.regs),
        }
    }
}

const OP_BREAK: u32 = 0x02;
const OP_BREAKC: u32 = 0x03;
const OP_CASE: u32 = 0x06;
const OP_CONTINUE: u32 = 0x07;
const OP_CONTINUEC: u32 = 0x08;
const OP_DEFAULT: u32 = 0x0A;
const OP_DISCARD: u32 = 0x0D;
const OP_ELSE: u32 = 0x12;
const OP_ENDIF: u32 = 0x15;
const OP_ENDLOOP: u32 = 0x16;
const OP_ENDSWITCH: u32 = 0x17;
const OP_IF: u32 = 0x1F;
const OP_LD: u32 = 0x2D;
const OP_LOOP: u32 = 0x30;
const OP_RET: u32 = 0x3E;
const OP_RETC: u32 = 0x3F;
const OP_SWITCH: u32 = 0x4C;
const OP_LD_STRUCTURED: u32 = 0xA7;
const OP_STORE_STRUCTURED: u32 = 0xA8;
const OP_CMP_EXCH: u32 = 0xB9;

/// Slots of the constant table and of the constants (see `constant_ring`).
pub(super) const TABLE_SLOT: u32 = 64;
pub(super) const RING_SLOT: u32 = 65;
/// Views of guest memory by bytes, and by dwords with swapped bytes (see `memexport`).
pub(super) const BYTE_SLOT: u32 = 56;
pub(super) const DWORD_SLOT: u32 = 60;
pub(super) const EXPORT_SLOTS: [u32; 2] = [BYTE_SLOT, DWORD_SLOT];
/// View that takes a note, like the first bad format (see `Code::notes_once`).
pub(super) const NOTE_SLOT: u32 = 61;

/// Components of its sources that an instruction reads.
#[derive(Clone, Copy, PartialEq)]
enum Reads {
    /// Each written component comes from the same position of the sources.
    Same,
    /// The first positions decide everything.
    First(u8),
}

/// Destinations, reads and number of operands. `None` for an instruction that isn't followed.
fn op_shape(op: u32) -> Option<(usize, Reads, usize)> {
    use Reads::*;
    Some(match op {
        // exp, frc, ftoi, ftou, ineg, itof, log, mov, not, round, rsq, sqrt, utof, rcp,
        // f32tof16, f16tof32, countbits, firstbit, bfrev
        0x19..=0x1C | 0x28 | 0x2B | 0x2F | 0x36 | 0x3B | 0x40..=0x44 | 0x4B | 0x56 | 0x81..=0x83
        | 0x86..=0x89 | 0x8D => (1, Same, 2),
        // add, and, div, eq, ge, iadd, ieq, ige, ilt, imax, imin, ine, ishl, ishr, lt, min, max,
        // mul, ne, or, ult, uge, umax, umin, ushr, xor
        0x00 | 0x01 | 0x0E | 0x18 | 0x1D | 0x1E | 0x20..=0x22 | 0x24 | 0x25 | 0x27 | 0x29 | 0x2A
        | 0x31 | 0x33 | 0x34 | 0x38 | 0x39 | 0x3C | 0x4F | 0x50 | 0x53..=0x55 | 0x57 => (1, Same, 3),
        // imad, mad, movc, umad, ubfe, ibfe
        0x23 | 0x32 | 0x37 | 0x52 | 0x8A | 0x8B => (1, Same, 4),
        0x8C => (1, Same, 5), // bfi
        0x4D => (2, Same, 3), // sincos
        0x26 | 0x4E | 0x51 | 0x84 | 0x85 => (2, Same, 4), // imul, udiv, umul, uaddc, usubb
        0x8E => (2, Same, 5), // swapc
        0x0F => (1, First(2), 3), // dp2, dp3, dp4
        0x10 => (1, First(3), 3),
        0x11 => (1, First(4), 3),
        0x79 => (1, First(4), 2), // bufinfo
        // ld, resinfo, ld_uav_typed, ld_raw
        0x2D | 0x3D | 0xA3 | 0xA5 => (1, First(4), 3),
        // ld_ms, sample, gather4, ld_structured
        0x2E | 0x45 | 0x6D | 0xA7 => (1, First(4), 4),
        // sample_c, sample_c_lz, sample_l, sample_b, gather4_c, gather4_po
        0x46..=0x48 | 0x4A | 0x7E | 0x7F => (1, First(4), 5),
        0x49 | 0x80 => (1, First(4), 6), // sample_d, gather4_po_c
        // store_uav_typed, store_raw, atomics without a result
        0xA4 | 0xA6 | 0xA9..=0xAB | 0xAD..=0xB1 => (0, First(4), 3),
        0xA8 | 0xAC => (0, First(4), 4), // store_structured, atomic_cmp_store
        0xB2 | 0xB3 => (1, First(4), 2), // imm_atomic_alloc, imm_atomic_consume
        0xB4..=0xB8 | 0xBA..=0xBD => (1, First(4), 4), // imm_atomic_*
        0xB9 => (1, First(4), 5), // imm_atomic_cmp_exch
        OP_BREAKC | OP_CASE | OP_CONTINUEC | OP_DISCARD | OP_IF | OP_RETC | OP_SWITCH => (0, First(1), 1),
        OP_BREAK | OP_CONTINUE | OP_DEFAULT | OP_ELSE | OP_ENDIF | OP_ENDLOOP | OP_ENDSWITCH
        | OP_LOOP | OP_RET | 0x3A | 0xBE => (0, First(0), 0), // also nop, sync
        _ => return None,
    })
}

/// Writes through a view, among them the atomics and counters.
fn is_export(op: u32) -> bool {
    matches!(op, 0xA4 | 0xA6 | 0xA8..=0xBD)
}

#[derive(Clone, Copy, PartialEq)]
enum Place {
    /// First of the four cells of a temp or, if `weak`, of an array whose elements share them.
    Cells { base: usize, weak: bool },
    Input(Option<u32>),
    Cb(u32, Option<u32>),
    Imm([u32; 4]),
    Srv(u32),
    Uav(u32),
    Sampler(u32),
    /// Outputs, null and constants inside the shader.
    Other,
}

struct Arg {
    place: Place,
    /// Written components of a destination.
    mask: u8,
    /// Component behind each position of a source.
    swz: [u8; 4],
    /// Negated, absolute or of low precision.
    modified: bool,
    /// Cells that compute an index of this operand.
    index: Vec<usize>,
}

impl Arg {
    /// Value of a constant at one position.
    fn imm(&self, pos: usize) -> Option<u32> {
        match self.place {
            Place::Imm(v) if !self.modified => Some(v[self.swz[pos] as usize]),
            _ => None,
        }
    }
}

fn comps(mask: u8) -> impl Iterator<Item = usize> {
    (0..4usize).filter(move |&c| (mask >> c) & 1 != 0)
}

fn decode_arg(o: &[u32], temps: usize, arrays: usize) -> Option<Arg> {
    let w = *o.first()?;
    let modified = w >> 31 != 0;
    let (mut pos, mut ext) = (1usize, modified);
    while ext {
        ext = *o.get(pos)? >> 31 != 0;
        pos += 1;
    }
    let (mask, swz) = match (w & 3, (w >> 2) & 3) {
        (0, _) => (0, [0; 4]),
        (1, _) => (1, [0; 4]),
        (2, 0) => (((w >> 4) & 15) as u8, [0, 1, 2, 3]),
        (2, 1) => (0, std::array::from_fn(|i| ((w >> (4 + 2 * i)) & 3) as u8)),
        (2, 2) => (0, [((w >> 4) & 3) as u8; 4]),
        _ => return None,
    };
    let (ty, dims) = ((w >> 12) & 0xFF, (w >> 20) & 3);
    if ty == 4 {
        let n = if w & 3 == 1 { 1 } else { 4 };
        let v = o.get(pos..pos + n)?;
        let place = Place::Imm(std::array::from_fn(|i| v[i % n]));
        return Some(Arg { place, mask, swz, modified, index: Vec::new() });
    }
    let mut index = Vec::new();
    let mut at: [Option<u32>; 3] = [None; 3];
    for (d, a) in at.iter_mut().enumerate().take(dims as usize) {
        let rep = (w >> (22 + 3 * d)) & 7;
        if !matches!(rep, 0 | 2 | 3) { return None; }
        if rep != 2 {
            *a = Some(*o.get(pos)?);
            pos += 1;
        }
        if rep != 0 {
            let (sub, next) = parse_operand(o, pos)?;
            let sub = decode_arg(sub, temps, arrays)?;
            let Place::Cells { base, .. } = sub.place else { return None };
            index.extend(sub.swz.iter().map(|&c| base + c as usize));
            index.extend(sub.index);
            *a = None;
            pos = next;
        }
    }
    let below = |v: Option<u32>, n: usize| v.filter(|&v| (v as usize) < n);
    let place = match (ty, dims) {
        (0, 1) => Place::Cells { base: 4 * below(at[0], temps)? as usize, weak: false },
        (3, 2) => Place::Cells { base: 4 * (temps + below(at[0], arrays)? as usize), weak: true },
        (1, 1) if at[0].is_none_or(|r| r < 32) => Place::Input(at[0]),
        (6, 1) => Place::Sampler(below(at[0], 16)?),
        (7, 1) => Place::Srv(below(at[0], 128)?),
        (8, 2) => Place::Cb(below(at[0], 16)?, at[1]),
        (30, 1) => Place::Uav(below(at[0], 64)?),
        // Outputs, 64-bit immediates, the immediate constant buffer, null
        (2, 1) | (5, _) | (9, 1) | (13, 0) => Place::Other,
        _ => return None,
    };
    Some(Arg { place, mask, swz, modified, index })
}

struct Ins {
    op: u32,
    tok: u32,
    dsts: usize,
    reads: Reads,
    args: Vec<Arg>,
}

impl Ins {
    /// ld_structured dst, element, offset, t65
    fn loads_ring(&self) -> bool {
        self.op == OP_LD_STRUCTURED && self.args.get(3).is_some_and(|a| a.place == Place::Srv(RING_SLOT))
    }

    /// ld dst, entry, t64
    fn loads_table(&self) -> bool {
        self.op == OP_LD && self.args.get(2).is_some_and(|a| a.place == Place::Srv(TABLE_SLOT))
    }

    fn has(&self, place: Place) -> bool {
        self.args.iter().any(|a| a.place == place)
    }
}

/// Where each instruction can go on, the end of the code included. The way of a condition that
/// holds comes first, a switch lists its cases and then the default.
fn flow(ins: &[Ins]) -> Option<Vec<Vec<usize>>> {
    struct Open {
        at: usize,
        op: u32,
        /// `else` or `default`
        other: Option<usize>,
        cases: Vec<usize>,
        breaks: Vec<usize>,
    }
    let n = ins.len();
    let mut next: Vec<Vec<usize>> = (0..n).map(|i| vec![i + 1]).collect();
    let mut open: Vec<Open> = Vec::new();
    for (i, x) in ins.iter().enumerate() {
        match x.op {
            OP_IF | OP_LOOP | OP_SWITCH => {
                open.push(Open { at: i, op: x.op, other: None, cases: Vec::new(), breaks: Vec::new() });
            }
            OP_ELSE | OP_DEFAULT => {
                let o = open.last_mut()?;
                if o.op != (if x.op == OP_ELSE { OP_IF } else { OP_SWITCH }) || o.other.is_some() { return None; }
                o.other = Some(i);
            }
            OP_CASE => {
                let o = open.last_mut()?;
                if o.op != OP_SWITCH || !matches!(x.args[0].place, Place::Imm(_)) { return None; }
                o.cases.push(i);
            }
            OP_ENDIF => {
                let o = open.pop()?;
                if o.op != OP_IF { return None; }
                next[o.at] = vec![o.at + 1, o.other.map_or(i, |e| e + 1)];
                if let Some(e) = o.other { next[e] = vec![i]; }
            }
            OP_BREAK | OP_BREAKC => open.iter_mut().rev().find(|o| o.op != OP_IF)?.breaks.push(i),
            OP_CONTINUE | OP_CONTINUEC => {
                let at = open.iter().rev().find(|o| o.op == OP_LOOP)?.at;
                next[i] = if x.op == OP_CONTINUE { vec![at] } else { vec![at, i + 1] };
            }
            OP_ENDLOOP | OP_ENDSWITCH => {
                let mut o = open.pop()?;
                if o.op != (if x.op == OP_ENDLOOP { OP_LOOP } else { OP_SWITCH }) { return None; }
                let out = if x.op == OP_ENDLOOP {
                    next[i] = vec![o.at];
                    i + 1
                } else {
                    o.cases.push(o.other.unwrap_or(i));
                    next[o.at] = o.cases;
                    i
                };
                for b in o.breaks {
                    next[b] = if ins[b].op == OP_BREAK { vec![out] } else { vec![out, b + 1] };
                }
            }
            OP_RET => next[i] = vec![n],
            OP_RETC | OP_DISCARD => next[i] = vec![n, i + 1],
            _ => {}
        }
    }
    open.is_empty().then_some(next)
}

/// For each block the first one that all ways from it lead through (its immediate
/// post-dominator). `None` if a block that `runs` can't reach the end.
fn meetings(succ: &[Vec<usize>], runs: &[bool]) -> Option<Vec<usize>> {
    let end = succ.len();
    let mut pred = vec![Vec::new(); end + 1];
    for (b, s) in succ.iter().enumerate().filter(|e| runs[e.0]) {
        for &t in s { pred[t].push(b); }
    }
    // Backwards from the end, a block after all that it leads to.
    let (mut num, mut order) = (vec![usize::MAX; end + 1], Vec::new());
    let mut seen = vec![false; end + 1];
    seen[end] = true;
    let mut stack = vec![(end, 0usize)];
    while let Some(top) = stack.last_mut() {
        let b = top.0;
        if let Some(&p) = pred[b].get(top.1) {
            top.1 += 1;
            if !seen[p] {
                seen[p] = true;
                stack.push((p, 0));
            }
        } else {
            num[b] = order.len();
            order.push(b);
            stack.pop();
        }
    }
    if (0..end).any(|b| runs[b] && !seen[b]) { return None; }
    let mut meet = vec![usize::MAX; end + 1];
    meet[end] = end;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().rev().skip(1) {
            let mut new = usize::MAX;
            for &s in succ[b].iter().filter(|&&s| meet[s] != usize::MAX) {
                if new == usize::MAX {
                    new = s;
                    continue;
                }
                let mut other = s;
                while new != other {
                    while num[new] < num[other] { new = meet[new]; }
                    while num[other] < num[new] { other = meet[other]; }
                }
            }
            if meet[b] != new {
                meet[b] = new;
                changed = true;
            }
        }
    }
    Some(meet)
}

/// A vertex shader as a graph of blocks. Block `succ.len()` is the end.
struct Code {
    ins: Vec<Ins>,
    next: Vec<Vec<usize>>,
    /// First instruction of each block, and the end of the code.
    start: Vec<usize>,
    /// Block that begins at an instruction.
    block: Vec<usize>,
    succ: Vec<Vec<usize>>,
    /// Blocks that can be reached.
    runs: Vec<bool>,
    meet: Vec<usize>,
    /// Blocks whose last instruction decides whether or how often a block runs.
    control: Vec<Vec<usize>>,
    cells: usize,
    /// Declared inputs with vertex data, and those with a vertex or instance number.
    inputs: u32,
    ids: u32,
    /// Whether t64 is a 1D texture and not a buffer. `None` if constants don't come in the usual way.
    table_1d: Option<bool>,
    /// Bytes per element of `NOTE_SLOT`, 0 if it isn't structured.
    note_stride: u32,
}

/// What a slice starts from.
enum Goal<'a> {
    /// All that the writes through any view use.
    Exports,
    /// The same without the note.
    Results,
    /// The same without the element numbers of loads from t65.
    Contents,
    /// Only the element numbers of these loads.
    Numbers(&'a [bool]),
}

impl Code {
    fn parse(blob: &[u8]) -> Option<Code> {
        let toks = program(blob)?;
        // Vertex shader of model 4 or 5
        if !matches!(*toks.first()?, 0x0001_0040 | 0x0001_0041 | 0x0001_0050) { return None; }

        let (mut temps, mut arrays) = (0usize, 0usize);
        let (mut inputs, mut ids) = (0u32, 0u32);
        let (mut table_1d, mut ring, mut odd) = (None, false, false);
        let mut note_stride = 0;
        let mut raw: Vec<&[u32]> = Vec::new();
        let mut idx = 2usize;
        while idx < toks.len() {
            let ins = instruction(&toks, idx)?;
            idx += ins.len();
            let tok = ins[0];
            let op = tok & 0x7FF;
            let slot = ins.get(2).copied();
            match op {
                // Comments, debug data, immediate constants and messages
                OP_CUSTOMDATA => if !matches!(tok >> 11, 0 | 1 | 3 | 4) { return None; },
                // dcl_resource, _raw, _structured
                0x58 | 0xA1 | 0xA2 => match slot? {
                    TABLE_SLOT => match (op, (tok >> 11) & 0x1F) {
                        (0x58, dim @ (1 | 2)) if table_1d.is_none() => table_1d = Some(dim == 2),
                        _ => odd = true,
                    },
                    RING_SLOT => if op == 0xA2 && ins.get(3) == Some(&16) { ring = true } else { odd = true },
                    _ => {}
                },
                0x5F => inputs |= 1u32.checked_shl(slot?)?, // dcl_input
                // dcl_input_sgv: vertex number, instance number
                0x60 => {
                    if !matches!(*ins.get(3)? & 0xFFFF, 6 | 8) { return None; }
                    ids |= 1u32.checked_shl(slot?)?;
                }
                OP_DCL_TEMPS => temps = temps.max(*ins.get(1)? as usize),
                0x69 => arrays = arrays.max((*ins.get(1)? as usize).checked_add(1)?), // dcl_indexableTemp
                0x9E if slot? == NOTE_SLOT => note_stride = *ins.get(3)?, // dcl_uav_structured
                // Constant buffers, samplers, index ranges, outputs, flags, UAVs
                0x59..=0x5B | 0x65..=0x67 | 0x6A | 0x9C..=0x9E => {}
                _ => raw.push(ins),
            }
        }
        if raw.is_empty() || raw.len() > 1 << 16 || temps > 4096 || arrays > 64 { return None; }

        let mut ins = Vec::with_capacity(raw.len());
        for r in raw {
            let op = r[0] & 0x7FF;
            let (dsts, reads, total) = op_shape(op)?;
            let ops = parse_operands(r)?;
            if ops.len() != total { return None; }
            let args = ops.iter().map(|o| decode_arg(o, temps, arrays)).collect::<Option<Vec<Arg>>>()?;
            let good = args[..dsts].iter().all(|a| match a.place {
                Place::Cells { .. } => a.mask != 0,
                p => p == Place::Other,
            });
            if !good { return None; }
            let x = Ins { op, tok: r[0], dsts, reads, args };
            let (mut at, mut more) = (1usize, r[0] >> 31 != 0);
            while more {
                let ext = *r.get(at)?;
                // An offset in the instruction would move the table entry.
                odd |= ext & 0x3F == 1 && x.loads_table();
                more = ext >> 31 != 0;
                at += 1;
            }
            ins.push(x);
        }

        let next = flow(&ins)?;
        let n = ins.len();
        let mut lead = vec![false; n + 1];
        (lead[0], lead[n]) = (true, true);
        for (i, t) in next.iter().enumerate().filter(|(i, t)| t[..] != [i + 1]) {
            lead[i + 1] = true;
            for &t in t { lead[t] = true; }
        }
        let start: Vec<usize> = (0..=n).filter(|&i| lead[i]).collect();
        let mut block = vec![0; n + 1];
        for (b, &s) in start.iter().enumerate() { block[s] = b; }
        let blocks = start.len() - 1;
        let succ: Vec<Vec<usize>> = (0..blocks).map(|b| {
            let mut s: Vec<usize> = next[start[b + 1] - 1].iter().map(|&t| block[t]).collect();
            s.sort_unstable();
            s.dedup();
            s
        }).collect();
        let mut runs = vec![false; blocks];
        let mut stack = vec![0usize];
        while let Some(b) = stack.pop() {
            if b < blocks && !std::mem::replace(&mut runs[b], true) { stack.extend(&succ[b]); }
        }
        let meet = meetings(&succ, &runs)?;
        let mut control = vec![Vec::new(); blocks];
        for b in (0..blocks).filter(|&b| runs[b] && succ[b].len() > 1) {
            for &s in &succ[b] {
                let mut at = s;
                while at != meet[b] {
                    let c: &mut Vec<usize> = control.get_mut(at)?;
                    if c.last() != Some(&b) { c.push(b); }
                    at = meet[at];
                }
            }
        }
        Some(Code {
            ins, next, start, block, succ, runs, meet, control,
            cells: 4 * (temps + arrays),
            inputs,
            ids: ids & !inputs,
            table_1d: table_1d.filter(|_| ring && !odd),
            note_stride,
        })
    }

    /// True if the code only stores through the export views, and uses another view at most for a
    /// note about the first vertex that comes to some place: its first dword is exchanged if it is 0,
    /// and only the vertex that found 0 stores the rest. No run sets that dword back to 0, and all
    /// exchanges use the same one.
    ///
    /// So what an exchange finds is all that can differ between two runs with the same inputs. If
    /// the first run comes to one, the dword is set from then on, and each later run finds the same.
    /// Else no later run comes to one either, since only what it finds could lead there. Both ways
    /// the second run and all later ones do the same.
    fn notes_once(&self) -> bool {
        let mut bodies: Vec<std::ops::Range<usize>> = Vec::new();
        for (i, x) in self.ins.iter().enumerate() {
            for a in &x.args {
                let Place::Uav(slot) = a.place else { continue };
                let good = match x.op {
                    0xA4 | 0xA6 | OP_STORE_STRUCTURED if EXPORT_SLOTS.contains(&slot) => true,
                    OP_CMP_EXCH if slot == NOTE_SLOT => {
                        let body = self.first_only(i);
                        let found = body.is_some();
                        bodies.extend(body);
                        found
                    }
                    // Past the dword that is exchanged, and not into the next element
                    OP_STORE_STRUCTURED if slot == NOTE_SLOT => {
                        let len = 4 * (8 - a.mask.leading_zeros());
                        let end = x.args[2].imm(0).filter(|&at| at >= 4).and_then(|at| at.checked_add(len));
                        x.args[1].imm(0).is_some() && end.is_some_and(|e| e <= self.note_stride)
                            && bodies.iter().any(|b| b.contains(&i))
                    }
                    _ => false,
                };
                if !good { return false; }
            }
        }
        true
    }

    /// The instructions that run only if the exchange at `i` found 0, which it replaced.
    fn first_only(&self, i: usize) -> Option<std::ops::Range<usize>> {
        let [dst, _, address, compare, value] = &self.ins[i].args[..] else { return None };
        if (address.imm(0)?, address.imm(1)?, compare.imm(0)?) != (0, 0, 0) || value.imm(0)? == 0 { return None; }
        let next = self.ins.get(i + 1)?;
        let found = next.args.first()?;
        let same = matches!(dst.place, Place::Cells { weak: false, .. }) && found.place == dst.place
            && dst.mask == 1 << found.swz[0] && !found.modified;
        // Bit 18: the body runs if the value is not 0.
        if next.op != OP_IF || next.tok >> 18 & 1 != 0 || !same { return None; }
        Some(i + 2..self.next[i + 1][1])
    }

    /// Instructions that decide what the goal uses. `read` gets every operand on the way.
    ///
    /// Goes backwards over the blocks with the cells that still matter: a write ends the interest in
    /// a cell, so that a temp used again for something else doesn't join two chains.
    fn slice(&self, goal: Goal, mut read: impl FnMut(Place)) -> Vec<bool> {
        let blocks = self.succ.len();
        let words = self.cells.div_ceil(64);
        let mut live = vec![0u64; (blocks + 1) * words];
        let mut now = vec![0u64; words];
        // Blocks whose last instruction is a condition that matters.
        let mut decides = vec![false; blocks];
        let mut hit = vec![false; self.ins.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..blocks).rev().filter(|&b| self.runs[b]) {
                now.fill(0);
                for &s in &self.succ[b] {
                    for (n, l) in now.iter_mut().zip(&live[s * words..]) { *n |= l; }
                }
                let last = self.start[b + 1] - 1;
                for i in (self.start[b]..=last).rev() {
                    let ins = &self.ins[i];
                    let ring = ins.loads_ring();
                    let whole = (i == last && decides[b]) || match goal {
                        Goal::Exports | Goal::Contents => is_export(ins.op),
                        Goal::Results => EXPORT_SLOTS.iter().any(|&s| ins.has(Place::Uav(s))),
                        Goal::Numbers(loads) => ring && loads[i],
                    };
                    let mut used = 0u8;
                    for d in &ins.args[..ins.dsts] {
                        let Place::Cells { base, .. } = d.place else { continue };
                        for c in comps(d.mask) {
                            let at = base + c;
                            used |= ((now[at / 64] >> (at % 64) & 1) as u8) << c;
                        }
                    }
                    if used == 0 && !whole { continue; }
                    for d in &ins.args[..ins.dsts] {
                        let Place::Cells { base, weak: false } = d.place else { continue };
                        for c in comps(d.mask) {
                            now[(base + c) / 64] &= !(1 << ((base + c) % 64));
                        }
                    }
                    if !hit[i] {
                        hit[i] = true;
                        changed = true;
                        for &c in &self.control[b] { decides[c] = true; }
                    }
                    let positions = match ins.reads {
                        Reads::Same => used,
                        Reads::First(n) => (1u8 << n) - 1,
                    };
                    for (k, a) in ins.args.iter().enumerate() {
                        if ring && matches!(goal, Goal::Contents) && matches!(k, 1 | 2) { continue; }
                        for &at in &a.index { now[at / 64] |= 1 << (at % 64); }
                        if k < ins.dsts { continue; }
                        read(a.place);
                        let Place::Cells { base, .. } = a.place else { continue };
                        for p in comps(positions) {
                            let at = base + a.swz[p] as usize;
                            now[at / 64] |= 1 << (at % 64);
                        }
                    }
                }
                let kept = &mut live[b * words..(b + 1) * words];
                if *kept != now[..] {
                    kept.copy_from_slice(&now);
                    changed = true;
                }
            }
        }
        hit
    }
}

/// What is known about a cell while register numbers are looked for.
#[derive(Clone, Copy, PartialEq)]
enum Val {
    Is(u32),
    /// Block number in this entry of the table.
    Block(u8),
    /// Element of t65 that holds this register, and one of the four of this table entry.
    Reg(u8),
    Group(u8),
    /// Unknown, but not made from the table.
    Any,
    /// Unknown and perhaps made from the table, whose block numbers change with every draw.
    Table,
}

impl Val {
    fn tabled(self) -> bool {
        !matches!(self, Val::Is(_) | Val::Any)
    }

    fn join(self, other: Val) -> Val {
        if self == other { self } else if self.tabled() || other.tabled() { Val::Table } else { Val::Any }
    }
}

fn value(a: &Arg, pos: usize, state: &[Val], row: Rows) -> Val {
    let at = a.swz[pos] as usize;
    let v = match a.place {
        Place::Cells { base, .. } => state[base + at],
        Place::Imm(v) => Val::Is(v[at]),
        Place::Cb(slot, Some(r)) => row(slot, r).map_or(Val::Any, |v| Val::Is(v[at])),
        _ => Val::Any,
    };
    if a.index.iter().any(|&c| state[c].tabled()) { return Val::Table; }
    match v {
        v if !a.modified => v,
        v if v.tabled() => Val::Table,
        _ => Val::Any,
    }
}

/// Result of an instruction without memory access at one component.
fn eval(ins: &Ins, pos: usize, state: &[Val], row: Rows) -> Val {
    use Val::*;
    let src = &ins.args[ins.dsts..];
    let get = |a: &Arg, p: usize| value(a, p, state, row);
    let truth = |t: bool| Some(Is(if t { !0 } else { 0 }));
    let saturates = ins.tok >> 13 & 1 != 0;
    let exact = if ins.reads != Reads::Same || ins.dsts != 1 || saturates { None } else {
        let v: [Val; 4] = std::array::from_fn(|k| src.get(k).map_or(Any, |a| get(a, pos)));
        match (ins.op, v) {
            (OP_MOV, [a, ..]) => Some(a),
            (0x37, [Is(c), a, b, _]) => Some(if c != 0 { a } else { b }), // movc
            (0x37, [Any, a, b, _]) if a == b => Some(a),
            (OP_BFI, [Is(w), Is(o), Is(a), Is(b)]) => {
                let mask = ((1u32 << (w & 31)) - 1) << (o & 31);
                Some(Is((a << (o & 31)) & mask | b & !mask))
            }
            // The block number times four, and the low bits of the register number.
            (OP_BFI, [Is(w), Is(o), Block(e), low]) if w & 31 == 30 && o & 31 == 2 => match low {
                Is(k) => Some(Reg(e * 4 + (k & 3) as u8)),
                Any => Some(Group(e)),
                _ => None,
            },
            (OP_ISHL, [Block(e), Is(s), ..]) if s & 31 == 2 => Some(Reg(e * 4)),
            (OP_IADD | OP_OR, [Reg(n), Is(k), ..] | [Is(k), Reg(n), ..]) if n & 3 == 0 && k < 4 => {
                Some(Reg(n + k as u8))
            }
            (OP_IMAD | 0x52, [Block(e), Is(4), Is(k), _] | [Is(4), Block(e), Is(k), _]) if k < 4 => {
                Some(Reg(e * 4 + k as u8))
            }
            (OP_IADD, [Is(a), Is(b), ..]) => Some(Is(a.wrapping_add(b))),
            (OP_IMAD | 0x52, [Is(a), Is(b), Is(c), _]) => Some(Is(a.wrapping_mul(b).wrapping_add(c))),
            (OP_AND, [Is(a), Is(b), ..]) => Some(Is(a & b)),
            (OP_OR, [Is(a), Is(b), ..]) => Some(Is(a | b)),
            (OP_NOT, [Is(a), ..]) => Some(Is(!a)),
            (OP_ISHL, [Is(a), Is(s), ..]) => Some(Is(a << (s & 31))),
            (0x2A, [Is(a), Is(s), ..]) => Some(Is((a as i32 >> (s & 31)) as u32)), // ishr
            (0x55, [Is(a), Is(s), ..]) => Some(Is(a >> (s & 31))), // ushr
            // ubfe, ibfe
            (0x8A | 0x8B, [Is(w), Is(o), Is(a), _]) => {
                let (w, o) = (w & 31, o & 31);
                let (up, down) = if w + o < 32 { (32 - w - o, 32 - w) } else { (0, o) };
                Some(Is(match (w, ins.op) {
                    (0, _) => 0,
                    (_, 0x8A) => (a << up) >> down,
                    _ => ((a << up) as i32 >> down) as u32,
                }))
            }
            (OP_IEQ, [Is(a), Is(b), ..]) => truth(a == b),
            (OP_INE, [Is(a), Is(b), ..]) => truth(a != b),
            (0x21, [Is(a), Is(b), ..]) => truth(a as i32 >= b as i32), // ige
            (0x22, [Is(a), Is(b), ..]) => truth((a as i32) < b as i32), // ilt
            (OP_ULT, [Is(a), Is(b), ..]) => truth(a < b),
            (0x50, [Is(a), Is(b), ..]) => truth(a >= b), // uge
            _ => None,
        }
    };
    exact.unwrap_or_else(|| {
        let tabled = src.iter().any(|a| match ins.reads {
            Reads::Same => get(a, pos).tabled(),
            Reads::First(n) => (0..n as usize).any(|p| get(a, p).tabled()),
        });
        if tabled { Table } else { Any }
    })
}

/// The part of a shader that computes numbers of guest constant registers.
struct Numbers {
    code: Code,
    /// Instructions of that part.
    need: Vec<bool>,
}

impl Numbers {
    /// Runs the code on the constant buffers as long as every condition is known. From there on all
    /// ways are followed at once, and a cell keeps a value only if all of them agree on it.
    fn registers(&self, row: Rows) -> Option<[u128; 2]> {
        let code = &self.code;
        let blocks = code.succ.len();
        let mut regs = [0u128; 2];
        let mut state = vec![Val::Any; code.cells];
        let (mut b, mut steps) = (0usize, 0u32);
        loop {
            if b == blocks { return Some(regs); }
            steps += 1;
            if steps > 1 << 16 { return None; }
            for i in self.needed(b) { self.step(i, &mut state, row, Some(&mut regs))?; }
            b = if code.succ[b].len() < 2 {
                code.succ[b][0]
            } else if !self.need[code.start[b + 1] - 1] {
                // Nothing before the ways meet again matters.
                code.meet[b]
            } else {
                match self.choose(b, &state, row)? {
                    Some(next) => next,
                    None => break,
                }
            };
        }

        let mut at: Vec<Option<Vec<Val>>> = vec![None; blocks];
        let mut todo = Vec::new();
        loop {
            for &s in code.succ[b].iter().filter(|&&s| s < blocks) {
                let mut changed = false;
                if let Some(old) = &mut at[s] {
                    for (o, n) in old.iter_mut().zip(&state) {
                        let v = o.join(*n);
                        changed |= v != *o;
                        *o = v;
                    }
                } else {
                    at[s] = Some(state.clone());
                    changed = true;
                }
                if changed && !todo.contains(&s) { todo.push(s); }
            }
            let Some(next) = todo.pop() else { break };
            b = next;
            state.clone_from(at[b].as_ref()?);
            for i in self.needed(b) { self.step(i, &mut state, row, None)?; }
        }
        for (b, state) in at.into_iter().enumerate() {
            let Some(mut state) = state else { continue };
            for i in self.needed(b) { self.step(i, &mut state, row, Some(&mut regs))?; }
            if code.succ[b].len() > 1 && self.need[code.start[b + 1] - 1] { self.choose(b, &state, row)?; }
        }
        Some(regs)
    }

    fn needed(&self, b: usize) -> impl Iterator<Item = usize> + '_ {
        (self.code.start[b]..self.code.start[b + 1]).filter(move |&i| self.need[i])
    }

    /// Block after `b` if its condition is known. `None` if it depends on the table.
    fn choose(&self, b: usize, state: &[Val], row: Rows) -> Option<Option<usize>> {
        let i = self.code.start[b + 1] - 1;
        let (ins, next) = (&self.code.ins[i], &self.code.next[i]);
        let to = match value(&ins.args[0], 0, state, row) {
            Val::Is(x) if ins.op == OP_SWITCH => {
                let hit = next.iter().find(|&&t| self.code.ins.get(t).is_some_and(|c| {
                    c.op == OP_CASE && matches!(c.args[0].place, Place::Imm(v) if v[0] == x)
                }));
                *hit.or(next.last())?
            }
            Val::Is(x) => next[usize::from((x != 0) != (ins.tok >> 18 & 1 != 0))],
            Val::Any => return Some(None),
            _ => return None,
        };
        Some(Some(self.code.block[to]))
    }

    /// Runs one instruction. `None` if `regs` misses a register that it loads.
    fn step(&self, i: usize, state: &mut [Val], row: Rows, regs: Option<&mut [u128; 2]>) -> Option<()> {
        let ins = &self.code.ins[i];
        let (ring, table) = (ins.loads_ring(), ins.loads_table());
        if let Some(regs) = regs.filter(|_| ring) {
            let last = comps(ins.args[0].mask).map(|c| ins.args[3].swz[c]).max()?;
            // A load past the 16 bytes of the register would read another one.
            match value(&ins.args[2], 0, state, row) {
                Val::Is(at) if at % 4 == 0 && at <= 12 - 4 * last as u32 => {}
                _ => return None,
            }
            let (first, bits) = match value(&ins.args[1], 0, state, row) {
                Val::Reg(n) => (n, 1u128),
                Val::Group(e) => (e * 4, 15),
                _ => return None,
            };
            regs[first as usize / 128] |= bits << (first % 128);
        }
        let mut out = [(0usize, false, Val::Any); 8];
        let mut n = 0;
        for d in &ins.args[..ins.dsts] {
            let Place::Cells { base, weak } = d.place else { continue };
            for c in comps(d.mask) {
                let v = match (ring, table) {
                    (true, _) => Val::Any,
                    (_, true) => self.entry(ins, c, state, row),
                    _ => eval(ins, c, state, row),
                };
                out[n] = (base + c, weak, v);
                n += 1;
            }
        }
        for &(at, weak, v) in &out[..n] {
            state[at] = if weak { state[at].join(v) } else { v };
        }
        Some(())
    }

    /// Component `c` of a load from the table. Its entries have one component.
    fn entry(&self, ins: &Ins, c: usize, state: &[Val], row: Rows) -> Val {
        let mip = self.code.table_1d == Some(true) && value(&ins.args[1], 3, state, row) != Val::Is(0);
        match value(&ins.args[1], 0, state, row) {
            Val::Is(e) if e < 64 && !mip && ins.args[2].swz[c] == 0 => Val::Block(e as u8),
            _ => Val::Table,
        }
    }
}

/// The code of a shader with its version and length in front.
fn program(blob: &[u8]) -> Option<Vec<u32>> {
    if blob.get(..4)? != b"DXBC" { return None; }
    let chunks = rd32(blob, 28)? as usize;
    if chunks > 64 { return None; }
    let mut found = None;
    for i in 0..chunks {
        let at = rd32(blob, 32 + i * 4)? as usize;
        let tag = blob.get(at..at + 4)?;
        if tag != b"SHDR" && tag != b"SHEX" { continue; }
        let size = rd32(blob, at + 4)? as usize;
        if found.replace(blob.get(at + 8..at + 8 + size)?).is_some() { return None; }
    }
    let pay = found?;
    let dwords = rd32(pay, 4)? as usize;
    if dwords > pay.len() / 4 { return None; }
    (0..dwords).map(|t| rd32(pay, t * 4)).collect()
}

/// The instruction or declaration at `at`.
fn instruction(toks: &[u32], at: usize) -> Option<&[u32]> {
    let tok = *toks.get(at)?;
    let len = if tok & 0x7FF == OP_CUSTOMDATA { *toks.get(at + 1)? } else { (tok >> 24) & 0x7F };
    toks.get(at..at + len as usize).filter(|i| !i.is_empty())
}

/// A bit for each view (u#) that a shader declares. `None` if the code can't be read.
pub(super) fn declared_views(blob: &[u8]) -> Option<u64> {
    let toks = program(blob)?;
    let (mut at, mut views) = (2, 0u64);
    while at < toks.len() {
        let ins = instruction(&toks, at)?;
        at += ins.len();
        // dcl_uav_typed, _raw, _structured
        if matches!(ins[0] & 0x7FF, 0x9C..=0x9E) { views |= 1u64.checked_shl(*ins.get(2)?)?; }
    }
    Some(views)
}

/// Follows everything that a vertex shader writes through its views back to the inputs that can
/// change a written value, its address, or whether it is written. `None` if the code isn't
/// understood, or if it uses a view for more than exports and a note (see `Code::notes_once`).
pub(super) fn export_inputs(blob: &[u8]) -> Option<ExportInputs> {
    let mut code = Code::parse(blob)?;
    let taken = |code: &Code, hit: &[bool], f: &dyn Fn(&Ins) -> bool| {
        code.ins.iter().zip(hit).any(|(x, &h)| h && f(x))
    };
    if !code.notes_once() { return None; }
    let results = code.slice(Goal::Results, |_| ());
    let noted = taken(&code, &results, &|x| x.op == OP_CMP_EXCH);

    let mut out = ExportInputs { noted, ..Default::default() };
    let mut inputs = 0u32;
    let hit = code.slice(Goal::Exports, |p| match p {
        Place::Input(r) => inputs |= r.map_or(code.inputs | code.ids, |r| 1 << r),
        Place::Cb(slot, row) => {
            out.cbs |= 1 << slot;
            match row {
                Some(r) if r < 128 => out.cb_rows[slot as usize] |= 1 << r,
                _ => out.cb_rest |= 1 << slot,
            }
        }
        Place::Srv(slot) if !matches!(slot, TABLE_SLOT | RING_SLOT) => out.srvs |= 1 << slot,
        Place::Sampler(_) => out.unknown = true,
        _ => {}
    });
    out.unknown |= inputs & !code.ids != 0;

    let (table, ring) = (Place::Srv(TABLE_SLOT), Place::Srv(RING_SLOT));
    if !taken(&code, &hit, &|x| x.has(table) || x.has(ring)) { return Some(out); }
    // The block numbers may only be used to find registers: they differ from draw to draw.
    let contents = code.slice(Goal::Contents, |_| ());
    let usual = code.table_1d.is_some()
        && !taken(&code, &hit, &|x| x.has(table) && !x.loads_table() || x.has(ring) && !x.loads_ring())
        && !taken(&code, &contents, &|x| x.has(table));
    if !usual {
        out.unknown = true;
        return Some(out);
    }

    let loads: Vec<bool> = code.ins.iter().zip(&hit).map(|(x, &h)| h && x.loads_ring()).collect();
    let need = code.slice(Goal::Numbers(&loads), |_| ());
    for (x, _) in code.ins.iter_mut().zip(&need).filter(|(x, &n)| !n && x.op != OP_CASE) { x.args = Vec::new(); }
    let numbers = Numbers { code, need };
    match numbers.registers(&|_, _| None) {
        Some(regs) => out.regs = regs,
        None => out.numbers = Some(Box::new(numbers)),
    }
    Some(out)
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
            } else if op == 0x82 {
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

    fn ins(op: u32, ops: &[&[u32]]) -> Vec<u32> {
        let mut v = Vec::new();
        emit(&mut v, op, ops);
        v
    }

    /// `if_nz`, `breakc_nz`, `retc_nz`
    fn nz(op: u32, src: &[u32]) -> Vec<u32> {
        let mut v = ins(op, &[src]);
        v[0] |= 1 << 18;
        v
    }

    const fn imm(v: u32) -> [u32; 2] { [0x4001, v] }
    /// v# by component, o0 as a whole, component of a constant buffer.
    const fn input(reg: u32, lane: u32) -> [u32; 2] { [0x0010_100A | lane << 4, reg] }
    const OUTPUT: [u32; 2] = [0x0010_20F2, 0];
    const fn cb(slot: u32, row: u32, lane: u32) -> [u32; 3] { [0x0020_800A | lane << 4, slot, row] }
    const T64: [u32; 2] = [0x0010_7E46, 64];
    const T65: [u32; 2] = [0x0010_7E46, 65];

    fn mov(dst: &[u32], src: &[u32]) -> Vec<u32> { ins(OP_MOV, &[dst, src]) }
    fn store(address: &[u32], value: &[u32]) -> Vec<u32> { ins(0xA4, &[&[0x0011_E0F2, 60], address, value]) }

    /// Loads the guest register `c` into all of the temp `to`, over r7.x.
    fn load(c: u32, to: u32) -> Vec<u32> {
        [
            ins(OP_LD, &[&temp_dst(7, 1), &[0x4002, c / 4, 0, 0, 0], &T64]),
            ins(OP_BFI, &[&temp_dst(7, 1), &imm(30), &imm(2), &temp_src_sel(7, 0), &imm(c % 4)]),
            ins(OP_LD_STRUCTURED, &[&temp_dst(to, 15), &temp_src_sel(7, 0), &imm(0), &T65]),
        ].concat()
    }

    /// Vertex data in v0, the vertex number in v1.x, temps r0 to r7.
    fn export_vs(body: &[Vec<u32>]) -> Vec<u8> {
        let mut w = vec![
            0x0001_0050, 0,
            0x0400_1058, 0x0010_7000, 64, 0x4444, // dcl_resource_texture1d t64
            0x0400_00A2, 0x0010_7000, 65, 16,     // dcl_resource_structured t65, 16
            0x0400_089C, 0x0011_E000, 60, 0x4444, // dcl_uav_typed_buffer u60
            0x0400_009E, 0x0011_E000, 61, 16,     // dcl_uav_structured u61, 16
            0x0300_005F, 0x0010_10F2, 0,          // dcl_input v0.xyzw
            0x0400_0060, 0x0010_1012, 1, 6,       // dcl_input_sgv v1.x, vertex_id
            0x0200_0068, 8,                       // dcl_temps 8
        ];
        w.extend(body.concat());
        w.extend(ins(OP_RET, &[]));
        w[1] = w.len() as u32;
        build_dxbc(&[(b"SHEX", &words_to_bytes(&w))])
    }

    fn regs(list: &[u32]) -> [u128; 2] {
        let mut out = [0; 2];
        for &c in list { out[c as usize / 128] |= 1u128 << (c % 128); }
        out
    }

    /// Registers of a shader that names them all in its code.
    fn export_regs(body: &[Vec<u32>]) -> [u128; 2] {
        let e = export_inputs(&export_vs(body)).expect("must be followed");
        assert!(!e.unknown && e.numbers.is_none());
        e.regs
    }

    #[test]
    fn export_slice_leaves_out_what_only_the_position_uses() {
        let r0 = temp_src_vec(0, 0xE4);
        let body = |value: &[u32]| vec![
            load(200, 0),
            ins(0x00, &[&temp_dst(0, 15), &r0, &input(0, 0)]), // add
            ins(OP_MUL, &[&temp_dst(0, 15), &r0, &cb(1, 5, 0)]),
            mov(&OUTPUT, &r0),
            load(9, 1),
            ins(OP_IADD, &[&temp_dst(2, 1), &input(1, 0), &cb(1, 42, 0)]),
            store(&temp_src_sel(2, 0), value),
        ];
        let e = export_inputs(&export_vs(&body(&temp_src_sel(1, 0)))).unwrap();
        assert_eq!((e.regs, e.unknown, e.srvs), (regs(&[9]), false, 0));
        assert_eq!((e.cbs, e.cb_rows[1], e.cb_rest), (1 << 1, 1 << 42, 0));
        // The position itself, which has vertex data in it
        let e = export_inputs(&export_vs(&body(&r0))).unwrap();
        assert_eq!((e.regs, e.unknown), (regs(&[200]), true));
        assert_eq!(e.cb_rows[1], 1 << 42 | 1 << 5);
        // A constant that both use
        assert_eq!(export_regs(&[load(5, 0), mov(&OUTPUT, &r0), store(&imm(0), &r0)]), regs(&[5]));
    }

    #[test]
    fn export_slice_keeps_conditions() {
        let c = temp_src_sel(0, 0);
        let write = || store(&imm(0), &imm(1));
        assert_eq!(export_regs(&[load(3, 0), nz(OP_IF, &c), write(), ins(OP_ENDIF, &[])]), regs(&[3]));
        assert_eq!(export_regs(&[load(3, 0), nz(OP_IF, &c), ins(OP_ELSE, &[]), write(), ins(OP_ENDIF, &[])]), regs(&[3]));
        // An early end
        assert_eq!(export_regs(&[load(3, 0), nz(OP_RETC, &c), write()]), regs(&[3]));
        assert_eq!(
            export_regs(&[load(3, 0), nz(OP_IF, &c), ins(OP_RET, &[]), ins(OP_ENDIF, &[]), write()]),
            regs(&[3])
        );
        let switch = |inside: bool| {
            let (a, b) = if inside { (write(), Vec::new()) } else { (mov(&OUTPUT, &imm(0)), write()) };
            export_regs(&[
                load(3, 0), ins(OP_SWITCH, &[&c]),
                ins(OP_CASE, &[&imm(1)]), a, ins(OP_BREAK, &[]),
                ins(OP_DEFAULT, &[]), ins(OP_BREAK, &[]),
                ins(OP_ENDSWITCH, &[]), b,
            ])
        };
        assert_eq!(switch(true), regs(&[3]));
        // Conditions without an export
        assert_eq!(switch(false), regs(&[]));
        assert_eq!(
            export_regs(&[load(3, 0), nz(OP_IF, &c), mov(&OUTPUT, &imm(0)), ins(OP_ENDIF, &[]), write()]),
            regs(&[])
        );
    }

    #[test]
    fn export_slice_doesnt_join_a_temp_used_twice() {
        let r0 = temp_src_vec(0, 0xE4);
        assert_eq!(
            export_regs(&[load(7, 0), mov(&OUTPUT, &r0), load(8, 0), store(&imm(0), &r0)]),
            regs(&[8])
        );
        // By component
        let mix = |lane| export_regs(&[
            load(7, 0), load(8, 1), mov(&temp_dst(0, 2), &temp_src_sel(1, 1)),
            mov(&OUTPUT, &r0), store(&imm(0), &temp_src_sel(0, lane)),
        ]);
        assert_eq!((mix(0), mix(1)), (regs(&[7]), regs(&[8])));
        // A write on one way only keeps the old value and brings in the condition.
        assert_eq!(
            export_regs(&[
                load(7, 0), load(8, 1), load(9, 2), nz(OP_IF, &temp_src_sel(1, 0)),
                mov(&temp_dst(0, 1), &temp_src_sel(2, 0)), ins(OP_ENDIF, &[]), store(&imm(0), &temp_src_sel(0, 0)),
            ]),
            regs(&[7, 8, 9])
        );
    }

    #[test]
    fn export_slice_follows_loops() {
        let all = |r: u32| temp_src_vec(r, 0xE4);
        let head = |count: &[u32]| [
            ins(OP_LOOP, &[]),
            ins(0x21, &[&temp_dst(5, 1), &temp_src_sel(2, 0), count]), // ige
            nz(OP_BREAKC, &temp_src_sel(5, 0)),
            ins(OP_IADD, &[&temp_dst(2, 1), &temp_src_sel(2, 0), &imm(1)]),
        ].concat();
        // r0 and r6 grow in the loop, r6 is the position.
        assert_eq!(
            export_regs(&[
                load(4, 1), load(20, 3), load(21, 4),
                mov(&temp_dst(2, 1), &imm(0)), mov(&temp_dst(0, 15), &imm(0)), mov(&temp_dst(6, 15), &imm(0)),
                head(&temp_src_sel(1, 0)),
                ins(0x00, &[&temp_dst(0, 15), &all(0), &all(4)]),
                ins(0x00, &[&temp_dst(6, 15), &all(6), &all(3)]),
                ins(OP_ENDLOOP, &[]), store(&imm(0), &all(0)), mov(&OUTPUT, &all(6)),
            ]),
            regs(&[4, 21])
        );
        // c20 needs two rounds to get to r0.
        assert_eq!(
            export_regs(&[
                load(4, 1), load(20, 3), load(21, 4),
                mov(&temp_dst(2, 1), &imm(0)), mov(&temp_dst(0, 15), &imm(0)),
                head(&temp_src_sel(1, 0)),
                mov(&temp_dst(0, 15), &all(4)), mov(&temp_dst(4, 15), &all(3)),
                ins(OP_ENDLOOP, &[]), store(&imm(0), &all(0)),
            ]),
            regs(&[4, 20, 21])
        );
    }

    #[test]
    fn export_slice_finds_computed_register_numbers() {
        // for (n = cb2[0].x & 255, c = cb2[0].x >> 8 & 255; n != 0; n--, c++) sum += c[c];
        let e = export_inputs(&export_vs(&[
            load(200, 0), mov(&OUTPUT, &temp_src_vec(0, 0xE4)),
            ins(OP_AND, &[&temp_dst(1, 1), &cb(2, 0, 0), &imm(255)]),
            ins(0x8A, &[&temp_dst(1, 2), &imm(8), &imm(8), &cb(2, 0, 0)]), // ubfe
            mov(&temp_dst(4, 15), &imm(0)), mov(&temp_dst(6, 15), &imm(0)), mov(&temp_dst(2, 1), &imm(0)),
            ins(OP_LOOP, &[]),
            ins(OP_IEQ, &[&temp_dst(5, 1), &temp_src_sel(2, 0), &temp_src_sel(1, 0)]),
            nz(OP_BREAKC, &temp_src_sel(5, 0)),
            ins(0x55, &[&temp_dst(4, 1), &temp_src_sel(1, 1), &imm(2)]), // ushr
            ins(OP_LD, &[&temp_dst(4, 1), &temp_src_vec(4, 0xE4), &T64]),
            ins(OP_BFI, &[&temp_dst(4, 1), &imm(30), &imm(2), &temp_src_sel(4, 0), &temp_src_sel(1, 1)]),
            ins(OP_LD_STRUCTURED, &[&temp_dst(3, 15), &temp_src_sel(4, 0), &imm(0), &T65]),
            ins(0x00, &[&temp_dst(6, 15), &temp_src_vec(6, 0xE4), &temp_src_vec(3, 0xE4)]),
            ins(OP_IADD, &[&temp_dst(1, 2), &temp_src_sel(1, 1), &imm(1)]),
            ins(OP_IADD, &[&temp_dst(2, 1), &temp_src_sel(2, 0), &imm(1)]),
            ins(OP_ENDLOOP, &[]),
            load(9, 0),
            ins(0x00, &[&temp_dst(6, 15), &temp_src_vec(6, 0xE4), &temp_src_vec(0, 0xE4)]),
            store(&imm(0), &temp_src_vec(6, 0xE4)),
        ])).unwrap();
        assert_eq!((e.cbs, e.cb_rows[2]), (1 << 2, 1));
        let with = |x: u32| e.registers(&move |slot, row| ((slot, row) == (2, 0)).then_some([x, 0, 0, 0]));
        assert_eq!(with(20 << 8 | 3), Some(regs(&[9, 20, 21, 22])));
        assert_eq!(with(127 << 8 | 2), Some(regs(&[9, 127, 128])));
        assert_eq!(with(20 << 8), Some(regs(&[9])));
        // Past the table
        assert_eq!(with(254 << 8 | 4), None);
        assert_eq!(e.registers(&|_, _| None), None);
    }

    #[test]
    fn export_slice_gives_up_on_other_uses_of_the_table() {
        let entry = || ins(OP_LD, &[&temp_dst(7, 1), &[0x4002, 2, 0, 0, 0], &T64]);
        let number = |low: &[u32]| [
            entry(),
            ins(OP_BFI, &[&temp_dst(7, 1), &imm(30), &imm(2), &temp_src_sel(7, 0), low]),
            ins(OP_LD_STRUCTURED, &[&temp_dst(0, 15), &temp_src_sel(7, 0), &imm(0), &T65]),
            store(&imm(0), &temp_src_sel(0, 0)),
        ].concat();
        // One of four registers
        assert_eq!(export_regs(&[number(&input(1, 0))]), regs(&[8, 9, 10, 11]));
        let lost = |body: &[Vec<u32>]| {
            let e = export_inputs(&export_vs(body)).unwrap();
            assert!(e.unknown || e.registers(&|_, _| Some([0; 4])).is_none());
        };
        // The block number itself is exported, or picks the register.
        lost(&[entry(), store(&imm(0), &temp_src_sel(7, 0))]);
        lost(&[number(&temp_src_sel(7, 0))]);
        // An element that isn't made from the table, and a table entry that isn't known
        lost(&[
            ins(OP_LD_STRUCTURED, &[&temp_dst(0, 15), &input(1, 0), &imm(0), &T65]),
            store(&imm(0), &temp_src_sel(0, 0)),
        ]);
        lost(&[
            mov(&temp_dst(7, 14), &imm(0)), mov(&temp_dst(7, 1), &input(1, 0)),
            ins(OP_LD, &[&temp_dst(7, 1), &temp_src_vec(7, 0xE4), &T64]),
            ins(OP_ISHL, &[&temp_dst(7, 1), &temp_src_sel(7, 0), &imm(2)]),
            ins(OP_LD_STRUCTURED, &[&temp_dst(0, 15), &temp_src_sel(7, 0), &imm(0), &T65]),
            store(&imm(0), &temp_src_sel(0, 0)),
        ]);
    }

    const NOTE: [u32; 2] = [0x0011_E000, 61];

    /// imm_atomic_cmp_exch r0.x, u61, l(0, 0, 0, 0), l(`compare`), l(`value`)
    fn exchange(compare: u32, value: u32) -> Vec<u32> {
        ins(OP_CMP_EXCH, &[&temp_dst(0, 1), &NOTE, &[0x4002, 0, 0, 0, 0], &imm(compare), &imm(value)])
    }

    /// store_structured u61.xy, l(0), l(`at`), c1[2]
    fn details(at: u32) -> Vec<u32> {
        ins(OP_STORE_STRUCTURED, &[&[0x0011_E032, 61], &imm(0), &imm(at), &[0x0020_8E46, 1, 2]])
    }

    #[test]
    fn a_note_in_another_view_is_taken_only_once() {
        let r0 = temp_src_sel(0, 0);
        let if_z = || ins(OP_IF, &[&r0]);
        let end = || ins(OP_ENDIF, &[]);
        let write = || store(&imm(0), &imm(1));
        let good = |body: &[Vec<u32>]| export_inputs(&export_vs(body)).is_some();
        // In the default case of a switch over c3
        let e = export_inputs(&export_vs(&[
            load(3, 1), ins(OP_SWITCH, &[&temp_src_sel(1, 0)]),
            ins(OP_CASE, &[&imm(1)]), ins(OP_BREAK, &[]),
            ins(OP_DEFAULT, &[]), exchange(0, 7), if_z(), details(4), end(), ins(OP_BREAK, &[]),
            ins(OP_ENDSWITCH, &[]), write(),
        ])).expect("must be followed");
        // What the note says belongs to the inputs too.
        assert_eq!((e.regs, e.cbs, e.cb_rows[1], e.noted), (regs(&[3]), 1 << 1, 1 << 2, false));
        assert!(good(&[exchange(0, 7), if_z(), details(8), ins(OP_ELSE, &[]), end(), write()]));

        // It could be taken again, or only if it was taken before.
        assert!(!good(&[exchange(0, 0), if_z(), details(4), end(), write()]));
        assert!(!good(&[exchange(1, 7), if_z(), details(4), end(), write()]));
        // Every run stores the details, or the others do.
        assert!(!good(&[exchange(0, 7), if_z(), end(), details(4), write()]));
        assert!(!good(&[details(4), exchange(0, 7), if_z(), end(), write()]));
        assert!(!good(&[exchange(0, 7), nz(OP_IF, &r0), details(4), end(), write()]));
        assert!(!good(&[exchange(0, 7), if_z(), ins(OP_ELSE, &[]), details(4), end(), write()]));
        assert!(!good(&[exchange(0, 7), mov(&temp_dst(0, 1), &imm(0)), if_z(), details(4), end(), write()]));
        assert!(!good(&[exchange(0, 7), ins(OP_IF, &[&temp_src_sel(0, 1)]), details(4), end(), write()]));
        // They reach the exchanged dword, or another element.
        assert!(!good(&[exchange(0, 7), if_z(), details(0), end(), write()]));
        assert!(!good(&[exchange(0, 7), if_z(), details(12), end(), write()]));
    }

    #[test]
    fn tells_whether_a_note_can_change_the_exports() {
        let (r0, r2) = (temp_src_sel(0, 0), temp_src_sel(2, 0));
        let if_z = || ins(OP_IF, &[&r0]);
        let end = || ins(OP_ENDIF, &[]);
        let set = |v: u32| mov(&temp_dst(2, 1), &imm(v));
        let noted = |body: &[Vec<u32>]| export_inputs(&export_vs(body)).expect("must be followed").noted;
        assert!(!noted(&[store(&imm(0), &imm(1))]));
        // The first vertex exports something else, or the exchanged value itself is exported.
        assert!(noted(&[exchange(0, 7), if_z(), details(4), store(&imm(0), &imm(1)), end()]));
        assert!(noted(&[exchange(0, 7), if_z(), details(4), end(), store(&imm(0), &r0)]));
        // The value of the first vertex is lost, unless no case of a later switch replaces it.
        let switch = |last: Vec<u32>| {
            let body = [
                load(3, 1), set(4), exchange(0, 7), if_z(), details(4), set(5), end(),
                ins(OP_SWITCH, &[&temp_src_sel(1, 0)]),
                ins(OP_CASE, &[&imm(1)]), set(6), ins(OP_BREAK, &[]), last,
                ins(OP_ENDSWITCH, &[]), store(&imm(0), &r2),
            ];
            let e = export_inputs(&export_vs(&body)).unwrap();
            assert_eq!((e.regs, e.unknown), (regs(&[3]), false));
            e.noted
        };
        assert!(switch(Vec::new()));
        assert!(!switch([ins(OP_DEFAULT, &[]), set(7), ins(OP_BREAK, &[])].concat()));
    }

    #[test]
    fn export_slice_refuses_views_whose_content_matters() {
        let write = || store(&imm(0), &imm(1));
        let good = |i: Vec<u32>| export_inputs(&export_vs(&[i, write()])).is_some();
        assert!(good(mov(&temp_dst(0, 1), &imm(0))));
        // imm_atomic_alloc, atomic_iadd, a load from an export view, a store to a third view
        assert!(!good(ins(0xB2, &[&temp_dst(0, 1), &NOTE])));
        assert!(!good(ins(0xAD, &[&[0x0011_E000, 60], &imm(0), &imm(1)])));
        assert!(!good(ins(0xA3, &[&temp_dst(0, 15), &imm(0), &[0x0011_EE46, 60]])));
        assert!(!good(ins(0xA4, &[&[0x0011_E0F2, 1], &imm(0), &imm(1)])));
    }

    #[test]
    fn finds_the_views_that_a_shader_declares() {
        assert_eq!(declared_views(&export_vs(&[])), Some(1 << 60 | 1 << 61));
        assert_eq!(declared_views(&build_dxbc(&[(b"SHEX", &words_to_bytes(&[0x50, 3, 0x0100_003E]))])), Some(0));
        // No code, an instruction without a length, and one that is cut off
        assert_eq!(declared_views(&build_dxbc(&[])), None);
        assert_eq!(declared_views(&build_dxbc(&[(b"SHEX", &words_to_bytes(&[0x50, 3, 0x3E]))])), None);
        assert_eq!(declared_views(&build_dxbc(&[(b"SHEX", &words_to_bytes(&[0x50, 3, 0x0400_009C]))])), None);
    }

    #[test]
    fn export_slice_refuses_unknown_code() {
        let write = || store(&imm(0), &imm(1));
        assert!(export_inputs(&export_vs(&[write()])).is_some());
        // An unknown instruction, a call, a temp that isn't declared, a view with a computed slot
        assert!(export_inputs(&export_vs(&[write(), ins(0xD1, &[&temp_dst(0, 1), &imm(0)])])).is_none());
        assert!(export_inputs(&export_vs(&[write(), ins(0x04, &[&[0x0010_A000, 0]])])).is_none());
        assert!(export_inputs(&export_vs(&[write(), mov(&temp_dst(8, 1), &imm(0))])).is_none());
        let computed = [0x0090_7E46, 0x0010_000A, 0];
        assert!(export_inputs(&export_vs(&[ins(OP_LD, &[&temp_dst(0, 15), &imm(0), &computed]), write()])).is_none());
        // Blocks that don't fit together, and a loop without an end
        assert!(export_inputs(&export_vs(&[nz(OP_IF, &imm(1)), write()])).is_none());
        assert!(export_inputs(&export_vs(&[write(), ins(OP_ENDLOOP, &[])])).is_none());
        assert!(export_inputs(&export_vs(&[ins(OP_LOOP, &[]), write(), ins(OP_ENDLOOP, &[])])).is_none());
        assert!(export_inputs(&export_vs(&[write()])[..60]).is_none());
    }

    const DCL_TABLE: [u32; 4] = [0x0400_1058, 0x0010_7000, 64, 0x0000_4444];
    const DCL_RING: [u32; 4] = [0x0400_00A2, 0x0010_7000, 65, 16];
    // ld_indexable(texture1d)(uint,uint,uint,uint) r0.x, r1.xxxx, t64.xyzw
    const LD_TABLE: [u32; 9] =
        [0x8900_002D, 0x8000_0082, 0x0011_1103, 0x0010_0012, 0, 0x0010_0006, 1, 0x0010_7E46, 64];

    fn table_shader(parts: &[&[u32]]) -> Vec<u8> {
        let mut sw = vec![0x0001_0050, 0]; // vs_5_0
        sw.extend(parts.iter().flat_map(|p| p.iter()));
        sw.push(0x0100_003E); // ret
        sw[1] = sw.len() as u32;
        build_dxbc(&[(b"RDEF", &[3; 8]), (b"ISGN", &[4; 8]), (b"SHEX", &words_to_bytes(&sw))])
    }

    #[test]
    fn table_texture_becomes_a_typed_buffer() {
        // A read of another texture keeps its dimension.
        let mut other = LD_TABLE;
        other[8] = 3;
        let patched = rewrite_table_to_buffer(&table_shader(&[&DCL_TABLE, &DCL_RING, &LD_TABLE, &other])).unwrap();
        assert_eq!(&patched[4..20], &dxbc_hash(&patched[20..]));
        assert_eq!(rd32(&patched, 24), Some(patched.len() as u32));
        assert_eq!(rd32(&patched, 28), Some(2)); // no RDEF
        let out = extract_shex_words(&patched);
        assert_eq!(out[1] as usize, out.len());
        assert_eq!(out[2..6], [0x0400_0858, 0x0010_7000, 64, 0x0000_4444]);
        assert_eq!(out[6..10], DCL_RING);
        assert_eq!(out[10..13], [0x8900_002D, 0x8000_0042, 0x0011_1103]);
        assert_eq!(out[13..19], LD_TABLE[3..]);
        assert_eq!(out[19..28], other);
    }

    #[test]
    fn table_stays_a_texture_if_anything_does_not_fit() {
        let rejects = |parts: &[&[u32]]| rewrite_table_to_buffer(&table_shader(parts)).is_none();
        assert!(!rejects(&[&DCL_TABLE, &DCL_RING, &LD_TABLE]));
        // sample r0.x, r1.xxxx, t64.xyzw, s0
        let sample = [0x0900_0045, 0x0010_0012, 0, 0x0010_0006, 1, 0x0010_7E46, 64, 0x0010_6000, 0];
        // resinfo r0.x, l(0), t64.xyzw
        let resinfo = [0x0700_003D, 0x0010_0012, 0, 0x0000_4001, 0, 0x0010_7E46, 64];
        // One such use is enough, even next to a read that could change.
        assert!(rejects(&[&DCL_TABLE, &DCL_RING, &LD_TABLE, &sample]));
        assert!(rejects(&[&DCL_TABLE, &DCL_RING, &LD_TABLE, &resinfo]));
        let mut offset = LD_TABLE;
        offset[2] = 0x0000_0201; // texel offset in place of the return type
        assert!(rejects(&[&DCL_TABLE, &DCL_RING, &offset]));
        let mut texture2d = DCL_TABLE;
        texture2d[0] = 0x0400_1858;
        assert!(rejects(&[&texture2d, &DCL_RING]));
        // Without the ring at t65 the texture is the title's own.
        assert!(rejects(&[&DCL_TABLE, &LD_TABLE]));
        assert!(rejects(&[&DCL_RING]));
        // Broken input.
        let good = table_shader(&[&DCL_TABLE, &DCL_RING, &LD_TABLE]);
        assert!((0..good.len()).all(|n| rewrite_table_to_buffer(&good[..n]).is_none()));
    }

    #[test]
    fn host_accepts_the_shader_with_the_table_in_a_buffer() {
        use crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic;
        use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_11_0};
        use windows::Win32::Graphics::Direct3D11::{D3D11CreateDevice, D3D11_SDK_VERSION};
        let src = "Texture1D<uint> blocks : register(t64); StructuredBuffer<float4> regs : register(t65);
            float4 main(uint id : SV_VertexID) : SV_Position { return regs[blocks.Load(int2(id & 63, 0)) * 4]; }";
        let code = compile_fxc_dynamic(src, "vs_5_0").unwrap();
        let patched = rewrite_table_to_buffer(&code).expect("the compiler's own output must convert");
        unsafe {
            let mut device = None;
            if D3D11CreateDevice(
                None, D3D_DRIVER_TYPE_WARP, Default::default(), Default::default(),
                Some(&[D3D_FEATURE_LEVEL_11_0]), D3D11_SDK_VERSION, Some(&mut device), None, None,
            ).is_err() {
                return crate::gpu::recomp::runner::skip_test("D3D11 WARP unavailable");
            }
            let mut shader = None;
            device.unwrap().CreateVertexShader(&patched, None, Some(&mut shader)).unwrap();
            assert!(shader.is_some());
        }
    }

    #[test]
    fn volume_views_become_flat_only_if_all_they_get_is_writes() {
        use crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic;
        let compile = |body: &str| {
            let src = format!("RWTexture3D<uint> a : register(u2); RWTexture2D<uint> b : register(u0);
                RWTexture3D<uint> c : register(u5); RWStructuredBuffer<uint> d : register(u3);
                [numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {{ {body} }}");
            compile_fxc_dynamic(&src, "cs_5_0").unwrap()
        };
        let dims = |blob: &[u8]| {
            let toks = program(blob).unwrap();
            let (mut at, mut found) = (2, vec![]);
            while at < toks.len() {
                let ins = instruction(&toks, at).unwrap();
                if ins[0] & 0x7FF == OP_DCL_UAV_TYPED { found.push((ins[2], (ins[0] >> 11) & 0x1F)); }
                at += ins.len();
            }
            found.sort();
            found
        };
        let code = compile("a[id] = 1; b[id.xy] = b[id.yx]; c[id.zyx] = d[id.x]; d[id.y] = 2;");
        assert_eq!(dims(&code), [(0, 3), (2, 5), (5, 5)]);
        let (patched, slots) = rewrite_volume_views(&code).unwrap();
        assert_eq!(slots, 1 << 2 | 1 << 5);
        assert_eq!(dims(&patched), [(0, 3), (2, 3), (5, 3)]);
        assert_eq!(&patched[4..20], &dxbc_hash(&patched[20..]));
        assert_eq!(program(&patched).unwrap().len(), program(&code).unwrap().len());
        // Nothing to change now, and nothing in a shader without such a view.
        assert!(rewrite_volume_views(&patched).is_none());
        assert!(rewrite_volume_views(&compile("b[id.xy] = 1;")).is_none());
        // A read, a size and an atomic operation.
        for used in ["b[id.xy] = a[id];", "uint3 s; a.GetDimensions(s.x, s.y, s.z); a[id] = s.z;",
            "InterlockedAdd(a[id], 1);"] {
            assert!(rewrite_volume_views(&compile(used)).is_none(), "{used}");
        }
        assert!((0..code.len()).all(|n| rewrite_volume_views(&code[..n]).is_none()));
    }

    #[test]
    fn dcl_opcode_classification_and_f32tof16_match_sm5() {
        assert_eq!(OP_F32TOF16, 0x82);
        for op in 0x58..=0x6A { assert!(is_dcl_opcode(op), "{op:#x}"); }
        for op in 0x6B..=0x6F { assert!(!is_dcl_opcode(op), "{op:#x}"); }
        for op in 0x8F..=0xA2 { assert!(is_dcl_opcode(op), "{op:#x}"); }
        for op in 0xA3..=0xA8 { assert!(!is_dcl_opcode(op), "{op:#x}"); }
        assert!(!is_dcl_opcode(0x57) && !is_dcl_opcode(0x8E) && !is_dcl_opcode(0xCD) && !is_dcl_opcode(0xCF));
        assert!(is_dcl_opcode(0xCE));
        assert!(!is_dcl_opcode(0xD5) && !is_dcl_opcode(0xD6));

        // ld_raw (0xA5) is an executable instruction, not a declaration.
        let mut with_exec = vec![
            0x0005_0050, 0, // cs_5_0
            0x0000_1035, 5, 0x2B, 0x10050, 0x8000_0007, // CUSTOMDATA cls=2
            0x0100_086A, // dcl_globalFlags
            0x0100_00A5, // ld_raw (1 dword stub for has_exec check)
        ];
        with_exec[1] = with_exec.len() as u32;
        let dxbc_exec = build_dxbc(&[(b"SHEX", &words_to_bytes(&with_exec))]);
        assert!(matches!(sanitize_xbox_sm5_dxbc(&dxbc_exec), SanitizeResult::Patched(_)));

        // dcl_gs_instance_count (0xCE) and dcl_stream (0x8F) are declarations, not body.
        let mut dcls_only = vec![
            0x0002_0050, 0, // gs_5_0
            0x0000_1035, 5, 0x2B, 0x10050, 0x8000_0007, // CUSTOMDATA cls=2
            0x0100_008F, // dcl_stream
            0x0200_00CE, 1, // dcl_gs_instance_count 1
        ];
        dcls_only[1] = dcls_only.len() as u32;
        let dxbc_dcl = build_dxbc(&[(b"SHEX", &words_to_bytes(&dcls_only))]);
        assert_eq!(sanitize_xbox_sm5_dxbc(&dxbc_dcl), SanitizeResult::UnsupportedMicrocode);
    }
}

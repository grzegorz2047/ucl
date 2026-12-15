//! Memory window selection and the windows taken from the descriptor heap: the direct
//! translator's form of the HLSL kernel's `window_read` / `window_write` and of its
//! `ucl_m*` accessors with `Options::heap_windows` (`recomp::emit::mem_accessors`).

use super::lower::{Lw, VAR_WIN};
use super::module::{CastOp, InstInfo, Pred, Value};
use crate::gpu::rdna2::Decoded;

/// A term of a 64-bit effective address (`window_at`).
#[derive(Clone, Copy)]
pub enum Ea {
    /// a 32-bit value, zero-extended
    U(Value),
    /// a 32-bit constant, zero-extended
    K(u32),
    /// a 32-bit value, sign-extended
    S(Value),
    /// the 64-bit product of two 32-bit values
    Mul(Value, Value),
}

impl Lw {
    /// The program may address several memory windows.
    pub fn windowed(&self) -> bool {
        self.mems.len() > 1
    }

    /// The high dword of the UMA base (`IO_UMA_BASE_HI` of the io buffer, `ucl_uma_base`),
    /// hoisted to the entry block so multi-window shaders load it once rather than on every
    /// memory operation.
    pub(super) fn uma_base(&mut self) -> Value {
        if let Some(v) = self.uma_base_val {
            return v;
        }
        let io = self.init.io.expect("io");
        let cur = self.cur();
        let entry = self.init.entry;
        let v = if cur == entry {
            let off = self.init.io_offset_in_entry(&mut self.s, crate::gpu::recomp::IO_UMA_BASE_HI as u32 * 4);
            self.s.raw_load(io, off, 1)[0]
        } else {
            let prev = self.s.m.set_insert_before_term(true);
            self.s.m.set_block(entry);
            let off = self.init.io_offset_in_entry(&mut self.s, crate::gpu::recomp::IO_UMA_BASE_HI as u32 * 4);
            let v = self.s.raw_load(io, off, 1)[0];
            self.s.m.set_block(cur);
            self.s.m.set_insert_before_term(prev);
            v
        };
        self.uma_base_val = Some(v);
        v
    }

    /// Selects the window of an access whose 64-bit effective address is `hi:lo` plus
    /// `adds` (carry / borrow into the high dword), as the HLSL kernel: a read with
    /// `hi == 0` (32-bit console descriptor table pointers) goes to window 0; any other
    /// high dword outside `[uma_base, uma_base + windows)` selects no window (reads 0,
    /// stores and atomics are dropped). Several windows only.
    pub fn window_at(&mut self, hi: Value, lo: Value, adds: &[Ea], write: bool) {
        if !self.windowed() {
            return;
        }
        let non_zero = |t: &Ea| match *t {
            Ea::K(0) => false,
            Ea::U(v) | Ea::S(v) => self.s.m.const_u64(v) != Some(0),
            Ea::Mul(a, b) => self.s.m.const_u64(a) != Some(0) && self.s.m.const_u64(b) != Some(0),
            Ea::K(_) => true,
        };
        let terms: Vec<Ea> = adds.iter().copied().filter(non_zero).collect();
        let (mut lo, mut hi) = (lo, hi);
        let uadd = |lw: &mut Self, lo: &mut Value, hi: &mut Value, add_lo: Value, add_hi: Option<Value>| {
            if let Some(ah) = add_hi {
                *hi = lw.add(*hi, ah);
            }
            if lw.s.m.const_u64(*lo) == Some(0) {
                *lo = add_lo;
            } else {
                let sum = lw.add(*lo, add_lo);
                let carry = lw.cmp(Pred::ULt, sum, *lo);
                *lo = sum;
                let i32 = lw.s.m.i32();
                let c32 = lw.s.m.cast(CastOp::ZExt, carry, i32);
                *hi = lw.add(*hi, c32);
            }
        };
        for (idx, t) in terms.iter().copied().enumerate() {
            let has_more = idx + 1 < terms.len();
            match t {
                Ea::K(k) => {
                    let kv = self.c(k);
                    uadd(self, &mut lo, &mut hi, kv, None);
                }
                Ea::U(v) => uadd(self, &mut lo, &mut hi, v, None),
                Ea::S(v) => match self.s.m.const_u64(v) {
                    Some(k) if (k as i32) < 0 => {
                        let neg_k = (k as u32).wrapping_neg();
                        if self.s.m.const_u64(lo) == Some(0) {
                            lo = v;
                            hi = self.addc(hi, u32::MAX);
                        } else {
                            let borrow = self.cmpc(Pred::ULt, lo, neg_k);
                            if has_more {
                                lo = self.add(lo, v);
                            }
                            let i32 = self.s.m.i32();
                            let b32 = self.s.m.cast(CastOp::ZExt, borrow, i32);
                            hi = self.sub(hi, b32);
                        }
                    }
                    Some(_) => uadd(self, &mut lo, &mut hi, v, None),
                    None => {
                        let sign = self.ashrc(v, 31);
                        uadd(self, &mut lo, &mut hi, v, Some(sign));
                    }
                },
                Ea::Mul(a, b) => match (self.s.m.const_u64(a), self.s.m.const_u64(b)) {
                    (Some(1), _) => uadd(self, &mut lo, &mut hi, b, None),
                    (_, Some(1)) => uadd(self, &mut lo, &mut hi, a, None),
                    (Some(ka), Some(kb)) => {
                        let prod = (ka as u32 as u64) * (kb as u32 as u64);
                        let (plo, phi) = (prod as u32, (prod >> 32) as u32);
                        if phi != 0 {
                            hi = self.addc(hi, phi);
                        }
                        if plo != 0 {
                            let plov = self.c(plo);
                            uadd(self, &mut lo, &mut hi, plov, None);
                        }
                    }
                    _ => {
                        let (phi, plo) = self.s.umul_wide(a, b);
                        uadd(self, &mut lo, &mut hi, plo, Some(phi));
                    }
                },
            }
        }
        self.window_hi(hi, write);
    }

    /// True when `v` is provably wave-uniform from its defining SSA DAG (dispatch/workgroup
    /// constants, dispatch-uniform `io` buffer loads, SMEM scalar results recorded when SGPRs
    /// are uniform, and pure ALU/cast/compare/select/extract combinations of them). Fails closed
    /// on phis, per-lane intrinsics (`threadId*`, `waveGetLaneIndex`), and heap/memory loads.
    pub(super) fn is_uniform_val(&self, v: Value, depth: u8) -> bool {
        if self.s.m.const_u64(v).is_some() || self.uniform_smem_vals.contains(&v) {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let Value::Inst(idx) = v else {
            return false;
        };
        let next = depth - 1;
        match self.s.m.inst_info(idx) {
            InstInfo::Other(ops) if !ops.is_empty() => {
                ops.into_iter().all(|op| self.is_uniform_val(op, next))
            }
            InstInfo::Call(name, args) => {
                if name.starts_with("dx.op.groupId.") || name == "dx.op.waveGetLaneCount" {
                    true
                } else if name.starts_with("dx.op.rawBufferLoad.") && args.len() >= 3 {
                    // Dispatch/SGPR init loads from `u0` (`self.init.io`) at uniform offsets are
                    // dispatch-uniform (unlike `Entry::Kernel` per-lane `vgpr_base` loads).
                    self.init.io.is_some_and(|io| args[1] == io.handle)
                        && self.is_uniform_val(args[2], next)
                } else if name.starts_with("dx.op.binary.")
                    || name.starts_with("dx.op.unaryBits.")
                    || name.starts_with("dx.op.tertiary.")
                {
                    args.iter().skip(1).all(|&a| self.is_uniform_val(a, next))
                } else if name.starts_with("dx.op.unary.") {
                    let is_deriv = args
                        .first()
                        .and_then(|&a| self.s.m.const_u64(a))
                        .is_some_and(|id| matches!(id, 83..=86));
                    !is_deriv && args.iter().skip(1).all(|&a| self.is_uniform_val(a, next))
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// `window_at` of a high dword already computed (`window_read` / `window_write`).
    pub fn window_hi(&mut self, hi: Value, write: bool) {
        if !self.windowed() {
            return;
        }
        self.cur_win_uniform = self.can_trust_uniform_ssa() && self.is_uniform_val(hi, 32);
        self.cur_win_bounded_fast = None;
        let base = self.uma_base();
        let mut w = self.sub(hi, base);
        if !write {
            let z = self.cmpc(Pred::Eq, hi, 0);
            let zero = self.c(0);
            w = self.sel(z, zero, w);
        }
        self.flat_read_high = (self.heap_flat && !write).then_some((w, hi));
        self.wr(VAR_WIN, w);
    }

    /// Descriptor-table reads whose 32-bit address overflowed have high dword one.
    /// Its unsigned distance from the runtime UMA base, validity and safe heap slot
    /// are dispatch invariants. Without overflow the read always uses window zero.
    pub(super) fn high_one_slot(&mut self) -> (Value, Value) {
        if let Some(pair) = self.high_one_slot { return pair; }
        let heap_base = crate::gpu::recomp::MEM_HEAP_BASE;
        let base = self.uma_base();
        let block = self.cur();
        let prev = self.s.m.set_insert_before_term(true);
        self.s.m.set_block(self.init.entry);
        let one = self.c(1);
        let w1 = self.sub(one, base);
        let valid = self.cmpc(Pred::ULt, w1, self.mems.len() as u32);
        let slot = self.addc(w1, heap_base);
        let zero_slot = self.c(heap_base);
        let safe = self.sel(valid, slot, zero_slot);
        self.s.m.set_block(block);
        self.s.m.set_insert_before_term(prev);
        self.high_one_slot = Some((valid, safe));
        (valid, safe)
    }

    /// `Lw::rodata` (the HLSL kernel's `ucl_gload`): the dwords `vals` a load read from memory
    /// at `a`, `a + 4`.. (`a` dword-aligned), with those at a code address inside one of the
    /// program's constant data blocks replaced by the block's dword. A code address has the
    /// high dword `CODE_ADDRESS_HI` with several windows (`s_getpc_b64`; the window of the
    /// access was just selected: `VAR_WIN`) and is the program's offset with one. `vals` as
    /// they are without data.
    pub(crate) fn rodata_loads(&mut self, a: Value, vals: Vec<Value>) -> Vec<Value> {
        let total: usize = self.rodata.iter().map(|b| b.1.len()).sum();
        if total == 0 {
            return vals;
        }
        let table = match self.rodata_table {
            Some(g) => g,
            None => {
                let words: Vec<u32> = self.rodata.iter().flat_map(|b| b.1.iter().copied()).collect();
                let words: Vec<Value> = words.into_iter().map(|w| self.s.m.i32c(w)).collect();
                let i32 = self.s.m.i32();
                let at = self.s.m.array(total as u64, i32);
                let init = self.s.m.aggregate(at, &words);
                let g = self.s.m.global("ucl_rodata", at, 0, Some(init), true, 4);
                self.rodata_table = Some(g);
                g
            }
        };
        let code = if self.windowed() {
            let w = self.rd(VAR_WIN);
            let base = self.uma_base();
            let hi = self.c(crate::gpu::recomp::CODE_ADDRESS_HI);
            let cw = self.sub(hi, base);
            Some(self.cmp(Pred::Eq, w, cw))
        } else {
            None
        };
        // per block: `a`'s offset in it, its dword's index in the table, the block's bytes
        let mut first = 0u32;
        let mut blocks = Vec::new();
        for (at, len) in self.rodata.iter().map(|b| (b.0, b.1.len() as u32)).filter(|b| b.1 > 0).collect::<Vec<_>>() {
            let k = self.c(at);
            let off = self.sub(a, k);
            let q = self.lshrc(off, 2);
            let q = self.addc(q, first);
            blocks.push((off, q, 4 * len));
            first += len;
        }
        let z = self.c(0);
        vals.into_iter()
            .enumerate()
            .map(|(i, v)| {
                let i = i as u32;
                let (mut inside, mut idx) = (None, z);
                for &(off, q, bytes) in &blocks {
                    let (o, q) = if i == 0 { (off, q) } else { (self.addc(off, 4 * i), self.addc(q, i)) };
                    let c = self.cmpc(Pred::ULt, o, bytes);
                    idx = self.sel(c, q, idx);
                    inside = Some(match inside {
                        Some(x) => self.or(x, c),
                        None => c,
                    });
                }
                let mut inside = inside.expect("a block");
                if let Some(cw) = code {
                    inside = self.and(inside, cw);
                }
                let p = self.s.m.gep(table, &[z, idx]);
                let t = self.s.m.load(p, 4);
                self.sel(inside, t, v)
            })
            .collect()
    }

    /// The window of a buffer access: V# base `d1[15:0]:d0` plus `adds` (the stride bits
    /// `d1[29:16]` are not part of the address).
    pub fn buffer_window(&mut self, d0: Value, d1: Value, adds: &[Ea], write: bool) {
        if self.windowed() {
            let hi = self.andc(d1, 0xFFFF);
            self.window_at(hi, d0, adds, write);
        }
    }

    /// Bounded `MUBUF` window selection: when the V# descriptor (`d0`, `d1`, `d2`) and `soff`
    /// are wave-uniform, `d2 != u32::MAX`, and `(d0 + soff) + lim` does not wrap across the
    /// 32-bit / 4 GiB UMA window boundary, every in-bounds lane stays in the uniform base
    /// window even under VGPR `idxen` / `offen` addressing (failing closed on any potential
    /// overflow or `d2 == u32::MAX`).
    #[allow(clippy::too_many_arguments)]
    pub fn buffer_window_bounded(
        &mut self,
        d0: Value,
        d1: Value,
        d2: Value,
        stride: Value,
        soff: Value,
        voff: Value,
        imm_off: u32,
        index: Value,
        offen: bool,
        srsrc_mask: u128,
        write: bool,
    ) {
        if !self.windowed() {
            return;
        }
        let adds = [Ea::U(soff), Ea::U(voff), Ea::K(imm_off), Ea::Mul(stride, index)];
        let uniform_desc = self.uniform_mem_handles
            && self.sgprs_uniform_for(srsrc_mask)
            && self.is_uniform_val(d0, 32)
            && self.is_uniform_val(d1, 32)
            && self.is_uniform_val(d2, 32)
            && self.is_uniform_val(soff, 32);
        if !uniform_desc {
            self.buffer_window(d0, d1, &adds, write);
            return;
        }

        let hi0 = self.andc(d1, 0xFFFF);
        let (base_hi_s, base_lo_s) = if self.s.m.const_u64(soff) == Some(0) {
            (hi0, d0)
        } else {
            let sum = self.add(d0, soff);
            let carry = self.cmp(Pred::ULt, sum, d0);
            let i32 = self.s.m.i32();
            let c32 = self.s.m.cast(CastOp::ZExt, carry, i32);
            (self.add(hi0, c32), sum)
        };

        let not_unbounded = self.cmpc(Pred::Ne, d2, u32::MAX);
        let szero = self.cmpc(Pred::Eq, stride, 0);
        let (lim_ok, span_lo) = if offen {
            // When `offen` is set and `stride != 0`, `voff` is unchecked by `index < d2` so
            // fail closed; when `stride == 0`, in-bounds accesses satisfy `off < d2`.
            (szero, d2)
        } else if self.s.m.const_u64(szero) == Some(1) {
            (self.b(true), d2)
        } else {
            let (prod_hi, prod_lo) = match (self.s.m.const_u64(stride), self.s.m.const_u64(d2)) {
                (Some(ks), Some(kd)) => {
                    let prod = (ks as u32 as u64) * (kd as u32 as u64);
                    (self.c((prod >> 32) as u32), self.c(prod as u32))
                }
                _ => self.s.umul_wide(stride, d2),
            };
            let prod_ok = self.cmpc(Pred::Eq, prod_hi, 0);
            // Add `imm_off + 16` safety margin for multi-dword / 128-bit formatted accesses.
            if let Some(extra) = imm_off.checked_add(16) {
                let span_s = self.addc(prod_lo, extra);
                let span_nw = self.cmp(Pred::UGe, span_s, prod_lo);
                let stride_ok = self.land(prod_ok, span_nw);
                let t = self.b(true);
                let lim_ok = self.sel(szero, t, stride_ok);
                let span_lo = self.sel(szero, d2, span_s);
                (lim_ok, span_lo)
            } else {
                (szero, d2)
            }
        };

        let end_lo = self.add(base_lo_s, span_lo);
        let no_wrap = self.cmp(Pred::UGe, end_lo, base_lo_s);
        let no_carry = self.land(not_unbounded, lim_ok);
        let no_carry = self.land(no_carry, no_wrap);

        match self.s.m.const_u64(no_carry) {
            Some(1) => {
                // Statically bounded and non-wrapping: stay in the uniform base window directly.
                self.window_hi(base_hi_s, write);
            }
            Some(0) => {
                // Statically unbounded (`d2 == u32::MAX`) or may wrap: full 64-bit carry.
                self.buffer_window(d0, d1, &adds, write);
            }
            _ => {
                self.buffer_window(d0, d1, &adds, write);
                if !self.cur_win_uniform && self.heap_mem.is_some() {
                    let base = self.uma_base();
                    let mut base_w = self.sub(base_hi_s, base);
                    if !write {
                        let z_hi = self.cmpc(Pred::Eq, base_hi_s, 0);
                        let zero = self.c(0);
                        base_w = self.sel(z_hi, zero, base_w);
                    }
                    self.cur_win_bounded_fast = Some((no_carry, base_w));
                }
            }
        }
    }

    /// The window of a FLAT / global access: SADDR pair + VGPR offset, or the 64-bit VGPR
    /// address, plus the instruction offset (signed for global).
    pub fn flat_window(&mut self, d: &Decoded, write: bool) {
        if !self.windowed() {
            return;
        }
        let global = d.enc.name == "ENC_FLAT_GLBL";
        let saddr = Self::fv(d, "SADDR");
        let addr = Self::fv(d, "ADDR");
        let raw = Self::fv(d, "OFFSET") as u32;
        let off = if global {
            Ea::S(self.c((((raw << 20) as i32) >> 20) as u32))
        } else {
            Ea::U(self.c(raw))
        };
        if global && saddr != 0x7D && saddr != 0x7F {
            let (lo, hi, v) = (self.sreg(saddr), self.sreg(saddr + 1), self.vreg(addr));
            self.window_at(hi, lo, &[Ea::U(v), off], write);
        } else {
            let (lo, hi) = (self.vreg(addr), self.vreg(addr + 1));
            self.window_at(hi, lo, &[off], write);
        }
    }

    /// The window of a `global_*_addtid` access: SADDR pair (or 0) + 4 × lane + offset.
    pub fn addtid_window(&mut self, d: &Decoded, write: bool) {
        if !self.windowed() {
            return;
        }
        let global = d.enc.name == "ENC_FLAT_GLBL";
        let saddr = Self::fv(d, "SADDR");
        let raw = Self::fv(d, "OFFSET") as u32;
        let off = if global {
            Ea::S(self.c((((raw << 20) as i32) >> 20) as u32))
        } else {
            Ea::U(self.c(raw))
        };
        let lane = self.lane;
        let l4 = self.shlc(lane, 2);
        let (lo, hi) = match saddr {
            0x7D | 0x7F => (self.c(0), self.c(0)),
            _ => (self.sreg(saddr), self.sreg(saddr + 1)),
        };
        self.window_at(hi, lo, &[Ea::U(l4), off], write);
    }
}
